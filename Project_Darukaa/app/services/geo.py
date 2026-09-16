"""
Geo-enrichment from free, key-less public APIs.

Given latitude/longitude, fills site slots from real measurements instead of
asking the user for numbers they do not have:

  * ISRIC SoilGrids v2  -> soil organic carbon, pH, sand/clay, bulk density
  * Open-Meteo Archive  -> mean annual rainfall and temperature normals
  * GBIF Occurrence     -> observed species richness within a radius
  * Open-Meteo Elevation-> elevation (slope proxy)

Design notes:
  * every call is independently try/except'd — one dead API must not take down
    the analysis. A failed fetch simply leaves the slot empty, which then
    becomes a clarifying question. That is the correct degradation path.
  * every filled slot is tagged with its provenance and source so the UI can
    show the user what was measured vs. what they told us vs. what was
    modelled. Provenance feeds directly into the confidence score.
"""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from app.config import settings

SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"
OPEN_METEO_CLIMATE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_ELEVATION = "https://api.open-meteo.com/v1/elevation"
GBIF_OCCURRENCE = "https://api.gbif.org/v1/occurrence/search"


def _slot(value: Any, unit: str, source: str, confidence: float = 0.75) -> dict:
    """Build a provenance-tagged slot dict."""
    return {
        "value": value,
        "unit": unit,
        "provenance": "measured_api",
        "confidence": confidence,
        "source": source,
    }


# ---------------------------------------------------------------------------
# Individual fetchers
# ---------------------------------------------------------------------------
async def fetch_soilgrids(client: httpx.AsyncClient, lat: float, lon: float) -> dict:
    """Soil properties at 0-5 cm and 5-15 cm depth."""
    params = [
        ("lon", lon),
        ("lat", lat),
        ("property", "soc"),
        ("property", "phh2o"),
        ("property", "clay"),
        ("property", "sand"),
        ("depth", "0-5cm"),
        ("depth", "5-15cm"),
        ("value", "mean"),
    ]
    response = await client.get(SOILGRIDS_URL, params=params)
    response.raise_for_status()
    payload = response.json()

    out: dict[str, dict] = {}
    for layer in payload.get("properties", {}).get("layers", []):
        name = layer.get("name")
        # Average the available depth intervals.
        values = [
            d["values"]["mean"]
            for d in layer.get("depths", [])
            if d.get("values", {}).get("mean") is not None
        ]
        if not values:
            continue
        mean = sum(values) / len(values)
        # SoilGrids returns integers scaled by a d_factor documented per property.
        if name == "soc":
            # soc is dg/kg -> convert to % organic carbon: /10 gives g/kg, /10 again -> %
            out["soil_organic_carbon"] = _slot(
                round(mean / 100.0, 3), "percent", "ISRIC SoilGrids v2.0"
            )
        elif name == "phh2o":
            out["soil_ph"] = _slot(round(mean / 10.0, 2), "pH", "ISRIC SoilGrids v2.0")
        elif name == "clay":
            out["clay_percent"] = _slot(round(mean / 10.0, 1), "percent", "ISRIC SoilGrids v2.0")
        elif name == "sand":
            out["sand_percent"] = _slot(round(mean / 10.0, 1), "percent", "ISRIC SoilGrids v2.0")
    return out


async def fetch_climate(client: httpx.AsyncClient, lat: float, lon: float) -> dict:
    """Ten-year rainfall and temperature normals from the reanalysis archive."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2014-01-01",
        "end_date": "2023-12-31",
        "daily": "precipitation_sum,temperature_2m_mean",
        "timezone": "UTC",
    }
    response = await client.get(OPEN_METEO_CLIMATE, params=params)
    response.raise_for_status()
    daily = response.json().get("daily", {})

    rain = [v for v in daily.get("precipitation_sum", []) if v is not None]
    temp = [v for v in daily.get("temperature_2m_mean", []) if v is not None]
    out: dict[str, dict] = {}

    if rain:
        annual = sum(rain) / (len(rain) / 365.25)
        out["rainfall_annual"] = _slot(
            round(annual, 1), "mm_per_yr", "Open-Meteo ERA5 archive 2014-2023", 0.85
        )
        # Inter-annual coefficient of variation, computed from yearly totals.
        years: dict[int, float] = {}
        for index, value in enumerate(rain):
            years[index // 365] = years.get(index // 365, 0.0) + value
        totals = [v for k, v in years.items() if v > 0]
        if len(totals) > 3:
            mean = sum(totals) / len(totals)
            variance = sum((t - mean) ** 2 for t in totals) / len(totals)
            out["rainfall_variability"] = _slot(
                round((variance**0.5) / mean, 3),
                "coefficient_of_variation",
                "Open-Meteo ERA5 archive",
                0.8,
            )
    if temp:
        out["mean_temperature"] = _slot(
            round(sum(temp) / len(temp), 1), "celsius", "Open-Meteo ERA5 archive", 0.85
        )
    # Crude aridity index: P / PET, with PET approximated by a temperature-based
    # Thornthwaite-style proxy. Flagged as modelled, not measured.
    if rain and temp:
        mean_temp = sum(temp) / len(temp)
        annual_rain = sum(rain) / (len(rain) / 365.25)
        pet_proxy = max(200.0, 58.93 * mean_temp - 55.0) * 2.4
        out["aridity_index"] = {
            "value": round(annual_rain / pet_proxy, 3),
            "unit": "ratio_P_over_PET",
            "provenance": "modelled",
            "confidence": 0.5,
            "source": "Temperature-based PET proxy from Open-Meteo normals",
        }
    return out


async def fetch_gbif(client: httpx.AsyncClient, lat: float, lon: float, radius_km: float) -> dict:
    """Observed species richness from GBIF occurrence records.

    This is a real observational baseline, not a model output — which is what
    makes it worth including even though the record density varies wildly by
    region.
    """
    params = {
        "decimalLatitude": f"{lat - radius_km / 111.0},{lat + radius_km / 111.0}",
        "decimalLongitude": f"{lon - radius_km / 96.0},{lon + radius_km / 96.0}",
        "hasCoordinate": "true",
        "limit": 300,
    }
    response = await client.get(GBIF_OCCURRENCE, params=params)
    response.raise_for_status()
    payload = response.json()

    species: set[str] = set()
    kingdoms: dict[str, int] = {}
    for record in payload.get("results", []):
        name = record.get("species")
        if name:
            species.add(name)
        kingdom = record.get("kingdom")
        if kingdom:
            kingdoms[kingdom] = kingdoms.get(kingdom, 0) + 1

    if not species:
        return {}
    return {
        "species_richness_observed": {
            "value": len(species),
            "unit": "species_count",
            "provenance": "measured_api",
            "confidence": 0.6,
            "source": (
                f"GBIF occurrence records within ~{radius_km:g} km "
                f"({payload.get('count', 0)} records indexed)"
            ),
            "detail": kingdoms,
        }
    }


async def fetch_elevation(client: httpx.AsyncClient, lat: float, lon: float) -> dict:
    """Elevation, used only as weak context (not a slope measurement)."""
    response = await client.get(OPEN_METEO_ELEVATION, params={"latitude": lat, "longitude": lon})
    response.raise_for_status()
    elevations = response.json().get("elevation", [])
    if not elevations:
        return {}
    return {"elevation_m": _slot(round(float(elevations[0]), 1), "metres", "Open-Meteo elevation")}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
async def enrich_async(lat: float, lon: float, radius_km: float = 10.0) -> tuple[dict, list[str]]:
    """Run all fetchers concurrently; return (slots, warnings)."""
    slots: dict[str, Any] = {}
    warnings: list[str] = []

    async with httpx.AsyncClient(
        timeout=settings.geo_timeout_seconds,
        headers={"User-Agent": "BioSage/1.0 (biodiversity intelligence prototype)"},
    ) as client:
        tasks = {
            "SoilGrids": fetch_soilgrids(client, lat, lon),
            "Open-Meteo climate": fetch_climate(client, lat, lon),
            "GBIF": fetch_gbif(client, lat, lon, radius_km),
            "Elevation": fetch_elevation(client, lat, lon),
        }
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)

    for name, result in zip(tasks.keys(), results):
        if isinstance(result, Exception):
            warnings.append(f"{name} unavailable ({type(result).__name__}) — slot left empty")
            continue
        slots.update(result)

    return slots, warnings


def enrich(lat: float, lon: float, radius_km: float = 10.0) -> tuple[dict, list[str]]:
    """Synchronous wrapper — safe to call from Streamlit and LangGraph nodes."""
    if not settings.enable_geo_enrichment:
        return {}, ["Geo-enrichment disabled by configuration"]
    try:
        return asyncio.run(enrich_async(lat, lon, radius_km))
    except RuntimeError:
        # Already inside an event loop (e.g. FastAPI): use a dedicated loop.
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(enrich_async(lat, lon, radius_km))
        finally:
            loop.close()
    except Exception as exc:  # pragma: no cover
        return {}, [f"Geo-enrichment failed: {exc}"]
