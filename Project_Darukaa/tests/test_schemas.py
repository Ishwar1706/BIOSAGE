"""
Tests for the output contract.

These are the tests that prove the hackathon brief is enforced STRUCTURALLY
rather than requested politely in a prompt.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import (
    Citation,
    MetricImpact,
    Recommendation,
    SiteProfileIn,
    confidence_label,
)


def _impact(metric: str) -> MetricImpact:
    return MetricImpact(
        metric=metric, display_name=metric, family="soil",
        direction="increase", magnitude_low=10, magnitude_high=25,
    )


def _citation() -> Citation:
    return Citation(source="FAO Recarbonizing Global Soils", publisher="FAO", year=2021)


def _valid_kwargs(**overrides) -> dict:
    base = dict(
        title="Sow a staggered-bloom perennial strip on the south margin",
        what_to_do=(
            "Sow a 3 m wide strip along the southern boundary with three native "
            "species chosen so their bloom windows do not overlap, covering "
            "February through October, at 8 kg per hectare before the first rains."
        ),
        why_it_works=(
            "Pollinator populations are limited by the longest forage gap rather "
            "than by peak nectar, so closing the gap removes the bottleneck."
        ),
        impacted_metrics=[
            _impact("floral_resource_continuity"),
            _impact("pollinator_abundance"),
            _impact("plant_species_richness"),
        ],
        confidence=0.78,
        citations=[_citation()],
    )
    base.update(overrides)
    return base


def test_a_well_formed_recommendation_validates():
    assert Recommendation(**_valid_kwargs()).confidence == 0.78


def test_fewer_than_three_metrics_is_rejected():
    """The brief: 'no single-variable answers'."""
    with pytest.raises(ValidationError, match="metrics"):
        Recommendation(**_valid_kwargs(impacted_metrics=[_impact("soil_organic_carbon")]))


def test_two_metrics_is_still_rejected():
    with pytest.raises(ValidationError):
        Recommendation(
            **_valid_kwargs(
                impacted_metrics=[_impact("soil_organic_carbon"), _impact("soil_ph")]
            )
        )


def test_missing_citation_is_rejected():
    """The brief: every recommendation must reference a study or dataset."""
    with pytest.raises(ValidationError, match="citation"):
        Recommendation(**_valid_kwargs(citations=[]))


def test_generic_advice_is_rejected():
    """The brief explicitly names 'use sustainable practices' as unacceptable."""
    with pytest.raises(ValidationError, match="generic"):
        Recommendation(
            **_valid_kwargs(
                title="Improve the land",
                what_to_do="Use sustainable practices on the farm.",
            )
        )


def test_generic_phrase_allowed_inside_a_detailed_action():
    """The filter targets empty advice, not the incidental use of a phrase."""
    detailed = (
        "Improve soil health by applying 6 t/ha of composted farmyard manure "
        "before the monsoon, incorporated to 10 cm, then sowing cowpea at "
        "25 kg/ha into the residual moisture in the same fortnight."
    )
    assert Recommendation(**_valid_kwargs(what_to_do=detailed))


def test_confidence_must_be_a_probability():
    with pytest.raises(ValidationError):
        Recommendation(**_valid_kwargs(confidence=1.4))


def test_confidence_labels_follow_ipcc_calibrated_language():
    assert confidence_label(0.95) == "virtually certain"
    assert confidence_label(0.80) == "very likely"
    assert confidence_label(0.70) == "likely"
    assert confidence_label(0.50) == "medium confidence"
    assert confidence_label(0.10) == "very low confidence"


def test_metric_impact_renders_direction_arrows():
    assert "↑" in _impact("soil_organic_carbon").as_text()
    down = MetricImpact(
        metric="soil_erosion_rate", display_name="Erosion", family="soil",
        direction="decrease", magnitude_low=30, magnitude_high=60,
    )
    assert "↓" in down.as_text()


def test_site_profile_accepts_shorthand_scalars():
    """Users send {"soil_organic_carbon": 0.3}; we upgrade it to a full slot."""
    profile = SiteProfileIn(slots={"soil_organic_carbon": 0.3})
    slot = profile.slots["soil_organic_carbon"]
    assert slot["value"] == 0.3
    assert slot["provenance"] == "user_stated"


def test_site_profile_preserves_explicit_provenance():
    profile = SiteProfileIn(
        slots={
            "soil_organic_carbon": {
                "value": 0.42, "unit": "percent",
                "provenance": "measured_api", "confidence": 0.7,
            }
        }
    )
    assert profile.slots["soil_organic_carbon"]["provenance"] == "measured_api"


def test_coordinates_are_range_checked():
    with pytest.raises(ValidationError):
        SiteProfileIn(latitude=120.0, longitude=0.0)
