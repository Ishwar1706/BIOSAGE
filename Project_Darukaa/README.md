# 🌿 BioSage — AI Biodiversity Intelligence System

> An environmental reasoning system for land management decisions.
> It separates **reasoning** (a curated causal knowledge graph) from
> **language** (an LLM that writes up conclusions already computed) — so the
> advice is traceable, multi-variable and cited rather than fluent and vague.

---

## Table of contents

1. [What this is, and the design thesis](#1-what-this-is-and-the-design-thesis)
2. [Architecture](#2-architecture)
3. [Quick start — VS Code Codespaces](#3-quick-start--vs-code-codespaces)
4. [Full installation guide with links](#4-full-installation-guide-with-links)
5. [Complete flow: user input → final output, with a worked example](#5-complete-flow-user-input--final-output-with-a-worked-example)
6. [Every file explained](#6-every-file-explained)
7. [Database schema](#7-database-schema)
8. [The knowledge base](#8-the-knowledge-base)
9. [API reference](#9-api-reference)
10. [Testing and evaluation](#10-testing-and-evaluation)
11. [CI/CD](#11-cicd)
12. [Configuration reference](#12-configuration-reference)
13. [Design decisions and trade-offs](#13-design-decisions-and-trade-offs)
14. [Troubleshooting](#14-troubleshooting)
15. [Pre-submission checklist](#15-pre-submission-checklist)

---

## 1. What this is, and the design thesis

The obvious way to build this is: chunk some FAO PDFs → embed them → retrieve on
the user's question → let the LLM write advice. That approach fails the actual
requirement, because **the LLM does the reasoning and the knowledge base only
decorates it**. You get fluent text with citations stapled on, and no way to
tell whether the recommendation follows from the evidence or from the model's
priors.

BioSage holds **two kinds of knowledge**, and uses them for two different jobs:

| Knowledge type | Stored as | Used to |
|---|---|---|
| **Unstructured evidence** | `documents` → `chunks` + embeddings | *ground and cite* |
| **Structured causal knowledge** | `metrics` + `metric_relations` (a DAG) + `interventions` + `intervention_effects` | *reason* |

The consequences:

- **Multi-metric reasoning is graph traversal**, not a prompt instruction.
  "No single-variable answers" is satisfied because a recommendation's
  justification literally *is* a path through the causal graph.
- **Non-obviousness is emergent.** The ranker scores interventions by the
  *leverage* of the metrics they move — total downstream influence on the
  user's goals. The winner is frequently two or three hops upstream of the
  symptom the user reported, which is what makes the advice non-obvious.
- **Confidence is computed, not invented.** A weighted formula over evidence
  tier, effect confidence, context match and input provenance.
- **The LLM is at the edges.** It parses messy input, phrases questions, and
  writes prose around numbers it is not allowed to change.

You can verify the last point directly: the test suite runs the entire
reasoning pipeline with a *stub* LLM and still asserts that recommendations are
correct, eligible, multi-metric and cited. If the model were doing the
thinking, those tests would fail.

### Requirement coverage

| Brief requirement | Where it lives |
|---|---|
| Retrievable knowledge layer | `app/knowledge/retriever.py` — hybrid dense + sparse + structured, RRF-fused |
| Soil / land use / biodiversity / climate / human impact | 41 metrics across 6 families in `seed/metrics.yaml` |
| Clarifying questions | `gap_analyzer_node` (deterministic, information-gain ranked) + `clarify_node` |
| Multi-turn memory | `site_profiles.slots` + `load_session_state()`; intake **merges**, never replaces |
| Evidence-backed recommendations | `evidence_links` pre-computed at ingest; enforced by `Recommendation` validators |
| Multi-metric reasoning (≥3 variables) | `causal_graph.find_pathways()`; enforced by a Pydantic validator that *rejects* <3 |
| Text + JSON input | `/api/v1/chat` and `/api/v1/analyze`; both UI tabs |
| Geo input (bonus) | `/api/v1/analyze/geo` + `app/services/geo.py` (SoilGrids, Open-Meteo, GBIF) |
| Time horizon + confidence | Every `MetricImpact` carries a horizon; `compute_confidence()` + IPCC calibrated labels |
| No generic advice | `BANNED_GENERIC_PHRASES` filter + a 25-word minimum on actionable detail |

---

## 2. Architecture

```
                         ┌──────────────────────────────────────┐
   free text ───────────►│                                      │
   JSON profile ────────►│          FastAPI  /  Streamlit       │
   lat,lon ─────────────►│                                      │
                         └──────────────────┬───────────────────┘
                                            │
                    ┌───────────────────────▼────────────────────────┐
                    │              LangGraph agent                   │
                    │                                                │
                    │  intake ──► geo_enrich ──► gap_analyzer        │
                    │                                 │              │
                    │           ┌─────────────────────┴──────┐       │
                    │      (gaps)│                     (ok)  │       │
                    │            ▼                           ▼       │
                    │         clarify              causal_reasoner   │
                    │            │                           │       │
                    │            │                       matcher     │
                    │            │                           │       │
                    │            │                      retriever    │
                    │            │                           │       │
                    │            │            ┌──────► synthesizer   │
                    │            │            │            │         │
                    │            │     (retry)│            ▼         │
                    │            │            └───────  verifier     │
                    │            │                           │       │
                    │            └──────────┬────────────────┘       │
                    │                       ▼                        │
                    │                  memory_writer                 │
                    └───────────────────────┬────────────────────────┘
                                            │
        ┌───────────────────────────────────┼───────────────────────────────┐
        ▼                                   ▼                               ▼
┌───────────────┐              ┌────────────────────────┐        ┌──────────────────┐
│ EVIDENCE      │              │ KNOWLEDGE              │        │ SESSION          │
│ documents     │◄─evidence───►│ metrics                │        │ sessions         │
│ chunks+vector │   _links     │ metric_relations (DAG) │        │ site_profiles    │
│               │              │ interventions          │        │ messages+trace   │
│               │              │ intervention_effects   │        │                  │
│               │              │ eligibility_rules      │        │                  │
└───────────────┘              └────────────────────────┘        └──────────────────┘
        PostgreSQL + pgvector   (or SQLite + numpy/BM25 fallback)
```

### Tech stack and why

| Layer | Choice | Rationale |
|---|---|---|
| LLM | Groq `openai/gpt-oss-120b` | The constraint for this build. Fast inference; `app/llm.py` wraps it so swapping providers is a one-file change. |
| Orchestration | LangGraph | The verifier→synthesizer **retry loop is cyclic**. A linear chain (LCEL) cannot express it. |
| Vector store | PostgreSQL + pgvector | One database for vectors *and* relational knowledge, so a single query can join a chunk to the intervention effect it supports. Separate vector DBs make that join impossible. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, local | **Groq has no embeddings endpoint.** Local inference removes the dependency entirely. 384-d, ~90 MB, CPU-fine. |
| Causal reasoning | networkx | The graph is small (41 nodes, 76 edges); in-memory traversal is microseconds. |
| Validation | Pydantic v2 | The brief's requirements are encoded as **validators**, so violating output cannot be serialised. |
| UI | Streamlit | Required for this build. |

---

## 3. Quick start — VS Code Codespaces

**Fastest path — no Docker, running in about three minutes.**

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create your config
cp .env.example .env

# 3. Add your Groq API key to .env  (free: https://console.groq.com/keys)
#    Open .env and set:  GROQ_API_KEY=gsk_your_actual_key

# 4. Build the knowledge base (~30s; first run downloads the embedding model)
python scripts/seed_kb.py --reset

# 5. Launch
streamlit run ui/streamlit_app.py
```

Codespaces will pop a toast saying *"Your application running on port 8501 is
available"* — click **Open in Browser**. If you miss it, go to the **PORTS**
tab at the bottom of VS Code and click the globe icon next to 8501.

> The default `.env` uses **SQLite**, so nothing else needs installing.
> For the PostgreSQL + pgvector path (what you'd demo for a backend role), see
> [§4.4](#44-postgresql--pgvector-the-production-path).

**Verify it worked** before you touch the UI:

```bash
pytest tests/ -q          # expect: 68 passed
python eval/run_eval.py   # expect: eligibility_precision 1.0, citation_coverage 1.0
```

---

## 4. Full installation guide with links

### 4.1 Prerequisites

| Tool | Version | Link | Needed for |
|---|---|---|---|
| Python | 3.11+ | https://www.python.org/downloads/ | everything (pre-installed in Codespaces) |
| Groq API key | free tier | https://console.groq.com/keys | the LLM layer |
| Docker | 24+ | https://docs.docker.com/get-docker/ | *optional* — only for PostgreSQL |
| Git | any | https://git-scm.com/downloads | cloning (pre-installed in Codespaces) |

Check what you have:

```bash
python --version    # need 3.11 or newer
docker --version    # optional
```

### 4.2 Getting a Groq API key

1. Go to **https://console.groq.com** and sign up (free, no card).
2. Open **https://console.groq.com/keys**.
3. Click **Create API Key**, name it `biosage`, copy the value — it starts with
   `gsk_` and is shown **only once**.
4. Paste it into `.env`:
   ```
   GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx
   GROQ_MODEL=openai/gpt-oss-120b
   ```

Model docs: https://console.groq.com/docs/models

### 4.3 Installing dependencies

```bash
pip install -r requirements.txt
```

If `sentence-transformers` is slow, that's PyTorch (~800 MB). Two ways out:

```bash
# Option A — wait it out (recommended; best retrieval quality)

# Option B — skip it entirely and use the deterministic hash embedder.
#            Lower retrieval quality, but zero download and no torch.
#            In .env:  EMBEDDING_BACKEND=hash
```

The hash embedder is a real fallback, not a stub — see
[`app/embeddings.py`](app/embeddings.py). It is what CI uses.

### 4.4 PostgreSQL + pgvector (the production path)

```bash
docker compose up -d db          # starts pgvector/pgvector:pg16
docker compose ps                # confirm it's healthy
```

Then in `.env`, comment the SQLite line and uncomment:

```
DATABASE_URL=postgresql+psycopg://biosage:biosage@localhost:5432/biosage
```

Re-seed against the new database:

```bash
python scripts/seed_kb.py --reset
```

`init_db()` will `CREATE EXTENSION vector`, create an **HNSW** index for
approximate nearest-neighbour search and a **GIN** index for full-text search.
Retrieval automatically switches from numpy/BM25 to native `<=>` and
`ts_rank_cd`. You can confirm which backend is live in the sidebar, or:

```bash
curl localhost:8000/health
```

### 4.5 Running the pieces

```bash
streamlit run ui/streamlit_app.py            # UI        → :8501
uvicorn app.api:app --reload --port 8000     # API       → :8000, docs at /docs
pytest tests/ -v                             # tests
python eval/run_eval.py                      # evaluation
make help                                    # all shortcuts
```

Everything containerised:

```bash
docker compose up        # db + api + ui
```

---

## 5. Complete flow: user input → final output, with a worked example

This section traces **one real request** through every file it touches.

### The input

The user types into the Streamlit chat box:

> *"I have 5 hectares of wheat in a semi-arid area. Soil organic carbon is 0.3%,
> rainfall about 420mm a year, and pollinators have disappeared over the last
> few seasons."*

---

### Step 1 — UI captures the turn
**`ui/streamlit_app.py`** → `st.chat_input()` appends `{role: "user", content: ...}`
to `st.session_state.messages`, then calls `execute(message=...)`, which calls
`run_agent(session_id=..., message=...)`.

### Step 2 — Session rehydration (this is the memory)
**`app/agent/graph.py`** → `run_agent()`
- `ensure_session()` creates or finds the `sessions` row.
- `load_session_state()` reads `site_profiles.slots`, `goals` and the last 10
  `messages`. **Turn 4 begins with everything turns 1–3 established.**
- Prior state is merged with any structured input and passed as the initial
  `AgentState`.

### Step 3 — `intake_node` — free text → structured slots
**`app/agent/nodes.py`**
Sends the message + conversation history + already-known slots to the LLM using
`INTAKE_SYSTEM` from `app/agent/prompts.py`, via `chat_json()` in
**`app/llm.py`** (which strips code fences, strips `<|analysis|>` channels,
extracts the first balanced JSON object, repairs trailing commas, and re-prompts
on failure — `gpt-oss-120b` needs all of this).

Returns:

```json
{
  "slots": {
    "soil_organic_carbon": {"value": 0.3,  "unit": "percent",          "confidence": 0.9},
    "rainfall_annual":     {"value": 420,  "unit": "mm_per_yr",        "confidence": 0.8},
    "crop_diversity":      {"value": 1,    "unit": "effective_species","confidence": 0.9},
    "pollinator_abundance":{"value": 0.2,  "unit": "index_0_1",        "confidence": 0.6}
  },
  "context": {"land_use_type": "cropland", "crop": "wheat"},
  "goals": ["pollinator_abundance", "plant_species_richness", "yield_stability"],
  "area_hectares": 5,
  "region_note": "semi-arid rainfed"
}
```

Note `crop_diversity: 1` — the model inferred monoculture from "wheat". These
are **merged** into existing slots, never substituted.

### Step 4 — `geo_enrich_node`
No coordinates given, so this is a no-op. Had the user used the **Coordinates**
tab, **`app/services/geo.py`** would concurrently hit SoilGrids, Open-Meteo and
GBIF, tagging each result `provenance: "measured_api"` — which then lowers or
raises the final confidence score. Each API is independently try/except'd; a
dead API leaves a gap, and a gap becomes a question.

### Step 5 — `gap_analyzer_node` — ask, or answer?
Deliberately **not an LLM call**. Asked "what's missing?", a model lists
everything. Instead:

```
score = information_value × (1 + 0.25 × number_of_eligibility_rules_gated)
```

Profile completeness here is ~0.18 and `land_use_type` is known, so
`needs_clarification = False` → route to reasoning. On an empty profile it
would route to `clarify_node`, which asks **at most two** questions.

### Step 6 — `causal_reasoner_node` — the differentiator
**`app/knowledge/causal_graph.py`**

Deficiency detection against `degraded_below` / `degraded_above` thresholds:

```
Deficient: soil_organic_carbon (0.3 < 0.5)
           crop_diversity      (1   < 2)
           pollinator_abundance(0.2 < 0.35)
```

`leverage_scores(goals)` — for every metric, the summed strength of its
strongest path to each goal:

```
plant_species_richness   2.05
drought_resilience       1.73
pollinator_abundance     1.50
crop_diversity           1.47
water_holding_capacity   1.38
```

`find_pathways(deficient, goals)` — bounded simple paths, ranked by the
**product** of edge strengths:

```
[0.623, 18mo]  crop_diversity → floral_resource_continuity → pollinator_abundance
[0.550, 24mo]  crop_diversity → yield_stability
[0.415, 60mo]  soil_organic_carbon → water_holding_capacity → drought_resilience → yield_stability
[0.390, 48mo]  soil_organic_carbon → soil_microbial_diversity → plant_species_richness
```

**This is the reasoning.** The chain
`crop_diversity → floral_resource_continuity → pollinator_abundance` is why the
system will recommend rotation diversification for a *pollinator* problem — a
link a keyword search over "pollinator" would never surface.

### Step 7 — `matcher_node` — eligibility then ranking
**`app/knowledge/scoring.py`**

1. **Eligibility** (`check_eligibility`) evaluates JSON predicates from
   `eligibility_rules`. At 420 mm rainfall, `alley_cropping` (requires ≥700 mm)
   is **excluded** — the tree–crop water competition would make it actively bad
   advice. `silvopasture` is excluded because land use is cropland, not pasture.
   *Unknown values do not disqualify* — they become clarifying questions.

2. **Scoring**:
   ```
   score = Σ_effects [ leverage(metric) × normalised_magnitude
                       × effect_confidence × horizon_weight ]
           × feasibility_penalty(cost, labour)
           × context_match
   ```

3. **Dedup by `mechanism_class`** so the output is a portfolio, not three
   synonyms of one idea.

Result:

```
2.285  conf=0.87  crop_rotation_diversification
1.815  conf=0.85  staggered_bloom_strips
1.716  conf=0.92  legume_cover_cropping
1.310  conf=0.76  ipm_pesticide_reduction
```

Confidence from `compute_confidence()`:

```
0.40 × evidence_tier + 0.25 × effect_confidence + 0.20 × context_match
     + 0.15 × source_agreement − 0.20 × input_uncertainty
```

### Step 8 — `retriever_node` — hybrid RAG
**`app/knowledge/retriever.py`** runs three legs and fuses them with
**Reciprocal Rank Fusion** (`score = Σ 1/(k + rank)`, k=60). RRF rather than
score normalisation because the three legs produce incomparable scales — ranks
are comparable, scores are not.

| Leg | PostgreSQL | SQLite | Catches |
|---|---|---|---|
| Dense | pgvector `<=>` + HNSW | numpy dot product | semantic similarity |
| Sparse | `ts_rank_cd` + GIN | BM25 (rank_bm25) | exact terms: "Faidherbia", "vetiver", "GSOCseq" |
| **Structured** | SQL join on `evidence_links` | same | the curated citation the claim **already owns** |

The structured leg is weighted 2× and needs **no query at all**. This is the
difference between a knowledge system and a search box.

```
Retrieval backend: sqlite+numpy/bm25   dense=20 sparse=12 structured=4
  [STRUCT 0.0638] pollinator_forage_meta :: Effect of sown flower resources
  [STRUCT 0.0328] diversification_meta   :: Soil biology
  [search 0.0323] pollinator_forage_meta :: Interaction with pesticide exposure
```

### Step 9 — `synthesizer_node` — prose only
The LLM receives the site, the diagnosis inputs, the causal pathways, the
**already-chosen and already-ranked** candidates with their quantified effects,
and the evidence chunks. `SYNTHESIS_SYSTEM` forbids it from introducing any
intervention not in the candidate list, and from stating any magnitude not in
the effects list. It writes `what_to_do`, `why_it_works` and `caveats`.

### Step 10 — `verifier_node` — two-layer gate
**Deterministic** (`app/schemas.py` validators) — a recommendation is *dropped*
if it has <3 impacted metrics, zero citations, matches a banned generic phrase,
or has fewer than 25 words of actionable detail. Numbers are re-injected from
the knowledge base, so a model that drifted on a figure cannot corrupt output.

**LLM review** checks faithfulness of prose to the supplied evidence.

On failure, the **cyclic edge** returns to `synthesizer` with structured
feedback, up to `MAX_VERIFIER_RETRIES`. This is why LangGraph and not a chain.

### Step 11 — `memory_writer_node`
Persists the updated `site_profiles.slots`, both `messages`, and the full
reasoning `trace` (deficient metrics, candidate keys, pathway strings, verifier
report, retrieval backend).

### Step 12 — Render

The UI shows a recommendation card, and below it a **Reasoning trace** panel
with four tabs: causal pathways, evidence retrieval (curated vs searched hits
badged separately), verification (what was rejected and why), and site state.

Abbreviated output:

> **1. Multi-species rotation with a deep-rooted break crop**
> *Medium term (1–3 yr) · very likely (87%) · 5 metrics affected*
>
> **What to do** — Replace the continuous wheat with a four-phase rotation
> including at least one deep-rooted non-cereal break crop, sown on the
> 5 ha block ahead of the coming season…
>
> **Why it works** — Species with different phenologies fill the nectar and
> pollen gaps that a single-crop bloom window leaves open…
>
> **Why this isn't the obvious answer** — The break crop's rooting depth
> matters more than its identity. A rotation of three shallow-rooted species
> delivers a fraction of the structural benefit of one deep-rooted phase…
>
> | Metric | Change |
> |---|---|
> | Crop diversity | ↑ 100–250 % |
> | Natural pest control | ↑ 20–50 % |
> | Floral resource continuity | ↑ 15–40 % |
> | Soil microbial diversity | ↑ 10–30 % |
> | Yield stability | ↑ 8–22 % |
>
> **Causal chain**
> `crop_diversity ──▶ floral_resource_continuity` *(0.76)*
> ↳ Species with different phenologies fill the nectar and pollen gaps…
> `floral_resource_continuity ──▶ pollinator_abundance` *(0.82)*
> ↳ Pollinator populations are limited by the longest forage gap in the season…
>
> **Citations** — Science Advances (2020), *Crop diversification effects…*;
> J. Applied Ecology (2021), *Flower strips, forage continuity…*

Note what the system did: the user reported a **pollinator** problem, and the
top recommendation is a **rotation** change — reached by traversing two causal
hops, not by matching the word "pollinator".

---

## 6. Every file explained

### Root

| File | Purpose |
|---|---|
| `requirements.txt` | Python dependencies, grouped and commented by layer. |
| `.env.example` | Annotated config template. Copy to `.env`. Documents both DB paths. |
| `.gitignore` | Excludes `.env`, `*.db`, caches, model downloads. |
| `Dockerfile` | Single slim image serving both API and UI; pre-downloads the embedding model. |
| `docker-compose.yml` | `db` (pgvector/pg16) + `api` + `ui`. Usually you only need `db`. |
| `Makefile` | Shortcuts: `make seed`, `make ui`, `make test`, `make eval`, `make lint`. |
| `ruff.toml` | Lint config. Per-directory ignores where `sys.path` setup must precede imports. |
| `README.md` | This file. |

### `app/` — core application

| File | Purpose |
|---|---|
| `__init__.py` | Package marker, version string. |
| **`config.py`** | Single `settings` object from env vars. The `is_postgres` property drives every backend branch in the codebase — embedding column type, retrieval implementation, index creation. |
| **`models.py`** | SQLAlchemy ORM for all 11 tables across three layers. The `embedding` column is pgvector `VECTOR` on Postgres and `LargeBinary` on SQLite, chosen at import time. |
| **`db.py`** | Engine, session factory, `init_db()` (creates the vector extension, HNSW and GIN indexes), `reset_db()`, `session_scope()` context manager. |
| **`embeddings.py`** | `LocalEmbedder` (sentence-transformers) and `HashEmbedder` (deterministic, no download). `get_embedder()` falls back gracefully so startup never hard-fails. Plus vector⇄bytes helpers for SQLite. |
| **`schemas.py`** | Pydantic contracts. **This is where the brief is enforced structurally** — validators reject <3 metrics, zero citations and generic phrasing. Also `confidence_label()` → IPCC calibrated language. |
| **`llm.py`** | Groq wrapper. `chat()`, `chat_json()`, and `parse_json_loose()` — fence stripping, analysis-channel stripping, balanced-brace extraction, trailing-comma repair, repair re-prompt. Nothing else in the codebase imports `langchain_groq`. |
| **`api.py`** | FastAPI: `/health`, `/api/v1/chat`, `/analyze`, `/analyze/geo`, `/sessions/{id}`, and `/kb/*` endpoints that make the knowledge layer directly inspectable. |

### `app/knowledge/` — the reasoning substrate

| File | Purpose |
|---|---|
| **`ingest.py`** | Loads the four seed sources, chunks corpus markdown on `##` headings (semantic coherence over fixed token counts), batch-embeds, and — crucially — `build_evidence_links()` matches every effect and causal edge to the best chunk *within its declared source document*. This is the pre-computed citation. |
| **`causal_graph.py`** | networkx DiGraph. `find_pathways()` (product-of-strengths ranking), `leverage_scores()` (total downstream influence on goals — the non-obviousness engine), `downstream()`, `to_dict()`. Cached per process. |
| **`scoring.py`** | `check_eligibility()` (JSON predicates; unknowns don't disqualify — a deliberate choice), `compute_confidence()` (the weighted formula), `score_interventions()`, `dedupe_by_mechanism()`. |
| **`retriever.py`** | Three-leg hybrid retrieval fused by RRF, with parallel Postgres and SQLite implementations for the dense and sparse legs. |

### `app/services/`

| File | Purpose |
|---|---|
| **`geo.py`** | Concurrent `httpx` fetch from ISRIC SoilGrids v2, Open-Meteo archive + elevation, and GBIF occurrence. Each independently guarded; every slot provenance-tagged. Includes a temperature-based PET proxy for aridity, explicitly flagged `modelled` rather than `measured`. |

### `app/agent/` — orchestration

| File | Purpose |
|---|---|
| **`state.py`** | `AgentState` TypedDict — the object flowing through every node. |
| **`prompts.py`** | Four system prompts (intake, clarify, synthesis, verifier). Each forbids the model from introducing content the knowledge layer didn't supply. |
| **`nodes.py`** | All nine nodes. `intake_node` merges rather than replaces (= multi-turn memory). `gap_analyzer_node` is deterministic and information-gain ranked. `verifier_node` implements the two-layer gate. |
| **`graph.py`** | LangGraph assembly including the cyclic verifier→synthesizer retry edge. Public entry points `run_agent()`, `ensure_session()`, `load_session_state()`. |

### `seed/` — the knowledge base as data

| File | Contents |
|---|---|
| **`metrics.yaml`** | 41 metrics across 6 families, with degradation thresholds and information values. |
| **`relations.yaml`** | 76 causal edges, each with strength, lag, a prose mechanism (surfaced verbatim to the user) and evidence keys. |
| **`interventions.yaml`** | 26 interventions, 114 quantified effects, eligibility predicates, `mechanism_class` dedup keys, and a `non_obvious_note` per intervention. |
| **`corpus/*.md`** | 19 evidence documents with YAML front-matter (publisher, year, evidence tier, URL). Chunked on `##` headings. |

### `ui/`

| File | Purpose |
|---|---|
| **`streamlit_app.py`** | Four input tabs (chat / structured form / raw JSON / coordinates) plus a knowledge-base browser. Live site profile in the sidebar with provenance icons. Recommendation cards + a four-tab reasoning trace panel. `@st.cache_resource` for the DB, `st.status` for pipeline narration. |

### `scripts/`, `eval/`, `tests/`

| File | Purpose |
|---|---|
| `scripts/seed_kb.py` | Builds the KB. `--reset` drops first. Prints ingestion stats and fails loudly on an empty corpus. |
| `eval/golden_set.jsonl` | 20 site profiles with expected and forbidden interventions. |
| `eval/run_eval.py` | Scores eligibility precision, expectation recall, multi-variable rate, cross-domain rate, citation coverage, non-obviousness and causal depth. Runs with or without the LLM. |
| `tests/conftest.py` | Temp SQLite + hash embedder. **No network, no API key, no torch.** |
| `tests/test_knowledge_base.py` | KB integrity: every effect cited, every reference resolves, all six domains present. |
| `tests/test_causal_graph.py` | Multi-hop pathways exist, strength = product of edges, leverage prefers upstream hubs. |
| `tests/test_scoring.py` | Eligibility gating, contraindications, unknown-handling, confidence bounds, dedup. |
| `tests/test_retriever.py` | Each leg independently, RRF properties, structured-hit flagging. |
| `tests/test_schemas.py` | The brief-enforcement validators — that <3 metrics and missing citations are *rejected*. |
| `tests/test_agent_smoke.py` | Full graph with a stub LLM: memory persistence, eligibility respected end-to-end, cross-domain coverage. |

---

## 7. Database schema

```sql
-- ===== EVIDENCE LAYER =====
documents(id, key UNIQUE, title, publisher, doc_type, year, url,
          evidence_tier, geo_scope, created_at)

chunks(id, document_id → documents, content, section_path, ordinal,
       embedding VECTOR(384),          -- pgvector; BLOB on SQLite
       token_count)
  -- HNSW index on embedding (vector_cosine_ops)
  -- GIN  index on to_tsvector('english', content)

-- ===== KNOWLEDGE LAYER =====
metrics(id, key UNIQUE, display_name, family, unit,
        typical_min, typical_max, degraded_below, degraded_above,
        information_value, description)

metric_relations(id, source_key, target_key, direction,
                 strength, lag_months, mechanism, confidence)
  -- THE causal DAG. Traversed by causal_graph.py.

interventions(id, key UNIQUE, name, category, description, mechanism,
              mechanism_class,          -- dedup key
              cost_tier, labour_tier, reversibility, min_area_ha,
              non_obvious_note)

intervention_effects(id, intervention_id → interventions, metric_key,
                     direction, magnitude_low, magnitude_high, magnitude_unit,
                     time_horizon, time_to_effect_months, confidence,
                     evidence_note)

eligibility_rules(id, intervention_id → interventions,
                  rule_type,            -- required | preferred | contraindication
                  conditions JSON,      -- {"rainfall_annual": {"min": 700}}
                  note)

evidence_links(id, entity_type, entity_id, chunk_id → chunks,
               citation_text, relevance)
  -- Joins a KNOWLEDGE row to an EVIDENCE chunk. The pre-computed citation.

-- ===== SESSION LAYER =====
sessions(id, created_at, updated_at)

site_profiles(id, session_id → sessions, latitude, longitude, area_hectares,
              region_note,
              slots JSON,               -- the multi-turn memory
              goals JSON, geo_enriched, updated_at)

messages(id, session_id → sessions, role, content,
         trace JSON,                    -- full reasoning trace per turn
         created_at)
```

A `slots` entry always records provenance, which feeds the confidence score:

```json
{
  "soil_organic_carbon": {
    "value": 0.3, "unit": "percent",
    "provenance": "user_stated",       // user_stated | measured_api | modelled | assumed
    "confidence": 0.9, "source": "user"
  }
}
```

---

## 8. The knowledge base

```
41  metrics        across soil, water, land_use, biodiversity, climate, human_impact
76  causal edges   each with strength, lag and a prose mechanism
26  interventions  with mechanism_class dedup keys and non-obvious notes
114 effects        quantified, time-bounded, confidence-weighted
19  documents  →  98 chunks
261 evidence links (every effect and edge carries at least one citation)
```

### ⚠️ On the corpus — read this before citing anything externally

The files in `seed/corpus/` are **curated paraphrased summaries** of published
findings, written for this project. They are **not** reproductions of the source
documents, and each carries a "Note on this file" header saying so plus a URL to
the primary source.

This was a deliberate engineering choice: it makes the repo self-contained,
keeps the chunking semantically clean, and avoids redistributing copyrighted
PDFs. The trade-off is that **magnitudes should be verified against the primary
sources before being used in any real decision or external publication.**

### Replacing the corpus with primary PDFs

The ingest pipeline is source-agnostic. To swap in real documents:

1. Drop PDFs into `seed/corpus_pdf/`.
2. Extract to markdown, preserving `##` section headings:
   ```bash
   pip install pymupdf4llm
   python -c "import pymupdf4llm; open('seed/corpus/x.md','w').write(pymupdf4llm.to_markdown('seed/corpus_pdf/x.pdf'))"
   ```
3. Add YAML front-matter (`key`, `title`, `publisher`, `year`, `evidence_tier`,
   `url`) matching the `evidence:` keys already referenced in
   `relations.yaml` / `interventions.yaml`.
4. `python scripts/seed_kb.py --reset`

Nothing in the code changes. `evidence_links` rebuild automatically.

### Extending the knowledge base

- **New metric** → add to `seed/metrics.yaml`, then at least one edge in
  `relations.yaml` (an unconnected metric can never be reasoned about).
- **New intervention** → add to `seed/interventions.yaml` with ≥3 effects, ≥1
  eligibility rule, a `mechanism_class`, and evidence keys that exist in the
  corpus. `tests/test_knowledge_base.py` enforces all of this.
- Re-seed and re-run `pytest` — the integrity tests will catch dangling
  references immediately.

---

## 9. API reference

Interactive docs at **http://localhost:8000/docs**.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Status, active DB backend, whether the KB is loaded |
| `POST` | `/api/v1/chat` | Free-text turn with multi-turn memory |
| `POST` | `/api/v1/analyze` | Structured JSON site profile |
| `POST` | `/api/v1/analyze/geo` | Coordinates only — data fetched live |
| `GET` | `/api/v1/sessions/{id}` | Accumulated profile + history |
| `GET` | `/api/v1/kb/stats` | Knowledge base counts by layer |
| `GET` | `/api/v1/kb/graph` | The causal DAG as nodes + edges |
| `POST` | `/api/v1/kb/search` | Raw hybrid retrieval (proves RAG independently) |
| `GET` | `/api/v1/interventions/{key}` | Full knowledge record with citations |

```bash
curl -X POST localhost:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{
    "slots": {"soil_organic_carbon": 0.3, "rainfall_annual": 420, "crop_diversity": 1},
    "goals": ["pollinator_abundance", "yield_stability"],
    "area_hectares": 5
  }'
```

---

## 10. Testing and evaluation

```bash
pytest tests/ -v                  # 68 tests
pytest tests/test_scoring.py -v   # one module
```

The suite needs **no network, no API key and no torch** — temp SQLite plus the
deterministic hash embedder, with the LLM stubbed. That is the point: it proves
the reasoning core is correct *independently of the model provider*.

```bash
python eval/run_eval.py                    # deterministic core, no LLM
python eval/run_eval.py --with-llm         # full agent (uses your Groq quota)
python eval/run_eval.py --json results.json
```

Current results on the 20-case golden set (deterministic core):

| Metric | Score | Meaning |
|---|---|---|
| `eligibility_precision` | **1.00** | never recommended something the site conditions forbid |
| `citation_coverage` | **1.00** | every recommendation carries ≥1 citation |
| `multi_variable_rate` | **1.00** | every recommendation touches ≥3 metrics |
| `non_obvious_rate` | **1.00** | every recommendation carries a non-obvious rationale |
| `cross_domain_rate` | **0.99** | touches ≥2 metric families |
| `expectation_recall` | **0.85** | an expected intervention appeared in the top 4 |
| `mean_confidence` | 0.83 | |

`expectation_recall` is 0.85, not 1.00 — three cases rank the expected
intervention just outside the top four. That is a genuine ranking limitation,
not a bug, and it is left visible rather than tuned away. Raising
`MAX_RECOMMENDATIONS` to 6 recovers all three, at the cost of a longer answer.

---

## 11. CI/CD

`.github/workflows/ci.yml` runs on every push and PR:

1. **Lint** — `ruff check` across `app`, `ui`, `scripts`, `eval`, `tests`.
2. **Test** — the full suite against SQLite with `EMBEDDING_BACKEND=hash`, so
   CI needs no model download, no API key and finishes in under a minute.
3. **Evaluate** — seeds the KB and runs the harness, so a knowledge-base
   regression fails the build, not just a code regression.
4. **Build** — `docker build` in a parallel job.

To extend for deployment (GCP, matching the JD): add a `deploy` job gated on
`github.ref == 'refs/heads/main'` that authenticates with
`google-github-actions/auth`, pushes the image to Artifact Registry and calls
`gcloud run deploy`. Cloud SQL for PostgreSQL supports `pgvector`, so
`DATABASE_URL` is the only thing that changes.

---

## 12. Configuration reference

| Variable | Default | Notes |
|---|---|---|
| `GROQ_API_KEY` | — | Required. https://console.groq.com/keys |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | |
| `LLM_TEMPERATURE` | `0.2` | Low: this is analysis, not creative writing |
| `DATABASE_URL` | `sqlite:///./biosage.db` | Switch to `postgresql+psycopg://…` for pgvector |
| `EMBEDDING_BACKEND` | `local` | `local` (sentence-transformers) or `hash` (no download) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Change `EMBEDDING_DIM` to match if you swap it |
| `EMBEDDING_DIM` | `384` | Must match the model |
| `RETRIEVAL_TOP_K` | `5` | Chunks passed to synthesis |
| `RRF_K` | `60` | RRF smoothing constant |
| `MAX_CAUSAL_DEPTH` | `4` | Max hops in pathway search |
| `MIN_PATH_STRENGTH` | `0.12` | Prunes over-attenuated chains |
| `MIN_METRICS_PER_RECOMMENDATION` | `3` | The "no single-variable answers" gate |
| `MAX_RECOMMENDATIONS` | `4` | |
| `MAX_VERIFIER_RETRIES` | `2` | Synthesis retry budget |
| `ENABLE_GEO_ENRICHMENT` | `true` | Set false to run fully offline |

---

## 13. Design decisions and trade-offs

**Why a causal graph instead of letting the LLM reason?**
Because the brief asks for multi-metric reasoning with traceable justification.
A model asked to "consider at least three variables" will *mention* three
variables. A graph traversal *is* the multi-variable reasoning, and the path it
took can be displayed. It is also testable, which model reasoning is not.

**Why are unknown values allowed to pass eligibility?**
Disqualifying on unknowns would silently hide most of the catalogue on a sparse
profile, and the user would never learn why. Instead unknowns are recorded and
fed to the clarifying-question ranker — the correct place for them.

**Why is confidence computed rather than asked for?**
Models are poorly calibrated on self-reported confidence. A formula over
evidence tier, effect confidence, context match and input provenance is
auditable and moves for reasons you can point at.

**Why dedupe by mechanism class?**
Without it the top four collapse into near-synonyms of one idea. The
`mechanism_class` key forces a portfolio of genuinely different levers.

**Why SQLite *and* PostgreSQL?**
PostgreSQL + pgvector is the production target and what the role calls for.
SQLite exists so that a reviewer can clone the repo and have it running in
three minutes without Docker. The abstraction cost is about 40 lines.

**Known limitations**
- The corpus is paraphrased summaries, not primary PDFs (see §8).
- Causal edge strengths are expert-elicited estimates, not meta-analytic
  effect sizes. They encode direction and rough magnitude reliably; treat the
  decimals as ordinal, not cardinal.
- Eligibility rules are coarse. A real deployment would add soil texture class,
  frost risk and market access.
- No spatial reasoning beyond point queries — no field geometry or neighbour
  landscape context.

---

## 14. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `LLMNotConfigured` | No API key | Add `GROQ_API_KEY` to `.env` |
| Sidebar: "Knowledge base is empty" | Not seeded | `python scripts/seed_kb.py --reset` |
| First run hangs on "Connecting…" | Downloading the embedding model (~90 MB) | Wait, or set `EMBEDDING_BACKEND=hash` |
| `ModuleNotFoundError: app` | Running from the wrong directory | Run from the repo root |
| `could not connect to server: 5432` | Postgres not running | `docker compose up -d db`, or switch `DATABASE_URL` back to SQLite |
| `extension "vector" is not available` | Plain `postgres` image | Use `pgvector/pgvector:pg16` (already in `docker-compose.yml`) |
| Port 8501 not opening in Codespaces | Forwarding not triggered | **PORTS** tab → globe icon next to 8501 |
| `LLM did not return parseable JSON` | Model drift under load | It already retries twice; lower `LLM_TEMPERATURE` or retry |
| Tests fail with a stale schema | Old SQLite file | `rm /tmp/biosage_test.db` and re-run |

---

## 15. Pre-submission checklist

Work through this before you push the final repo and submit the `.docx`.

### A. Secrets and local artefacts — do these first

- [ ] **`.env` is not committed.** `git ls-files | grep -x .env` must return
      nothing. If it does: `git rm --cached .env` and rewrite history if it was
      ever pushed. A leaked `gsk_` key is the one mistake that is genuinely hard
      to walk back — rotate it at https://console.groq.com/keys if in doubt.
- [ ] `.env.example` still contains the placeholder `gsk_replace_me`, not a real key.
- [ ] `rm -f biosage.db ci.db` — no local database in the repo.
- [ ] `find . -name __pycache__ -exec rm -rf {} +` and remove `.pytest_cache/`,
      `.ruff_cache/`.
- [ ] `eval/results/` and any `results.json` removed.

### B. Make it yours

- [ ] Replace `docker-compose.yml` credentials (`biosage/biosage`) if you deploy
      anywhere public.
- [ ] Add your name, the repo URL and a licence to this README's header.
- [ ] Set the correct repo URL in the `.docx` submission.
- [ ] Update the deployed demo URL once it's live.
- [ ] Sanity-check that the git author on your commits is the identity you want
      associated with the submission (`git log --format='%an <%ae>' | sort -u`).
      Codespaces sometimes defaults to a different account than you expect.

### C. Verify the claims this README makes

Don't submit numbers you haven't re-run:

- [ ] `pytest tests/ -q` → confirm the test count in §10 matches reality.
- [ ] `python eval/run_eval.py` → confirm the metrics table in §10 matches.
- [ ] `ruff check app ui scripts eval tests` → clean.
- [ ] `python scripts/seed_kb.py --reset` → confirm the counts in §8 match.
- [ ] Start the UI and run one full analysis end to end with a real Groq key.
      Screenshot it for the `.docx`.
- [ ] If you changed `MAX_RECOMMENDATIONS` or any threshold, re-run the eval and
      update §10 — stale numbers in a README are the easiest thing for a
      reviewer to catch.

### D. Scientific honesty

- [ ] **Keep the corpus disclaimer in §8.** The magnitudes in `seed/corpus/` are
      paraphrased summaries. Presenting them as verbatim primary-source figures
      would be a much worse look than the disclaimer, and a domain expert on the
      panel *will* know these numbers.
- [ ] If you have time, replace two or three corpus files with real extracted
      PDF text (§8 has the procedure) and say which ones are primary in the
      README. Even partial coverage strengthens the submission substantially.
- [ ] Don't claim GCP deployment in the `.docx` unless you actually deployed it.
      §11 describes the path honestly as "to extend" — keep it that way if you
      haven't done it.

### E. Repository hygiene

- [ ] `git status` clean; `.gitignore` covers `.env`, `*.db`, caches.
- [ ] If the repo is private, invite the reviewers:
      `ankita.dasgupta@darukaa.com`, `harsh.kumar@darukaa.com`,
      `utkarsh.gauniyal@darukaa.com`, `guneet.mutreja@darukaa.com`.
- [ ] Confirm a fresh clone works: clone to a new directory, follow §3 exactly,
      and check it runs. This catches missing files more reliably than reading
      the tree.
- [ ] Squash any commits with messages you wouldn't want read aloud.

### F. Before the interview

One practical note: whatever you submit, expect to be asked to justify the
design live. The parts most likely to be probed, because they're the load-bearing
choices:

- Why a causal graph rather than letting the model reason (§13).
- Why RRF rather than normalising and summing retrieval scores (§5, step 8).
- Why unknown values don't disqualify an intervention (§13).
- How `compute_confidence()` is weighted, and why those weights.
- Why LangGraph rather than a linear LCEL chain — the answer is the cyclic
  verifier retry edge, and it's worth being able to point at it in `graph.py`.
- What you'd fix first: the corpus (§8), then the edge strengths (§13).

Read `app/knowledge/causal_graph.py`, `app/knowledge/scoring.py` and
`app/agent/nodes.py` closely enough to walk someone through them without the
file open. Those three files are the submission; everything else is plumbing
around them.
