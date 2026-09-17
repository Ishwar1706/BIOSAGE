# 🌿 BioSage

## AI Biodiversity Intelligence System

BioSage is an environmental decision-support system that analyses land conditions and generates traceable, multi-metric, and evidence-backed management recommendations.

The project separates environmental reasoning from language generation:

- The **causal knowledge graph** identifies relationships between environmental factors.
- The **eligibility engine** removes interventions that do not satisfy known site conditions.
- The **ranking engine** selects suitable management strategies.
- The **retrieval layer** provides supporting evidence and citations.
- The **LLM** interprets natural-language input and presents the computed results clearly.

BioSage is designed for biodiversity, soil health, pollinator restoration, drought resilience, habitat improvement, and sustainable land-management analysis.

---

## Live Application

**Live Demo:**
https://biosage.onrender.com

No login is required.

The deployed application currently uses:

- Render native Python runtime
- PostgreSQL with pgvector
- Groq API with `openai/gpt-oss-120b`
- Hash embeddings for lightweight cloud deployment

---

## Project Repository

**Repository:**
https://github.com/Ishwar1706/DARUKAA_EARTH_PROJECT

**Application directory:**

```text
Project_Darukaa
```

---

## Core Capabilities

BioSage currently supports:

- Natural-language land descriptions
- Structured environmental input
- Coordinate-based site enrichment
- Targeted clarification questions
- Multi-turn site-profile memory
- Environmental deficiency detection
- Multi-metric causal reasoning
- Intervention eligibility validation
- Management-strategy ranking
- Scientific evidence retrieval
- Recommendation citations
- Confidence levels and time horizons
- Reasoning traces
- SQLite and PostgreSQL database backends
- Streamlit user interface
- FastAPI endpoints
- Automated testing and deterministic evaluation

---

## Intended Scope

BioSage is designed to support questions related to:

- Soil health
- Biodiversity improvement
- Pollinator restoration
- Drought resilience
- Water availability
- Habitat connectivity
- Land-use management
- Human environmental impact
- Ecological restoration strategies

BioSage is not currently designed for:

- Full-year rainfall forecasting
- Crop-selection forecasting
- Commodity-price prediction
- Financial or market advice
- Legal or regulatory approval
- Replacement of qualified local experts

---

## Key Design Principle

The main principle behind BioSage is:

> **The structured knowledge system performs the environmental reasoning, while the LLM interprets user input and communicates the result.**

A generic LLM system usually follows:

```text
User question
    ↓
LLM
    ↓
Generated answer
```

BioSage follows a controlled workflow:

```text
User input
    ↓
Structured information extraction
    ↓
Site-profile memory
    ↓
Gap and deficiency analysis
    ↓
Causal-graph reasoning
    ↓
Eligibility filtering
    ↓
Intervention ranking
    ↓
Evidence retrieval
    ↓
Response synthesis
    ↓
Output verification
    ↓
Final recommendations
```

This design reduces dependence on unrestricted LLM reasoning and makes recommendations more traceable and testable.

---

## User Input Options

### 1. Describe Your Land

Users can provide a natural-language description.

Example:

```text
I have 5 hectares of wheat in a semi-arid area.
Soil organic carbon is 0.3%, annual rainfall is approximately
420 mm, and pollinators have declined over the last few seasons.
```

BioSage extracts environmental details and adds the information to the site profile.

### 2. Structured Input

Users can directly provide known values such as:

- Land-use type
- Area
- Annual rainfall
- Soil organic carbon
- Soil pH
- Slope
- Crop diversity
- Environmental goals

Structured input reduces ambiguity and limits dependence on natural-language extraction.

### 3. Coordinates

Users can enter latitude and longitude for environmental enrichment.

The coordinate workflow can request available information from:

- **SoilGrids** for soil-related data
- **Open-Meteo** for climate and elevation information
- **GBIF** for nearby biodiversity occurrence records

These public environmental services do not represent the reasoning engine. They provide site information that can be used by the causal knowledge layer.

If an external service is temporarily unavailable, BioSage continues using the remaining available information.

### 4. Knowledge Base

The Knowledge Base page allows users and reviewers to inspect:

- Environmental metrics
- Causal relationships
- Management interventions
- Evidence sources
- Evidence-search results

---

## Example Reasoning

A user may report low soil organic carbon and declining pollinators.

BioSage can identify a pathway such as:

```text
Soil organic carbon
        ↓
Soil microbial diversity
        ↓
Plant species richness
        ↓
Pollinator abundance
```

Another possible pathway is:

```text
Soil organic carbon
        ↓
Water-holding capacity
        ↓
Drought resilience
        ↓
Floral-resource continuity
        ↓
Pollinator abundance
```

The system uses these relationships to identify interventions that may address upstream environmental constraints rather than only matching keywords from the user's question.

---

## Clarification and Memory

### Clarification Questions

When important site information is missing, BioSage can ask targeted follow-up questions.

Question priority considers:

- The information value of the missing environmental factor
- The number of intervention rules affected by the missing value

This helps avoid asking users for every possible environmental measurement.

### Multi-Turn Memory

Information supplied across multiple messages is merged into a persistent site profile.

Example:

```text
Turn 1: The field is 5 hectares.
Turn 2: Annual rainfall is 420 mm.
Turn 3: Soil organic carbon is 0.3%.
```

BioSage stores these values together and can reuse them during later analysis.

The deployed application stores sessions, messages, site profiles, goals, and reasoning traces in PostgreSQL.

---

## Eligibility and Ranking

Before recommending an intervention, BioSage evaluates stored eligibility rules against the known site profile.

Eligibility rules can represent:

- Required conditions
- Preferred conditions
- Contraindications
- Minimum rainfall
- Land-use requirements
- Area requirements
- Other environmental constraints

An unsuitable intervention can be excluded even if the user explicitly requests it.

Eligible interventions are ranked using factors such as:

- Impact on environmental metrics
- Relevance to the user's selected goals
- Causal leverage
- Effect confidence
- Time horizon
- Context match
- Cost and labour characteristics
- Implementation feasibility

Interventions are also grouped by mechanism to reduce repetitive recommendations.

---

## Recommendation Output

A completed recommendation can include:

- What to do
- Why the intervention works
- Impacted environmental metrics
- Estimated direction and range of change
- Time horizon
- Confidence level
- Non-obvious rationale
- Causal pathway
- Supporting citations
- Caveats
- Verification guidance

BioSage also displays:

- Site summary
- Environmental diagnosis
- Profile completeness
- Number of recommendations
- Number of causal pathways
- Analysis time
- Evidence retrieval details
- Verification results
- Stored site state

---

## System Architecture

BioSage contains three main information layers.

### Evidence Layer

Stores:

- Source-document metadata
- Environmental evidence text
- Evidence chunks
- Vector representations
- Citation links

This layer supports evidence retrieval and recommendation citations.

### Knowledge Layer

Stores:

- Environmental metrics
- Causal relationships
- Management interventions
- Intervention effects
- Eligibility rules
- Evidence links

This layer supports environmental reasoning, filtering, and recommendation ranking.

### Session Layer

Stores:

- User sessions
- Site profiles
- Environmental goals
- Conversation messages
- Reasoning traces

This layer enables contextual and multi-turn analysis.

### Architecture Overview

```text
Natural Language     Structured Input     Coordinates
        \                    |                  /
         \                   |                 /
          └────────── Streamlit UI ──────────┘
                           |
                           v
                 LangGraph Workflow
                           |
        ┌──────────────────┼──────────────────┐
        v                  v                  v
     Intake and       Causal Reasoning     Evidence
   Clarification      and Eligibility     Retrieval
        |                  |                  |
        └──────────────────┼──────────────────┘
                           v
                  Response Synthesis
                           |
                           v
                      Verification
                           |
                           v
              Evidence-Backed Recommendations
                           |
        ┌──────────────────┼──────────────────┐
        v                  v                  v
  Evidence Layer      Knowledge Layer    Session Layer
```

---

## Technology Stack

### Application

- Python
- Streamlit
- FastAPI
- Pydantic

### AI and Orchestration

- Groq API
- `openai/gpt-oss-120b`
- LangGraph

### Reasoning

- NetworkX causal graph
- Structured environmental metrics
- Deterministic eligibility rules
- Intervention scoring
- Reciprocal Rank Fusion

### Database and Retrieval

- PostgreSQL
- pgvector
- SQLite fallback
- SQLAlchemy
- Dense retrieval
- Sparse retrieval
- Structured evidence retrieval

### Development and Deployment

- GitHub
- GitHub Codespaces
- Render
- Docker
- Docker Compose
- GitHub Actions
- pytest
- Ruff

---

## Knowledge Base

The current knowledge base contains:

| Component | Count |
|---|---:|
| Environmental metrics | 41 |
| Causal relationships | 76 |
| Management interventions | 26 |
| Quantified intervention effects | 114 |
| Evidence documents | 19 |
| Evidence chunks | 98 |
| Evidence links | 261 |

The environmental metrics cover six main families:

1. Soil
2. Water
3. Land use
4. Biodiversity
5. Climate
6. Human impact

The knowledge base is maintained primarily through:

```text
seed/metrics.yaml
seed/relations.yaml
seed/interventions.yaml
seed/corpus/
```

---

## Evidence Corpus Note

The files under `seed/corpus/` contain curated and paraphrased summaries of environmental findings.

The corpus:

- Supports evidence retrieval and demonstration
- Includes source metadata and primary-source links
- Does not redistribute complete copyrighted scientific documents
- Should not be treated as a substitute for the original publications

Quantitative magnitudes should be checked against the primary sources before being used in real environmental decisions or external scientific publications.

---

## Database Schema

### Evidence Tables

#### `documents`

Stores:

- Document key
- Title
- Publisher
- Document type
- Publication year
- Source URL
- Evidence tier
- Geographic scope

#### `chunks`

Stores:

- Document reference
- Evidence content
- Section path
- Chunk order
- Vector representation
- Token count

#### `evidence_links`

Connects causal relationships and intervention effects to supporting evidence chunks.

### Knowledge Tables

#### `metrics`

Stores environmental variables, measurement units, typical ranges, degradation thresholds, information values, and descriptions.

#### `metric_relations`

Stores directed causal relationships, including:

- Source metric
- Target metric
- Direction
- Strength
- Time lag
- Scientific mechanism
- Confidence

#### `interventions`

Stores management strategies, mechanism classes, descriptions, cost tiers, labour requirements, reversibility, and minimum-area requirements.

#### `intervention_effects`

Stores:

- Impacted metric
- Impact direction
- Magnitude range
- Unit
- Time horizon
- Time to effect
- Confidence
- Evidence note

#### `eligibility_rules`

Stores required, preferred, and contraindicating conditions for interventions.

### Session Tables

#### `sessions`

Stores individual analysis sessions.

#### `site_profiles`

Stores:

- Site parameters
- Coordinates
- Area
- Goals
- Environmental slots
- Data provenance
- Geo-enrichment status

#### `messages`

Stores user and assistant messages with the associated reasoning trace.

---

## Retrieval System

BioSage uses three evidence-retrieval approaches.

### Dense Retrieval

Dense retrieval compares query vectors with stored evidence vectors.

The project supports:

- `local` sentence-transformer embeddings
- `hash` embeddings as a lightweight deterministic fallback

### Sparse Retrieval

Sparse retrieval finds exact or keyword-level matches.

The PostgreSQL implementation uses full-text search. The SQLite fallback supports BM25 retrieval.

### Structured Retrieval

Structured retrieval uses predefined links between:

- Environmental relationships
- Intervention effects
- Evidence chunks

This ensures that evidence connected to a selected intervention or relationship can be retrieved directly.

### Reciprocal Rank Fusion

The dense, sparse, and structured rankings are combined using Reciprocal Rank Fusion.

The deployed application currently uses the hash embedding backend to reduce cloud memory usage and improve deployment reliability. Core causal reasoning, eligibility filtering, intervention ranking, and structured citation retrieval do not depend solely on semantic embeddings.

---

## LLM Role and Output Control

The LLM is used for:

- Interpreting natural-language descriptions
- Extracting available environmental values
- Generating clarification questions
- Writing readable recommendation explanations
- Reviewing response faithfulness

The LLM does not independently define:

- Causal-graph relationships
- Environmental thresholds
- Intervention eligibility rules
- Stored effect ranges
- Ranking scores
- Database evidence links

Output risk is reduced through:

- Structured site profiles
- Deterministic eligibility checks
- Restricted intervention candidate lists
- Pydantic schema validation
- Minimum impacted-metric requirements
- Citation requirements
- Generic-phrase filtering
- Bounded synthesis retries
- Reinsertion of structured intervention effects

BioSage remains a decision-support prototype, and recommendations should be reviewed by qualified local experts before field implementation.

---

## Local Setup

### Prerequisites

- Python 3.11 or newer
- Git
- Groq API key
- Docker, only when using local PostgreSQL

### 1. Clone the Repository

```bash
git clone https://github.com/Ishwar1706/DARUKAA_EARTH_PROJECT.git
cd DARUKAA_EARTH_PROJECT/Project_Darukaa
```

### 2. Create the Environment File

```bash
cp .env.example .env
```

For simple local execution, configure:

```env
GROQ_API_KEY=gsk_replace_with_actual_key
GROQ_MODEL=openai/gpt-oss-120b
LLM_TEMPERATURE=0.2

DATABASE_URL=sqlite:///./biosage.db

EMBEDDING_BACKEND=local
EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_DIM=384
```

Do not commit the actual `.env` file or any API keys.

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Build the Knowledge Base

```bash
python scripts/seed_kb.py --reset
```

### 5. Run Tests

```bash
pytest tests/ -q
```

### 6. Start the Streamlit Interface

```bash
streamlit run ui/streamlit_app.py
```

Open:

```text
http://localhost:8501
```

### 7. Optional FastAPI Service

```bash
uvicorn app.api:app --reload --port 8000
```

API documentation is available at:

```text
http://localhost:8000/docs
```

---

## Local PostgreSQL Setup

The project includes Docker Compose for a reproducible local PostgreSQL and pgvector configuration.

Start the database:

```bash
docker compose up -d db
```

Check the database status:

```bash
docker compose ps
```

Update `.env`:

```env
DATABASE_URL=postgresql+psycopg://biosage:biosage@localhost:5432/biosage
```

Seed the PostgreSQL database:

```bash
python scripts/seed_kb.py --reset
```

Start the application:

```bash
streamlit run ui/streamlit_app.py
```

SQLite is recommended for the fastest local setup. PostgreSQL with pgvector provides the complete production-style database and retrieval path.

---

## Docker Support

The repository includes:

```text
Dockerfile
docker-compose.yml
```

Docker Compose can start:

- PostgreSQL with pgvector
- FastAPI
- Streamlit

Run the complete local containerised stack with:

```bash
docker compose up
```

The current live Render deployment does not use Docker or Docker Compose.

The live application uses:

```text
Render native Python web service
        +
Managed Render PostgreSQL database
```

The Docker files remain available for local reproducibility, container-build validation, and alternative deployment environments.

---

## API Overview

BioSage includes the following FastAPI endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Application, database, and knowledge-base status |
| POST | `/api/v1/chat` | Free-text conversational analysis |
| POST | `/api/v1/analyze` | Structured site-profile analysis |
| POST | `/api/v1/analyze/geo` | Coordinate-based environmental analysis |
| GET | `/api/v1/sessions/{id}` | Accumulated profile and conversation history |
| GET | `/api/v1/kb/stats` | Knowledge-base statistics |
| GET | `/api/v1/kb/graph` | Causal-graph data |
| POST | `/api/v1/kb/search` | Evidence search |
| GET | `/api/v1/interventions/{key}` | Intervention details and evidence |

Example request:

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "slots": {
      "soil_organic_carbon": 0.3,
      "rainfall_annual": 420,
      "crop_diversity": 1
    },
    "goals": [
      "pollinator_abundance",
      "yield_stability"
    ],
    "area_hectares": 5
  }'
```

---

## Testing

Run the complete automated test suite:

```bash
pytest tests/ -q
```

Verified result:

```text
68 passed in 1.78s
```

The tests cover:

- Knowledge-base integrity
- Evidence-link resolution
- Causal-graph pathways
- Path-strength calculation
- Intervention eligibility
- Intervention scoring
- Confidence bounds
- Mechanism-based deduplication
- Dense, sparse, and structured retrieval
- Response-schema validation
- Multi-turn memory
- End-to-end agent workflow using a stubbed LLM

The tests use temporary SQLite storage and the deterministic hash embedding backend. This allows the primary reasoning logic to be tested without a network connection, model download, or live Groq API call.

---

## Evaluation

Run the deterministic evaluation:

```bash
python eval/run_eval.py
```

Verified results:

| Evaluation Measure | Result |
|---|---:|
| Cases evaluated | 20 |
| Recommendations evaluated | 80 |
| Eligibility precision | 1.000 |
| Expectation recall | 0.850 |
| Multi-variable rate | 1.000 |
| Cross-domain rate | 0.988 |
| Citation coverage | 1.000 |
| Non-obvious recommendation rate | 1.000 |
| Mean causal depth | 1.200 |
| Mean confidence | 0.830 |
| Mean recommendations per case | 4.000 |

Expectation recall of `0.85` means that the expected intervention appeared within the returned top recommendations for 85% of the evaluation scenarios.

The following three evaluation cases did not include the expected intervention within the top four results:

```text
irrigated_water_stress
wind_eroded_openland
pollinator_nesting_limited
```

These results are maintained as visible ranking limitations rather than being manually hidden or adjusted.

---

## CI/CD

The repository includes a GitHub Actions workflow.

The workflow performs:

1. Ruff linting
2. Automated pytest execution
3. Deterministic knowledge-base evaluation
4. Docker image build validation

The CI test configuration uses:

```env
DATABASE_URL=sqlite:///temporary_test_database
EMBEDDING_BACKEND=hash
```

This avoids requiring cloud credentials, an external database, a live LLM request, or a model download during automated testing.

---

## Render Deployment

The live application is deployed using Render's native Python runtime.

### Deployed Architecture

```text
User Browser
      ↓
Render Streamlit Web Service
      ↓
BioSage Python and LangGraph Workflow
      ↓
┌──────────────────┬───────────────────┬────────────────────┐
│                  │                   │                    │
Groq API     Render PostgreSQL     SoilGrids/Open-Meteo/GBIF
              with pgvector
```

### Render Build Command

```bash
pip install --upgrade pip && pip install -r requirements.txt
```

### Render Start Command

```bash
streamlit run ui/streamlit_app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true
```

### Important Environment Variables

```env
GROQ_API_KEY=<configured securely in Render>
GROQ_MODEL=openai/gpt-oss-120b
LLM_TEMPERATURE=0.2

DATABASE_URL=<Render PostgreSQL internal database URL>

EMBEDDING_BACKEND=hash
EMBEDDING_DIM=384

RETRIEVAL_TOP_K=5
RRF_K=60
MAX_CAUSAL_DEPTH=4
MIN_PATH_STRENGTH=0.12
MIN_METRICS_PER_RECOMMENDATION=3
MAX_RECOMMENDATIONS=4
MAX_VERIFIER_RETRIES=2
ENABLE_GEO_ENRICHMENT=true
```

The initial PostgreSQL knowledge-base seed is performed separately. The permanent Render start command does not reset the database, which protects stored sessions and site profiles during redeployment.

Updates pushed to the configured `main` branch can automatically redeploy the application while retaining the same public URL.

---

## Repository Structure

```text
Project_Darukaa/
├── app/
│   ├── agent/
│   ├── knowledge/
│   ├── services/
│   ├── api.py
│   ├── config.py
│   ├── db.py
│   ├── embeddings.py
│   ├── llm.py
│   ├── models.py
│   └── schemas.py
├── ui/
│   └── streamlit_app.py
├── seed/
│   ├── corpus/
│   ├── metrics.yaml
│   ├── relations.yaml
│   └── interventions.yaml
├── scripts/
│   └── seed_kb.py
├── eval/
│   ├── golden_set.jsonl
│   └── run_eval.py
├── tests/
├── docs/
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
├── ruff.toml
└── README.md
```

---

## Main Files

### Core Application

- `app/config.py`: Environment-based application settings
- `app/db.py`: Database engine, session factory, and schema initialization
- `app/models.py`: SQLAlchemy database models
- `app/schemas.py`: Pydantic request and response validation
- `app/llm.py`: Groq model integration and JSON-response handling
- `app/api.py`: FastAPI endpoints

### Reasoning and Retrieval

- `app/knowledge/causal_graph.py`: Causal-pathway analysis
- `app/knowledge/scoring.py`: Eligibility, confidence, and intervention ranking
- `app/knowledge/retriever.py`: Hybrid evidence retrieval
- `app/knowledge/ingest.py`: Knowledge-base ingestion and evidence linking

### Agent Workflow

- `app/agent/state.py`: Shared agent state
- `app/agent/prompts.py`: Controlled LLM prompts
- `app/agent/nodes.py`: Workflow processing nodes
- `app/agent/graph.py`: LangGraph workflow assembly

### Interface and Services

- `ui/streamlit_app.py`: User interface
- `app/services/geo.py`: SoilGrids, Open-Meteo, and GBIF integration

---

## Security

BioSage uses the following security practices:

- API keys are stored in environment variables.
- Database credentials are not hardcoded.
- The `.env` file is excluded from Git.
- The Render Internal Database URL is not exposed publicly.
- No secrets are included in the README.
- The public deployment does not require shared login credentials.
- Database reset commands are not included in the permanent production start command.

If a Groq API key is accidentally committed, the key should be revoked and regenerated immediately.

---

## Current Limitations

BioSage is a working environmental decision-support prototype, but it has several practical limitations:

1. The evidence corpus contains curated paraphrased summaries rather than complete primary-source documents.
2. Causal-edge strengths represent curated directional estimates and should not be interpreted as universal scientific effect sizes.
3. Intervention eligibility rules do not cover every local environmental, economic, legal, and operational condition.
4. Coordinate-based enrichment depends on external services that may occasionally time out.
5. The deployed hash embedding backend provides lower semantic-search quality than the supported local sentence-transformer backend.
6. Full-year rainfall prediction and crop-selection forecasting are outside the current project scope.
7. Some broad conversational questions may require additional input or may fall outside the environmental land-management knowledge base.
8. Exact management actions should be validated against site-specific conditions and reviewed by qualified local experts before implementation.

---

## Responsible Use

BioSage is intended to support environmental analysis and planning.

The generated results should not be treated as:

- Final agronomic prescriptions
- Legal or regulatory approval
- Guaranteed environmental outcomes
- Financial recommendations
- A replacement for field measurements
- A replacement for qualified ecological or agricultural professionals

Confidence values describe the information and evidence available to the system. They do not guarantee real-world intervention performance.

---

## Reviewer Information

### GitHub Repository

https://github.com/Ishwar1706/DARUKAA_EARTH_PROJECT

### Project Directory

```text
Project_Darukaa
```

### Live Demo

https://biosage.onrender.com

### Login

No login is required.

### Private Repository Access

If the repository remains private, access should be granted to the designated reviewer accounts supplied in the challenge document.

---

## Author

**Ishwar Sonawane**

Developed for the Darukaa.Earth AI Biodiversity Intelligence Chatbot Challenge.

---

## Summary

BioSage demonstrates a practical environmental AI architecture where structured knowledge, causal reasoning, eligibility validation, intervention ranking, scientific evidence, and language generation perform separate responsibilities.

The system provides:

- Conversational and structured input
- Coordinate-based enrichment
- Clarification questions
- Multi-turn memory
- Multi-metric environmental reasoning
- Eligibility-aware recommendations
- Evidence-backed outputs
- Confidence and time horizons
- Automated tests
- Deterministic evaluation
- PostgreSQL with pgvector
- A publicly accessible Render deployment

The result is a traceable environmental decision-support system rather than an unrestricted LLM-only chatbot.
