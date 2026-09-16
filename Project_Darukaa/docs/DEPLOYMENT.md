# Deploying BioSage on Render

Render fits this project because it runs persistent web services (Streamlit
needs one) and offers managed PostgreSQL with pgvector support — Vercel offers
neither (see the note in the main README / your conversation with Claude).

## Overview

You will create three things on Render, all free-tier-capable for a demo:

1. A **PostgreSQL** database (with the `vector` extension)
2. A **Web Service** running the Streamlit UI (this is your "live demo URL")
3. *(Optional)* A second **Web Service** running the FastAPI backend, if you
   want `/docs` reachable separately from the UI

---

## Step 1 — Push to GitHub

Render deploys from a Git repo. If you haven't already:

```bash
git init
git add .
git commit -m "BioSage submission"
git branch -M main
git remote add origin https://github.com/<you>/biosage.git
git push -u origin main
```

Double-check `.env` is **not** in that push (`git ls-files | grep -x .env`
should return nothing — `.gitignore` already excludes it).

## Step 2 — Create the database

1. Render dashboard → **New +** → **PostgreSQL**.
2. Name it `biosage-db`, choose the **Free** or **Starter** plan, pick a region
   close to you.
3. Once created, open it and confirm the `vector` extension is available:
   Render's managed Postgres supports it — connect with the **Internal
   Connection String** it gives you (via `psql` or Render's built-in shell) and
   run:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
   `init_db()` in `app/db.py` also does this automatically on first app
   startup, so this is just a sanity check.
4. Copy the **Internal Database URL** — you'll paste it as `DATABASE_URL` in
   Step 4. It looks like:
   ```
   postgresql://biosage_user:xxxx@dpg-xxxx-a/biosage_db
   ```
   BioSage needs the SQLAlchemy-style prefix, so change `postgresql://` to
   `postgresql+psycopg://` when you set the env var.

## Step 3 — Create the web service (Streamlit UI)

1. Render dashboard → **New +** → **Web Service** → connect your GitHub repo.
2. **Environment**: `Python 3`.
3. **Build Command**:
   ```
   pip install -r requirements.txt
   ```
4. **Pre-Deploy Command** (Render runs this after build, before start — perfect
   for seeding the KB against the live database):
   ```
   python scripts/seed_kb.py --reset
   ```
5. **Start Command**:
   ```
   streamlit run ui/streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
   ```
6. **Environment variables** (Render dashboard → Environment tab):
   | Key | Value |
   |---|---|
   | `GROQ_API_KEY` | your real key |
   | `GROQ_MODEL` | `openai/gpt-oss-120b` |
   | `DATABASE_URL` | the internal Postgres URL from Step 2, with `postgresql+psycopg://` |
   | `EMBEDDING_BACKEND` | `hash` — see note below |
   | `ENABLE_GEO_ENRICHMENT` | `true` |

   **Note on `EMBEDDING_BACKEND`:** `sentence-transformers` pulls in PyTorch
   (~800 MB) and needs real memory headroom to run. Render's free tier
   (512 MB RAM) will very likely OOM or time out downloading it on build. Use
   `hash` for a reliable free-tier deploy — it's a real fallback, not a stub,
   just lower retrieval quality. If you're on a paid instance (2 GB+ RAM), set
   `local` instead for better retrieval.

7. Click **Create Web Service**. First deploy takes a few minutes (installing
   deps, running the pre-deploy seed). Render gives you a URL like
   `https://biosage-xxxx.onrender.com` — that's your live demo link.

## Step 4 — (Optional) Deploy the FastAPI backend separately

Same steps as above, but:
- **Start Command**: `uvicorn app.api:app --host 0.0.0.0 --port $PORT`
- **Health Check Path**: `/health`
- Point it at the **same** Postgres database — don't re-run the seed script's
  `--reset` a second time, or use plain `python scripts/seed_kb.py` (no reset)
  since the KB is already loaded.

## Step 5 — Verify

```bash
curl https://<your-api-url>.onrender.com/health
```
Expect `{"status": "ok", "knowledge_base_loaded": true, ...}`.

Open the Streamlit URL in a browser and run one full analysis end to end
before you put the link in your submission `.docx`.

## Notes on the free tier

- Render's free web services **spin down after 15 minutes of inactivity** and
  take ~30–50 seconds to wake on the next request. If a reviewer opens your
  demo link cold, the first load will be slow — this is expected, not a bug.
  If that's a concern, use a paid Starter instance ($7/mo) for the demo period.
- Free Postgres instances on Render expire after 90 days. Fine for a hackathon
  demo; not something to leave running unattended long-term.

## Why not Vercel

Vercel serverless functions have hard execution timeouts (10s on Hobby, 60s on
Pro) and no persistent process model. BioSage's pipeline makes 3–5 sequential
Groq calls per turn (intake → synthesis → verification, with retries), which
commonly takes 10–25 seconds combined — a real timeout risk even on Pro.
Streamlit specifically **cannot** run on Vercel at all: it's a stateful
WebSocket server, and Vercel only serves stateless functions and static
output. If you want a Vercel presence, the honest option is a separate static
or Next.js frontend that calls your Render-hosted FastAPI backend over HTTP —
that's extra scope beyond what the brief asks for, not a drop-in deploy.
