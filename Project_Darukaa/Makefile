# Convenience targets. `make help` lists them.
.PHONY: help install seed ui api test lint eval db-up db-down clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS=":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## install python dependencies
	pip install -r requirements.txt

db-up:    ## start PostgreSQL + pgvector
	docker compose up -d db

db-down:  ## stop the database
	docker compose down

seed:     ## (re)build the knowledge base
	python scripts/seed_kb.py --reset

ui:       ## run the Streamlit interface
	streamlit run ui/streamlit_app.py

api:      ## run the FastAPI server
	uvicorn app.api:app --reload --port 8000

test:     ## run the test suite
	pytest tests/ -v

lint:     ## lint and format-check
	ruff check app ui scripts eval tests

eval:     ## run the evaluation harness (deterministic core, no LLM)
	python eval/run_eval.py

clean:    ## remove local artefacts
	rm -f biosage.db
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
