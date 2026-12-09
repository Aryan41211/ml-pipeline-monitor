# Contributing to ML Pipeline Monitor

## How to contribute

1. Open an issue to discuss the change before writing code.
2. Fork the repo and create a branch from `main`.
3. Make your change, with tests.
4. Run the checks below.
5. Open a pull request against `main`.

## Development setup

```bash
git clone https://github.com/Aryan41211/ml-pipeline-monitor.git
cd ml-pipeline-monitor
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
python -c "from ml_pipeline_monitor.database import initialize_db; initialize_db()"
```

## Checks

```bash
# Lint
ruff check src pages tests app.py
black --check src pages tests app.py
isort --check-only --diff src pages tests app.py

# Security
bandit -r src -c pyproject.toml --severity-level medium --confidence-level medium
pip-audit --requirement requirements.txt --strict

# Tests
pytest tests/unit tests/integration -q --cov=ml_pipeline_monitor

# E2E (requires Playwright)
pytest tests/e2e -q --timeout=900 --no-cov

# Docker compose validation
docker compose -f docker-compose.yml config --quiet
docker compose -f docker-compose.prod.yml config --quiet
```

## Commit style

Use Conventional Commits: `feat(area): description`, `fix(area): description`, `docs(area): description`, `chore(deps): description`.

## Before you submit

- No uncommitted `.env` files or secrets.
- Keep dependency pins with documented reasoning (e.g., starlette floor for CVEs).
- All quantitative claims must be traceable to actual test or benchmark output.