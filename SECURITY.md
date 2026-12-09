# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.0.0   | :white_check_mark: |

## Reporting a Vulnerability

Please do not open public issues for security vulnerabilities. Email the maintainer with details including affected component, version, steps to reproduce, and potential impact. Allow up to 7 days for an initial response.

## Security Practices

- **No committed secrets.** `.env` files are gitignored; `.env.example` provides the template.
- **JWT authentication** on the FastAPI inference API with bcrypt password hashing.
- **Rate limiting** via slowapi (per-user quotas on queries and uploads; per-address quota on credential endpoints).
- **Bandit static analysis** with `--severity-level medium --confidence-level medium` in CI.
- **Dependency audit** via `pip-audit --strict` in CI.
- **Starlette pinned >=1.3.1** due to known CVEs in the <1.0 range.
- **SQLite default** with optional PostgreSQL backend; Alembic migrations for schema changes.
- **Prometheus + Alertmanager** for observability; alert rules validated with `promtool` in CI.

## Scope

ml-pipeline-monitor is an MLOps observability platform. It stores dataset metadata, experiment runs, model registry entries, drift reports, and predictions. It does not process payment information or customer personal data beyond what users choose to register.