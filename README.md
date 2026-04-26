# SilentGuard AI

SilentGuard AI is an advanced AI monitoring system designed to detect silent failures and anomalies in production environments.

## Quickstart

### Local Development
```bash
python -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env
uvicorn backend.src.main:app --reload
```

### Docker (Production Ready)
```bash
docker-compose up --build -d
```

## Documentation
Please see [ARCHITECTURE.md](ARCHITECTURE.md) for detailed analysis and architectural improvements for a production-grade deployment.
