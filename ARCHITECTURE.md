# Production-Grade Architecture & Improvement Plan

## 1. Project Analysis

### Current State
- **Architecture**: A basic monolithic FastAPI application. It has some layered structure (`api`, `core`, `ml`, `services`, `schemas`, `tests`), but it is tightly coupled. The ML model (`sentence-transformers`) is loaded in the same process as the web server.
- **Tech Stack**: Python 3.10+, FastAPI, Pydantic, FAISS (CPU), Sentence-Transformers, Pytest.
- **Data Layer**: Flat files (`data/raw/logs.json`) and local FAISS vector store persistence.
- **Missing Components**: Database for persistent relational data, background task queue (Celery/RabbitMQ) for heavy ML tasks, caching layer (Redis), authentication/authorization, CI/CD is present but basic, Dockerization is missing, and there is no explicit environment management beyond `.env`.

### Identified Gaps
- **Scalability**: Running ML models (like `sentence-transformers`) within the FastAPI async event loop or same pod can block the API and consume massive RAM. It prevents scaling the API tier independently of the ML tier. Local FAISS persistence limits horizontal scaling (multiple API pods will have out-of-sync vector stores).
- **Security**: No authentication/authorization. API endpoints are fully open. Missing rate limiting and CORS configuration. No secrets management.
- **Performance**: Lack of caching for repeated queries. FAISS CPU on a single node without a dedicated vector DB limits search scale.
- **Maintainability**: Hardcoded configs, lack of centralized database models, no dependency injection for DB sessions, and missing API documentation guidelines.

---

## 2. Production-Grade Architecture Design

### Proposed Architecture: Modular Service-Oriented (Microservices Ready)
We transition from a tight monolith to a **Decoupled Architecture**:
1. **API Gateway / Web Service**: FastAPI handles routing, auth, rate limiting, validation.
2. **Worker Service (Background)**: Celery + Redis for async ML processing (embedding generation, batch processing) so the API is never blocked.
3. **Data Storage Layer**:
   - **PostgreSQL**: For relational data (users, audit logs, metadata, monitor configurations).
   - **Vector Database**: Migrate from local FAISS to a scalable vector DB like **Milvus**, **Qdrant**, or **Pinecone**.
   - **Redis**: For caching, rate limiting, and Celery message brokering.

### Design Patterns
- **Repository Pattern**: Abstract database and vector store interactions.
- **Dependency Injection**: Utilize FastAPI's `Depends` for passing DB sessions, cache clients, and user contexts.
- **Factory Pattern**: For instantiating services, ML pipelines, and connections.

---

## 3. Folder & File Structure

```text
.
├── backend/
│   ├── src/
│   │   ├── api/
│   │   │   ├── v1/
│   │   │   │   ├── controllers/
│   │   │   │   ├── routes/
│   │   │   │   └── dependencies.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   ├── security.py
│   │   │   └── exceptions.py
│   │   ├── models/           # SQLAlchemy DB Models
│   │   ├── schemas/          # Pydantic validation schemas
│   │   ├── services/         # Business logic
│   │   ├── db/               # Relational DB setup & migrations (Alembic)
│   │   ├── vector_store/     # Vector DB connection & queries
│   │   ├── worker/           # Celery background tasks
│   │   ├── ml/               # ML Models and pipelines
│   │   └── utils/            # Helpers
│   ├── tests/
│   │   ├── unit/
│   │   ├── integration/
│   │   └── e2e/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── alembic.ini
├── frontend/                 # (If applicable)
│   ├── src/
│   │   ├── components/
│   │   ├── hooks/
│   │   ├── services/         # API integration layer
│   │   ├── store/            # State management
│   │   └── assets/
│   └── Dockerfile
├── scripts/                  # Data generation, DB seed, utility scripts
├── data/                     # Local data (gitignored)
├── config/                   # Global configuration items (nginx, prometheus, etc)
├── .github/
│   └── workflows/            # CI/CD config
├── docker-compose.yml        # Local development infrastructure
├── docker-compose.prod.yml   # Production infrastructure
├── .env.example
├── .pre-commit-config.yaml
└── README.md
```

---

## 4. Data Layer & Dataset Strategy

### Data Ingestion Pipeline
- **Real-world Data**: Use Logstash or Fluentd to stream logs into Kafka or directly to the Backend API.
- **Synthetic Data**: Use existing Python scripts to generate synthetic anomalies based on distributions of normal traffic.
- **Preprocessing**: Implement a pipeline utilizing Apache Airflow or simple Celery beat tasks to clean, validate (using Pydantic), and normalize text before generating embeddings.

### Storage Choices
- **Relational**: PostgreSQL (Robust, ACID-compliant, great JSONB support).
- **Vector**: Qdrant (Open-source, highly scalable, Rust-based) instead of FAISS.
- **Cache/Queue**: Redis.

---

## 5. Backend Improvements

- **API Design**: Versioned REST API (`/api/v1/...`). Use fast JSON serialization (e.g., `orjson`).
- **Auth**: JWT-based authentication using OAuth2PasswordBearer in FastAPI. RBAC (Role-Based Access Control) for endpoints.
- **Error Handling**: Global exception handlers yielding standard JSON responses (`{"error": {"code": 400, "message": "..."}}`).
- **Rate Limiting**: Implementation via `slowapi` or custom Redis-based middleware to prevent abuse.

---

## 6. Frontend Improvements (Conceptual)

If a dashboard is built:
- **Architecture**: React with Next.js or Vite.
- **State Management**: Zustand or Redux Toolkit.
- **API Integration**: React Query (`@tanstack/react-query`) for caching and syncing backend state.
- **Component Lib**: Tailwind CSS + Shadcn-UI.

---

## 7. DevOps & Deployment

- **CI/CD**: GitHub Actions.
  - *CI*: Lint (Ruff), Type Check (Mypy), Test (Pytest with coverage).
  - *CD*: Build Docker images, push to GHCR/DockerHub, trigger deployment.
- **Dockerization**: Multi-stage Dockerfiles for minimal image sizes.
- **Monitoring**:
  - Prometheus for metrics scraping.
  - Grafana for dashboards.
  - Sentry for error tracking.
  - ELK Stack or Loki for centralized logging.
- **Cloud**: AWS (EKS for container orchestration, RDS for Postgres, ElastiCache for Redis).

---

## 8. Testing Strategy

- **Unit Tests**: Test individual functions (services, utils) using mocked dependencies.
- **Integration Tests**: Test API endpoints with a test database (Testcontainers) and mocked external APIs/ML models.
- **End-to-End**: Setup the entire flow using `docker-compose` and run Playwright tests or complex API sequence tests.
- **Coverage**: Require >80% coverage via `pytest-cov`.

---

## 9. Scalability & Performance

- **Caching**: Cache frequent, heavy read queries (like monitoring stats) in Redis.
- **Load Balancing**: Nginx or AWS ALB sitting in front of the FastAPI containers.
- **Async Workers**: Offload the `sentence-transformers` embedding generation to Celery workers scaling independently.

---

## 10. Security

- **Secure Headers**: Implement CORS, HSTS, and X-Frame-Options via middleware (e.g., `secure` or native FastAPI tools).
- **Data Protection**: Hash passwords (Bcrypt via `passlib`), encrypt sensitive DB fields.
- **Secrets Management**: Move away from plain `.env` in prod. Use AWS Secrets Manager or HashiCorp Vault. Provide secrets to containers at runtime.
