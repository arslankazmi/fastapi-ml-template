# fastapi-ml-template

A GitHub template for FastAPI applications that serve ML/AI models.

## Project layout

```
app/              FastAPI application layer
├── main.py       Entry point — mounts versioned sub-apps
├── routers/      Versioned API routers (v1/, v2/, …)
├── services/     Business logic wrapping src/ models
├── models/       Pydantic request / response schemas
└── utils/        Config, logging, shared helpers

src/              ML model code — no application logic here
└── models/
    ├── base.py   Abstract interface all models must implement
    └── embedder.py  Example: sentence-transformer embedder
```

## Swagger UI

Each API version is a mounted FastAPI sub-application with its own docs:

| Version | Swagger UI        | OpenAPI spec              |
|---------|-------------------|---------------------------|
| v1      | `/api/v1/docs`    | `/api/v1/openapi.json`    |

## Quick start

```bash
# Install
uv sync --extra ml

# Develop (hot reload)
uv run fastapi dev app/main.py

# Test
uv run pytest

# Lint
uv run ruff check .
```

## Docker

```bash
docker compose up --build
# → http://localhost:8000/api/v1/docs
```

## Adding a new model

1. Create `src/models/my_model.py` extending `BaseMLModel`
2. Implement `dims` and `embed()`
3. Update `app/services/inference_service.py` to load it

## Adding a new API version

1. Create `app/routers/v2/__init__.py` with a new router
2. In `app/main.py`, add a `v2_app = FastAPI(...)` sub-app and mount it at `/api/v2`
3. `/api/v2/docs` appears automatically — no extra config needed

## Environment variables

| Variable     | Default                                      | Description              |
|--------------|----------------------------------------------|--------------------------|
| `MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2`     | HuggingFace model ID     |
| `ENV`        | `development`                                | Environment name         |
| `LOG_LEVEL`  | `INFO`                                       | Log level                |
