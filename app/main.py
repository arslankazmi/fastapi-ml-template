"""
FastAPI ML Template — entry point.

Each API version is a mounted sub-application with its own Swagger UI.

  GET /api/v1/docs         → Swagger UI (v1)
  GET /api/v1/openapi.json → OpenAPI spec (v1)
  GET /healthz             → Health check
"""

from fastapi import FastAPI
from app.routers.v1 import router as v1_router

# Root app — no docs here; each versioned sub-app carries its own.
app = FastAPI(
    title="FastAPI ML Template",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# ── v1 ────────────────────────────────────────────────────────────────────────
v1_app = FastAPI(
    title="FastAPI ML Template API",
    version="1.0.0",
    description="ML inference endpoints — v1",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)
v1_app.include_router(v1_router)
app.mount("/api/v1", v1_app)


@app.get("/healthz", tags=["health"], summary="Health check")
async def healthz() -> dict:
    return {"status": "ok"}
