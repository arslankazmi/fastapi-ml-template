"""Integration tests for the v1 inference endpoints."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import v1_app
from app.services.inference_service import get_inference_service


@pytest.fixture
def mock_service():
    svc = MagicMock()
    svc.model_name = "test-model"
    svc.dims = 384
    svc.embed = AsyncMock(return_value=[0.1] * 384)
    return svc


@pytest.fixture
def client(mock_service):
    v1_app.dependency_overrides[get_inference_service] = lambda: mock_service
    with TestClient(v1_app) as c:
        yield c
    v1_app.dependency_overrides.clear()


def test_embed_returns_vector(client, mock_service):
    resp = client.post("/inference/embed", json={"text": "hello world"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["dims"] == 384
    assert len(data["embedding"]) == 384


def test_list_models(client):
    resp = client.get("/inference/models")
    assert resp.status_code == 200
    assert resp.json()["model"] == "test-model"


def test_embed_empty_text_rejected(client):
    resp = client.post("/inference/embed", json={"text": ""})
    assert resp.status_code == 422


def test_embed_missing_text_rejected(client):
    resp = client.post("/inference/embed", json={})
    assert resp.status_code == 422
