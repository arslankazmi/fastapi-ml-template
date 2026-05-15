"""
Application-layer wrapper around src/ ML models.
Business logic lives here; model loading and inference live in src/.
"""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from app.utils.config import Settings, get_settings
from src.models.embedder import Embedder


class InferenceService:
    def __init__(self, settings: Settings) -> None:
        self._embedder = Embedder(model_name=settings.model_name)
        self.model_name = settings.model_name
        self.dims = self._embedder.dims

    async def embed(self, text: str) -> list[float]:
        return self._embedder.embed(text)


@lru_cache(maxsize=1)
def _build_service(model_name: str) -> InferenceService:
    return InferenceService(Settings(model_name=model_name))


def get_inference_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> InferenceService:
    return _build_service(settings.model_name)
