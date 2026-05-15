"""
Sentence-transformer embedding model.
Pure ML logic — no FastAPI, no Pydantic, no application concerns.
"""

from __future__ import annotations

from src.models.base import BaseMLModel


class Embedder(BaseMLModel):
    """Wraps a sentence-transformers model for dense text embedding."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Run: uv sync --extra ml"
            ) from exc

        self._model = SentenceTransformer(model_name)
        self._dims: int = self._model.get_sentence_embedding_dimension()

    @property
    def dims(self) -> int:
        return self._dims

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()
