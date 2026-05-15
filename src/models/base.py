"""Abstract interface for all ML models in src/."""

from abc import ABC, abstractmethod


class BaseMLModel(ABC):
    """
    All ML models in src/ implement this interface.
    No FastAPI, no Pydantic — pure model logic only.
    """

    @property
    @abstractmethod
    def dims(self) -> int:
        """Output dimensionality of the model."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Return a normalised dense embedding for the input text."""
