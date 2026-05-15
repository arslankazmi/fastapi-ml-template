from pydantic import BaseModel, Field


class EmbedRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=8192,
        description="Text to embed.",
    )

    model_config = {
        "json_schema_extra": {"examples": [{"text": "The quick brown fox"}]}
    }


class EmbedResponse(BaseModel):
    embedding: list[float] = Field(..., description="Dense embedding vector.")
    model: str = Field(..., description="Model used to generate the embedding.")
    dims: int = Field(..., description="Embedding dimensionality.")
