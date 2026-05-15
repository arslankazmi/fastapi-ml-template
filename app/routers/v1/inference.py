from fastapi import APIRouter, Depends, HTTPException

from app.models.inference import EmbedRequest, EmbedResponse
from app.services.inference_service import InferenceService, get_inference_service

router = APIRouter()


@router.post(
    "/embed",
    response_model=EmbedResponse,
    summary="Embed text",
    description=(
        "Returns a dense embedding vector for the provided text "
        "using the configured sentence-transformer model."
    ),
)
async def embed(
    request: EmbedRequest,
    service: InferenceService = Depends(get_inference_service),
) -> EmbedResponse:
    try:
        embedding = await service.embed(request.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return EmbedResponse(
        embedding=embedding,
        model=service.model_name,
        dims=len(embedding),
    )


@router.get(
    "/models",
    summary="List available models",
    description="Returns the currently loaded model name and embedding dimensionality.",
)
async def list_models(
    service: InferenceService = Depends(get_inference_service),
) -> dict:
    return {"model": service.model_name, "dims": service.dims}
