from fastapi import APIRouter
from app.routers.v1.inference import router as inference_router

router = APIRouter()
router.include_router(inference_router, prefix="/inference", tags=["inference"])
