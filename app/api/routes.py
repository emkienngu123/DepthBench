from fastapi import APIRouter
from app.api.endpoints.depth import router as depth_router

api_router = APIRouter()

# Include Depth Anything V2 endpoints
api_router.include_router(depth_router, prefix="/depth", tags=["depth-anything-v2"])


@api_router.get("/info")
async def get_info():
    """Get API information"""
    return {
        "api_name": "ONNX TensorRT API",
        "description": "Depth Anything V2 inference API supporting PyTorch, ONNX and TensorRT formats",
        "endpoints": [
            "/api/v1/info",
            "/api/v1/depth/predict",
            "/health"
        ]
    }
