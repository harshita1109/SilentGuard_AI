from fastapi import APIRouter

from backend.src.api.v1.endpoints import detection

api_router = APIRouter()
api_router.include_router(detection.router)
