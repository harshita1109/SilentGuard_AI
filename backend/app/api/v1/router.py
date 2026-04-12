from fastapi import APIRouter

from backend.app.api.v1.endpoints import detection, health, websocket

api_router = APIRouter()
api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(detection.router, prefix="/detection", tags=["detection"])
api_router.include_router(websocket.router, tags=["websocket"])
