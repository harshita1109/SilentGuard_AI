# backend/app/main.py
from fastapi import FastAPI

from backend.app.api.v1.endpoints.health import router as health_router

app = FastAPI()

app.include_router(health_router)
