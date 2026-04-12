from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.v1.endpoints.detection import set_monitor_service
from backend.app.api.v1.router import api_router
from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.ml.pipeline.detection_pipeline import DetectionPipeline
from backend.app.services.monitor_service import AutoBaselineConfig, MonitorService

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("Starting SilentGuard AI...")

    logger.info("Loading baseline data into vector store...")
    pipeline = DetectionPipeline(settings=settings)
    pipeline.load_baseline()
    logger.info("Baseline data loaded successfully")

    auto_baseline_config = AutoBaselineConfig(
        enabled=True,
        batch_size=20,
        update_interval_seconds=60.0,
    )
    service = MonitorService(
        pipeline=pipeline,
        settings=settings,
        auto_baseline_config=auto_baseline_config,
    )
    set_monitor_service(service)
    logger.info("Monitor service initialized")

    service.start_auto_baseline_update()
    logger.info("Auto-baseline updates started")

    yield

    logger.info("Shutting down SilentGuard AI...")


app = FastAPI(
    title="SilentGuard AI",
    description="AI monitoring system to detect silent failures and anomalies",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(api_router, prefix="/api/v1")
