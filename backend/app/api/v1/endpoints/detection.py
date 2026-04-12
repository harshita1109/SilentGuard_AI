from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from backend.app.schemas.detection import (
    ConfigResponse,
    ConfigUpdateRequest,
    DetectionRequest,
    DetectionResponse,
)
from backend.app.services.monitor_service import MonitorService

router = APIRouter()
_monitor_service: MonitorService | None = None


def get_monitor_service() -> MonitorService:
    global _monitor_service
    if _monitor_service is None:
        _monitor_service = MonitorService()
    return _monitor_service


def set_monitor_service(service: MonitorService) -> None:
    global _monitor_service
    _monitor_service = service


@router.post("/detect", response_model=DetectionResponse)
def detect_anomaly(request: DetectionRequest) -> DetectionResponse:
    """Detect anomalies in AI system outputs.

    Compares the output against the baseline and returns an anomaly score
    with alert status.
    """
    service = get_monitor_service()
    result = service.process_log(
        output=request.output,
        input_context=request.input,
    )

    return DetectionResponse(
        anomaly_score=result["anomaly_score"],
        status=result["status"],
        details={
            "input": request.input,
            "output": request.output,
            "timestamp": request.timestamp.isoformat() if request.timestamp else None,
        },
    )


@router.get("/config", response_model=ConfigResponse)
def get_config() -> ConfigResponse:
    """Get current configuration values."""
    service = get_monitor_service()
    settings = service._settings

    return ConfigResponse(
        anomaly_threshold=service.threshold,
        embedding_model_name=settings.embedding_model_name,
        embedding_dimension=settings.embedding_dimension,
    )


@router.put("/config", response_model=ConfigResponse)
def update_config(request: ConfigUpdateRequest) -> ConfigResponse:
    """Update configuration values at runtime."""
    service = get_monitor_service()
    service.threshold = request.anomaly_threshold

    settings = service._settings
    return ConfigResponse(
        anomaly_threshold=service.threshold,
        embedding_model_name=settings.embedding_model_name,
        embedding_dimension=settings.embedding_dimension,
    )


@router.get("/stats")
def get_stats() -> dict[str, Any]:
    """Get system statistics including baseline and connection info."""
    service = get_monitor_service()

    return {
        "baseline_count": service.baseline_count,
        "auto_baseline": {
            "enabled": service.auto_baseline_config.enabled,
            "batch_size": service.auto_baseline_config.batch_size,
            "update_interval_seconds": service.auto_baseline_config.update_interval_seconds,
            "total_normal_processed": service.auto_baseline_stats.total_normal_processed,
            "total_added_to_baseline": service.auto_baseline_stats.total_added_to_baseline,
        },
    }
