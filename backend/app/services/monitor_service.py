from __future__ import annotations

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import get_logger
from backend.app.ml.pipeline.detection_pipeline import DetectionPipeline

logger = get_logger(__name__)


class MonitorService:
    """Service layer that wraps the detection pipeline for use by API endpoints."""

    def __init__(
        self,
        pipeline: DetectionPipeline | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._pipeline = pipeline or DetectionPipeline(settings=self._settings)

    def process_log(self, output: str) -> dict:
        """Score a single log output and return the result.

        Args:
            output: The AI system output text to evaluate.

        Returns:
            Dict with anomaly_score (float) and status ("ALERT" or "NORMAL").
        """
        score = self._pipeline.score_output(output)
        threshold = self._settings.anomaly_threshold
        status = "ALERT" if score > threshold else "NORMAL"

        logger.info("Scored output: %.4f (%s)", score, status)
        return {"anomaly_score": score, "status": status}
