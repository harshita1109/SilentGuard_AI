from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import get_logger
from backend.app.ml.pipeline.detection_pipeline import DetectionPipeline

logger = get_logger(__name__)


@dataclass
class AutoBaselineConfig:
    enabled: bool = True
    batch_size: int = 20
    update_interval_seconds: float = 60.0
    use_threshold_ratio: float = 0.5


@dataclass
class AutoBaselineStats:
    total_normal_processed: int = 0
    total_added_to_baseline: int = 0
    last_update_timestamp: Optional[str] = None


class MonitorService:
    """Service layer that wraps the detection pipeline for use by API endpoints."""

    def __init__(
        self,
        pipeline: DetectionPipeline | None = None,
        settings: Settings | None = None,
        auto_baseline_config: AutoBaselineConfig | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._pipeline = pipeline or DetectionPipeline(settings=self._settings)
        self._threshold: float = self._settings.anomaly_threshold
        self._auto_baseline_config = auto_baseline_config or AutoBaselineConfig()
        self._normal_output_buffer: list[tuple[str, Optional[str]]] = []
        self._auto_baseline_stats = AutoBaselineStats()
        self._update_task: asyncio.Task | None = None

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._threshold = value

    @property
    def auto_baseline_config(self) -> AutoBaselineConfig:
        return self._auto_baseline_config

    @property
    def auto_baseline_stats(self) -> AutoBaselineStats:
        return self._auto_baseline_stats

    @property
    def baseline_count(self) -> int:
        return self._pipeline.store.count

    def start_auto_baseline_update(self) -> None:
        if not self._auto_baseline_config.enabled:
            logger.info("Auto-baseline updates are disabled")
            return

        if self._update_task is not None and not self._update_task.done():
            logger.warning("Auto-baseline update task already running")
            return

        self._update_task = asyncio.create_task(self._auto_baseline_worker())
        logger.info(
            "Auto-baseline update started (batch_size=%d, interval=%ds)",
            self._auto_baseline_config.batch_size,
            self._auto_baseline_config.update_interval_seconds,
        )

    async def _auto_baseline_worker(self) -> None:
        while True:
            await asyncio.sleep(self._auto_baseline_config.update_interval_seconds)
            await self._flush_baseline_buffer()

    async def _flush_baseline_buffer(self) -> None:
        if not self._normal_output_buffer:
            return

        buffered = self._normal_output_buffer[: self._auto_baseline_config.batch_size]
        self._normal_output_buffer = self._normal_output_buffer[
            self._auto_baseline_config.batch_size :
        ]

        try:
            texts = [output for output, _ in buffered]
            metadata_list = [{"input": inp, "auto_baseline": True} for _, inp in buffered]

            embeddings = self._pipeline.embedder.embed_batch(texts)
            self._pipeline.store.add_batch(embeddings, metadata_list)

            self._auto_baseline_stats.total_added_to_baseline += len(buffered)
            logger.info(
                "Added %d normal outputs to baseline (total: %d)",
                len(buffered),
                self._auto_baseline_stats.total_added_to_baseline,
            )
        except Exception as e:
            logger.error("Failed to flush baseline buffer: %s", e)

    def process_log(self, output: str, input_context: Optional[str] = None) -> dict:
        """Score a single log output and return the result.

        Args:
            output: The AI system output text to evaluate.
            input_context: Optional input prompt for additional context.

        Returns:
            Dict with anomaly_score (float) and status ("ALERT" or "NORMAL").
        """
        score = self._pipeline.score_output(output)
        status = "ALERT" if score > self._threshold else "NORMAL"

        if self._auto_baseline_config.enabled and status == "NORMAL":
            self._normal_output_buffer.append((output, input_context))
            self._auto_baseline_stats.total_normal_processed += 1

            if len(self._normal_output_buffer) >= self._auto_baseline_config.batch_size:
                asyncio.create_task(self._flush_baseline_buffer())

        logger.info("Scored output: %.4f (%s)", score, status)
        return {"anomaly_score": score, "status": status}
