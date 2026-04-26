from __future__ import annotations

from dataclasses import dataclass

from backend.src.core.config import Settings
from backend.src.ml.pipeline.detection_pipeline import DetectionPipeline


@dataclass
class AutoBaselineConfig:
    enabled: bool
    batch_size: int
    update_interval_seconds: float


class MonitorService:
    def __init__(
        self,
        pipeline: DetectionPipeline,
        settings: Settings,
        auto_baseline_config: AutoBaselineConfig,
    ):
        self.pipeline = pipeline
        self.settings = settings
        self.auto_baseline_config = auto_baseline_config
        self._running = False

    def start_auto_baseline_update(self) -> None:
        self._running = True

    def stop_auto_baseline_update(self) -> None:
        self._running = False

    def check(self, text: str) -> dict:
        return self.pipeline.detect(text)
