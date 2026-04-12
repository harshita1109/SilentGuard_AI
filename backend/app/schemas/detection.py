from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class DetectionRequest(BaseModel):
    input: str = Field(..., description="The input prompt given to the AI system")
    output: str = Field(..., description="The output response from the AI system")
    timestamp: Optional[datetime] = Field(default=None, description="Timestamp of the log entry")


class DetectionResponse(BaseModel):
    anomaly_score: float = Field(..., description="Distance-based anomaly score")
    status: str = Field(..., description="Alert status: ALERT or NORMAL")
    details: dict = Field(
        default_factory=dict,
        description="Additional details about the detection result",
    )


class ConfigResponse(BaseModel):
    anomaly_threshold: float
    embedding_model_name: str
    embedding_dimension: int


class ConfigUpdateRequest(BaseModel):
    anomaly_threshold: float = Field(..., ge=0, description="New anomaly threshold value")
