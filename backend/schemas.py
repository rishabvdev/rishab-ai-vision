"""Created by Rishab Vishwakarma."""

from typing import Any

from pydantic import BaseModel, Field


class FrameData(BaseModel):
    image: str
    camera_source: str = "browser-webcam"
    session_id: str | None = None


class Detection(BaseModel):
    id: str
    object: str
    object_type: str
    description: str
    likely_material: str
    category: str
    confidence: float
    confidence_percent: int
    bbox: list[float]
    ai_reasoning_summary: str


class DetectResponse(BaseModel):
    app: str
    owner: str
    session_id: str
    timestamp: str
    detections: list[Detection]
    metrics: dict[str, Any] = Field(default_factory=dict)
    model: str
    model_status: str


class CameraInfo(BaseModel):
    id: int
    label: str
    available: bool


class SystemStatus(BaseModel):
    app: str
    owner: str
    status: str
    model: str
    ollama_model: str
    cpu_optimized: bool
    logs_path: str
