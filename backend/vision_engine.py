"""Created by Rishab Vishwakarma."""

import base64
import math
import os
import time
import uuid
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from ai_reasoning import enrich_with_ollama
from blip_caption import caption_frame
from config import (
    BASE_CONFIDENCE,
    CPU_IMAGE_SIZE,
    FALLBACK_MODEL_PATH,
    IOU_THRESHOLD,
    MAX_DETECTIONS,
    MODEL_PATH,
    SMOOTHING_ALPHA,
    TRACK_DISTANCE_THRESHOLD,
    ULTRALYTICS_CONFIG_DIR,
)

ULTRALYTICS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

from ultralytics import YOLO


class VisionEngine:
    def __init__(self) -> None:
        self.model_path = MODEL_PATH if MODEL_PATH.exists() else FALLBACK_MODEL_PATH
        self.model_status = "YOLOv8s active" if MODEL_PATH.exists() else "YOLOv8n fallback; add yolov8s.pt for production mode"
        self.model = YOLO(str(self.model_path))
        self.tracks: dict[str, dict[str, Any]] = {}

    def decode_frame(self, image_data: str) -> np.ndarray:
        encoded = image_data.split(",", 1)[1] if "," in image_data else image_data
        image_bytes = base64.b64decode(encoded)
        frame = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Unable to decode camera frame")
        return frame

    def enhance_low_light(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        brightness = float(np.mean(lightness))
        if brightness > 92:
            return frame
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = cv2.merge((clahe.apply(lightness), channel_a, channel_b))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    def detect(self, frame: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        started = time.perf_counter()
        prepared = self.enhance_low_light(frame)
        results = self.model.predict(
            prepared,
            conf=BASE_CONFIDENCE,
            iou=IOU_THRESHOLD,
            imgsz=CPU_IMAGE_SIZE,
            max_det=MAX_DETECTIONS,
            device="cpu",
            verbose=False,
        )

        raw = []
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())
                label = str(self.model.names[cls_id])
                bbox = [float(value) for value in box.xyxy[0].tolist()]
                if self._passes_quality_gate(label, confidence, bbox):
                    raw.append({"object": label, "confidence": confidence, "bbox": bbox})

        smoothed = [self._smooth_detection(item) for item in raw]
        metrics = {
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "frame_width": int(frame.shape[1]),
            "frame_height": int(frame.shape[0]),
            "raw_detection_count": len(raw),
            "active_tracks": len(self.tracks),
            "blip_scene_caption": caption_frame(prepared),
            "cpu_profile": "Intel UHD 620 / CPU-only optimized",
        }
        return smoothed, metrics

    def _passes_quality_gate(self, label: str, confidence: float, bbox: list[float]) -> bool:
        width = max(0.0, bbox[2] - bbox[0])
        height = max(0.0, bbox[3] - bbox[1])
        area = width * height
        threshold = BASE_CONFIDENCE
        if label in {"person", "chair", "dining table"}:
            threshold = 0.48
        if label in {"cell phone", "remote", "mouse", "keyboard"}:
            threshold = 0.38
        return confidence >= threshold and area >= 400

    def _smooth_detection(self, detection: dict[str, Any]) -> dict[str, Any]:
        center = self._center(detection["bbox"])
        track_id = self._match_track(detection["object"], center)
        previous = self.tracks.get(track_id)
        if previous:
            detection["confidence"] = (
                previous["confidence"] * (1 - SMOOTHING_ALPHA)
                + detection["confidence"] * SMOOTHING_ALPHA
            )
            detection["bbox"] = [
                previous["bbox"][index] * (1 - SMOOTHING_ALPHA)
                + detection["bbox"][index] * SMOOTHING_ALPHA
                for index in range(4)
            ]
        self.tracks[track_id] = {
            "object": detection["object"],
            "center": self._center(detection["bbox"]),
            "confidence": detection["confidence"],
            "bbox": detection["bbox"],
            "updated": time.time(),
        }
        self._prune_tracks()
        enriched = self._reasoning(detection["object"], round(detection["confidence"], 2))
        return {
            "id": track_id,
            "object": enriched["object_type"],
            "confidence": round(detection["confidence"], 4),
            "confidence_percent": int(round(detection["confidence"] * 100)),
            "bbox": [round(value, 2) for value in detection["bbox"]],
            **enriched,
        }

    def _match_track(self, label: str, center: tuple[float, float]) -> str:
        best_id = ""
        best_distance = TRACK_DISTANCE_THRESHOLD
        for track_id, track in self.tracks.items():
            if track["object"] != label:
                continue
            distance = math.dist(center, track["center"])
            if distance < best_distance:
                best_id = track_id
                best_distance = distance
        return best_id or f"trk-{uuid.uuid4().hex[:8]}"

    def _prune_tracks(self) -> None:
        cutoff = time.time() - 8
        self.tracks = {key: value for key, value in self.tracks.items() if value["updated"] >= cutoff}

    @staticmethod
    def _center(bbox: list[float]) -> tuple[float, float]:
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    @staticmethod
    @lru_cache(maxsize=128)
    def _reasoning(label: str, confidence: float) -> dict[str, str]:
        return enrich_with_ollama(label, confidence)
