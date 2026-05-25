"""Created by Rishab Vishwakarma."""

from pathlib import Path


APP_NAME = "Rishab AI Vision System"
OWNER = "Rishab Vishwakarma"

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8s.pt"
FALLBACK_MODEL_PATH = BASE_DIR / "yolov8n.pt"
LOG_DIR = BASE_DIR / "logs"
ULTRALYTICS_CONFIG_DIR = BASE_DIR / ".ultralytics"

OLLAMA_ENDPOINT = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "phi3:mini"

CAMERA_SCAN_LIMIT = 5
CPU_IMAGE_SIZE = 640
BASE_CONFIDENCE = 0.42
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 12
SMOOTHING_ALPHA = 0.62
TRACK_DISTANCE_THRESHOLD = 110
