# Rishab AI Vision System

Created by Rishab Vishwakarma

Rishab AI Vision System is a local, production-focused AI detection dashboard for webcam-based object recognition, reasoning, logging, and export. It is designed for Windows, CPU-only inference, Intel UHD 620 class graphics, and 16GB RAM environments.

## Architecture

Frontend:

- React
- TailwindCSS
- Framer Motion
- Responsive cinematic glassmorphism dashboard

Backend:

- FastAPI
- OpenCV
- YOLOv8s primary detection model
- Optional YOLOv8n fallback when `yolov8s.pt` is not present
- Local Ollama reasoning with Phi-3 Mini
- Optional BLIP image captioning through local Transformers assets
- JSON Lines session logging and export endpoints

## Features

- Premium startup animation and terminal-style initialization visuals
- Multi-camera browser webcam selection
- CPU-optimized frame processing
- Low-light image enhancement
- Confidence filtering and simple detection smoothing
- Object tracking IDs across frames
- Detailed object analysis with material, category, confidence, and reasoning
- JSON session logs with timestamps, detections, camera source, metrics, and session data
- Exportable JSON logs and text AI reports

## Backend Setup

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Place `yolov8s.pt` in `backend\yolov8s.pt` for the production detector. If the file is missing, the backend can fall back to `backend\yolov8n.pt` so development remains usable.

Start the backend:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

For local reasoning, install Ollama and run:

```bash
ollama pull phi3:mini
ollama serve
```

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal, usually `http://localhost:5173`.

## Exports

After detections begin, the frontend exposes:

- JSON session export
- AI report export

Backend endpoints:

- `GET /status`
- `GET /cameras`
- `POST /detect`
- `GET /sessions`
- `GET /export/session/{session_id}`
- `GET /export/report/{session_id}`
