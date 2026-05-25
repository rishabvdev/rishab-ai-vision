"""Created by Rishab Vishwakarma."""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware # type: ignore
from fastapi.responses import JSONResponse, PlainTextResponse

from config import APP_NAME, CAMERA_SCAN_LIMIT, LOG_DIR, OLLAMA_MODEL, OWNER
from schemas import DetectResponse, FrameData, SystemStatus
from session_logger import SessionLogger, now_iso
from vision_engine import VisionEngine


app = FastAPI(title=APP_NAME, version="1.0.0")
engine = VisionEngine()
logger = SessionLogger()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/status", response_model=SystemStatus)
def status() -> SystemStatus:
    return SystemStatus(
        app=APP_NAME,
        owner=OWNER,
        status="online",
        model=engine.model_status,
        ollama_model=OLLAMA_MODEL,
        cpu_optimized=True,
        logs_path=str(LOG_DIR),
    )


@app.get("/cameras")
def cameras() -> dict[str, object]:
    available = []
    try:
        import cv2

        for index in range(CAMERA_SCAN_LIMIT):
            capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            is_available = bool(capture.isOpened())
            capture.release()
            available.append({"id": index, "label": f"Camera {index}", "available": is_available})
    except Exception as exc:
        return {"cameras": [], "error": str(exc)}
    return {"cameras": available}


@app.post("/detect", response_model=DetectResponse)
def detect(data: FrameData) -> DetectResponse:
    session_id = data.session_id or logger.new_session_id()
    try:
        frame = engine.decode_frame(data.image)
        detections, metrics = engine.detect(frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Vision pipeline error: {exc}") from exc

    payload = {
        "camera_source": data.camera_source,
        "detections": detections,
        "metrics": metrics,
        "model": engine.model_status,
    }
    logger.append(session_id, payload)

    return DetectResponse(
        app=APP_NAME,
        owner=OWNER,
        session_id=session_id,
        timestamp=now_iso(),
        detections=detections,
        metrics=metrics,
        model=engine.model_path.name,
        model_status=engine.model_status,
    )


@app.get("/sessions")
def sessions() -> dict[str, object]:
    return {"sessions": logger.list_sessions()}


@app.get("/export/session/{session_id}")
def export_session(session_id: str) -> JSONResponse:
    records = logger.read_session(session_id)
    if not records:
        raise HTTPException(status_code=404, detail="Session log not found")
    return JSONResponse(
        {
            "app": APP_NAME,
            "owner": OWNER,
            "session_id": session_id,
            "records": records,
        },
        headers={"Content-Disposition": f'attachment; filename="{session_id}.json"'},
    )


@app.get("/export/report/{session_id}")
def export_report(session_id: str) -> PlainTextResponse:
    records = logger.read_session(session_id)
    if not records:
        raise HTTPException(status_code=404, detail="Session log not found")
    lines = [
        f"{APP_NAME}",
        f"Created by {OWNER}",
        f"Session: {session_id}",
        "",
    ]
    for record in records:
        detections = record.get("detections", [])
        lines.append(f"{record.get('timestamp')} | {len(detections)} detections")
        for item in detections:
            lines.append(
                f"- {item.get('object')} | {item.get('confidence_percent')}% | "
                f"{item.get('ai_reasoning_summary')}"
            )
    return PlainTextResponse(
        "\n".join(lines),
        headers={"Content-Disposition": f'attachment; filename="{session_id}-report.txt"'},
    )
