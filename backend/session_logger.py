"""Created by Rishab Vishwakarma."""

import json
import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from config import LOG_DIR


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


class SessionLogger:
    def __init__(self) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)

    def new_session_id(self) -> str:
        return f"rishab-vision-{uuid.uuid4().hex[:10]}"

    def session_file(self, session_id: str) -> Path:
        safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in "-_")
        return LOG_DIR / f"{safe_id}.jsonl"

    def append(self, session_id: str, payload: dict[str, Any]) -> None:
        event = {
            "timestamp": now_iso(),
            "session_id": session_id,
            "system": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "python": platform.python_version(),
            },
            **payload,
        }
        with self.session_file(session_id).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def read_session(self, session_id: str) -> list[dict[str, Any]]:
        path = self.session_file(session_id)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def list_sessions(self) -> list[dict[str, Any]]:
        sessions = []
        for path in sorted(LOG_DIR.glob("*.jsonl"), key=lambda item: item.stat().st_mtime, reverse=True):
            sessions.append(
                {
                    "session_id": path.stem,
                    "updated_at": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
                    "size_bytes": path.stat().st_size,
                }
            )
        return sessions
