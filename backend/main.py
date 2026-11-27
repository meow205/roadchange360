"""FastAPI backend serving RoadChange 360 Web Dashboard, upload pipeline, and event APIs."""

from __future__ import annotations

import re
import sys
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import (
    delete_run,
    get_job,
    get_run,
    init_db,
    list_events,
    list_jobs,
    list_runs,
    update_event_review,
)
from backend.job_runner import enqueue_pipeline_job
from pipeline.config import (
    BACKEND_DIR,
    CATEGORIES,
    FRONTEND_DIR,
    GEMINI_API_KEY,
    SAMPLE_DISTANCE_M,
    STATIC_EVENTS_DIR,
)

STATIC_EVENTS_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTS = {".mp4", ".insv", ".mov", ".mkv", ".avi"}
ALLOWED_GPS_EXTS = {".gpx", ".csv", ".srt"}
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks to protect 8GB RAM

app = FastAPI(title="RoadChange 360° API", version="1.1.0")
app.mount("/static", StaticFiles(directory=str(BACKEND_DIR / "static")), name="static")
app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR)), name="assets")


class EventReviewPatch(BaseModel):
    """Payload to verify or dismiss a detected change from the Web UI."""

    review_status: Literal["pending", "verified", "dismissed"]
    category: str | None = None


def _sanitize_filename(name: str, fallback: str) -> str:
    base = Path(name or fallback).name
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return clean or fallback


async def _save_upload_streaming(upload: UploadFile, dest_path: Path, allowed_exts: set[str], label: str) -> Path:
    safe_name = _sanitize_filename(upload.filename or "", f"{label}.bin")
    ext = Path(safe_name).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"File '{safe_name}' không đúng định dạng cho phép ({', '.join(sorted(allowed_exts))}).",
        )
    dest_path = dest_path.parent / safe_name
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with dest_path.open("wb") as out:
        while True:
            chunk = await upload.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    await upload.close()
    if total == 0:
        raise HTTPException(status_code=400, detail=f"File '{safe_name}' bị rỗng (0 bytes).")
    return dest_path


@app.on_event("startup")
def _startup() -> None:
    init_db()


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend chưa được tạo.")
    return FileResponse(str(index_file))


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "gemini_configured": bool(GEMINI_API_KEY),
        "categories": CATEGORIES,
    }


@app.get("/api/runs")
def api_list_runs() -> dict:
    return {"runs": list_runs()}


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str) -> dict:
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy chuyến kiểm tra.")
    events = list_events(run_id=run_id)
    counts = {cat: 0 for cat in CATEGORIES}
    for ev in events:
        counts[ev["category"]] = counts.get(ev["category"], 0) + 1
    return {**run, "category_counts": counts}


@app.delete("/api/runs/{run_id}")
def api_delete_run(run_id: str) -> dict:
    if not delete_run(run_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy chuyến kiểm tra để xóa.")
    return {"deleted": run_id}


@app.post("/api/runs/upload", status_code=202)
async def api_upload_run(
    run_name: str = Form(...),
    baseline_video: UploadFile = File(...),
    current_video: UploadFile = File(...),
    baseline_gps: UploadFile | None = File(None),
    current_gps: UploadFile | None = File(None),
    step_m: float = Form(SAMPLE_DISTANCE_M),
    use_local_ai: bool = Form(True),
    use_vlm: bool = Form(True),
    gemini_api_key: str | None = Form(None),
) -> dict:
    """Upload 2 360° videos (+ optional GPX/CSV/SRT) and run the 4-stage pipeline in background."""
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:4]}"
    job_dir = PROJECT_ROOT / "workspace" / "jobs" / job_id

    b_vid = await _save_upload_streaming(
        baseline_video, job_dir / "input" / "baseline" / "video.mp4", ALLOWED_VIDEO_EXTS, "baseline_video"
    )
    c_vid = await _save_upload_streaming(
        current_video, job_dir / "input" / "current" / "video.mp4", ALLOWED_VIDEO_EXTS, "current_video"
    )

    b_gps: Path | None = None
    if baseline_gps and baseline_gps.filename:
        b_gps = await _save_upload_streaming(
            baseline_gps, job_dir / "input" / "baseline" / "track.gpx", ALLOWED_GPS_EXTS, "baseline_gps"
        )
    elif b_vid.suffix.lower() != ".insv":
        raise HTTPException(
            status_code=400,
            detail="Video Baseline (.mp4/.mov) cần kèm theo file GPS (.gpx / .csv / .srt).",
        )

    c_gps: Path | None = None
    if current_gps and current_gps.filename:
        c_gps = await _save_upload_streaming(
            current_gps, job_dir / "input" / "current" / "track.gpx", ALLOWED_GPS_EXTS, "current_gps"
        )
    elif c_vid.suffix.lower() != ".insv":
        raise HTTPException(
            status_code=400,
            detail="Video Hiện tại (.mp4/.mov) cần kèm theo file GPS (.gpx / .csv / .srt).",
        )

    enqueue_pipeline_job(
        job_id=job_id,
        run_id=run_id,
        run_name=run_name.strip() or f"Chuyến kiểm tra {run_id}",
        job_dir=job_dir,
        baseline_video=b_vid,
        baseline_gps=b_gps,
        current_video=c_vid,
        current_gps=c_gps,
        step_m=max(0.5, min(20.0, float(step_m))),
        use_local_ai=bool(use_local_ai),
        use_vlm=bool(use_vlm),
        gemini_api_key_override=gemini_api_key,
    )
    return {"job_id": job_id, "run_id": run_id, "status": "queued"}


@app.get("/api/jobs")
def api_list_jobs() -> dict:
    return {"jobs": list_jobs()}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
    return {"job": job}


@app.get("/api/events")
def api_list_events(
    run_id: str | None = None,
    category: str | None = None,
    severity: str | None = None,
    review_status: str | None = None,
) -> dict:
    events = list_events(run_id=run_id, category=category, severity=severity, review_status=review_status)
    return {"events": events}


@app.patch("/api/events/{event_id}")
def api_patch_event(event_id: str, body: EventReviewPatch) -> dict:
    if body.category and body.category not in CATEGORIES:
        raise HTTPException(status_code=400, detail=f"Category không hợp lệ: {body.category}")
    updated = update_event_review(event_id, body.review_status, body.category)
    if updated is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy sự kiện.")
    return {"event": updated}
