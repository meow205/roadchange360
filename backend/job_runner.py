"""Single-worker background job queue running the 4-stage pipeline for web uploads."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from backend.database import upsert_job
from pipeline.config import PROJECT_ROOT

_EXECUTOR = ThreadPoolExecutor(max_workers=1)


def _run_subprocess_stage(
    job_id: str,
    run_id: str,
    run_name: str,
    stage_num: int,
    stage_label: str,
    start_pct: int,
    script_name: str,
    extra_args: list[str],
    env: dict[str, str],
    log_lines: deque[str],
) -> None:
    upsert_job(
        job_id=job_id,
        run_id=run_id,
        run_name=run_name,
        status="running",
        current_stage=stage_num,
        stage_label=stage_label,
        progress_pct=start_pct,
        log_tail="\n".join(log_lines),
    )

    cmd = [sys.executable, str(PROJECT_ROOT / "pipeline" / script_name), *extra_args]
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        clean = line.rstrip()
        if clean:
            log_lines.append(clean)
            upsert_job(
                job_id=job_id,
                run_id=run_id,
                run_name=run_name,
                status="running",
                current_stage=stage_num,
                stage_label=stage_label,
                progress_pct=start_pct,
                log_tail="\n".join(log_lines),
            )

    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"{script_name} thất bại (exit code {code}): {log_lines[-1] if log_lines else ''}")


def _execute_job(
    job_id: str,
    run_id: str,
    run_name: str,
    job_dir: Path,
    baseline_video: Path,
    baseline_gps: Path | None,
    current_video: Path,
    current_gps: Path | None,
    step_m: float,
    use_local_ai: bool,
    use_vlm: bool,
    gemini_api_key_override: str | None,
) -> None:
    work_dir = job_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    log_lines: deque[str] = deque(maxlen=20)

    env = dict(os.environ)
    env["ROADCHANGE_WORKSPACE"] = str(work_dir)
    env["PYTHONUNBUFFERED"] = "1"
    if gemini_api_key_override:
        env["GEMINI_API_KEY"] = gemini_api_key_override.strip()

    try:
        s1_args = [
            "--baseline-video",
            str(baseline_video),
            "--current-video",
            str(current_video),
            "--step-m",
            str(step_m),
        ]
        if baseline_gps:
            s1_args += ["--baseline-gps", str(baseline_gps)]
        if current_gps:
            s1_args += ["--current-gps", str(current_gps)]

        _run_subprocess_stage(
            job_id,
            run_id,
            run_name,
            1,
            "Bước 1/4: Trích keyframe GPS & cắt 4 góc nhìn 360°",
            12,
            "01_extract_views.py",
            s1_args,
            env,
            log_lines,
        )
        _run_subprocess_stage(
            job_id,
            run_id,
            run_name,
            2,
            "Bước 2/4: Khớp tọa độ tuyến đường & căn chỉnh góc nhìn",
            38,
            "02_match_and_align.py",
            [],
            env,
            log_lines,
        )
        _run_subprocess_stage(
            job_id,
            run_id,
            run_name,
            3,
            "Bước 3/4: Lọc ứng viên nghi ngờ" + (" (YOLO + DINOv2)" if use_local_ai else " (OpenCV)"),
            62,
            "03_filter_candidates.py",
            ["--use-local-ai"] if use_local_ai else [],
            env,
            log_lines,
        )
        s4_args = ["--run-id", run_id, "--run-name", run_name]
        if not use_vlm:
            s4_args.append("--no-vlm")
        _run_subprocess_stage(
            job_id,
            run_id,
            run_name,
            4,
            "Bước 4/4: Hậu kiểm Gemini VLM & xuất kết quả lên Web" if use_vlm else "Bước 4/4: Gom cụm & xuất lên Web",
            82,
            "04_vlm_verify.py",
            s4_args,
            env,
            log_lines,
        )

        upsert_job(
            job_id=job_id,
            run_id=run_id,
            run_name=run_name,
            status="completed",
            current_stage=4,
            stage_label="Hoàn tất phân tích",
            progress_pct=100,
            log_tail="\n".join(log_lines),
        )
    except Exception as exc:
        log_lines.append(f"LỖI: {exc}")
        upsert_job(
            job_id=job_id,
            run_id=run_id,
            run_name=run_name,
            status="failed",
            stage_label="Xử lý thất bại",
            progress_pct=100,
            log_tail="\n".join(log_lines),
            error_message=str(exc),
        )
    finally:
        # Remove heavy raw videos and intermediate frames after final event assets are exported
        shutil.rmtree(job_dir, ignore_errors=True)


def enqueue_pipeline_job(**kwargs) -> None:
    """Queue a web-uploaded pipeline job on the single background worker."""
    upsert_job(
        job_id=kwargs["job_id"],
        run_id=kwargs["run_id"],
        run_name=kwargs["run_name"],
        status="queued",
        current_stage=0,
        stage_label="Đang xếp hàng xử lý...",
        progress_pct=5,
        log_tail="Đã nhận file upload. Đang chờ lượt xử lý...",
    )
    _EXECUTOR.submit(_execute_job, **kwargs)
