"""End-to-end test for Web Upload -> Background Job Queue -> Verification -> Delete Run."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app
from pipeline.config import BASELINE_DIR, CURRENT_DIR


def test_web_upload_lifecycle() -> None:
    client = TestClient(app)
    b_vid = BASELINE_DIR / "demo_day1.mp4"
    b_gpx = BASELINE_DIR / "demo_day1.gpx"
    c_vid = CURRENT_DIR / "demo_day2.mp4"
    c_gpx = CURRENT_DIR / "demo_day2.gpx"

    for p in (b_vid, b_gpx, c_vid, c_gpx):
        assert p.exists(), f"Missing demo file {p}"

    with (
        b_vid.open("rb") as fv1,
        b_gpx.open("rb") as fg1,
        c_vid.open("rb") as fv2,
        c_gpx.open("rb") as fg2,
    ):
        resp = client.post(
            "/api/runs/upload",
            data={
                "run_name": "E2E Web Upload Test",
                "step_m": "2.5",
                "use_local_ai": "true",
                "use_vlm": "true",
            },
            files={
                "baseline_video": ("demo_day1.mp4", fv1, "video/mp4"),
                "baseline_gps": ("demo_day1.gpx", fg1, "application/gpx+xml"),
                "current_video": ("demo_day2.mp4", fv2, "video/mp4"),
                "current_gps": ("demo_day2.gpx", fg2, "application/gpx+xml"),
            },
        )
    assert resp.status_code == 202, f"Upload failed: {resp.status_code} {resp.text}"
    payload = resp.json()
    job_id = payload["job_id"]
    run_id = payload["run_id"]
    print(f"Uploaded job={job_id}, run_id={run_id}")

    deadline = time.time() + 180
    final_job = None
    while time.time() < deadline:
        j_resp = client.get(f"/api/jobs/{job_id}")
        assert j_resp.status_code == 200
        job = j_resp.json()["job"]
        if job["status"] in ("completed", "failed"):
            final_job = job
            break
        time.sleep(1.5)

    assert final_job is not None, "Job timed out"
    assert final_job["status"] == "completed", f"Job failed: {final_job}"

    events_resp = client.get(f"/api/events?run_id={run_id}")
    assert events_resp.status_code == 200
    events = events_resp.json()["events"]
    assert len(events) >= 3, f"Expected >= 3 events from uploaded demo videos, got {len(events)}"
    print(f"Upload job completed with {len(events)} verified events:")
    for ev in events:
        print(f"  - {ev['dist_m']}m | {ev['category']} | {ev['verified_by']} | {ev['title_vi']}")

    # Verify assets work and cleanup test run
    img_resp = client.get(events[0]["pano_after_url"])
    assert img_resp.status_code == 200 and len(img_resp.content) > 1000

    del_resp = client.delete(f"/api/runs/{run_id}")
    assert del_resp.status_code == 200
    assert all(r["run_id"] != run_id for r in client.get("/api/runs").json()["runs"])
    print("WEB UPLOAD -> BACKGROUND JOB -> VLM -> DELETE LIFECYCLE PASSED!")


if __name__ == "__main__":
    test_web_upload_lifecycle()
