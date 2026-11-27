"""End-to-end verification tests for RoadChange 360 pipeline, DB, and FastAPI server."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app


def verify_api(run_id: str) -> None:
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200, f"GET / failed: {resp.status_code}"
    assert "RoadChange 360°" in resp.text

    health = client.get("/api/health").json()
    assert health["status"] == "ok"

    runs = client.get("/api/runs").json()["runs"]
    assert any(r["run_id"] == run_id for r in runs), f"Run {run_id} missing from /api/runs"

    run_detail = client.get(f"/api/runs/{run_id}").json()
    assert len(run_detail["baseline_route"]) > 5
    assert len(run_detail["current_route"]) > 5

    events = client.get(f"/api/events?run_id={run_id}").json()["events"]
    assert len(events) >= 3, f"Expected >= 3 detected events on demo route, got {len(events)}"

    categories_found = {ev["category"] for ev in events}
    print(f"Verified {len(events)} events across categories: {sorted(categories_found)}")

    # Verify static images and Pannellum 360 panoramas are actually served
    first = events[0]
    for url_field in ("before_url", "after_url", "diff_url", "pano_before_url", "pano_after_url"):
        img_resp = client.get(first[url_field])
        assert img_resp.status_code == 200 and len(img_resp.content) > 1000, f"Broken asset {first[url_field]}"

    # Verify review PATCH endpoint
    patch_resp = client.patch(f"/api/events/{first['event_id']}", json={"review_status": "verified"})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["event"]["review_status"] == "verified"

    # Reset back to pending
    client.patch(f"/api/events/{first['event_id']}", json={"review_status": "pending"})
    print("ALL END-TO-END API & ASSET CHECKS PASSED!")


if __name__ == "__main__":
    target_run = sys.argv[1] if len(sys.argv) > 1 else "demo_run"
    verify_api(target_run)
