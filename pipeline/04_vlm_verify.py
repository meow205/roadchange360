"""Stage 4: VLM verification (Gemini API), spatial DBSCAN clustering, and SQLite export."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Literal

import cv2
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import init_db, insert_run_and_events
from pipeline.config import (
    DBSCAN_CLUSTER_RADIUS_M,
    FRAMES_BASELINE_DIR,
    FRAMES_CURRENT_DIR,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    STATIC_EVENTS_DIR,
    WORKSPACE_DIR,
)
from pipeline.geo_utils import haversine_m


class VlmChangeDecision(BaseModel):
    """Structured JSON output expected from Gemini Vision API."""

    is_real_change: bool = Field(
        description="True nếu có thay đổi vật lý thực sự (ổ gà, biển báo, nhà/công trình, tai nạn, vật cản); False nếu chỉ do bóng nắng, ánh sáng hoặc xe đang chạy qua."
    )
    category: Literal["o_ga_o_voi", "bien_bao", "tai_nan", "nha_cong_trinh", "khac"] = Field(
        description="Phân loại chính xác đối tượng thay đổi."
    )
    change_status: Literal["moi_phat_sinh", "bien_mat_hu_hong", "ton_tai_tu_truoc"] = Field(
        default="moi_phat_sinh"
    )
    severity: Literal["low", "medium", "high"] = Field(default="medium")
    title_vi: str = Field(description="Tiêu đề ngắn gọn tiếng Việt (< 10 từ).")
    description_vi: str = Field(description="Mô tả rõ sự khác biệt giữa 3 ngày trước và hôm nay bằng tiếng Việt.")
    confidence: float = Field(ge=0.0, le=1.0, default=0.85)


class BatchVlmDecisionItem(VlmChangeDecision):
    """Single candidate verification result within a batched VLM call."""

    candidate_id: int


class BatchVlmResponse(BaseModel):
    """Batched JSON response returned by Gemini Vision API."""

    decisions: list[BatchVlmDecisionItem]


FALLBACK_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]


def _encode_sbs_for_vlm(sbs_path: Path) -> bytes:
    img = cv2.imread(str(sbs_path))
    if img is None:
        return sbs_path.read_bytes()
    resized = cv2.resize(img, (800, 400), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes() if ok else sbs_path.read_bytes()


def _verify_batch_with_gemini(
    client,
    batch: list[dict],
    active_model_ref: list[str],
) -> tuple[dict[int, dict], str | None]:
    """Verify up to 6 candidates in a single Gemini call (cuts RPM usage 6x and prevents burst 503s)."""
    from google.genai import types

    contents: list = []
    for cand in batch:
        contents.append(f"Candidate ID {cand['candidate_id']} — Góc nhìn: {cand['view_label_vi']}:")
        contents.append(
            types.Part.from_bytes(
                data=_encode_sbs_for_vlm(PROJECT_ROOT / cand["sbs_path"]),
                mime_type="image/jpeg",
            )
        )

    prompt = (
        "Bạn là hệ thống giám sát cung đường bằng camera 360° gắn trên xe máy.\n"
        "Với MỖI Candidate ID ở trên: ảnh bên trái là 3 ngày trước (BEFORE), ảnh bên phải là hôm nay (AFTER), ô đỏ là vùng nghi ngờ.\n"
        "Hãy đánh giá từng Candidate ID và trả về JSON decisions đầy đủ:\n"
        "1. ĐẶT is_real_change=false NẾU vùng khoanh đỏ chỉ là:\n"
        "   - Bóng nắng, thay đổi độ sáng/màu trời;\n"
        "   - Sai lệch góc chụp, méo hình, vạch kẻ đường/vạch qua đường/cạnh cửa sổ bị dịch nhẹ hoặc xe chạy qua không phải tai nạn;\n"
        "   - Không có vật thể hay hư hỏng vật lý thực sự mới/biến mất.\n"
        "2. CHỈ ĐẶT is_real_change=true NẾU thấy rõ thay đổi/sự cố vật lý:\n"
        "   - 'o_ga_o_voi': ổ gà, hố sụt, vết nứt/lõm tối màu trên mặt đường.\n"
        "   - 'bien_bao': biển báo giao thông mới, bị mất, nghiêng/đổ.\n"
        "   - 'tai_nan': tai nạn giao thông, xe đổ ngã, cọc tiêu cảnh báo/vật cản lớn chắn làn đường.\n"
        "   - 'nha_cong_trinh': nhà/công trình xây mới, sửa chữa, giàn giáo/lưới che, thay đổi mặt tiền.\n"
        "   - 'khac': đống rác, vật liệu xây dựng, cây đổ, vật cản lạ.\n"
    )
    contents.append(prompt)

    tried: set[str] = set()
    last_err = "Unknown VLM error"
    for _ in range(len(FALLBACK_GEMINI_MODELS) + 1):
        model_name = active_model_ref[0]
        tried.add(model_name)
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=BatchVlmResponse,
                    temperature=0.1,
                ),
            )
            parsed = BatchVlmResponse.model_validate_json(resp.text)
            mapped: dict[int, dict] = {}
            for item in parsed.decisions:
                data = item.model_dump()
                cid = data.pop("candidate_id")
                mapped[cid] = {**data, "verified_by": f"gemini:{model_name}"}
            return mapped, None
        except Exception as exc:
            last_err = str(exc)
            if any(code in last_err for code in ("404", "503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED")):
                next_model = next((m for m in FALLBACK_GEMINI_MODELS if m not in tried), None)
                if next_model:
                    print(f"[Stage 4] Model '{model_name}' tạm lỗi/quá tải -> chuyển sang '{next_model}'")
                    active_model_ref[0] = next_model
                    continue
            if "429" in last_err or "quota" in last_err.lower() or "resource_exhausted" in last_err.lower():
                time.sleep(3.0)
                continue
            return {}, last_err
    return {}, last_err


def _verify_local_heuristic(candidate: dict) -> dict:
    """Deterministic fallback when GEMINI_API_KEY is not configured yet."""
    view = candidate["view_name"]
    x, y, bw, bh = candidate["bbox_xywh"]
    after_img = cv2.imread(str(PROJECT_ROOT / candidate["after_path"]))
    roi = after_img[y : y + bh, x : x + bw] if after_img is not None else None

    if view == "road":
        return {
            "is_real_change": True,
            "category": "o_ga_o_voi",
            "change_status": "moi_phat_sinh",
            "severity": "high" if bw * bh > 8000 else "medium",
            "title_vi": "Phát hiện hư hỏng / ổ gà mặt đường",
            "description_vi": "Xuất hiện vùng biến dạng tối màu mới trên mặt đường so với dữ liệu 3 ngày trước.",
            "confidence": min(0.95, 0.55 + candidate["change_score"]),
            "verified_by": "local_heuristic",
        }

    # Check red/blue/yellow sign ratio on roadside/front views
    sign_ratio = 0.0
    if roi is not None and roi.size > 0:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        sat_high = (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 70)
        sign_ratio = float(sat_high.mean())

    if view in ("left", "right"):
        if sign_ratio > 0.14 and bw < 160 and bh < 180:
            return {
                "is_real_change": True,
                "category": "bien_bao",
                "change_status": "moi_phat_sinh",
                "severity": "medium",
                "title_vi": f"Thay đổi biển báo ({candidate['view_label_vi']})",
                "description_vi": "Phát hiện biển báo có thay đổi vị trí hoặc mới lắp đặt so với 3 ngày trước.",
                "confidence": min(0.92, 0.55 + candidate["change_score"]),
                "verified_by": "local_heuristic",
            }
        if bh >= 110 or bw >= 130:
            return {
                "is_real_change": True,
                "category": "nha_cong_trinh",
                "change_status": "moi_phat_sinh",
                "severity": "low",
                "title_vi": f"Thay đổi mặt tiền / công trình ({candidate['view_label_vi']})",
                "description_vi": "Khu vực nhà hoặc công trình ven đường có sự thay đổi cấu trúc/mặt tiền.",
                "confidence": min(0.90, 0.50 + candidate["change_score"]),
                "verified_by": "local_heuristic",
            }
        return {
            "is_real_change": True,
            "category": "khac",
            "change_status": "moi_phat_sinh",
            "severity": "low",
            "title_vi": f"Vật cản / biến động ven đường ({candidate['view_label_vi']})",
            "description_vi": "Phát hiện vật thể hoặc đống vật liệu mới xuất hiện sát lề đường.",
            "confidence": min(0.88, 0.50 + candidate["change_score"]),
            "verified_by": "local_heuristic",
        }

    # Front view: accident / obstacle ahead
    return {
        "is_real_change": True,
        "category": "tai_nan" if bw * bh > 9000 else "khac",
        "change_status": "moi_phat_sinh",
        "severity": "high" if bw * bh > 9000 else "medium",
        "title_vi": "Cảnh báo sự cố / vật cản phía trước",
        "description_vi": "Phát hiện sự cố hoặc vật cản bất thường nằm trên làn đường phía trước so với 3 ngày trước.",
        "confidence": min(0.93, 0.55 + candidate["change_score"]),
        "verified_by": "local_heuristic",
    }


def _spatial_nms_group(items: list[dict], group_key: str, radius_m: float, score_fn) -> list[dict]:
    """Greedy spatial Non-Maximum Suppression by GPS radius (avoids DBSCAN chain merging)."""
    if not items:
        return []
    kept: list[dict] = []
    buckets: dict[str, list[dict]] = {}
    for item in items:
        buckets.setdefault(item[group_key], []).append(item)

    for _, bucket in buckets.items():
        ordered = sorted(bucket, key=score_fn, reverse=True)
        suppressed = [False] * len(ordered)
        for i, cand in enumerate(ordered):
            if suppressed[i]:
                continue
            cluster_count = 1
            for j in range(i + 1, len(ordered)):
                if suppressed[j]:
                    continue
                d = float(haversine_m(cand["lat"], cand["lon"], ordered[j]["lat"], ordered[j]["lon"]))
                if d <= radius_m:
                    suppressed[j] = True
                    cluster_count += 1
            cand_copy = dict(cand)
            cand_copy["frame_count"] = cluster_count
            kept.append(cand_copy)
    return kept


def _precluster_candidates_by_view(candidates: list[dict], radius_m: float) -> list[dict]:
    """Group consecutive candidates by (view_name, GPS radius) before VLM to cut API calls."""
    reps = _spatial_nms_group(
        candidates,
        group_key="view_name",
        radius_m=radius_m,
        score_fn=lambda g: g["change_score"] * (0.7 + 0.3 * min(1.0, (g["bbox_xywh"][2] * g["bbox_xywh"][3]) / 12000.0)),
    )
    reps.sort(key=lambda it: it["change_score"], reverse=True)
    return reps


def _cluster_events_dbscan(verified: list[dict], radius_m: float) -> list[dict]:
    """Deduplicate verified detections per category using greedy GPS spatial NMS."""
    clustered = _spatial_nms_group(
        verified,
        group_key="category",
        radius_m=radius_m,
        score_fn=lambda g: g["confidence"] * g["change_score"],
    )
    clustered.sort(key=lambda it: it["dist_m"])
    return clustered


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: VLM verify, DBSCAN cluster & export to Web DB")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--run-name", type=str, default="Kiểm tra cung đường (3 ngày trước vs Hôm nay)")
    parser.add_argument("--no-vlm", action="store_true", help="Force local heuristic without calling Gemini API")
    parser.add_argument("--max-vlm-calls", type=int, default=45)
    parser.add_argument("--cluster-radius-m", type=float, default=DBSCAN_CLUSTER_RADIUS_M)
    args = parser.parse_args()

    candidates_data = json.loads((WORKSPACE_DIR / "candidates.json").read_text(encoding="utf-8"))
    raw_candidates = candidates_data["candidates"]
    candidates = _precluster_candidates_by_view(raw_candidates, args.cluster_radius_m)[: args.max_vlm_calls]
    base_manifest = json.loads((FRAMES_BASELINE_DIR / "manifest.json").read_text(encoding="utf-8"))
    curr_manifest = json.loads((FRAMES_CURRENT_DIR / "manifest.json").read_text(encoding="utf-8"))

    use_vlm = bool(GEMINI_API_KEY) and not args.no_vlm
    client = None
    if use_vlm:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=35000, retry_options=types.HttpRetryOptions(attempts=1)),
        )
        print(
            f"[Stage 4] Đã gom {len(raw_candidates)} ứng viên -> {len(candidates)} cụm đại diện; "
            f"đang hậu kiểm theo lô (batch=6) bằng Gemini API ({GEMINI_MODEL})..."
        )
    else:
        print(
            f"[Stage 4] Đã gom {len(raw_candidates)} ứng viên -> {len(candidates)} cụm đại diện; "
            f"dùng phân loại local heuristic..."
        )

    verified: list[dict] = []
    active_model_ref = [GEMINI_MODEL]
    vlm_real = 0
    vlm_rejected = 0
    vlm_errors = 0

    if client is not None:
        batch_size = 6
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            if start > 0:
                time.sleep(1.5)
            decisions_map, err = _verify_batch_with_gemini(client, batch, active_model_ref)
            if err is not None:
                vlm_errors += len(batch)
                print(f"[Stage 4] Batch lỗi: {err}")
                if vlm_errors >= 12 and vlm_real == 0 and vlm_rejected == 0:
                    raise RuntimeError(
                        f"Gemini VLM thất bại ({err}). Hãy kiểm tra GEMINI_API_KEY / kết nối mạng hoặc chạy với --no-vlm."
                    )
                continue

            for cand in batch:
                decision = decisions_map.get(cand["candidate_id"])
                if decision is None:
                    vlm_errors += 1
                    continue
                if decision["is_real_change"]:
                    vlm_real += 1
                    verified.append({**cand, **decision})
                else:
                    vlm_rejected += 1

        print(
            f"[Stage 4] Kết quả Gemini VLM ({active_model_ref[0]}): "
            f"{vlm_real} thay đổi thật | {vlm_rejected} bị loại bỏ (nhiễu/sai lệch) | {vlm_errors} thiếu/lỗi"
        )
    else:
        for cand in candidates:
            decision = _verify_local_heuristic(cand)
            if decision["is_real_change"]:
                verified.append({**cand, **decision})

    deduped = _cluster_events_dbscan(verified, args.cluster_radius_m)

    run_id = args.run_id or f"run_{int(time.time())}"
    run_events_dir = STATIC_EVENTS_DIR / run_id
    if run_events_dir.exists():
        shutil.rmtree(run_events_dir)
    run_events_dir.mkdir(parents=True, exist_ok=True)

    final_events: list[dict] = []
    for idx, ev in enumerate(deduped):
        ev_dir = run_events_dir / f"event_{idx:04d}"
        ev_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(PROJECT_ROOT / ev["before_path"], ev_dir / "before.jpg")
        shutil.copy2(PROJECT_ROOT / ev["after_path"], ev_dir / "after.jpg")
        shutil.copy2(PROJECT_ROOT / ev["diff_path"], ev_dir / "diff.jpg")
        shutil.copy2(PROJECT_ROOT / ev["pano_baseline"], ev_dir / "pano_before.jpg")
        shutil.copy2(PROJECT_ROOT / ev["pano_current"], ev_dir / "pano_after.jpg")

        rel_base = f"/static/events/{run_id}/event_{idx:04d}"
        final_events.append(
            {
                "event_id": f"{run_id}_ev_{idx:04d}",
                "lat": ev["lat"],
                "lon": ev["lon"],
                "dist_m": ev["dist_m"],
                "view_name": ev["view_name"],
                "view_label_vi": ev["view_label_vi"],
                "category": ev["category"],
                "change_status": ev["change_status"],
                "severity": ev["severity"],
                "title_vi": ev["title_vi"],
                "description_vi": ev["description_vi"],
                "confidence": round(float(ev["confidence"]), 3),
                "bbox_xywh": ev["bbox_xywh"],
                "image_size": ev["image_size"],
                "verified_by": ev["verified_by"],
                "review_status": "pending",
                "before_url": f"{rel_base}/before.jpg",
                "after_url": f"{rel_base}/after.jpg",
                "diff_url": f"{rel_base}/diff.jpg",
                "pano_before_url": f"{rel_base}/pano_before.jpg",
                "pano_after_url": f"{rel_base}/pano_after.jpg",
            }
        )

    init_db()
    insert_run_and_events(
        run_id=run_id,
        run_name=args.run_name,
        baseline_route=base_manifest["gps_points"],
        current_route=curr_manifest["gps_points"],
        events=final_events,
    )
    print(f"[Stage 4] Hoàn tất! Xuất {len(final_events)} sự kiện khác biệt (sau DBSCAN) vào SQLite cho Web Dashboard.")


if __name__ == "__main__":
    main()
