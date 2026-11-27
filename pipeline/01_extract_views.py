"""Stage 1: Extract distance-sampled keyframes and 4 perspective views from 360° videos."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import (
    BASELINE_DIR,
    CURRENT_DIR,
    DEFAULT_VIEWS,
    FRAMES_BASELINE_DIR,
    FRAMES_CURRENT_DIR,
    MIN_SAMPLE_DT_SEC,
    PANO_WEB_HEIGHT,
    PANO_WEB_WIDTH,
    SAMPLE_DISTANCE_M,
    WORKSPACE_DIR,
)
from pipeline.geo_utils import load_gps_track, sample_distance_keyframes
from pipeline.projection import EquirectangularProjector, convert_dfisheye_to_equirectangular

VIDEO_EXTS = (".mp4", ".insv", ".mov", ".mkv", ".avi")
GPS_EXTS = (".gpx", ".csv", ".srt")


def _discover_inputs(folder: Path) -> tuple[Path, Path | None]:
    if not folder.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {folder}")
    videos = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise FileNotFoundError(f"Không tìm thấy file video 360 (.mp4/.insv) trong {folder}")
    # Prefer _00.insv or equirectangular mp4 if multiple files exist
    video = next((p for p in videos if p.suffix.lower() == ".mp4"), videos[0])
    gps_files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in GPS_EXTS)
    return video, (gps_files[0] if gps_files else None)


def _process_pass(
    label: str,
    video_path: Path,
    gps_path: Path | None,
    out_dir: Path,
    step_m: float,
    projector: EquirectangularProjector,
    assume_equirect: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    track = load_gps_track(gps_path, video_path=video_path)

    working_video = video_path
    if video_path.suffix.lower() == ".insv" and not assume_equirect:
        converted = WORKSPACE_DIR / f"{label}_equirect.mp4"
        print(f"[{label}] Đang chuyển đổi {video_path.name} từ Dual-Fisheye sang Equirectangular...")
        working_video = convert_dfisheye_to_equirectangular(video_path, converted)

    cap = cv2.VideoCapture(str(working_video))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {working_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = frame_count / fps if frame_count > 0 else track[-1].timestamp_sec

    samples = sample_distance_keyframes(
        track=track,
        video_duration_sec=duration_sec,
        step_m=step_m,
        min_dt_sec=MIN_SAMPLE_DT_SEC,
    )
    print(f"[{label}] Lấy mẫu {len(samples)} keyframes theo khoảng cách {step_m:.1f} m (thời lượng {duration_sec:.1f}s)")

    keyframes_meta: list[dict] = []
    for idx, (pt, dist_m) in enumerate(samples):
        cap.set(cv2.CAP_PROP_POS_MSEC, pt.timestamp_sec * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        pano_web = cv2.resize(frame, (PANO_WEB_WIDTH, PANO_WEB_HEIGHT), interpolation=cv2.INTER_AREA)
        pano_path = out_dir / f"pano_{idx:05d}.jpg"
        cv2.imwrite(str(pano_path), pano_web, [cv2.IMWRITE_JPEG_QUALITY, 86])

        views_meta: dict[str, str] = {}
        for view in DEFAULT_VIEWS:
            persp = projector.project(frame, view)
            view_path = out_dir / f"view_{view.name}_{idx:05d}.jpg"
            cv2.imwrite(str(view_path), persp, [cv2.IMWRITE_JPEG_QUALITY, 90])
            views_meta[view.name] = str(view_path.relative_to(PROJECT_ROOT))

        keyframes_meta.append(
            {
                "idx": idx,
                "timestamp_sec": round(pt.timestamp_sec, 3),
                "lat": round(pt.lat, 7),
                "lon": round(pt.lon, 7),
                "ele": round(pt.ele, 2),
                "heading_deg": round(pt.heading_deg, 2),
                "dist_m": round(dist_m, 2),
                "pano_path": str(pano_path.relative_to(PROJECT_ROOT)),
                "views": views_meta,
            }
        )

    cap.release()

    manifest = {
        "label": label,
        "source_video": str(video_path),
        "gps_points": [
            {"lat": round(p.lat, 7), "lon": round(p.lon, 7), "t": round(p.timestamp_sec, 2)}
            for p in track
        ],
        "keyframes": keyframes_meta,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{label}] Đã lưu {len(keyframes_meta)} keyframes -> {manifest_path}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Extract 360 views by GPS distance")
    parser.add_argument("--baseline-video", type=Path, default=None)
    parser.add_argument("--baseline-gps", type=Path, default=None)
    parser.add_argument("--current-video", type=Path, default=None)
    parser.add_argument("--current-gps", type=Path, default=None)
    parser.add_argument("--step-m", type=float, default=SAMPLE_DISTANCE_M)
    parser.add_argument("--assume-equirect", action="store_true")
    args = parser.parse_args()

    b_vid, b_gps_auto = (args.baseline_video, args.baseline_gps)
    if b_vid is None:
        b_vid, b_gps_auto = _discover_inputs(BASELINE_DIR)
    elif b_gps_auto is None:
        _, b_gps_auto = _discover_inputs(b_vid.parent)

    c_vid, c_gps_auto = (args.current_video, args.current_gps)
    if c_vid is None:
        c_vid, c_gps_auto = _discover_inputs(CURRENT_DIR)
    elif c_gps_auto is None:
        _, c_gps_auto = _discover_inputs(c_vid.parent)

    projector = EquirectangularProjector()
    _process_pass(
        "baseline",
        b_vid,
        args.baseline_gps or b_gps_auto,
        FRAMES_BASELINE_DIR,
        args.step_m,
        projector,
        assume_equirect=args.assume_equirect,
    )
    _process_pass(
        "current",
        c_vid,
        args.current_gps or c_gps_auto,
        FRAMES_CURRENT_DIR,
        args.step_m,
        projector,
        assume_equirect=args.assume_equirect,
    )


if __name__ == "__main__":
    main()
