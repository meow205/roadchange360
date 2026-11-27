"""Sequential subprocess runner for all 4 pipeline stages (protects 8GB RAM on Mac Air M1)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_stage(script: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(PROJECT_ROOT / "pipeline" / script), *extra_args]
    print(f"\n=== Chạy {script} ===")
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    if proc.returncode != 0:
        raise SystemExit(f"Stage {script} thất bại với mã thoát {proc.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full RoadChange 360 pipeline sequentially")
    parser.add_argument("--baseline-video", type=str, default=None)
    parser.add_argument("--baseline-gps", type=str, default=None)
    parser.add_argument("--current-video", type=str, default=None)
    parser.add_argument("--current-gps", type=str, default=None)
    parser.add_argument("--step-m", type=float, default=2.5)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--run-name", type=str, default="Cung đường kiểm tra (3 ngày trước vs Hôm nay)")
    parser.add_argument("--use-local-ai", action="store_true")
    parser.add_argument("--no-vlm", action="store_true")
    args = parser.parse_args()

    s1_args = ["--step-m", str(args.step_m)]
    if args.baseline_video:
        s1_args += ["--baseline-video", args.baseline_video]
    if args.baseline_gps:
        s1_args += ["--baseline-gps", args.baseline_gps]
    if args.current_video:
        s1_args += ["--current-video", args.current_video]
    if args.current_gps:
        s1_args += ["--current-gps", args.current_gps]

    _run_stage("01_extract_views.py", s1_args)
    _run_stage("02_match_and_align.py", [])

    s3_args = ["--use-local-ai"] if args.use_local_ai else []
    _run_stage("03_filter_candidates.py", s3_args)

    s4_args = ["--run-name", args.run_name]
    if args.run_id:
        s4_args += ["--run-id", args.run_id]
    if args.no_vlm:
        s4_args += ["--no-vlm"]
    _run_stage("04_vlm_verify.py", s4_args)


if __name__ == "__main__":
    main()
