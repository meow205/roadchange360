"""Central configuration and memory helpers for RoadChange 360."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
BASELINE_DIR = PROJECT_ROOT / os.getenv("BASELINE_DIR", "data/baseline")
CURRENT_DIR = PROJECT_ROOT / os.getenv("CURRENT_DIR", "data/current")

_custom_ws = os.getenv("ROADCHANGE_WORKSPACE", "").strip()
WORKSPACE_DIR = Path(_custom_ws) if _custom_ws else (PROJECT_ROOT / "workspace")
FRAMES_BASELINE_DIR = WORKSPACE_DIR / "frames_baseline"
FRAMES_CURRENT_DIR = WORKSPACE_DIR / "frames_current"
ALIGNED_DIR = WORKSPACE_DIR / "aligned"
CANDIDATES_DIR = WORKSPACE_DIR / "candidates"

BACKEND_DIR = PROJECT_ROOT / "backend"
STATIC_EVENTS_DIR = BACKEND_DIR / "static" / "events"
DB_PATH = BACKEND_DIR / "events.db"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Sampling & spatial matching thresholds (tuned for motorbike + 360° camera)
SAMPLE_DISTANCE_M = 2.5
MIN_SAMPLE_DT_SEC = 0.25
GPS_SEARCH_RADIUS_M = 15.0
DBSCAN_CLUSTER_RADIUS_M = 7.0

# Equirectangular reference image size saved for Pannellum 360° web viewer
PANO_WEB_WIDTH = 2048
PANO_WEB_HEIGHT = 1024

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()


@dataclass(frozen=True)
class ViewSpec:
    """Perspective crop configuration extracted from an equirectangular frame."""

    name: str
    label_vi: str
    yaw_deg: float
    pitch_deg: float
    fov_deg: float = 90.0
    width: int = 640
    height: int = 640
    roi_top_ratio: float = 0.20
    roi_bottom_ratio: float = 0.90
    roi_left_ratio: float = 0.06
    roi_right_ratio: float = 0.94


DEFAULT_VIEWS: tuple[ViewSpec, ...] = (
    ViewSpec(
        name="road",
        label_vi="Mặt đường (Phía trước)",
        yaw_deg=0.0,
        pitch_deg=-38.0,
        fov_deg=95.0,
        width=640,
        height=640,
        roi_top_ratio=0.38,
        roi_bottom_ratio=0.96,
        roi_left_ratio=0.10,
        roi_right_ratio=0.90,
    ),
    ViewSpec(
        name="front",
        label_vi="Chính diện (Phía trước)",
        yaw_deg=0.0,
        pitch_deg=3.0,
        fov_deg=90.0,
        width=640,
        height=640,
        roi_top_ratio=0.22,
        roi_bottom_ratio=0.80,
        roi_left_ratio=0.16,
        roi_right_ratio=0.84,
    ),
    ViewSpec(
        name="left",
        label_vi="Lề trái",
        yaw_deg=-65.0,
        pitch_deg=4.0,
        fov_deg=90.0,
        width=640,
        height=640,
        roi_top_ratio=0.16,
        roi_bottom_ratio=0.68,
        roi_left_ratio=0.06,
        roi_right_ratio=0.94,
    ),
    ViewSpec(
        name="right",
        label_vi="Lề phải",
        yaw_deg=65.0,
        pitch_deg=4.0,
        fov_deg=90.0,
        width=640,
        height=640,
        roi_top_ratio=0.16,
        roi_bottom_ratio=0.68,
        roi_left_ratio=0.06,
        roi_right_ratio=0.94,
    ),
)

CATEGORIES: dict[str, str] = {
    "o_ga_o_voi": "Ổ gà / Ổ voi",
    "bien_bao": "Biển báo",
    "tai_nan": "Tai nạn",
    "nha_cong_trinh": "Nhà / Công trình",
    "khac": "Khác",
}

SEVERITIES: tuple[str, ...] = ("low", "medium", "high")


def get_compute_device() -> str:
    """Return 'cuda' on NVIDIA/Colab GPU, 'mps' on Apple Silicon, else 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def release_memory() -> None:
    """Force garbage collection and release GPU cache (CUDA or Apple Silicon MPS)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass
