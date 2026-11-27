"""360-degree projection helpers (Dual-Fisheye -> Equirectangular -> Perspective)."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from pipeline.config import ViewSpec


def find_ffmpeg_binary() -> str:
    """Locate system ffmpeg or fallback to imageio-ffmpeg bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "Không tìm thấy ffmpeg. Hãy cài bằng 'brew install ffmpeg' hoặc cài package 'imageio-ffmpeg'."
        ) from exc


def convert_dfisheye_to_equirectangular(
    input_video: Path,
    output_video: Path,
    width: int = 3840,
    height: int = 1920,
    fov_deg: float = 200.0,
) -> Path:
    """Convert raw Insta360 dual-fisheye video to standard equirectangular MP4 via FFmpeg v360."""
    ffmpeg = find_ffmpeg_binary()
    output_video.parent.mkdir(parents=True, exist_ok=True)
    vf_filter = f"v360=input=dfisheye:output=e:ih_fov={fov_deg}:iv_fov={fov_deg}:w={width}:h={height}"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_video),
        "-vf",
        vf_filter,
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-preset",
        "veryfast",
        "-an",
        str(output_video),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg chuyển đổi 360 thất bại: {proc.stderr[-600:]}")
    return output_video


class EquirectangularProjector:
    """Fast spherical-to-pinhole OpenCV projector with cached remap grids."""

    def __init__(self) -> None:
        self._cache: dict[tuple[int, int, int, int, float, float, float, float], tuple[np.ndarray, np.ndarray]] = {}

    def _build_maps(
        self,
        src_h: int,
        src_w: int,
        out_h: int,
        out_w: int,
        fov_deg: float,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (src_h, src_w, out_h, out_w, fov_deg, yaw_deg, pitch_deg, roll_deg)
        if key in self._cache:
            return self._cache[key]

        focal = 0.5 * out_w / math.tan(math.radians(fov_deg) / 2.0)
        xs = (np.arange(out_w, dtype=np.float32) - (out_w - 1) * 0.5) / focal
        ys = ((out_h - 1) * 0.5 - np.arange(out_h, dtype=np.float32)) / focal
        grid_x, grid_y = np.meshgrid(xs, ys)
        grid_z = np.ones_like(grid_x, dtype=np.float32)

        norm = np.sqrt(grid_x**2 + grid_y**2 + grid_z**2)
        dx, dy, dz = grid_x / norm, grid_y / norm, grid_z / norm

        # Optional roll around optical Z-axis
        if abs(roll_deg) > 1e-4:
            cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
            dx, dy = dx * cr - dy * sr, dx * sr + dy * cr

        # Pitch around X-axis (positive pitch tilts up)
        cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
        dy_p = dy * cp + dz * sp
        dz_p = -dy * sp + dz * cp

        # Yaw around Y-axis (positive yaw turns right)
        cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        dx_w = dx * cy + dz_p * sy
        dz_w = -dx * sy + dz_p * cy
        dy_w = dy_p

        theta = np.arctan2(dx_w, dz_w)  # [-pi, pi]
        phi = np.arcsin(np.clip(dy_w, -1.0, 1.0))  # [-pi/2, pi/2]

        map_x = ((theta / (2.0 * math.pi) + 0.5) * src_w).astype(np.float32) % src_w
        map_y = ((0.5 - phi / math.pi) * (src_h - 1)).astype(np.float32)

        self._cache[key] = (map_x, map_y)
        return map_x, map_y

    def project(
        self,
        equirect_bgr: np.ndarray,
        view: ViewSpec,
        yaw_offset_deg: float = 0.0,
        roll_deg: float = 0.0,
    ) -> np.ndarray:
        """Project a perspective view from an equirectangular BGR image."""
        src_h, src_w = equirect_bgr.shape[:2]
        map_x, map_y = self._build_maps(
            src_h=src_h,
            src_w=src_w,
            out_h=view.height,
            out_w=view.width,
            fov_deg=view.fov_deg,
            yaw_deg=view.yaw_deg + yaw_offset_deg,
            pitch_deg=view.pitch_deg,
            roll_deg=roll_deg,
        )
        return cv2.remap(
            equirect_bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
