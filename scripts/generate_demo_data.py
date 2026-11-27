"""Generate realistic synthetic 360° equirectangular videos + GPX tracks for testing."""

from __future__ import annotations

import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import BASELINE_DIR, CURRENT_DIR


def _write_gpx(path: Path, points: list[tuple[float, float, float, datetime]]) -> None:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gpx version="1.1" creator="RoadChange360Demo" xmlns="http://www.topografix.com/GPX/1/1">',
        "  <trk><name>Demo Route</name><trkseg>",
    ]
    for lat, lon, ele, dt in points:
        lines.append(f'    <trkpt lat="{lat:.7f}" lon="{lon:.7f}"><ele>{ele:.1f}</ele><time>{dt.isoformat()}</time></trkpt>')
    lines.append("  </trkseg></trk></gpx>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


class SyntheticStreetRenderer:
    """Fast vectorized 3D ray-plane equirectangular 360° street renderer."""

    def __init__(self, width: int = 1280, height: int = 640) -> None:
        self.w = width
        self.h = height
        cols = np.arange(width, dtype=np.float32)
        rows = np.arange(height, dtype=np.float32)
        u, v = np.meshgrid(cols, rows)

        self.theta = (u / width - 0.5) * 2.0 * math.pi
        self.phi = (0.5 - v / height) * math.pi
        self.cos_phi = np.cos(self.phi)
        self.sin_phi = np.sin(self.phi)

    def render(
        self,
        cam_z: float,
        cam_x: float = 0.0,
        yaw_jitter_deg: float = 0.0,
        brightness_bias: float = 0.0,
        is_current_day: bool = False,
    ) -> np.ndarray:
        theta = self.theta + math.radians(yaw_jitter_deg)
        rx = self.cos_phi * np.sin(theta)
        ry = self.sin_phi
        rz = self.cos_phi * np.cos(theta)

        cam_h = 1.45
        img = np.zeros((self.h, self.w, 3), dtype=np.float32)

        # 1. Sky gradient + soft clouds
        sky_mask = ry >= 0.0
        sky_t = np.clip(ry, 0.0, 1.0)
        if is_current_day:
            sky_bgr = np.stack([235 - 55 * sky_t, 195 - 50 * sky_t, 145 - 50 * sky_t], axis=-1)
        else:
            sky_bgr = np.stack([220 - 60 * sky_t, 175 - 45 * sky_t, 120 - 45 * sky_t], axis=-1)
        img[sky_mask] = sky_bgr[sky_mask]

        # 2. Ground plane (y = 0)
        ground_mask = ry < -0.015
        tg = np.zeros_like(ry)
        tg[ground_mask] = -cam_h / ry[ground_mask]
        gx = cam_x + rx * tg
        gz = cam_z + rz * tg

        # Asphalt road: |gx| <= 3.6
        road = ground_mask & (np.abs(gx) <= 3.6) & (tg < 95.0)
        asphalt_noise = ((np.sin(gx * 9.0) * np.cos(gz * 7.0)) * 7.0).astype(np.float32)
        img[road] = np.stack(
            [64 + asphalt_noise[road], 64 + asphalt_noise[road], 67 + asphalt_noise[road]], axis=-1
        )

        # Center dashed white line & edge lines
        center_dash = road & (np.abs(gx) < 0.11) & ((np.floor(gz / 4.0) % 2) == 0)
        edge_lines = road & (np.abs(np.abs(gx) - 3.2) < 0.09)
        img[center_dash | edge_lines] = [235, 238, 240]

        # Crosswalk stripes at z = 14..17 and z = 82..85
        crosswalk = road & (((gz > 14.0) & (gz < 17.0)) | ((gz > 82.0) & (gz < 85.0))) & ((np.floor(gx * 1.4) % 2) == 0)
        img[crosswalk] = [225, 228, 232]

        # Sidewalks (3.6 < |gx| <= 7.0)
        sidewalk = ground_mask & (np.abs(gx) > 3.6) & (np.abs(gx) <= 7.0) & (tg < 95.0)
        tile_edge = ((np.abs((gx * 2.0) % 1.0) < 0.08) | (np.abs((gz * 1.0) % 1.0) < 0.06)) & sidewalk
        img[sidewalk] = [132, 138, 145]
        img[tile_edge] = [95, 100, 106]

        # 3. Left & Right Building Facades at x = -7.0 and x = +7.0
        for side_x, is_right in ((-7.0, False), (7.0, True)):
            hitting = (rx > 0.05) if is_right else (rx < -0.05)
            tw = np.zeros_like(rx)
            tw[hitting] = (side_x - cam_x) / rx[hitting]
            wy = cam_h + ry * tw
            wz = cam_z + rz * tw
            wall_mask = hitting & (tw > 0.5) & (tw < 85.0) & (wy >= 0.0) & (wy <= 6.2)

            block_id = np.floor(wz / 8.0)
            b_r = 125 + ((block_id * 37) % 85)
            b_g = 120 + ((block_id * 53) % 80)
            b_b = 115 + ((block_id * 71) % 75)
            img[wall_mask] = np.stack([b_b[wall_mask], b_g[wall_mask], b_r[wall_mask]], axis=-1)

            # Windows along facades for strong ORB keypoints
            win_z = (wz % 4.0) > 1.2
            win_z &= (wz % 4.0) < 2.8
            win_y = ((wy > 1.2) & (wy < 2.6)) | ((wy > 3.5) & (wy < 5.0))
            windows = wall_mask & win_z & win_y
            img[windows] = [75, 58, 45]

        # 4. Baseline normal moving car passing at z = 54..58 (noise that shouldn't be flagged or should be filtered)
        if not is_current_day:
            car_mask = ground_mask & (gx > -2.1) & (gx < -0.6) & (gz > 52.0) & (gz < 56.0)
            img[car_mask] = [180, 110, 45]

        # 5. Planted Real Changes ONLY on Current Day (Day 2)
        if is_current_day:
            # Event A (z = 24m): Large pothole (o_ga_o_voi) directly in forward road lane
            dist_pothole = np.sqrt((gx - 0.15) ** 2 + (gz - 24.0) ** 2)
            pothole_outer = road & (dist_pothole < 0.72)
            pothole_inner = road & (dist_pothole < 0.45)
            img[pothole_outer] = [38, 40, 44]
            img[pothole_inner] = [18, 22, 26]

            # Event B (z = 48m, right roadside x = +3.9m): New red/yellow traffic sign (bien_bao)
            hitting_r = rx > 0.05
            tr = np.zeros_like(rx)
            tr[hitting_r] = (3.9 - cam_x) / rx[hitting_r]
            sy = cam_h + ry * tr
            sz = cam_z + rz * tr
            pole = hitting_r & (tr > 0.5) & (tr < 45.0) & (np.abs(sz - 48.0) < 0.07) & (sy >= 0.0) & (sy <= 2.3)
            sign_board = hitting_r & (tr > 0.5) & (tr < 45.0) & (np.abs(sz - 48.0) < 0.48) & (sy >= 2.0) & (sy <= 2.95)
            sign_inner = hitting_r & (tr > 0.5) & (tr < 45.0) & (np.abs(sz - 48.0) < 0.30) & (sy >= 2.18) & (sy <= 2.77)
            img[pole] = [180, 180, 185]
            img[sign_board] = [25, 30, 230]   # Red border
            img[sign_inner] = [35, 225, 245]  # Bright yellow interior

            # Event C (z = 72m, left building x = -6.7m): Construction scaffolding/banner (nha_cong_trinh)
            hitting_l = rx < -0.05
            tl = np.zeros_like(rx)
            tl[hitting_l] = (-6.7 - cam_x) / rx[hitting_l]
            cy = cam_h + ry * tl
            cz = cam_z + rz * tl
            facade_change = hitting_l & (tl > 0.5) & (tl < 45.0) & (cz >= 68.5) & (cz <= 75.5) & (cy >= 0.2) & (cy <= 5.2)
            scaff_bars = facade_change & ((np.abs((cz * 1.2) % 1.0) < 0.12) | (np.abs((cy * 1.2) % 1.0) < 0.12))
            img[facade_change] = [40, 130, 235]  # Orange/blue construction tarp
            img[scaff_bars] = [215, 220, 225]

            # Event D (z = 96m, forward lane x = -0.3..1.4): Accident / obstacle + cones (tai_nan)
            hitting_acc = rz > 0.05
            ta = np.zeros_like(rz)
            ta[hitting_acc] = (96.0 - cam_z) / rz[hitting_acc]
            ax = cam_x + rx * ta
            ay = cam_h + ry * ta
            acc_obj = hitting_acc & (ta > 0.8) & (ta < 45.0) & (ax >= -0.2) & (ax <= 1.6) & (ay >= 0.0) & (ay <= 1.25)
            cone1 = hitting_acc & (ta > 0.8) & (ta < 45.0) & (np.abs(ax + 0.7) < 0.22) & (ay >= 0.0) & (ay <= 0.75)
            img[acc_obj] = [35, 45, 210]
            img[cone1] = [20, 135, 255]

        img = np.clip(img + brightness_bias, 0, 255).astype(np.uint8)
        return img


def generate() -> None:
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    CURRENT_DIR.mkdir(parents=True, exist_ok=True)

    renderer = SyntheticStreetRenderer(width=1280, height=640)
    fps = 5.0
    duration_sec = 16.0
    total_frames = int(fps * duration_sec)
    route_length_m = 115.0

    # Simulated motorbike route heading North in Ho Chi Minh City
    lat0, lon0 = 10.776500, 106.700900
    meters_per_deg_lat = 111_132.0

    def _build_pass(
        out_video: Path,
        out_gpx: Path,
        is_current_day: bool,
        lateral_offset_m: float,
        speed_factor: float,
        brightness_bias: float,
        start_time: datetime,
    ) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video), fourcc, fps, (renderer.w, renderer.h))
        gpx_pts: list[tuple[float, float, float, datetime]] = []

        for f in range(total_frames):
            t_sec = f / fps
            progress = min(1.0, (t_sec / duration_sec) * speed_factor)
            cam_z = progress * route_length_m
            yaw_jit = 2.5 * math.sin(t_sec * 1.1) if is_current_day else 1.5 * math.cos(t_sec * 0.9)
            frame = renderer.render(
                cam_z=cam_z,
                cam_x=lateral_offset_m,
                yaw_jitter_deg=yaw_jit,
                brightness_bias=brightness_bias,
                is_current_day=is_current_day,
            )
            writer.write(frame)

            lat = lat0 + (cam_z / meters_per_deg_lat)
            lon = lon0 + (lateral_offset_m / (meters_per_deg_lat * math.cos(math.radians(lat0))))
            gpx_pts.append((lat, lon, 12.0, start_time + timedelta(seconds=t_sec)))

        writer.release()
        _write_gpx(out_gpx, gpx_pts)
        print(f"Đã tạo dữ liệu giả lập: {out_video.name} + {out_gpx.name} ({total_frames} frames)")

    base_dt = datetime(2026, 11, 23, 8, 30, 0, tzinfo=timezone.utc)
    curr_dt = datetime(2026, 11, 26, 15, 30, 0, tzinfo=timezone.utc)

    _build_pass(
        BASELINE_DIR / "demo_day1.mp4",
        BASELINE_DIR / "demo_day1.gpx",
        is_current_day=False,
        lateral_offset_m=-0.25,
        speed_factor=1.0,
        brightness_bias=-6.0,
        start_time=base_dt,
    )
    _build_pass(
        CURRENT_DIR / "demo_day2.mp4",
        CURRENT_DIR / "demo_day2.gpx",
        is_current_day=True,
        lateral_offset_m=0.35,
        speed_factor=1.04,
        brightness_bias=10.0,
        start_time=curr_dt,
    )


if __name__ == "__main__":
    generate()
