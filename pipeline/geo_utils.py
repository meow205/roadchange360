"""GPS parsing, interpolation, distance calculation, and distance-based sampling."""

from __future__ import annotations

import csv
import math
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


@dataclass
class GpsPoint:
    """Single GPS sample synchronized relative to video start."""

    timestamp_sec: float
    lat: float
    lon: float
    ele: float = 0.0
    heading_deg: float = 0.0


def haversine_m(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> float | np.ndarray:
    """Compute great-circle distance in meters using Haversine formula."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    d_phi = np.radians(lat2 - lat1)
    d_lambda = np.radians(lon2 - lon1)
    a = np.sin(d_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(d_lambda / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))
    return EARTH_RADIUS_M * c


def compute_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute initial compass bearing (0..360 deg, 0=North) from point 1 to point 2."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_lon = math.radians(lon2 - lon1)
    y = math.sin(d_lon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lon)
    bearing = math.degrees(math.atan2(y, x))
    return (bearing + 360.0) % 360.0


def _parse_iso_time(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _finalize_track_headings(points: list[GpsPoint]) -> list[GpsPoint]:
    if not points:
        return points
    points.sort(key=lambda p: p.timestamp_sec)
    t0 = points[0].timestamp_sec
    for pt in points:
        pt.timestamp_sec = max(0.0, pt.timestamp_sec - t0)

    for idx in range(len(points)):
        nxt = points[min(idx + 1, len(points) - 1)]
        prv = points[max(idx - 1, 0)]
        if haversine_m(prv.lat, prv.lon, nxt.lat, nxt.lon) > 0.2:
            points[idx].heading_deg = compute_bearing_deg(prv.lat, prv.lon, nxt.lat, nxt.lon)
        elif idx > 0:
            points[idx].heading_deg = points[idx - 1].heading_deg
    return points


def parse_gpx(path: Path) -> list[GpsPoint]:
    """Parse a GPX file into relative-timestamped GpsPoint list."""
    try:
        import gpxpy

        with path.open("r", encoding="utf-8") as fh:
            gpx = gpxpy.parse(fh)
        raw_pts: list[GpsPoint] = []
        for track in gpx.tracks:
            for seg in track.segments:
                for idx, pt in enumerate(seg.points):
                    ts = pt.time.timestamp() if pt.time else float(idx)
                    raw_pts.append(
                        GpsPoint(
                            timestamp_sec=ts,
                            lat=float(pt.latitude),
                            lon=float(pt.longitude),
                            ele=float(pt.elevation or 0.0),
                        )
                    )
        if raw_pts:
            return _finalize_track_headings(raw_pts)
    except Exception:
        pass

    tree = ET.parse(path)
    root = tree.getroot()
    raw_pts = []
    for idx, elem in enumerate(root.iter()):
        if elem.tag.endswith("trkpt") and "lat" in elem.attrib and "lon" in elem.attrib:
            lat = float(elem.attrib["lat"])
            lon = float(elem.attrib["lon"])
            ele = 0.0
            ts = float(idx)
            for child in elem:
                if child.tag.endswith("ele") and child.text:
                    ele = float(child.text)
                elif child.tag.endswith("time") and child.text:
                    parsed = _parse_iso_time(child.text)
                    if parsed is not None:
                        ts = parsed
            raw_pts.append(GpsPoint(timestamp_sec=ts, lat=lat, lon=lon, ele=ele))
    return _finalize_track_headings(raw_pts)


def parse_csv(path: Path) -> list[GpsPoint]:
    """Parse CSV GPS logs with flexible column names (lat/lon/time)."""
    with path.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        norm_map = {col.strip().lower(): col for col in reader.fieldnames}
        lat_col = next((norm_map[k] for k in ("lat", "latitude", "gps_lat") if k in norm_map), None)
        lon_col = next(
            (norm_map[k] for k in ("lon", "lng", "longitude", "gps_lon") if k in norm_map), None
        )
        time_col = next(
            (norm_map[k] for k in ("timestamp_sec", "time_sec", "sec", "time", "timestamp") if k in norm_map),
            None,
        )
        ele_col = next((norm_map[k] for k in ("ele", "alt", "altitude") if k in norm_map), None)
        if not lat_col or not lon_col:
            raise ValueError(f"CSV {path} missing latitude/longitude columns: {reader.fieldnames}")

        raw_pts: list[GpsPoint] = []
        for idx, row in enumerate(reader):
            lat = float(row[lat_col])
            lon = float(row[lon_col])
            ele = float(row[ele_col]) if ele_col and row.get(ele_col) else 0.0
            ts = float(idx)
            if time_col and row.get(time_col):
                val = row[time_col].strip()
                try:
                    ts = float(val)
                except ValueError:
                    parsed = _parse_iso_time(val)
                    if parsed is not None:
                        ts = parsed
            raw_pts.append(GpsPoint(timestamp_sec=ts, lat=lat, lon=lon, ele=ele))
    return _finalize_track_headings(raw_pts)


def _srt_time_to_sec(srt_ts: str) -> float:
    hh, mm, rest = srt_ts.strip().split(":")
    ss, ms = rest.replace(".", ",").split(",")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0


def parse_srt(path: Path) -> list[GpsPoint]:
    """Parse GPS tracks embedded in action-cam/drone SRT subtitle files."""
    content = path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\r?\n+", content.strip())
    pts: list[GpsPoint] = []
    time_re = re.compile(r"(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->")
    lat_lon_re = re.compile(
        r"(?:lat(?:itude)?\s*[:=]\s*([-+]?\d+\.\d+).*?lon(?:gitude)?\s*[:=]\s*([-+]?\d+\.\d+))"
        r"|(?:GPS\s*\(\s*([-+]?\d+\.\d+)\s*,\s*([-+]?\d+\.\d+))",
        re.IGNORECASE | re.DOTALL,
    )
    for block in blocks:
        tm = time_re.search(block)
        gm = lat_lon_re.search(block)
        if tm and gm:
            lat = float(gm.group(1) or gm.group(3))
            lon = float(gm.group(2) or gm.group(4))
            pts.append(GpsPoint(timestamp_sec=_srt_time_to_sec(tm.group(1)), lat=lat, lon=lon))
    return _finalize_track_headings(pts)


def extract_gps_from_insv(insv_path: Path) -> list[GpsPoint]:
    """Extract embedded GPS telemetry from an Insta360 .insv file using exiftool."""
    exiftool = shutil.which("exiftool")
    if not exiftool:
        raise RuntimeError(
            "Không tìm thấy 'exiftool' để trích GPS từ file .insv. "
            "Hãy cài bằng: brew install exiftool (hoặc export file .gpx từ Insta360 Studio)."
        )
    fmt_content = (
        '#[HEAD]<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1">\n'
        "#[HEAD]<trk><trkseg>\n"
        "#[IF] $gpslatitude $gpslongitude\n"
        '#[BODY]<trkpt lat="$gpslatitude#" lon="$gpslongitude#">\n'
        "#[BODY]<ele>$gpsaltitude#</ele>\n"
        "#[BODY]<time>${gpsdatetime#;DateFmt(\"%Y-%m-%dT%H:%M:%SZ\")}</time>\n"
        "#[BODY]</trkpt>\n"
        "#[TAIL]</trkseg></trk></gpx>\n"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        fmt_file = Path(tmpdir) / "gpx.fmt"
        gpx_file = Path(tmpdir) / "extracted.gpx"
        fmt_file.write_text(fmt_content, encoding="utf-8")
        proc = subprocess.run(
            [exiftool, "-ee", "-api", "largefilesupport", "-p", str(fmt_file), str(insv_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or "<trkpt" not in proc.stdout:
            raise RuntimeError(f"ExifTool không trích được GPS từ {insv_path.name}: {proc.stderr}")
        gpx_file.write_text(proc.stdout, encoding="utf-8")
        return parse_gpx(gpx_file)


def load_gps_track(gps_path: Path | None, video_path: Path | None = None) -> list[GpsPoint]:
    """Load GPS track from .gpx, .csv, .srt, or fallback to extracting from .insv."""
    if gps_path is not None:
        ext = gps_path.suffix.lower()
        if ext == ".gpx":
            return parse_gpx(gps_path)
        if ext == ".csv":
            return parse_csv(gps_path)
        if ext == ".srt":
            return parse_srt(gps_path)
        if ext == ".insv":
            return extract_gps_from_insv(gps_path)
        raise ValueError(f"Định dạng GPS chưa hỗ trợ: {ext}")

    if video_path is not None and video_path.suffix.lower() == ".insv":
        return extract_gps_from_insv(video_path)
    raise FileNotFoundError("Không tìm thấy file GPS (.gpx / .csv / .srt) cho video.")


def interpolate_gps(track: list[GpsPoint], timestamp_sec: float) -> GpsPoint:
    """Linearly interpolate lat/lon/ele/heading at an arbitrary timestamp."""
    if not track:
        raise ValueError("GPS track is empty")
    if timestamp_sec <= track[0].timestamp_sec:
        return GpsPoint(timestamp_sec, track[0].lat, track[0].lon, track[0].ele, track[0].heading_deg)
    if timestamp_sec >= track[-1].timestamp_sec:
        last = track[-1]
        return GpsPoint(timestamp_sec, last.lat, last.lon, last.ele, last.heading_deg)

    ts_arr = np.array([p.timestamp_sec for p in track], dtype=np.float64)
    idx = int(np.searchsorted(ts_arr, timestamp_sec, side="right")) - 1
    p0 = track[idx]
    p1 = track[idx + 1]
    dt = max(1e-6, p1.timestamp_sec - p0.timestamp_sec)
    alpha = (timestamp_sec - p0.timestamp_sec) / dt
    lat = p0.lat + alpha * (p1.lat - p0.lat)
    lon = p0.lon + alpha * (p1.lon - p0.lon)
    ele = p0.ele + alpha * (p1.ele - p0.ele)
    return GpsPoint(timestamp_sec, lat, lon, ele, p0.heading_deg)


def sample_distance_keyframes(
    track: list[GpsPoint],
    video_duration_sec: float,
    step_m: float = 2.5,
    min_dt_sec: float = 0.25,
) -> list[tuple[GpsPoint, float]]:
    """Sample keyframes every `step_m` meters along the route, skipping stationary stops."""
    if not track:
        raise ValueError("GPS track rỗng, không thể lấy mẫu theo khoảng cách.")

    max_t = min(video_duration_sec, track[-1].timestamp_sec) if video_duration_sec > 0 else track[-1].timestamp_sec
    dense_times = np.arange(0.0, max(0.1, max_t), 0.1)
    dense_pts = [interpolate_gps(track, float(t)) for t in dense_times]

    total_route_dist = sum(
        float(haversine_m(dense_pts[i - 1].lat, dense_pts[i - 1].lon, dense_pts[i].lat, dense_pts[i].lon))
        for i in range(1, len(dense_pts))
    )

    samples: list[tuple[GpsPoint, float]] = [(dense_pts[0], 0.0)]
    last_kept = dense_pts[0]
    cum_dist = 0.0

    # Fallback to time sampling if GPS stayed completely static
    if total_route_dist < step_m:
        for t in np.arange(1.0, max_t, 1.0):
            pt = interpolate_gps(track, float(t))
            samples.append((pt, float(t)))
        return samples

    for pt in dense_pts[1:]:
        d = float(haversine_m(last_kept.lat, last_kept.lon, pt.lat, pt.lon))
        if d >= step_m and (pt.timestamp_sec - last_kept.timestamp_sec) >= min_dt_sec:
            cum_dist += d
            samples.append((pt, cum_dist))
            last_kept = pt

    return samples


def find_gps_candidates(
    query_pt: tuple[float, float],
    baseline_coords: np.ndarray,
    radius_m: float,
) -> list[tuple[int, float]]:
    """Return baseline indices within `radius_m` sorted by distance."""
    if len(baseline_coords) == 0:
        return []
    dists = haversine_m(query_pt[0], query_pt[1], baseline_coords[:, 0], baseline_coords[:, 1])
    matches = [(int(i), float(dists[i])) for i in np.where(dists <= radius_m)[0]]
    matches.sort(key=lambda item: item[1])
    return matches
