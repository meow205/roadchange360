"""Stage 2: GPS + Visual Place Recognition route matching & geometric view alignment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import (
    ALIGNED_DIR,
    DEFAULT_VIEWS,
    FRAMES_BASELINE_DIR,
    FRAMES_CURRENT_DIR,
    GPS_SEARCH_RADIUS_M,
    WORKSPACE_DIR,
    get_compute_device,
    release_memory,
)
from pipeline.geo_utils import find_gps_candidates


class _VisualRanker:
    """Global appearance descriptor for VPR (CosPlace/ResNet18 when torch exists, else HSV+Edge)."""

    def __init__(self, use_torch: bool = True) -> None:
        self.device = "cpu"
        self.model = None
        self.transform = None
        if use_torch:
            try:
                import torch
                import torchvision.models as models
                import torchvision.transforms as T

                self.device = get_compute_device()
                backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                self.model = torch.nn.Sequential(*list(backbone.children())[:-1]).to(self.device).eval()
                self.transform = T.Compose(
                    [
                        T.ToPILImage(),
                        T.Resize((224, 224)),
                        T.ToTensor(),
                        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ]
                )
            except Exception:
                self.model = None

    def encode(self, img_path: Path) -> np.ndarray:
        img = cv2.imread(str(img_path))
        if img is None:
            return np.zeros(128, dtype=np.float32)

        if self.model is not None and self.transform is not None:
            import torch

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            tensor = self.transform(rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feat = self.model(tensor).flatten().cpu().numpy().astype(np.float32)
            norm = np.linalg.norm(feat) + 1e-8
            return feat / norm

        # Lightweight HSV + spatial gradient descriptor (<5 MB RAM)
        small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist_hs = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).flatten()
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        grid = cv2.resize(mag, (8, 8), interpolation=cv2.INTER_AREA).flatten()
        vec = np.concatenate([hist_hs / (np.linalg.norm(hist_hs) + 1e-8), grid / (np.linalg.norm(grid) + 1e-8)])
        return (vec / (np.linalg.norm(vec) + 1e-8)).astype(np.float32)

    def close(self) -> None:
        self.model = None
        release_memory()


def _align_baseline_to_current(
    base_img: np.ndarray,
    curr_img: np.ndarray,
    roi_top_ratio: float = 0.0,
    roi_bottom_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Align baseline perspective view onto current view using ORB + RANSAC Homography inside ROI."""
    h, w = curr_img.shape[:2]
    gray_b = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
    gray_c = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY)

    # Restrict keypoint detection to the dominant plane ROI (e.g. road surface for road view)
    kp_mask = np.zeros((h, w), dtype=np.uint8)
    y0 = max(0, int(h * roi_top_ratio))
    y1 = min(h, int(h * roi_bottom_ratio))
    kp_mask[y0:y1, :] = 255

    orb = cv2.ORB_create(nfeatures=1200, scaleFactor=1.2, nlevels=8, fastThreshold=5)
    kp_b, des_b = orb.detectAndCompute(gray_b, kp_mask)
    kp_c, des_c = orb.detectAndCompute(gray_c, kp_mask)
    if des_b is None or des_c is None or len(kp_b) < 20 or len(kp_c) < 20:
        kp_b, des_b = orb.detectAndCompute(gray_b, None)
        kp_c, des_c = orb.detectAndCompute(gray_c, None)

    if des_b is None or des_c is None or len(kp_b) < 8 or len(kp_c) < 8:
        mask = np.full((h, w), 255, dtype=np.uint8)
        return base_img.copy(), mask, {"method": "identity_low_features", "inliers": 0}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des_b, des_c, k=2)
    good = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.80 * n.distance]

    if len(good) < 6:
        mask = np.full((h, w), 255, dtype=np.uint8)
        return base_img.copy(), mask, {"method": "identity_few_matches", "inliers": len(good)}

    src_pts = np.float32([kp_b[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_c[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0

    if homography is not None and inliers >= 10:
        det = float(np.linalg.det(homography[:2, :2]))
        tx, ty = abs(float(homography[0, 2])), abs(float(homography[1, 2]))
        if (
            0.68 <= det <= 1.48
            and abs(homography[2, 0]) < 1.2e-3
            and abs(homography[2, 1]) < 1.2e-3
            and tx < 0.16 * w
            and ty < 0.16 * h
        ):
            warped = cv2.warpPerspective(
                base_img, homography, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
            ones = np.full((h, w), 255, dtype=np.uint8)
            valid_mask = cv2.warpPerspective(
                ones, homography, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
            )
            if float((valid_mask > 0).mean()) >= 0.68:
                return warped, valid_mask, {"method": "homography", "inliers": inliers}

    # Safe fallback: similarity/affine partial transform
    affine, aff_inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if affine is not None:
        aff_count = int(aff_inliers.sum()) if aff_inliers is not None else 0
        scale = float(np.sqrt(affine[0, 0] ** 2 + affine[0, 1] ** 2))
        tx, ty = abs(float(affine[0, 2])), abs(float(affine[1, 2]))
        if aff_count >= 6 and 0.78 <= scale <= 1.28 and tx < 0.16 * w and ty < 0.16 * h:
            warped = cv2.warpAffine(base_img, affine, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            ones = np.full((h, w), 255, dtype=np.uint8)
            valid_mask = cv2.warpAffine(
                ones, affine, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
            )
            if float((valid_mask > 0).mean()) >= 0.68:
                return warped, valid_mask, {"method": "affine", "inliers": aff_count}

    mask = np.full((h, w), 255, dtype=np.uint8)
    return base_img.copy(), mask, {"method": "identity_fallback", "inliers": inliers}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: GPS+VPR route matching & view alignment")
    parser.add_argument("--radius-m", type=float, default=GPS_SEARCH_RADIUS_M)
    parser.add_argument("--no-torch", action="store_true", help="Skip torchvision ResNet18 VPR embedding")
    args = parser.parse_args()

    base_manifest = json.loads((FRAMES_BASELINE_DIR / "manifest.json").read_text(encoding="utf-8"))
    curr_manifest = json.loads((FRAMES_CURRENT_DIR / "manifest.json").read_text(encoding="utf-8"))
    base_kfs = base_manifest["keyframes"]
    curr_kfs = curr_manifest["keyframes"]

    if not base_kfs or not curr_kfs:
        raise RuntimeError("Thiếu keyframes ở baseline hoặc current. Hãy chạy Stage 1 trước.")

    ALIGNED_DIR.mkdir(parents=True, exist_ok=True)
    for old in ALIGNED_DIR.glob("*.png"):
        old.unlink()
    for old in ALIGNED_DIR.glob("*.jpg"):
        old.unlink()

    ranker = _VisualRanker(use_torch=not args.no_torch)
    print(f"[Stage 2] Đang tính VPR descriptor cho {len(base_kfs)} frames baseline...")
    base_feats = [ranker.encode(PROJECT_ROOT / kf["views"]["front"]) for kf in base_kfs]
    base_coords = np.array([[kf["lat"], kf["lon"]] for kf in base_kfs], dtype=np.float64)

    pairs: list[dict] = []
    last_matched_b_idx = 0

    for c_kf in curr_kfs:
        c_idx = c_kf["idx"]
        cands = find_gps_candidates((c_kf["lat"], c_kf["lon"]), base_coords, args.radius_m)
        if not cands:
            cands = find_gps_candidates((c_kf["lat"], c_kf["lon"]), base_coords, max(args.radius_m * 3.0, 50.0))
        if not cands:
            continue

        c_feat = ranker.encode(PROJECT_ROOT / c_kf["views"]["front"])

        best_b_idx = cands[0][0]
        best_gps_dist = cands[0][1]
        best_score = -1e9
        for b_idx, gps_dist in cands[:12]:
            vis_sim = float(np.dot(c_feat, base_feats[b_idx]))
            # Mild sequence consistency bias so matching flows along the route
            seq_penalty = 0.015 * abs(b_idx - last_matched_b_idx)
            gps_bonus = max(0.0, 1.0 - gps_dist / max(1.0, args.radius_m)) * 0.25
            total = vis_sim + gps_bonus - seq_penalty
            if total > best_score:
                best_score = total
                best_b_idx = b_idx
                best_gps_dist = gps_dist

        last_matched_b_idx = best_b_idx
        b_kf = base_kfs[best_b_idx]

        aligned_views: dict[str, dict] = {}
        for view in DEFAULT_VIEWS:
            b_img = cv2.imread(str(PROJECT_ROOT / b_kf["views"][view.name]))
            c_img = cv2.imread(str(PROJECT_ROOT / c_kf["views"][view.name]))
            if b_img is None or c_img is None:
                continue

            warped_b, valid_mask, align_info = _align_baseline_to_current(
                b_img, c_img, roi_top_ratio=view.roi_top_ratio, roi_bottom_ratio=view.roi_bottom_ratio
            )
            aligned_path = ALIGNED_DIR / f"aligned_b_{c_idx:05d}_{view.name}.jpg"
            mask_path = ALIGNED_DIR / f"mask_{c_idx:05d}_{view.name}.png"
            cv2.imwrite(str(aligned_path), warped_b, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(mask_path), valid_mask)

            aligned_views[view.name] = {
                "baseline_aligned": str(aligned_path.relative_to(PROJECT_ROOT)),
                "current": c_kf["views"][view.name],
                "valid_mask": str(mask_path.relative_to(PROJECT_ROOT)),
                "align_method": align_info["method"],
                "inliers": align_info["inliers"],
            }

        pairs.append(
            {
                "pair_idx": len(pairs),
                "current_idx": c_idx,
                "baseline_idx": best_b_idx,
                "lat": c_kf["lat"],
                "lon": c_kf["lon"],
                "heading_deg": c_kf["heading_deg"],
                "dist_m": c_kf["dist_m"],
                "gps_match_error_m": round(best_gps_dist, 2),
                "vpr_score": round(best_score, 4),
                "pano_baseline": b_kf["pano_path"],
                "pano_current": c_kf["pano_path"],
                "views": aligned_views,
            }
        )

    ranker.close()
    pairs_path = WORKSPACE_DIR / "pairs.json"
    pairs_path.write_text(json.dumps({"pairs": pairs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Stage 2] Hoàn thành ghép cặp & căn chỉnh {len(pairs)} vị trí -> {pairs_path}")


if __name__ == "__main__":
    main()
