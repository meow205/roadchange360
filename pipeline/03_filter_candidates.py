"""Stage 3: Lightweight local filtering (DINOv2/Structural Diff + optional YOLOv8n) on M1 8GB."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import (
    CANDIDATES_DIR,
    DEFAULT_VIEWS,
    WORKSPACE_DIR,
    get_compute_device,
    release_memory,
)

VIEW_MAP = {v.name: v for v in DEFAULT_VIEWS}
DYNAMIC_COCO_CLASSES = {0, 1, 2, 3, 5, 7}  # person, bicycle, car, motorcycle, bus, truck


class _OptionalLocalModels:
    """Sequential helper loading YOLOv8n or DINOv2-small when torch/ultralytics are installed."""

    def __init__(self, use_ai: bool = True) -> None:
        self.device = "cpu"
        self.yolo = None
        self.dino = None
        self.dino_tf = None
        if not use_ai:
            return

        self.device = get_compute_device()
        try:
            from ultralytics import YOLO

            self.yolo = YOLO("yolov8n.pt")
        except Exception as exc:
            print(f"[Stage 3] Cảnh báo: Không tải được YOLOv8n ({exc})")
            self.yolo = None

        try:
            import timm
            import torchvision.transforms as T

            self.dino = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=True,
                img_size=224,
                num_classes=0,
            )
            self.dino.to(self.device).eval()
            self.dino_tf = T.Compose(
                [
                    T.ToPILImage(),
                    T.Resize((224, 224)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        except Exception as exc:
            print(f"[Stage 3] Cảnh báo: Không tải được DINOv2-small ({exc})")
            self.dino = None

        print(
            f"[Stage 3] Local AI status -> device={self.device}, "
            f"YOLO={'OK' if self.yolo is not None else 'OFF'}, "
            f"DINOv2={'OK' if self.dino is not None else 'OFF'}"
        )

    def get_traffic_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return mask (255 = keep, 0 = ignore passing vehicles/pedestrians)."""
        h, w = img_bgr.shape[:2]
        keep = np.full((h, w), 255, dtype=np.uint8)
        if self.yolo is None:
            return keep
        results = self.yolo.predict(img_bgr, device=self.device, verbose=False, conf=0.45)
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                cls_id = int(box.cls[0])
                if cls_id in DYNAMIC_COCO_CLASSES:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    # Keep large anomalies overlapping lane center for VLM accident check
                    box_area = max(1, (x2 - x1) * (y2 - y1))
                    if box_area < 0.28 * h * w:
                        keep[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 0
        return keep

    def dino_change_map(self, base_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray | None:
        """Compute normalized 0..1 semantic patch cosine distance using DINOv2-small."""
        if self.dino is None or self.dino_tf is None:
            return None
        import torch

        h, w = curr_bgr.shape[:2]
        t_b = self.dino_tf(cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)
        t_c = self.dino_tf(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats_b = self.dino.forward_features(t_b)[:, 1:, :][0]  # (256, 384)
            feats_c = self.dino.forward_features(t_c)[:, 1:, :][0]
            f_b = torch.nn.functional.normalize(feats_b, dim=-1)
            f_c = torch.nn.functional.normalize(feats_c, dim=-1)
            dist = (1.0 - (f_b * f_c).sum(dim=-1)).clamp(min=0.0, max=1.0)
        grid = dist.reshape(16, 16).cpu().numpy().astype(np.float32)
        return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)

    def close(self) -> None:
        self.yolo = None
        self.dino = None
        release_memory()


def _compute_structural_diff(
    base_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    valid_mask: np.ndarray,
    view_spec,
    dino_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shift-tolerant, illumination-robust change score map and clean binary mask."""
    h, w = curr_bgr.shape[:2]

    lab_b = cv2.cvtColor(cv2.GaussianBlur(base_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_c = cv2.cvtColor(cv2.GaussianBlur(curr_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    valid_bool = valid_mask > 0
    y0 = max(0, int(h * view_spec.roi_top_ratio))
    y1 = min(h, int(h * view_spec.roi_bottom_ratio))
    x0 = max(0, int(w * view_spec.roi_left_ratio))
    x1 = min(w, int(w * view_spec.roi_right_ratio))
    valid_bool[:y0, :] = False
    valid_bool[y1:, :] = False
    valid_bool[:, :x0] = False
    valid_bool[:, x1:] = False

    if np.any(valid_bool):
        mb, sb = lab_b[:, :, 0][valid_bool].mean(), lab_b[:, :, 0][valid_bool].std() + 1e-5
        mc, sc = lab_c[:, :, 0][valid_bool].mean(), lab_c[:, :, 0][valid_bool].std() + 1e-5
        lab_b[:, :, 0] = np.clip((lab_b[:, :, 0] - mb) * (sc / sb) + mc, 0, 255)

    # Shift-tolerant LAB comparison: preserve dark road defects while tolerating thin white lane-stripe shifts
    k_sz = 9
    l_scale = 52.0 if view_spec.name == "road" else 70.0
    shift_kernel = np.ones((k_sz, k_sz), np.uint8)
    excess_channels = []
    for ch, scale in ((0, l_scale), (1, 22.0), (2, 22.0)):
        b_min = cv2.erode(lab_b[:, :, ch], shift_kernel)
        b_max = cv2.dilate(lab_b[:, :, ch], shift_kernel)
        ex = np.maximum(0.0, np.maximum(b_min - lab_c[:, :, ch], lab_c[:, :, ch] - b_max))
        excess_channels.append(np.clip(ex / scale, 0.0, 1.0))

    shift_diff = np.maximum(excess_channels[0] * 0.85, np.maximum(excess_channels[1], excess_channels[2])).astype(
        np.float32
    )

    if view_spec.name == "road":
        # Suppress narrow shifts of bright achromatic road paint (lane stripes / crosswalks)
        chroma_b = np.abs(lab_b[:, :, 1] - 128.0) + np.abs(lab_b[:, :, 2] - 128.0)
        chroma_c = np.abs(lab_c[:, :, 1] - 128.0) + np.abs(lab_c[:, :, 2] - 128.0)
        paint_mask = ((lab_b[:, :, 0] > 165.0) & (chroma_b < 22.0)) | ((lab_c[:, :, 0] > 165.0) & (chroma_c < 22.0))
        paint_region = cv2.dilate(paint_mask.astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0
        shift_diff[paint_region] *= 0.25

    # Coarse SSIM at half resolution to smooth out sub-pixel edge noise
    norm_b = cv2.cvtColor(lab_b.astype(np.uint8), cv2.COLOR_LAB2BGR)
    half_size = (w // 2, h // 2)
    gray_b = cv2.resize(cv2.cvtColor(norm_b, cv2.COLOR_BGR2GRAY), half_size, interpolation=cv2.INTER_AREA)
    gray_c = cv2.resize(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY), half_size, interpolation=cv2.INTER_AREA)
    _, ssim_half = ssim(gray_b, gray_c, full=True)
    struct_diff = cv2.resize(np.clip(1.0 - ssim_half, 0.0, 1.0).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    combined = 0.72 * shift_diff + 0.28 * (shift_diff * struct_diff + 0.15 * struct_diff)
    if dino_map is not None:
        dino_norm = np.clip((dino_map - 0.16) * 1.6, 0.0, 1.0)
        combined = 0.58 * combined + 0.42 * dino_norm

    erode_kernel = np.ones((15, 15), np.uint8)
    clean_valid = cv2.erode(valid_bool.astype(np.uint8) * 255, erode_kernel) > 0
    combined[~clean_valid] = 0.0

    binary = (combined > 0.36).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    return combined, binary


def _make_heatmap_overlay(curr_bgr: np.ndarray, diff_map: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    heat = cv2.applyColorMap(np.clip(diff_map * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(curr_bgr, 0.65, heat, 0.35, 0)
    x, y, w, h = bbox
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 3)
    return overlay


def _make_side_by_side(base_bgr: np.ndarray, curr_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = bbox
    curr_boxed = curr_bgr.copy()
    cv2.rectangle(curr_boxed, (x, y), (x + w, y + h), (0, 60, 255), 3)
    combo = np.hstack([base_bgr, curr_boxed])
    cv2.putText(combo, "3 NGAY TRUOC (BEFORE)", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.putText(
        combo,
        "HOM NAY (AFTER)",
        (base_bgr.shape[1] + 18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 230, 255),
        2,
    )
    return combo


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Local candidate filtering for M1 8GB")
    parser.add_argument("--use-local-ai", action="store_true", help="Enable YOLOv8n + DINOv2-small if installed")
    parser.add_argument("--min-area-px", type=int, default=1400)
    parser.add_argument("--max-area-ratio", type=float, default=0.45)
    parser.add_argument("--max-candidates", type=int, default=200)
    args = parser.parse_args()

    pairs_data = json.loads((WORKSPACE_DIR / "pairs.json").read_text(encoding="utf-8"))
    pairs = pairs_data["pairs"]

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    for old in CANDIDATES_DIR.glob("*.jpg"):
        old.unlink()

    models = _OptionalLocalModels(use_ai=args.use_local_ai)
    raw_candidates: list[dict] = []

    for pair in pairs:
        p_idx = pair["pair_idx"]
        for view_name, v_meta in pair["views"].items():
            view_spec = VIEW_MAP[view_name]
            base_img = cv2.imread(str(PROJECT_ROOT / v_meta["baseline_aligned"]))
            curr_img = cv2.imread(str(PROJECT_ROOT / v_meta["current"]))
            valid_mask = cv2.imread(str(PROJECT_ROOT / v_meta["valid_mask"]), cv2.IMREAD_GRAYSCALE)
            if base_img is None or curr_img is None or valid_mask is None:
                continue

            if args.use_local_ai and models.yolo is not None:
                traffic_keep = models.get_traffic_mask(curr_img)
                valid_mask = cv2.bitwise_and(valid_mask, traffic_keep)

            dino_map = models.dino_change_map(base_img, curr_img) if args.use_local_ai else None
            diff_map, binary = _compute_structural_diff(
                base_img,
                curr_img,
                valid_mask,
                view_spec,
                dino_map=dino_map,
            )

            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            h_img, w_img = curr_img.shape[:2]
            img_area = float(h_img * w_img)

            # Pick the most solid, significant change region per view (reject thin edge slivers)
            best_region = None
            best_score = 0.0
            best_rank = 0.0
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                area = bw * bh
                if area < args.min_area_px or (area / img_area) > args.max_area_ratio:
                    continue
                aspect = max(bw, bh) / max(1, min(bw, bh))
                fill_ratio = float((binary[y : y + bh, x : x + bw] > 0).mean())
                if aspect > 5.0 or fill_ratio < 0.28:
                    continue
                roi_patch = diff_map[y : y + bh, x : x + bw]
                roi_score = float(roi_patch.mean())
                med_score = float(np.median(roi_patch))
                peak_score = float(np.percentile(roi_patch, 90))
                score = 0.35 * roi_score + 0.30 * med_score + 0.35 * peak_score
                rank = score * (0.85 + 0.15 * min(1.0, area / 8000.0))
                if score >= 0.44 and rank > best_rank:
                    best_rank = rank
                    best_score = score
                    best_region = (x, y, bw, bh, area, roi_score)

            if best_region is None:
                continue

            x, y, bw, bh, area, roi_score = best_region
            cid = len(raw_candidates)
            before_out = CANDIDATES_DIR / f"cand_{cid:04d}_before.jpg"
            after_out = CANDIDATES_DIR / f"cand_{cid:04d}_after.jpg"
            diff_out = CANDIDATES_DIR / f"cand_{cid:04d}_diff.jpg"
            sbs_out = CANDIDATES_DIR / f"cand_{cid:04d}_sbs.jpg"

            cv2.imwrite(str(before_out), base_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(after_out), curr_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(diff_out), _make_heatmap_overlay(curr_img, diff_map, (x, y, bw, bh)), [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(sbs_out), _make_side_by_side(base_img, curr_img, (x, y, bw, bh)), [cv2.IMWRITE_JPEG_QUALITY, 88])

            raw_candidates.append(
                {
                    "candidate_id": cid,
                    "pair_idx": p_idx,
                    "lat": pair["lat"],
                    "lon": pair["lon"],
                    "heading_deg": pair["heading_deg"],
                    "dist_m": pair["dist_m"],
                    "view_name": view_name,
                    "view_label_vi": view_spec.label_vi,
                    "bbox_xywh": [x, y, bw, bh],
                    "image_size": [w_img, h_img],
                    "change_score": round(best_score, 4),
                    "mean_diff": round(roi_score, 4),
                    "before_path": str(before_out.relative_to(PROJECT_ROOT)),
                    "after_path": str(after_out.relative_to(PROJECT_ROOT)),
                    "diff_path": str(diff_out.relative_to(PROJECT_ROOT)),
                    "sbs_path": str(sbs_out.relative_to(PROJECT_ROOT)),
                    "pano_baseline": pair["pano_baseline"],
                    "pano_current": pair["pano_current"],
                }
            )

    models.close()
    raw_candidates.sort(key=lambda item: item["change_score"], reverse=True)
    kept = raw_candidates[: args.max_candidates]

    out_path = WORKSPACE_DIR / "candidates.json"
    out_path.write_text(json.dumps({"candidates": kept}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Stage 3] Lọc được {len(kept)}/{len(raw_candidates)} ứng viên nghi ngờ -> {out_path}")


if __name__ == "__main__":
    main()
