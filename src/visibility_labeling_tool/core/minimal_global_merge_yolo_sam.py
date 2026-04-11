#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
minimal_global_merge_yolo_sam.py

Only keeps:
  - FH -> SSIM watershed (global) -> intersection merge -> small-fragment merge
  - method_yolo_sam_keep_superpixels (YOLO + optional SAM + snap)
  - CLI to run yolo_sam_keep_superpixels

Adds outputs:
  - *_labels.npy
  - *_vis.png (random colors)
  - *_overlay.png (original + red boundaries)
  - *_orig.png (original image saved as uint8 PNG)
"""

from __future__ import annotations

import os
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
from skimage import io, color
from skimage.util import img_as_float32
from skimage.segmentation import felzenszwalb as seg_fh, watershed, find_boundaries
from skimage.filters import sobel
from skimage.measure import regionprops, label as cc_label
from skimage.morphology import dilation, square
from scipy.ndimage import uniform_filter, gaussian_filter, maximum_filter
from scipy import ndimage
from skimage.measure import label as cc_label
from skimage.morphology import binary_opening, binary_closing, disk
# --- YOLO & SAM (optional) ---
try:
    import torch
except Exception:
    torch = None

try:
    import cv2
except Exception:
    cv2 = None

try:
    from ultralytics import YOLO
    _HAS_ULTRA = True
except Exception:
    YOLO = None
    _HAS_ULTRA = False

try:
    from segment_anything import sam_model_registry, SamPredictor
    _HAS_SAM = True
except Exception:
    sam_model_registry = None
    SamPredictor = None
    _HAS_SAM = False


# ------------------------ helpers ------------------------

def luminance_path_from_rgb(rgb_path: Path, lum_dir: Path) -> Path:
    name = rgb_path.name
    if name.endswith("_color_rgb_clip.png"):
        lum_name = name.replace("_color_rgb_clip.png", "_luminance.tiff")
    else:
        lum_name = rgb_path.stem + "_luminance.tiff"
    return lum_dir / lum_name

def relabel_contiguous(labels: np.ndarray) -> np.ndarray:
    """Remap any integer labels to contiguous 0..K-1."""
    uniq = np.unique(labels)
    remap = {int(o): i for i, o in enumerate(uniq)}
    return np.vectorize(remap.get)(labels).astype(np.int32)


def label2color(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """Random color visualization (RGB uint8)."""
    rng = np.random.default_rng(seed)
    lut = rng.integers(0, 255, size=(int(labels.max()) + 1, 3), dtype=np.uint8)
    return lut[labels]


def overlay_boundaries(image01_or_u8: np.ndarray, labels: np.ndarray, rgb=(255, 0, 0)) -> np.ndarray:
    """Overlay superpixel boundaries on the original image."""
    img = image01_or_u8
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8) if img.max() <= 1.0 else np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.dstack([img, img, img])
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    out = img.copy()
    b = find_boundaries(labels, mode="outer")
    out[b] = np.array(rgb, dtype=np.uint8)
    return out


def _prep01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    if x.max() > 1.0:
        x /= 255.0
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _local_lcs_same(a_gray, b_gray, lum_a=None, lum_b=None, win_size: int = 7):
    """
    Return l/c/s local maps (float32, [0,1]).
    If lum_a/lum_b provided, L term uses their local means.
    """
    a = _prep01(a_gray)
    b = _prep01(b_gray)
    if a.ndim == 3:
        a = np.mean(a, axis=2)
    if b.ndim == 3:
        b = np.mean(b, axis=2)

    if lum_a is None:
        lum_a = a
    if lum_b is None:
        lum_b = b
    lum_a = _prep01(lum_a)
    lum_b = _prep01(lum_b)
    if lum_a.ndim == 3:
        lum_a = np.mean(lum_a, axis=2)
    if lum_b.ndim == 3:
        lum_b = np.mean(lum_b, axis=2)

    H, W = a.shape
    win = min(win_size, H if H % 2 else H - 1, W if W % 2 else W - 1)
    win = max(3, int(win) | 1)

    def box_mu(x):
        return uniform_filter(x, size=win, mode="reflect")

    def box_E(xy):
        return uniform_filter(xy, size=win, mode="reflect")

    mu_a = box_mu(a)
    mu_b = box_mu(b)
    mu_la = box_mu(lum_a)
    mu_lb = box_mu(lum_b)

    sigma_a2 = box_E(a * a) - mu_a * mu_a
    sigma_b2 = box_E(b * b) - mu_b * mu_b
    sigma_a = np.sqrt(np.clip(sigma_a2, 0, None) + 1e-6)
    sigma_b = np.sqrt(np.clip(sigma_b2, 0, None) + 1e-6)
    cov_ab = box_E(a * b) - mu_a * mu_b

    C1 = (0.01) ** 2
    C2 = (0.03) ** 2
    C3 = C2 / 2.0

    l = (2 * mu_la * mu_lb + C1) / (mu_la * mu_la + mu_lb * mu_lb + C1)
    c = (2 * sigma_a * sigma_b + C2) / (sigma_a * sigma_a + sigma_b * sigma_b + C2)
    s = (cov_ab + C3) / (sigma_a * sigma_b + C3)

    return (np.clip(l, 0, 1).astype(np.float32),
            np.clip(c, 0, 1).astype(np.float32),
            np.clip(s, 0, 1).astype(np.float32))


def _affinity_ssim4(img: np.ndarray, win_size: int = 7, luminance: Optional[np.ndarray] = None) -> np.ndarray:
    """4-neighborhood SSIM affinity. If luminance provided, SSIM L term uses it."""
    imgf = _prep01(img)
    H, W = imgf.shape[:2]

    if luminance is not None:
        lum = _prep01(luminance)
        if lum.ndim == 3:
            if lum.shape[2] == 4:
                lum = lum[..., :3]
            if lum.shape[2] == 3:
                lum = color.rgb2gray(lum)
            else:
                lum = lum.mean(axis=2)
        lum = np.clip(lum, 0, 1).astype(np.float32)
    else:
        lum = None

    shifts = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    maps = []
    for dy, dx in shifts:
        shifted = np.zeros_like(imgf)
        if dy == 1:
            shifted[1:, :] = imgf[:-1, :]
        if dy == -1:
            shifted[:-1, :] = imgf[1:, :]
        if dx == 1:
            shifted[:, 1:] = imgf[:, :-1]
        if dx == -1:
            shifted[:, :-1] = imgf[:, 1:]

        if lum is not None:
            lum_shift = np.zeros_like(lum)
            if dy == 1:
                lum_shift[1:, :] = lum[:-1, :]
            if dy == -1:
                lum_shift[:-1, :] = lum[1:, :]
            if dx == 1:
                lum_shift[:, 1:] = lum[:, :-1]
            if dx == -1:
                lum_shift[:, :-1] = lum[:, 1:]
        else:
            lum_shift = None

        l, c, s = _local_lcs_same(imgf, shifted, lum_a=lum, lum_b=lum_shift, win_size=win_size)
        maps.append((l * c * s).astype(np.float32))

    affinity = np.maximum.reduce(maps).astype(np.float32)
    affinity = np.nan_to_num(affinity, nan=0.0, posinf=1.0, neginf=0.0)
    return maximum_filter(affinity, size=3).astype(np.float32)


def _load_luminance(path: str) -> np.ndarray:
    lum = io.imread(path).astype(np.float32)
    if lum.ndim == 3 and lum.shape[2] > 1:
        if lum.shape[2] == 4:
            lum = lum[..., :3]
        lum = color.rgb2gray(_prep01(lum)).astype(np.float32)
    return lum

def estimate_black_sky_mask(
    img_rgb: np.ndarray,
    luminance: np.ndarray | None = None,
    top_frac: float = 0.45,
    lum_p: float = 25,
    grad_max: float = 0.12,
) -> np.ndarray:

    img = img_rgb.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]

    H, W = img.shape[:2]
    top_h = int(H * top_frac)

    if luminance is not None:
        lum = luminance.astype(np.float32)
        lo, hi = np.percentile(lum, 1.0), np.percentile(lum, 99.5)
        lum = np.clip(lum, lo, hi)
        lum = (lum - lo) / (hi - lo + 1e-6)
    else:
        lum = color.rgb2gray(img).astype(np.float32)

    # Low brightness threshold: Use quantiles for greater stability (adapts to different exposures)
    t_lum = float(np.percentile(lum[:top_h, :], lum_p))
    low_lum = lum < t_lum

    # Low texture: Sobel gradient
    g = sobel(lum)
    low_grad = g < grad_max

    mask = np.zeros((H, W), dtype=bool)
    mask[:top_h, :] = low_lum[:top_h, :] & low_grad[:top_h, :]

    # Clean noise
    mask = binary_opening(mask, disk(2))
    mask = binary_closing(mask, disk(4))

    # Only keep the part connected to the top edge (crucial! To prevent the black body and road shadows from being merged in).
    cc = cc_label(mask, connectivity=1)
    top_ids = np.unique(cc[0, :])
    top_ids = top_ids[top_ids != 0]
    if top_ids.size > 0:
        mask = np.isin(cc, top_ids)
    else:
        mask[:] = False

    return mask

def method_fh_ssim_global_merge(
    image: np.ndarray,
    fh_scale: float = 250.0,
    fh_sigma: float = 0.8,
    fh_min_size: int = 50,
    ssim_win: int = 7,
    edge_alpha: float = 1.4,
    bright_factor: float = 2.0,
    merge_min_area: int = 30,
    luminance: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    FH -> (global) SSIM+watershed -> intersection merge -> small-fragment merge.

    SSIM L term uses `luminance` if provided.
    """
    img = img_as_float32(image)
    H, W = img.shape[:2]
    if img.ndim == 2:
        img_rgb = np.dstack([img, img, img])
    else:
        img_rgb = img[..., :3] if (img.ndim == 3 and img.shape[2] >= 3) else img

    gray = color.rgb2gray(img_rgb).astype(np.float32)

    # normalize luminance to 0..1 robustly (keep behavior similar to your previous version)
    lum_for_ssim = None
    if luminance is not None:
        lum = luminance.astype(np.float32)
        lo = float(np.percentile(lum, 1.0))
        hi = float(np.percentile(lum, 99.5))
        if hi <= lo + 1e-6:
            lo = float(lum.min())
            hi = float(lum.max())
        lum = np.clip(lum, lo, hi)
        lum = (lum - lo) / float(hi - lo + 1e-6)
        if lum.ndim == 3:
            if lum.shape[2] == 4:
                lum = lum[..., :3]
            if lum.shape[2] == 3:
                lum = color.rgb2gray(_prep01(lum))
            else:
                lum = lum.mean(axis=2)
        lum_for_ssim = lum.astype(np.float32)

    # 1) FH
    lab_fh = seg_fh(img_rgb, scale=fh_scale, sigma=fh_sigma, min_size=fh_min_size).astype(np.int32)
    lab_fh = relabel_contiguous(lab_fh)

    # 2) SSIM affinity
    affinity = _affinity_ssim4(img_rgb, win_size=ssim_win, luminance=lum_for_ssim)

    # 3) edge cost + global watershed
    grad_base = lum_for_ssim if (lum_for_ssim is not None) else gray
    edge_cost = (1.0 - affinity) ** float(max(1.0, edge_alpha))
    edge_cost = np.clip(edge_cost + 0.20 * sobel(grad_base), 0, 1)
    edge_cost = gaussian_filter(edge_cost, 1.0)

    base_target_superpx = max(120, int(0.0010 * H * W))
    target_superpx = max(25, int(base_target_superpx / max(1e-6, float(bright_factor))))

    step = int(np.sqrt(max(1, (H * W) / max(1, target_superpx))))
    step = max(4, step)
    markers = np.zeros((H, W), np.int32)
    mid = 1
    ys = np.arange(0, H, step)
    xs = np.arange(0, W, step)
    for yy in ys:
        for xx in xs:
            markers[yy, xx] = mid
            mid += 1
    if mid <= 2:
        markers[H // 2, W // 2] = 1

    lab_ssim = watershed(edge_cost, markers=markers, connectivity=1, compactness=0).astype(np.int32)
    lab_ssim = relabel_contiguous(lab_ssim)

    # 4) intersection merge
    K = int(lab_ssim.max()) + 1
    combined = (lab_fh.astype(np.int64) * K + lab_ssim.astype(np.int64)).astype(np.int64)
    combined = relabel_contiguous(combined.astype(np.int32))

    # 5) merge tiny fragments
    if int(merge_min_area) > 0:
        areas = np.bincount(combined.ravel())
        small_ids = np.where(areas < int(merge_min_area))[0]
        if small_ids.size > 0:
            comb2 = combined.copy()
            st = np.array([[0, 1, 0],
                           [1, 1, 1],
                           [0, 1, 0]], dtype=bool)
            for sid in small_ids:
                msk = (comb2 == sid)
                if not np.any(msk):
                    continue
                dil = ndimage.binary_dilation(msk, structure=st)
                border = dil & (~msk)
                neigh = np.unique(comb2[border])
                neigh = neigh[neigh != sid]
                if neigh.size == 0:
                    continue
                # choose neighbor with most shared border
                best = int(neigh[0])
                best_cnt = -1
                for nb in neigh:
                    cnt = int(np.count_nonzero(border & (comb2 == nb)))
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best = int(nb)
                comb2[msk] = best
            combined = relabel_contiguous(comb2)

    return combined


# ---------- SAM checkpoint helper ----------

def _default_sam_checkpoint(sam_type: str = "h") -> str:
    home = os.path.expanduser("./weights")
    mapping = {
        "h": "sam_vit_h_4b8939.pth",
        "l": "sam_vit_l_0b3195.pth",
        "b": "sam_vit_b_01ec64.pth",
    }
    ck = os.path.join(home, mapping.get(sam_type.lower(), "sam_vit_h_4b8939.pth"))
    return ck if os.path.exists(ck) else ""


# ------------------------ KEEP THIS FUNCTION ------------------------

def method_yolo_sam_keep_superpixels(
    image: np.ndarray,
    # YOLO
    yolo_weights: str = "./weight/yolov8s-seg.pt",
    yolo_conf: float = 0.25,
    yolo_iou: float = 0.50,
    yolo_device: str | None = None,
    use_sam: bool = False,
    sam_type: str = "h",
    sam_checkpoint: str = "",
    # superpixels (fixed: global merge)
    sp_kwargs: dict | None = None,
    luminance: np.ndarray | None = None,
    # snap params
    snap_band_px: int = 2,
    snap_major_frac: float = 0.5,
    yolo_model=None,
    sam_predictor=None,
) -> np.ndarray:
    """
    YOLO(+optional SAM) instance masks; global FH+SSIM(global_merge) superpixels;
    keep superpixels inside instances; optional narrow-band snapping.
    """
    if sp_kwargs is None:
        sp_kwargs = {}

    if not _HAS_ULTRA:
        raise RuntimeError("ultralytics (YOLO) not found. Please install: pip install ultralytics")
    if cv2 is None:
        raise RuntimeError("opencv-python (cv2) not found. Please install: pip install opencv-python")

    img = image
    if img.dtype != np.uint8:
        img_u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8) if img.max() <= 1.0 else np.clip(img, 0, 255).astype(np.uint8)
    else:
        img_u8 = img.copy()
    if img_u8.ndim == 2:
        img_u8 = np.stack([img_u8] * 3, axis=-1)
    if img_u8.ndim == 3 and img_u8.shape[2] == 4:
        img_u8 = img_u8[:, :, :3]

    H, W = img_u8.shape[:2]

    # ---------- A) YOLO (+SAM) instance masks ----------
    yolo = yolo_model if (yolo_model is not None) else YOLO(yolo_weights)
    r = yolo.predict(
        source=img_u8,
        conf=float(yolo_conf),
        iou=float(yolo_iou),
        retina_masks=True,
        verbose=False,
        device=yolo_device,
    )[0]

    boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4), dtype=np.float32)
    clses = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros((0,), dtype=int)
    confs = r.boxes.conf.cpu().numpy().astype(float) if r.boxes is not None else np.zeros((0,), dtype=float)

    masks = []
    if r.masks is not None:
        m = r.masks.data.cpu().numpy()  # (N,H,W)
        for i in range(m.shape[0]):
            mk = (cv2.GaussianBlur(m[i], (3, 3), 0) > 0.4)
            masks.append({
                "mask": mk,
                "cls": int(clses[i]) if i < len(clses) else -1,
                "score": float(confs[i]) if i < len(confs) else 1.0,
            })

    if use_sam:
        if sam_predictor is None:
            device = yolo_device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = sam_model_registry[f"vit_{sam_type}"](checkpoint=sam_checkpoint).to(device)
            sam_predictor = SamPredictor(model)

        sam_predictor.set_image(img_u8)

        for i, box in enumerate(boxes.astype(np.float32)):
            sm, sc, _ = sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box,
                multimask_output=True,
            )

            best = int(np.argmax(sc))
            sam_mask = sm[best].astype(bool)
            masks[i]["mask"] = masks[i]["mask"] | sam_mask

    # ---------- B) global superpixels (FH+SSIM global merge) ----------
    merged = dict(sp_kwargs or {})
    if luminance is not None:
        merged["luminance"] = luminance

    allowed = method_fh_ssim_global_merge.__code__.co_varnames
    filtered = {k: v for k, v in merged.items() if k in allowed}
    base_labels = method_fh_ssim_global_merge(img, **filtered).astype(np.int32)
    base_labels = relabel_contiguous(base_labels)

    # ---------- C) keep superpixels inside each instance ----------
    final = np.full((H, W), -1, np.int32)
    used = np.zeros_like(base_labels, bool)
    next_id = 0

    for it in masks:
        mk = it["mask"].astype(bool)
        if mk.shape != (H, W):
            mk = cv2.resize(mk.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        if not mk.any():
            continue

        inst_labels = np.zeros((H, W), np.int32)
        inst_labels[mk] = base_labels[mk] + 1  # +1 avoid 0 background
        sub = cc_label(inst_labels, connectivity=1)
        sub_ids = np.unique(sub[sub > 0])
        for sid in sub_ids:
            sel = (sub == sid)
            final[sel] = next_id
            used[sel] = True
            next_id += 1

        # ---------- D) snap band ----------
        if snap_band_px > 0:
            band = dilation(mk.astype(np.uint8), square(2 * snap_band_px + 1)).astype(bool) & (~mk)
            if band.any():
                band_ids = np.unique(base_labels[band])
                for bid in band_ids:
                    if bid < 0:
                        continue
                    sp_mask = (base_labels == bid)
                    inside = np.count_nonzero(sp_mask & mk)
                    total = np.count_nonzero(sp_mask)
                    if total == 0:
                        continue
                    if inside / float(total) >= float(snap_major_frac):
                        touching_ids, counts = np.unique(final[(sp_mask & mk)], return_counts=True)
                        touching_ids = touching_ids[touching_ids >= 0]
                        if touching_ids.size > 0:
                            tgt = touching_ids[int(np.argmax(counts))]
                            add_sel = band & sp_mask
                            final[add_sel] = tgt
                            used[add_sel] = True

    # ---------- E) background keeps base superpixels ----------
    bg = (final < 0)
    if np.any(bg):
        remain_ids = np.unique(base_labels[bg])
        id_map = {int(i): (next_id + k) for k, i in enumerate(remain_ids)}
        final[bg] = np.vectorize(id_map.get)(base_labels[bg]).astype(np.int32)
        next_id += len(remain_ids)

    # ---------- F) Merging ----------
    sky_mask = estimate_black_sky_mask(img_u8, luminance=luminance, top_frac=0.25, lum_p=40, grad_max=0.16)
    if sky_mask.any():
        sky_id = int(final.max()) + 1
        final[sky_mask] = sky_id

    return relabel_contiguous(final)


# ------------------------ CLI ------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="YOLO(+SAM) + FH+SSIM(global_merge) superpixels (minimal).")
    p.add_argument("--image", default=None, help="single image path")
    p.add_argument("--input_dir", default=None, help="input directory for batch processing")
    p.add_argument("--luminance", default=None, help="optional luminance image path")
    p.add_argument("--outdir", default="outputs", help="output directory")
    p.add_argument("--seed", type=int, default=0, help="random seed for vis")
    p.add_argument("--luminance_dir", default=None, help="folder containing per-image luminance files")

    # YOLO+SAM
    p.add_argument('--yolo_weights', type=str, default='./weight/yolov8s-seg.pt')
    p.add_argument('--yolo_conf', type=float, default=0.25)
    p.add_argument('--yolo_iou', type=float, default=0.5)
    p.add_argument('--yolo_device', type=str, default=None)
    p.add_argument('--use_sam', action='store_true')
    p.add_argument('--sam_type', type=str, default='h', choices=['h', 'l', 'b'])
    p.add_argument('--sam_checkpoint', type=str, default='')
    p.add_argument('--snap_band_px', type=int, default=2)
    p.add_argument('--snap_major_frac', type=float, default=0.5)

    # superpixel knobs (global merge only)
    p.add_argument("--fh_scale", type=float, default=250.0)
    p.add_argument("--fh_sigma", type=float, default=0.8)
    p.add_argument("--fh_min_size", type=int, default=50)
    p.add_argument("--ssim_win", type=int, default=7)
    p.add_argument("--edge_alpha", type=float, default=1.4)
    p.add_argument("--bright_factor", type=float, default=2.0)
    p.add_argument("--merge_min_area", type=int, default=30)

    return p.parse_args()


def main():
    args = _parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # -------- collect input images --------
    if args.input_dir:
        img_dir = Path(args.input_dir)
        img_paths = sorted(img_dir.glob("*_color_rgb_clip.png"))
        if not img_paths:
            raise RuntimeError(f"No images found in {img_dir}")
    else:
        img_paths = [Path(args.image)]

    yolo_model = YOLO(args.yolo_weights)

    sam_predictor = None
    if args.use_sam:
        device = args.yolo_device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = sam_model_registry[f"vit_{args.sam_type}"](checkpoint=args.sam_checkpoint).to(device)
        sam_predictor = SamPredictor(model)

    sp_kwargs = dict(
        fh_scale=args.fh_scale,
        fh_sigma=args.fh_sigma,
        fh_min_size=args.fh_min_size,
        ssim_win=args.ssim_win,
        edge_alpha=args.edge_alpha,
        bright_factor=args.bright_factor,
        merge_min_area=args.merge_min_area,
    )

    for img_path in img_paths:
        print(f"\n[INFO] Processing: {img_path.name}")

        img = io.imread(img_path).astype(np.float32)
        if img.max() > 1.0:
            img /= 255.0
        if img.ndim == 3 and img.shape[2] == 4:
            img = color.rgba2rgb(np.clip(img, 0, 1))
        img = np.clip(img, 0.0, 1.0).astype(np.float32)

        lum = None
        if args.luminance_dir:
            lum_path = luminance_path_from_rgb(img_path, Path(args.luminance_dir))
            if not lum_path.exists():
                print(f"[WARN] luminance not found for {img_path.name}: {lum_path}")
                lum = None
            else:
                lum = _load_luminance(str(lum_path))
        elif args.luminance:
            lum = _load_luminance(args.luminance)

        labels = method_yolo_sam_keep_superpixels(
            img,
            yolo_weights=args.yolo_weights,
            yolo_conf=args.yolo_conf,
            yolo_iou=args.yolo_iou,
            yolo_device=args.yolo_device,
            use_sam=bool(args.use_sam),
            sam_type=args.sam_type,
            sam_checkpoint=args.sam_checkpoint,
            sp_kwargs=sp_kwargs,
            luminance=lum,
            snap_band_px=args.snap_band_px,
            snap_major_frac=args.snap_major_frac,
            yolo_model=yolo_model,
            sam_predictor=sam_predictor,
        )

        stem = img_path.stem
        outdir = Path(args.outdir)

        np.save(outdir / f"{stem}_labels.npy", labels.astype(np.int32))
        io.imsave(outdir / f"{stem}_vis.png", label2color(labels, seed=int(args.seed)))
        io.imsave(outdir / f"{stem}_overlay.png", overlay_boundaries(img, labels))

        print(f"[OK] {stem}: n_labels={int(labels.max()) + 1}")


if __name__ == "__main__":
    main()
