#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HDR Reproduction System (4K Version + Inverse Reconstruction)
整合：
    ✔ 几何标定 Homography
    ✔ 亮度标定 (L_max, gamma_disp)
    ✔ 色彩标定 (3×3 M)
    ✔ HDR 显示逆向 pipeline（tone map + inverse gamma + color inverse）
    ✔ 4K letterbox 显示
    ✔ 工业相机 warp-back
    ✔ 亮度 & 色彩误差评估
    ✔ 反向估计：从相机 warp-back 图像反推真实场景的亮度 / 色彩（相对）

作者：ChatGPT（按你的数据格式定制 + 反向估计整合）
"""

import argparse
import cv2
import numpy as np
import json
import os


# ============================================================
# 工具函数
# ============================================================

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def read_luminance(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def load_display_calib(path):
    """从 JSON 读取显示亮度标定结果：L_max, gamma_disp"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    L_max = float(data["L_max"])
    gamma_disp = float(data["gamma_disp"])
    return L_max, gamma_disp


def load_color_matrix(path):
    """从 JSON 读取 3×3 色彩标定矩阵 M"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    M = np.array(data["M"], dtype=np.float32)
    return M


def parse_box_str(box_str):
    """
    解析命令行传入的 box: 'x0,y0,w,h'
    """
    parts = box_str.split(",")
    if len(parts) != 4:
        raise ValueError("box 参数格式应为: x0,y0,w,h")
    x0, y0, w, h = map(int, parts)
    return (x0, y0, w, h)


# ============================================================
# 1. 几何标定模块：从相机拍摄的屏幕图自动求 Homography
# ============================================================

def auto_calib_homography(cam_img_path, out_path, screen_w=3840, screen_h=2160):
    img = cv2.imread(cam_img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read camera image: {cam_img_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No contour found for homography calibration.")

    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect).astype(np.float32)

    def order(pts):
        pts = pts[np.argsort(pts[:, 1])]
        top, bottom = pts[:2], pts[2:]
        tl, tr = top[np.argsort(top[:, 0])]
        bl, br = bottom[np.argsort(bottom[:, 0])]
        return np.array([tl, tr, br, bl], np.float32)

    src = order(box)
    dst = np.array([[0, 0],
                    [screen_w - 1, 0],
                    [screen_w - 1, screen_h - 1],
                    [0, screen_h - 1]], np.float32)

    H, _ = cv2.findHomography(src, dst)
    np.savez(out_path, H=H)

    print(f"[geom] saved homography → {out_path}")
    return H


# ============================================================
# 2. 亮度标定模块
# ============================================================

def luminance_calib(img_dir, out_json, step=32):
    """
    输入：相机拍摄 warp 后亮度图像（线性浮点）
       lum_S000.tiff, lum_S032.tiff ...
    """

    levels = list(range(0, 256, step))
    if levels[-1] != 255:
        levels.append(255)

    vals_S = []
    vals_L = []

    for s in levels:
        fname = f"lum_S{s:03d}.tiff"
        fpath = os.path.join(img_dir, fname)
        if not os.path.exists(fpath):
            print(f"[WARN] Missing {fpath}")
            continue

        img = read_luminance(fpath)
        mean_L = float(np.mean(img))
        print(f"S={s} → {mean_L:.4f} cd/m²")

        vals_S.append(s)
        vals_L.append(mean_L)

    S = np.array(vals_S, np.float32) / 255.0
    L = np.array(vals_L, np.float32)

    # 拟合 log L = gamma * log S + log(L_max)
    log_S = np.log(np.clip(S, 1e-6, 1))
    log_L = np.log(np.clip(L, 1e-6, None))

    gamma, log_Lmax = np.linalg.lstsq(
        np.vstack([log_S, np.ones_like(log_S)]).T, log_L, rcond=None
    )[0]
    L_max = float(np.exp(log_Lmax))

    print(f"[lum] L_max={L_max:.4f}, gamma={gamma:.4f}")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"L_max": float(L_max), "gamma_disp": float(gamma)}, f, indent=4)

    return L_max, gamma


# ============================================================
# 3. 色彩标定模块
# ============================================================

def color_calib(patch_img, captured_img, rows, cols, out_json, gamma_disp):
    """标定屏幕→相机 3×3 矩阵 M"""

    patch = cv2.imread(patch_img)
    cap = cv2.imread(captured_img)
    if patch is None:
        raise FileNotFoundError(f"Cannot read patch image: {patch_img}")
    if cap is None:
        raise FileNotFoundError(f"Cannot read captured patch image: {captured_img}")

    H, W = patch.shape[:2]
    ph = H // rows
    pw = W // cols

    X = []  # 屏幕输入的线性 RGB
    Y = []  # 相机 RGB

    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * ph, (r + 1) * ph
            x0, x1 = c * pw, (c + 1) * pw

            p_block = patch[y0:y1, x0:x1]
            c_block = cap[y0:y1, x0:x1]

            p_mean = np.mean(p_block.reshape(-1, 3), 0)[::-1] / 255.0  # RGB
            c_mean = np.mean(c_block.reshape(-1, 3), 0)[::-1] / 255.0

            # 屏幕输入要去 gamma
            p_lin = p_mean ** gamma_disp

            X.append(p_lin)
            Y.append(c_mean)

    X = np.array(X, np.float32)
    Y = np.array(Y, np.float32)

    # 求解 X M ≈ Y
    M, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"M": M.tolist()}, f, indent=4)

    print(f"[color] save M → {out_json}")
    return M


# ============================================================
# 4. HDR 渲染 Pipeline（正向）
# ============================================================

def tone_map(L, t, p, q, L_max_display):
    """
    正向 tone mapping:
        输入：真实场景亮度 L
        输出：目标显示亮度 L_target（单位：cd/m²），范围 [0, L_max_display]
    """
    L_real_max = float(np.max(L) + 1e-6)
    x = np.clip(L / L_real_max, 0, 1)

    y = np.zeros_like(x)
    mask_s = x < t
    y[mask_s] = t * ((x[mask_s] / t) ** p)
    mask_h = ~mask_s
    xh = (x[mask_h] - t) / (1 - t)
    y[mask_h] = t + (1 - t) * (xh ** q)

    return y * L_max_display


def color_inverse(L_target, RGB_real, L_max, gamma_disp, M):
    """
    生成屏幕输入图（真实场景分辨率，BGR）
    主要改动：
    1）用更稳的亮度权重（Y = 0.2126R+0.7152G+0.0722B）算色度，减少噪声影响
    2）在非常暗的区域自动“去饱和”（往灰色收缩），避免夜景被噪声染成一片蓝/绿
    3）其余流程保持不变：仍然用 L_target + 显示标定 (L_max, gamma_disp, M)
    """
    h, w = L_target.shape

    # BGR -> RGB, 归一化到 [0,1]
    rgb = RGB_real.astype(np.float32) / 255.0
    rgb = rgb[..., ::-1]  # 现在 rgb[...,0]=R,1=G,2=B

    R = rgb[..., 0]
    G = rgb[..., 1]
    B = rgb[..., 2]

    eps = 1e-6

    # 用 Rec.709 权重估计来自 RGB 的场景亮度（更接近人眼亮度）
    Y_rgb = 0.2126 * R + 0.7152 * G + 0.0722 * B

    # 颜色的“相对分量”，用亮度归一化，避免 R+G+B 非常小导致分母几乎全是噪声
    r_c = R / (Y_rgb + eps)
    g_c = G / (Y_rgb + eps)
    b_c = B / (Y_rgb + eps)

    # 归一化，让 r_c + g_c + b_c ≈ 1
    sum_c = r_c + g_c + b_c + eps
    r_c /= sum_c
    g_c /= sum_c
    b_c /= sum_c

    # ---- 在非常暗的区域降低饱和度，防止夜景被噪声染色 ----
    # 用显示目标亮度 L_target / L_max 作为“亮不亮”的依据
    s_norm = np.clip(L_target / (L_max + eps), 0.0, 1.0)

    # 下面两个阈值你可以按需要调：
    # s0 以下基本当成黑：完全变成灰；s1 以上保持原色；中间做线性过渡
    s0, s1 = 0.02, 0.08
    alpha = np.clip((s_norm - s0) / (s1 - s0 + eps), 0.0, 1.0)

    # 往中性灰 (1/3,1/3,1/3) 收缩
    r_c = alpha * r_c + (1.0 - alpha) * (1.0 / 3.0)
    g_c = alpha * g_c + (1.0 - alpha) * (1.0 / 3.0)
    b_c = alpha * b_c + (1.0 - alpha) * (1.0 / 3.0)

    # ---- 屏幕线性亮度（标定空间），保持你的原公式 ----
    s_lin = (np.clip(L_target / L_max, 0, 1)) ** (1.0 / gamma_disp)

    # 目标屏幕线性 RGB（在“屏幕空间”的线性三刺激）
    v_tgt = np.stack([r_c * s_lin, g_c * s_lin, b_c * s_lin], axis=-1)

    # ---- 通过 M_inv 映射到“屏幕输入线性 RGB” ----
    M_inv = np.linalg.inv(M)
    v_lin = v_tgt.reshape(-1, 3) @ M_inv.T
    v_lin = np.clip(v_lin.reshape(h, w, 3), 0.0, 1.0)

    # ---- 应用显示 gamma，得到最终要送给 OLED 的 0~255 RGB ----
    rgb_screen = (v_lin ** (1.0 / gamma_disp)) * 255.0
    rgb_screen = np.clip(rgb_screen, 0.0, 255.0).astype(np.uint8)

    # 回到 BGR，方便后面 cv2.imwrite
    return rgb_screen[..., ::-1]



# ===================== 4K Letterbox 映射 =====================

def place_on_4k_canvas(img_in):
    h, w = img_in.shape[:2]
    W4K, H4K = 3840, 2160
    scale = min(W4K / w, H4K / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    img_resized = cv2.resize(img_in, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H4K, W4K, 3), np.uint8)

    x0 = (W4K - new_w) // 2
    y0 = (H4K - new_h) // 2
    canvas[y0:y0+new_h, x0:x0+new_w] = img_resized

    return canvas, (x0, y0, new_w, new_h)


# ===================== 相机 warp-back =====================

def warp_back(img, H_file, display_box, out_w, out_h):
    """
    img: 相机拍摄图（RGB 或 单通道）
    H_file: npz，包含 "H"
    display_box: (x0, y0, ww, hh) 在 4K 屏幕上的显示区域
    out_w, out_h: 反投影到真实场景的分辨率
    """
    data = np.load(H_file)
    H = data["H"]
    # 首先将相机坐标 warp 到 4K 屏幕坐标
    warp1 = cv2.warpPerspective(img, H, (3840, 2160))

    x0, y0, ww, hh = display_box
    crop = warp1[y0:y0+hh, x0:x0+ww]
    return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)


# ============================================================
# 5. 反向估计模块（Inverse Reconstruction）
# ============================================================

def invert_tone_map(L_cap, t, p, q, L_max_display, L_ref_max=1.0):
    """
    逆向 tone mapping（近似）：
        输入：L_cap ≈ L_target（从相机 warp-back 得到的显示亮度）
        输出：估计的真实场景亮度 L_real_est（相对，峰值为 L_ref_max）

    注意：原正向过程使用 L_real_max = max(L_real)，因此严格物理逆不可得；
         这里恢复的是 L_real / L_real_max 的形状，再用 L_ref_max 标定峰值。
    """
    # 归一化到 [0,1]
    y = np.clip(L_cap / (L_max_display + 1e-6), 0, 1)
    x = np.zeros_like(y)

    # 低亮度段：y = t * (x/t)^p
    mask_s = y < t
    x[mask_s] = t * (np.clip(y[mask_s] / t, 0, 1) ** (1.0 / p))

    # 高亮度段：y = t + (1-t)*(xh^q), xh = (x - t)/(1 - t)
    mask_h = ~mask_s
    yh = np.clip((y[mask_h] - t) / (1 - t + 1e-6), 0, 1)
    x[mask_h] = t + (1 - t) * (yh ** (1.0 / q))

    # x ≈ L_real / L_real_max
    L_real_est = x * float(L_ref_max)
    return L_real_est


def estimate_real_color_from_camera(cam_rgb_back, L_real_est, M, gamma_disp):
    """
    从 warp-back 后的相机 RGB + 估计的真实亮度，估计真实场景颜色（相对）.

    简化假设：
        - 亮度 ∝ R+G+B
        - 色度来自相机测量（经 M^-1 校正）：
            camera_lin → screen_lin → real_color_lin（近似）
    """

    # 相机 BGR -> RGB, [0,1]
    cam_rgb = cam_rgb_back[..., ::-1].astype(np.float32) / 255.0

    # 先近似校正到“屏幕线性 RGB”的空间
    # camera_lin ≈ screen_lin @ M  （与标定约定相关，这里用同一 M）
    # 反变换得到 screen_lin_est（约）
    M_inv = np.linalg.inv(M)
    screen_lin_est = cam_rgb.reshape(-1, 3) @ M_inv.T
    screen_lin_est = np.clip(screen_lin_est.reshape(cam_rgb.shape), 1e-6, 1.0)

    # 用 screen_lin_est 的色度作为真实场景色度
    R_s = screen_lin_est[..., 0]
    G_s = screen_lin_est[..., 1]
    B_s = screen_lin_est[..., 2]
    denom = R_s + G_s + B_s + 1e-6

    r_c = R_s / denom
    g_c = G_s / denom
    b_c = B_s / denom

    # 假设真实场景线性强度 ∝ L_real_est^(1/gamma_disp)
    s_real_lin = (np.clip(L_real_est, 0, None) / (np.max(L_real_est) + 1e-6)) ** (1.0 / gamma_disp)

    v_real_lin = np.stack([r_c * s_real_lin,
                           g_c * s_real_lin,
                           b_c * s_real_lin], -1)
    v_real_lin = np.clip(v_real_lin, 0, 1)

    # 再做 gamma 编码得到一个“可视化用”的 RGB_real_est
    RGB_real_est = (v_real_lin ** (1.0 / gamma_disp)) * 255.0
    RGB_real_est = np.clip(RGB_real_est, 0, 255).astype(np.uint8)

    # 回到 BGR 方便和 OpenCV 对接
    return RGB_real_est[..., ::-1]


def inverse_reconstruction(cam_rgb_path,
                           cam_lum_path,
                           homography_file,
                           display_box,
                           display_calib_path,
                           color_calib_path,
                           t, p, q,
                           lum_real_ref_path=None):
    """
    从相机图像 + 标定结果反向估计真实场景的亮度 / 色彩（相对）

    cam_rgb_path:    相机拍摄的 RGB 图路径
    cam_lum_path:    相机拍摄的亮度图路径（单通道）
    homography_file: .npz, 内有 H
    display_box:     (x0, y0, w, h) 屏幕上显示区域
    display_calib_path: 显示亮度标定 json
    color_calib_path:   色彩标定 json
    t, p, q:         tone mapping 参数
    lum_real_ref_path: (可选) 真实场景亮度, 仅用于确定 L_ref_max 和评估误差
    """

    # 读取标定
    L_max_display, gamma_disp = load_display_calib(display_calib_path)
    M = load_color_matrix(color_calib_path)

    # 读取相机图像
    cam_rgb = cv2.imread(cam_rgb_path)
    if cam_rgb is None:
        raise FileNotFoundError(f"Cannot read camera RGB: {cam_rgb_path}")
    cam_lum = read_luminance(cam_lum_path)

    # 若有真实亮度，用其分辨率做 warp-back 输出
    if lum_real_ref_path is not None and os.path.exists(lum_real_ref_path):
        L_real_ref = read_luminance(lum_real_ref_path)
        out_h, out_w = L_real_ref.shape
        L_ref_max = float(np.max(L_real_ref))
    else:
        # 没有真实亮度时，使用相机亮度图分辨率做 warp-back
        out_h, out_w = cam_lum.shape
        L_ref_max = 1.0  # 只做相对亮度

        L_real_ref = None  # 后面评估时判断

    # warp-back 到真实场景坐标
    L_cap_back = warp_back(cam_lum, homography_file, display_box, out_w, out_h)
    cam_rgb_back = warp_back(cam_rgb, homography_file, display_box, out_w, out_h)

    # 逆向 tone mapping 得到 L_real_est（相对）
    L_real_est = invert_tone_map(L_cap_back, t, p, q,
                                 L_max_display, L_ref_max=L_ref_max)

    # 逆向色彩估计
    RGB_real_est = estimate_real_color_from_camera(
        cam_rgb_back, L_real_est, M, gamma_disp
    )

    # 若有真实亮度 / 颜色，做误差评估
    metrics = ""
    if L_real_ref is not None:
        mae_L = float(np.mean(np.abs(L_real_est - L_real_ref)))
        metrics += f"Inverse Luminance MAE={mae_L:.4f}\n"

    # 如果有真实 RGB，也可进一步评估（由调用者自己计算或补充）
    return L_real_est, RGB_real_est, metrics


# ============================================================
#  主程序入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="HDR Reproduction System (4K Integrated + Inverse)")
    sub = parser.add_subparsers(dest="mode")

    # ---------- mode 1: 几何标定 ----------
    p1 = sub.add_parser("geom_calib")
    p1.add_argument("--cam_img", required=True)
    p1.add_argument("--out", default="calibration/homography.npz")

    # ---------- mode 2: 亮度标定 ----------
    p2 = sub.add_parser("lum_calib")
    p2.add_argument("--img_dir", required=True)
    p2.add_argument("--out", default="calibration/display_calib.json")
    p2.add_argument("--step", type=int, default=32)

    # ---------- mode 3: 色彩标定 ----------
    p3 = sub.add_parser("color_calib")
    p3.add_argument("--patch_img", required=True)
    p3.add_argument("--captured_img", required=True)
    p3.add_argument("--rows", type=int, default=4)
    p3.add_argument("--cols", type=int, default=6)
    p3.add_argument("--display_calib", required=True)
    p3.add_argument("--out", default="calibration/color_calib.json")

    # ---------- mode 4: 渲染（正向） ----------
    p4 = sub.add_parser("render")
    p4.add_argument("--rgb_real", required=True)
    p4.add_argument("--lum_real", required=True)
    p4.add_argument("--display_calib", required=True)
    p4.add_argument("--color_calib", required=True)
    p4.add_argument("--homography", required=True)

    p4.add_argument("--camera_rgb")
    p4.add_argument("--camera_lum")

    p4.add_argument("--p", type=float, default=0.7)
    p4.add_argument("--q", type=float, default=1.5)
    p4.add_argument("--t", type=float, default=0.5)

    p4.add_argument("--outdir", default="render/")

    # ---------- mode 5: 反向估计（inverse） ----------
    p5 = sub.add_parser("inverse")
    p5.add_argument("--camera_rgb", required=True, help="相机拍摄的 RGB 图像")
    p5.add_argument("--camera_lum", required=True, help="相机拍摄的亮度图像")
    p5.add_argument("--display_calib", required=True, help="显示亮度标定 JSON")
    p5.add_argument("--color_calib", required=True, help="色彩标定 JSON")
    p5.add_argument("--homography", required=True, help="几何标定 homography.npz")
    p5.add_argument("--box", required=True, help="显示区域: x0,y0,w,h (与 render 时的 box 一致)")

    p5.add_argument("--lum_real", help="(可选) 真实场景亮度，用于评估误差")
    p5.add_argument("--rgb_real", help="(可选) 真实场景 RGB，用于额外评估")

    p5.add_argument("--p", type=float, default=0.7)
    p5.add_argument("--q", type=float, default=1.5)
    p5.add_argument("--t", type=float, default=0.5)

    p5.add_argument("--outdir", default="inverse/")

    args = parser.parse_args()

    ensure_dir("calibration/")
    ensure_dir("render/")
    ensure_dir("inverse/")

    # ========================================================
    # 1) 几何标定
    # ========================================================
    if args.mode == "geom_calib":
        auto_calib_homography(args.cam_img, args.out)
        return

    # ========================================================
    # 2) 亮度标定
    # ========================================================
    if args.mode == "lum_calib":
        luminance_calib(args.img_dir, args.out, args.step)
        return

    # ========================================================
    # 3) 色彩标定
    # ========================================================
    if args.mode == "color_calib":
        with open(args.display_calib, "r", encoding="utf-8") as f:
            gamma = json.load(f)["gamma_disp"]
        color_calib(args.patch_img, args.captured_img,
                    args.rows, args.cols, args.out, gamma)
        return

    # ========================================================
    # 4) HDR 渲染 + warp-back (正向)
    # ========================================================
    if args.mode == "render":
        # --- load data ---
        RGB_real = cv2.imread(args.rgb_real)
        if RGB_real is None:
            raise FileNotFoundError(f"Cannot read rgb_real: {args.rgb_real}")
        L_real = read_luminance(args.lum_real)
        h, w = L_real.shape

        L_max, gamma_disp = load_display_calib(args.display_calib)
        M = load_color_matrix(args.color_calib)

        # ---- tone mapping ----
        L_target = tone_map(L_real, args.t, args.p, args.q, L_max)

        # ---- inverse color (生成屏幕输入) ----
        RGB_in = color_inverse(L_target, RGB_real, L_max, gamma_disp, M)
        ensure_dir(args.outdir)
        cv2.imwrite(os.path.join(args.outdir, "screen_real.png"), RGB_in)

        # ---- place on 4k ----
        screen4k, box = place_on_4k_canvas(RGB_in)
        cv2.imwrite(os.path.join(args.outdir, "screen_4k.png"), screen4k)

        # ---- warp-back 测试 ----
        results = ""

        if args.camera_lum:
            camL = read_luminance(args.camera_lum)
            L_back = warp_back(camL, args.homography, box, w, h)
            mae = float(np.mean(np.abs(L_back - L_target)))
            results += f"Luminance MAE={mae:.4f}\n"
            cv2.imwrite(os.path.join(args.outdir, "captured_lum_back.png"), L_back)

        if args.camera_rgb:
            camR = cv2.imread(args.camera_rgb)
            if camR is None:
                raise FileNotFoundError(f"Cannot read camera_rgb: {args.camera_rgb}")
            R_back = warp_back(camR, args.homography, box, w, h)
            diff = np.mean(np.abs(
                R_back.astype(np.float32) / 255.0 -
                RGB_real.astype(np.float32) / 255.0
            ))
            results += f"Color MAE={diff:.4f}\n"
            cv2.imwrite(os.path.join(args.outdir, "captured_rgb_back.png"), R_back)

        with open(os.path.join(args.outdir, "results.txt"), "w", encoding="utf-8") as f:
            f.write(results)
        print(f"[render] display box on 4K = {box}")
        print(results)
        return

    # ========================================================
    # 5) 反向估计模式：从相机图像反推真实场景（相对）
    # ========================================================
    if args.mode == "inverse":
        ensure_dir(args.outdir)

        display_box = parse_box_str(args.box)

        L_real_est, RGB_real_est, metrics = inverse_reconstruction(
            cam_rgb_path=args.camera_rgb,
            cam_lum_path=args.camera_lum,
            homography_file=args.homography,
            display_box=display_box,
            display_calib_path=args.display_calib,
            color_calib_path=args.color_calib,
            t=args.t, p=args.p, q=args.q,
            lum_real_ref_path=args.lum_real
        )

        # 保存估计结果
        np.save(os.path.join(args.outdir, "L_real_est.npy"), L_real_est)
        cv2.imwrite(os.path.join(args.outdir, "RGB_real_est.png"), RGB_real_est)

        # 若提供真实 RGB，这里简单做一个 MAE（可按需更改）
        if args.rgb_real and os.path.exists(args.rgb_real):
            RGB_real_gt = cv2.imread(args.rgb_real)
            if RGB_real_gt is not None:
                h_gt, w_gt = RGB_real_gt.shape[:2]
                h_est, w_est = RGB_real_est.shape[:2]
                if (h_gt, w_gt) != (h_est, w_est):
                    RGB_real_gt = cv2.resize(RGB_real_gt, (w_est, h_est), interpolation=cv2.INTER_AREA)

                mae_rgb = float(np.mean(
                    np.abs(RGB_real_est.astype(np.float32) / 255.0 -
                           RGB_real_gt.astype(np.float32) / 255.0)
                ))
                metrics += f"Inverse Color MAE={mae_rgb:.4f}\n"

        with open(os.path.join(args.outdir, "inverse_results.txt"), "w", encoding="utf-8") as f:
            f.write(metrics)

        print(metrics)
        return


if __name__ == "__main__":
    main()
