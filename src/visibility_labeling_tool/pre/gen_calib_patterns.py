#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成标定用的标准灰度图和标准彩色 patch 图

功能：
    1) 灰度标定图：
        lum_S000.tiff, lum_S032.tiff, ... 等
        文件名格式和 hdr_reproduction_system.py 中 luminance_calib 一致

    2) 彩色标定 patch 图：
        一张多色块图像，例如 4x6 网格，用于 color_calib

依赖：
    pip install opencv-python numpy
"""

import os
import argparse
import numpy as np
import cv2


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


# ============================================================
# 1. 生成灰度标定图 lum_Sxxx.tiff
# ============================================================

def gen_gray_series(out_dir, width=1920, height=1080, step=32, ext=".tiff"):
    """
    生成一系列灰度图：
        lum_S000.tiff, lum_S032.tiff, ..., lum_S255.tiff

    参数：
        out_dir : 输出目录
        width   : 图像宽度（像素）
        height  : 图像高度（像素）
        step    : 灰度步长，例如 32 -> 0,32,...,255
        ext     : 文件扩展名（默认 .tiff）
    """
    ensure_dir(out_dir)

    levels = list(range(0, 256, step))
    if levels[-1] != 255:
        levels.append(255)

    print(f"[gray] 输出目录: {out_dir}")
    print(f"[gray] 灰度级: {levels}")

    for s in levels:
        img = np.full((height, width), s, dtype=np.uint8)
        fname = f"lum_S{s:03d}{ext}"
        fpath = os.path.join(out_dir, fname)
        cv2.imwrite(fpath, img)
        print(f"  写入: {fpath}")


# ============================================================
# 2. 生成彩色标定 patch 图
# ============================================================

def make_default_palette(n):
    """
    生成一个默认的颜色列表（RGB, 0-255），尽量覆盖暗/中/亮+各种色调。
    数量至少为 n 个，多的会截断。
    """
    # 用 3 个亮度级 + 一些常见纯色 / 中性色
    base_vals = [32, 128, 224]  # 暗 / 中 / 亮
    palette = []

    # 组合：R,G,B 在 base_vals 上的笛卡尔积，得到 27 个颜色
    for r in base_vals:
        for g in base_vals:
            for b in base_vals:
                palette.append((r, g, b))

    # 再加一些特殊点：纯红绿蓝、黄青品、中灰、白
    extra = [
        (255, 0,   0),
        (0,   255, 0),
        (0,   0,   255),
        (255, 255, 0),
        (0,   255, 255),
        (255, 0,   255),
        (128, 128, 128),
        (255, 255, 255),
        (0,   0,   0),
    ]
    palette.extend(extra)

    # 确保够用，然后截断
    if len(palette) < n:
        # 不够的话重复填充
        times = (n + len(palette) - 1) // len(palette)
        palette = (palette * times)[:n]
    else:
        palette = palette[:n]

    return palette


def gen_color_patches(out_path,
                      rows=4, cols=6,
                      width=1920, height=1080,
                      margin_ratio=0.05):
    """
    生成彩色标定 patch 图（屏幕显示用）：

    - 图像尺寸：width x height
    - 内部是 rows x cols 的彩色小块
    - 每块颜色来自一个固定调色板（默认算法生成）

    参数：
        out_path      : 输出图像路径，例如 data/color_patches/patch_screen.png
        rows, cols    : 色块行列数，例如 4x6
        width, height : 输出图像尺寸
        margin_ratio  : 图像四周留一点黑边比例（0~0.5）
    """
    ensure_dir(os.path.dirname(out_path) or ".")

    img = np.zeros((height, width, 3), dtype=np.uint8)

    # 有效区域（去掉一点边缘 margin）
    margin_y = int(height * margin_ratio)
    margin_x = int(width * margin_ratio)
    y0, y1 = margin_y, height - margin_y
    x0, x1 = margin_x, width - margin_x

    patch_h = (y1 - y0) // rows
    patch_w = (x1 - x0) // cols

    n_patches = rows * cols
    palette = make_default_palette(n_patches)

    print(f"[color] 输出图像: {out_path}")
    print(f"[color] 尺寸: {width}x{height}")
    print(f"[color] 网格: {rows}x{cols}, 色块数: {n_patches}")
    print(f"[color] 有效区域: x[{x0},{x1}), y[{y0},{y1})")

    idx = 0
    for r in range(rows):
        for c in range(cols):
            py0 = y0 + r * patch_h
            py1 = py0 + patch_h
            px0 = x0 + c * patch_w
            px1 = px0 + patch_w

            # BGR for OpenCV
            R, G, B = palette[idx]
            color_bgr = (B, G, R)

            img[py0:py1, px0:px1] = color_bgr
            idx += 1

    cv2.imwrite(out_path, img)
    print("[color] 写入完成.")


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="生成 HDR 标定用的标准灰度图和标准彩色 patch 图"
    )
    sub = parser.add_subparsers(dest="mode")

    # 子命令 1：灰度图
    p_gray = sub.add_parser("gray", help="生成灰度标定图 lum_Sxxx.tiff")
    p_gray.add_argument("--out_dir", required=True, help="输出目录，例如 data/lum_calib")
    p_gray.add_argument("--width", type=int, default=1920, help="图像宽度")
    p_gray.add_argument("--height", type=int, default=1080, help="图像高度")
    p_gray.add_argument("--step", type=int, default=32, help="灰度步长（默认 32）")
    p_gray.add_argument("--ext", default=".tiff", help="文件扩展名（默认 .tiff）")

    # 子命令 2：彩色 patch 图
    p_color = sub.add_parser("color", help="生成彩色标定 patch 图")
    p_color.add_argument("--out", required=True, help="输出图像路径，例如 data/color_patches/patch_screen.png")
    p_color.add_argument("--rows", type=int, default=4, help="色块行数")
    p_color.add_argument("--cols", type=int, default=6, help="色块列数")
    p_color.add_argument("--width", type=int, default=1920, help="图像宽度")
    p_color.add_argument("--height", type=int, default=1080, help="图像高度")
    p_color.add_argument("--margin", type=float, default=0.05, help="边缘留黑比例（0~0.5）")

    args = parser.parse_args()

    if args.mode == "gray":
        gen_gray_series(args.out_dir, args.width, args.height, args.step, args.ext)
    elif args.mode == "color":
        gen_color_patches(args.out, args.rows, args.cols,
                          args.width, args.height, args.margin)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
