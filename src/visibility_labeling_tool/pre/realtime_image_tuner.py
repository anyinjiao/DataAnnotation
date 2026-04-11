import cv2
import numpy as np
import json
import os
import time
import sys
import tkinter as tk
from tkinter import ttk

# ---------------- 基础设置 ----------------
if len(sys.argv) < 2:
    print("python realtime_image_tuner.py image_path")
    sys.exit(1)

image_path = sys.argv[1]
if not os.path.exists(image_path):
    print(f"Cannot find the image: {image_path}")
    sys.exit(1)

output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

img = cv2.imread(image_path)
if img is None:
    print("Cannot read the image, Please check the path")
    sys.exit(1)

img_float = img.astype(np.float32) / 255.0
h, w = img.shape[:2]

# 创建窗口
cv2.namedWindow("Image", cv2.WINDOW_NORMAL)

# 设置为全屏无边框
cv2.setWindowProperty("Image", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
is_fullscreen = True

# 用来保存当前显示图像，给“保存”按钮使用
current_img_gamma = img.copy()


def build_piecewise_gamma_lut(t=0.5, p=0.7, q=1.5):
    """
    分段 Gamma 曲线：
    t: 阈值 (0~1)，分割暗部 / 亮部
    p: 暗部指数 (<1 提亮暗部)
    q: 亮部指数 (>1 压暗亮部)
    """
    t = max(1e-6, min(1 - 1e-6, t))  # 防止极端 0 或 1
    lut = np.empty(256, dtype=np.uint8)

    for i in range(256):
        x = i / 255.0
        if x < t:
            y = t * (x / t) ** p
        else:
            y = t + (1 - t) * ((x - t) / (1 - t)) ** q
        y = max(0.0, min(1.0, y))
        lut[i] = int(y * 255 + 0.5)
    return lut


def build_reinhard_lut(exposure=1.0):
    """
    Reinhard tone mapping:
        y = x / (1 + x)
    这里 x 使用 exposure 进行简单放大，以便压缩高亮。
    """
    exposure = max(0.01, float(exposure))
    lut = np.empty(256, dtype=np.uint8)
    for i in range(256):
        x = (i / 255.0) * exposure
        y = x / (1.0 + x)
        y = max(0.0, min(1.0, y))
        lut[i] = int(y * 255 + 0.5)
    return lut


def build_filmic_lut(exposure=1.0):
    """
    Filmic (Uncharted 2 / Hable curve) LUT。
    使用经典参数，并通过白点归一化。
    """
    exposure = max(0.01, float(exposure))

    A = 0.15
    B = 0.50
    C = 0.10
    D = 0.20
    E = 0.02
    F = 0.30
    W = 11.2  # 常用白点

    def tonemap(x):
        return ((x * (A * x + C * B) + D * E) /
                (x * (A * x + B) + D * F)) - E / F

    white_scale = tonemap(W)
    white_scale = max(1e-6, white_scale)

    lut = np.empty(256, dtype=np.uint8)
    for i in range(256):
        # 简单把 0~1 映射到一个 HDR 范围，乘以 exposure 调整
        x = (i / 255.0) * exposure * 4.0
        y = tonemap(x) / white_scale
        y = max(0.0, min(1.0, y))
        lut[i] = int(y * 255 + 0.5)
    return lut


# ---------------- Tk 控制小窗口 ----------------
root = tk.Tk()
root.title("Image Control")
root.geometry("260x380")
root.attributes("-topmost", True)

# Tk 变量
contrast_var = tk.DoubleVar(value=1.0)  # 0.5 ~ 3.0
gamma_var = tk.DoubleVar(value=1.0)     # Exposure
b_var = tk.DoubleVar(value=1.0)         # B 通道缩放
g_var = tk.DoubleVar(value=1.0)         # G 通道缩放
r_var = tk.DoubleVar(value=1.0)         # R 通道缩放

shadow_p_var = tk.DoubleVar(value=0.8)     # 暗部指数 p (<1)
highlight_q_var = tk.DoubleVar(value=1.2)  # 亮部指数 q (>1)
mid_t_var = tk.DoubleVar(value=0.5)        # 中间阈值 t (0~1)

tone_mapping_var = tk.StringVar(value="Piecewise")

root.columnconfigure(1, weight=1)


def create_labeled_entry(parent, text, var, row):
    label = ttk.Label(parent, text=text)
    label.grid(row=row, column=0, padx=5, pady=5, sticky="w")

    entry = ttk.Entry(parent, textvariable=var, width=10)
    entry.grid(row=row, column=1, padx=5, pady=5, sticky="ew")

    def validate_and_update(*args):
        try:
            float(var.get())
        except Exception:
            return

    var.trace_add("write", validate_and_update)

    return entry


# 额外：Luv 通道控制
L_var = tk.DoubleVar(value=1.0)
u_var = tk.DoubleVar(value=1.0)
v_var = tk.DoubleVar(value=1.0)

# 创建数值输入框
create_labeled_entry(root, "Contrast", contrast_var, 0)
create_labeled_entry(root, "Exposure", gamma_var, 1)
create_labeled_entry(root, "L channel", L_var, 2)
create_labeled_entry(root, "u channel", u_var, 3)
create_labeled_entry(root, "v channel", v_var, 4)

# 新增：RGB 三通道独立控制
create_labeled_entry(root, "B scale", b_var, 5)
create_labeled_entry(root, "G scale", g_var, 6)
create_labeled_entry(root, "R scale", r_var, 7)

# 分段 gamma 参数
create_labeled_entry(root, "Shadow p (<1)", shadow_p_var, 8)
create_labeled_entry(root, "Highlight q (>1)", highlight_q_var, 9)
create_labeled_entry(root, "Mid threshold t", mid_t_var, 10)

# Tone mapping 选择
tone_label = ttk.Label(root, text="Tone mapping")
tone_label.grid(row=11, column=0, padx=5, pady=5, sticky="w")

tone_combo = ttk.Combobox(
    root,
    textvariable=tone_mapping_var,
    values=("Piecewise", "Reinhard", "Filmic"),
    state="readonly",
    width=10
)
tone_combo.grid(row=11, column=1, padx=5, pady=5, sticky="ew")


def save_current():
    """保存当前图像和参数结构"""
    global current_img_gamma
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_img_name = f"{base_name}_tuned_{timestamp}.png"
    out_json_name = f"{base_name}_tuned_{timestamp}.json"

    out_img_path = os.path.join(output_dir, out_img_name)
    out_json_path = os.path.join(output_dir, out_json_name)

    cv2.imwrite(out_img_path, current_img_gamma)

    params = {
        "image_source": image_path,
        "output_image": out_img_path,
        "contrast": float(contrast_var.get()),
        "exposure": float(gamma_var.get()),
        "tone_mapping": tone_mapping_var.get(),
        "channel_scale": {
            "L": float(L_var.get()),
            "u": float(u_var.get()),
            "v": float(v_var.get()),
            "B": float(b_var.get()),
            "G": float(g_var.get()),
            "R": float(r_var.get()),
            "Shadow p": float(shadow_p_var.get()),
            "Highlight q": float(highlight_q_var.get()),
            "Mid threshold": float(mid_t_var.get())
        }
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=4)

    print(f"Have saved the image: {out_img_path}")
    print(f"Have saved the parameter: {out_json_path}")


def on_close():
    """关闭 Tk 时，一并关闭 OpenCV 窗口"""
    root.destroy()
    cv2.destroyAllWindows()
    sys.exit(0)


root.protocol("WM_DELETE_WINDOW", on_close)

save_btn = ttk.Button(root, text="Save (JSON+PNG)", command=save_current)
save_btn.grid(row=12, column=0, columnspan=2, padx=5, pady=10, sticky="ew")


# ---------------- 实时更新循环 ----------------
def update_image():
    """根据当前控件值更新图片显示"""
    global current_img_gamma, is_fullscreen

    contrast = float(contrast_var.get())
    exposure = float(gamma_var.get())
    tone_mode = tone_mapping_var.get()

    # Luv 缩放
    L_scale = float(L_var.get())
    u_scale = float(u_var.get())
    v_scale = float(v_var.get())

    # RGB 缩放
    B_scale = float(b_var.get())
    G_scale = float(g_var.get())
    R_scale = float(r_var.get())

    # 1) 对比度（在 BGR 中做）
    img_proc = img_float * contrast
    img_proc = np.clip(img_proc, 0.0, 1.0)

    # 2) 转到 Luv
    img_luv = cv2.cvtColor((img_proc * 255).astype(np.uint8), cv2.COLOR_BGR2Luv)
    img_luv = img_luv.astype(np.float32)

    # 3) L、u、v 通道缩放
    img_luv[:, :, 0] *= L_scale
    img_luv[:, :, 1] = (img_luv[:, :, 1] - 128) * u_scale + 128
    img_luv[:, :, 2] = (img_luv[:, :, 2] - 128) * v_scale + 128

    img_luv[:, :, 0] = np.clip(img_luv[:, :, 0], 0, 255)
    img_luv[:, :, 1] = np.clip(img_luv[:, :, 1], 0, 255)
    img_luv[:, :, 2] = np.clip(img_luv[:, :, 2], 0, 255)

    # 4) 转回 BGR
    img_bgr = cv2.cvtColor(img_luv.astype(np.uint8), cv2.COLOR_Luv2BGR)

    # 5) RGB 三通道缩放
    img_bgr = img_bgr.astype(np.float32)
    img_bgr[:, :, 0] *= B_scale  # B
    img_bgr[:, :, 1] *= G_scale  # G
    img_bgr[:, :, 2] *= R_scale  # R
    img_bgr = np.clip(img_bgr, 0, 255).astype(np.uint8)

    # 6) Tone mapping 选择
    if tone_mode == "Reinhard":
        lut = build_reinhard_lut(exposure)
        img_toned = cv2.LUT(img_bgr, lut)
    elif tone_mode == "Filmic":
        lut = build_filmic_lut(exposure)
        img_toned = cv2.LUT(img_bgr, lut)
    else:
        p = float(shadow_p_var.get())
        q = float(highlight_q_var.get())
        t = float(mid_t_var.get())
        lut = build_piecewise_gamma_lut(t, p, q)
        img_toned = cv2.LUT(img_bgr, lut)

    current_img_gamma = img_toned

    # 全屏不拉伸显示（黑边填充）
    screen_rect = cv2.getWindowImageRect("Image")
    screen_w = int(screen_rect[2])
    screen_h = int(screen_rect[3])

    img_h, img_w = img_toned.shape[:2]
    scale = min(screen_w / img_w, screen_h / img_h)
    new_w = int(img_w * scale)
    new_h = int(img_h * scale)

    resized = cv2.resize(img_toned, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    x_start = (screen_w - new_w) // 2
    y_start = (screen_h - new_h) // 2
    canvas[y_start:y_start + new_h, x_start:x_start + new_w] = resized

    cv2.imshow("Image", canvas)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        on_close()
        return
    elif key == ord('f') or key == ord('F'):
        is_fullscreen = not is_fullscreen
        if is_fullscreen:
            cv2.setWindowProperty("Image", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty("Image", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

    root.after(10, update_image)


root.after(10, update_image)
root.mainloop()
