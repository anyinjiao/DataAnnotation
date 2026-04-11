# filename: anti_worm_chroma_pipeline.py
import argparse
import cv2
import numpy as np

def guided_filter_gray(I, r=6, eps=1e-3):
    I = I.astype(np.float32)
    k = (2*r+1, 2*r+1)
    mean_I  = cv2.boxFilter(I, -1, k, normalize=True)
    mean_II = cv2.boxFilter(I*I, -1, k, normalize=True)
    var_I   = mean_II - mean_I*mean_I
    a = var_I / (var_I + eps)
    b = (1 - a) * mean_I
    mean_a = cv2.boxFilter(a, -1, k, normalize=True)
    mean_b = cv2.boxFilter(b, -1, k, normalize=True)
    q = mean_a * I + mean_b
    return np.clip(q, 0.0, 1.0)

def anti_worm_filter(bgr,
                     y_denoise_h=4,          # 亮度弱去噪
                     chroma_blur_sigma=1.2,  # 色度柔和低通(防虫纹)
                     dark_clip=30,           # 极暗区阈值(0..255) —— 不做CLAHE
                     clahe_clip=1.3):        # 非极暗区轻度CLAHE(可设0关闭)
    """
    处理链：
      BGR -> YCrCb
      1) Y: fast NLM(弱)  + 引导滤波(轻)
      2) Cb/Cr: 高斯低通(σ≈1~1.6) 替代强NLM，避免虫纹
      3) 按掩膜在非极暗区做轻度CLAHE，极暗区不增强
      4) 合成返回
    """
    # --- 颜色空间 ---
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycc)

    # --- 1) 亮度弱去噪（避免蜡皮） ---
    Y_dn = cv2.fastNlMeansDenoising(Y, None, h=float(y_denoise_h),
                                    templateWindowSize=7, searchWindowSize=21)

    # 引导滤波（轻保边去颗粒）
    Y_sm = guided_filter_gray(Y_dn.astype(np.float32)/255.0, r=5, eps=1e-3)
    Y_sm = (Y_sm*255.0).astype(np.uint8)

    # --- 2) 色度柔和低通：高斯（避免 NLM 虫纹） ---
    # 轻度低通足以去掉彩点，同时不会形成油画状纹理
    ksize = 0  # 让 OpenCV 根据 sigma 计算合适核
    Cr_lp = cv2.GaussianBlur(Cr, (ksize, ksize), chroma_blur_sigma, borderType=cv2.BORDER_REPLICATE)
    Cb_lp = cv2.GaussianBlur(Cb, (ksize, ksize), chroma_blur_sigma, borderType=cv2.BORDER_REPLICATE)

    # --- 3) 非极暗区做轻度 CLAHE，极暗区不增强 ---
    if clahe_clip and clahe_clip > 0:
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8,8))
        mask_bright = (Y_sm > dark_clip).astype(np.uint8)
        Y_eq = Y_sm.copy()
        Y_eq[mask_bright == 1] = clahe.apply(Y_sm)[mask_bright == 1]
    else:
        Y_eq = Y_sm

    # --- 合成 ---
    out = cv2.cvtColor(cv2.merge([Y_eq, Cr_lp, Cb_lp]), cv2.COLOR_YCrCb2BGR)

    # （可选）为避免带状/量化痕迹，加入极轻微抖动（±1级别）
    # noise = np.random.randint(-1, 2, size=out.shape, dtype=np.int16)
    # out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return out

def main():
    ap = argparse.ArgumentParser(description="去彩噪防虫纹：Y弱去噪 + Cb/Cr柔和低通 + 避暗区CLAHE")
    ap.add_argument("image", help="输入图像路径")
    ap.add_argument("--out", default="filtered.png", help="输出路径")
    ap.add_argument("--y_h", type=float, default=4.0, help="亮度 NLM 强度")
    ap.add_argument("--chroma_sigma", type=float, default=1.2, help="色度高斯 σ")
    ap.add_argument("--dark_clip", type=int, default=30, help="极暗区阈值(0..255，禁用CLAHE)")
    ap.add_argument("--clahe_clip", type=float, default=1.3, help="非极暗区 CLAHE 强度(0 关闭)")
    args = ap.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{args.image}")

    out = anti_worm_filter(
        img,
        y_denoise_h=args.y_h,
        chroma_blur_sigma=args.chroma_sigma,
        dark_clip=args.dark_clip,
        clahe_clip=args.clahe_clip
    )
    cv2.imwrite(args.out, out)
    print(f"已保存：{args.out}")

if __name__ == "__main__":
    main()
