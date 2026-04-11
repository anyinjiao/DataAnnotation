import cv2
import numpy as np
import os
from glob import glob


def gamma_correction(img, gamma=1.8):
    """
    Apply gamma correction.
    Gamma < 1 makes the image brighter.
    Gamma > 1 makes the image darker.
    For night scenes, using 1.6–2.0 helps brighten dark regions.
    """
    img_norm = img / 255.0
    corrected = np.power(img_norm, 1.0 / gamma)
    return np.uint8(np.clip(corrected * 255, 0, 255))


def clahe_in_lab(img, clip_limit=1.5, tile_grid=(8, 8)):
    """
    Apply CLAHE on the L channel in LAB color space.
    This enhances local contrast without over-amplifying noise.
    Very effective for night driving images.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    L2 = clahe.apply(L)

    lab2 = cv2.merge((L2, A, B))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def tone_mapping_reinhard(img):
    """
    Reinhard tone mapping.
    Helps prevent bright lights (car headlights, street lamps) from blowing out.
    Makes highlights more natural.
    """
    x = img.astype(np.float32) / 255.0
    mapped = x / (x + 1.0)
    return np.uint8(mapped * 255)


def enhance_night_drive(img):
    """
    Main enhancement pipeline tailored for night driving scenes:
    1. Gamma correction → brighten dark areas
    2. CLAHE → enhance local contrast
    3. Tone mapping → suppress overexposed lights
    """
    img1 = gamma_correction(img, gamma=1.2)
    #img2 = clahe_in_lab(img1, clip_limit=1.5, tile_grid=(8, 8))
    img3 = tone_mapping_reinhard(img1)
    return img3


def batch_process(input_folder, output_folder):
    """
    Batch process all images in a folder.
    Supported formats: jpg, jpeg, png, bmp
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    files = []
    for e in exts:
        files.extend(glob(os.path.join(input_folder, e)))

    print(f"Found {len(files)} images.")

    for idx, path in enumerate(files):
        img = cv2.imread(path)
        if img is None:
            print(f"Skipping invalid file: {path}")
            continue

        print(f"[{idx+1}/{len(files)}] Processing: {os.path.basename(path)}")
        enhanced = enhance_night_drive(img)

        out_path = os.path.join(output_folder, os.path.basename(path))
        cv2.imwrite(out_path, enhanced)

    print("Batch processing completed.")


def main():
    input_folder = "input_images"     # Put all night images here
    output_folder = "output_images"   # Results will be saved here

    batch_process(input_folder, output_folder)


if __name__ == "__main__":
    main()
