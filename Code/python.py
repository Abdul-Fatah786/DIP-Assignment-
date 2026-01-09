import cv2
import numpy as np
import os

# -------- PATHS --------
ORIGINAL_DIR = "../original_images"
LOW_QUALITY_DIR = "../low_quality_images"
ENHANCED_DIR = "../enhanced_images"

os.makedirs(LOW_QUALITY_DIR, exist_ok=True)
os.makedirs(ENHANCED_DIR, exist_ok=True)

# -------- FUNCTIONS --------

def make_low_light(image, factor=0.4):
    """Reduce brightness"""
    return np.clip(image * factor, 0, 255).astype(np.uint8)

def make_blurry(image, ksize=9):
    """Apply Gaussian Blur"""
    return cv2.GaussianBlur(image, (ksize, ksize), 0)

def histogram_equalization(gray):
    """Histogram Equalization"""
    return cv2.equalizeHist(gray)

def contrast_stretching(gray):
    """Contrast Stretching"""
    min_val = np.min(gray)
    max_val = np.max(gray)
    stretched = (gray - min_val) * (255 / (max_val - min_val))
    return np.clip(stretched, 0, 255).astype(np.uint8)

def sharpen_image(image):
    """Sharpen using Laplacian kernel"""
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(image, -1, kernel)

# -------- PROCESS IMAGES --------

for filename in os.listdir(ORIGINAL_DIR):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        path = os.path.join(ORIGINAL_DIR, filename)
        image = cv2.imread(path)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # ---- LOW QUALITY ----
        low_light = make_low_light(image)
        blurry = make_blurry(image)

        cv2.imwrite(f"{LOW_QUALITY_DIR}/lowlight_{filename}", low_light)
        cv2.imwrite(f"{LOW_QUALITY_DIR}/blurry_{filename}", blurry)

        # ---- ENHANCEMENT ----
        hist_eq = histogram_equalization(gray)
        contrast = contrast_stretching(gray)
        sharpened = sharpen_image(blurry)

        cv2.imwrite(f"{ENHANCED_DIR}/hist_eq_{filename}", hist_eq)
        cv2.imwrite(f"{ENHANCED_DIR}/contrast_{filename}", contrast)
        cv2.imwrite(f"{ENHANCED_DIR}/sharpened_{filename}", sharpened)

print("Processing completed successfully.")
