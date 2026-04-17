import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops, label as sk_label


# Preprocessing

def preprocess_image(img_bgr: np.ndarray):

    # Resize resolution
    h, w = img_bgr.shape[:2]
    scale = min(800 / max(h, w), 1.0)
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    denoised = cv2.bilateralFilter(img_bgr, d=9, sigmaColor=75, sigmaSpace=75)

    # CLAHE on L channel
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    return enhanced, gray, denoised


# Leaf Segmentation

def segment_leaf(img_bgr: np.ndarray):

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Green hue range
    lower1 = np.array([25,  30,  30])
    upper1 = np.array([100, 255, 255])
    mask_green = cv2.inRange(hsv, lower1, upper1)

    # Capture darker or brownish areas that are still part of the leaf
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    _, a_chan, _ = cv2.split(lab)

    mask_lab = cv2.inRange(a_chan, 100, 145)

    mask = cv2.bitwise_or(mask_green, mask_lab)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)

    # Keep only the largest connected component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.uint8(labels == largest) * 255

    # Overlay
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    overlay = img_rgb.copy()
    green_tint = np.zeros_like(img_rgb)
    green_tint[:, :] = [50, 200, 80]
    alpha_mask = (mask > 0).astype(np.float32)[:, :, None] * 0.35
    overlay = (overlay * (1 - alpha_mask) + green_tint * alpha_mask).astype(np.uint8)

    return mask, overlay


# Disease Spot Segmentation

def segment_disease_spots(img_bgr: np.ndarray, leaf_mask: np.ndarray):

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Brown/rust lesions
    mask_brown = cv2.inRange(hsv, np.array([5,  60, 40]),  np.array([30, 255, 200]))
    # Yellow chlorosis
    mask_yellow = cv2.inRange(hsv, np.array([20, 40, 150]), np.array([35, 180, 255]))
    # Dark necrotic
    mask_dark = cv2.inRange(hsv, np.array([0,  0,  0]),    np.array([180, 60, 60]))
    # White/gray powdery mildew
    mask_white = cv2.inRange(hsv, np.array([0,  0,  200]), np.array([180, 40, 255]))

    combined = cv2.bitwise_or(mask_brown,  mask_yellow)
    combined = cv2.bitwise_or(combined,    mask_dark)
    combined = cv2.bitwise_or(combined,    mask_white)

    # Restrict to within the leaf
    if leaf_mask is not None and np.any(leaf_mask > 0):
        combined = cv2.bitwise_and(combined, leaf_mask)

    # Clean up
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_med   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    spot_mask = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k_small, iterations=2)
    spot_mask = cv2.morphologyEx(spot_mask, cv2.MORPH_CLOSE, k_med, iterations=2)

    # Overlay
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    overlay = img_rgb.copy()
    red_tint = np.zeros_like(img_rgb)
    red_tint[:, :] = [230, 50, 50]
    alpha_mask = (spot_mask > 0).astype(np.float32)[:, :, None] * 0.55
    overlay = (overlay * (1 - alpha_mask) + red_tint * alpha_mask).astype(np.uint8)

    return spot_mask, overlay


# Feature Extraction

def extract_features(img_bgr: np.ndarray, leaf_mask: np.ndarray, spot_mask: np.ndarray) -> dict:
    features = {}

    # Color features
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    for img_arr, prefix, chans in [
        (hsv, "hsv", ["h", "s", "v"]),
        (lab, "lab", ["l", "a", "b"]),
    ]:
        for i, ch in enumerate(chans):
            chan = img_arr[:, :, i].astype(np.float32)
            if leaf_mask is not None and np.any(leaf_mask > 0):
                px = chan[leaf_mask > 0]
            else:
                px = chan.ravel()
            features[f"{prefix}_{ch}_mean"] = float(np.mean(px)) / 255.0
            features[f"{prefix}_{ch}_std"]  = float(np.std(px))  / 255.0

    # Texture
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_small = cv2.resize(gray, (256, 256))
    glcm = graycomatrix(gray_small, distances=[1, 3], angles=[0, np.pi/4, np.pi/2],
                         levels=256, symmetric=True, normed=True)
    for prop in ["contrast", "correlation", "energy", "homogeneity"]:
        features[f"glcm_{prop}"] = float(graycoprops(glcm, prop).mean())

    # Morphological and/or spot features
    leaf_area  = float(np.sum(leaf_mask > 0)) if leaf_mask is not None else float(img_bgr.shape[0] * img_bgr.shape[1])
    spot_area  = float(np.sum(spot_mask > 0)) if spot_mask is not None else 0.0

    features["infected_area_pct"] = (spot_area / max(leaf_area, 1)) * 100.0
    features["spot_density"]      = min(spot_area / max(leaf_area, 1), 1.0)

    # Count spots and average circularity
    labeled = sk_label(spot_mask > 0)
    regions = regionprops(labeled)
    features["spot_count"]  = float(len(regions))
    if regions:
        circs = []
        for r in regions:
            if r.area > 20:
                circ = (4 * np.pi * r.area) / (r.perimeter ** 2 + 1e-6)
                circs.append(circ)
        features["avg_circularity"] = float(np.mean(circs)) if circs else 0.0
    else:
        features["avg_circularity"] = 0.0

    return features
