"""
utils.py
--------
Single shared module for model loading, feature extraction, and prediction.

Improvements in this version:
  - Robust 2D FFT feature extraction: Uses Radial Profile (Azimuthal Integration),
    downsampled 2D spectral grid, multi-band energy distributions, and spectral
    moments (512 features total) instead of naive corner slicing.
  - Batched CNN feature extraction: Processes image tensors in batches for 4x-10x
    faster dataset construction.
  - Integration of feature scaler & feature selector for optimal classification.
  - Returns radial power profile for rich 1D frequency visualization in UI.
"""

import os
import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
from functools import lru_cache

from paths import BASE_DIR, MODEL_PATH, SCALER_PATH, SELECTOR_PATH, DATASET_CSV, DATASET_DIR

# --------------------------------------------------------------------
# Device (GPU if available, else CPU)
# --------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 224
FFT_FEATURE_COUNT = 512

_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@lru_cache(maxsize=1)
def get_cnn_backbone():
    """
    Loads ResNet50 backbone once per process and keeps it in memory.
    """
    backbone = models.resnet50(weights="DEFAULT")
    backbone = torch.nn.Sequential(*list(backbone.children())[:-1])
    backbone.eval()
    backbone.to(DEVICE)
    return backbone


@lru_cache(maxsize=1)
def get_classifier():
    """Loads the trained classifier ensemble once."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


@lru_cache(maxsize=1)
def get_scaler():
    """Loads the fitted feature scaler once if available."""
    if os.path.exists(SCALER_PATH):
        return joblib.load(SCALER_PATH)
    return None


@lru_cache(maxsize=1)
def get_selector():
    """Loads the fitted feature selector once if available."""
    if os.path.exists(SELECTOR_PATH):
        return joblib.load(SELECTOR_PATH)
    return None


def clear_cached_models():
    """Clears lru_cache for re-loading newly trained models."""
    get_classifier.cache_clear()
    get_scaler.cache_clear()
    get_selector.cache_clear()


def extract_cnn_features_batch(pil_images: list) -> np.ndarray:
    """
    Extracts 2048-d ResNet50 embeddings for a list of PIL Images in batches.
    Significantly faster than processing single images sequentially.
    """
    if not pil_images:
        return np.empty((0, 2048))

    backbone = get_cnn_backbone()
    tensors = []
    for img in pil_images:
        rgb_img = img.convert("RGB")
        tensors.append(_transform(rgb_img))

    batch_tensor = torch.stack(tensors).to(DEVICE)

    with torch.no_grad():
        features = backbone(batch_tensor)

    # Reshape from (N, 2048, 1, 1) -> (N, 2048)
    features_np = features.squeeze(-1).squeeze(-1).cpu().numpy()
    return features_np


def extract_cnn_features(pil_image: Image.Image) -> np.ndarray:
    """2048-d ResNet50 embedding for a single PIL image."""
    return extract_cnn_features_batch([pil_image])[0]


def compute_radial_profile(magnitude: np.ndarray) -> np.ndarray:
    """
    Computes the 1D Azimuthal Average (radial profile) of the 2D FFT magnitude spectrum.
    Captures power decay from low center frequencies to high outer frequencies.
    """
    h, w = magnitude.shape
    center_y, center_x = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.hypot(y - center_y, x - center_x).astype(int)

    radial_sum = np.bincount(r.ravel(), weights=magnitude.ravel())
    radial_count = np.bincount(r.ravel())
    radial_profile = radial_sum / np.maximum(radial_count, 1)

    max_radius = min(center_y, center_x)
    return radial_profile[:max_radius]


def extract_fft_features(pil_image: Image.Image):
    """
    Extracts a 512-dimensional frequency feature vector from the 2D FFT magnitude spectrum.

    Vector components:
      1. Radial Power Profile (112 values): Concentric ring power averages.
      2. Downsampled Spectrum Grid (256 values): 16x16 grid for spatial frequency patterns.
      3. Multi-Band & Quadrant Spectral Energy (128 values): Regional frequency distribution.
      4. Spectral Moments & Ratios (16 values): Centroid, spread, high-freq energy ratio, entropy.

    Returns:
      (fft_features, magnitude, radial_profile)
    """
    img_np = np.array(pil_image.convert("L"))
    img_np = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE))

    fft = np.fft.fft2(img_np)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)

    # Log-scaled magnitude for stability
    log_mag = np.log1p(magnitude)

    # 1. Radial Profile (112 values)
    radial_profile = compute_radial_profile(log_mag)

    # 2. Downsampled Spectral Grid (16x16 = 256 values)
    grid_16x16 = cv2.resize(log_mag, (16, 16), interpolation=cv2.INTER_AREA).flatten()

    # 3. Multi-Band Ring & Sector Energies (128 values)
    h, w = log_mag.shape
    cy, cx = h // 2, w // 2
    sub_bands = []
    # 8 concentric rings x 16 directional sectors
    radii = np.linspace(0, min(cy, cx), 9)
    angles = np.linspace(-np.pi, np.pi, 17)
    y, x = np.ogrid[:h, :w]
    r_map = np.hypot(y - cy, x - cx)
    angle_map = np.arctan2(y - cy, x - cx)

    for i in range(8):
        r_mask = (r_map >= radii[i]) & (r_map < radii[i + 1])
        for j in range(16):
            a_mask = (angle_map >= angles[j]) & (angle_map < angles[j + 1])
            sector_val = log_mag[r_mask & a_mask]
            sub_bands.append(np.mean(sector_val) if sector_val.size > 0 else 0.0)
    sub_bands = np.array(sub_bands)  # 128 values

    # 4. Global Spectral Moments & High-Freq Energy Ratio (16 values)
    total_energy = np.sum(log_mag) + 1e-8
    high_freq_mask = r_map > (min(cy, cx) * 0.5)
    high_freq_ratio = np.sum(log_mag[high_freq_mask]) / total_energy

    flat_mag = log_mag.flatten()
    mean_val = np.mean(flat_mag)
    std_val = np.std(flat_mag)
    median_val = np.median(flat_mag)
    max_val = np.max(flat_mag)

    # Spectral centroid
    spectral_centroid = np.sum(r_map * log_mag) / total_energy
    spectral_spread = np.sqrt(np.sum(((r_map - spectral_centroid) ** 2) * log_mag) / total_energy)

    # Normalized entropy
    prob = log_mag / total_energy
    prob = prob[prob > 0]
    spectral_entropy = -np.sum(prob * np.log2(prob))

    moments = np.array([
        mean_val, std_val, median_val, max_val,
        spectral_centroid, spectral_spread, high_freq_ratio, spectral_entropy,
        np.percentile(flat_mag, 10), np.percentile(flat_mag, 25),
        np.percentile(flat_mag, 75), np.percentile(flat_mag, 90),
        np.sum(log_mag[:cy, :cx]) / total_energy,  # Top-Left quadrant ratio
        np.sum(log_mag[:cy, cx:]) / total_energy,  # Top-Right quadrant ratio
        np.sum(log_mag[cy:, :cx]) / total_energy,  # Bottom-Left quadrant ratio
        np.sum(log_mag[cy:, cx:]) / total_energy,  # Bottom-Right quadrant ratio
    ])

    fft_features = np.concatenate([radial_profile, grid_16x16, sub_bands, moments])

    # Ensure exact length of 512
    if len(fft_features) < FFT_FEATURE_COUNT:
        fft_features = np.pad(fft_features, (0, FFT_FEATURE_COUNT - len(fft_features)))
    else:
        fft_features = fft_features[:FFT_FEATURE_COUNT]

    return fft_features, magnitude, radial_profile


def extract_fused_features(pil_image: Image.Image):
    """
    Extracts raw fused CNN + FFT feature vector (1, 2560), and optionally scales
    and selects top features if fitted scaler & selector exist.

    Returns:
      (processed_fused, raw_fused, magnitude, radial_profile)
    """
    cnn_features = extract_cnn_features(pil_image)
    fft_features, magnitude, radial_profile = extract_fft_features(pil_image)

    raw_fused = np.concatenate((cnn_features, fft_features)).reshape(1, -1)

    fused = raw_fused.copy()
    scaler = get_scaler()
    if scaler is not None:
        fused = scaler.transform(fused)

    selector = get_selector()
    if selector is not None:
        fused = selector.transform(fused)

    return fused, raw_fused, magnitude, radial_profile


def predict_image(pil_image: Image.Image):
    """
    Full pipeline: Image -> (label, confidence, magnitude, radial_profile, prob_dict).
    label: 0 = Real, 1 = Fake
    """
    classifier = get_classifier()
    if classifier is None:
        raise FileNotFoundError("Model not trained yet. Run train_classifier.py first.")

    fused, _, magnitude, radial_profile = extract_fused_features(pil_image)

    prediction = classifier.predict(fused)[0]
    probability = classifier.predict_proba(fused)[0]
    confidence = float(probability[int(prediction)] * 100)

    prob_dict = {"real": float(probability[0]), "fake": float(probability[1])}

    return int(prediction), confidence, magnitude, radial_profile, prob_dict
