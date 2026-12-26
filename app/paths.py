"""
paths.py
--------
Just the shared file paths, with zero heavy dependencies (no torch,
no cv2). This lets lightweight scripts (like train_classifier.py)
import path constants without pulling in the whole CNN stack.
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "deepfake_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "feature_scaler.pkl")
SELECTOR_PATH = os.path.join(BASE_DIR, "models", "feature_selector.pkl")
DATASET_CSV = os.path.join(BASE_DIR, "outputs", "fused_dataset.csv")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
