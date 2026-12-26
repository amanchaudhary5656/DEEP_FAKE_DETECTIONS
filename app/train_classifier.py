"""
train_classifier.py
--------------------
Trains an ensemble model (RandomForest + ExtraTrees + SVM) with
StandardScaler, VarianceThreshold, and SelectKBest feature selection
on the fused feature CSV.

Saves:
  - deepfake_model.pkl (VotingClassifier ensemble)
  - feature_scaler.pkl (StandardScaler)
  - feature_selector.pkl (SelectKBest top features)
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from paths import DATASET_CSV, MODEL_PATH, SCALER_PATH, SELECTOR_PATH
from utils import clear_cached_models


def build_ensemble_model():
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        max_features="sqrt",
        random_state=42,
    )
    et = ExtraTreesClassifier(
        n_estimators=100,
        max_depth=10,
        max_features="sqrt",
        random_state=42,
    )
    svm = SVC(
        kernel="rbf",
        C=1.5,
        gamma="scale",
        probability=True,
        random_state=42,
    )

    ensemble = VotingClassifier(
        estimators=[
            ("rf", rf),
            ("et", et),
            ("svm", svm),
        ],
        voting="soft",
    )
    return ensemble


def main():
    if not os.path.exists(DATASET_CSV):
        print(f"Dataset not found at {DATASET_CSV}. Run dataset_builder.py first.")
        return

    df = pd.read_csv(DATASET_CSV)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    print(f"Loaded {len(df)} samples, {X.shape[1]} raw features each.")

    # 1. Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Variance Threshold & Feature Selection
    vt = VarianceThreshold(threshold=1e-4)
    X_vt = vt.fit_transform(X_scaled)

    k_features = min(512, X_vt.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k_features)
    X_selected = selector.fit_transform(X_vt, y)

    # Pipeline composite selector object for inference convenience
    composite_selector = Pipeline([("vt", vt), ("kbest", selector)])

    print(f"Selected top {k_features} most discriminative features.")

    # 3. Cross-Validation
    n_splits = min(5, np.min(np.bincount(y.astype(int))))
    n_splits = max(n_splits, 2)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    model = build_ensemble_model()

    print(f"\nRunning {n_splits}-fold stratified cross-validation on Ensemble Classifier...")
    y_pred_cv = cross_val_predict(model, X_selected, y, cv=cv)
    y_proba_cv = cross_val_predict(model, X_selected, y, cv=cv, method="predict_proba")[:, 1]

    cv_accuracy = accuracy_score(y, y_pred_cv)
    cv_auc = roc_auc_score(y, y_proba_cv)
    print(f"\n==========================================")
    print(f" Cross-Validated Accuracy: {cv_accuracy * 100:.2f}%")
    print(f" Cross-Validated ROC-AUC:  {cv_auc:.4f}")
    print(f"==========================================\n")
    print("Classification Report:\n")
    print(classification_report(y, y_pred_cv, target_names=["Real", "Fake"]))

    # 4. Final Fit on All Data
    print("Fitting final Ensemble Classifier on all samples...")
    model.fit(X_selected, y)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(composite_selector, SELECTOR_PATH)

    clear_cached_models()

    print(f"\nSaved model to:    {MODEL_PATH}")
    print(f"Saved scaler to:   {SCALER_PATH}")
    print(f"Saved selector to: {SELECTOR_PATH}")


if __name__ == "__main__":
    main()
