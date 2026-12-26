"""
app_ui.py
---------
Streamlit front-end for the DeepFake detector.

Features:
  - Single & Batch Image Detection tabs
  - 2D Spectral Heatmap + 1D Radial Frequency Profile chart
  - Detailed feature breakdown & probability gauge
  - Exportable prediction reports (TXT & CSV)
"""

import io
import sys
import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import predict_image, DEVICE

# ==========================================================
# PAGE CONFIG & STYLING
# ==========================================================

st.set_page_config(
    page_title="DeepFake AI Detection Studio",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: linear-gradient(180deg, #0d0f15 0%, #131620 100%);
    }
    section[data-testid="stSidebar"] {
        background-color: #11131c;
        border-right: 1px solid #252836;
    }
    h1, h2, h3 { letter-spacing: 0.4px; font-family: 'Inter', sans-serif; }
    .hero {
        padding: 1.8rem 2rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #181b28 0%, #202436 100%);
        border: 1px solid #2e3348;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .hero h1 { margin: 0 0 0.4rem 0; font-size: 2.1rem; color: #ffffff; }
    .hero p { margin: 0; color: #a2a7c0; font-size: 1rem; }
    .badge-row { display: flex; gap: 0.6rem; margin-top: 1rem; flex-wrap: wrap; }
    .badge {
        background: #24283b;
        color: #d1d5f0;
        border: 1px solid #363b57;
        border-radius: 999px;
        padding: 0.3rem 0.85rem;
        font-size: 0.82rem;
        font-weight: 500;
    }
    .result-card {
        border-radius: 14px;
        padding: 1.5rem;
        border: 1px solid #2f3348;
        margin-top: 0.5rem;
    }
    .result-real {
        background: linear-gradient(135deg, #0e2a1e, #133928);
        border-color: #1f6b47;
    }
    .result-fake {
        background: linear-gradient(135deg, #331418, #451a20);
        border-color: #8c2b38;
    }
    .history-item {
        padding: 0.5rem 0.7rem;
        border-radius: 8px;
        background: #181a26;
        border: 1px solid #282b3d;
        margin-bottom: 0.4rem;
        font-size: 0.85rem;
    }
    footer { visibility: hidden; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:
    st.markdown("## 🛡️ Architecture Info")
    st.markdown(
        f"""
- **Backbone:** ResNet50 (ImageNet weights)
- **Frequency Analysis:** 2D FFT + Radial Power Profile
- **Classifier:** Ensemble (RF + ExtraTrees + SVM)
- **Feature Pipeline:** StandardScaler + SelectKBest
- **Compute Device:** `{DEVICE}`
        """
    )
    st.markdown("---")
    st.markdown("## 🕒 Session History")

    if "history" not in st.session_state:
        st.session_state.history = []

    if st.session_state.history:
        for item in reversed(st.session_state.history[-8:]):
            icon = "🚨" if item["label"] == 1 else "✅"
            st.markdown(
                f"<div class='history-item'>{icon} <b>{item['name']}</b><br/>"
                f"{'FAKE' if item['label']==1 else 'REAL'} ({item['confidence']:.1f}%) · {item['time']}</div>",
                unsafe_allow_html=True,
            )
        if st.button("Clear history", type="secondary"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("No detections yet this session.")

# ==========================================================
# HERO HEADER
# ==========================================================

st.markdown(
    """
    <div class="hero">
        <h1>🛡️ DeepFake AI Detection Model</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_about = st.tabs(["🔍 Single Image Detection", "📁 Batch Processing", "ℹ️ Architecture & Method"])

# ==========================================================
# TAB 1: SINGLE IMAGE DETECTION
# ==========================================================

with tab_single:
    uploaded_file = st.file_uploader("Upload an image to inspect", type=["jpg", "jpeg", "png"], key="single_uploader")

    if uploaded_file:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns([1, 1.2])

        with col1:
            st.image(image, caption=f"Uploaded Image: {uploaded_file.name}", use_container_width=True)

        cache_key = f"{uploaded_file.name}-{uploaded_file.size}"

        if cache_key not in st.session_state:
            with st.spinner("Running CNN & FFT feature extraction..."):
                try:
                    label, confidence, magnitude, radial_profile, prob_dict = predict_image(image)
                    st.session_state[cache_key] = (label, confidence, magnitude, radial_profile, prob_dict)
                    st.session_state.history.append({
                        "name": uploaded_file.name,
                        "label": label,
                        "confidence": confidence,
                        "time": datetime.now().strftime("%H:%M:%S"),
                    })
                except Exception as e:
                    st.error(f"Error analyzing image: {e}")
                    st.stop()

        label, confidence, magnitude, radial_profile, prob_dict = st.session_state[cache_key]

        with col2:
            st.subheader("Detection Result")

            if label == 1:
                st.markdown(
                    f"""<div class="result-card result-fake">
                    <h2 style='color: #ff6b7a; margin-top:0;'>🚨 FAKE IMAGE DETECTED</h2>
                    <p style='font-size: 1.1rem; color: #e2e8f0;'>Confidence: <b>{confidence:.2f}%</b></p>
                    <p style='color: #cbd5e1; font-size: 0.95rem;'>DeepFake / AI-generated artifacts detected in visual and frequency domain features.</p>
                    </div>""",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""<div class="result-card result-real">
                    <h2 style='color: #4ade80; margin-top:0;'>✅ REAL IMAGE</h2>
                    <p style='font-size: 1.1rem; color: #e2e8f0;'>Confidence: <b>{confidence:.2f}%</b></p>
                    <p style='color: #cbd5e1; font-size: 0.95rem;'>Image displays authentic camera frequency distribution and natural spatial feature patterns.</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.markdown("#### Probability Breakdown")
            c_p1, c_p2 = st.columns(2)
            c_p1.metric("Real Probability", f"{prob_dict['real'] * 100:.1f}%")
            c_p2.metric("Fake Probability", f"{prob_dict['fake'] * 100:.1f}%")

            st.progress(int(confidence))

        st.markdown("---")

        # --------------------------------------------------
        # FREQUENCY DOMAIN ANALYSIS VISUALIZATIONS
        # --------------------------------------------------
        

        # --------------------------------------------------
        # REPORT DOWNLOAD
        # --------------------------------------------------
        report = f"""==================================================
DEEPFAKE DETECTION AUDIT REPORT
==================================================
File Name:      {uploaded_file.name}
Timestamp:      {datetime.now().isoformat(timespec='seconds')}
Final Label:    {"FAKE" if label == 1 else "REAL"}
Confidence:     {confidence:.2f}%
Real Prob:      {prob_dict['real'] * 100:.2f}%
Fake Prob:      {prob_dict['fake'] * 100:.2f}%

Model Architecture:
  - Visual Backbone: ResNet50 (2048-dim)
  - Frequency Spectrum: 2D FFT Radial Profile & Spectral Moments (512-dim)
  - Feature Selection: SelectKBest (ANOVA F-Score)
  - Classifier Ensemble: Random Forest + Extra Trees + SVM (Soft Voting)
==================================================
"""
        st.download_button(
            "⬇️ Download Inspection Report (.txt)",
            data=report,
            file_name=f"DeepFake_Report_{uploaded_file.name}.txt",
            mime="text/plain",
        )

    else:
        st.info("Upload an image above to run deepfake detection analysis.")

# ==========================================================
# TAB 2: BATCH PROCESSING
# ==========================================================

with tab_batch:
    st.subheader("📁 Batch Image Analysis")
    st.markdown("Upload multiple images to run automated batch deepfake screening.")

    batch_files = st.file_uploader(
        "Upload multiple images", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="batch_uploader"
    )

    if batch_files:
        if st.button("🚀 Process Batch", type="primary"):
            results = []
            progress_bar = st.progress(0)
            status_text = st.empty()

            for idx, file in enumerate(batch_files):
                status_text.text(f"Analyzing image {idx + 1}/{len(batch_files)}: {file.name}...")
                try:
                    img = Image.open(file)
                    lbl, conf, _, _, probs = predict_image(img)
                    results.append({
                        "Filename": file.name,
                        "Prediction": "FAKE 🚨" if lbl == 1 else "REAL ✅",
                        "Confidence (%)": round(conf, 2),
                        "Real Prob (%)": round(probs["real"] * 100, 2),
                        "Fake Prob (%)": round(probs["fake"] * 100, 2),
                    })
                except Exception as ex:
                    results.append({
                        "Filename": file.name,
                        "Prediction": "ERROR",
                        "Confidence (%)": 0.0,
                        "Real Prob (%)": 0.0,
                        "Fake Prob (%)": 0.0,
                    })

                progress_bar.progress((idx + 1) / len(batch_files))

            status_text.text(f"Batch processing completed for {len(batch_files)} images!")

            df_results = pd.DataFrame(results)

            st.markdown("### Batch Results Summary")
            st.dataframe(df_results, use_container_width=True)

            # CSV Download
            csv_buffer = df_results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download CSV Results",
                data=csv_buffer,
                file_name=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )

# ==========================================================
# TAB 3: ARCHITECTURE & METHOD
# ==========================================================

with tab_about:
    st.markdown(
        """
### 🔬 How the Hybrid Detection Pipeline Works

1. **Deep Visual Feature Extraction (ResNet50)**:
   - Images are normalized and passed through a pretrained ResNet50 convolutional neural network.
   - Extracts a **2,048-dimensional high-level visual embedding** capturing semantics, lighting, facial geometry, and structural consistency.

2. **2D Fast Fourier Transform (FFT) & Radial Profile Analysis**:
   - DeepFake generators (GANs, Diffusion models, FaceSwap) introduce subtle high-frequency grid artifacts and upsampling noise that are invisible to the human eye.
   - Converts the image to grayscale and computes a 2D shifted FFT.
   - Computes **Radial Power Profiles (Azimuthal Average)**, downsampled 2D spatial frequency grids, quadrant energy sub-bands, and spectral moments (centroid, spread, entropy, high-frequency energy ratio).

3. **Feature Selection & Normalization**:
   - Concatenates visual and spectral vectors (2,560 features).
   - Applies `StandardScaler` to align numeric feature distributions.
   - Applies `SelectKBest` with ANOVA F-classification to filter out non-informative noise and isolate top discriminative features.

4. **Ensemble Soft-Voting Classifier**:
   - Combines **Random Forest**, **Extra Trees**, and **Support Vector Classifier (SVM with RBF kernel)** into a soft-voting ensemble.
   - Outputs final class probabilities (Real vs Fake) and prediction confidence.
        """
    )
