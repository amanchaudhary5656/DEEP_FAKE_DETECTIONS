"""
predict.py
----------
Quick command-line test: run a single image through the trained
pipeline and print prediction, confidence, and class probabilities.

Usage:
    python predict.py path/to/image.jpg
"""

import sys
import os
from PIL import Image

# Ensure UTF-8 output encoding for Windows CLI
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import predict_image

DEFAULT_IMAGE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dataset", "fake", "fake_5.jpg",
)


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE
    if not os.path.exists(image_path):
        print(f"Error: Image not found at '{image_path}'")
        return

    try:
        image = Image.open(image_path)
        label, confidence, magnitude, radial_profile, prob_dict = predict_image(image)
    except Exception as e:
        print(f"Prediction failed: {e}")
        return

    result = "FAKE IMAGE [FAKE]" if label == 1 else "REAL IMAGE [REAL]"
    print(f"\n==========================================")
    print(f" Image:      {os.path.basename(image_path)}")
    print(f" Result:     {result}")
    print(f" Confidence: {confidence:.2f}%")
    print(f" Real Prob:  {prob_dict['real'] * 100:.2f}%")
    print(f" Fake Prob:  {prob_dict['fake'] * 100:.2f}%")
    print(f"==========================================\n")


if __name__ == "__main__":
    main()
