import cv2
import numpy as np

img = cv2.imread("../dataset/real/real_1.jpg", 0)

img = cv2.resize(img, (224, 224))

fft = np.fft.fft2(img)

fft_shift = np.fft.fftshift(fft)

magnitude = np.abs(fft_shift)

# Flatten
fft_features = magnitude.flatten()

print("Original FFT Features:", len(fft_features))

# Keep first 512 values
fft_features = fft_features[:512]

print("Compressed FFT Features:", len(fft_features))