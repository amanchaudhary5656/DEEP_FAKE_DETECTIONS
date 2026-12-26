import cv2
import numpy as np

img = cv2.imread("../dataset/real/real_1.jpg", 0)

img = cv2.resize(img, (224, 224))

fft = np.fft.fft2(img)

fft_shift = np.fft.fftshift(fft)

magnitude = np.abs(fft_shift)

print("FFT Shape:", magnitude.shape)

print("\nSample FFT Values:")

print(magnitude[:5, :5])