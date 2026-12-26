import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("../processed_images/real/real_1.jpg", 0)

f = np.fft.fft2(img)

fshift = np.fft.fftshift(f)

magnitude = 20 * np.log(np.abs(fshift) + 1)

plt.imshow(magnitude, cmap="gray")

plt.title("FFT Spectrum")

plt.axis("off")

plt.show()