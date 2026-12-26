import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read Real Image
real_img = cv2.imread("../processed_images/real/real_1.jpg", 0)

# Read Fake Image
fake_img = cv2.imread("../dataset/fake/fake_1.jpg", 0)

# Check if images loaded correctly
if real_img is None:
    print("Real image not found!")
    exit()

if fake_img is None:
    print("Fake image not found!")
    exit()

# FFT of Real Image
f1 = np.fft.fft2(real_img)
fshift1 = np.fft.fftshift(f1)
mag1 = 20 * np.log(np.abs(fshift1) + 1)

# FFT of Fake Image
f2 = np.fft.fft2(fake_img)
fshift2 = np.fft.fftshift(f2)
mag2 = 20 * np.log(np.abs(fshift2) + 1)

# Display FFT Images
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(mag1, cmap="gray")
plt.title("Real Image FFT")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mag2, cmap="gray")
plt.title("Fake Image FFT")
plt.axis("off")

plt.tight_layout()
plt.show()