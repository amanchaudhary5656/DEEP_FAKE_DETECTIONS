import cv2
import numpy as np
import torch

from torchvision import models
from torchvision import transforms
from PIL import Image

# -------------------------
# CNN FEATURE EXTRACTION
# -------------------------

model = models.resnet50(weights='DEFAULT')

model = torch.nn.Sequential(
    *list(model.children())[:-1]
)

model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

image = Image.open("../dataset/real/real_1.jpg")

image = transform(image)

image = image.unsqueeze(0)

with torch.no_grad():
    cnn_features = model(image)

cnn_features = cnn_features.flatten()

print("CNN Features:", cnn_features.shape)

# -------------------------
# FFT FEATURE EXTRACTION
# -------------------------

img = cv2.imread("../dataset/real/real_1.jpg",0)

img = cv2.resize(img,(224,224))

fft = np.fft.fft2(img)

fft_shift = np.fft.fftshift(fft)

magnitude = np.abs(fft_shift)

fft_features = magnitude.flatten()

fft_features = fft_features[:512]

fft_features = torch.tensor(
    fft_features,
    dtype=torch.float32
)

print("FFT Features:", fft_features.shape)

# -------------------------
# FEATURE FUSION
# -------------------------

fused_features = torch.cat(
    (cnn_features, fft_features),
    dim=0
)

print("Fused Features:", fused_features.shape)