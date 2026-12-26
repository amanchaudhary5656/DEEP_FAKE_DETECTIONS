import torch
from torchvision import models, transforms
from PIL import Image

# Load ResNet50
model = models.resnet50(weights='DEFAULT')

# Last classification layer remove
model = torch.nn.Sequential(*list(model.children())[:-1])

model.eval()

# Image Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Load Image
image = Image.open("../dataset/real/real_1.jpg")

# Apply Transform
image = transform(image)

# Add Batch Dimension
image = image.unsqueeze(0)

# Extract Features
with torch.no_grad():
    features = model(image)

print("Feature Shape:", features.shape)