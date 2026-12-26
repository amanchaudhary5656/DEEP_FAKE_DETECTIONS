from torchvision import models

model = models.resnet50(weights='DEFAULT')

print("ResNet50 Loaded Successfully")