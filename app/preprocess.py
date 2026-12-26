import cv2
import os

input_folder = "../dataset/real"
output_folder = "../processed_images/real"

os.makedirs(output_folder, exist_ok=True)

for image_name in os.listdir(input_folder):

    image_path = os.path.join(input_folder, image_name)

    img = cv2.imread(image_path)

    if img is None:
        continue

    resized_img = cv2.resize(img, (224, 224))

    save_path = os.path.join(output_folder, image_name)

    cv2.imwrite(save_path, resized_img)

print("All images processed successfully!")