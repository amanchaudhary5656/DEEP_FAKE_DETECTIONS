import cv2

img = cv2.imread("../processed_images/real/real_1.jpg")

if img is None:
    print("Image not found!")
else:
    print("Image Shape:", img.shape)
    print("Height:", img.shape[0])
    print("Width:", img.shape[1])
    print("Channels:", img.shape[2])