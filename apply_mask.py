import cv2
import os
import glob
import numpy as np

def apply_mask_and_crop(input_folder, mask, output_folder):
    if mask is None:
        raise ValueError("Mask is None.")

    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    os.makedirs(output_folder, exist_ok=True)

    image_files = glob.glob(os.path.join(input_folder, "*.jpg")) + \
                  glob.glob(os.path.join(input_folder, "*.png")) + \
                  glob.glob(os.path.join(input_folder, "*.bmp"))

    if not image_files:
        print(f"No images found in {input_folder}")
        return

    print(f"Found {len(image_files)} images to process")

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No mask area found")
    
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))

    for img_path in image_files:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read image {img_path}")
            continue

        if img.shape[:2] != binary_mask.shape[:2]:
            img = cv2.resize(img, (binary_mask.shape[1], binary_mask.shape[0]))

        cropped_img = img[y:y+h, x:x+w]

        filename_wo_ext = os.path.splitext(os.path.basename(img_path))[0]
        output_path = os.path.join(output_folder, f"{filename_wo_ext}.png")
        cv2.imwrite(output_path, cropped_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"\n✅ Saved {len(image_files)} cropped RGB images to: {output_folder}")
