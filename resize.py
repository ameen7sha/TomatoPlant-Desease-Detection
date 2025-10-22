import os
from PIL import Image

input_folder = "new test images"
output_folder = "new_test_images_resized"
os.makedirs(output_folder, exist_ok=True)

target_size = (224, 224)

for img_name in os.listdir(input_folder):
    if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    img_path = os.path.join(input_folder, img_name)
    try:
        img = Image.open(img_path).convert("RGB")
        img = img.resize(target_size)
        
        save_path = os.path.join(output_folder, img_name)
        img.save(save_path)

        print(f"Resized: {img_name}")

    except Exception as e:
        print(f"Error resizing {img_name}: {e}")

print("\n All images resized and saved to:", output_folder)
