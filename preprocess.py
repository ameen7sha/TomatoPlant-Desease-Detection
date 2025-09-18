import os
import shutil
import random
from PIL import Image

INPUT_DIR = "t_images"
OUTPUT_DIR = "processed_dataset"

IMG_SIZE = (224, 224)
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)

for class_name in os.listdir(INPUT_DIR):
    class_path = os.path.join(INPUT_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(OUTPUT_DIR, split, class_name), exist_ok=True)

    images = [os.path.join(class_path, img) for img in os.listdir(class_path) if img.lower().endswith((".jpg", ".png", ".jpeg"))]
    random.shuffle(images)

    total_images = len(images)
    train_end = int(total_images * TRAIN_SPLIT)
    val_end = train_end + int(total_images * VAL_SPLIT)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    def save_images(image_list, split):
        for img_path in image_list:
            img = Image.open(img_path).convert("RGB")
            img = img.resize(IMG_SIZE)
            save_path = os.path.join(OUTPUT_DIR, split, class_name, os.path.basename(img_path))
            img.save(save_path)

    save_images(train_imgs, "train")
    save_images(val_imgs, "val")
    save_images(test_imgs, "test")

print(" Dataset preprocessing completed! Saved to 'processed_dataset'")