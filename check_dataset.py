import os

base_dir = "processed_dataset"

for split in ["train", "val", "test"]:
    print(f"\n--- {split.upper()} ---")
    split_dir = os.path.join(base_dir, split)
    for cls in os.listdir(split_dir):
        cls_dir = os.path.join(split_dir, cls)
        count = len(os.listdir(cls_dir))
        print(f"{cls}: {count} images")