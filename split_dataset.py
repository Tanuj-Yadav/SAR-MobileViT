import os
import shutil
import random

SOURCE_DIR = 'MSTAR'
TRAIN_DIR = 'MSTAR_Train'
TEST_DIR = 'MSTAR_Test'
SPLIT_RATIO = 0.8  # 80% train, 20% test

# Create directories if not exist
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

for class_name in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    split_idx = int(len(images) * SPLIT_RATIO)
    train_images = images[:split_idx]
    test_images = images[split_idx:]

    # Create subfolders
    os.makedirs(os.path.join(TRAIN_DIR, class_name), exist_ok=True)
    os.makedirs(os.path.join(TEST_DIR, class_name), exist_ok=True)

    # Copy files
    for img in train_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(TRAIN_DIR, class_name, img)
        )

    for img in test_images:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(TEST_DIR, class_name, img)
        )

print("Dataset split completed.")
