import os
import shutil
import random

# 👉 CHANGE THIS to the path printed by kagglehub
SOURCE_DIR = r"C:\Users\YUTHIKHAA\.cache\kagglehub\datasets\sarimr\dogs-vs-cats-dataset\versions\1\Dogs Vs Cats\train\train"


DEST_DIR = "dataset"
TRAIN_RATIO = 0.8

# Collect all image files
all_files = os.listdir(SOURCE_DIR)

cat_images = [f for f in all_files if f.startswith("cat")]
dog_images = [f for f in all_files if f.startswith("dog")]

random.shuffle(cat_images)
random.shuffle(dog_images)

def split_and_copy(images, label):
    split_index = int(len(images) * TRAIN_RATIO)

    train_images = images[:split_index]
    val_images = images[split_index:]

    for img in train_images:
        shutil.copy(
            os.path.join(SOURCE_DIR, img),
            os.path.join(DEST_DIR, "train", label, img)
        )

    for img in val_images:
        shutil.copy(
            os.path.join(SOURCE_DIR, img),
            os.path.join(DEST_DIR, "validation", label, img)
        )

# Copy files
split_and_copy(cat_images, "cat")
split_and_copy(dog_images, "dog")

print("Dataset split and copied successfully.")


