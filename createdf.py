import os

base_dir = "dataset"

folders = [
    "train/cat",
    "train/dog",
    "validation/cat",
    "validation/dog"
]

for folder in folders:
    path = os.path.join(base_dir, folder)
    os.makedirs(path, exist_ok=True)

print("Folder structure created successfully.")
