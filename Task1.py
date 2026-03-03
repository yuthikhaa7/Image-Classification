import kagglehub

# Download latest version
path = kagglehub.dataset_download("sarimr/dogs-vs-cats-dataset")

print("Path to dataset files:", path)