"""
from PIL import Image
import matplotlib.pyplot as plt

img = Image.open("dataset/train/dog/dog.0.jpg")
plt.imshow(img)
plt.axis("off")


import os

print(os.getcwd())  # shows current working directory

print(os.listdir("dataset/train/dog")[:10])  # show first 10 files
"""
import os

print(os.listdir(r"C:\Users\YUTHIKHAA\.cache\kagglehub\datasets\sarimr\dogs-vs-cats-dataset\versions\1\Dogs Vs Cats\train\train"
))
