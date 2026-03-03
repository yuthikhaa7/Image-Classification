**Project Overview:**
This project implements an end-to-end image classification system that distinguishes between cats and dogs using a Convolutional Neural Network (CNN) built with TensorFlow and Keras.

The objective is to design, train, evaluate, and deploy a deep learning model capable of performing binary image tagging on unseen images. The system follows a complete machine learning workflow including data preprocessing, augmentation, training, evaluation, and inference.


**Features:**
    1.Structured dataset preprocessing (train/validation split)
    2.Data augmentation (rotation, flipping, zoom)
    3.Custom CNN architecture
    4.Model training using TensorFlow Keras API
    5.External image prediction with confidence score
    6.Visualization of classification results


**Dataset:**

This project uses the **Dogs vs Cats** dataset from Kaggle.

Due to GitHub size limitations, the dataset is not included in this repository.

### Download Instructions

1. Install KaggleHub:

```bash
pip install kagglehub
```

2. Download the dataset using Python:

import kagglehub

path = kagglehub.dataset_download("sarimr/dogs-vs-cats-dataset")
print("Dataset downloaded at:", path)

3. Run the dataset preparation script
