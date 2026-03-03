import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, accuracy_score

# Load trained model
model = load_model("dogs_vs_cats_cnn.h5")

# Validation data generator (NO shuffle!)
datagen = ImageDataGenerator(rescale=1./255)

val_data = datagen.flow_from_directory(
    "dataset/validation",
    target_size=(128, 128),
    batch_size=32,
    class_mode="binary",
    shuffle=False
)

# Predict
pred_probs = model.predict(val_data)
pred_classes = (pred_probs > 0.5).astype(int).reshape(-1)

true_classes = val_data.classes
class_names = list(val_data.class_indices.keys())

# Accuracy
acc = accuracy_score(true_classes, pred_classes)
print("Accuracy:", acc)

# Precision, Recall, F1-score
print("\nClassification Report:")
print(classification_report(true_classes, pred_classes, target_names=class_names))
