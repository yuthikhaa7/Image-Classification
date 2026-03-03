import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("dogs_vs_cats_cnn.h5")

# -------- CHANGE IMAGE PATH HERE --------
IMAGE_PATH = "test3.jpg"
# ---------------------------------------

# Load and preprocess image
img = image.load_img(IMAGE_PATH, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)[0][0]

# Interpret result
if prediction > 0.5:
    label = "Dog"
    confidence = prediction
else:
    label = "Cat"
    confidence = 1 - prediction

# Display image + result
plt.imshow(img)
plt.axis("off")
plt.title(f"Prediction: {label}\nConfidence: {confidence:.2f}")
plt.show()
