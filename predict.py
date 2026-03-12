import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np

# -----------------------------
# 1️⃣ Load Trained Model
# -----------------------------
model = tf.keras.models.load_model("skin_disease_model.h5")


# -----------------------------
# 2️⃣ Evaluate Full Test Dataset Accuracy
# -----------------------------
test_datagen = ImageDataGenerator(rescale=1./255)

test_data = test_datagen.flow_from_directory(
    "dataset/test",       # test folder path
    target_size=(150,150),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

loss, accuracy = model.evaluate(test_data)

print("\nTest Accuracy: {:.2f}%".format(accuracy * 100))


# -----------------------------
# 3️⃣ Single Image Prediction
# -----------------------------
img_path = "test.jpg"   # keep test.jpg in main folder

img = tf.keras.preprocessing.image.load_img(
    img_path,
    target_size=(150,150)
)

img_array = tf.keras.preprocessing.image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

# Get class names automatically
class_indices = test_data.class_indices
class_names = list(class_indices.keys())

predicted_class = class_names[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print("\nPredicted Disease:", predicted_class)
print("Confidence: {:.2f}%".format(confidence))