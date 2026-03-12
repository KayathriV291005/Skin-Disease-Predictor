import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("skin_disease_model.h5")

# Class names (same order as training)
class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

st.title("Skin Disease Prediction App")

uploaded_file = st.file_uploader("Upload a skin image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
    st.write(f"### Predicted Disease: {predicted_class}")
    st.write(f"### Confidence: {confidence:.2f}%")                                                                                                                                                                                                                                                                                                      