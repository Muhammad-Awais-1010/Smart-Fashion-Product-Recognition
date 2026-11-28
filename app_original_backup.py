
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

st.set_page_config(
    page_title="Smart Fashion Recognition",
    page_icon="👕"
)

st.title("Smart Fashion Product Recognition")
st.write("Upload a fashion product image to identify its category.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "resnet50_best.keras",
        custom_objects={"preprocess_input": preprocess_input},
        safe_mode=False
    )

model = load_model()

class_names = [
    "Bags",
    "Jackets",
    "Jeans",
    "Shirts",
    "Shoes"
]

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict Category"):

        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array)

        predicted_index = np.argmax(predictions[0])
        predicted_class = class_names[predicted_index]

        confidence = predictions[0][predicted_index] * 100

        st.success(f"Predicted Category: {predicted_class}")
        st.write(f"Confidence: {confidence:.2f}%")
