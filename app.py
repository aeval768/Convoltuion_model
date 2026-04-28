import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Load model using ABSOLUTE PATH
model = tf.keras.models.load_model(
    "C:/Users/arunj/cnn-digit-classifier/model/digit_model.h5"
)

st.title("✍️ Handwritten Digit Classifier")

uploaded_file = st.file_uploader("Upload Digit Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Load and display image
    image = Image.open(uploaded_file).convert('L')
    st.image(image, caption="Uploaded Image", width=150)

    # Preprocessing
    img = image.resize((28, 28))
    img_array = np.array(img)

    # Invert colors (MNIST style)
    img_array = 255 - img_array

    # Normalize
    img_array = img_array / 255.0

    # Reshape
    img_array = img_array.reshape(1, 28, 28, 1)

    # Prediction
    prediction = model.predict(img_array)
    result = np.argmax(prediction)

    # Show result
    st.success(f"Predicted Digit: {result}")

    # Confidence (optional but good)
    confidence = np.max(prediction)
    st.write(f"Confidence: {confidence:.2f}")