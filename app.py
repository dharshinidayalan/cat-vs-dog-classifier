import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load your trained model
model = tf.keras.models.load_model("cat_dog_model.h5")  # replace with your model file name

st.title("🐶🐱 Cat vs Dog Image Classifier")
st.write("Upload an image and the model will predict if it's a Cat or Dog.")

# File uploader
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open image and display
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image', use_column_width=True)

    # Preprocess image for the model
    img = img.resize((128, 128))             # Resize to match training
    img_array = np.array(img) / 255.0        # Normalize
    img_array = np.expand_dims(img_array, 0) # Add batch dimension

    # Predict
    prediction = model.predict(img_array)

    # Display result
    if prediction[0][0] > 0.5:
        st.write(f"Prediction: DOG 🐶 ({prediction[0][0]*100:.2f}%)")
    else:
        st.write(f"Prediction: CAT 🐱 ({(1-prediction[0][0])*100:.2f}%)")


