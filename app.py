import time
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the trained CNN model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "pneumonia_cnn_model.keras",
        compile=False
    )
    return model

model = load_model()

# Application heading
st.title("Pneumonia Detection Using CNN")

st.write(
    "Upload a chest X-ray image to get a model prediction."
)

# Upload image
uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=["jpg", "jpeg", "png"]
)

# Check whether an image is uploaded
if uploaded_file is not None:

    # Open image and convert to RGB
    image = Image.open(uploaded_file).convert("RGB")

    # Display uploaded image
    st.image(image, caption="Uploaded Chest X-ray")

    # Predict button
    if st.button("Predict"):

        # Resize image
        image = image.resize((224, 224))

        # Convert image to NumPy array
        image_array = np.array(image)

        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)

        # Measure prediction time
        start_time = time.perf_counter()

        prediction = model.predict(image_array, verbose=0)

        end_time = time.perf_counter()

        prediction_time = end_time - start_time

        probability = float(prediction[0][0])

        st.write("Prediction time:", round(prediction_time, 2), "seconds")

        # Classify based on threshold
        if probability >= 0.5:
            result = "PNEUMONIA"
        else:
            result = "NORMAL"

        # Display result
        st.subheader("Prediction Result")
        st.write("Classification:", result)
        st.write("Model output score:", round(probability, 4))

        st.warning(
            "This is an educational prototype, "
            "not a clinically validated diagnostic system."
        )
