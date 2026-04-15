import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load model
model = load_model("cat_dog_model (4).h5")

st.title("🐶 Cat vs Dog Classifier 🐱")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 🔥 FORCE RGB
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", width=300)

    # 🔥 RESIZE USING PIL (NOT cv2)
    image = image.resize((150, 150))

    # Convert to numpy
    img = np.array(image)

    # 🔥 FINAL SAFETY CHECK
    if img.shape[-1] != 3:
        img = img[:, :, :3]

    # Normalize
    img = img / 255.0

    # Expand dims
    img = np.expand_dims(img, axis=0)

    # Debug
    st.write("Shape:", img.shape)

    # Prediction
    prediction = model.predict(img, verbose=0)
    confidence = prediction[0][0]

    # Result
    if confidence > 0.5:
        st.success(f"🐶 Dog ({confidence:.2f})")
    else:
        st.success(f"🐱 Cat ({1 - confidence:.2f})")