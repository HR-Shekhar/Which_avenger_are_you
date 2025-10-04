import streamlit as st
import cv2
import numpy as np
from recognition.arcface import ArcFaceRecognizer
from recognition.database import FaceDatabase

st.title("Marvel Face Matcher - Quick Test")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])
threshold = st.slider("Matching Threshold", 0.0, 1.0, 0.5)

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Assume uploaded image is already cropped face
    face_crop = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    recognizer = ArcFaceRecognizer(ctx_id=-1)
    emb = recognizer.get_embedding(face_crop)
    db = FaceDatabase()
    name, sim = db.match(emb, threshold=threshold)

    st.image(face_crop, caption="Uploaded Face", use_column_width=True)
    if name == "Unknown":
        st.info("No matching Marvel character found.")
    else:
        st.success(f"You look like **{name}** with similarity {sim:.2f}")
