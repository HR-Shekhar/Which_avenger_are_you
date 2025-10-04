# utils/generate_marvel_embeddings.py
import os
import numpy as np
import cv2
from detection.scrfd_detector import SCRFDDetector
from recognition.arcface import ArcFaceRecognizer

MARVEL_DIR = "./assets/marvel_images"
EMBEDDINGS_DIR = "./assets/marvel_embeddings"

if not os.path.exists(EMBEDDINGS_DIR):
    os.makedirs(EMBEDDINGS_DIR)

detector = SCRFDDetector(ctx_id=-1)       # CPU; use ctx_id=0 for GPU
recognizer = ArcFaceRecognizer(ctx_id=-1)

saved_characters = 0

for character in os.listdir(MARVEL_DIR):
    char_path = os.path.join(MARVEL_DIR, character)
    if not os.path.isdir(char_path):
        continue

    embeddings = []
    for img_name in os.listdir(char_path):
        img_path = os.path.join(char_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Detect face
        faces = detector.detect(img)
        if len(faces) == 0:
            # If no face detected, assume full image is face crop
            face_crop = cv2.resize(img, (112, 112))
        else:
            face_crop = faces[0]["face"]

        embedding = recognizer.get_embedding(face_crop)
        if embedding is not None:
            embeddings.append(embedding)

    if embeddings:
        np.save(os.path.join(EMBEDDINGS_DIR, f"{character}.npy"), np.array(embeddings))
        saved_characters += 1
        print(f"[INFO] Saved embeddings for {character}, total images: {len(embeddings)}")

print(f"[INFO] Saved embeddings for {saved_characters} characters.")
