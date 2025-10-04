import cv2
import numpy as np
from detection.scrfd_detector import SCRFDDetector

def add_padding(img, pad=50):
    h, w = img.shape[:2]
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[0,0,0])
    return padded

detector = SCRFDDetector(ctx_id=-1, det_size=(640, 640))
img = cv2.imread("assets/marvel_images/Bruce_Banner/mark_ruffalo19.png")

# Resize the image so the face isn’t too big for the detector
img_padded = add_padding(img)
faces = detector.detect(img_padded)
print(faces)
