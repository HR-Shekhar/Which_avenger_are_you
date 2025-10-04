import cv2

def crop_face(frame, bbox):
    x1, y1, x2, y2 = bbox
    face_crop = frame[y1:y2, x1:x2]
    face_crop = cv2.resize(face_crop, (112,112))
    return face_crop
