import onnxruntime as ort
import cv2
import numpy as np

class SCRFDDetector:
    def __init__(self, ctx_id=-1, det_size=(640,640)):
        self.det_size = det_size
        model_path = "C:/Users/mehim/.insightface/models/buffalo_l/det_10g.onnx"
        providers = ['CPUExecutionProvider'] if ctx_id == -1 else ['CUDAExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, img):
        h, w, _ = img.shape
        img_resized = cv2.resize(img, self.det_size)
        img_input = img_resized.astype(np.float32)
        img_input = (img_input - 127.5)/128.0
        img_input = np.transpose(img_input, (2,0,1))
        img_input = np.expand_dims(img_input, 0)

        # Run model
        dets = self.session.run(None, {self.input_name: img_input})[0]

        # Check shape
        if len(dets.shape) == 3:
            dets = dets[0]  # take first batch

        faces = []
        for det in dets:
            # Some outputs have [x1, y1, x2, y2, score], some just [x1, y1, x2, y2]
            if len(det) < 5:
                continue
            score = det[4]
            if score < 0.5:
                continue
            x1 = int(det[0]*w/self.det_size[0])
            y1 = int(det[1]*h/self.det_size[1])
            x2 = int(det[2]*w/self.det_size[0])
            y2 = int(det[3]*h/self.det_size[1])
            face_crop = img[y1:y2, x1:x2]
            faces.append({"bbox": (x1,y1,x2,y2), "face": face_crop})
        return faces

