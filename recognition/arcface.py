import onnxruntime as ort
import cv2
import numpy as np

class ArcFaceRecognizer:
    def __init__(self, ctx_id=-1, model_path=None):
        """
        ctx_id: -1 CPU, 0 GPU
        model_path: Path to w600k_r50.onnx model
        """
        if model_path is None:
            model_path = "C:/Users/mehim/.insightface/models/buffalo_l/w600k_r50.onnx"
        providers = ['CPUExecutionProvider'] if ctx_id == -1 else ['CUDAExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, img):
        img = cv2.resize(img, (112, 112))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32)
        img = (img - 127.5) / 127.5
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, 0)
        return img

    def get_embedding(self, img):
        img_input = self.preprocess(img)
        emb = self.session.run(None, {self.input_name: img_input})[0]
        return emb[0] / np.linalg.norm(emb[0])
