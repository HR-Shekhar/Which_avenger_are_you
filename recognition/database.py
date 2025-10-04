import os
import numpy as np

class FaceDatabase:
    def __init__(self, embeddings_dir="./assets/marvel_embeddings"):
        self.embeddings_dir = embeddings_dir
        self.data = {}
        self.load_embeddings()

    def load_embeddings(self):
        for file in os.listdir(self.embeddings_dir):
            if file.endswith(".npy"):
                character = file.replace(".npy", "")
                self.data[character] = np.load(os.path.join(self.embeddings_dir, file))

    def match(self, emb, threshold=0.5):
        best_name = "Unknown"
        best_sim = -1
        for name, embeddings in self.data.items():
            sims = np.dot(embeddings, emb)
            max_sim = sims.max()
            if max_sim > best_sim:
                best_sim = max_sim
                best_name = name
        if best_sim < threshold:
            return "Unknown", best_sim
        return best_name, best_sim
