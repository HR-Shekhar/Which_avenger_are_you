import numpy as np
from recognition.database import FaceDatabase

def find_best_match(embedding):
    db = FaceDatabase()
    name, score = db.match(embedding)
    return name, score
