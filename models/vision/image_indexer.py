import os
import numpy as np
from models.vision.clip_encoder import encode_image
from utils.recommendation.faiss_index import FaissSearch

class ImageIndexer:
    def __init__(self, image_dir):
        self.image_dir = image_dir
        self.image_paths = []
        self.embeddings = []
        self.index = None

    def build_index(self):
        for img in os.listdir(self.image_dir):
            if img.lower().endswith((".jpg", ".png")):
                path = os.path.join(self.image_dir, img)
                emb = encode_image(path)
                self.image_paths.append(path)
                self.embeddings.append(emb[0])

        dim = self.embeddings[0].shape[0]
        self.index = FaissSearch(dim)
        self.index.add_embeddings(self.embeddings)

    def search(self, query_embedding, k=5):
        distances, indices = self.index.search(query_embedding, k)
        results = [(self.image_paths[i], distances[0][idx]) for idx, i in enumerate(indices[0])]
        return results
