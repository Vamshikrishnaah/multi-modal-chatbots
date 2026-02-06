import os
import json
from models.vision.clip_encoder import encode_image
from utils.recommendation.faiss_index import FaissSearch

class AmazonFashionIndexer:
    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir
        self.image_dir = os.path.join(dataset_dir, "images")
        self.metadata_path = os.path.join(dataset_dir, "metadata.json")

        with open(self.metadata_path, "r", encoding="utf-8-sig") as f:
            self.metadata = json.load(f)

        self.embeddings = []
        self.products = []
        self.index = None

    def build_index(self):
        for item in self.metadata:
            img_path = os.path.join(self.image_dir, item["image"])
            if not os.path.exists(img_path):
                continue

            embedding = encode_image(img_path)[0]
            self.embeddings.append(embedding)
            self.products.append(item)

        if not self.embeddings:
            raise RuntimeError("No valid images found in Amazon Fashion dataset")

        dim = self.embeddings[0].shape[0]
        self.index = FaissSearch(dim)
        self.index.add_embeddings(self.embeddings)

    def search(self, query_embedding, k=5):
        distances, indices = self.index.search(query_embedding, k)

        seen = set()
        results = []

        for dist, idx in zip(distances[0], indices[0]):
            product = self.products[idx]
            pid = product["product_id"]

            if pid not in seen:
                confidence = 100 * (1 / (1 + dist))
                results.append({
                    "product": product,
                    "confidence": round(confidence, 2)
                })
                seen.add(pid)

        return results
