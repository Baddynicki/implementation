from typing import List
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        return self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        ).tolist()