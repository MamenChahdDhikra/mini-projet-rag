"""Embeddings avec intfloat/multilingual-e5-base.

Le modèle E5 exige des préfixes : "query: " pour les requêtes et
"passage: " pour les documents. Les vecteurs sont normalisés (L2) pour
que le produit scalaire = similarité cosinus.
"""
import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name="intfloat/multilingual-e5-base",
                 query_prefix="query: ", passage_prefix="passage: "):
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.model = SentenceTransformer(model_name)

    @staticmethod
    def _normalize(vectors):
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def embed_passages(self, texts):
        """Embedde des passages de documents (préfixe 'passage: ')."""
        prefixed = [self.passage_prefix + t for t in texts]
        return self._normalize(self.model.encode(prefixed, convert_to_numpy=True))

    def embed_query(self, query):
        """Embedde une question utilisateur (préfixe 'query: ')."""
        vec = self.model.encode([self.query_prefix + query],
                                convert_to_numpy=True)
        return self._normalize(vec)[0]
