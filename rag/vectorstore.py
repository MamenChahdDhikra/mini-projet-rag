"""Base vectorielle FAISS (IndexFlatIP sur vecteurs normalisés
=> produit scalaire = similarité cosinus). Persistée sur disque."""
import json
from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    def __init__(self, dim=None, persist_dir="vectorstore/faiss_index"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.persist_dir / "index.faiss"
        self.meta_path = self.persist_dir / "metadata.json"
        self.passages = []  # métadonnées des passages, alignées sur l'index
        self.index = None
        self.dim = dim

    # ---------- construction ----------
    def build(self, passages, embeddings):
        """passages : liste de dicts (chunker.chunk_corpus).
        embeddings : matrice numpy (n, dim) normalisée."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        assert embeddings.shape[0] == len(passages)
        self.dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embeddings)
        self.passages = list(passages)
        self._save()

    def _save(self):
        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.passages, f, ensure_ascii=False)

    # ---------- chargement ----------
    @classmethod
    def load(cls, persist_dir="vectorstore/faiss_index"):
        store = cls(persist_dir=persist_dir)
        if not store.index_path.exists():
            raise FileNotFoundError(
                f"Index introuvable dans {persist_dir}. "
                "Lancez d'abord : python scripts/build_index.py"
            )
        store.index = faiss.read_index(str(store.index_path))
        store.dim = store.index.d
        with open(store.meta_path, encoding="utf-8") as f:
            store.passages = json.load(f)
        return store

    def is_built(self):
        return self.index_path.exists()

    # ---------- recherche ----------
    def search(self, query_vector, top_k=5):
        """Retourne [(passage, score_cosinus), ...] triés par similarité."""
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        scores, idxs = self.index.search(q, min(top_k, len(self.passages)))
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            results.append((self.passages[int(idx)], float(score)))
        return results
