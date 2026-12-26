"""Construit l'index FAISS à partir du corpus.
Usage : python scripts/build_index.py [--rebuild]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunker import chunk_corpus
from rag.corpus import load_config, load_documents
from rag.embeddings import Embedder
from rag.vectorstore import VectorStore


def main():
    cfg = load_config()
    vs_cfg = cfg["vectorstore"]
    store = VectorStore(persist_dir=vs_cfg["persist_dir"])

    if "--rebuild" not in sys.argv and store.is_built():
        print("Index déjà présent. Utilisez --rebuild pour le recréer.")
        return

    print("Chargement des documents...")
    docs = load_documents(cfg["corpus"]["documents_dir"],
                          cfg["corpus"]["metadata_file"])
    print(f"{len(docs)} documents chargés.")

    print("Découpage en passages (<= 800 caractères)...")
    passages = chunk_corpus(docs)
    print(f"{len(passages)} passages créés.")
    too_long = [p for p in passages if len(p["texte"]) > 850]
    assert not too_long, f"Passages trop longs : {len(too_long)}"

    print("Chargement du modèle d'embeddings (premier appel : téléchargement)...")
    emb_cfg = cfg["embeddings"]
    embedder = Embedder(emb_cfg["model_name"],
                        emb_cfg["query_prefix"],
                        emb_cfg["passage_prefix"])

    print("Calcul des embeddings...")
    vectors = embedder.embed_passages([p["texte"] for p in passages])
    print(f"Vecteurs : {vectors.shape}")

    print("Indexation FAISS...")
    store.build(passages, vectors)
    print(f"Index sauvegardé dans {vs_cfg['persist_dir']}")


if __name__ == "__main__":
    main()
