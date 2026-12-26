"""Tests du corpus et du découpage en passages."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunker import MAX_CHARS, chunk_corpus, chunk_document
from rag.corpus import load_config, load_documents, load_metadata


def test_metadata_loads_10_docs():
    meta = load_metadata("corpus/metadata.csv")
    assert len(meta) == 10
    assert meta["documents/10_notes_service_2026.md"]["document_id"] == "DOC-010"


def test_documents_utf16():
    cfg = load_config()
    docs = load_documents(cfg["corpus"]["documents_dir"],
                          cfg["corpus"]["metadata_file"])
    assert len(docs) == 10
    # Les .md sont en UTF-16 : le texte doit être correctement décodé
    doc1 = next(d for d in docs if "01_reglement" in d["fichier"])
    assert "Inscription administrative" in doc1["texte"]
    assert "réglement" in doc1["texte"].lower() or "Règlement" in doc1["texte"]


def test_chunk_size_and_metadata():
    cfg = load_config()
    docs = load_documents(cfg["corpus"]["documents_dir"],
                          cfg["corpus"]["metadata_file"])
    passages = chunk_corpus(docs)
    assert len(passages) > 10
    for p in passages:
        assert len(p["texte"]) <= MAX_CHARS + 60  # + titre du doc
        # Titre du document présent dans chaque passage (exigence)
        assert p["titre_document"] in p["texte"]
        # Toutes les métadonnées présentes
        for key in ("document_id", "titre", "type", "date_publication",
                    "version", "source_url", "fichier"):
            assert key in p["metadonnees"]
        assert p["section"]


def test_doc010_sections_present():
    cfg = load_config()
    docs = load_documents(cfg["corpus"]["documents_dir"],
                          cfg["corpus"]["metadata_file"])
    passages = chunk_document(
        next(d for d in docs if "10_notes" in d["fichier"]))
    sections = {p["section"] for p in passages}
    assert "Modification temporaire des horaires" in sections
    assert "Report de date" in sections
