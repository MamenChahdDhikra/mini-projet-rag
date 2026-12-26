"""Chargement du corpus : documents Markdown (UTF-16), metadata.csv et
questions_test.csv (UTF-8 mais mal formé)."""
import csv
import re
from pathlib import Path

import yaml

# Message de refus exigé par l'énoncé (exact)
REFUSAL_MESSAGE = "Information non disponible dans les documents fournis."


def is_refusal_message(answer):
    """True si la réponse EST le refus (message quasi exact), pas si elle
    contient la phrase au milieu d'une réponse plus longue."""
    a = " ".join((answer or "").split()).strip().lower()
    r = REFUSAL_MESSAGE.lower()
    return a == r or (a.startswith(r) and len(a) <= len(r) + 30)


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_text_auto(path):
    """Lit un fichier texte en gérant UTF-16 (BOM) et UTF-8."""
    data = Path(path).read_bytes()
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return data.decode("utf-16")
    return data.decode("utf-8-sig")


def load_metadata(metadata_file):
    """Charge metadata.csv -> dict {fichier: metadonnees}."""
    meta_by_file = {}
    with open(metadata_file, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            meta_by_file[row["fichier"]] = {
                "document_id": row["document_id"],
                "titre": row["titre"],
                "type": row["type"],
                "date_publication": row["date_publication"],
                "version": row["version"],
                "source_url": row["source_url"],
                "fichier": row["fichier"],
            }
    return meta_by_file


def load_documents(corpus_dir, metadata_file):
    """Retourne une liste de documents : {fichier, metadonnees, texte}."""
    meta_by_file = load_metadata(metadata_file)
    docs = []
    for md in sorted(Path(corpus_dir).glob("*.md")):
        rel = f"documents/{md.name}"
        docs.append({
            "fichier": rel,
            "metadonnees": meta_by_file.get(rel, {}),
            "texte": read_text_auto(md),
        })
    return docs


def _parse_csv_line(line):
    """Parse une ligne CSV simple ou entourée de guillemets doubles
    (cas pathologique de questions_test.csv)."""
    line = line.strip()
    # Retire le ';' parasite en fin de ligne
    if line.endswith(";"):
        line = line[:-1]
    # Certaines lignes entières sont entourées de guillemets :
    # "Q01,...,""..."",DOC-002,standard"
    if line.startswith('"') and line.endswith('"') and len(line) >= 2:
        inner = line[1:-1]
        # Les guillemets doublés internes redeviennent des guillemets simples,
        # puis on parse le contenu comme une ligne CSV normale.
        inner = inner.replace('""', '"')
        try:
            return next(csv.reader([inner]))
        except csv.Error:
            pass
    # Ligne CSV classique
    try:
        return next(csv.reader([line]))
    except csv.Error:
        # Repli : découpage naïf sur les virgules
        return [c.strip().strip('"') for c in line.split(",")]


def load_questions(questions_file, expected_count=15):
    """Parse questions_test.csv de façon robuste.

    Le fichier est mal formé : points-virgules en fin de ligne et lignes
    entièrement entre guillemets. On lit le fichier BRUT (jamais modifié)
    et on vérifie qu'on obtient exactement `expected_count` questions.
    """
    questions = []
    with open(questions_file, "rb") as f:
        raw = f.read().decode("utf-8-sig")

    lines = [l for l in raw.splitlines() if l.strip()]
    header = _parse_csv_line(lines[0])
    # Normalise les en-têtes (peut contenir un ';' parasite)
    header = [h.strip().rstrip(";") for h in header]

    for line in lines[1:]:
        if not line.strip():
            continue
        fields = _parse_csv_line(line)
        row = {}
        for i, name in enumerate(header):
            row[name] = fields[i] if i < len(fields) else ""
        # Nettoie les restes de guillemets
        for k, v in row.items():
            row[k] = (v or "").strip().strip('"').strip()
        if row.get("question_id") and row.get("question"):
            questions.append(row)

    if len(questions) != expected_count:
        raise ValueError(
            f"questions_test.csv : {len(questions)} questions lues, "
            f"{expected_count} attendues."
        )
    return questions
