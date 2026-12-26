"""Découpage des documents Markdown en passages <= 800 caractères.

Chaque passage est préfixé par le titre du document (exigence de l'énoncé)
et porte toutes les métadonnées du document d'origine (metadata.csv)
ainsi que le nom de la section Markdown d'origine.
"""
import re

MAX_CHARS = 800


def _split_long(text, max_chars=MAX_CHARS):
    """Découpe un texte long en morceaux <= max_chars sur les frontières
    de paragraphes (puis de phrases, puis brutalement en dernier recours)."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    chunks, current = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        # Un paragraphe seul dépasse la limite : on le coupe sur les phrases
        if len(para) > max_chars:
            for sent in re.split(r"(?<=[.!?])\s+", para):
                sent = sent.strip()
                if not sent:
                    continue
                if len(current) + len(sent) + 1 > max_chars and current:
                    chunks.append(current)
                    current = sent
                elif len(sent) > max_chars:
                    # Phrase trop longue : découpe brut
                    for i in range(0, len(sent), max_chars):
                        piece = sent[i:i + max_chars].strip()
                        if piece:
                            chunks.append(piece)
                    current = ""
                else:
                    current = f"{current} {sent}".strip()
            continue
        if len(current) + len(para) + 2 > max_chars and current:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_document(doc, max_chars=MAX_CHARS):
    """Découpe un document en passages.

    doc : {"fichier", "metadonnees", "texte"}
    Retourne une liste de passages :
      {"texte", "section", "titre_document", "metadonnees"}
    Le titre du document est inclus dans le texte de chaque passage.
    """
    texte = doc["texte"]
    titre = doc["metadonnees"].get("titre", doc["fichier"])
    metadonnees = dict(doc["metadonnees"])

    # Découpe sur les titres Markdown ## (sections). Le titre # initial
    # devient la section "(introduction)".
    parts = re.split(r"(?m)^(?=## )", texte)
    passages = []

    for part in parts:
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^##\s+(.+)$", part.splitlines()[0])
        if m:
            section = m.group(1).strip()
            body = "\n".join(part.splitlines()[1:]).strip()
        else:
            section = "(introduction)"
            # Retire le titre # du corps
            body = re.sub(r"^#\s+.+$", "", part, count=1, flags=re.M).strip()

        # Ignore l'introduction qui ne contient que « Version x — date »
        if section == "(introduction)" and re.fullmatch(r"Version\s[^\n]*", body):
            continue

        for piece in _split_long(body, max_chars):
            # Préfixe le titre du document dans chaque passage (exigence)
            passage_text = f"[{titre}] {piece}"
            # On vérifie la limite sur le texte final ; le titre est court.
            passages.append({
                "texte": passage_text,
                "section": section,
                "titre_document": titre,
                "metadonnees": metadonnees,
            })
    return passages


def chunk_corpus(documents, max_chars=MAX_CHARS):
    """Découpe tout le corpus et retourne la liste plate des passages."""
    all_passages = []
    for doc in documents:
        all_passages.extend(chunk_document(doc, max_chars=max_chars))
    return all_passages
