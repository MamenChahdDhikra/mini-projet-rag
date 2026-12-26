"""Pipeline RAG complet : récupération -> seuil de refus -> génération
-> sources issues UNIQUEMENT des métadonnées des passages."""
import re
import unicodedata

from .corpus import REFUSAL_MESSAGE, is_refusal_message
from .llm import EXTRACTOR_SYSTEM_PROMPT


def _format_context(passages):
    """Met en forme les passages pour le prompt, avec leur titre de
    document et leur section (traçabilité)."""
    blocks = []
    for i, (p, score) in enumerate(passages, 1):
        meta = p["metadonnees"]
        blocks.append(
            f"--- Extrait {i} ---\n"
            f"Document : {meta.get('titre', '?')} "
            f"({meta.get('fichier', '?')}), "
            f"section : « {p['section']} »\n"
            f"{p['texte']}"
        )
    return "\n\n".join(blocks)


_STOPWORDS = set("""le la les un une des du de d l au aux et ou en dans sur pour par
avec sans que qui quoi est sont sera etre a ce cet cette ces il elle ils on je
j mon ma mes si ne n pas plus peut peux puis oui non y t se s c qu quel quelle
quels quelles universite etudiant etudiants""".split())


def _keywords(text):
    """Mots significatifs (sans accents, tronqués à 6 lettres) et nombres."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return {w[:6] for w in re.findall(r"\w+", text) if w not in _STOPWORDS}


def _used_passages(question, answer, passages, max_sources=3):
    """Garde les passages qui appuient la réponse (recouvrement lexical).

    On choisit d'abord le passage qui couvre le plus de mots de la réponse,
    puis on en ajoute seulement s'ils apportent au moins 2 nouveaux mots.
    C'est une heuristique : elle ne prouve pas ce que le LLM a lu.
    """
    if not passages:
        return []
    target = _keywords(answer)
    asked = _keywords(question)
    remaining = list(passages)
    covered, used = set(), []
    while remaining and len(used) < max_sources:
        def gain(item):
            words = _keywords(item[0]["texte"])
            return (len((words & target) - covered), len(words & asked), item[1])
        best = max(remaining, key=gain)
        if used and gain(best)[0] < 2:
            break
        used.append(best)
        covered |= _keywords(best[0]["texte"]) & target
        remaining.remove(best)
    return used


def _sources_from_passages(passages):
    """Construit la liste des sources à partir des métadonnées des
    passages récupérés. Jamais inventées par le LLM."""
    sources = []
    seen = set()
    for p, _score in passages:
        meta = p["metadonnees"]
        key = (meta.get("fichier"), p["section"])
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "document_id": meta.get("document_id", "?"),
            "titre": meta.get("titre", "?"),
            "fichier": meta.get("fichier", "?"),
            "section": p["section"],
            "extrait": p["texte"],
            "type": meta.get("type", "?"),
            "date_publication": meta.get("date_publication", "?"),
            "version": meta.get("version", "?"),
            "source_url": meta.get("source_url", "?"),
        })
    return sources


def answer_question(question, embedder, vectorstore, llm,
                    top_k=5, similarity_threshold=0.55):
    """Pipeline RAG complet.

    Retourne un dict :
      answer          : texte de la réponse
      refused         : True si refus (message exact de l'énoncé)
      passages        : passages récupérés avec scores
      sources         : sources (vide si refus)
      consulted_docs  : documents consultés (toujours rempli)
      max_score       : meilleure similarité cosinus
    """
    qvec = embedder.embed_query(question)
    results = vectorstore.search(qvec, top_k=top_k)
    max_score = results[0][1] if results else 0.0

    # Couche 1 du refus : similarité insuffisante -> pas de LLM appelé
    # pour la réponse (les documents consultés sont quand même listés).
    if not results or max_score < similarity_threshold:
        consulted = sorted({
            p["metadonnees"].get("fichier", "?") for p, _ in results
        }) if results else []
        return {
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "passages": results,
            "sources": [],
            "consulted_docs": consulted,
            "max_score": max_score,
        }

    context = _format_context(results)
    prompt = (
        "Contexte (extraits de documents officiels de l'université X) :\n\n"
        f"{context}\n\n"
        "Question : " + question + "\n\n"
        "Réponds à la question en t'appuyant uniquement sur le contexte."
    )
    answer = llm.chat(prompt)

    # Couche 2 du refus : le LLM peut aussi refuser si le contexte ne
    # suffit pas (consigne stricte du system prompt).
    refused = is_refusal_message(answer)

    # Auto-correction : si le LLM refuse alors que la similarité est
    # nettement au-dessus du seuil, on retente une fois avec un prompt
    # « extracteur de faits » (le modèle 3b est parfois trop prudent avec
    # le system prompt strict). Un second refus est définitif.
    if refused and max_score >= similarity_threshold + 0.03:
        retry_answer = llm.chat(prompt, system=EXTRACTOR_SYSTEM_PROMPT)
        if not is_refusal_message(retry_answer):
            answer = retry_answer
            refused = False

    return {
        "answer": answer,
        "refused": refused,
        "passages": results,
        "sources": [] if refused else _sources_from_passages(
            _used_passages(question, answer, results)),
        "consulted_docs": sorted({
            p["metadonnees"].get("fichier", "?") for p, _ in results
        }),
        "max_score": max_score,
    }
