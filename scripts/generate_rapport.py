"""Génère rapport_rapport.docx (rapport du mini-projet, en français).
Lit results/eval_results.csv pour insérer les chiffres RÉELS de l'exécution.
Usage : python scripts/generate_rapport.py
"""
import csv
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.chunker import chunk_corpus
from rag.corpus import load_documents
CSV_PATH = ROOT / "results" / "eval_results.csv"
OUT = ROOT / "rapport.docx"


def load_rows():
    with open(CSV_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def h(doc, text, level=1):
    doc.add_heading(text, level=level)


def p(doc, text, bold=False):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    return par


def stats(rows):
    n = len(rows)
    llm_exact = sum(1 for r in rows if r["llm_only_exact"] == "True")
    rag_exact = sum(1 for r in rows if r["rag_exact"] == "True")
    src = [r for r in rows if r["source_ok"] != ""]
    src_ok = sum(1 for r in src if r["source_ok"] == "True")
    refus = sum(1 for r in rows if r["refus_correct"] == "True")
    refus_total = sum(1 for r in rows if r["type"] == "hors_sujet")
    rag_refused = sum(1 for r in rows if r["rag_refused"] == "True")
    hs_refused = sum(1 for r in rows if r["type"] == "hors_sujet"
                     and r["rag_refused"] == "True")
    return dict(n=n, llm_exact=llm_exact, rag_exact=rag_exact,
                src_ok=src_ok, src_total=len(src), refus=refus,
                refus_total=refus_total, rag_refused=rag_refused,
                hs_refused=hs_refused)


def main():
    n_passages = len(chunk_corpus(load_documents(
        ROOT / "corpus" / "documents", ROOT / "corpus" / "metadata.csv")))
    rows = load_rows()
    s = stats(rows)
    # Ancien run avec qwen2.5:3b (conservé pour comparaison)
    old_csv = ROOT / "results" / "eval_results_qwen25_3b.csv"
    old_stats = None
    if old_csv.exists():
        with open(old_csv, encoding="utf-8") as f:
            old_stats = stats(list(csv.DictReader(f)))
    doc = Document()
    for section in doc.sections:
        section.top_margin = Pt(56)
        section.bottom_margin = Pt(56)

    doc.add_heading("Mini-projet RAG — Assistant documentaire « Université X »",
                    0)
    p(doc, "Rapport technique — version finale, chiffres issus d'une "
          "exécution réelle (embeddings et index sur la machine de "
          "développement CPU Intel i5-11400H, 8 Go RAM, sans GPU ; "
          "génération par API Gemini).")
    p(doc, "Chahd Dhikra Mamen — M2 Systèmes Informatiques Intelligents, "
          "USTHB.")

    # ---------- 1. Problème ----------
    h(doc, "1. Problème")
    p(doc, "L'université fictive X souhaite un assistant capable de répondre "
          "aux questions fréquentes des étudiants (inscriptions, examens, "
          "bourses, ressources numériques, stages, bibliothèque, vie "
          "étudiante) à partir d'un corpus de documents officiels. Le "
          "système doit : ne répondre qu'à partir du corpus, ne pas inventer "
          "d'information, citer au moins une source par réponse et refuser "
          "clairement les questions hors sujet.")
    p(doc, "Le corpus comporte 10 documents Markdown (UTF-16) et deux CSV "
          "(UTF-8). Il contient des pièges volontaires : un fichier de "
          "questions mal formé, des notes de service (DOC-010) qui "
          "modifient des règles antérieures, et des écarts entre les "
          "questions de test et les documents (vocabulaire, nom du Wi-Fi).")

    # ---------- 2. Architecture ----------
    h(doc, "2. Architecture")
    p(doc, "Pipeline en 5 étapes : (1) chargement des documents et des "
          "métadonnées, (2) découpage en passages, (3) embeddings et index "
          "vectoriel, (4) récupération des passages les plus proches de la "
          "question, (5) génération par un LLM local contraint par un prompt "
          "strict.")
    for txt in [
        "Chargement : corpus.py lit les .md en UTF-16 (BOM FF FE) et les "
        "CSV en UTF-8 ; metadata.csv est joint à chaque document par le nom "
        "de fichier.",
        "Découpage : chunker.py découpe chaque document sur ses sections "
        "Markdown (##). Chaque passage fait 800 caractères maximum, est "
        "préfixé du titre du document et porte toutes les métadonnées "
        "(identifiant, type, date, version, URL) ainsi que le nom de la "
        f"section. Résultat : {n_passages} passages.",
        "Embeddings : intfloat/multilingual-e5-base avec les préfixes "
        "officiels « query: » (questions) et « passage: » (documents), "
        "vecteurs L2-normalisés.",
        "Index : FAISS IndexFlatIP — le produit scalaire de vecteurs "
        "normalisés est la similarité cosinus. L'index est persisté sur "
        "disque (vectorstore/faiss_index).",
        "Génération : Google Gemini gemini-3.5-flash-lite via l'API AI "
        "Studio (backend interchangeable dans config.yaml : ollama, groq "
        "ou gemini), température 0, top_k = 5 passages injectés dans le "
        "prompt avec titre de document, section et score.",
    ]:
        p(doc, "• " + txt)

    # ---------- 3. Choix techniques ----------
    h(doc, "3. Choix techniques et justification")
    for txt in [
        "FAISS plutôt que Chroma : chromadb 0.6.3 exige chroma-hnswlib, "
        "compilé en C++ ; la machine ne dispose pas de Microsoft Visual "
        "C++ Build Tools, la compilation a échoué. FAISS (explicitement "
        "autorisé par l'énoncé) fournit des wheels binaires et un index "
        f"FlatIP suffisant pour {n_passages} passages.",
        "LLM cloud plutôt que local : la machine (8 Go RAM, sans GPU) "
        "exécute déjà embeddings et index en local ; confier la "
        "génération à une API gratuite (Gemini, plan AI Studio) donne un "
        "modèle bien plus grand, plus rapide (~5-20 s/question) et plus "
        "précis, sans installation. rag/llm.py expose trois backends "
        "(OllamaLLM, GroqLLM, GeminiLLM) derrière make_llm(cfg) : "
        "Ollama + qwen2.5:3b reste utilisable hors-ligne via "
        "config.yaml.",
        "Double barrière de refus : seuil de similarité cosinus (0,80, "
        "calibré empiriquement) ET consigne stricte au LLM. Le seuil seul "
        "ne suffit pas : les scores E5 des questions hors sujet atteignent "
        "0,76-0,81, trop proches des questions pertinentes (0,82-0,93). Le "
        "LLM tranche les cas limites.",
        "Sources jamais inventées : la liste des sources est construite "
        "uniquement à partir des métadonnées des passages récupérés "
        "(pipeline.py::_sources_from_passages). Seuls les passages "
        "qui recoupent les mots de la réponse sont affichés (heuristique "
        "lexicale).",
        "Parseur CSV dédié : questions_test.csv est mal formé ; le parseur "
        "gère les ';' finaux et les lignes entièrement entre guillemets, "
        "et vérifie qu'il lit exactement 15 questions sans modifier le "
        "fichier.",
    ]:
        p(doc, "• " + txt)

    # ---------- 4. Résultats ----------
    h(doc, "4. Résultats réels de l'évaluation")
    p(doc, f"Évaluation exécutée sur {s['n']} questions : les 15 questions "
          "officielles (questions_test.csv) + 7 questions ajoutées par mes "
          "soins (questions_extra.csv : reformulations et hors sujet), "
          "chacune soumise d'abord au LLM seul puis au pipeline RAG.")

    p(doc, "Exactitude (couverture lexicale ≥ 0,6 des mots attendus, "
          "ou refus correct) :", bold=True)
    p(doc, f"• LLM seul : {s['llm_exact']}/{s['n']}")
    p(doc, f"• RAG     : {s['rag_exact']}/{s['n']}")
    p(doc, f"Bonne source retrouvée (RAG) : {s['src_ok']}/{s['src_total']} "
          "questions avec source attendue")
    p(doc, f"Décision répondre/refuser correcte : {s['refus']}/{s['n']}")
    p(doc, f"Questions hors sujet refusées : {s['hs_refused']}/"
          f"{s['refus_total']} ({s['rag_refused']} refus au total).")
    if old_stats:
        p(doc, f"Comparaison avec le run initial local (Ollama + "
              f"qwen2.5:3b, version antérieure du pipeline à 49 "
              f"passages, conservée dans "
              f"results/eval_results_qwen25_3b.csv) : RAG "
              f"{old_stats['rag_exact']}/{old_stats['n']}, LLM seul "
              f"{old_stats['llm_exact']}/{old_stats['n']}, source "
              f"{old_stats['src_ok']}/{old_stats['src_total']}.")
    p(doc, "Alternatives testées en local via Ollama : qwen3:4b "
          "(génération plus récente, avec raisonnement « thinking ») "
          "répondait correctement sur trois questions difficiles lors "
          "d'un run de comparaison, mais chaque question prend 3 à 4 "
          "minutes sur cette machine (CPU i5-11400H, 8 Go RAM) à cause "
          "du raisonnement interne : trop lent pour la démo. Le backend "
          "cloud retenu est donc Gemini ; qwen3:4b reste disponible "
          "via config.yaml sur une machine plus puissante.")
    p(doc, "Remarque méthodologique : l'exactitude est mesurée par couverture "
          "lexicale — fraction des mots (normalisés) de la réponse attendue "
          "retrouvés dans la réponse générée, seuil 0,6 — adaptée à des "
          "réponses courtes et factuelles ; les questions hors sujet sont "
          "notées par présence du message de refus exact. Le F1 est conservé "
          "dans results/eval_results.csv pour transparence. Les réponses "
          "brutes sont dans results/eval_results.csv pour vérification "
          "manuelle. Cette métrique reste une approximation (paraphrases "
          "non couvertes).")

    # Tableau par question
    h(doc, "4.1 Détail par question", 2)
    table = doc.add_table(rows=1, cols=6)
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    for i, t in enumerate(["Q", "Type", "Exact LLM", "Exact RAG",
                           "Source OK", "Refus OK"]):
        hdr[i].text = t
    for r in rows:
        cells = table.add_row().cells
        cells[0].text = r["question_id"]
        cells[1].text = r["type"]
        cells[2].text = str(r["llm_only_exact"])
        cells[3].text = str(r["rag_exact"])
        cells[4].text = str(r["source_ok"])
        cells[5].text = str(r["refus_correct"])

    # ---------- 5. Comparaison ----------
    h(doc, "5. Comparaison LLM seul vs RAG")
    p(doc, "Le LLM seul répond avec ses connaissances paramétriques : il peut "
          "produire des réponses plausibles mais invérifiables, sans source, "
          "et sans garantie de correspondre aux documents (par exemple il "
          "ne connaît ni la date de fermeture exceptionnelle du 3 octobre "
          "2026 ni le report de date limite des bourses de DOC-010). Le RAG "
          "injecte les passages réels dans le prompt : les réponses citent "
          "les documents, respectent les exceptions datées et refusent hors "
          "sujet.")
    p(doc, "Sur les questions multi-documents (Q08 : fermeture exceptionnelle "
          "de la bibliothèque), le contexte récupéré combine DOC-010 et "
          "DOC-007 et la source citée est DOC-010, la note de service qui "
          "prime ; le LLM seul ne peut pas connaître ce document fictif "
          "propre au corpus.")

    # ---------- 6. Erreurs observées ----------
    h(doc, "6. Erreurs et difficultés observées")
    for txt in [
        "chroma-hnswlib ne compile pas sans Visual C++ Build Tools "
        "→ remplacement par FAISS (wheel binaire).",
        "Import de sentence-transformers cassé par tensorflow/keras 3 "
        "→ installation de tf-keras==2.20.1.",
        "questions_test.csv mal formé → parseur spécifique + test qui "
        "vérifie 15 questions.",
        "Scores de similarité E5 peu discriminants (hors sujet ≈ 0,76-0,81 "
        "vs pertinent ≈ 0,82-0,93) → seuil abaissé à 0,80 et refus confié "
        "en priorité au LLM.",
        "Q09 : la réponse attendue dit « contrat de travail » alors que "
        "DOC-004 dit « attestation de travail ». Le corpus fait foi.",
        "Q05 : la question cite le Wi-Fi « X-Campus », le corpus le nomme "
        "« Université-X » : écart documenté.",
    ]:
        p(doc, "• " + txt)

    # Erreurs lues dans le CSV de la dernière exécution
    p(doc, "Réponses du RAG comptées comme erronées :", bold=True)
    for r in rows:
        if r["rag_exact"] != "True":
            p(doc, f"• {r['question_id']} « {r['question']} » — réponse : "
                   f"{r['rag_answer']}")

    # ---------- 7. Limites ----------
    h(doc, "7. Limites")
    for txt in [
        f"Corpus très petit ({n_passages} passages) : la similarité cosinus E5 reste "
        "proche entre pertinent et hors sujet ; sur un corpus plus large, "
        "le seuil devrait être recalibré.",
        "Le backend Gemini dépend d'une API externe et de son quota "
        "gratuit (429 observés sous forte charge, gérés par retry) ; "
        "Ollama reste le fallback 100 % local. La métrique "
        "d'exactitude est approximative.",
        "La gestion des contradictions repose sur une consigne de prompt ; "
        "un modèle plus grand serait plus fiable pour arbitrer DOC-010.",
        "Pas de reranking ni de fenêtre de contexte glissante : les "
        "passages de 800 caractères peuvent couper une information "
        "nécessitant deux sections voisines.",
        "L'interface liste les documents consultés en cas de refus, "
        "conformément à l'énoncé, mais ne garantit pas que le LLM ait "
        "« lu » chaque document listé.",
    ]:
        p(doc, "• " + txt)

    # ---------- 8. Conclusion ----------
    h(doc, "8. Conclusion")
    p(doc, "Le système répond uniquement à partir du corpus, cite ses "
          "sources avec fichier, section et extrait exact, combine les "
          "notes de service récentes avec les règles générales et refuse "
          "les questions hors sujet. Les chiffres ci-dessus proviennent "
          "d'une exécution réelle ; les réponses brutes et le code sont "
          "dans le dépôt git.")

    doc.save(OUT)
    print(f"Rapport généré : {OUT}")
    print("Statistiques utilisées :", s)


if __name__ == "__main__":
    main()
