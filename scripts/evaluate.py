"""Évaluation : les 15 questions de questions_test.csv + questions_extra.csv,
chacune répondue par (a) le LLM SEUL et (b) le pipeline RAG.

Métriques calculées :
- exactitude : F1 lexical (mots normalisés) entre la réponse générée et la
  réponse attendue du CSV ; pour les questions de refus, on vérifie que le
  message de refus exact apparaît.
- bonne_source : l'identifiant DOC-XXX attendu figure parmi les sources
  RAG (document_id des passages).
- refus_correct : les questions hors_sujet doivent être refusées.

Sortie : results/eval_results.csv (toutes les réponses brutes).
"""
import csv
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunker import chunk_corpus  # noqa: F401  (utilisé par build_index)
from rag.corpus import (REFUSAL_MESSAGE, is_refusal_message, load_config,
                        load_documents, load_questions)
from rag.embeddings import Embedder
from rag.llm import OllamaLLM
from rag.pipeline import answer_question
from rag.vectorstore import VectorStore


def norm(s):
    """Normalise : minuscules, sans accents, sans ponctuation."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def tokens(s):
    return set(norm(s).split())


def f1_score(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    if inter == 0:
        return 0.0
    p, r = inter / len(ta), inter / len(tb)
    return 2 * p * r / (p + r)


def is_refusal(answer):
    return is_refusal_message(answer)


def coverage(answer, expected):
    """Fraction des mots attendus (normalisés) présents dans la réponse.
    Adapté aux réponses courtes et factuelles du corpus."""
    te, ta = tokens(expected), tokens(answer)
    if not te:
        return 0.0
    return len(te & ta) / len(te)


def score_answer(answer, expected, qtype):
    """Retourne (exact, detail).

    exactitude = couverture >= 0,6 des tokens attendus (les faits clés
    doivent figurer dans la réponse), ou refus correct pour le hors sujet.
    Le F1 est conservé dans le détail pour transparence.
    """
    if qtype == "hors_sujet" or is_refusal(expected):
        return is_refusal(answer), "refus"
    cov = coverage(answer, expected)
    f1 = f1_score(answer, expected)
    return cov >= 0.6, f"cov={cov:.2f},f1={f1:.2f}"


def load_extra_questions(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    cfg = load_config()
    embedder = Embedder(cfg["embeddings"]["model_name"],
                        cfg["embeddings"]["query_prefix"],
                        cfg["embeddings"]["passage_prefix"])
    store = VectorStore.load(cfg["vectorstore"]["persist_dir"])
    llm = OllamaLLM(cfg["llm"]["model"], cfg["llm"]["host"],
                    cfg["llm"]["temperature"])

    questions = load_questions(cfg["corpus"]["questions_file"])
    extra_path = Path(__file__).resolve().parent.parent / "questions_extra.csv"
    extras = load_extra_questions(extra_path)
    for e in extras:
        e["question_id"] = e["question_id"]

    rows = []
    out_csv = Path("results/eval_results.csv")
    out_csv.parent.mkdir(exist_ok=True)

    for q in questions + extras:
        qid = q.get("question_id", "?")
        question = q["question"]
        expected = q.get("reponse_attendue", "")
        qtype = q.get("type", "")
        src_attendue = q.get("source_attendue", "")

        t0 = time.time()
        llm_answer = llm.answer_llm_only(question)
        t_llm = time.time() - t0

        t0 = time.time()
        rag = answer_question(question, embedder, store, llm,
                              top_k=cfg["llm"]["top_k"],
                              similarity_threshold=cfg["retrieval"]
                              ["similarity_threshold"])
        t_rag = time.time() - t0

        exact_llm, d_llm = score_answer(llm_answer, expected, qtype)
        exact_rag, d_rag = score_answer(rag["answer"], expected, qtype)

        src_docs = {s["document_id"] for s in rag["sources"]}
        # source_attendue peut contenir plusieurs DOC séparés par ';'
        expected_docs = {d.strip() for d in src_attendue.split(";") if d.strip()}
        # « bonne source » = au moins un des documents attendus est cité
        src_ok = bool(expected_docs & src_docs) if expected_docs else ""

        refused_ok = (rag["refused"] == (qtype == "hors_sujet"
                                         or is_refusal(expected)))

        row = {
            "question_id": qid,
            "question": question,
            "type": qtype,
            "reponse_attendue": expected,
            "source_attendue": src_attendue,
            "llm_only_answer": llm_answer,
            "llm_only_exact": exact_llm,
            "llm_only_detail": d_llm,
            "rag_answer": rag["answer"],
            "rag_exact": exact_rag,
            "rag_detail": d_rag,
            "rag_refused": rag["refused"],
            "refus_correct": refused_ok,
            "rag_sources": "; ".join(
                f"{s['document_id']}:{s['fichier']}«{s['section']}»"
                for s in rag["sources"]),
            "source_ok": src_ok,
            "max_score": round(rag["max_score"], 4),
            "temps_llm_s": round(t_llm, 1),
            "temps_rag_s": round(t_rag, 1),
        }
        rows.append(row)
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"{qid} traité ({t_llm + t_rag:.0f}s) -> {out_csv}",
              flush=True)

    # --- Synthèse ---
    n = len(rows)
    llm_exact = sum(1 for r in rows if r["llm_only_exact"] is True)
    rag_exact = sum(1 for r in rows if r["rag_exact"] is True)
    src_ok = sum(1 for r in rows if r["source_ok"] is True)
    refus_ok = sum(1 for r in rows if r["refus_correct"])
    print("\n===== RÉSULTATS =====")
    print(f"Questions évaluées : {n}")
    print(f"Exactitude LLM seul  : {llm_exact}/{n}")
    print(f"Exactitude RAG        : {rag_exact}/{n}")
    print(f"Bonne source (RAG)    : {src_ok}/{n}")
    print(f"Refus corrects (RAG)  : {refus_ok}/{n}")
    print(f"Détail complet : {out_csv}")


if __name__ == "__main__":
    main()
