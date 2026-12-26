"""Tests du parseur de questions_test.csv (fichier mal formé)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.corpus import REFUSAL_MESSAGE, load_questions


def test_questions_count():
    qs = load_questions("corpus/questions_test.csv")
    assert len(qs) == 15
    ids = [q["question_id"] for q in qs]
    assert ids == [f"Q{i:02d}" for i in range(1, 16)]


def test_questions_fields():
    qs = load_questions("corpus/questions_test.csv")
    q01 = next(q for q in qs if q["question_id"] == "Q01")
    assert "15 septembre" in q01["question"]
    assert q01["source_attendue"] == "DOC-002"
    assert q01["type"] == "standard"


def test_quoted_lines_parsed():
    """Les lignes entièrement entre guillemets (Q01, Q04, Q08...) et les
    lignes avec ';' final doivent être lues correctement."""
    qs = load_questions("corpus/questions_test.csv")
    by_id = {q["question_id"]: q for q in qs}
    # Q06 n'a pas de ';' final, Q08 est une ligne entre guillemets
    assert "48 heures" in by_id["Q06"]["reponse_attendue"]
    assert by_id["Q08"]["source_attendue"] == "DOC-010"
    assert by_id["Q08"]["type"] == "multi-documents"
    assert by_id["Q14"]["type"] == "hors_sujet"


def test_refusal_message_exact():
    assert REFUSAL_MESSAGE == \
        "Information non disponible dans les documents fournis."
