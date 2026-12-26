"""Application Streamlit de l'assistant documentaire RAG.
Lancement : streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from rag.chunker import chunk_corpus
from rag.corpus import REFUSAL_MESSAGE, load_config, load_documents, load_questions
from rag.embeddings import Embedder
from rag.llm import make_llm
from rag.pipeline import answer_question
from rag.vectorstore import VectorStore

st.set_page_config(page_title="Assistant documentaire – Université X",
                   page_icon="🎓", layout="wide")


@st.cache_resource
def get_components():
    """Charge config, embedder, index et LLM une seule fois."""
    cfg = load_config()
    embedder = Embedder(cfg["embeddings"]["model_name"],
                        cfg["embeddings"]["query_prefix"],
                        cfg["embeddings"]["passage_prefix"])
    store = VectorStore.load(cfg["vectorstore"]["persist_dir"])
    llm = make_llm(cfg["llm"])
    return cfg, embedder, store, llm


def main():
    st.title("Assistant documentaire — Université X")
    st.caption("Réponses fondées uniquement sur les documents officiels du corpus, "
               "avec citations des sources.")

    cfg, embedder, store, llm = get_components()

    # --- Questions de test proposées ---
    try:
        test_questions = [q["question"]
                          for q in load_questions(cfg["corpus"]["questions_file"])]
    except Exception:
        test_questions = []

    col1, col2 = st.columns([4, 1])
    with col1:
        question = st.text_input(
            "Posez votre question :",
            placeholder="Ex : Puis-je m'inscrire après le 15 septembre ?")
    with col2:
        preset = st.selectbox("Exemples", ["(saisie libre)"] + test_questions,
                              label_visibility="collapsed")
        if preset != "(saisie libre)" and preset:
            question = preset

    if st.button("Demander", type="primary", disabled=not question):
        with st.spinner("Recherche dans le corpus et génération de la réponse..."):
            result = answer_question(
                question, embedder, store, llm,
                top_k=cfg["llm"]["top_k"],
                similarity_threshold=cfg["retrieval"]["similarity_threshold"])

        # --- Réponse ---
        st.subheader("Réponse")
        if result["refused"]:
            st.warning(result["answer"])
        else:
            st.write(result["answer"])

        st.caption(f"Similarité max du meilleur passage : "
                   f"{result['max_score']:.3f} "
                   f"(seuil = {cfg['retrieval']['similarity_threshold']})")

        # --- Sources ---
        st.subheader("Sources")
        if result["refused"]:
            st.info("Refus : aucune source n'est présentée comme preuve. "
                    "Documents consultés lors de la recherche :")
            for doc in result["consulted_docs"]:
                st.write(f"- `{doc}`")
        else:
            for s in result["sources"]:
                with st.expander(
                        f"{s['document_id']} — {s['titre']} "
                        f"({s['fichier']}), section « {s['section']} »"):
                    st.markdown(
                        f"**Type :** {s['type']}  \n"
                        f"**Date de publication :** {s['date_publication']}  \n"
                        f"**Version :** {s['version']}  \n"
                        f"**URL :** {s['source_url']}  \n\n"
                        f"**Extrait exact :**\n\n> {s['extrait']}")

        # --- Passages récupérés (debug) ---
        with st.expander("Passages récupérés (scores de similarité)"):
            for p, score in result["passages"]:
                st.write(f"`{score:.3f}` — {p['metadonnees'].get('fichier')} "
                         f"— {p['section']}")
                st.caption(p["texte"][:300] + ("…" if len(p["texte"]) > 300 else ""))

    st.divider()
    model_label = (cfg["llm"].get("groq_model")
                   if cfg["llm"].get("backend") == "groq"
                   else cfg["llm"].get("model"))
    st.caption("Mini-projet RAG — corpus Université X. "
               f"LLM : {model_label} via {cfg['llm'].get('backend', 'ollama')}, "
               f"embeddings : {cfg['embeddings']['model_name']}, "
               "index : FAISS.")


if __name__ == "__main__":
    main()
