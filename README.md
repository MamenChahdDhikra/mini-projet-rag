# Mini-projet RAG — Assistant documentaire « Université X »

Assistant qui répond à des questions sur un corpus de documents officiels
(règlement des études, inscriptions, examens, bourses, accès numérique,
stages, bibliothèque, vie étudiante, sécurité informatique, notes de
service 2026), en citant les passages utilisés et en refusant de répondre
quand l'information est absente du corpus.

## Architecture

```
corpus/ (markdown UTF-16 + CSV UTF-8)
   │
   ├─ rag/corpus.py      chargement .md UTF-16, metadata.csv, questions_test.csv
   ├─ rag/chunker.py     découpage par section Markdown, passages ≤ 800 car.
   ├─ rag/embeddings.py  intfloat/multilingual-e5-base (préfixes query:/passage:)
   ├─ rag/vectorstore.py index FAISS (IndexFlatIP = similarité cosinus)
   ├─ rag/llm.py         LLM : Ollama (qwen2.5:3b) ou Groq (configurable), T=0
   └─ rag/pipeline.py    RAG + double refus (seuil similarité + consigne LLM)
app.py                  interface Streamlit
scripts/build_index.py  construction de l'index
scripts/evaluate.py     évaluation LLM-seul vs RAG sur 22 questions
questions_extra.csv     7 questions ajoutées (reformulations + hors sujet)
tests/                  tests unitaires (pytest)
config.yaml             tous les réglages (modèle LLM, seuils, chemins)
```

## Installation

### Prérequis

- Python 3.11+ (testé avec 3.13)
- Un backend LLM au choix (config.yaml → `llm.backend`, `gemini` par
  défaut dans le dépôt) :
  - `gemini` : clé API gratuite sur https://aistudio.google.com/
    (variable `GEMINI_API_KEY`)
  - `groq` : clé API gratuite sur https://console.groq.com/
    (variable `GROQ_API_KEY`)
  - `ollama` : [Ollama](https://ollama.com) installé **et lancé**
    (icône dans la barre d'état ou `ollama serve`) — 100 % local
- ~4 Go d'espace disque (modèle e5-base ~1 Go + LLM ~2 Go + index)

### Étapes (Windows et Linux identiques)

```bash
# 1. Dépendances Python
git clone https://github.com/MamenChahdDhikra/mini-projet-rag.git
cd mini-projet-rag
python -m venv .venv
# Windows : .venv\Scripts\activate
# Linux   : source .venv/bin/activate
pip install -r requirements.txt

# 3. Backend LLM
# Option A — Ollama (local, gratuit) :
ollama pull qwen2.5:3b         # modèle par défaut (~2 Go)
# alternatives : ollama pull qwen3:4b    (plus précis, très lent sur CPU)
#                ollama pull qwen2.5:7b  (si machine plus forte)
ollama serve                  # Windows : l'app Ollama le fait automatiquement

# Option B — Gemini (cloud, gratuit, modèles récents) :
#   1. Créer une clé sur https://aistudio.google.com/ (Get API key)
#   2. L'exporter SANS la committer :
#      Windows : setx GEMINI_API_KEY AIza...   (puis rouvrir le terminal)
#      Linux   : export GEMINI_API_KEY=AIza...
#   3. Dans config.yaml : backend: gemini et choisir gemini_model
#      (gemini-3.5-flash par défaut, gemini-3.5-flash-lite possible)

# Option C — Groq (cloud, rapide, modèles plus gros) :
#   1. Créer une clé sur https://console.groq.com/
#   2. L'exporter SANS la committer :
#      Windows : setx GROQ_API_KEY gsk_...   (puis rouvrir le terminal)
#      Linux   : export GROQ_API_KEY=gsk_...
#   3. Dans config.yaml : backend: groq et choisir groq_model
#      (ex. llama-3.3-70b-versatile). Limites de débit du plan gratuit.

# 4. Construire l'index vectoriel
python scripts/build_index.py --rebuild
#    (télécharge intfloat/multilingual-e5-base au premier lancement)

# 5. Vérifier
python -m pytest tests/ -q    # 8 tests
```

## Utilisation

```bash
# Application web
streamlit run app.py          # http://localhost:8501

# Évaluation complète (LLM seul vs RAG)
# ~5-10 min avec un backend cloud (gemini/groq), ~20-40 min sur CPU avec Ollama
python scripts/evaluate.py    # -> results/eval_results.csv

# Régénérer le rapport après l'évaluation
python scripts/generate_rapport.py
```

## Fonctionnement du refus

Deux barrières :

1. **Seuil de similarité** : si le meilleur score cosinus < seuil
   (config.yaml → `retrieval.similarity_threshold`, calibré à 0.80),
   refus immédiat sans appeler le LLM.
2. **Consigne stricte au LLM** : le prompt système interdit toute réponse
   hors contexte ; le LLM doit alors répondre exactement
   « Information non disponible dans les documents fournis. »

En cas de refus, **aucune source n'est affichée comme preuve** : l'UI
liste seulement les documents consultés (exigence de l'énoncé : au moins
une source par réponse).

## Pièges du corpus gérés

- `.md` et `README.md` en **UTF-16**, CSV en UTF-8 → `read_text_auto()`.
- `questions_test.csv` **mal formé** (`;` final, lignes entre guillemets)
  → parseur dédié `_parse_csv_line`, vérifie exactement 15 questions.
- **DOC-010** (notes de service, plus récent) prime sur les règles
  générales : prompt LLM + multi-documents récupérés ensemble
  (ex. bibliothèque fermée le 3 octobre 2026).
- **Q09** : l'attendu dit « contrat de travail », le corpus dit
  « attestation de travail » → le corpus fait foi, écart documenté.
- **Q05** : la question dit « Wi-Fi X-Campus », le corpus « Université-X »
  → l'assistant répond 3 appareils et l'écart est signalé.

## Configuration

Tout est dans `config.yaml` : backend LLM (`ollama`, `groq` ou `gemini`),
modèles (`qwen2.5:3b`, `groq_model`, `gemini_model` selon le backend),
température (0), top_k, seuil de similarité, chemins du corpus et de
l'index.
