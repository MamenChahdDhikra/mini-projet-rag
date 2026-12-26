# Script de la vidéo de démonstration (3 à 5 minutes)

> Conseils de tournage : écran 1920×1080, police agrandie (Ctrl +), micro,
> montrer le terminal et le navigateur. Préparer tout AVANT de tourner :
> Ollama lancé, index construit, Streamlit démarré.

## Préparation (hors caméra)

```bash
# Backend LLM : Gemini (config.yaml → backend: gemini)
# La clé est dans la variable d'environnement GEMINI_API_KEY
# (setx GEMINI_API_KEY AIza... — redémarrer le terminal après)
python scripts/build_index.py --rebuild
streamlit run app.py
```

> Si Ollama est préféré (100 % local) : `backend: ollama` dans
> config.yaml et `ollama serve` au lieu de la clé API.

## Déroulé

### 1. Introduction (0:00 – 0:30)

> « Bonjour, je présente mon mini-projet RAG : un assistant documentaire
> pour l'université X qui répond uniquement à partir de documents officiels,
> cite ses sources et refuse de répondre quand l'information est absente. »

Montrer le dossier projet dans l'explorateur : `corpus/`, `rag/`, `app.py`.

### 2. Le corpus et ses pièges (0:30 – 1:00)

> « Le corpus contient 10 documents Markdown en UTF-16 et des CSV en
> UTF-8. Le fichier questions_test.csv est volontairement mal formé :
> points-virgules en fin de ligne et lignes entières entre guillemets.
> Mon parseur le lit sans le modifier et vérifie qu'il y a bien 15 questions. »

Montrer `corpus/questions_test.csv` puis lancer :

```bash
python -m pytest tests/ -q
```

### 3. Construction de l'index (1:00 – 1:30)

> « Découpage par section Markdown en passages de 800 caractères maximum,
> chacun préfixé du titre du document et porteur de toutes les métadonnées.
> Embeddings avec multilingual-e5-base en local, index FAISS, et
> génération par Gemini (API gratuite) — le tout configurable dans
> config.yaml avec Ollama en alternative locale. »

Montrer `rag/chunker.py`, `rag/embeddings.py`, puis :

```bash
python scripts/build_index.py --rebuild
```

### 4. Démonstration de l'application (1:30 – 3:00)

Ouvrir http://localhost:8501.

**Question standard** — taper ou choisir :
« Puis-je m'inscrire à l'université X en début octobre ? »
→ montrer la réponse, la source DOC-002, la section et l'extrait exact.

**Question multi-documents** — « La bibliothèque est-elle ouverte le
samedi 3 octobre 2026 ? »
→ montrer que DOC-010 (note de service) est cité et que la fermeture
exceptionnelle prime sur les horaires habituels (DOC-007).

**Question hors sujet** — « Quelle est la politique de l'université
concernant les fusées étudiantes ? »
→ montrer le refus exact : « Information non disponible dans les
documents fournis. » et la liste des documents consultés (aucune source
présentée comme preuve).

### 5. Comparaison LLM seul vs RAG (3:00 – 4:00)

> « J'ai évalué les 15 questions plus 7 questions que j'ai ajoutées,
> avec le LLM seul puis avec mon RAG. »

Montrer `results/eval_results.csv` : réponses LLM seul vs RAG,
colonne par colonne. Citer les chiffres réels du rapport.

### 6. Conclusion (4:00 – 4:30)

> « Le RAG force le LLM à rester dans les documents : moins
> d'hallucinations, sources vérifiables, refus propres. Merci. »

## Fallback si un bug survient pendant le tournage

- Si l'API Gemini ne répond pas (quota, réseau) : `backend: ollama` dans
  config.yaml + `ollama serve` (modèle qwen2.5:3b déjà installé), ou
  réessayer — le client gère déjà les 429/503 avec retry.
- Si la réponse tarde : compter ~5-20 s par question avec Gemini.
- Avoir `results/eval_results.csv` déjà généré en secours pour la partie 5.
