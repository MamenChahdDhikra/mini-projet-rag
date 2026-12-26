"""Client LLM local via Ollama (gratuit). Le modèle est configurable
dans config.yaml. Température fixée à 0 pour des réponses déterministes."""
import ollama

from .corpus import REFUSAL_MESSAGE

SYSTEM_PROMPT = """Tu es l'assistant documentaire de l'université X.
Tu réponds UNIQUEMENT à partir des extraits de documents fournis dans le contexte.

Règles strictes :
1. N'utilise que les informations présentes dans le contexte. N'invente rien.
2. Si le contexte ne permet pas de répondre, réponds EXACTEMENT :
   Information non disponible dans les documents fournis.
3. En cas de documents contradictoires, privilégie la note de service la
   plus récente (par exemple DOC-010) et n'applique l'exception qu'au cas
   précis qu'elle décrit, sans la généraliser.
4. Réponds en français, de façon concise et factuelle.
5. Ne cite pas les sources dans ta réponse : elles sont affichées
   séparément par l'application.
"""


class OllamaLLM:
    def __init__(self, model="qwen2.5:3b", host="http://localhost:11434",
                 temperature=0.0):
        self.model = model
        self.client = ollama.Client(host=host)
        self.temperature = temperature

    def chat(self, user_prompt, system=SYSTEM_PROMPT):
        """Envoie un prompt et retourne le texte de la réponse."""
        resp = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": self.temperature},
        )
        return resp["message"]["content"].strip()

    def answer_llm_only(self, question):
        """Réponse du LLM SEUL, sans contexte (pour la comparaison)."""
        prompt = (
            "Réponds à la question suivante de façon concise, en français.\n\n"
            f"Question : {question}"
        )
        # Même température 0, mais sans le system prompt RAG : le LLM
        # répond avec ses connaissances générales (ou hallucine).
        resp = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": self.temperature},
        )
        return resp["message"]["content"].strip()
