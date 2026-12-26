"""Clients LLM : Ollama (local, gratuit) ou Groq (API cloud gratuite).
Le backend et le modèle sont configurables dans config.yaml.
Température fixée à 0 pour des réponses déterministes."""
import os
import re
import time

import httpx
import ollama

from .corpus import REFUSAL_MESSAGE

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _clean(text):
    """Retire les blocs de raisonnement <think>...</think> (qwen3)
    et renvoie le texte final."""
    return _THINK_RE.sub("", text).strip()


SYSTEM_PROMPT = """Tu es l'assistant documentaire de l'université X.
Tu réponds UNIQUEMENT à partir des extraits de documents fournis dans le contexte.

Règles strictes :
1. N'utilise que les informations présentes dans le contexte. N'invente rien.
2. Si le contexte ne permet pas de répondre, réponds EXACTEMENT :
   Information non disponible dans les documents fournis.
3. En cas de documents contradictoires, privilégie la note de service la
   plus récente (par exemple DOC-010) et n'applique l'exception qu'au cas
   précis qu'elle décrit, sans la généraliser.
4. Si la question utilise un nom ou un terme différent de celui du corpus,
   réponds avec le nom du corpus et signale la différence.
5. Réponds en français, de façon concise et factuelle.
6. Ne cite pas les sources dans ta réponse : elles sont affichées
   séparément par l'application.
"""


# System prompt de « rattrapage » : utilisé une seule fois quand le LLM
# refuse à tort une question dont la similarité est élevée. Persona
# « extracteur de faits » moins encline au refus.
EXTRACTOR_SYSTEM_PROMPT = (
    "Tu es un assistant factuel. On te donne des extraits de documents "
    "officiels et une question. Réponds en une ou deux phrases en "
    "français, en commençant par « Oui » ou « Non » si la question est "
    "une question oui/non. Appuie-toi uniquement sur le contexte. "
    "Si le sujet est totalement absent du contexte, réponds exactement : "
    "Information non disponible dans les documents fournis."
)


class OllamaLLM:
    def __init__(self, model="qwen2.5:3b", host="http://localhost:11434",
                 temperature=0.0):
        self.model = model
        self.host = host
        self.client = ollama.Client(host=host)
        self.temperature = temperature

    def _post(self, messages):
        """Appel HTTP direct : permet de passer think=false (qwen3),
        que le client Python 0.4.7 n'expose pas."""
        resp = httpx.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                # Pas de "think" : avec think=false le raisonnement de qwen3
                # se retrouve dans content ; sans le paramètre, il va dans
                # le champ "thinking" et content reste propre.
                "options": {"temperature": self.temperature},
            },
            timeout=600,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def chat(self, user_prompt, system=SYSTEM_PROMPT):
        """Envoie un prompt et retourne le texte de la réponse."""
        return _clean(self._post([
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ]))

    def answer_llm_only(self, question):
        """Réponse du LLM SEUL, sans contexte (pour la comparaison)."""
        prompt = (
            "Réponds à la question suivante de façon concise, en français.\n\n"
            f"Question : {question}"
        )
        # Même température 0, mais sans le system prompt RAG : le LLM
        # répond avec ses connaissances générales (ou hallucine).
        return _clean(self._post([{"role": "user", "content": prompt}]))


class GroqLLM:
    """Backend Groq (API OpenAI-compatible, plan gratuit).

    Nécessite la variable d'environnement GROQ_API_KEY — jamais de clé
    dans le code ni dans config.yaml. Même interface que OllamaLLM.
    """

    def __init__(self, model="llama-3.3-70b-versatile", api_key=None,
                 temperature=0.0):
        from groq import Groq

        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "Backend groq sélectionné mais GROQ_API_KEY n'est pas "
                "définie. Créez une clé sur https://console.groq.com/ "
                "et exportez-la : export GROQ_API_KEY=gsk_... "
                "(Windows : setx GROQ_API_KEY gsk_...)")
        self.model = model
        self.temperature = temperature
        self.client = Groq(api_key=key)

    def _chat(self, messages):
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content

    def chat(self, user_prompt, system=SYSTEM_PROMPT):
        """Envoie un prompt et retourne le texte de la réponse."""
        return _clean(self._chat([
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ]))

    def answer_llm_only(self, question):
        """Réponse du LLM SEUL, sans contexte (pour la comparaison)."""
        prompt = (
            "Réponds à la question suivante de façon concise, en français.\n\n"
            f"Question : {question}"
        )
        return _clean(self._chat([{"role": "user", "content": prompt}]))


class _RetryableHTTP(Exception):
    """Erreur HTTP temporaire (429/5xx) justifiant une nouvelle tentative."""

    def __init__(self, status, resp):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.response = resp


class GeminiLLM:
    """Backend Google Gemini via l'endpoint compatible OpenAI
    (pas de SDK supplémentaire : httpx suffit).

    Nécessite la variable d'environnement GEMINI_API_KEY — jamais de clé
    dans le code ni dans config.yaml. Même interface que OllamaLLM.
    """

    ENDPOINT = ("https://generativelanguage.googleapis.com"
                "/v1beta/openai/chat/completions")

    def __init__(self, model="gemini-3.5-flash-lite", api_key=None,
                 temperature=0.0):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError(
                "Backend gemini sélectionné mais GEMINI_API_KEY n'est pas "
                "définie. Créez une clé gratuite sur "
                "https://aistudio.google.com/ et exportez-la : "
                "export GEMINI_API_KEY=AIza... "
                "(Windows : setx GEMINI_API_KEY AIza...)")
        self.model = model
        self.temperature = temperature
        self.api_key = key

    RETRYABLE = (429, 500, 502, 503, 504)

    def _chat(self, messages):
        # La connexion vers Google peut être momentanément coupée
        # (WinError 10054) et l'API renvoie parfois 429/503 (quota ou
        # surcharge du plan gratuit) : on réessaie avec backoff long.
        import random
        last_exc = None
        for attempt in range(10):
            try:
                resp = httpx.post(
                    self.ENDPOINT,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "messages": messages,
                        "temperature": self.temperature,
                    },
                    timeout=120,
                )
                if resp.status_code in self.RETRYABLE:
                    raise _RetryableHTTP(resp.status_code, resp)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except (httpx.ConnectError, httpx.ReadTimeout,
                    httpx.ConnectTimeout, _RetryableHTTP) as e:
                last_exc = e
                delay = min(60, 5 * (attempt + 1)) + random.uniform(0, 3)
                time.sleep(delay)
        raise last_exc

    def chat(self, user_prompt, system=SYSTEM_PROMPT):
        """Envoie un prompt et retourne le texte de la réponse."""
        return _clean(self._chat([
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ]))

    def answer_llm_only(self, question):
        """Réponse du LLM SEUL, sans contexte (pour la comparaison)."""
        prompt = (
            "Réponds à la question suivante de façon concise, en français.\n\n"
            f"Question : {question}"
        )
        return _clean(self._chat([{"role": "user", "content": prompt}]))


def make_llm(cfg):
    """Construit le LLM selon cfg['backend'] : 'ollama' (défaut),
    'groq' ou 'gemini'."""
    backend = cfg.get("backend", "ollama")
    temperature = cfg.get("temperature", 0.0)
    if backend == "groq":
        return GroqLLM(model=cfg.get("groq_model",
                                    "llama-3.3-70b-versatile"),
                       api_key=cfg.get("api_key"),
                       temperature=temperature)
    if backend == "gemini":
        return GeminiLLM(model=cfg.get("gemini_model",
                                      "gemini-3.5-flash-lite"),
                         api_key=cfg.get("api_key"),
                         temperature=temperature)
    if backend != "ollama":
        raise ValueError(f"Backend LLM inconnu : {backend!r}")
    return OllamaLLM(cfg.get("model", "qwen2.5:3b"),
                     cfg.get("host", "http://localhost:11434"),
                     temperature)
