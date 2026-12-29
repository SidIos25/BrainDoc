"""One place that creates chat and embedding models.

MODEL_PROVIDER=local (default) uses Ollama on this computer.
MODEL_PROVIDER=openai sends document text to OpenAI and needs OPENAI_API_KEY.
There is no automatic fallback between the two.
"""

import os
from typing import List, Optional

from langchain_core.embeddings import Embeddings

DEFAULTS = {
    "OLLAMA_CHAT_MODEL": "gemma4:12b",
    "OLLAMA_EMBED_MODEL": "nomic-embed-text",
    "OLLAMA_NUM_CTX": "8192",
    "OLLAMA_NUM_PREDICT": "1536",
    "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
    "OPENAI_CHAT_MODEL": "gpt-3.5-turbo",
    "OPENAI_EMBED_MODEL": "text-embedding-ada-002",
}


def setting(name: str) -> str:
    return os.getenv(name) or DEFAULTS[name]


def get_provider() -> str:
    provider = (os.getenv("MODEL_PROVIDER") or "local").strip().lower()
    if provider not in ("local", "openai"):
        raise ValueError(f"MODEL_PROVIDER must be 'local' or 'openai', not '{provider}'")
    if provider == "local":
        # Tracing would upload prompts and document text to a hosted service.
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return provider


def chat_model_name() -> str:
    return setting("OLLAMA_CHAT_MODEL" if get_provider() == "local" else "OPENAI_CHAT_MODEL")


def embed_model_name() -> str:
    return setting("OLLAMA_EMBED_MODEL" if get_provider() == "local" else "OPENAI_EMBED_MODEL")


# Some embedding models expect a task prefix: (for documents, for queries).
EMBED_PREFIXES = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "embeddinggemma": ("title: none | text: ", "task: search result | query: "),
}


class PrefixedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings, document_prefix: str, query_prefix: str):
        self.inner = inner
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.inner.embed_documents([self.document_prefix + text for text in texts])

    def embed_query(self, text: str) -> List[float]:
        return self.inner.embed_query(self.query_prefix + text)


def get_chat_model(temperature: float = 0.1):
    if get_provider() == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=chat_model_name(), temperature=temperature, api_key=os.getenv("OPENAI_API_KEY")
        )

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=chat_model_name(),
        temperature=temperature,
        base_url=setting("OLLAMA_BASE_URL"),
        # Ollama silently drops text beyond the context window, so set it explicitly.
        num_ctx=int(setting("OLLAMA_NUM_CTX")),
        reasoning=False,
        # Cap the reply length; without it a stuck model can keep generating forever.
        num_predict=int(setting("OLLAMA_NUM_PREDICT")),
        # Keep the model loaded between questions to avoid a slow reload.
        keep_alive="30m",
    )


def get_embeddings() -> Embeddings:
    if get_provider() == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=embed_model_name(), api_key=os.getenv("OPENAI_API_KEY"))

    from langchain_ollama import OllamaEmbeddings

    name = embed_model_name()
    embeddings = OllamaEmbeddings(model=name, base_url=setting("OLLAMA_BASE_URL"))
    prefixes = EMBED_PREFIXES.get(name.split(":")[0])
    return PrefixedEmbeddings(embeddings, *prefixes) if prefixes else embeddings


def _installed_ollama_models() -> set:
    from ollama import Client

    response = Client(host=setting("OLLAMA_BASE_URL"), timeout=10).list()
    return {model.model for model in response.models}


def check_models() -> Optional[str]:
    """Return a message explaining how to fix the setup, or None if it is ready."""
    if get_provider() == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            return "Set OPENAI_API_KEY in your .env, or set MODEL_PROVIDER=local."
        return None

    wanted = [chat_model_name(), embed_model_name()]
    cloud = [name for name in wanted if name.endswith(("-cloud", ":cloud"))]
    if cloud:
        return f"{cloud[0]} is an Ollama cloud model. Choose a downloaded model to stay local."
    try:
        installed = _installed_ollama_models()
    except Exception:
        return "Ollama is not running. Start the Ollama app, then reload this page."
    missing = [
        name for name in wanted if (name if ":" in name else f"{name}:latest") not in installed
    ]
    if missing:
        return "Download the missing model(s): " + "  ".join(f"`ollama pull {n}`" for n in missing)
    return None
