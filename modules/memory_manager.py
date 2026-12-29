import json
import os
import pickle
from typing import List

HISTORY_PATH = "chat_history.json"
# Written by version 1; read once and left in place.
LEGACY_HISTORY_PATH = "chat_history.pkl"
MAX_HISTORY_ITEMS = 200


def _normalize_history(raw_history) -> List[dict]:
    """Keep only entries with a string question and answer."""
    if not isinstance(raw_history, list):
        return []
    normalized = []
    for item in raw_history:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            item = {"question": item[0], "answer": item[1]}
        if (
            isinstance(item, dict)
            and isinstance(item.get("question"), str)
            and isinstance(item.get("answer"), str)
        ):
            sources = item.get("sources")
            normalized.append(
                {
                    "question": item["question"],
                    "answer": item["answer"],
                    "domain": item.get("domain") or "",
                    "sources": sources if isinstance(sources, list) else [],
                }
            )
    return normalized


def load_chat_history() -> List[dict]:
    try:
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH, encoding="utf-8") as f:
                return _normalize_history(json.load(f))[-MAX_HISTORY_ITEMS:]
        if os.path.exists(LEGACY_HISTORY_PATH):
            with open(LEGACY_HISTORY_PATH, "rb") as f:
                history = _normalize_history(pickle.load(f))[-MAX_HISTORY_ITEMS:]
            save_chat_history(history)
            return history
    except Exception:
        # Corrupted history should not break app startup.
        return []
    return []


def save_chat_history(history) -> None:
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history[-MAX_HISTORY_ITEMS:], f, ensure_ascii=False, indent=2)
