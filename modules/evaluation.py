"""Offline retrieval evaluation metrics for BrainDoc."""

from hashlib import sha256
from math import log2
from typing import Iterable, Mapping, Sequence


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Return the fraction of unique top-k results that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive")
    top_k = list(dict.fromkeys(retrieved[:k]))
    return sum(item in relevant for item in top_k) / k


def _recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    return len(top_k & relevant) / len(relevant)


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _mrr_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant:
            return 1 / rank
    return 0.0


def _ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    gains = [int(item in relevant) for item in retrieved[:k]]
    dcg = sum(gain / log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal_hits = min(k, len(relevant))
    idcg = sum(1 / log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def _source_id(document, index: int) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    source = metadata.get("source")
    if source:
        return str(source)
    content = getattr(document, "page_content", "") or ""
    if content:
        return f"document-{index}-{sha256(content.encode('utf-8')).hexdigest()[:12]}"
    return f"document-{index}"


def _retrieve(retriever, question: str) -> list:
    if hasattr(retriever, "get_relevant_documents"):
        documents = retriever.get_relevant_documents(question)
    elif hasattr(retriever, "invoke"):
        documents = retriever.invoke(question)
    else:
        raise TypeError("retriever must provide invoke or get_relevant_documents")
    if documents is None:
        return []
    if hasattr(documents, "page_content"):
        return [documents]
    return list(documents)


def evaluate_retriever(
    retriever,
    test_cases: Iterable[Mapping[str, object]],
    ks: Sequence[int] = (1, 3, 5),
) -> dict[int, dict[str, float]]:
    """Evaluate a retriever against cases containing question and relevant_sources.

    Sources are deduplicated by source metadata before ranking metrics are calculated.
    """
    normalized_ks = sorted(set(ks))
    if not normalized_ks or any(k <= 0 for k in normalized_ks):
        raise ValueError("k must be positive")

    totals = {
        k: {metric: 0.0 for metric in ("precision", "recall", "f1", "hit_rate", "mrr", "ndcg")}
        for k in normalized_ks
    }
    case_count = 0
    snippet_totals = {k: 0.0 for k in normalized_ks}
    snippet_cases = 0

    for case in test_cases:
        # Unanswerable questions have nothing to retrieve.
        if case.get("answerable") is False:
            continue
        question = case.get("question")
        relevant = {str(source) for source in case.get("relevant_sources", [])}
        if not isinstance(question, str) or not question.strip():
            raise ValueError("each test case must have a non-empty question")

        documents = _retrieve(retriever, question)
        retrieved = list(
            dict.fromkeys(
                _source_id(document, index) for index, document in enumerate(documents)
            )
        )
        case_count += 1

        # File-level metrics cannot show chunk quality, so also look for the text itself.
        snippets = [str(s).lower() for s in case.get("expected_snippets", [])]
        if snippets:
            snippet_cases += 1
            for k in normalized_ks:
                text = "\n".join(
                    getattr(d, "page_content", "") for d in documents[:k]
                ).lower()
                snippet_totals[k] += sum(s in text for s in snippets) / len(snippets)
        for k in normalized_ks:
            precision = precision_at_k(retrieved, relevant, k)
            recall = _recall_at_k(retrieved, relevant, k)
            totals[k]["precision"] += precision
            totals[k]["recall"] += recall
            totals[k]["f1"] += _f1(precision, recall)
            totals[k]["hit_rate"] += float(bool(set(retrieved[:k]) & relevant))
            totals[k]["mrr"] += _mrr_at_k(retrieved, relevant, k)
            totals[k]["ndcg"] += _ndcg_at_k(retrieved, relevant, k)

    if case_count:
        for metrics in totals.values():
            for metric in metrics:
                metrics[metric] /= case_count
    if snippet_cases:
        for k in normalized_ks:
            totals[k]["snippet_recall"] = snippet_totals[k] / snippet_cases
    return totals


def evaluate_answers(answer_fn, test_cases: Iterable[Mapping[str, object]]) -> dict:
    """Score generated answers: expected text present, and unanswerable questions refused."""
    found, refused = [], []
    for case in test_cases:
        answer = answer_fn(case["question"]).lower().replace(",", "")
        if case.get("answerable") is False:
            refused.append(float("not found in your documents" in answer))
        elif case.get("expected_snippets"):
            snippets = [str(s).lower().replace(",", "") for s in case["expected_snippets"]]
            found.append(sum(s in answer for s in snippets) / len(snippets))
    return {
        "answer_contains_expected": sum(found) / len(found) if found else None,
        "unanswerable_refused": sum(refused) / len(refused) if refused else None,
    }
