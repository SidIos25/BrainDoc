from types import SimpleNamespace
from math import log2

import pytest

from evaluate_retrieval import load_test_cases, resolve_default_path, validate_test_cases
from modules.evaluation import evaluate_retriever, precision_at_k


def _doc(source: str):
    return SimpleNamespace(page_content=f"content from {source}", metadata={"source": source})


class FakeRetriever:
    def __init__(self, documents):
        self.documents = documents

    def invoke(self, question):
        return self.documents


class LegacyRetriever:
    def get_relevant_documents(self, question):
        return [_doc("finance.txt")]


def test_precision_at_k_counts_relevant_unique_sources():
    assert precision_at_k(["finance.txt", "health.txt"], {"finance.txt"}, 2) == 0.5


def test_evaluate_retriever_reports_ranked_metrics():
    retriever = FakeRetriever(
        [_doc("wrong.txt"), _doc("finance.txt"), _doc("finance.txt"), _doc("other.txt")]
    )
    report = evaluate_retriever(
        retriever,
        [{"question": "revenue?", "relevant_sources": ["finance.txt"]}],
        ks=(1, 3),
    )

    assert report[1]["precision"] == 0.0
    assert report[1]["recall"] == 0.0
    assert report[1]["hit_rate"] == 0.0
    assert report[3]["precision"] == pytest.approx(1 / 3)
    assert report[3]["recall"] == 1.0
    assert report[3]["f1"] == pytest.approx(0.5)
    assert report[3]["mrr"] == pytest.approx(0.5)
    assert report[3]["ndcg"] == pytest.approx(1 / log2(3))


def test_evaluate_retriever_rejects_invalid_k():
    with pytest.raises(ValueError, match="positive"):
        evaluate_retriever(FakeRetriever([]), [], ks=(0,))


def test_evaluate_retriever_supports_legacy_retriever_interface():
    report = evaluate_retriever(
        LegacyRetriever(),
        [{"question": "revenue?", "relevant_sources": ["finance.txt"]}],
        ks=(1,),
    )

    assert report[1]["hit_rate"] == 1.0


def test_default_path_is_relative_to_runner_file():
    assert resolve_default_path(None, "evaluation_dataset.json").name == "evaluation_dataset.json"
    assert resolve_default_path(None, "evaluation_dataset.json").parent.name == "BrainDoc"


def test_load_test_cases_rejects_invalid_shape(tmp_path):
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text('{"question": "missing list"}', encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty list"):
        load_test_cases(dataset_path)


def test_validate_test_cases_rejects_unknown_sources():
    cases = [{"question": "What?", "relevant_sources": ["missing.txt"]}]

    with pytest.raises(ValueError, match="missing.txt"):
        validate_test_cases(cases, {"known.txt"})


def test_validate_test_cases_rejects_invalid_relevant_sources():
    cases = [{"question": "What?", "relevant_sources": [""]}]

    with pytest.raises(ValueError, match="relevant_sources"):
        validate_test_cases(cases)
