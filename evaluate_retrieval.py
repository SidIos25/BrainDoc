"""Run the labeled retrieval benchmark against the BrainDoc sample documents."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv

from modules.evaluation import evaluate_answers, evaluate_retriever
from modules.embedder import create_vectorstore
from modules.file_loader import load_documents
from modules.llm import (
    check_models,
    embed_model_name,
    get_chat_model,
    get_embeddings,
)
from modules.qa_chain import SimpleQAChain

PROJECT_ROOT = Path(__file__).resolve().parent


def _read_uploaded_file(path: Path):
    return SimpleNamespace(name=path.name, read=path.read_bytes)


def resolve_default_path(path: Path | None, default_name: str) -> Path:
    """Resolve an omitted CLI path from the project root."""
    return path if path is not None else PROJECT_ROOT / default_name


def validate_test_cases(test_cases: Any, available_sources: set[str] | None = None) -> None:
    """Validate benchmark cases and optionally ensure labels match indexed files."""
    if not isinstance(test_cases, list) or not test_cases:
        raise ValueError("dataset must be a non-empty list")

    for index, case in enumerate(test_cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(f"dataset case {index} must be an object")
        question = case.get("question")
        sources = case.get("relevant_sources")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"dataset case {index} must have a non-empty question")
        if not isinstance(sources, list) or any(
            not isinstance(source, str) or not source.strip() for source in sources
        ):
            raise ValueError(
                f"dataset case {index} must have a list of non-empty relevant_sources"
            )
        if available_sources is not None:
            unknown_sources = set(sources) - available_sources
            if unknown_sources:
                unknown = ", ".join(sorted(unknown_sources))
                raise ValueError(
                    f"dataset case {index} references unknown source(s): {unknown}"
                )


def load_test_cases(dataset_path: Path) -> list[dict[str, Any]]:
    """Load and validate the benchmark JSON before any embeddings are created."""
    try:
        with dataset_path.open(encoding="utf-8") as dataset_file:
            test_cases = json.load(dataset_file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in dataset {dataset_path}: {exc.msg}") from exc

    validate_test_cases(test_cases)
    return test_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="JSON file containing question and relevant_sources fields",
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[1, 3, 5],
        help="K values to report (default: 1 3 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the JSON report",
    )
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument(
        "--answers",
        action="store_true",
        help="Also generate and score answers (slow with local models)",
    )
    args = parser.parse_args()

    load_dotenv()
    problem = check_models()
    if problem:
        raise SystemExit(problem)

    dataset_path = resolve_default_path(args.dataset, "evaluation_dataset.json")
    try:
        test_cases = load_test_cases(dataset_path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Could not load evaluation dataset: {exc}") from exc

    sample_dir = PROJECT_ROOT / "samples"
    benchmark_paths = sorted(sample_dir.glob("*.txt"))
    available_sources = {path.name for path in benchmark_paths}
    try:
        validate_test_cases(test_cases, available_sources)
    except ValueError as exc:
        raise SystemExit(f"Invalid evaluation dataset: {exc}") from exc
    if not benchmark_paths:
        raise SystemExit(f"No .txt benchmark documents found in {sample_dir}.")

    documents, load_errors = load_documents(
        [_read_uploaded_file(path) for path in benchmark_paths], chunk_size=args.chunk_size
    )
    if load_errors:
        raise SystemExit("Could not load benchmark documents:\n" + "\n".join(load_errors))
    retriever, embed_errors = create_vectorstore(
        documents, get_embeddings(), k=max([5, *args.k])
    )
    if embed_errors or retriever is None:
        details = "\n".join(embed_errors) or "No retriever was created."
        raise SystemExit("Could not create benchmark retriever:\n" + details)

    try:
        report = evaluate_retriever(retriever, test_cases, args.k)
    except ValueError as exc:
        raise SystemExit(f"Invalid evaluation options: {exc}") from exc
    results = {str(k): metrics for k, metrics in report.items()}
    results["settings"] = {"embedding_model": embed_model_name(), "chunk_size": args.chunk_size}
    if args.answers:
        chain = SimpleQAChain(retriever, get_chat_model(), "Education")
        results["answers"] = evaluate_answers(lambda q: chain.run(q)["answer"], test_cases)
    rendered = json.dumps(results, indent=2)
    print(rendered)
    if args.output:
        try:
            args.output.write_text(rendered + "\n", encoding="utf-8")
        except OSError as exc:
            raise SystemExit(f"Could not write evaluation report: {exc}") from exc


if __name__ == "__main__":
    main()
