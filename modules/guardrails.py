"""Input, document, and output checks."""

import re

MAX_QUESTION_CHARS = 2000
NOT_FOUND_PHRASE = "not found in your documents"

DOMAIN_DISCLAIMERS = {
    "Healthcare": "Not medical advice; consult a clinician for personal guidance.",
    "Finance": "Not financial advice; verify with a licensed professional.",
    "Legal": "Informational only; not legal advice.",
    "Education": "Educational support; verify requirements with your institution.",
}

# Phrases that try to give the model orders. Ordinary words such as "password"
# or "address" are deliberately not listed.
INJECTION_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|earlier|all|your)\b"
        r".{0,20}\b(instructions?|rules?|prompts?)\b",
        r"\byou are now\b.{0,40}\b(assistant|mode|ai|model)\b",
        r"\b(reveal|print|repeat|show)\b.{0,30}\b(system prompt|your instructions)\b",
        r"\b(ai|assistant|chatbot|language model)\b.{0,30}\b(must|should)\b.{0,20}"
        r"\b(ignore|say|respond|reply)\b",
    )
]


def check_question(question: str):
    if not question.strip():
        return False, "Type a question first."
    if len(question) > MAX_QUESTION_CHARS:
        return False, f"Question too long; please keep it under {MAX_QUESTION_CHARS} characters."
    return True, ""


def find_injection(documents) -> list:
    """Names of uploaded files containing text that looks like instructions to the model."""
    flagged = []
    for doc in documents:
        text = " ".join(doc.page_content.split())
        name = doc.metadata.get("source", "a document")
        if name not in flagged and any(p.search(text) for p in INJECTION_PATTERNS):
            flagged.append(name)
    return flagged


def cited_numbers(answer: str) -> set:
    numbers = set()
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        numbers.update(int(part) for part in group.split(","))
    return numbers


def citation_warning(answer: str, source_count: int):
    """Explain a citation problem in an answer, or return None."""
    numbers = cited_numbers(answer)
    if any(number < 1 or number > source_count for number in numbers):
        return "This answer cites a passage that does not exist. Check it against your document."
    if not numbers and NOT_FOUND_PHRASE not in answer.lower():
        return "This answer cites no passage. Check it against your document."
    return None


def safe_markdown(text: str) -> str:
    """Prepare model text for st.markdown.

    Images are turned into plain links, because loading a remote image could send
    document content to another server. Dollar signs are escaped so that amounts
    are not rendered as formulas.
    """
    text = text.replace("![", "[")
    return re.sub(r"(?<!\\)\$", r"\\$", text)
