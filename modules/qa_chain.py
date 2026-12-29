from langchain_core.messages import HumanMessage, SystemMessage

from modules.domain_prompts import build_system_prompt

HISTORY_TURNS = 3


def source_label(doc) -> str:
    metadata = getattr(doc, "metadata", {}) or {}
    label = metadata.get("source", "document")
    page = metadata.get("page")
    # PDF loaders count pages from 0.
    return f"{label}, page {page + 1}" if isinstance(page, int) else label


def format_passages(docs, start: int = 1, max_chars_per_doc: int = 1800) -> str:
    return "\n\n".join(
        f"[{number}] ({source_label(doc)})\n{doc.page_content[:max_chars_per_doc]}"
        for number, doc in enumerate(docs, start)
    )


class SimpleQAChain:
    def __init__(
        self,
        retriever,
        llm,
        domain,
        max_source_docs: int = 5,
        max_context_chars_per_doc: int = 1800,
    ):
        self.retriever = retriever
        self.llm = llm
        self.system_prompt = build_system_prompt(domain)
        self.max_source_docs = max(1, int(max_source_docs))
        self.max_context_chars_per_doc = max(200, int(max_context_chars_per_doc))

    def standalone_question(self, question: str, history) -> str:
        """Rewrite a follow-up so that it can be searched without the conversation."""
        if not history:
            return question
        turns = "\n".join(
            f"User: {q}\nAssistant: {a[:500]}" for q, a in history[-HISTORY_TURNS:]
        )
        messages = [
            SystemMessage(
                content="Rewrite the last question so it makes sense on its own, using the "
                "conversation for names and references. If it already does, repeat it "
                "unchanged. Reply with the question only."
            ),
            HumanMessage(content=f"Conversation:\n{turns}\n\nLast question: {question}"),
        ]
        rewritten = self.llm.invoke(messages).content.strip()
        return rewritten or question

    def prepare(self, question: str, history=None):
        """Retrieve passages and build the prompt. Returns (messages, sources)."""
        query = self.standalone_question(question, history)
        docs = list(self.retriever.invoke(query) or [])[: self.max_source_docs]
        context = (
            format_passages(docs, max_chars_per_doc=self.max_context_chars_per_doc)
            if docs
            else "No relevant context found."
        )
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
        ]
        return messages, docs

    def stream(self, messages):
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content

    def run(self, question: str, history=None) -> dict:
        messages, docs = self.prepare(question, history)
        return {"answer": "".join(self.stream(messages)), "sources": docs}
