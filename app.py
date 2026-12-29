# app.py (Streamlit UI entry point)

from io import BytesIO
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from modules.brief import brief_to_markdown, generate_brief
from modules.domain_prompts import DOMAINS
from modules.embedder import create_vectorstore, files_key
from modules.file_loader import load_documents
from modules.guardrails import (
    DOMAIN_DISCLAIMERS,
    check_question,
    citation_warning,
    find_injection,
    safe_markdown,
)
from modules.llm import chat_model_name, check_models, get_chat_model, get_embeddings, get_provider
from modules.memory_manager import load_chat_history, save_chat_history
from modules.qa_chain import SimpleQAChain, source_label

SAMPLE_DIR = Path(__file__).resolve().parent / "samples"
SAMPLES = {
    "Healthcare": "MEDICAL_REPORT.txt",
    "Legal": "SOFTWARE_LICENSE_AGREEMENT.txt",
    "Finance": "FINANCIAL_REPORT.txt",
    "Education": "COURSE_SYLLABUS.txt",
}


class MemoryFile(BytesIO):
    """A file in memory with a name, which is all load_documents needs."""

    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name


def get_index(files):
    """Parse and embed only when the set of files changes."""
    key = files_key(files)
    index = st.session_state.get("index")
    if index and index["key"] == key:
        return index

    with st.spinner("Reading and indexing your documents..."):
        docs, load_errors = load_documents([MemoryFile(name, data) for name, data in files])
        retriever, embed_errors = None, []
        if docs:
            retriever, embed_errors = create_vectorstore(docs, get_embeddings())

    index = {
        "key": key,
        "docs": docs,
        "retriever": retriever,
        "errors": load_errors + embed_errors,
        "flagged": find_injection(docs),
    }
    st.session_state.index = index
    # A new set of documents starts a new conversation.
    st.session_state.turns = []
    st.session_state.briefs = {}
    return index


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for number, source in enumerate(sources, 1):
                st.text(f"[{number}] {source['label']}\n{source['text']}")


def show_answer(turn):
    with st.chat_message("user"):
        st.markdown(safe_markdown(turn["question"]))
    with st.chat_message("assistant"):
        st.markdown(safe_markdown(turn["answer"]))
        warning = citation_warning(turn["answer"], len(turn["sources"]))
        if warning:
            st.warning(warning)
        show_sources(turn["sources"])
        st.caption(DOMAIN_DISCLAIMERS.get(turn["domain"], ""))


def ask(question, index, domain, save_history):
    ok, reason = check_question(question)
    if not ok:
        st.warning(reason)
        return

    with st.chat_message("user"):
        st.markdown(safe_markdown(question))
    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            chain = SimpleQAChain(index["retriever"], get_chat_model(), domain)
            history = [(t["question"], t["answer"]) for t in st.session_state.turns]
            with st.spinner("Searching your documents..."):
                messages, docs = chain.prepare(question, history)
            placeholder.markdown("_Writing..._")
            answer = ""
            for piece in chain.stream(messages):
                answer += piece
                placeholder.markdown(safe_markdown(answer))
        except Exception as exc:
            placeholder.error(f"Could not generate an answer: {exc}")
            return

    turn = {
        "question": question,
        "answer": answer,
        "domain": domain,
        "sources": [{"label": source_label(d), "text": d.page_content} for d in docs],
    }
    st.session_state.turns.append(turn)
    if save_history:
        st.session_state.history.append(turn)
        save_chat_history(st.session_state.history)
    st.rerun()


def show_brief(index, domain):
    key = domain
    brief = st.session_state.briefs.get(key)

    if brief is None:
        st.markdown("#### Brief")
        st.caption("Summary, key facts, red flags and suggested questions. Can take a few minutes.")
        if not st.button(f"Create {domain.lower()} brief", type="primary"):
            return
        with st.status("Creating your brief...") as status:
            try:
                brief = generate_brief(
                    get_chat_model(),
                    index["docs"],
                    domain,
                    on_step=lambda message: status.update(label=message),
                )
            except Exception as exc:
                status.update(label=f"Could not create the brief: {exc}", state="error")
                return
        st.session_state.briefs[key] = brief
        st.rerun()

    docs = index["docs"]
    with st.expander(f"{domain} brief", expanded=not st.session_state.turns):
        if isinstance(brief, str):
            st.markdown(safe_markdown(brief))
        else:
            st.markdown(safe_markdown(brief.summary))
            for title, facts in (("Key facts", brief.key_facts), ("Red flags", brief.red_flags)):
                st.markdown(f"**{title}**")
                if not facts:
                    st.caption("None found.")
                for fact in facts:
                    where = f" _({source_label(docs[fact.source - 1])})_" if fact.source else ""
                    st.markdown(safe_markdown(f"- {fact.text}{where}"))
        st.download_button(
            "Download brief",
            brief_to_markdown(brief, docs, domain),
            file_name=f"{domain.lower()}-brief.md",
        )

    if not isinstance(brief, str) and brief.suggested_questions:
        st.caption("Try asking:")
        for number, question in enumerate(brief.suggested_questions):
            if st.button(question, key=f"suggested-{key}-{number}"):
                st.session_state.pending_question = question


def main():
    load_dotenv()
    st.set_page_config(page_title="BrainDoc AI - Document Intelligence", page_icon="🧠")

    st.session_state.setdefault("history", load_chat_history())
    st.session_state.setdefault("turns", [])
    st.session_state.setdefault("briefs", {})
    st.session_state.setdefault("sample", None)

    with st.sidebar:
        st.header("🧠 BrainDoc AI")
        domain = st.selectbox("Document domain", DOMAINS)
        uploaded = st.file_uploader(
            "Upload PDF, DOCX, or TXT files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
        if not uploaded:
            if st.button(f"Try a sample {domain.lower()} document"):
                st.session_state.sample = SAMPLES[domain]
            if st.session_state.sample:
                st.caption(f"Using sample: {st.session_state.sample}")
        else:
            st.session_state.sample = None

        st.divider()
        save_history = st.toggle("Save chat history", value=True)
        st.caption("History is stored unencrypted in this project folder.")
        if st.button("Clear history"):
            st.session_state.history = []
            st.session_state.turns = []
            save_chat_history([])

    st.title("BrainDoc AI")

    try:
        provider = get_provider()
        problem = check_models()
    except ValueError as exc:
        st.error(str(exc))
        return

    if provider == "local":
        st.caption(f"Local mode ({chat_model_name()}): your documents stay on this computer.")
    else:
        st.warning("OpenAI mode: the text of your documents is sent to OpenAI.")
    st.info(DOMAIN_DISCLAIMERS[domain])

    if problem:
        st.error(problem)
        return

    if uploaded:
        files = [(f.name, f.getvalue()) for f in uploaded]
    elif st.session_state.sample:
        path = SAMPLE_DIR / st.session_state.sample
        files = [(path.name, path.read_bytes())]
    else:
        st.markdown("Upload a document in the sidebar, or try a sample, to get started.")
        if st.session_state.history:
            st.markdown("#### Previous conversations")
            for turn in reversed(st.session_state.history):
                label = turn["question"][:90]
                with st.expander(label):
                    st.markdown(safe_markdown(turn["answer"]))
        return

    try:
        index = get_index(files)
    except Exception as exc:
        st.error(f"Could not index your documents: {exc}")
        return

    if index["errors"]:
        st.warning("Some content could not be processed:\n\n" + "\n\n".join(index["errors"]))
    if index["retriever"] is None:
        st.error("No documents were processed successfully.")
        return
    if index["flagged"]:
        st.warning(
            "These files contain text that reads like instructions to an AI, so check the "
            "answers carefully: " + ", ".join(index["flagged"])
        )
    st.caption(f"{len(files)} file(s), {len(index['docs'])} passages indexed.")

    show_brief(index, domain)

    for turn in st.session_state.turns:
        show_answer(turn)

    typed = st.chat_input("Ask about your documents...")
    question = typed or st.session_state.pop("pending_question", None)
    if question:
        ask(question, index, domain, save_history)


main()
