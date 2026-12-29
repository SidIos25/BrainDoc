import os
import tempfile
from typing import List, Tuple

from langchain_community.document_loaders import (
    PyPDFLoader,
    PDFPlumberLoader,
    PyMuPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(uploaded_files, chunk_size: int = 700) -> Tuple[List, List[str]]:
    all_docs = []
    load_errors = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=100)

    for uploaded_file in uploaded_files:
        suffix = os.path.splitext(uploaded_file.name)[1].lower()
        tmp_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name

            if suffix == ".pdf":
                docs = []
                failures = []

                # Try each parser in turn; report failures only if none of them work.
                for loader in (PyPDFLoader, PDFPlumberLoader, PyMuPDFLoader):
                    try:
                        docs = splitter.split_documents(loader(tmp_path).load())
                    except Exception as exc:
                        failures.append(str(exc))
                    if docs:
                        break

                if not docs:
                    reason = f" ({failures[0]})" if failures else ""
                    load_errors.append(
                        f"{uploaded_file.name}: no readable text found; "
                        f"PDF may be damaged or scanned/image-only{reason}"
                    )
                    continue

            elif suffix == ".docx":
                pages = Docx2txtLoader(tmp_path).load()
                docs = splitter.split_documents(pages)
            elif suffix == ".txt":
                pages = TextLoader(tmp_path, autodetect_encoding=True).load()
                docs = splitter.split_documents(pages)
            else:
                load_errors.append(f"Unsupported file type for {uploaded_file.name}")
                continue

            if not docs:
                load_errors.append(f"{uploaded_file.name}: no readable content found")
                continue

            # Use original uploaded filename instead of temporary paths in metadata.
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name

            all_docs.extend(docs)
        except Exception as exc:  # keep user-facing failures visible without crashing
            load_errors.append(f"{uploaded_file.name}: {exc}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    load_errors.append(f"Could not remove temp file for {uploaded_file.name}")

    return all_docs, load_errors
