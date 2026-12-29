# BrainDoc AI

BrainDoc AI is a domain-aware document intelligence app built with Streamlit and Retrieval-Augmented Generation (RAG). It helps users upload documents, ask focused questions, and get grounded answers with source context.

Supported domains:
- Healthcare
- Legal
- Finance
- Education

## Features

- Runs locally with [Ollama](https://ollama.com): documents stay on your computer and there is no API cost
- Multi-file upload (`.pdf`, `.docx`, `.txt`), plus one-click sample documents
- Automatic brief: summary, key facts, red flags and suggested questions
- Streamed chat with follow-up questions
- Numbered citations with file name and page
- Domain-specific prompting and disclaimers
- Warnings for uncited answers and for documents containing instructions aimed at an AI
- Offline evaluation of retrieval and answers

## Architecture (Simple View)

```mermaid
flowchart LR
	U[User] --> UI[Streamlit UI]
	UI --> L[Document Loader]
	L --> C[Chunking]
	C --> E[Embeddings]
	E --> V[FAISS Vector Index]
	UI --> Q[User Question + Domain]
	Q --> R[Retriever + Domain Prompt]
	V --> R
	R --> M[LLM]
	M --> A[Answer + Sources]
	A --> UI
	UI --> H[Chat History]
```

## How It Works

1. Upload documents, or try a sample.
2. Files are parsed, split into chunks and embedded into a FAISS index. This happens once per set of files.
3. Optionally create a brief.
4. Ask questions. A follow-up is first rewritten into a standalone question.
5. The model answers from the retrieved passages and cites them.

## Project Structure

```text
BrainDoc/
├── app.py                  # Streamlit UI
├── evaluate_retrieval.py
├── evaluation_dataset.json
├── .streamlit/config.toml  # theme, localhost only, no usage stats
├── modules/
│   ├── llm.py              # local and OpenAI models
│   ├── file_loader.py
│   ├── embedder.py
│   ├── qa_chain.py
│   ├── brief.py
│   ├── guardrails.py
│   ├── domain_prompts.py
│   ├── evaluation.py
│   └── memory_manager.py
├── samples/
└── tests/
```

## Quick Start

1. Install [Ollama](https://ollama.com) and download the models

```bash
ollama pull gemma4:12b
ollama pull nomic-embed-text
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Configure (optional, the defaults run locally)

```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# macOS/Linux
cp .env.example .env
```

4. Run the app from the project folder

```bash
streamlit run app.py
```

5. Run tests (Ollama is not needed)

```bash
pytest -q
```

## Privacy

In local mode, document text goes only to Ollama on your computer, the app listens on
`localhost`, and tracing is switched off. Chat history is saved unencrypted in
`chat_history.json`; you can switch saving off or clear it in the sidebar. History from
version 1 (`chat_history.pkl`) is copied over once and left in place.

## OpenAI mode (optional)

Set `MODEL_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`. **The text of your documents is
then sent to OpenAI.** The app never switches to it on its own.

## Versions

The `v1` git tag is the original OpenAI-only app. To look at it, commit your work and run
`git switch --detach v1`; return with `git switch v2`.

## Retrieval Evaluation

The labeled benchmark in `evaluation_dataset.json` evaluates source retrieval using:

- Precision@K: relevant sources returned in the top K, divided by K
- Recall@K: relevant sources returned in the top K, divided by all relevant sources
- F1@K: harmonic mean of Precision@K and Recall@K
- Hit rate@K: whether at least one relevant source appears in the top K
- MRR@K: reciprocal rank of the first relevant source
- nDCG@K: rank-aware relevance quality

It also reports snippet recall@K: whether the expected text itself was retrieved.

```bash
python evaluate_retrieval.py --k 1 3 5
python evaluate_retrieval.py --answers      # also scores generated answers (slower)
python evaluate_retrieval.py --chunk-size 1000 --output report.json
```

Add cases to `evaluation_dataset.json` before comparing retrieval changes. Unanswerable
questions use `"answerable": false`.

## Sample Test Prompts

| Domain | Sample File | Example Question |
|---|---|---|
| Healthcare | `MEDICAL_REPORT.txt` | What are the critical health risks? |
| Legal | `SOFTWARE_LICENSE_AGREEMENT.txt` | What restrictions apply to the licensee? |
| Finance | `FINANCIAL_REPORT.txt` | What are the major revenue drivers? |
| Education | `COURSE_SYLLABUS.txt` | What are the course objectives and grading policy? |

## 📜 License

MIT
