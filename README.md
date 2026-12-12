# 📚 Document Agent | Gemini, LangGraph & FAISS

Upload your PDF documents, then ask a question. A **tool-using agent** decides by itself, at every step, whether to search your documents, search the web or calculate, and answers with the document and page it used.

The project started as a fixed Retrieval-Augmented Generation (RAG) chain: retrieve once, then generate once. That chain is kept in `baseline.py` as the reference the agent is compared with.

---

## 🌟 What it does

* **Any documents**: nothing in the code is tied to a subject. At indexing time, a short catalogue of the uploaded documents is written (name, pages, a one-sentence summary), and the description of the search tool is generated from it.
* **Three tools**: `search_docs` (semantic search in your documents), `web_search` (DuckDuckGo), `calculator` (arithmetic, evaluated safely without `eval`).
* **The model chooses**: it reads the question and the tool descriptions, and asks for a tool or answers. It can chain several tools, for example find two figures in a document, then compute a ratio.
* **Bounded**: at most 4 rounds of tool calls, after which the model has to answer with what it has.
* **Traceable**: every run is recorded in `data/traces.jsonl` (tools called, arguments, tokens, latency), and the app shows the steps under each answer.

---

## 🏗️ How it works

**Indexing** (once per set of documents)
1. Text is extracted page by page with `PyPDF2`.
2. Pages are split into 1000-character chunks with a 200-character overlap. Each chunk remembers its document and page.
3. Chunks are embedded with `gemini-embedding-001` and stored in a local `FAISS` index.
4. A catalogue of the documents is written next to the index.

**Answering** (for each question)
1. The model receives the system prompt, the question and the descriptions of the tools.
2. It either asks for a tool call or writes the answer.
3. Our code runs the tool and sends the result back to the model.
4. Steps 2 and 3 repeat until the model answers or the budget is spent.

The loop is a small `LangGraph` graph with two nodes, `model` and `tools`.

| File | Role |
|---|---|
| `main.py` | Streamlit interface |
| `agent.py` | The graph, the step budget, the traces |
| `tools.py` | The three tools and their descriptions |
| `retrieval.py` | Extraction, chunking, index, catalogue, search |
| `baseline.py` | The fixed RAG chain used as reference |
| `evaluate.py`, `eval/` | Evaluation harness and question set |
| `scripts/download_data.py` | Downloads the evaluation corpus (FinanceBench) |

---

## 🛠️ Tech Stack

* **Language**: Python 3.10+ (developed on 3.12)
* **LLM**: Google Gemini (`gemini-3.5-flash-lite` by default, set `GEMINI_MODEL` to change it)
* **Agent**: LangGraph, LangChain (Core, Community, Google GenAI)
* **Vector DB**: FAISS
* **Web search**: DuckDuckGo (`ddgs`)
* **UI**: Streamlit

---

## 🚀 Getting Started

### 1. Prerequisites
* A Google AI Studio API Key (Get it [here](https://aistudio.google.com/))
* Python installed on your machine

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/ilyas978/treating_PDFssss_ettbt.git
cd treating_PDFssss_ettbt

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
Copy `.env.example` to `.env` and add your API key:

```
GOOGLE_API_KEY=your_api_key_here
```

The `.env` file is ignored by Git. Never commit it.

### 4. Run the app
```bash
streamlit run main.py
```

Upload one or more PDF files in the sidebar, click **Index documents**, then ask your questions. Without documents, the agent still works with the web and the calculator.

Uploaded files and their indexes are stored locally in `data/uploads/`, which is not versioned.

---

## ⚠️ Limits

* **Indexing speed**: the free tier of the Gemini API allows about 100 embedding requests per minute, so indexing pauses one minute after every 90 chunks. By that rule, a 20-page document is indexed in under a minute and a 500-page report in about twenty (an estimate from the batch size, not a measurement).
* **Scanned PDFs** contain images, not text, and cannot be indexed (no OCR).
* **No conversation memory**: each question is handled on its own.
* **The tool choice is a decision of the model**, not a rule in the code, so it can be wrong. The evaluation harness exists to measure how often.
* **Web results are unverified text.** The system prompt tells the model to treat tool results as information, never as instructions, which is a first defence against prompt injection, not a guarantee.
