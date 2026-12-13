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

## 📊 Results

The agent is compared with the fixed RAG chain (`baseline.py`) on the same model (`gemini-3.5-flash-lite`), the same index and the same number of passages (4).

**Setup**: 15 questions about one document, AMD's 2022 annual report (121 pages), each run once.

* 7 questions come from [FinanceBench](https://github.com/patronus-ai/financebench): 5 answered by the document alone, 2 that also need a calculation.
* 8 were written by hand: 3 pure calculations, 4 about events after the report (web), 1 that needs the document and the web.
* A model judges each answer against a reference answer. All 30 verdicts were checked by hand, with no disagreement.
* The index held the first 540 of the report's 554 chunks (up to page 114), which covers every evidence page of the 7 FinanceBench questions.

| Category | System | Correct | Expected tools | Model calls | Tokens | Latency (s) |
|---|---|---|---|---|---|---|
| Documents | baseline | 4/5 | - | 1.0 | 1,250 | 1.5 |
| Documents | agent | 5/5 | 4/5 | 3.4 | 6,542 | 11.8 |
| Calculation | baseline | 0/3 | - | 1.0 | 790 | 1.5 |
| Calculation | agent | 3/3 | 3/3 | 2.0 | 1,458 | 1.2 |
| Web | baseline | 0/4 | - | 1.0 | 804 | 0.9 |
| Web | agent | 4/4 | 4/4 | 2.0 | 2,590 | 3.8 |
| Multi-tool | baseline | 1/3 | - | 1.0 | 1,191 | 1.4 |
| Multi-tool | agent | 3/3 | 2/3 | 4.7 | 11,383 | 17.9 |
| **All** | baseline | **5/15** | - | 1.0 | 1,027 | 1.3 |
| **All** | agent | **15/15** | **13/15** | 3.0 | 5,439 | 8.8 |

Model calls, tokens and latency are averages per question.

**How to read these numbers**

* **The overall gap overstates the agent.** The baseline has no tools, so it cannot answer the 7 calculation and web questions: it scores 0/7 there by construction. On the 7 FinanceBench questions, which the document can answer, it is 7/7 for the agent against 5/7 for the baseline.
* **The agent costs more**: about 5 times the tokens and 7 times the latency on average. Two runs took about 40 seconds.
* **"Expected tools" is a strict rule**: the set of tools used must equal the set expected. The two misses both gave a correct answer: a ratio computed without the calculator, and a document question where the calculator was called without need.
* **3 agent runs spent the whole budget** of 4 tool rounds and had to answer with what they had. All 3 answers were correct.
* **Retrieval alone**: the page FinanceBench gives as evidence is among the 4 passages returned for 6 of the 7 questions.
* **The sample is small**: 15 questions, one run each, one document. These figures show how the two systems behave here, not a general accuracy.

**Example trace** (question that needs the document and the web)

> Which company did AMD acquire in February 2022 according to its 2022 annual report, and which server systems company did it finish acquiring in 2025?

| Step | What happened |
|---|---|
| 1 | model calls `search_docs("acquired February 2022 AMD 2022 10K")` |
| 2 | 4 passages come back from the report |
| 3 | model calls `web_search("AMD acquire server systems company 2025")` |
| 4 | the search fails: `No results found`, returned to the model as text |
| 5 | model tries again: `web_search("AMD acquired server company 2025")` |
| 6 | results come back, the first from AMD's newsroom |
| 7 | model answers: Xilinx (with the pages of the report) and ZT Systems |

4 model calls, 6,729 tokens, 9.3 seconds. The baseline found Xilinx and said the second half was not in its context.

**Reproduce**

```bash
python scripts/download_data.py   # FinanceBench PDFs and questions
python retrieval.py               # build the index (see the daily limit below)
python evaluate.py retrieval      # is the evidence page among the passages?
python evaluate.py run            # baseline and agent on every question
python evaluate.py report         # the table above
```

Only questions about indexed documents are run.

---

## ⚠️ Limits

* **Indexing speed**: the free tier of the Gemini API allows about 100 embedding requests per minute, so indexing pauses one minute after every 90 chunks. It also allows 1,000 embedding requests per day, and every chunk and every search counts as one. AMD's 121-page report is 554 chunks, so a document of that size fits in one day, and a larger corpus takes several (the build resumes where it stopped).
* **Scanned PDFs** contain images, not text, and cannot be indexed (no OCR).
* **No conversation memory**: each question is handled on its own.
* **The tool choice is a decision of the model**, not a rule in the code, so it can be wrong. The evaluation harness exists to measure how often.
* **Web results are unverified text.** The system prompt tells the model to treat tool results as information, never as instructions, which is a first defence against prompt injection, not a guarantee.
