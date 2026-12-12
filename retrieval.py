"""Retrieval layer: PDF pages -> chunks that remember their source -> FAISS index -> search.

Shared by the RAG baseline and by the agent's `search_docs` tool.

Build the index:
    python retrieval.py        # all pages of every PDF in data/financebench/pdfs
    python retrieval.py 10     # only the first 10 pages of each PDF (quick test index)
"""
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader

ROOT = Path(__file__).resolve().parent
PDF_DIR = ROOT / "data" / "financebench" / "pdfs"
INDEX_DIR = ROOT / "data" / "index"
STATE_FILE = "build_state.json"  # progress of the last build, stored next to the index

load_dotenv(ROOT / ".env")


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def load_pages(pdf_path: Path, max_pages: int | None = None) -> list[Document]:
    """One Document per PDF page. The metadata records where the text comes from."""
    pages = []
    for number, page in enumerate(PdfReader(str(pdf_path)).pages):
        if max_pages is not None and number >= max_pages:
            break
        text = page.extract_text() or ""
        if text.strip():
            # "page" is the 0-based position in the PDF, the same convention
            # as FinanceBench's evidence_page_num, so the two can be compared.
            pages.append(Document(page_content=text, metadata={"source": pdf_path.stem, "page": number}))
    return pages


def split_pages(pages: list[Document]) -> list[Document]:
    """Cut pages into chunks. Every chunk inherits the metadata of its page."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(pages)


def build_index(
    pdf_paths: list[Path],
    index_dir: Path = INDEX_DIR,
    max_pages: int | None = None,
    batch_size: int = 90,
    pause: float = 61.0,
) -> int:
    """Embed every chunk and save the FAISS index. Returns the number of chunks."""
    chunks = []
    for pdf_path in pdf_paths:
        chunks.extend(split_pages(load_pages(pdf_path, max_pages)))

    embeddings = get_embeddings()
    index, done = _resume(index_dir, len(chunks))
    # The free tier allows 100 embedding requests per minute, and every chunk
    # counts as one request: so 90 chunks per batch, then wait a minute.
    for start in range(done, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        index = _add_batch(index, batch, embeddings)
        done = min(start + batch_size, len(chunks))
        # Save after every batch: if a quota stops the build, the next run
        # picks up here instead of paying for the same embeddings again.
        index.save_local(str(index_dir))
        (index_dir / STATE_FILE).write_text(json.dumps({"total": len(chunks), "done": done}))
        print(f"embedded {done}/{len(chunks)} chunks", flush=True)
        if done < len(chunks):
            time.sleep(pause)

    return len(chunks)


def _resume(index_dir: Path, total: int) -> tuple[FAISS | None, int]:
    """Continue an interrupted build of the same corpus, otherwise start from scratch."""
    state_path = index_dir / STATE_FILE
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["total"] == total and state["done"] > 0:
            print(f"resuming at chunk {state['done']}/{total}", flush=True)
            return load_index(index_dir), state["done"]
    return None, 0


def _add_batch(index: FAISS | None, batch: list[Document], embeddings, retries: int = 3) -> FAISS:
    """Embed one batch and add it to the index; wait and retry if the quota is hit."""
    for attempt in range(retries + 1):
        try:
            if index is None:
                return FAISS.from_documents(batch, embeddings)
            index.add_documents(batch)
            return index
        except Exception as error:
            if "RESOURCE_EXHAUSTED" not in str(error) or attempt == retries:
                raise
            print("quota reached, waiting 60 s before retrying...", flush=True)
            time.sleep(60)


def load_index(index_dir: Path = INDEX_DIR) -> FAISS:
    # The index stores its texts in a pickle file. Unpickling can run arbitrary
    # code, so only ever load an index you built yourself.
    return FAISS.load_local(str(index_dir), get_embeddings(), allow_dangerous_deserialization=True)


def search(query: str, k: int = 4, index: FAISS | None = None) -> list[dict]:
    """Return the k chunks closest to the query, each with its source, best match first.

    Example:
        [{"text": "...", "source": "AMD_2022_10K", "page": 12, "score": 0.41}, ...]

    The score is a distance: the smaller it is, the closer the chunk.
    Pass an already loaded `index` to avoid reading it from disk on every call.
    """
    if index is None:
        index = load_index()

    results = []
    for doc, distance in index.similarity_search_with_score(query, k=k):
        results.append(
            {
                "text": doc.page_content,
                "source": doc.metadata["source"],
                "page": doc.metadata["page"],
                # FAISS returns a numpy float32; a plain float can be turned into JSON.
                "score": float(distance),
            }
        )
    return results


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    total = build_index(sorted(PDF_DIR.glob("*.pdf")), max_pages=limit)
    print(f"index saved to {INDEX_DIR} ({total} chunks)")
