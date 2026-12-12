"""Retrieval layer: PDF pages -> chunks that remember their source -> FAISS index -> search.

Works on any set of PDFs. Shared by the RAG baseline and by the agent's
`search_docs` tool.

    python retrieval.py                       # index every PDF of data/financebench/pdfs
    python retrieval.py --max-pages 10        # only the first 10 pages of each PDF (quick test index)
    python retrieval.py --catalog-only        # rewrite the catalogue of an existing index
    python retrieval.py --pdf-dir my/pdfs --index-dir my/index
"""
import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader

from config import GOOGLE_API_KEY, MODEL, ROOT

PDF_DIR = ROOT / "data" / "financebench" / "pdfs"
INDEX_DIR = ROOT / "data" / "index"
STATE_FILE = "build_state.json"  # progress of the last build, stored next to the index
CATALOG_FILE = "catalog.json"  # what the index contains, stored next to the index

# The free tier allows 100 embedding requests per minute, and every chunk
# counts as one request: so 90 chunks per batch, then wait a minute.
BATCH_SIZE = 90
PAUSE_SECONDS = 61.0

SUMMARY_PROMPT = """Here is the beginning of a document. In ONE sentence of at most 30 words, say what kind \
of document it is and what it covers, so that a reader can decide whether to search in it.

{text}"""


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=GOOGLE_API_KEY)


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
    batch_size: int = BATCH_SIZE,
    pause: float = PAUSE_SECONDS,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Embed every chunk, save the FAISS index and its catalogue. Returns the number of chunks.

    `on_progress(done, total)` is called before the first batch and after each
    one, so that an interface can show how far the build is.
    """
    documents = {pdf_path: load_pages(pdf_path, max_pages) for pdf_path in pdf_paths}
    chunks = [chunk for pages in documents.values() for chunk in split_pages(pages)]
    if not chunks:
        # Scanned PDFs are images: there is no text to extract without OCR.
        raise ValueError("no text could be extracted from these documents")

    embeddings = get_embeddings()
    index, done = _resume(index_dir, len(chunks))
    if on_progress:
        on_progress(done, len(chunks))
    for start in range(done, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        index = _add_batch(index, batch, embeddings)
        done = min(start + batch_size, len(chunks))
        # Save after every batch: if a quota stops the build, the next run
        # picks up here instead of paying for the same embeddings again.
        index.save_local(str(index_dir))
        (index_dir / STATE_FILE).write_text(json.dumps({"total": len(chunks), "done": done}))
        print(f"embedded {done}/{len(chunks)} chunks", flush=True)
        if on_progress:
            on_progress(done, len(chunks))
        if done < len(chunks):
            time.sleep(pause)

    write_catalog(documents, index_dir)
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


# --- The catalogue --------------------------------------------------------------------
def write_catalog(documents: dict[Path, list[Document]], index_dir: Path = INDEX_DIR) -> list[dict]:
    """Describe what the index contains: one entry per document, with a one-sentence summary.

    The agent's model cannot see the index. This catalogue is turned into the
    description of the search tool, and that description is the only thing the
    model has to decide whether a question can be answered from the documents.
    """
    model = ChatGoogleGenerativeAI(model=MODEL, google_api_key=GOOGLE_API_KEY)
    catalog = []
    for pdf_path, pages in documents.items():
        beginning = "\n".join(page.page_content for page in pages[:3])[:4000]
        try:
            summary = model.invoke(SUMMARY_PROMPT.format(text=beginning)).text
        except Exception as error:  # quota, network: the index is still usable without a summary
            print(f"no summary for {pdf_path.stem}: {type(error).__name__}", flush=True)
            summary = "no summary available"
        # The summary is written from the document's own text and ends up inside
        # the agent's prompt. Keep it to one short line, so a document cannot
        # smuggle a long list of instructions into the tool description.
        summary = " ".join(summary.split())[:300]
        catalog.append({"source": pdf_path.stem, "pages": len(pages), "summary": summary})

    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / CATALOG_FILE).write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    return catalog


def load_catalog(index_dir: Path = INDEX_DIR) -> list[dict]:
    path = index_dir / CATALOG_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


# --- Loading and searching --------------------------------------------------------------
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--max-pages", type=int)
    parser.add_argument("--catalog-only", action="store_true")
    args = parser.parse_args()

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if args.catalog_only:
        catalog = write_catalog({pdf: load_pages(pdf, args.max_pages) for pdf in pdfs}, args.index_dir)
        print(json.dumps(catalog, indent=2, ensure_ascii=False))
    else:
        total = build_index(pdfs, args.index_dir, max_pages=args.max_pages)
        print(f"index saved to {args.index_dir} ({total} chunks)")
