"""The web interface: upload documents, then ask the agent.

    streamlit run main.py

Streamlit runs this whole file again from top to bottom at every interaction
(a click, a question). So anything that must survive a rerun is kept either in
st.session_state (per browser tab) or behind st.cache_resource (shared, built once).
"""
import hashlib
import math
import re
from pathlib import Path

import streamlit as st

import retrieval
from config import GOOGLE_API_KEY, MODEL, ROOT
from tools import build_tools

st.set_page_config("Document agent", page_icon=":scroll:")

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY is missing. Copy .env.example to .env and put your key in it.")
    st.stop()

import agent  # noqa: E402  after the key check, because importing it creates the model client

UPLOAD_DIR = ROOT / "data" / "uploads"


# --- Indexing the uploaded documents ------------------------------------------------
def save_uploads(files) -> Path:
    """Write the uploaded PDFs to a folder named after their content.

    The same documents always land in the same folder, so an index that is
    already built is reused instead of paying for the embeddings again, and an
    interrupted build resumes where it stopped.
    """
    files = sorted(files, key=lambda file: file.name)
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode("utf-8"))
        digest.update(file.getvalue())
    folder = UPLOAD_DIR / digest.hexdigest()[:12]
    (folder / "pdfs").mkdir(parents=True, exist_ok=True)
    for file in files:
        (folder / "pdfs" / safe_name(file.name)).write_bytes(file.getvalue())
    return folder


def safe_name(name: str) -> str:
    """A file name chosen by the user is untrusted: keep letters, digits, dot, dash, underscore.
    It also becomes the document's name in the catalogue, which the model reads."""
    stem = re.sub(r"[^\w.-]", "_", Path(name).stem)[:60]
    return f"{stem or 'document'}.pdf"


def minutes_left(done: int, total: int) -> int:
    """Each batch after the first one waits a minute for the free-tier quota."""
    batches = math.ceil((total - done) / retrieval.BATCH_SIZE)
    return batches if done else batches - 1


def index_uploads(files) -> Path:
    """Index the uploaded files and return the folder of their index."""
    folder = save_uploads(files)
    index_dir = folder / "index"
    # The catalogue is written last: if it exists, this index is complete.
    if retrieval.load_catalog(index_dir):
        return index_dir

    bar = st.progress(0.0, text="Reading the documents...")

    def show(done: int, total: int) -> None:
        wait = minutes_left(done, total)
        bar.progress(done / total, text=f"{done}/{total} passages indexed" + (f", about {wait} min left" if wait else ""))

    retrieval.build_index(sorted((folder / "pdfs").glob("*.pdf")), index_dir, on_progress=show)
    bar.empty()
    return index_dir


# --- The agent ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_agent(index_dir: str | None):
    """Build the tools and the graph once per set of documents, not at every rerun.
    The description of search_docs is generated here, from the catalogue of that index."""
    return agent.build_agent(build_tools(Path(index_dir) if index_dir else None))


def plain_dollars(text: str) -> str:
    """Streamlit reads a pair of $ as a formula, which garbles amounts such as "$5 and $7"."""
    return text.replace("$", "\\$")


def show_run(record: dict) -> None:
    """Display one run of the agent: the answer, what it cost, and every step it took."""
    if record["stopped"] == "error":
        st.error(f"The run failed: {record['error']}")
        return
    st.markdown(plain_dollars(record["answer"]) or "_No answer._")
    if record["stopped"] != "answered":
        st.warning("The agent reached its step limit, so this answer may be incomplete.")

    tools_used = ", ".join(record["tools_used"]) or "no tool"
    st.caption(
        f"Tools: {tools_used} · {record['model_calls']} model calls · "
        f"{record['input_tokens'] + record['output_tokens']} tokens · {record['latency_s']} s"
    )
    with st.expander("Steps"):
        for step in record["steps"]:
            if step["node"] == "tools":
                st.markdown(f"**{step['tool']}** returned {step['output_chars']} characters:")
                st.code(step["output"], language=None, wrap_lines=True)
            for call in step.get("tool_calls", []):
                st.markdown(f"The model calls **{call['tool']}** with `{call['args']}`")


# --- The page -----------------------------------------------------------------------
st.session_state.setdefault("index_dir", None)  # the documents of this browser tab
st.session_state.setdefault("history", [])  # the runs of this browser tab

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Index documents", disabled=not uploads):
        try:
            st.session_state.index_dir = str(index_uploads(uploads))
        except Exception as error:  # no text in the PDF, quota reached, network down...
            st.error(f"Indexing failed: {type(error).__name__}: {str(error)[:300]}")

    catalog = retrieval.load_catalog(Path(st.session_state.index_dir)) if st.session_state.index_dir else []
    if catalog:
        st.subheader("Indexed")
        for document in catalog:
            st.markdown(f"**{document['source']}** ({document['pages']} pages)")
            # This summary is what the model reads to decide whether to search the document.
            st.caption(document["summary"])
        if st.button("Remove documents"):
            st.session_state.index_dir = None
            st.rerun()
    else:
        st.info("No document indexed: the agent can only use the web and the calculator.")
    st.caption(f"Model: {MODEL}")
    st.caption("App created by Ilyas ettbti")

st.title("Document agent")
st.caption(
    "Ask a question. The agent decides by itself whether to search your documents, search the web or "
    "calculate. Each question is handled on its own: the agent does not remember the previous ones."
)

for past in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(plain_dollars(past["question"]))
    with st.chat_message("assistant"):
        show_run(past)

if question := st.chat_input("Ask a question"):
    with st.chat_message("user"):
        st.markdown(plain_dollars(question))
    with st.chat_message("assistant"):
        with st.spinner("Working..."):
            record = agent.run(question, verbose=False, graph=get_agent(st.session_state.index_dir))
        show_run(record)
    st.session_state.history.append(record)
