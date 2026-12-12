"""The baseline: the original fixed RAG chain. Retrieve once, generate once.

No tools, no loop, exactly one model call per question. It uses the same model,
the same index and the same number of passages as the agent's search_docs tool,
so that a difference in results comes from the agent loop and nothing else.

Usage:
    python baseline.py "What are AMD's reportable segments?"
"""
import sys
import time

import retrieval
from agent import plain_model
from config import MODEL

INDEX = retrieval.load_index()  # the same index as the agent's search_docs tool

# Same instructions as the prompt in main.py.
PROMPT = """Answer the question as detailed as possible from the provided context.
If the answer is not in the provided context, say "answer is not available in the context".
Do not provide a wrong answer.

Context:
{context}

Question:
{question}

Answer:
"""


def run(question: str, verbose: bool = True) -> dict:
    """Answer one question. Returns a record with the same fields as agent.run()."""
    record = {
        "model": MODEL, "question": question, "answer": "", "stopped": "answered", "error": None,
        "tools_used": [], "model_calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0,
        "retrieved": [],
    }
    start = time.time()
    try:
        passages = retrieval.search(question, k=4, index=INDEX)  # step 1: always retrieve
        record["retrieved"] = [{"source": p["source"], "page": p["page"]} for p in passages]
        context = "\n\n".join(p["text"] for p in passages)
        response = plain_model.invoke(PROMPT.format(context=context, question=question))  # step 2: always generate
        usage = response.usage_metadata or {}
        record.update(
            answer=response.text, model_calls=1,
            input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
        )
    except Exception as error:  # quota, network...
        record["stopped"] = "error"
        record["error"] = f"{type(error).__name__}: {str(error)[:300]}"
    record["latency_s"] = round(time.time() - start, 2)
    if verbose:
        print(f"[baseline] {record['answer'] or record['error']}")
    return record


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "What are AMD's reportable segments?")
