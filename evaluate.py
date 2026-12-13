"""Evaluate the agent against the fixed RAG baseline on the same questions.

    python evaluate.py questions                 # list the evaluation set
    python evaluate.py retrieval                 # is the evidence page in the top 4? (no chat-model call)
    python evaluate.py run [--category web] [--limit 5] [--system agent]
    python evaluate.py report

`run` can be stopped and restarted: a (question, system) pair that already has a
result is skipped. That matters on the free tier, where a daily quota can stop
the run half-way.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

import agent
import baseline
import retrieval
from config import ROOT

FINANCEBENCH = ROOT / "data" / "financebench" / "questions.jsonl"
LABELS = ROOT / "eval" / "financebench_labels.json"
OWN_QUESTIONS = ROOT / "eval" / "own_questions.jsonl"
RESULTS = ROOT / "data" / "eval_results.jsonl"

SYSTEMS = {"baseline": baseline.run, "agent": agent.run}
PAUSE = 3.0  # seconds between questions, to stay under the per-minute quota

# Which tools a correct run must use, per category of FinanceBench question.
# These labels are ours, and debatable: see eval/financebench_labels.json.
REQUIRED_TOOLS = {"docs": ["search_docs"], "multi": ["search_docs", "calculator"]}


# --- The evaluation set ---------------------------------------------------------------
def load_questions() -> list[dict]:
    """FinanceBench questions about our reports, plus our own hand-written ones.

    A question that needs a document which is not in the index is left out: no
    system could answer it, so it would measure the missing document, not the system.
    This is what allows an evaluation on a subset of the reports.
    """
    indexed = {document["source"] for document in retrieval.load_catalog()}
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    category_of = {qid: cat for cat in ("docs", "multi") for qid in labels[cat]}

    questions = []
    for line in FINANCEBENCH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line) if line.strip() else {}
        if row.get("financebench_id") in category_of:
            category = category_of[row["financebench_id"]]
            questions.append({
                "id": row["financebench_id"], "category": category,
                "question": row["question"], "answer": row["answer"],
                "required_tools": REQUIRED_TOOLS[category],
                "source": row["doc_name"],
                "evidence_pages": sorted({e["evidence_page_num"] for e in row["evidence"]}),
            })
    for line in OWN_QUESTIONS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            questions.append(json.loads(line))
    # Calculation and web questions have no "source": they need no document.
    return [q for q in questions if q.get("source") is None or q["source"] in indexed]


# --- The judge ------------------------------------------------------------------------
class Verdict(BaseModel):
    correct: bool = Field(description="True if the candidate answer agrees with the reference answer")
    reason: str = Field(description="One short sentence explaining the verdict")


JUDGE_PROMPT = """You are grading an answer to a question. Compare the CANDIDATE answer with the REFERENCE answer.

The candidate is correct if it states the same key facts or figures as the reference.
- Numbers must match after rounding (a difference under 1% is fine; units and formatting may differ).
- Extra detail is fine as long as it does not contradict the reference.
- An answer that says the information is not available, or that does not answer, is incorrect.
- Judge only against the reference, not against your own knowledge.

QUESTION: {question}

REFERENCE: {reference}

CANDIDATE: {candidate}
"""

# with_structured_output makes the model return a Verdict object instead of free
# text, so the grade can be read by code without parsing sentences.
judge_model = agent.plain_model.with_structured_output(Verdict)


def judge(question: str, reference: str, candidate: str) -> Verdict:
    if not candidate.strip():
        return Verdict(correct=False, reason="Empty answer.")
    return judge_model.invoke(JUDGE_PROMPT.format(question=question, reference=reference, candidate=candidate))


# --- Running --------------------------------------------------------------------------
def load_results() -> list[dict]:
    if not RESULTS.exists():
        return []
    return [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]


def tool_choice_ok(question: dict, tools_used: list[str]) -> bool:
    """Right tools = every required tool was used, and no tool outside the required ones."""
    return set(tools_used) == set(question["required_tools"])


def run(category: str | None, limit: int | None, system: str | None = None) -> None:
    questions = [q for q in load_questions() if category in (None, q["category"])][:limit]
    done = {(r["id"], r["system"]) for r in load_results()}
    systems = [system] if system else list(SYSTEMS)
    todo = [(q, name) for q in questions for name in systems if (q["id"], name) not in done]
    print(f"{len(questions)} questions, {len(todo)} runs to do, {len(done)} already done")

    for number, (question, name) in enumerate(todo, start=1):
        record = SYSTEMS[name](question["question"], verbose=False)
        if record["stopped"] == "error":
            # Most likely the quota. Stop here; restarting later resumes at this point.
            print(f"stopped at {question['id']} / {name}: {record['error']}")
            return
        if any("RESOURCE_EXHAUSTED" in step.get("output", "") for step in record.get("steps", [])):
            # A tool hit a quota. The agent carries on without it, which would be
            # recorded as a wrong tool choice: a fault of the quota, not of the agent.
            print(f"stopped at {question['id']} / {name}: a tool hit a quota, result not recorded")
            return
        try:
            verdict = judge(question["question"], str(question["answer"]), record["answer"])
        except Exception as error:
            print(f"stopped while judging {question['id']} / {name}: {type(error).__name__}: {str(error)[:200]}")
            return

        result = {
            "id": question["id"], "category": question["category"], "system": name,
            "correct": verdict.correct, "judge_reason": verdict.reason,
            "tools_used": record["tools_used"],
            "tool_choice_ok": tool_choice_ok(question, record["tools_used"]) if name == "agent" else None,
            "stopped": record["stopped"], "model_calls": record["model_calls"],
            "tokens": record["input_tokens"] + record["output_tokens"], "latency_s": record["latency_s"],
            "question": question["question"], "reference": str(question["answer"]), "answer": record["answer"],
        }
        with RESULTS.open("a", encoding="utf-8") as file:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
        mark = "OK " if verdict.correct else "NO "
        print(f"[{number}/{len(todo)}] {mark} {name:8} {question['category']:5} {question['id']}  tools={record['tools_used']}")
        time.sleep(PAUSE)


# --- Retrieval alone ------------------------------------------------------------------
def retrieval_report() -> None:
    """For each FinanceBench question: is one of its evidence pages among the 4 retrieved
    passages? If not, neither system can answer from the documents, whatever the model does."""
    hits, rows = 0, [q for q in load_questions() if "evidence_pages" in q]
    for question in rows:
        found = retrieval.search(question["question"], k=4, index=baseline.INDEX)
        hit = any(p["source"] == question["source"] and p["page"] in question["evidence_pages"] for p in found)
        hits += hit
        print(f"{'HIT ' if hit else 'MISS'} {question['id']} {question['source']} expected pages {question['evidence_pages']}"
              f" got {[(p['source'].split('_')[0], p['page']) for p in found]}")
    print(f"evidence page in the top 4: {hits}/{len(rows)}")


# --- The report -----------------------------------------------------------------------
def report() -> None:
    groups = defaultdict(list)
    for result in load_results():
        groups[(result["category"], result["system"])].append(result)
        groups[("ALL", result["system"])].append(result)

    def mean(rows, key):
        return sum(row[key] for row in rows) / len(rows)

    print("| category | system | n | correct | right tools | model calls | tokens | latency (s) |")
    print("|---|---|---|---|---|---|---|---|")
    for category in ("docs", "calc", "web", "multi", "ALL"):
        for name in SYSTEMS:
            rows = groups.get((category, name))
            if not rows:
                continue
            tools = f"{sum(bool(r['tool_choice_ok']) for r in rows)}/{len(rows)}" if name == "agent" else "-"
            print(f"| {category} | {name} | {len(rows)} | {sum(r['correct'] for r in rows)}/{len(rows)} | {tools} "
                  f"| {mean(rows, 'model_calls'):.1f} | {mean(rows, 'tokens'):.0f} | {mean(rows, 'latency_s'):.1f} |")
    forced = sum(r["stopped"] == "step_limit" for r in load_results() if r["system"] == "agent")
    print(f"\nagent runs that hit the tool budget: {forced}")
    print(f"model: {agent.MODEL} | documents indexed: {', '.join(d['source'] for d in retrieval.load_catalog())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["questions", "retrieval", "run", "report"])
    parser.add_argument("--category", choices=["docs", "calc", "web", "multi"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--system", choices=list(SYSTEMS), help="run only this system")
    args = parser.parse_args()

    if args.command == "questions":
        questions = load_questions()
        for q in questions:
            print(f"{q['category']:5} {q['id']:22} tools={q['required_tools']}  {q['question'][:90]}")
        print(f"{len(questions)} questions: " + ", ".join(
            f"{sum(q['category'] == c for q in questions)} {c}" for c in ("docs", "calc", "web", "multi")))
    elif args.command == "retrieval":
        retrieval_report()
    elif args.command == "run":
        run(args.category, args.limit, args.system)
    else:
        report()
