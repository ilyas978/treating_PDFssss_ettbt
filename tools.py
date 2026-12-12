"""The agent's tools.

For each tool the model only sees three things: its name, its description and
the types of its arguments. The description is therefore part of the prompt: it
is what the model reads to decide WHICH tool to call and HOW to fill the arguments.

Nothing here is tied to a particular set of documents: the description of
search_docs is generated from the catalogue of whatever has been indexed.
"""
import ast
import operator
from pathlib import Path

from ddgs import DDGS
from langchain_core.tools import StructuredTool, tool

import retrieval


# --- search_docs ----------------------------------------------------------------
def describe_documents(catalog: list[dict]) -> str:
    """Turn the catalogue of indexed documents into the description of search_docs."""
    listing = "\n".join(f"- {doc['source']} ({doc['pages']} pages): {doc['summary']}" for doc in catalog)
    return (
        "Search the documents the user has uploaded. They are:\n"
        f"{listing}\n\n"
        "Use it first for any question these documents could answer, even partly. "
        "If the passages returned do not contain the answer, try once more with other keywords; "
        "if they still do not, use web_search.\n\n"
        "Args:\n"
        "    query: keywords describing the passage to find, in the language of the documents. "
        "Name the document's subject (for example a company or a topic) when the question is about one of them.\n\n"
        "Returns the most relevant passages, each with its source document and page."
    )


def make_search_docs(index_dir: Path) -> StructuredTool | None:
    """Build the search tool for one index, or None if nothing has been indexed yet."""
    catalog = retrieval.load_catalog(index_dir)
    if not catalog:
        return None
    index = retrieval.load_index(index_dir)  # loaded once, not at every tool call

    def search_docs(query: str) -> list[dict]:
        # The index counts pages from 0 (the convention of the evaluation data).
        # The model cites what it is given, and a reader counts from 1.
        return [{**passage, "page": passage["page"] + 1} for passage in retrieval.search(query, k=4, index=index)]

    # StructuredTool.from_function is what @tool does, with one difference: the
    # description is passed in instead of being read from a fixed docstring.
    return StructuredTool.from_function(func=search_docs, name="search_docs", description=describe_documents(catalog))


# --- calculator -----------------------------------------------------------------
# Never eval() a string written by a model: eval runs any Python code.
# Instead, parse the expression into a tree and accept only arithmetic nodes.
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node: ast.AST) -> float:
    """Walk the syntax tree; anything that is not plain arithmetic is refused."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("only numbers and the operators + - * / ** % ( ) are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression and return the exact result.

    Use it for EVERY calculation (growth rates, ratios, sums, differences, percentages),
    even simple ones: do not compute mentally.

    Args:
        expression: numbers and the operators + - * / ** % with parentheses.
            No thousands separators, currency symbols, units or percent signs.
            Example: "(23601 - 16434) / 16434 * 100"
    """
    try:
        return str(_evaluate(ast.parse(expression, mode="eval").body))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as error:
        # Give the error back to the model as text, so it can correct its
        # expression on the next step instead of crashing the whole run.
        return f"Error: {error}"


# --- web_search -----------------------------------------------------------------
@tool
def web_search(query: str) -> list[dict] | str:
    """Search the public web (DuckDuckGo) and return the top results.

    Use it for what the user's documents cannot contain or did not contain:
    recent events, current facts, subjects the documents do not cover.
    If the question could be answered by the user's documents, search them first.

    Args:
        query: a short search-engine query, e.g. "Boeing CEO 2026".

    Returns a list of results with title, url and snippet. Snippets are short
    extracts of web pages that nobody has verified.
    """
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as error:  # network problem, rate limit, no result...
        return f"Error: the web search failed ({error}). Try another query or answer without it."
    return [{"title": r["title"], "url": r["href"], "snippet": r["body"]} for r in results]


# --- The toolbox ----------------------------------------------------------------
def build_tools(index_dir: Path | None = retrieval.INDEX_DIR) -> dict:
    """The tools for one set of indexed documents. Call it again after indexing new
    documents: the description of search_docs is rebuilt from the new catalogue.
    With index_dir=None, or an empty index, there is no search_docs tool."""
    tools = {"calculator": calculator, "web_search": web_search}
    search_docs = make_search_docs(index_dir) if index_dir else None
    if search_docs is not None:
        tools = {"search_docs": search_docs, **tools}
    return tools
