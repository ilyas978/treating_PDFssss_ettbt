"""The agent's tools.

For each tool the model only sees three things: its name, its docstring and the
types of its arguments. The docstring is therefore part of the prompt: it is
what the model reads to decide WHICH tool to call and HOW to fill the arguments.
"""
import ast
import operator

from ddgs import DDGS
from langchain_core.tools import tool

import retrieval

INDEX = retrieval.load_index()  # loaded once, not at every tool call


# --- search_docs ----------------------------------------------------------------
@tool
def search_docs(query: str) -> list[dict]:
    """Search the 2022 annual reports (10-K filings) of AMD, American Express, Boeing and PepsiCo.

    Use it for any question about these four companies' business, strategy, risks
    or financial figures for fiscal year 2022 and earlier.
    Do not use it for other companies or for events after 2022.

    Args:
        query: keywords describing the passage to find, in English. Include the
            company name. Example: "Boeing total revenues 2022".

    Returns the most relevant passages, each with its source document and page.
    """
    return retrieval.search(query, k=4, index=INDEX)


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

    Use it for anything the four annual reports cannot contain: events after 2022,
    current facts (who is CEO today, latest figures), other companies, general knowledge.
    Do not use it for questions the 2022 reports can answer: use search_docs instead.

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


TOOLS = {"search_docs": search_docs, "calculator": calculator, "web_search": web_search}
