"""LLM text from *structured* data (not RAG).

LangChain + a local Ollama model, with a template fallback so the app still works when Ollama is not
running. Text can be streamed, so the dashboard shows words as they are generated instead of waiting
for the whole answer (a small local model on a CPU can take a while).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pandas as pd

from ..config import OLLAMA_MODEL

log = logging.getLogger(__name__)

DESC_PROMPT = (
    "You write short e-commerce product descriptions (max 45 words). Use ONLY these facts; "
    "do not invent materials, brands or features.\nFacts: title={title}; category={category}; "
    "colour={color}; pattern={pattern}; price=INR {price}.\nDescription:"
)
RESTOCK_PROMPT = (
    "You are a retail analyst. In at most 5 short bullet points summarise the restock priorities below. "
    "Mention only products and numbers from the table.\n\n{table}\n\nSummary:"
)


def _chain(template: str, max_tokens: int = 200):
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_ollama import ChatOllama

        llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.3, num_predict=max_tokens)
        return ChatPromptTemplate.from_template(template) | llm | StrOutputParser()
    except Exception as e:
        log.info("LLM chain unavailable: %s", e)
        return None


def _stream(template: str, variables: dict, fallback: str, max_tokens: int) -> tuple[Iterator[str], str]:
    """Returns (text chunks, source). Source is 'llm' or 'template'.

    The first chunk is fetched here so a missing or stopped Ollama is detected immediately and the
    template fallback is used instead.
    """
    chain = _chain(template, max_tokens)
    if chain is not None:
        try:
            chunks = iter(chain.stream(variables))
            first = next(chunks)

            def gen() -> Iterator[str]:
                yield first
                yield from chunks

            return gen(), "llm"
        except Exception as e:
            log.info("Ollama call failed: %s", e)
    return iter([fallback]), "template"


def _template_description(row: dict) -> str:
    pat = "" if row["pattern"] == "solid" else f" with a {row['pattern']} pattern"
    return (
        f"A {row['color']} {row['category']}{pat}, priced at INR {row['price']:.0f}. "
        "A versatile pick for everyday wear."
    )


def _template_restock(top: pd.DataFrame) -> str:
    lines = [
        f"- **{r.title}**: {r.stock} in stock vs {r.forecast_4w:.0f} units forecast for 4 weeks "
        f"({r.weeks_of_cover:.1f} weeks of cover, {r.status})"
        for r in top.itertuples()
    ]
    return "Restock priorities:\n\n" + "\n".join(lines)


def describe_stream(row: dict) -> tuple[Iterator[str], str]:
    return _stream(DESC_PROMPT, row, _template_description(row), max_tokens=90)


def restock_stream(table: pd.DataFrame, top_n: int = 6) -> tuple[Iterator[str], str]:
    top = table.head(top_n)[["title", "stock", "forecast_4w", "weeks_of_cover", "status"]].round(1)
    return _stream(
        RESTOCK_PROMPT, {"table": top.to_string(index=False)}, _template_restock(top), max_tokens=260
    )


def describe_product(row: dict) -> tuple[str, str]:
    """Non-streaming version used by the API. Returns (text, source)."""
    chunks, source = describe_stream(row)
    return "".join(chunks).strip(), source


def restock_summary(table: pd.DataFrame, top_n: int = 6) -> tuple[str, str]:
    chunks, source = restock_stream(table, top_n)
    return "".join(chunks).strip(), source
