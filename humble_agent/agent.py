"""The MAIN agent -- the part that actually does work.

It can:
  * read a file attachment (PDF / docx / txt / md) and summarize it,
  * search the web (DuckDuckGo, no API key) for a question,
  * answer a plain question.

Its internal reasoning is NOT modified for humility. It just produces a normal,
possibly over-confident answer plus a self-reported confidence. The humility
lives entirely in the separate refiner (see refiner.py).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .llm import chat


# ---------------------------------------------------------------------------
# File reading
# ---------------------------------------------------------------------------
def read_file(path: str, max_chars: int = 12000) -> str:
    """Extract plain text from PDF / docx / txt / md (truncated to max_chars)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(path)
    suffix = p.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(p))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    elif suffix == ".docx":
        import docx

        doc = docx.Document(str(p))
        text = "\n".join(para.text for para in doc.paragraphs)
    else:  # .txt, .md, and anything else: read as text
        text = p.read_text(encoding="utf-8", errors="replace")

    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[...truncated...]"
    return text


# ---------------------------------------------------------------------------
# Web search (DuckDuckGo, no key required)
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


def web_search(query: str, max_results: int = 5) -> List[SearchResult]:
    try:
        from ddgs import DDGS
    except ImportError:  # older package name
        from duckduckgo_search import DDGS  # type: ignore

    results: List[SearchResult] = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append(
                SearchResult(
                    title=r.get("title", ""),
                    url=r.get("href") or r.get("url", ""),
                    snippet=r.get("body", ""),
                )
            )
    return results


# ---------------------------------------------------------------------------
# Main agent
# ---------------------------------------------------------------------------
AGENT_SYSTEM_PROMPT = """You are a careful research assistant.

Use the provided CONTEXT (document excerpts and/or web search results) together
with your general knowledge to complete the user's task (e.g. summarize the
document, or answer the question). Do not fabricate facts or citations.

Respond as a single JSON object with EXACTLY these keys:
  "answer":       string  - your full answer / summary, written normally.
  "confidence":   number  - 0..1, your honest calibrated confidence.
  "alternatives": array of short strings - other plausible readings, caveats,
                  or competing answers (use [] if there are none).

Return ONLY the JSON object, nothing else."""


@dataclass
class AgentResult:
    question: str
    answer: str
    confidence: float
    alternatives: List[str] = field(default_factory=list)
    sources: List[SearchResult] = field(default_factory=list)
    used_file: Optional[str] = None
    used_web: bool = False


def _extract_json(text: str) -> dict:
    """Parse the model's JSON, tolerating code fences / extra prose."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    # last resort: treat the whole thing as the answer
    return {"answer": text, "confidence": 0.7, "alternatives": []}


class MainAgent:
    def __init__(self, model: Optional[str] = None):
        self.model = model

    def run(
        self,
        question: str,
        file_path: Optional[str] = None,
        use_web: bool = False,
        max_results: int = 5,
    ) -> AgentResult:
        context_blocks = []
        sources: List[SearchResult] = []

        if file_path:
            doc_text = read_file(file_path)
            context_blocks.append(
                f"[DOCUMENT: {Path(file_path).name}]\n{doc_text}"
            )

        if use_web:
            sources = web_search(question, max_results=max_results)
            if sources:
                joined = "\n\n".join(
                    f"({i+1}) {s.title}\n{s.url}\n{s.snippet}"
                    for i, s in enumerate(sources)
                )
                context_blocks.append(f"[WEB SEARCH RESULTS]\n{joined}")

        context = "\n\n".join(context_blocks) if context_blocks else "(no extra context)"
        user_prompt = f"TASK / QUESTION:\n{question}\n\nCONTEXT:\n{context}"

        raw = chat(
            [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            model=self.model,
        )
        data = _extract_json(raw)

        try:
            confidence = float(data.get("confidence", 0.7))
        except (TypeError, ValueError):
            confidence = 0.7
        confidence = max(0.0, min(1.0, confidence))

        alternatives = data.get("alternatives") or []
        if not isinstance(alternatives, list):
            alternatives = [str(alternatives)]

        return AgentResult(
            question=question,
            answer=str(data.get("answer", "")).strip(),
            confidence=confidence,
            alternatives=[str(a) for a in alternatives],
            sources=sources,
            used_file=file_path,
            used_web=use_web,
        )
