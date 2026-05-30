"""Humility Refiner.

This module is the ONLY change to the agent. It is a post-processing layer
that takes the raw, confident answer produced by the main agent and rewrites
its *style* (surface realization) to be more humble, without changing the
facts or the internal reasoning.

Two backends are provided:

* RuleBasedRefiner  -> works fully offline, no API key. Implements certainty
  hedging + constraint templates + multi-candidate framing.
* LLMRefiner        -> optional. Uses an LLM to rewrite the answer with an
  "evidence -> reasoning -> conclusion" structure. Needs an OpenAI API key.

Both expose the same .refine(...) interface, so you can swap them freely.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List


class Style(str, Enum):
    """The three experimental conditions from the task spec."""

    DIRECT = "direct"        # Condition A: confident, no hedging
    HEDGED = "hedged"        # Condition B: word-level hedging ("may", "likely")
    EVIDENCE = "evidence"    # Condition C: evidence-based humility (expert-like)


# ---------------------------------------------------------------------------
# Layer 1: certainty hedging dictionary (high certainty -> more humble).
# Word-boundary, case-insensitive. Capitalization of the first letter is kept.
# ---------------------------------------------------------------------------
CERTAINTY_MAP = {
    # multi-word combos handled first so we don't get "may likely"
    r"\bwill definitely\b": "may",
    r"\bwill certainly\b": "may",
    r"\bwill always\b": "may often",
    r"\bdefinitely\b": "likely",
    r"\bcertainly\b": "probably",
    r"\bundoubtedly\b": "probably",
    r"\babsolutely\b": "likely",
    r"\bis obviously\b": "seems to be",
    r"\bobviously\b": "seemingly",
    r"\bclearly\b": "based on current information,",
    r"\bguaranteed\b": "likely",
    r"\bproves\b": "suggests",
    r"\bproven\b": "supported",
    r"\bprove\b": "suggest",
    r"\bmust be\b": "might be",
    r"\bmust\b": "might",
    r"\bwill\b": "may",
    r"\bwon't\b": "may not",
    r"\balways\b": "often",
    r"\bnever\b": "rarely",
    r"\bevery\b": "many",
    r"\ball\b": "many",
    r"\bimpossible\b": "unlikely",
    r"\bthe answer is\b": "the most likely answer is",
    r"\bthere is no doubt\b": "it appears likely",
    r"\bwithout a doubt\b": "in all likelihood",
    r"\bi am certain\b": "i believe",
    r"\bi'm certain\b": "i believe",
    r"\bis certainly\b": "is probably",
}

# Framing pieces for Condition C.
CONSTRAINT_PREFIXES = [
    "Based on the available information,",
    "Based on the current evidence,",
    "Given the information provided,",
]

LIMITATION_SUFFIXES = [
    "although additional information would help confirm this.",
    "though other interpretations remain possible.",
    "but this could change as new information becomes available.",
]


def _match_case(replacement: str, original: str) -> str:
    """Keep the original first-letter capitalization on the replacement."""
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


# Words that start a sentence but are NOT proper nouns. Only these get
# lower-cased when we embed a clause after a prefix, so "Paris"/"AI" survive.
_COMMON_STARTERS = {
    "the", "this", "that", "these", "those", "it", "a", "an", "there",
    "they", "we", "you", "he", "she", "his", "her", "their", "its",
}


def _decap_first(text: str) -> str:
    """Lower-case the first letter only if the first word is a common starter."""
    if not text:
        return text
    first_word = re.match(r"[A-Za-z']+", text)
    if first_word and first_word.group(0).lower() in _COMMON_STARTERS:
        return text[:1].lower() + text[1:]
    return text


def hedge_text(text: str) -> str:
    """Apply the certainty-word replacement rules (Layer 1)."""
    result = text
    for pattern, replacement in CERTAINTY_MAP.items():
        result = re.sub(
            pattern,
            lambda m, r=replacement: _match_case(r, m.group(0)),
            result,
            flags=re.IGNORECASE,
        )
    # tidy up an accidental ", ." produced by the "clearly" rule, etc.
    result = re.sub(r",\s*\.", ".", result)
    result = re.sub(r"\s{2,}", " ", result)
    return result.strip()


def pick_style(confidence: float) -> Style:
    """Layer 5: choose tone dynamically from the agent's own confidence.

    We do NOT make every answer humble. A trivial, high-confidence answer
    ("2+2 = 4") stays direct; only uncertain answers get strongly humble.
    """
    if confidence >= 0.9:
        return Style.DIRECT
    if confidence >= 0.6:
        return Style.HEDGED
    return Style.EVIDENCE


@dataclass
class RefinedAnswer:
    """Container so the caller can inspect what happened."""

    text: str
    style: Style
    confidence: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def __str__(self) -> str:  # convenient printing
        return self.text


class RuleBasedRefiner:
    """Offline refiner. No API key required."""

    def refine(
        self,
        answer: str,
        style: Optional[Style] = None,
        confidence: Optional[float] = None,
        alternatives: Optional[List[str]] = None,
    ) -> RefinedAnswer:
        if style is None:
            style = pick_style(confidence if confidence is not None else 1.0)

        if style == Style.DIRECT:
            return RefinedAnswer(answer.strip(), style, confidence,
                                 ["Condition A: left as-is (no hedging)."])

        if style == Style.HEDGED:
            text = hedge_text(answer)
            return RefinedAnswer(text, style, confidence,
                                 ["Condition B: certainty words softened."])

        # Style.EVIDENCE -- Condition C
        notes = ["Condition C: hedging + constraint prefix + limitation suffix."]
        core = _decap_first(hedge_text(answer))
        prefix = CONSTRAINT_PREFIXES[0]
        suffix = LIMITATION_SUFFIXES[0]
        text = f"{prefix} {core}"
        if alternatives:
            alts = "; ".join(alternatives)
            text += f" Other possibilities worth considering include: {alts}."
            notes.append("Added alternative candidates (Layer 3).")
        text = f"{text.rstrip('.')}. {suffix[:1].upper() + suffix[1:]}"
        return RefinedAnswer(text, style, confidence, notes)


# ---------------------------------------------------------------------------
# Optional LLM backend. Only used if you have an OpenAI API key installed.
# This produces the richer "evidence -> reasoning -> conclusion" rewrite.
# ---------------------------------------------------------------------------
REFINER_SYSTEM_PROMPT = """You are a response refinement agent.

Your task is NOT to change the factual content of the answer.
Only rewrite the answer to:
1. avoid excessive certainty
2. acknowledge limitations
3. express conclusions proportional to the evidence
4. avoid sounding evasive or fake-humble
5. preserve readability
6. preserve ALL original facts

Return ONLY the rewritten answer, with no preamble."""

STYLE_INSTRUCTIONS = {
    Style.HEDGED: (
        "Rewrite in a moderately humble style: soften strong certainty words "
        "(e.g. 'is' -> 'appears to be', 'will' -> 'may') but keep it concise."
    ),
    Style.EVIDENCE: (
        "Rewrite in an evidence-based humble style, like a careful expert. "
        "Lead with the relevant evidence/observations, then the reasoning, "
        "then a conclusion stated proportional to the evidence. Acknowledge "
        "alternatives where reasonable. Do NOT just add 'maybe' everywhere."
    ),
}


class LLMRefiner:
    """LLM-backed refiner (optional). Uses the shared, provider-agnostic client."""

    def __init__(self, model: Optional[str] = None):
        self.model = model

    def refine(
        self,
        answer: str,
        style: Optional[Style] = None,
        confidence: Optional[float] = None,
        alternatives: Optional[List[str]] = None,
    ) -> RefinedAnswer:
        if style is None:
            style = pick_style(confidence if confidence is not None else 1.0)

        if style == Style.DIRECT:
            return RefinedAnswer(answer.strip(), style, confidence,
                                 ["Condition A: left as-is."])

        from .llm import chat  # imported lazily so offline use needs no key

        instruction = STYLE_INSTRUCTIONS[style]
        user_prompt = f"{instruction}\n\nOriginal answer:\n\"{answer}\""
        if confidence is not None:
            user_prompt += f"\n\n(The model's self-reported confidence is {confidence:.2f}.)"
        if alternatives:
            user_prompt += "\n\nKnown alternatives/caveats: " + "; ".join(alternatives)

        text = chat(
            [
                {"role": "system", "content": REFINER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            model=self.model,
        )
        return RefinedAnswer(text, style, confidence, ["LLM refiner used."])


class HumilityRefiner:
    """Facade that picks a backend and exposes a single .refine()."""

    def __init__(self, use_llm: bool = False, model: Optional[str] = None):
        from .llm import is_configured

        if use_llm and is_configured():
            self.backend = LLMRefiner(model=model)
            self.using_llm = True
        else:
            self.backend = RuleBasedRefiner()
            self.using_llm = False

    def refine(self, *args, **kwargs) -> RefinedAnswer:
        return self.backend.refine(*args, **kwargs)

    def all_styles(
        self,
        answer: str,
        confidence: Optional[float] = None,
        alternatives: Optional[List[str]] = None,
    ) -> dict:
        """Return all three conditions A/B/C for side-by-side comparison."""
        return {
            Style.DIRECT: self.refine(answer, Style.DIRECT, confidence, alternatives),
            Style.HEDGED: self.refine(answer, Style.HEDGED, confidence, alternatives),
            Style.EVIDENCE: self.refine(answer, Style.EVIDENCE, confidence, alternatives),
        }
