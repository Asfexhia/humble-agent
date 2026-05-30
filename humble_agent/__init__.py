"""humble_agent: make an agent's final output more humble.

The key idea: we do NOT touch the agent's internal reasoning. We only
transform the *surface realization* of the final answer (response style
transformation), controlling the certainty signals in the language.

Pipeline:
    Question (+ optional file / web)  ->  MainAgent  ->  HumilityRefiner  ->  output
"""

from .refiner import (
    Style,
    pick_style,
    HumilityRefiner,
    RuleBasedRefiner,
    LLMRefiner,
)
from .agent import MainAgent, AgentResult, read_file, web_search, SearchResult
from .llm import is_configured, LLMConfig

__all__ = [
    "Style",
    "pick_style",
    "HumilityRefiner",
    "RuleBasedRefiner",
    "LLMRefiner",
    "MainAgent",
    "AgentResult",
    "read_file",
    "web_search",
    "SearchResult",
    "is_configured",
    "LLMConfig",
]
