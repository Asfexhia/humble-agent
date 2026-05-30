# Humble Agent — a real agent whose output sounds calibrated, not over-confident

This project runs a **real research agent** (it can read a file attachment and
search the web) and then makes its **final answer sound humble / calibrated**
without touching its internal reasoning. We only rewrite the *surface
realization* of the output (response-style transformation).

```
Question (+ file / web)  ->  Main Agent  ->  Humility Refiner  ->  Final Output
                             (does the work)  (the only change)
```

## What the agent can do

- **Summarize a file**: PDF / DOCX / TXT / MD.
- **Search the web**: DuckDuckGo, no API key needed.
- **Answer a question**, optionally combining the file and web results.

The main agent returns a normal (possibly over-confident) answer plus a
self-reported **confidence** and a list of **alternatives/caveats**. Those feed
the refiner so the humble tone is *proportional to the evidence*.

## The LLM (configurable, provider-agnostic)

The agent talks to **any OpenAI-compatible endpoint**. You pick the provider
with environment variables or a `.env` file — nothing is hard-coded.

1. Copy `.env.example` to `.env` and fill in one provider block, e.g. DeepSeek:

```
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
LLM_API_KEY=sk-xxxxxxxx
```

`.env.example` also has ready-made blocks for Qwen/DashScope, Zhipu GLM,
Moonshot, local Ollama, and OpenAI.

## Install

```bash
pip install -r requirements.txt
```

(The offline rule-based demo needs nothing; the real agent needs the packages.)

## Run

Command line — see the **direct vs humble** answers side by side:

```bash
# summarize a file
python run_agent.py "Summarize the key findings" --file paper.pdf

# answer a question using the web
python run_agent.py "What changed in Python 3.13?" --web

# file + web together
python run_agent.py "Is the claim in this document supported by recent sources?" --file doc.docx --web
```

Interactive web UI (upload a file, toggle web search, pick a style):

```bash
python app.py        # open http://127.0.0.1:5000
```

Offline style demo (no LLM, no key — shows the A/B/C transformation rules and
writes `comparison.html`):

```bash
python demo.py
```

## Where the change is (exactly)

The agent's reasoning is never modified. The humility is a separate, thin layer.

| File | Role |
|------|------|
| `humble_agent/agent.py` | **Main agent** — reads files, web search, produces the raw answer + confidence + alternatives. |
| `humble_agent/refiner.py` | **The only "humility" change.** Rewrites the output style (Conditions A/B/C). |
| `humble_agent/llm.py` | Shared provider-agnostic LLM client (reads `.env`). |
| `run_agent.py` | CLI: run the agent, print direct vs humble. |
| `app.py` | Interactive web demo. |
| `demo.py` + `examples.py` | Offline, no-key demonstration of the rewrite rules. |

### The humility refiner (5 layers, all in `refiner.py`)

1. **Certainty hedging** — `CERTAINTY_MAP` (`definitely -> likely`, `will -> may`, `proves -> suggests`, ...).
2. **Evidence framing** — lead with information (`Based on the available information, ...`).
3. **Multiple candidates** — keep the main answer, list alternatives.
4. **Constraint templates** — `Based on the current evidence, ...`.
5. **Dynamic tone by confidence** — `pick_style()`: high confidence stays direct,
   so a sure answer does **not** get fake-hedged.

### The three conditions (for an experiment)

| Condition | Style |
|-----------|-------|
| **A** Direct | confident, unchanged |
| **B** Hedged | word-level softening |
| **C** Evidence-based humility | expert-like: evidence → reasoning → conclusion, with caveats |

`RuleBasedRefiner` does A–C offline; `LLMRefiner` produces the richer, more
natural Condition C using the LLM. Expected result for trust / perceived
competence: **C > B > A**.
