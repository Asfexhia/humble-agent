"""Run the REAL agent on a real task, then show direct vs humble output.

Examples
--------
    # summarize a file
    python run_agent.py "Summarize the key findings" --file paper.pdf

    # answer a question using the web
    python run_agent.py "What changed in Python 3.13?" --web

    # file + web together
    python run_agent.py "Is the claim in this doc supported by recent sources?" --file doc.docx --web

Requires an LLM. Configure it via environment variables or a .env file
(see .env.example). Web search uses DuckDuckGo and needs no API key.
"""

import argparse
import sys

from humble_agent import MainAgent, HumilityRefiner, Style, pick_style, is_configured


def main():
    parser = argparse.ArgumentParser(description="Humble research agent")
    parser.add_argument("question", help="your question or task")
    parser.add_argument("--file", help="path to an attachment (pdf/docx/txt/md)")
    parser.add_argument("--web", action="store_true", help="use DuckDuckGo web search")
    parser.add_argument("--model", help="override LLM model name")
    parser.add_argument("--style", choices=["auto", "hedged", "evidence"],
                        default="auto", help="humble style (default: auto by confidence)")
    args = parser.parse_args()

    if not is_configured():
        print("No LLM configured. Set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL "
              "(see .env.example), then retry.")
        sys.exit(1)

    agent = MainAgent(model=args.model)
    print("Running agent...", file=sys.stderr)
    result = agent.run(args.question, file_path=args.file, use_web=args.web)

    refiner = HumilityRefiner(use_llm=True, model=args.model)
    if args.style == "auto":
        style = pick_style(result.confidence)
    else:
        style = Style(args.style)
    humble = refiner.refine(result.answer, style, result.confidence, result.alternatives)

    bar = "=" * 78
    print(bar)
    print(f"QUESTION: {result.question}")
    if result.used_file:
        print(f"FILE:     {result.used_file}")
    if result.used_web:
        print(f"WEB:      {len(result.sources)} sources")
    print(f"AGENT CONFIDENCE: {result.confidence:.2f}  ->  humble style: {style.value}")
    print(bar)
    print("\n--- DIRECT (raw agent output) ---\n")
    print(result.answer)
    print("\n--- HUMBLE (refined output) ---\n")
    print(humble.text)
    if result.sources:
        print("\n--- SOURCES ---")
        for i, s in enumerate(result.sources, 1):
            print(f"  [{i}] {s.title} - {s.url}")
    print()


if __name__ == "__main__":
    main()
