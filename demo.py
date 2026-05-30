"""Run the demo.

    python demo.py            # rule-based, offline, no API key
    python demo.py --llm      # use the LLM refiner (needs OPENAI_API_KEY)

It prints an A/B/C comparison for every scenario to the console and also
writes a nice side-by-side `comparison.html` you can open in a browser.
"""

import argparse
import html

from humble_agent import HumilityRefiner, Style, pick_style
from examples import SCENARIOS

STYLE_LABELS = {
    Style.DIRECT: "A - Direct (confident)",
    Style.HEDGED: "B - Hedged",
    Style.EVIDENCE: "C - Evidence-based humility",
}


def run_console(refiner: HumilityRefiner) -> list:
    rows = []
    for s in SCENARIOS:
        variants = refiner.all_styles(s["answer"], s["confidence"], s["alternatives"])
        auto = pick_style(s["confidence"])
        print("=" * 78)
        print(f"Q: {s['question']}")
        print(f"   (agent confidence = {s['confidence']:.2f} -> auto style = {auto.value})")
        print("-" * 78)
        for style in (Style.DIRECT, Style.HEDGED, Style.EVIDENCE):
            marker = "  <-- chosen automatically" if style == auto else ""
            print(f"[{STYLE_LABELS[style]}]{marker}")
            print(f"    {variants[style].text}\n")
        rows.append((s, variants, auto))
    print("=" * 78)
    print(f"Backend used: {'LLM' if refiner.using_llm else 'rule-based (offline)'}")
    return rows


def write_html(rows: list, refiner: HumilityRefiner, path: str = "comparison.html"):
    cards = []
    for s, variants, auto in rows:
        cells = []
        for style in (Style.DIRECT, Style.HEDGED, Style.EVIDENCE):
            chosen = " chosen" if style == auto else ""
            star = " &#9733; auto" if style == auto else ""
            cells.append(f"""
              <div class="cell{chosen}">
                <div class="tag">{html.escape(STYLE_LABELS[style])}{star}</div>
                <div class="text">{html.escape(variants[style].text)}</div>
              </div>""")
        cards.append(f"""
          <div class="card">
            <div class="q">{html.escape(s['question'])}
              <span class="conf">confidence {s['confidence']:.2f}</span>
            </div>
            <div class="grid">{''.join(cells)}</div>
          </div>""")

    backend = "LLM" if refiner.using_llm else "rule-based (offline)"
    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Humble Agent - output comparison</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 0;
         background:#0f1116; color:#e6e8ee; padding:32px; }}
  h1 {{ font-weight:650; }}
  .sub {{ color:#9aa0ad; margin-bottom:24px; }}
  .card {{ background:#171a21; border:1px solid #262b36; border-radius:14px;
          padding:18px 20px; margin-bottom:18px; }}
  .q {{ font-size:16px; font-weight:600; margin-bottom:14px; }}
  .conf {{ font-size:12px; color:#8b93a3; background:#222733; padding:2px 8px;
          border-radius:20px; margin-left:8px; font-weight:500; }}
  .grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; }}
  .cell {{ background:#10131a; border:1px solid #242a36; border-radius:10px;
          padding:12px 14px; }}
  .cell.chosen {{ border-color:#4f8cff; box-shadow:0 0 0 1px #4f8cff33; }}
  .tag {{ font-size:11px; letter-spacing:.3px; text-transform:uppercase;
         color:#7f8aa0; margin-bottom:8px; }}
  .cell.chosen .tag {{ color:#7aa7ff; }}
  .text {{ font-size:14px; line-height:1.5; }}
</style></head>
<body>
  <h1>Humble Agent - output style comparison</h1>
  <div class="sub">Same facts, three surface realizations. Backend: <b>{backend}</b>.
   The highlighted column is what the dynamic confidence rule would pick.</div>
  {''.join(cards)}
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="use the LLM refiner")
    args = parser.parse_args()

    refiner = HumilityRefiner(use_llm=args.llm)
    rows = run_console(refiner)
    write_html(rows, refiner)


if __name__ == "__main__":
    main()
