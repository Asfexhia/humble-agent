"""Interactive web demo of the real agent (Flask).

    pip install flask
    python app.py            # open http://127.0.0.1:5000

Type a question, optionally attach a file (pdf/docx/txt/md) and/or enable web
search, then see the agent's DIRECT answer next to the HUMBLE (refined) answer.

Needs an LLM configured (see .env.example). Web search uses DuckDuckGo (no key).
"""

import os
import tempfile

from flask import Flask, request, render_template_string

from humble_agent import MainAgent, HumilityRefiner, Style, pick_style, is_configured

app = Flask(__name__)
agent = MainAgent()
refiner = HumilityRefiner(use_llm=True)

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Humble Agent</title>
<style>
  body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;background:#0f1116;
       color:#e6e8ee;margin:0 auto;padding:32px;max-width:1100px;}
  h1{font-weight:650;} label{display:block;margin:12px 0 4px;color:#9aa0ad;}
  textarea,input[type=text],select{width:100%;box-sizing:border-box;background:#10131a;
       color:#e6e8ee;border:1px solid #2a313d;border-radius:8px;padding:10px;font-size:14px;}
  .row{display:flex;gap:18px;align-items:center;margin-top:10px;}
  .row label{margin:0;}
  button{margin-top:14px;background:#4f8cff;color:#fff;border:0;border-radius:8px;
       padding:10px 20px;font-size:14px;cursor:pointer;}
  .banner{background:#3a2330;border:1px solid #7a3b52;color:#ffd6e0;padding:10px 14px;
       border-radius:8px;margin-bottom:18px;}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:24px;}
  .cell{background:#171a21;border:1px solid #242a36;border-radius:10px;padding:16px;}
  .cell.humble{border-color:#4f8cff;box-shadow:0 0 0 1px #4f8cff33;}
  .tag{font-size:11px;text-transform:uppercase;color:#7f8aa0;margin-bottom:8px;}
  .cell.humble .tag{color:#7aa7ff;} .text{line-height:1.6;white-space:pre-wrap;}
  .meta{color:#8b93a3;font-size:13px;margin-top:18px;}
  .src{color:#8b93a3;font-size:12px;margin-top:6px;} .src a{color:#7aa7ff;}
</style></head><body>
  <h1>Humble Agent</h1>
  {% if not configured %}
  <div class="banner">No LLM configured. Set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
    (see .env.example), then restart this app.</div>
  {% endif %}
  <form method="post" enctype="multipart/form-data">
    <label>Your question / task</label>
    <textarea name="question" rows="3">{{question}}</textarea>
    <label>Attachment (optional: pdf / docx / txt / md)</label>
    <input type="file" name="file">
    <div class="row">
      <label><input type="checkbox" name="web" {{'checked' if web}}> use web search (DuckDuckGo)</label>
      <label>style:
        <select name="style">
          <option value="auto" {{'selected' if style=='auto'}}>auto (by confidence)</option>
          <option value="evidence" {{'selected' if style=='evidence'}}>evidence-based humble</option>
          <option value="hedged" {{'selected' if style=='hedged'}}>hedged</option>
        </select>
      </label>
    </div>
    <button type="submit">Ask</button>
  </form>
  {% if error %}<div class="banner" style="margin-top:18px">{{error}}</div>{% endif %}
  {% if result %}
  <div class="meta">Agent confidence: <b>{{'%.2f'|format(result.confidence)}}</b>
     &middot; humble style: <b>{{chosen_style}}</b>
     {% if result.used_file %}&middot; file: {{result.used_file}}{% endif %}
     {% if result.used_web %}&middot; {{result.sources|length}} web sources{% endif %}
  </div>
  <div class="grid">
    <div class="cell">
      <div class="tag">Direct (raw agent output)</div>
      <div class="text">{{result.answer}}</div>
    </div>
    <div class="cell humble">
      <div class="tag">Humble (refined output)</div>
      <div class="text">{{humble}}</div>
    </div>
  </div>
  {% if result.sources %}
  <div class="src"><b>Sources:</b>
    {% for s in result.sources %}<div>[{{loop.index}}] <a href="{{s.url}}">{{s.title}}</a></div>{% endfor %}
  </div>
  {% endif %}
  {% endif %}
</body></html>"""


@app.route("/", methods=["GET", "POST"])
def index():
    question = request.form.get("question", "Summarize the key findings of the attached file.")
    style = request.form.get("style", "auto")
    web = "web" in request.form
    result = humble = chosen_style = error = None

    if request.method == "POST" and is_configured():
        tmp_path = None
        upload = request.files.get("file")
        if upload and upload.filename:
            suffix = os.path.splitext(upload.filename)[1] or ".txt"
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            upload.save(tmp_path)
        try:
            result = agent.run(question, file_path=tmp_path, use_web=web)
            if tmp_path:  # show the original name, not the temp path
                result.used_file = upload.filename
            chosen = pick_style(result.confidence) if style == "auto" else Style(style)
            chosen_style = chosen.value
            humble = refiner.refine(result.answer, chosen, result.confidence,
                                    result.alternatives).text
        except Exception as exc:  # surface errors in the UI
            import traceback
            traceback.print_exc()
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    return render_template_string(
        PAGE, question=question, style=style, web=web, configured=is_configured(),
        result=result, humble=humble, chosen_style=chosen_style, error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
