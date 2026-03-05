# ui.py
from __future__ import annotations
from html import escape

LIGHT_PRO_CSS = """
<style>
:root{
  --bg:#f6f7fb;
  --card:#ffffff;
  --muted:#6b7280;
  --text:#111827;
  --border:#e5e7eb;
  --accent:#0f62fe;
  --accent2:#0043ce;
  --shadow: 0 10px 30px rgba(17,24,39,0.06);
  --radius: 14px;
}

html, body, [data-testid="stAppViewContainer"]{
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI",
               Roboto, Helvetica, Arial !important;
}

#MainMenu {visibility:hidden;}
header {visibility:hidden;}
footer {visibility:hidden;}
[data-testid="stToolbar"]{visibility:hidden;height:0;}

.main .block-container{
  max-width: 1100px;
  padding-top: 18px;
  padding-bottom: 24px;
}

section[data-testid="stSidebar"]{
  background: var(--card) !important;
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] *{ color: var(--text) !important; }

[data-testid="stTextInput"] input{
  border-radius: 12px !important;
  border: 1px solid var(--border) !important;
  padding: 12px 12px !important;
  background: var(--card) !important;
  color: var(--text) !important;
}
[data-testid="stTextInput"] input:focus{
  outline: 2px solid rgba(15,98,254,0.20) !important;
  border-color: rgba(15,98,254,0.55) !important;
}

.stButton button{
  border-radius: 12px !important;
  border: 1px solid var(--border) !important;
  background: var(--card) !important;
  color: var(--text) !important;
  padding: 10px 12px !important;
}
.primary button{
  background: var(--accent) !important;
  border-color: var(--accent) !important;
  color: #fff !important;
}
.primary button:hover{
  background: var(--accent2) !important;
  border-color: var(--accent2) !important;
}

.topbar{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap: 12px;
  margin-bottom: 14px;
}
.brand{
  display:flex;
  align-items:center;
  gap: 12px;
}
.logo{
  width: 38px;
  height: 38px;
  border-radius: 12px;
  background: linear-gradient(135deg, #0f62fe, #6c63ff);
  box-shadow: var(--shadow);
}
.title h1{
  margin:0;
  font-size: 18px;
  font-weight: 800;
}
.title p{
  margin:0;
  font-size: 12px;
  color: var(--muted);
}
.pills{
  display:flex;
  gap: 8px;
  flex-wrap: wrap;
  justify-content:flex-end;
}
.pill{
  font-size: 12px;
  color: var(--muted);
  background: var(--card);
  border: 1px solid var(--border);
  padding: 6px 10px;
  border-radius: 999px;
}

.card{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
}
.card-h{
  padding: 14px 16px 0 16px;
}
.card-h h2{
  margin:0;
  font-size: 15px;
  font-weight: 800;
}
.card-h p{
  margin:6px 0 0 0;
  font-size: 12px;
  color: var(--muted);
}
.card-b{
  padding: 14px 16px 16px 16px;
}

.msg{
  display:flex;
  margin: 10px 0;
}
.msg.user{ justify-content:flex-end; }
.msg.assistant{ justify-content:flex-start; }

.bubble{
  max-width: 78%;
  padding: 12px 14px;
  border-radius: 14px;
  border: 1px solid var(--border);
  background: #f9fafb;
  line-height: 1.5;
  font-size: 14px;
  white-space: pre-wrap;
  word-break: break-word;
}
.bubble.user{
  background: rgba(15,98,254,0.08);
  border-color: rgba(15,98,254,0.25);
}

.meta{
  font-size: 11px;
  color: var(--muted);
  margin-bottom: 4px;
}
.stack{ display:flex; flex-direction:column; gap: 2px; }

.hr{ height:1px; background: var(--border); margin: 12px 0; }

.source{
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 10px 12px;
  background: #fff;
}
.source h4{
  margin:0 0 6px 0;
  font-size: 12px;
  font-weight: 800;
}
.source pre{
  margin:0;
  font-size: 12px;
  color: var(--muted);
  white-space: pre-wrap;
}
.small{
  font-size:12px;
  color: var(--muted);
}
</style>
"""

def topbar(index_ready: bool, docs_count: int) -> str:
    status = "Ready" if index_ready else "No index"
    return f"""
      <div class="topbar">
        <div class="brand">
          <div class="logo"></div>
          <div class="title">
            <h1>GuideX</h1>
            <p>Medical Document Management • Context-only Assistant</p>
          </div>
        </div>
        <div class="pills">
          <div class="pill">Status: {escape(status)}</div>
          <div class="pill">Docs: {docs_count}</div>
          <div class="pill">Theme: Light Pro</div>
        </div>
      </div>
    """

def card(title: str, subtitle: str, body_html: str) -> str:
    return f"""
      <div class="card">
        <div class="card-h">
          <h2>{escape(title)}</h2>
          <p>{escape(subtitle)}</p>
        </div>
        <div class="card-b">
          {body_html}
        </div>
      </div>
    """

def chat_msg(role: str, text: str) -> str:
    who = "You" if role == "user" else "GuideX"
    css = "user" if role == "user" else "assistant"
    bubble = "bubble user" if role == "user" else "bubble"
    safe = escape(text)
    return f"""
      <div class="msg {css}">
        <div class="stack">
          <div class="meta">{who}</div>
          <div class="{bubble}">{safe}</div>
        </div>
      </div>
    """

def sources_html(sources: list[dict]) -> str:
    if not sources:
        return "<div class='small'>No sources to show.</div>"
    blocks = []
    for i, s in enumerate(sources, start=1):
        t = escape(s.get("title", f"Source {i}"))
        snip = escape((s.get("snippet", "") or "")[:900])
        blocks.append(f"<div class='source'><h4>{t}</h4><pre>{snip}</pre></div>")
    return "<div style='display:flex; flex-direction:column; gap:10px;'>" + "".join(blocks) + "</div>"

def bytes_fmt(n: int) -> str:
    if n is None:
        return "—"
    x = float(n)
    for u in ["B","KB","MB","GB","TB"]:
        if x < 1024:
            return f"{x:.2f} {u}"
        x /= 1024
    return f"{x:.2f} PB"

def chat_export(chat_ui: list[dict]) -> str:
    lines = []
    for m in chat_ui:
        label = "YOU" if m.get("role") == "user" else "GUIDEX"
        if m.get("viz"):
            lines.append(f"{label}: [Rendered table/chart]\n")
        else:
            lines.append(f"{label}: {m.get('content','')}\n")
    return "\n".join(lines).strip()