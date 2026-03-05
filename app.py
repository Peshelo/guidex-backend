# app.py
from __future__ import annotations

import os
import re
import json
import traceback
import shutil
from typing import List, Dict, Any, Optional

import streamlit as st
from dotenv import load_dotenv

import fitz  # PyMuPDF
import numpy as np
from PIL import Image
import pandas as pd
import easyocr

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate

from ui import LIGHT_PRO_CSS, topbar, card, chat_msg, sources_html, bytes_fmt, chat_export
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# -----------------------------
# Context-only prompt (plain text)
# + supports JSON for tables/charts
# -----------------------------
QA_TEMPLATE = """You are GuideX, a medical document assistant.
You MUST answer only using the provided context from the user's uploaded PDFs.
If the answer is not explicitly in the context, say: "Not found in the provided documents."

Output rules:
- Output PLAIN TEXT ONLY.
- Do NOT output HTML, XML, markdown, or code blocks.
- If the user asks for a TABLE or CHART/GRAPH, output ONLY valid JSON (and nothing else).
  The JSON schema MUST be:
  {{
    "type": "text" | "table" | "chart",
    "answer": "string (required for type=text)",
    "table": {{ "columns": ["..."], "rows": [["..."], ...] }} (only for type=table/chart),
    "chart": {{ "chart_type": "bar"|"line"|"area"|"scatter", "x": "colName", "y": "colName", "title": "..." }} (only for type=chart)
  }}

Context:
{context}

Question:
{question}

Answer:"""

QA_PROMPT = PromptTemplate(template=QA_TEMPLATE, input_variables=["context", "question"])

_HTML_TAG_RE = re.compile(r"<[^>]+>")


# -----------------------------
# Helpers
# -----------------------------
def env_ok() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def strip_html(s: str) -> str:
    return _HTML_TAG_RE.sub("", s or "").strip()


def try_parse_json(s: str) -> Optional[dict]:
    s = (s or "").strip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
        return None
    except Exception:
        return None


@st.cache_resource
def get_ocr_reader():
    # English only for speed. Add languages like ["en","fr"] if needed.
    return easyocr.Reader(["en"], gpu=False)


def ocr_page_image(pix: fitz.Pixmap) -> str:
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    arr = np.array(img)
    reader = get_ocr_reader()
    lines = reader.readtext(arr, detail=0, paragraph=True)
    return "\n".join(lines).strip()


def load_pdf_documents(pdf_files) -> List[Document]:
    """
    One Document per PDF page:
      - Extract text via PyMuPDF
      - If not enough text, OCR that page (no external apps)
      - Attach metadata: source filename + page number
    """
    docs: List[Document] = []

    if not pdf_files:
        return docs

    for f in pdf_files:
        name = getattr(f, "name", "unknown.pdf")
        try:
            data = f.read()
            pdf = fitz.open(stream=data, filetype="pdf")

            for i in range(pdf.page_count):
                page = pdf.load_page(i)

                # text-first
                text = (page.get_text("text") or "").strip()

                # OCR fallback if page is basically empty text
                if len(text) < 30:
                    # DPI controls speed/quality. 150 = good balance.
                    pix = page.get_pixmap(dpi=150)
                    text = ocr_page_image(pix)

                if text and len(text.strip()) >= 30:
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": name,
                                "page": i + 1,  # 1-based
                            },
                        )
                    )

        except Exception as e:
            st.warning(f"Failed reading PDF ({name}): {e}")

    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    for idx, d in enumerate(chunks, start=1):
        d.metadata = d.metadata or {}
        d.metadata["chunk"] = idx
    return [d for d in chunks if len(d.page_content.strip()) >= 30]


def build_vectorstore(chunks: List[Document]) -> FAISS:
    embeddings = OpenAIEmbeddings()
    return FAISS.from_documents(documents=chunks, embedding=embeddings)


def build_chain(vectorstore: FAISS, k: int) -> ConversationalRetrievalChain:
    llm = ChatOpenAI(temperature=0)

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",  # IMPORTANT
    )

    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": k}),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
    )


def collect_sources(source_docs) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if not source_docs:
        return out

    for d in source_docs:
        meta = getattr(d, "metadata", {}) or {}
        src = meta.get("source", "Unknown")
        page = meta.get("page", "?")
        chunk = meta.get("chunk", "?")
        title = f"{src} • p.{page} • chunk {chunk}"

        content = getattr(d, "page_content", "") or ""
        snippet = content.strip()
        if len(snippet) > 1200:
            snippet = snippet[:1200] + "…"

        out.append({"title": title, "snippet": snippet})
    return out


def total_upload_size(files) -> int:
    total = 0
    if not files:
        return 0
    for f in files:
        try:
            total += int(getattr(f, "size", 0) or 0)
        except Exception:
            pass
    return total


def system_snapshot() -> Dict[str, str]:
    total, used, free = shutil.disk_usage(os.getcwd())
    cpu = "N/A (install psutil for CPU%)"
    return {
        "disk_used": f"{bytes_fmt(used)} / {bytes_fmt(total)}",
        "disk_free": bytes_fmt(free),
        "cpu": cpu,
    }


# -----------------------------
# State
# -----------------------------
def init_state():
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "docs_count" not in st.session_state:
        st.session_state.docs_count = 0
    if "upload_total" not in st.session_state:
        st.session_state.upload_total = 0
    if "chat_ui" not in st.session_state:
        st.session_state.chat_ui = []
    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []
    if "show_sources" not in st.session_state:
        st.session_state.show_sources = True
    if "k" not in st.session_state:
        st.session_state.k = 4
    if "sidebar_tab" not in st.session_state:
        st.session_state.sidebar_tab = "Documents"
    if "q" not in st.session_state:
        st.session_state.q = ""
    if "_debug" not in st.session_state:
        st.session_state._debug = ""


def reset_chat():
    st.session_state.chat_ui = []
    st.session_state.last_sources = []
    st.session_state._debug = ""
    if st.session_state.conversation is not None:
        try:
            st.session_state.conversation.memory.clear()
        except Exception:
            pass


def clear_index():
    st.session_state.vectorstore = None
    st.session_state.conversation = None
    st.session_state.docs_count = 0
    st.session_state.upload_total = 0
    st.session_state.last_sources = []
    reset_chat()


# -----------------------------
# Send handler
# -----------------------------
def on_send():
    user_q = (st.session_state.get("q") or "").strip()
    if not user_q:
        return

    st.session_state.chat_ui.append({"role": "user", "content": user_q})

    if not env_ok():
        st.session_state.chat_ui.append(
            {"role": "assistant", "content": "OPENAI_API_KEY missing. Add it to your .env."}
        )
        st.session_state.q = ""
        return

    if st.session_state.conversation is None:
        st.session_state.chat_ui.append(
            {"role": "assistant", "content": "Build the index first: Documents → Build index."}
        )
        st.session_state.q = ""
        return

    try:
        result = st.session_state.conversation({"question": user_q})

        raw_answer = strip_html((result.get("answer") or "").strip())
        payload = try_parse_json(raw_answer)

        # Render table/chart JSON as a special message
        if payload and payload.get("type") in ("table", "chart"):
            st.session_state.chat_ui.append({"role": "assistant", "content": "", "viz": payload})
        else:
            answer = raw_answer or "Not found in the provided documents."
            st.session_state.chat_ui.append({"role": "assistant", "content": answer})

        st.session_state.last_sources = collect_sources(result.get("source_documents") or [])

    except Exception as e:
        st.session_state.chat_ui.append({"role": "assistant", "content": f"Error while answering: {e}"})
        st.session_state.last_sources = []
        st.session_state._debug = traceback.format_exc()

    st.session_state.q = ""


# -----------------------------
# Viz renderer
# -----------------------------
def render_viz_payload(viz: dict):
    """
    viz schema:
      type: table|chart
      table: {columns, rows}
      chart: {chart_type,x,y,title}
    """
    if not isinstance(viz, dict):
        return

    t = viz.get("type")
    table = viz.get("table") or {}
    cols = table.get("columns") or []
    rows = table.get("rows") or []

    if not cols or not rows:
        st.info("No table data to display.")
        return

    # normalize row length
    fixed_rows = []
    for r in rows:
        if not isinstance(r, list):
            r = [str(r)]
        if len(r) < len(cols):
            r = r + [""] * (len(cols) - len(r))
        fixed_rows.append(r[: len(cols)])

    df = pd.DataFrame(fixed_rows, columns=cols)
    st.dataframe(df, use_container_width=True)

    if t != "chart":
        return

    c = viz.get("chart") or {}
    chart_type = (c.get("chart_type") or "bar").lower()
    x = c.get("x")
    y = c.get("y")
    title = c.get("title") or "Chart"

    if x not in df.columns or y not in df.columns:
        st.warning("Chart config is missing valid x/y column names.")
        return

    # try numeric conversion for y
    df[y] = pd.to_numeric(df[y], errors="coerce")

    import altair as alt

    base = alt.Chart(df, title=title).encode(x=x, y=y)

    if chart_type == "line":
        chart = base.mark_line()
    elif chart_type == "area":
        chart = base.mark_area()
    elif chart_type == "scatter":
        chart = base.mark_point()
    else:
        chart = base.mark_bar()

    st.altair_chart(chart, use_container_width=True)


# -----------------------------
# App
# -----------------------------
def main():
    load_dotenv()
    st.set_page_config(page_title="GuideX", page_icon="🩺", layout="wide")
    st.markdown(LIGHT_PRO_CSS, unsafe_allow_html=True)
    init_state()

    index_ready = st.session_state.conversation is not None and st.session_state.vectorstore is not None
    st.markdown(topbar(index_ready, st.session_state.docs_count), unsafe_allow_html=True)

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown("## Workspace")
        st.caption("GuideX answers strictly from uploaded PDFs.")

        st.session_state.sidebar_tab = st.radio(
            "Tabs",
            ["Documents", "System"],
            index=0 if st.session_state.sidebar_tab == "Documents" else 1,
        )

        st.markdown("---")
        st.markdown("### Settings")
        st.session_state.show_sources = st.checkbox("Show sources", value=st.session_state.show_sources)
        st.session_state.k = st.slider("Retrieval depth (k)", 2, 8, int(st.session_state.k))

        st.markdown("---")

        if st.session_state.sidebar_tab == "Documents":
            st.markdown("### Upload & Index")
            pdf_docs = st.file_uploader("Upload PDFs", accept_multiple_files=True, type=["pdf"])
            st.session_state.upload_total = total_upload_size(pdf_docs)
            st.caption(f"Selected: {len(pdf_docs) if pdf_docs else 0} • {bytes_fmt(st.session_state.upload_total)}")

            col1, col2 = st.columns(2)
            with col1:
                build = st.button("Build index")
            with col2:
                clear = st.button("Clear index")

            if clear:
                clear_index()
                st.success("Index cleared.")

            if build:
                if not env_ok():
                    st.error("Missing OPENAI_API_KEY.")
                elif not pdf_docs:
                    st.warning("Upload at least one PDF.")
                else:
                    try:
                        with st.spinner("Reading PDFs (OCR only when needed)…"):
                            docs = load_pdf_documents(pdf_docs)

                        if not docs:
                            st.error("No readable text extracted. OCR may have failed or PDFs are empty.")
                        else:
                            with st.spinner("Chunking…"):
                                chunks = chunk_documents(docs)

                            if not chunks:
                                st.error("No usable chunks created. Try other PDFs.")
                            else:
                                with st.spinner("Building index…"):
                                    vs = build_vectorstore(chunks)

                                st.session_state.vectorstore = vs
                                st.session_state.conversation = build_chain(vs, k=int(st.session_state.k))
                                st.session_state.docs_count = len(pdf_docs)
                                reset_chat()
                                st.success("Index ready.")

                    except Exception as e:
                        st.error(f"Build failed: {e}")
                        st.code(traceback.format_exc())

            st.markdown("---")
            st.markdown("### Actions")
            a1, a2 = st.columns(2)
            with a1:
                if st.button("New chat"):
                    reset_chat()
                    st.success("Chat cleared.")
            with a2:
                st.download_button(
                    "Export chat",
                    data=chat_export(st.session_state.chat_ui).encode("utf-8"),
                    file_name="guidex_chat.txt",
                    mime="text/plain",
                    disabled=(len(st.session_state.chat_ui) == 0),
                )

        else:
            st.markdown("### System Overview")
            snap = system_snapshot()
            st.markdown(f"- **Docs indexed:** {st.session_state.docs_count}")
            st.markdown(f"- **Uploaded size:** {bytes_fmt(st.session_state.upload_total)}")
            st.markdown(f"- **Disk used:** {snap['disk_used']}")
            st.markdown(f"- **Disk free:** {snap['disk_free']}")
            st.markdown(f"- **CPU:** {snap['cpu']}")
            st.caption("For real CPU%/RAM: `pip install psutil` and I’ll wire it in.")

    # ---- Main layout ----
    left, right = st.columns([2, 1], gap="large")

    with left:
        chat_parts = []
        if not st.session_state.chat_ui:
            chat_parts.append(
                chat_msg("assistant", "Upload PDFs → Build index → Ask questions. I will only answer from those documents.")
            )
        else:
            for m in st.session_state.chat_ui:
                # For viz messages, we show a short assistant message
                if m.get("role") == "assistant" and m.get("viz"):
                    chat_parts.append(chat_msg("assistant", "Rendered output below (table/chart)."))
                else:
                    chat_parts.append(chat_msg(m["role"], m["content"]))

        st.markdown(card("Chat", "Context-only medical assistant (Light Pro UI)", "".join(chat_parts)), unsafe_allow_html=True)
        st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

        c1, c2 = st.columns([6, 1])
        with c1:
            st.text_input("Ask", key="q", label_visibility="collapsed", placeholder="Ask about the uploaded documents…")
        with c2:
            st.markdown("<div class='primary'>", unsafe_allow_html=True)
            st.button("Send", on_click=on_send)
            st.markdown("</div>", unsafe_allow_html=True)

        # Render any chart/table payloads under the chat card
        for m in st.session_state.chat_ui:
            if m.get("role") == "assistant" and m.get("viz"):
                render_viz_payload(m["viz"])

        if st.session_state.get("_debug"):
            st.error("Debug trace (for dev):")
            st.code(st.session_state["_debug"])

    with right:
        status_text = "Ready" if index_ready else "No index yet"
        status_body = f"<div class='small'><b>Status:</b> {status_text}<br/>Build index in Documents tab.</div>"
        st.markdown(card("Status", "Index & settings", status_body), unsafe_allow_html=True)

        if st.session_state.show_sources:
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            st.markdown(
                card("Sources", "Snippets used for the last answer", sources_html(st.session_state.last_sources)),
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()