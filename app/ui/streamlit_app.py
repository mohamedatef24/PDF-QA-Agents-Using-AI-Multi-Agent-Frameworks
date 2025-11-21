from __future__ import annotations

import tempfile
from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from app.services.pipeline import PDFQaPipeline


st.set_page_config(page_title="PDF QA Agents", layout="wide")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = PDFQaPipeline()

st.title("📄 Multi-Agent PDF QA with LangGraph")
st.write("Upload a PDF, embed it with LangChain, and ask questions via a LangGraph workflow.")


def persist_upload(upload) -> str:
    suffix = Path(upload.name).suffix or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload.read())
        return tmp.name


uploaded_pdf = st.file_uploader("Upload PDF", type=["pdf"])
question = st.text_input("Ask a question about the PDF")

cols = st.columns(2)
ingest_triggered = False

if uploaded_pdf and cols[0].button("Ingest PDF"):
    pdf_path = persist_upload(uploaded_pdf)
    st.session_state["pdf_path"] = pdf_path
    result = st.session_state.pipeline.ingest(pdf_path)
    st.success(f"Ingested {Path(uploaded_pdf.name).name} with {len(result.get('chunks', []))} chunks.")
    ingest_triggered = True

if question and "pdf_path" in st.session_state and cols[1].button("Ask Question"):
    pdf_path = st.session_state["pdf_path"]
    response = st.session_state.pipeline.ask(pdf_path, question)
    st.subheader("Answer")
    st.write(response.get("answer", "No answer returned."))

    citations = response.get("citations", [])
    if citations:
        st.subheader("Citations")
        for idx, citation in enumerate(citations, start=1):
            st.markdown(
                f"**{idx}. Page {citation.get('page')}** — {citation.get('source')}  \n"
                f"`{citation.get('preview', '')[:200]}...`"
            )
else:
    if question and "pdf_path" not in st.session_state and not ingest_triggered:
        st.info("Please ingest a PDF before asking questions.")

