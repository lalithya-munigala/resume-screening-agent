"""Streamlit UI: streamlit run app.py"""

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from screener.loaders import candidate_id, read_text
from screener.screener import Screener
from screener.store import default_embeddings

load_dotenv()
st.set_page_config(page_title="Resume Screening Agent", layout="wide")
st.title("Resume Screening Agent")
st.caption("LangChain agent + sentence-transformer embeddings + ChromaDB + Gemini")


@st.cache_resource
def embeddings():
    return default_embeddings()


def read_upload(f) -> str:
    with tempfile.NamedTemporaryFile(suffix=Path(f.name).suffix, delete=False) as tmp:
        tmp.write(f.getvalue())
    return read_text(tmp.name)


jd = st.text_area("Job description", height=220,
                  value=Path("data/job_description.txt").read_text() if Path("data/job_description.txt").exists() else "")
files = st.file_uploader("Resumes (.pdf, .txt, .md)", type=["pdf", "txt", "md"], accept_multiple_files=True)
use_samples = st.checkbox("Use the sample resumes in data/resumes", value=not files)
use_agent = st.checkbox("Ask the agent for a written shortlist (needs GOOGLE_API_KEY)", value=True)

if st.button("Screen candidates", type="primary"):
    if use_samples:
        resumes = {candidate_id(p): read_text(p) for p in sorted(Path("data/resumes").glob("*.txt"))}
    else:
        resumes = {candidate_id(f.name): read_upload(f) for f in files or []}
    if not jd.strip() or not resumes:
        st.error("Add a job description and at least one resume.")
        st.stop()

    with st.spinner("Embedding resumes and scoring..."):
        screener = Screener(jd, resumes, embeddings())
        ranking = screener.rank()

    st.subheader("Similarity ranking")
    st.dataframe(pd.DataFrame([{"Candidate": s.candidate, "Score /100": s.score,
                                "Requirements covered": f"{len(s.covered)}/{len(s.matches)}"} for s in ranking]),
                 hide_index=True, use_container_width=True)

    for s in ranking:
        with st.expander(f"{s.candidate}: requirement breakdown"):
            for m in s.matches:
                kw = f" · keywords: {', '.join(m.keywords)}" if m.keywords else ""
                st.markdown(f"{'✅' if m.covered else '❌'} **{m.requirement}** (semantic {m.similarity:.2f}{kw})  \n"
                            f"<small>{m.evidence[:220]}</small>", unsafe_allow_html=True)

    if use_agent:
        from screener.agent import run_screening
        with st.spinner("Agent is checking the evidence..."):
            try:
                result = run_screening(screener)
                st.subheader("Agent shortlist")
                st.markdown(result["report"])
                st.caption("Tools used: " + " → ".join(result["tool_calls"]))
            except Exception as e:  # missing key, quota, network
                st.error(f"Agent step failed: {e}")
