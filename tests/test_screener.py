import pytest
from langchain_core.messages import AIMessage

from screener.agent import run_screening
from screener.loaders import chunk_resumes, extract_requirements, load_resumes, read_text
from screener.scoring import MATCH_THRESHOLD, RequirementMatch, find_keywords, key_terms
from screener.screener import Screener
from screener.tools import make_tools

from .conftest import DATA, ToolCallingFakeLLM


# ---------- loading ----------

def test_load_resumes_reads_all_samples(sample_resumes):
    assert sorted(sample_resumes) == [f"candidate_{c}" for c in "abcde"]
    assert all(text.strip() for text in sample_resumes.values())


def test_load_resumes_rejects_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_resumes(tmp_path / "nope")


def test_load_resumes_rejects_empty_folder(tmp_path):
    with pytest.raises(ValueError):
        load_resumes(tmp_path)


def test_read_text_rejects_unsupported_type(tmp_path):
    f = tmp_path / "resume.docx"
    f.write_text("x")
    with pytest.raises(ValueError, match="Unsupported"):
        read_text(f)


def test_chunks_are_tagged_with_candidate(sample_resumes):
    docs = chunk_resumes(sample_resumes, chunk_size=200, overlap=20)
    assert {d.metadata["candidate"] for d in docs} == set(sample_resumes)
    assert all(len(d.page_content) <= 200 for d in docs)


# ---------- requirement extraction ----------

def test_extract_requirements_from_bullets(jd_text):
    reqs = extract_requirements(jd_text)
    assert len(reqs) == 8
    assert reqs[0] == "Strong Python programming skills"


def test_extract_requirements_falls_back_to_sentences():
    reqs = extract_requirements("We need strong Python skills. You should know SQL databases well.")
    assert reqs == ["We need strong Python skills.", "You should know SQL databases well."]


# ---------- scoring & ranking ----------

def test_ranking_puts_relevant_candidates_first(screener):
    ranking = [s.candidate for s in screener.rank()]
    assert ranking == ["candidate_a", "candidate_c", "candidate_e", "candidate_b", "candidate_d"]


def test_scores_are_bounded_and_sorted(screener):
    scores = [s.score for s in screener.rank()]
    assert all(0 <= x <= 100 for x in scores)
    assert scores == sorted(scores, reverse=True)


def test_every_requirement_has_evidence(screener):
    s = screener.score("candidate_a")
    assert len(s.matches) == len(screener.requirements)
    assert all(m.evidence for m in s.matches)


def test_requirement_coverage_rules():
    assert RequirementMatch("r", MATCH_THRESHOLD, "e").covered                    # strong semantic match
    assert not RequirementMatch("r", MATCH_THRESHOLD - 0.01, "e").covered         # weak, no keyword
    assert RequirementMatch("r", 0.1, "e", keywords=["faiss"]).covered            # keyword evidence


def test_key_terms_drop_generic_words_and_plurals():
    assert key_terms("Working with vector databases such as ChromaDB, FAISS or Pinecone") == \
        ["vector", "chromadb", "faiss", "pinecone"]
    assert key_terms("Integrating REST APIs") == ["rest", "api"]


def test_find_keywords_matches_plural_and_case():
    assert find_keywords("Integrating REST APIs", "Integrated the Gemini API") == ["api"]
    assert find_keywords("Experience with CrewAI", "built agents") == []


def test_hybrid_coverage_matches_reality(screener):
    covered = {s.candidate: len(s.covered) for s in screener.rank()}
    assert covered == {"candidate_a": 8, "candidate_c": 7, "candidate_e": 5, "candidate_b": 3, "candidate_d": 0}


def test_keyword_evidence_is_the_matching_resume_line(screener):
    m = next(m for m in screener.score("candidate_c").matches if "vector databases" in m.requirement)
    assert m.keywords == ["faiss"]
    assert "FAISS" in m.evidence


def test_vector_db_requirement_found_for_candidate_a(screener):
    s = screener.score("candidate_a")
    vec = next(m for m in s.matches if "vector databases" in m.requirement)
    assert "ChromaDB" in vec.evidence or "FAISS" in vec.evidence


def test_unknown_candidate_raises(screener):
    with pytest.raises(KeyError):
        screener.score("candidate_z")


def test_search_returns_relevant_candidate(screener):
    top_candidate = screener.search("CrewAI multi-agent planner", k=1)[0][0]
    assert top_candidate == "candidate_a"


def test_screener_requires_resumes(jd_text, embeddings):
    with pytest.raises(ValueError):
        Screener(jd_text, {}, embeddings)


def test_separate_sessions_do_not_mix_candidates(jd_text, embeddings):
    s1 = Screener(jd_text, {"only_one": "Python LangChain RAG"}, embeddings)
    s2 = Screener(jd_text, {"other": "SolidWorks ANSYS"}, embeddings)
    assert {c for c, _, _ in s1.search("Python", k=5)} == {"only_one"}
    assert {c for c, _, _ in s2.search("Python", k=5)} == {"other"}


# ---------- tools ----------

def test_tools_return_readable_text(screener):
    tools = {t.name: t for t in make_tools(screener)}
    assert set(tools) == {"list_requirements", "rank_all_candidates", "requirement_breakdown",
                          "search_resumes", "read_resume"}
    assert "1. Strong Python" in tools["list_requirements"].invoke({})
    assert tools["rank_all_candidates"].invoke({}).startswith("1. candidate_a")
    assert "COVERED" in tools["requirement_breakdown"].invoke({"candidate": "candidate_a"})
    assert "Unknown candidate" in tools["read_resume"].invoke({"candidate": "nobody"})


# ---------- agent loop (fake LLM, no API key needed) ----------

def test_agent_calls_tools_then_reports(screener):
    script = iter([
        AIMessage(content="", tool_calls=[{"name": "list_requirements", "args": {}, "id": "1"}]),
        AIMessage(content="", tool_calls=[{"name": "rank_all_candidates", "args": {}, "id": "2"}]),
        AIMessage(content="", tool_calls=[{"name": "requirement_breakdown",
                                           "args": {"candidate": "candidate_a"}, "id": "3"}]),
        AIMessage(content="## Shortlist\n1. candidate_a"),
    ])
    result = run_screening(screener, llm=ToolCallingFakeLLM(messages=script))
    assert result["tool_calls"] == ["list_requirements", "rank_all_candidates", "requirement_breakdown"]
    assert result["report"].startswith("## Shortlist")


def test_search_and_read_tools(screener):
    tools = {t.name: t for t in make_tools(screener)}
    assert "candidate_a" in tools["search_resumes"].invoke({"query": "CrewAI agents"})
    assert "CrewAI" in tools["read_resume"].invoke({"candidate": "candidate_a"})
    assert "Unknown candidate" in tools["requirement_breakdown"].invoke({"candidate": "nobody"})


def test_read_pdf_resume(tmp_path):
    from reportlab.pdfgen import canvas
    pdf = tmp_path / "candidate_pdf.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 720, "Python LangChain ChromaDB")
    c.save()
    assert "LangChain" in read_text(pdf)


def test_cli_prints_ranking_without_agent(monkeypatch, capsys):
    from screener import cli
    from .conftest import KeywordEmbeddings
    monkeypatch.setattr(cli, "default_embeddings", lambda: KeywordEmbeddings())
    cli.main(["--jd", str(DATA / "job_description.txt"), "--resumes", str(DATA / "resumes"), "--no-agent"])
    out = capsys.readouterr().out
    assert "8 requirements extracted" in out
    assert out.index("candidate_a") < out.index("candidate_d")
