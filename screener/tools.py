"""LangChain tools the agent can call. Each returns plain text the LLM can read."""

from __future__ import annotations

from langchain_core.tools import tool

from .screener import Screener


def make_tools(screener: Screener):
    @tool
    def list_requirements() -> str:
        """List the requirements extracted from the job description."""
        return "\n".join(f"{i}. {r}" for i, r in enumerate(screener.requirements, 1))

    @tool
    def rank_all_candidates() -> str:
        """Rank every candidate by how well their resume matches the job requirements (0-100)."""
        lines = [f"{i}. {s.candidate}: score {s.score}/100, covers {len(s.covered)}/{len(s.matches)} requirements"
                 for i, s in enumerate(screener.rank(), 1)]
        return "\n".join(lines)

    @tool
    def requirement_breakdown(candidate: str) -> str:
        """Show, for one candidate, which requirements are covered or missing, with the resume evidence for each."""
        try:
            s = screener.score(candidate)
        except KeyError as e:
            return str(e)
        out = [f"{s.candidate}: score {s.score}/100, coverage {s.coverage_pct:.0f}%"]
        for m in s.matches:
            status = "COVERED" if m.covered else "MISSING"
            kw = f", keywords: {', '.join(m.keywords)}" if m.keywords else ""
            out.append(f"- [{status} | semantic {m.similarity:.2f}{kw}] {m.requirement}\n"
                       f"  evidence: {m.evidence[:200]!r}")
        return "\n".join(out)

    @tool
    def search_resumes(query: str) -> str:
        """Semantic search across all resumes for a skill or experience, e.g. 'built RAG pipelines'."""
        hits = screener.search(query)
        return "\n".join(f"- {c} ({sim:.2f}): {text[:200]!r}" for c, sim, text in hits) or "No matches."

    @tool
    def read_resume(candidate: str) -> str:
        """Read a candidate's full resume text."""
        try:
            return screener.resume(candidate)
        except KeyError as e:
            return str(e)

    return [list_requirements, rank_all_candidates, requirement_breakdown, search_resumes, read_resume]
