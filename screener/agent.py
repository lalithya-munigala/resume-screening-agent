"""The screening agent: an LLM that plans, calls tools, and writes an evidence-based shortlist."""

from __future__ import annotations

import os

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from .screener import Screener
from .tools import make_tools

SYSTEM_PROMPT = """You are a careful, fair technical recruiter assistant.
Your job: shortlist candidates for the job description using ONLY the tools provided.

How to work:
1. Call list_requirements to understand the role.
2. Call rank_all_candidates to get scores.
3. For the top candidates (and any close calls), call requirement_breakdown to check evidence.
4. Use search_resumes to verify any specific skill before you claim a candidate has it.

Rules:
- Base every claim on tool output. Quote short evidence from the resume. Never invent skills.
- Ignore names, gender, age, photos, nationality and college prestige. Judge skills and experience only.
- Scores are a starting point, not the answer: explain when evidence changes the order.
- Be clear about gaps for each candidate.

Final answer format (Markdown):
## Shortlist
1. <candidate> - <score>/100 - one-line verdict
## Why
For each shortlisted candidate: strengths with evidence, and gaps.
## Recommendation
Who to interview first and what to probe in the interview.
"""


def default_llm() -> BaseChatModel:
    """Gemini via LangChain. Needs GOOGLE_API_KEY; model can be changed with GEMINI_MODEL."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"), temperature=0)


def build_agent(screener: Screener, llm: BaseChatModel | None = None):
    return create_agent(llm or default_llm(), tools=make_tools(screener), system_prompt=SYSTEM_PROMPT)


def run_screening(screener: Screener, llm: BaseChatModel | None = None,
                  task: str = "Screen all candidates for this job and give me a shortlist.") -> dict:
    """Run the agent. Returns {'report': final text, 'tool_calls': [tool names in order]}."""
    result = build_agent(screener, llm).invoke({"messages": [{"role": "user", "content": task}]})
    messages = result["messages"]
    tool_calls = [tc["name"] for m in messages for tc in (getattr(m, "tool_calls", None) or [])]
    final = messages[-1]
    report = final.text if isinstance(getattr(final, "text", None), str) else str(final.content)
    return {"report": report, "tool_calls": tool_calls}
