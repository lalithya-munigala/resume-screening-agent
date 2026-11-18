"""Hybrid, explainable candidate scoring: semantic similarity + exact keyword evidence.

Why hybrid? Embedding similarity captures meaning ("built a semantic search engine" ~ "vector
databases"), but it dilutes specific tool names (ChromaDB, CrewAI, AWS) inside long chunks.
Exact keyword matching catches those names but misses paraphrases. Combining both is the same
idea production search systems use (hybrid retrieval).

For every JD requirement and every candidate we compute:
  semantic  = cosine similarity of the best-matching resume chunk (from ChromaDB)
  keywords  = distinctive requirement terms found verbatim in the resume (e.g. "faiss", "aws")
  score     = 0.5 * semantic + 0.5 * (1 if any keyword found else 0)
  covered   = a keyword was found, OR the semantic match is strong on its own
The candidate's total is the average requirement score (0-100), so every point is traceable.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from langchain_chroma import Chroma

# Semantic similarity that counts as "covered" even without a keyword match. Calibrated for
# all-MiniLM-L6-v2 (its similarities for real matches are often only 0.3-0.6). Override with
# the SCREENER_THRESHOLD environment variable if you change the embedding model.
MATCH_THRESHOLD = float(os.getenv("SCREENER_THRESHOLD", "0.55"))
SEMANTIC_WEIGHT = 0.5

# Words that appear in many requirements but say nothing about a specific skill.
GENERIC_WORDS = {
    "a", "an", "and", "the", "or", "of", "to", "in", "on", "for", "with", "as", "such", "like",
    "using", "use", "via", "into", "from", "at", "by", "is", "are", "be", "our", "you", "your",
    "strong", "good", "basic", "solid", "deep", "hands", "ability", "able", "knowledge",
    "understanding", "familiarity", "familiar", "experience", "experienced", "exposure", "skill",
    "proficiency", "proficient", "working", "work", "building", "build", "based", "application",
    "programming", "fundamental", "concept", "platform", "framework", "tool", "integrating",
    "integration", "database", "system", "related", "etc", "including", "plus", "least", "year",
}


def _normalize(word: str) -> str:
    """Lower-case and drop a plural 's' so 'APIs' matches 'API' and 'pipelines' matches 'pipeline'."""
    word = word.lower()
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word


def _tokens(text: str) -> list[str]:
    return [_normalize(w) for w in re.findall(r"[A-Za-z0-9+#]+", text)]


def key_terms(requirement: str) -> list[str]:
    """Distinctive terms of a requirement, e.g. 'vector databases such as ChromaDB' -> ['vector', 'chromadb']."""
    seen, terms = set(), []
    for t in _tokens(requirement):
        if len(t) > 1 and t not in GENERIC_WORDS and t not in seen:
            seen.add(t)
            terms.append(t)
    return terms


def find_keywords(requirement: str, resume_text: str) -> list[str]:
    resume_vocab = set(_tokens(resume_text))
    return [t for t in key_terms(requirement) if t in resume_vocab]


def _line_with(term: str, resume_text: str) -> str:
    """The resume line that contains a matched term, used as human-readable evidence."""
    for line in resume_text.splitlines():
        if term in _tokens(line):
            return line.strip()
    return ""


@dataclass
class RequirementMatch:
    requirement: str
    similarity: float
    evidence: str
    keywords: list[str] = field(default_factory=list)
    threshold: float = MATCH_THRESHOLD

    @property
    def covered(self) -> bool:
        return bool(self.keywords) or self.similarity >= self.threshold

    @property
    def score(self) -> float:
        return SEMANTIC_WEIGHT * self.similarity + (1 - SEMANTIC_WEIGHT) * (1.0 if self.keywords else 0.0)


@dataclass
class CandidateScore:
    candidate: str
    score: float  # 0-100
    matches: list[RequirementMatch] = field(default_factory=list)

    @property
    def covered(self) -> list[RequirementMatch]:
        return [m for m in self.matches if m.covered]

    @property
    def missing(self) -> list[RequirementMatch]:
        return [m for m in self.matches if not m.covered]

    @property
    def coverage_pct(self) -> float:
        return 100 * len(self.covered) / len(self.matches) if self.matches else 0.0


def _best_chunk(store: Chroma, requirement: str, candidate: str) -> tuple[float, str]:
    """Most similar chunk of one candidate's resume for one requirement (cosine similarity 0-1)."""
    hits = store.similarity_search_with_score(requirement, k=1, filter={"candidate": candidate})
    if not hits:
        return 0.0, ""
    doc, distance = hits[0]
    similarity = max(0.0, min(1.0, 1.0 - distance))  # Chroma returns cosine distance
    return similarity, doc.page_content


def score_candidate(store: Chroma, requirements: list[str], candidate: str, resume_text: str,
                    threshold: float = MATCH_THRESHOLD) -> CandidateScore:
    matches = []
    for req in requirements:
        sim, chunk = _best_chunk(store, req, candidate)
        keywords = find_keywords(req, resume_text)
        evidence = _line_with(keywords[0], resume_text) if keywords else chunk
        matches.append(RequirementMatch(req, round(sim, 4), evidence, keywords, threshold))
    score = 100 * sum(m.score for m in matches) / len(matches) if matches else 0.0
    return CandidateScore(candidate, round(score, 1), matches)


def rank_candidates(store: Chroma, requirements: list[str], resumes: dict[str, str],
                    threshold: float = MATCH_THRESHOLD) -> list[CandidateScore]:
    """Score every candidate and sort best first (ties broken by name for stable output)."""
    if not requirements:
        raise ValueError("No requirements found in the job description.")
    scores = [score_candidate(store, requirements, c, text, threshold) for c, text in sorted(resumes.items())]
    return sorted(scores, key=lambda s: (-s.score, s.candidate))
