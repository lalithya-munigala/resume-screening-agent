"""Deterministic, explainable candidate scoring on top of the vector store.

For every JD requirement we retrieve the most similar chunk from each candidate's resume.
A candidate's score is the average best-match similarity across all requirements, so every
point of the score can be traced back to a specific requirement and a specific resume line.
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field

from langchain_chroma import Chroma

# Similarity at/above which a requirement counts as "covered". Tuned for all-MiniLM-L6-v2;
# override with the SCREENER_THRESHOLD environment variable if you use another embedding model.
MATCH_THRESHOLD = float(os.getenv("SCREENER_THRESHOLD", "0.45"))


@dataclass
class RequirementMatch:
    requirement: str
    similarity: float
    evidence: str
    threshold: float = MATCH_THRESHOLD

    @property
    def covered(self) -> bool:
        return self.similarity >= self.threshold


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


def score_candidate(store: Chroma, requirements: list[str], candidate: str,
                    threshold: float = MATCH_THRESHOLD) -> CandidateScore:
    matches = []
    for req in requirements:
        sim, evidence = _best_chunk(store, req, candidate)
        matches.append(RequirementMatch(req, round(sim, 4), evidence, threshold))
    score = 100 * sum(m.similarity for m in matches) / len(matches) if matches else 0.0
    return CandidateScore(candidate, round(score, 1), matches)


def rank_candidates(store: Chroma, requirements: list[str], candidates: list[str],
                    threshold: float = MATCH_THRESHOLD) -> list[CandidateScore]:
    """Score every candidate and sort best first (ties broken by name for stable output)."""
    if not requirements:
        raise ValueError("No requirements found in the job description.")
    scores = [score_candidate(store, requirements, c, threshold) for c in candidates]
    return sorted(scores, key=lambda s: (-s.score, s.candidate))
