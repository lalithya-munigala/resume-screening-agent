"""Screener: holds one screening session (JD + resumes + vector store)."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from .loaders import chunk_resumes, extract_requirements
from .scoring import MATCH_THRESHOLD, CandidateScore, rank_candidates, score_candidate
from .store import build_vector_store


class Screener:
    def __init__(self, job_description: str, resumes: dict[str, str], embeddings: Embeddings,
                 threshold: float = MATCH_THRESHOLD):
        if not resumes:
            raise ValueError("At least one resume is required.")
        self.job_description = job_description
        self.threshold = threshold
        self.resumes = resumes
        self.requirements = extract_requirements(job_description)
        self.store = build_vector_store(chunk_resumes(resumes), embeddings)

    @property
    def candidates(self) -> list[str]:
        return sorted(self.resumes)

    def rank(self) -> list[CandidateScore]:
        return rank_candidates(self.store, self.requirements, self.resumes, self.threshold)

    def score(self, candidate: str) -> CandidateScore:
        self._check(candidate)
        return score_candidate(self.store, self.requirements, candidate, self.resumes[candidate], self.threshold)

    def search(self, query: str, k: int = 4) -> list[tuple[str, float, str]]:
        """Semantic search across all resumes: [(candidate, similarity, text)]."""
        hits = self.store.similarity_search_with_score(query, k=k)
        return [(d.metadata["candidate"], round(max(0.0, 1 - dist), 4), d.page_content) for d, dist in hits]

    def resume(self, candidate: str) -> str:
        self._check(candidate)
        return self.resumes[candidate]

    def _check(self, candidate: str):
        if candidate not in self.resumes:
            raise KeyError(f"Unknown candidate '{candidate}'. Known: {self.candidates}")
