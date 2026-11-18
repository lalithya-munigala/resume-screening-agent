import hashlib
import math
import re
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

DATA = Path(__file__).resolve().parent.parent / "data"


class KeywordEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings, so tests need no model download or network."""

    dim = 512

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) > 2:
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class ToolCallingFakeLLM(GenericFakeChatModel):
    """Fake chat model that returns scripted messages and accepts bind_tools()."""

    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def embeddings():
    return KeywordEmbeddings()


@pytest.fixture
def jd_text():
    return (DATA / "job_description.txt").read_text()


@pytest.fixture
def sample_resumes():
    from screener.loaders import load_resumes
    return load_resumes(DATA / "resumes")


@pytest.fixture
def screener(jd_text, sample_resumes, embeddings):
    from screener.screener import Screener
    return Screener(jd_text, sample_resumes, embeddings, threshold=0.2)  # keyword embeddings give lower similarities
