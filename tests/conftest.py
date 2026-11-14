"""Test setup: run offline (hashing embeddings, lexical reranker, no LLM)."""
import os
os.environ.update(EMBEDDING_BACKEND="hash", RERANKER_BACKEND="lexical", LLM_PROVIDER="none")

import pytest
from src.bootstrap import ensure_ready


@pytest.fixture(scope="session", autouse=True)
def ready():
    ensure_ready()


class FakeLLM:
    """Stands in for Claude: records calls, returns scripted text."""
    def __init__(self, answer="OK", label="policy_rag", fail=False):
        self.answer, self.label, self.fail, self.calls = answer, label, fail, []

    def invoke(self, messages):
        from types import SimpleNamespace
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("boom")
        is_classify = "You route questions" in messages[0].content
        return SimpleNamespace(content=self.label if is_classify else self.answer)
