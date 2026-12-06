"""Phase 2 tests: Groq fixer + judge, key-gated, with fake clients.

No real key, no network. Every Groq test uses a fake client with the
same chat.completions.create shape as the real Groq client.
"""
import os
from pathlib import Path

import pytest

from forensics.embeddings import HashEmbedding, get_embed_model
from forensics.judge import judge, local_judge
from forensics.llm import (
    generative_answer,
    groq_complete,
    has_groq_key,
    llm_judge,
    parse_judge_json,
)
from forensics.rag import answer as rag_answer
from forensics.rag import build_index

ROOT = Path(__file__).parent.parent


# --- fake Groq client, same shape as the real one ---

class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResp:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, text=None, fail=False):
        self.text = text
        self.fail = fail

    def create(self, model, messages, temperature=0.0, max_tokens=300, timeout=None):
        if self.fail:
            raise RuntimeError("fake Groq failure")
        return _FakeResp(self.text)


class _FakeChat:
    def __init__(self, text=None, fail=False):
        self.completions = _FakeCompletions(text=text, fail=fail)


class FakeGroq:
    """Stand-in for groq.Groq. No network, no key."""

    def __init__(self, text=None, fail=False):
        self.chat = _FakeChat(text=text, fail=fail)


def _no_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


# --- groq_complete ---

def test_no_key_returns_none(monkeypatch):
    _no_key(monkeypatch)
    assert has_groq_key() is False
    assert groq_complete("hello") is None


def test_fake_client_returns_text():
    client = FakeGroq(text="Hello from the fake LLM.")
    assert groq_complete("hello", client=client) == "Hello from the fake LLM."


def test_fake_client_failure_returns_none():
    client = FakeGroq(fail=True)
    assert groq_complete("hello", client=client) is None


def test_model_not_found_tries_next_model():
    # llama-3.1-8b-instant was retired by Groq on 2026-08-16 and now
    # returns 404 model_not_found. groq_complete must try the next
    # model (openai/gpt-oss-120b) instead of giving up at once.
    class _FailOnceCompletions:
        def __init__(self):
            self.calls = []

        def create(self, model, messages, temperature=0.0, max_tokens=300, timeout=None):
            self.calls.append(model)
            if len(self.calls) == 1:
                raise RuntimeError("Error code: 404 - model_not_found")
            return _FakeResp("Hello from the fallback model.")

    class _FailOnceChat:
        def __init__(self):
            self.completions = _FailOnceCompletions()

    class _FailOnceClient:
        def __init__(self):
            self.chat = _FailOnceChat()

    client = _FailOnceClient()
    assert groq_complete("hello", client=client) == "Hello from the fallback model."
    assert len(client.chat.completions.calls) == 2
    assert client.chat.completions.calls[0] == "openai/gpt-oss-20b"
    assert client.chat.completions.calls[1] == "openai/gpt-oss-120b"


# --- generative answer ---

def test_generative_answer_no_key_returns_none(monkeypatch):
    _no_key(monkeypatch)
    assert generative_answer("What is X?", "Some context about X.") is None


def test_generative_answer_uses_fake_client():
    client = FakeGroq(text="A public library is open to everyone.")
    text = generative_answer(
        "What is a public library?",
        "A public library is a library accessible by the general public.",
        client=client,
    )
    assert text == "A public library is open to everyone."


def test_generative_answer_says_not_found_returns_none():
    client = FakeGroq(text="I could not find that in the client documents.")
    assert generative_answer("What is X?", "Some context.", client=client) is None


def test_rag_answer_with_fake_groq_uses_generative_text():
    index, _n = build_index(ROOT / "data" / "harbour-library")
    client = FakeGroq(text="A public library is open to everyone.")
    ans = rag_answer(index, "What is a public library?", _client=client)
    assert ans.answer == "A public library is open to everyone."
    assert ans.citations, "generative answer must keep the same citations"
    assert ans.used_fallback is False


def test_rag_answer_falls_back_when_groq_fails(monkeypatch):
    _no_key(monkeypatch)
    index, _n = build_index(ROOT / "data" / "harbour-library")
    client = FakeGroq(fail=True)
    ans = rag_answer(index, "What is a public library?", _client=client)
    # Fallback is the extractive answer: a real sentence from the docs.
    assert "public library" in ans.answer.lower()
    assert ans.used_fallback is False


def test_rag_answer_no_key_is_extractive(monkeypatch):
    _no_key(monkeypatch)
    index, _n = build_index(ROOT / "data" / "harbour-library")
    ans = rag_answer(index, "What is a public library?")
    assert "public library" in ans.answer.lower()
    assert ans.citations


# --- LLM judge ---

def test_parse_judge_json_valid():
    text = 'Some words {"faithfulness": 0.8, "relevance": 0.6, "answer_relevance": 0.7} more words'
    out = parse_judge_json(text)
    assert out == {"faithfulness": 0.8, "relevance": 0.6, "answer_relevance": 0.7}


def test_parse_judge_json_bad_text_returns_none():
    assert parse_judge_json("no json here") is None
    assert parse_judge_json("") is None


def test_parse_judge_json_clamps():
    out = parse_judge_json('{"faithfulness": 1.5, "relevance": -0.2}')
    assert out["faithfulness"] == 1.0
    assert out["relevance"] == 0.0


def test_llm_judge_with_fake_client():
    client = FakeGroq(text='{"faithfulness": 0.9, "relevance": 0.7, "answer_relevance": 0.8}')
    out = llm_judge("What is a public library?", "A public library is open to everyone.", "A public library is a library.", client=client)
    assert out == {"faithfulness": 0.9, "relevance": 0.7, "answer_relevance": 0.8}


def test_llm_judge_failure_returns_none():
    client = FakeGroq(fail=True)
    assert llm_judge("What is X?", "Some answer.", "Some context.", client=client) is None


def test_judge_falls_back_when_llm_fails():
    client = FakeGroq(fail=True)
    text = "A public library is a library accessible by the general public."
    faith, _rel = judge("What is a public library?", text, text, _client=client)
    assert faith == 1.0, "on LLM failure the local judge must take over"


def test_judge_no_key_uses_local(monkeypatch):
    _no_key(monkeypatch)
    text = "A public library is a library accessible by the general public."
    assert judge("What is a public library?", text, text) == local_judge(
        "What is a public library?", text, text
    )


# --- embedding ---

def test_get_embed_model_default_is_hash(monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    assert isinstance(get_embed_model(), HashEmbedding)


def test_get_embed_model_minilm_falls_back_when_package_missing(monkeypatch):
    # sentence-transformers is optional and not installed in this VM.
    # The minilm path must fall back to the hash embedding, never crash.
    monkeypatch.setenv("EMBEDDING_MODEL", "minilm")
    assert isinstance(get_embed_model(), HashEmbedding)


def test_get_embed_model_unknown_name_falls_back(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "something-else")
    assert isinstance(get_embed_model(), HashEmbedding)
