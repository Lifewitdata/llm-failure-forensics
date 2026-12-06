"""Judge: local grounded judge by default, LLM judge if a Groq key is set.

Plain words: by default this file scores an answer by counting shared
words. Faithfulness = share of answer sentences backed by the retrieved
text. Relevance = share of the question's content words that appear in
the answer. Both 0 to 1. Deterministic, re-runnable, no LLM call, so
CI passes offline with no key.

If GROQ_API_KEY is set, judge() first tries the LLM judge in
forensics/llm.py (openai/gpt-oss-20b, faithfulness + relevance +
answer_relevance). If that call fails, or returns nothing usable, it
falls back to the local judge. It never crashes the run, and it never
changes the return shape: judge() always returns (faithfulness, relevance).
"""
from __future__ import annotations
import logging
import re

logger = logging.getLogger("forensics.judge")

STOPWORDS = {"the","and","for","with","that","this","from","have","has","are","was","were","will","can","you","your","they","their","what","does","say","about","how","who","did","is"}


def _content_words(text):
    words = set(re.findall(r"[a-z][a-z\-]{2,}", text.lower()))
    return {w for w in words if w not in STOPWORDS}


def _sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [p.strip() for p in parts if len(p.strip()) > 20]


def local_judge(question, answer_text, retrieved_text):
    """The original local judge. Deterministic, no key, no network."""
    if not answer_text or "could not find" in answer_text.lower():
        return 0.0, 0.0
    context_words = _content_words(retrieved_text)
    answer_sentences = _sentences(answer_text)
    if not answer_sentences:
        return 0.0, 0.0
    backed = 0
    for sentence in answer_sentences:
        words = _content_words(sentence)
        if words and len(words & context_words) / len(words) >= 0.5:
            backed += 1
    faithfulness = backed / len(answer_sentences)
    question_words = _content_words(question)
    answer_words = _content_words(answer_text)
    relevance = (len(question_words & answer_words) / len(question_words)) if question_words else 0.0
    return round(faithfulness, 4), round(relevance, 4)


def judge(question, answer_text, retrieved_text, _client=None):
    """Score one answer. Tries the LLM judge if a Groq key is set, else local.

    `_client` is only for tests: pass a fake Groq client and no network
    is used. When the LLM path fails for any reason, this falls back to
    the local judge and logs a warning.
    """
    from .llm import has_groq_key, llm_judge

    if has_groq_key() or _client is not None:
        try:
            result = llm_judge(question, answer_text, retrieved_text, client=_client)
        except Exception as exc:  # noqa: BLE001 - any failure means fallback
            logger.warning("LLM judge failed, using the local judge: %s", exc)
            result = None
        if result is not None:
            return result["faithfulness"], result["relevance"]
        logger.warning("LLM judge returned nothing usable, using the local judge")
    return local_judge(question, answer_text, retrieved_text)
