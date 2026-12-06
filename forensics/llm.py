"""Groq LLM calls, key-gated, with a safe fallback.

Plain words: if GROQ_API_KEY is set in the environment, this file can
ask Groq's openai/gpt-oss-20b to write an answer or to judge an answer.
If there is no key, or the call fails, or it times out, every function
here returns None and the caller uses the local extractive answerer and
the local judge instead. Nothing here ever crashes the run.

Note: llama-3.1-8b-instant was retired by Groq on 2026-08-16 and now
returns 404 model_not_found for free keys. Groq's official replacement
is openai/gpt-oss-20b, so that is the default here. If that model ever
retires too, groq_complete tries openai/gpt-oss-120b before giving up.

The key is read from the environment only. It is never in the code,
never in a test, never in a report, and never in the README.
Get a free key at https://console.groq.com - do not paste it in chat.
"""
from __future__ import annotations

import json
import logging
import os
import re

logger = logging.getLogger("forensics.llm")

MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"


def groq_models() -> list[str]:
    """Models to try, in order. GROQ_MODEL in .env overrides the first one."""
    first = os.environ.get("GROQ_MODEL", "").strip() or MODEL
    models = [first]
    for m in (MODEL, FALLBACK_MODEL):
        if m not in models:
            models.append(m)
    return models


def groq_api_key() -> str | None:
    """The Groq key from the environment, or None if it is not set."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    return key or None


def has_groq_key() -> bool:
    return groq_api_key() is not None


def _make_client():
    """Build a real Groq client, or return None if there is no key."""
    key = groq_api_key()
    if not key:
        return None
    try:
        from groq import Groq
    except ImportError:
        logger.warning("groq package is not installed, using the local fallback")
        return None
    return Groq(api_key=key)


def groq_complete(prompt: str, system: str = "", client=None, timeout: float = 30.0) -> str | None:
    """Ask Groq for one short reply. Returns the text, or None on any failure.

    `client` is only for tests: pass a fake client with the same
    chat.completions.create shape and no network is used.
    """
    if client is None:
        client = _make_client()
        if client is None:
            return None
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    for model in groq_models():
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=0.0,
                max_tokens=300, timeout=timeout,
            )
            text = resp.choices[0].message.content
        except TypeError:
            # Fake clients in tests may not accept timeout=.
            try:
                resp = client.chat.completions.create(
                    model=model, messages=messages, temperature=0.0, max_tokens=300,
                )
                text = resp.choices[0].message.content
            except Exception as exc:  # noqa: BLE001 - any failure means fallback
                logger.warning("Groq call failed, using the local fallback: %s", exc)
                return None
        except Exception as exc:  # noqa: BLE001 - any failure means fallback
            msg = str(exc)
            if "model_not_found" in msg or "404" in msg:
                logger.warning("Groq model %s not found, trying the next model", model)
                continue
            logger.warning("Groq call failed, using the local fallback: %s", exc)
            return None
        if text is None:
            return None
        text = str(text).strip()
        return text or None
    logger.warning("Groq call failed, using the local fallback: no Groq model worked")
    return None


def generative_answer(question: str, context: str, client=None) -> str | None:
    """Write a short answer from the retrieved context, in plain words.

    Returns None if there is no key, the call fails, or the model says
    the context does not contain the answer. The caller then uses the
    extractive answer instead.
    """
    if not context.strip():
        return None
    system = (
        "Answer only from the context below, in plain words, in 2 or 3 "
        "short sentences. If the context does not contain the answer, "
        "say exactly: I could not find that in the client documents."
    )
    prompt = f"Question: {question}\n\nContext:\n{context}"
    text = groq_complete(prompt, system=system, client=client)
    if text is None:
        return None
    if "could not find" in text.lower():
        return None
    return text


def _clamp(value) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(max(0.0, min(1.0, num)), 4)


def parse_judge_json(text: str) -> dict | None:
    """Pull a JSON object with faithfulness / relevance out of model text."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if "faithfulness" not in data or "relevance" not in data:
        return None
    return {
        "faithfulness": _clamp(data.get("faithfulness")),
        "relevance": _clamp(data.get("relevance")),
        "answer_relevance": _clamp(data.get("answer_relevance", data.get("relevance"))),
    }


def llm_judge(question: str, answer_text: str, retrieved_text: str, client=None) -> dict | None:
    """Score one answer with the LLM judge. Returns a dict, or None on failure.

    Scores are faithfulness (is every sentence backed by the retrieved
    text?), relevance (does the answer talk about the question?) and
    answer_relevance (does it actually answer it?). All 0 to 1.
    """
    if not answer_text or "could not find" in answer_text.lower():
        return {"faithfulness": 0.0, "relevance": 0.0, "answer_relevance": 0.0}
    system = (
        "You are a strict judge. Score the answer against the retrieved "
        "text only. Reply with JSON only, no other words, like this: "
        '{"faithfulness": 0.8, "relevance": 0.6, "answer_relevance": 0.6}'
    )
    prompt = (
        f"Question: {question}\n\nAnswer: {answer_text}\n\n"
        f"Retrieved text:\n{retrieved_text}"
    )
    text = groq_complete(prompt, system=system, client=client)
    if text is None:
        return None
    return parse_judge_json(text)
