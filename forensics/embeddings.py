"""Embeddings for LlamaIndex: local hash by default, real model if asked.

Plain words: by default this file turns text into a 256-number vector by
hashing each word into a slot and counting it. Words that appear in both
a question and a document land in the same slots, so similar texts get
similar vectors. No network, no model download, runs offline.

If you set EMBEDDING_MODEL=minilm in the environment, it tries to use
all-MiniLM-L6-v2 from sentence-transformers instead. That model
understands meaning, not just the same words, so retrieval gets better
on questions that use different words than the docs. That package is
optional: it is NOT in requirements.txt because it is heavy (it pulls
in torch). Install it only if you want it:
    pip install sentence-transformers
If the package is missing, or the model cannot be downloaded, this file
logs a warning and falls back to HashEmbedding. It never crashes the run.

In a real client deployment you would use the hosted or MiniLM model.
Nothing else in the code changes when you swap the embedding.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re

from llama_index.core.embeddings import BaseEmbedding

logger = logging.getLogger("forensics.embeddings")

DIM = 256
MINILM_MODEL = "all-MiniLM-L6-v2"


def _vector(text: str, dim: int = DIM) -> list[float]:
    vec = [0.0] * dim
    for word in re.findall(r"[a-z][a-z\-]{2,}", text.lower()):
        slot = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16) % dim
        vec[slot] += 1.0
    length = math.sqrt(sum(v * v for v in vec))
    if length == 0:
        return vec
    return [v / length for v in vec]


class HashEmbedding(BaseEmbedding):
    """Deterministic word-hash embedding. No network, no model download."""

    dim: int = DIM

    @classmethod
    def class_name(cls) -> str:
        return "hash_embedding"

    def _get_text_embedding(self, text: str) -> list[float]:
        return _vector(text, self.dim)

    def _get_query_embedding(self, query: str) -> list[float]:
        return _vector(query, self.dim)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


class MiniLMEmbedding(BaseEmbedding):
    """all-MiniLM-L6-v2 via sentence-transformers. Lazy: loads on first use."""

    dim: int = 384

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model = None

    @classmethod
    def class_name(cls) -> str:
        return "minilm_embedding"

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(MINILM_MODEL)
        return self._model

    def _get_text_embedding(self, text: str) -> list[float]:
        model = self._load()
        return [float(v) for v in model.encode([text])[0]]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


def get_embed_model():
    """Pick the embedding from EMBEDDING_MODEL. Default is the hash one.

    Set EMBEDDING_MODEL=minilm to try MiniLM. On any failure (package
    missing, model download fails) it logs a warning and returns
    HashEmbedding, so the run still works offline.
    """
    wanted = os.environ.get("EMBEDDING_MODEL", "hash").strip().lower()
    if wanted != "minilm":
        return HashEmbedding()
    try:
        model = MiniLMEmbedding()
        # Load now, so a download failure is caught here, not mid-run.
        model._load()
        logger.info("Using MiniLM embedding (%s)", MINILM_MODEL)
        return model
    except Exception as exc:  # noqa: BLE001 - any failure means fallback
        logger.warning(
            "MiniLM embedding not available (%s), using HashEmbedding instead", exc
        )
        return HashEmbedding()
