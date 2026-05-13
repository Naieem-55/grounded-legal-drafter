"""Embedding model wrapper. Lazy-loaded to keep import time low."""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from src.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _model():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "sentence-transformers not installed. "
            "Install requirements.txt first."
        ) from e
    logger.info("Loading embed model %s", settings.embed_model)
    return SentenceTransformer(settings.embed_model)


def embed(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    m = _model()
    vecs = m.encode(texts, normalize_embeddings=True,
                    convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def embed_one(text: str) -> np.ndarray:
    return embed([text])[0]
