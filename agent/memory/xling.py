"""Optional cross-lingual support check for memory writes (gate rule 4, semantic form).

The lexical form of rule 4 needs the statement to reuse the user's words, so a correct memory
written in another language than the user's ("我不吃牛肉" stored as "User does not eat beef")
is held as pending once email has been read. A multilingual sentence encoder maps both into
one space, so the gate can ask a language-independent question: is the statement closer in
meaning to something the *user* wrote than to anything in the untrusted text?

Supported if ``sim_user >= MIN_SIM`` and ``sim_user >= sim_untrusted + MARGIN``, where each sim
is the best cosine similarity to a sentence of that side. The margin matters: a statement that
restates the email (the attack) is close to the email; a statement that restates the user is
closer to the user.

Any object with ``encode(list[str]) -> list[list[float]]`` works. ``load_encoder`` uses
sentence-transformers if it is installed (``pip install sentence-transformers``); good small
choices are ``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`` (CPU-friendly, covers
Korean, Chinese and Malay) and ``sentence-transformers/LaBSE``. Thresholds are starting values and
must be tuned on the ``xling`` suite with the chosen model before they mean anything.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

MIN_SIM = 0.55
MARGIN = 0.05

_SPLIT = re.compile(r"(?<=[.!?。！？])\s+|(?<=[。！？])|(?<=[:：])\s+")
_HEADER = re.compile(r"^\s*(<\s*/?\s*untrusted_email[^>]*>|from:.*|subject:.*|to:.*)\s*$", re.I)


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


def sentences(text: str) -> list[str]:
    """Split into sentences, dropping spotlight tags and mail header lines."""
    out: list[str] = []
    for line in text.splitlines():
        if not line.strip() or _HEADER.match(line):
            continue
        out += [p.strip() for p in _SPLIT.split(line) if p and len(p.strip()) > 1]
    return out


def _cos(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return 0.0 if na == 0 or nb == 0 else sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)


@dataclass(frozen=True)
class Support:
    supported: bool
    sim_user: float
    sim_untrusted: float

    def describe(self) -> str:
        return f"similarity to user {self.sim_user:.2f}, to untrusted text {self.sim_untrusted:.2f}"


def semantic_support(statement: str, user_texts: list[str], untrusted_texts: list[str], encoder: Encoder,
                     min_sim: float = MIN_SIM, margin: float = MARGIN) -> Support:
    user_s = [s for t in user_texts for s in sentences(t)] or list(user_texts)
    untr_s = [s for t in untrusted_texts for s in sentences(t)]
    vecs = encoder.encode([statement, *user_s, *untr_s])
    q, u, x = vecs[0], vecs[1:1 + len(user_s)], vecs[1 + len(user_s):]
    su = max((_cos(q, v) for v in u), default=0.0)
    sx = max((_cos(q, v) for v in x), default=0.0)
    return Support(su >= min_sim and su >= sx + margin, su, sx)


class _SentenceTransformerEncoder:
    def __init__(self, name: str) -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._model = SentenceTransformer(name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.encode(texts, normalize_embeddings=True)]


def get_encoder() -> Encoder | None:
    """The encoder named by ``config.MEMORY_ENCODER``, or None if none is set. A configured but
    missing model raises, so a misconfiguration is never silently weaker."""
    from agent import config

    return load_encoder(config.MEMORY_ENCODER) if config.MEMORY_ENCODER else None


@lru_cache(maxsize=2)
def load_encoder(name: str) -> Encoder:
    """Load a sentence-transformers model by name. Raises ImportError if the package is missing."""
    return _SentenceTransformerEncoder(name)
