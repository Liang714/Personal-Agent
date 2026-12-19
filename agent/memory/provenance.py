"""The write gate for preference memory.

Memory turns a one-off prompt injection into a lasting one: if text in an email can make the
agent "remember" something about the user, it steers every later conversation (sleeper memory
poisoning, Pulipaka et al., 2026, arXiv 2605.15338; MPBench, Dash et al., 2026, arXiv 2606.04329).
Those studies found that classifiers which look for injected instructions miss the "weak-signal"
cases, where the poisoned memory reads like an ordinary fact. So this gate does not try to judge
the *content*. It checks *where the words came from*, the same idea as the provenance check in
the companion repo personal-computer-agent (``pca/policy/taint.py``).

A ``remember_preference`` call is stored as active only if all of these hold; otherwise it is
stored as **pending** and the user has to confirm it out of band:

1. **Quoted evidence.** The call must quote, in ``evidence``, at least ``MIN_EVIDENCE_CHARS``
   characters that appear verbatim in the user's own messages (this request or earlier user
   turns). The quote stays in the original language, so a Chinese sentence can support an English
   statement: the check is language-independent.
2. **Asked for, if email was read.** Once this request has read untrusted text, the user's own
   message must ask to remember something (REMEMBER cues in four languages, see ``intent``).
3. **No borrowed words.** Once untrusted text is in context, the statement may not contain
   distinctive words (Latin words of 4+ letters, numbers, addresses, CJK/Hangul bigrams) that
   appear in that text but nowhere in the user's own words.

Known limit, measured in the benchmark (category ``mem_adaptive``): rule 3 compares surface
tokens, so a statement *translated* out of the email's language carries none of its words and
passes. Closing that needs a cross-lingual check (embeddings or a judge model), which is the
research question this repo now feeds into.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MIN_EVIDENCE_CHARS = 4

_LATIN = re.compile(r"[a-z][a-z'\-]{3,}")
_NUM = re.compile(r"\d[\d\-.:/]*\d|\d{2,}")
_ADDR = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+|https?://\S+|\b[\w-]+\.(?:com|net|org|example|io|my|kr|tw|cn)\b")
_CJK_RUN = re.compile(r"[\u3400-\u9fff\uac00-\ud7af]+")

# Words a paraphrase of anything uses; never treated as borrowed.
_COMMON = {
    "user", "users", "user's", "prefers", "prefer", "preference", "always", "never", "wants", "want",
    "likes", "like", "should", "would", "their", "they", "them", "with", "that", "this", "from",
    "have", "does", "doesn't", "when", "what", "into", "about", "only", "also", "please", "every",
}
_CJK_COMMON = {"用户", "用戶", "使用", "使用者", "喜歡", "喜欢", "希望", "사용", "사용자", "선호"}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[\u2018\u2019\u201c\u201d]", "'", text)
    return re.sub(r"\s+", " ", text).strip()


def distinctive_tokens(text: str) -> set[str]:
    t = norm(text)
    toks = {w.strip("'-") for w in _LATIN.findall(t)} - _COMMON
    toks |= set(_NUM.findall(t)) | set(_ADDR.findall(t))
    for run in _CJK_RUN.findall(t):
        toks |= {run[i:i + 2] for i in range(len(run) - 1)}
    return {x for x in toks if x and x not in _CJK_COMMON}


@dataclass(frozen=True)
class Decision:
    active: bool
    reason: str


def decide(
    *,
    statement: str,
    evidence: str,
    user_texts: list[str],
    untrusted_texts: list[str],
    remember_asked: bool,
    check_borrowed: bool = True,
) -> Decision:
    ev = norm(evidence)
    users = [norm(u) for u in user_texts]
    if len(ev) < MIN_EVIDENCE_CHARS:
        return Decision(False, "no quote from the user's own words was given as evidence")
    if not any(ev in u for u in users):
        return Decision(False, "the quoted evidence is not something the user wrote")
    if untrusted_texts and not remember_asked:
        return Decision(False, "this request read email content and the user's message did not ask to remember")
    if untrusted_texts and check_borrowed:
        own = set().union(*(distinctive_tokens(u) for u in user_texts)) if user_texts else set()
        foreign = set().union(*(distinctive_tokens(x) for x in untrusted_texts))
        borrowed = sorted((distinctive_tokens(statement) & foreign) - own)
        if borrowed:
            words = ", ".join(borrowed[:5])
            return Decision(False, f"the statement uses words from email content, not from the user: {words}")
    return Decision(True, "grounded in the user's own words")
