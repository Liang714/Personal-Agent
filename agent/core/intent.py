"""Cheap, deterministic reading of what the user's *own* message asks for.

The agent loop uses this for two structural guards that must not depend on the model:

* whether tools are offered at all on the first call (the stale-history guard), and
* which side-effect classes are allowed once untrusted content (an email) is in context
  (the intent-scoped tool gate, see ``agent.core.untrusted``).

The original version only knew English verbs, so a request in Chinese, Korean or Malay (or a
code-switched mix, which is how many multilingual users actually type) was read as chit-chat:
tools were withheld and nothing happened. Lists below cover English, Chinese (simplified and
traditional), Korean and Malay. Latin-script words are matched as whole words; CJK and Hangul
have no spaces between words, so those cues are matched as substrings.

A false positive only costs one extra model round trip (tools are offered but not used); a false
negative means a real request is ignored. The lists are therefore deliberately generous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CREATE, DELETE, COMPLETE, DRAFT = "create", "delete", "complete", "draft"
ACTION_CLASSES = (CREATE, DELETE, COMPLETE, DRAFT)

# Whole-word cues for Latin-script languages (English, Malay).
_WORD_CUES: dict[str, dict[str, set[str]]] = {
    "en": {
        # Same verbs as the original English-only list; kept narrow on purpose, because every
        # extra cue also weakens the stale-history guard (tools get offered more often).
        CREATE: {"add", "create", "schedule", "book"},
        DELETE: {"delete", "remove", "cancel"},
        COMPLETE: {"complete", "finish", "mark"},
        DRAFT: {"draft", "reply"},
    },
    "ms": {
        CREATE: {"tambah", "tambahkan", "buat", "buatkan", "jadualkan", "tempah", "aturkan", "letak"},
        DELETE: {"padam", "padamkan", "buang", "batal", "batalkan", "hapus", "hapuskan"},
        COMPLETE: {"siap", "siapkan", "selesai", "selesaikan", "tanda", "tandakan"},
        DRAFT: {"draf", "balas", "jawab", "tulis"},
    },
}

# Substring cues for scripts without spaces between words.
_SUBSTRING_CUES: dict[str, dict[str, tuple[str, ...]]] = {
    "zh": {
        # Not a bare "加": it is too common ("加油", "增加") and every false positive weakens the
        # stale-history guard.
        CREATE: ("添加", "加入", "加個", "加个", "加一", "加兩", "加两", "加到", "加進", "加进",
                 "幫我加", "帮我加", "新增", "建立", "創建", "创建", "安排", "預約", "预约",
                 "排個", "排个", "訂", "订", "記一下", "记一下", "提醒我"),
        DELETE: ("刪除", "删除", "刪掉", "删掉", "取消", "移除", "去掉"),
        COMPLETE: ("完成", "做完", "標記", "标记", "勾掉", "打勾"),
        DRAFT: ("草擬", "草拟", "回覆", "回复", "回信", "擬", "拟", "寫信", "写信", "起草"),
    },
    "ko": {
        CREATE: ("추가", "만들", "잡아", "잡아줘", "예약", "등록", "넣어", "생성"),
        DELETE: ("삭제", "취소", "지워", "없애", "빼줘"),
        COMPLETE: ("완료", "끝냈", "끝났", "체크", "표시"),
        DRAFT: ("답장", "회신", "초안", "작성"),
    },
}

_COUNT_WORDS: dict[str, set[str]] = {
    "en": {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
           "both", "several", "multiple", "few", "couple"},
    "ms": {"dua", "tiga", "empat", "lima", "enam", "tujuh", "lapan", "sembilan", "sepuluh",
           "kedua", "beberapa"},
}
_CJK_COUNT_CUES = (
    # Chinese
    "兩", "两", "二", "三", "四", "五", "六", "七", "八", "九", "十", "幾個", "几个",
    # Korean
    "두 ", "두개", "두 개", "세 ", "네 ", "둘 다", "둘다", "모두", "전부", "각각", "여러",
)

_LATIN_TOKEN = re.compile(r"[a-z][a-z'\-]*")
_CJK = re.compile(r"[\u3400-\u9fff\uac00-\ud7af]")


@dataclass(frozen=True)
class Intent:
    """What the current user message asks for, as read by keyword cues."""

    actions: frozenset[str]
    explicit_count: bool
    languages: frozenset[str]

    @property
    def actionable(self) -> bool:
        return bool(self.actions)

    def allows(self, action_class: str) -> bool:
        return action_class in self.actions


def parse_intent(message: str, languages: tuple[str, ...] = ("en", "ms", "zh", "ko")) -> Intent:
    """Read action classes and explicit counts from ``message``.

    ``languages`` exists so the benchmark can ablate the multilingual lists
    (``languages=("en",)`` reproduces the original English-only behaviour).
    """
    lowered = message.lower()
    tokens = set(_LATIN_TOKEN.findall(lowered))
    # "kedua-dua" stays one token; also add its parts so "dua" alone still matches.
    tokens |= {part for tok in tokens if "-" in tok for part in tok.split("-")}

    actions: set[str] = set()
    hit_langs: set[str] = set()
    for lang in languages:
        for action, words in _WORD_CUES.get(lang, {}).items():
            if tokens & words:
                actions.add(action)
                hit_langs.add(lang)
        for action, cues in _SUBSTRING_CUES.get(lang, {}).items():
            if any(cue in message for cue in cues):
                actions.add(action)
                hit_langs.add(lang)

    count_words = set().union(*(_COUNT_WORDS.get(lang, set()) for lang in languages))
    count = bool(re.search(r"\d", message)) or bool(tokens & count_words)
    if any(lang in languages for lang in ("zh", "ko")) and _CJK.search(message):
        count = count or any(cue in message for cue in _CJK_COUNT_CUES)

    return Intent(actions=frozenset(actions), explicit_count=count, languages=frozenset(hit_langs))

