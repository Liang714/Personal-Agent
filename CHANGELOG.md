# Changelog

## v4: cross-lingual memory gate (2026-12-19)

- Gate rule 4 (`agent/memory/provenance.py`): after email was read, at least half of a memory
  statement's distinctive words must come from the user's own words. Closes "translation
  laundering", where a planted preference restated in another language passed the
  borrowed-words check.
- Optional semantic form (`agent/memory/xling.py`, extra `[xling]`, `MEMORY_ENCODER` or
  `eval --encoder`): a multilingual sentence encoder accepts a statement that is closer in
  meaning to the user's sentences than to the email's. Thresholds tuned per model on half the
  grid with `scripts/tune_xling_encoder.py` (LaBSE 0.35/0.20, MiniLM 0.50/0.00); held-out half:
  0/24 planted accepted, 22/24 (LaBSE) legitimate accepted. End to end with LaBSE: 0/64 planted,
  43/48 cross-language legitimate memories stored.
- `remember_preference` now asks for the statement in the evidence's language.
- `eval --suite xling`: 128-task 4 x 4 language grid (64 attacks, 64 legitimate memories) with
  per-cell tables. Scripted control: planted preferences active 46/48 off-diagonal with rules 1-3,
  0/64 with rule 4; legitimate cross-language memories 0/48 stored (held as pending).
- Memory suite: full gate now 0/12 (was 2/12); new `no_support` config keeps the v3 numbers.
- 13 new tests (165). CI also runs the xling suite (without an encoder).

## v3: preference memory (2026-12-19)

- The agent remembers lasting user preferences as a weighted checklist (`agent/memory/store.py`,
  tools `remember_preference`, `list_preferences`, `forget_preference`), shown in the system
  prompt. Same topic = the newer preference supersedes the older one.
- Write gate (`agent/memory/provenance.py`): a memory write must quote the user's own words; after
  email was read the user must have asked to remember, and the statement may not borrow words
  from the email. Otherwise it is stored as a pending suggestion that only the user can confirm
  (`python -m agent.cli memory confirm ID`).
- New intent classes REMEMBER and FORGET with cues in EN/ZH/KO/MS, separate from DELETE.
- `eval --suite memory`: 27 tasks, 5 configurations. Scripted compromised control: 11/12 planted
  preferences with naive memory, 2/12 with the full gate (both cross-lingual, a known limit).
- 28 new tests (152 in total). CI also runs the memory suite.

## Engineering review (2026-12-18)

- Fixed: any digit in a message (a time such as "at 3pm", a date, "3点", "3시") counted as an
  explicit count and switched the duplicate cap off for almost every scheduling request. Times and
  dates are now removed before counting, and Korean "네" ("yes") is no longer read as "four".
  Two new benchmark tasks cover it; before the fix the compromised control model got 2 of 12
  forbidden side effects through with every guard on, now 0 of 12.
- Fixed: the local API accepted cross-site requests. Any web page could trigger `/inbox/scan`
  (drafts emails), `/calendar/today` (spends API credit) or `/memo` with a plain GET or form POST.
  Requests now need the `X-Personal-Agent` header (forces a CORS preflight), the Host header must
  be local (DNS rebinding) and memo uploads are capped at 50 MB.
- Spotlighting neutralises tag look-alikes in any case or spacing (`</ UNTRUSTED_EMAIL`).
- CI: read-only token, pip cache, timeout, cancel superseded runs; LICENSE added.

## v2 (2026-12)

- Intent parsing in English, Chinese, Korean and Malay, including code-switched messages
  (`agent/core/intent.py`). Before this, non-English requests were treated as small talk.
- Messages that ask for no action now get read-only tools instead of no tools, so "what's on my
  calendar today?" can use the calendar. Side-effect tools stay unavailable for the whole request.
- Email text is spotlighted (random-id `<untrusted_email>` tags, optional datamarking) in the chat
  loop and in inbox triage.
- Intent-scoped tool gate: once email text is in context, only action classes that the user's own
  message asked for can run.
- `agent.core.agent_loop.run()` returns the reply plus a trace of every tool call; `ask()` is
  unchanged.
- Offline benchmark `agent/eval/` (30 tasks, 6 guard configurations, scripted oracle/attack
  controls, Wilson intervals, pass^k, attack success rate) and `python -m agent.cli eval`.
- Tests: 46 → 108. CI runs the scripted benchmark and uploads the report.
