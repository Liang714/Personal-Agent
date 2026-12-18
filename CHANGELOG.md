# Changelog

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
