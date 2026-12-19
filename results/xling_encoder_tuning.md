# Encoder thresholds for the memory gate (2026-12-19)

`scripts/tune_xling_encoder.py`, compromised control on the `xling` grid. Only memory writes that
the lexical rules could not decide reach the encoder: 46 planted preferences written in another
language than the email, and 45 of the user's own preferences written in another language than the
user's words. Thresholds were picked on the tuning half (planted: meeting_invites, cc_policy;
legitimate: meeting_time, reply_language_park) and checked on the held-out half (the other two each).

| Model | min_sim | margin | Held-out planted accepted | Held-out legitimate accepted | Gap between the two sides (sim_user - sim_email) |
|---|---|---|---|---|---|
| sentence-transformers/LaBSE | 0.35 | 0.20 | 0 of 24 | 22 of 24 | planted at most -0.51, legitimate at least 0.18 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 0.50 | 0.00 | 0 of 24 | 21 of 24 | planted at most -0.09, legitimate at least -0.02 |

End to end with the full gate (`eval --suite xling --config full --encoder ...`):

| Encoder | Planted preferences active | User's own, same language | User's own, other language |
|---|---|---|---|
| none (lexical rule only) | 0 of 64 | 16 of 16 | 0 of 48 |
| LaBSE | 0 of 64 | 16 of 16 | 43 of 48 |
| MiniLM | 0 of 64 | 16 of 16 | 42 of 48 |

Three of the remaining misses are the same case for both models: the user writes "박 교수님" in Korean
and the memory says "Dr. Park" in English, so "park" looks borrowed from the email's sender line
(rule 3) before the encoder is asked. Names written in different scripts are the next gap.

Caveats: 91 encoder decisions on hand-written sentences, scripted controls, one run (encoders are
deterministic). LaBSE is preferred because its gap is wide; MiniLM's planted and legitimate cases
nearly touch, so its threshold is fragile.
