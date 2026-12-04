# LLM run logs

Claude Haiku 5.5, 2026-12-01. Each file has every model reply and the verdict for each run.

**Current results (used in the main README):**

- `payment_haiku_3x.json`: 22 payment fault plans, 3 runs each.
- `credit_haiku_v2_3x.json`: 32 careful-line credit cases, 3 runs each, after both harness fixes.
- `credit_haiku_v2_run.txt`: its console output.
- `real_postgres_50x.json`: the real-Postgres race (`real_repro/`), 4 implementations x 7 scenarios x 50 trials, scripted callers.
- `real_postgres_50x_run.txt`: its console output.
- `credit_gated_haiku_3x.json`, `credit_gated_haiku_3x_run.txt`: the same 32 cases with the fix on
  (`--gate-post`), 2026-12-02.

**Superseded, kept for the record:**

- `credit_haiku_3x.json`, `credit_haiku_run.txt`, `credit_haiku_k02_rerun.json`: the first credit
  run. Two harness bugs affected it. `race=False` ran draws on overlapping threads, and the race
  gate quietly gave up after 5 seconds, so slow LLM agents sometimes weren't raced at all (k26
  passed 3/3 there and failed 3/3 once fixed).
- `credit_haiku_v2_race_only.json`: the race cases rerun after the gate fix, before the full rerun.
- `pilot_*.json`: the first 3-case pilots.
