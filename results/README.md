# LLM run logs

Claude Haiku 5.5, 2026-12-01. Each file has every model reply and the verdict for each run.

- `payment_haiku_3x.json`: 22 payment fault plans, 3 runs each.
- `credit_haiku_3x.json`: 32 careful-line credit cases, 3 runs each. Its k02 runs came before a
  harness fix (`race=False` ran draws on overlapping threads), so 2 of its k02 failures were the
  harness's fault, not the model's.
- `credit_haiku_k02_rerun.json`: k02 again after the fix, 3/3 pass. The main README totals use it.
- `pilot_*.json`: the first 3-case pilots.
- `credit_haiku_run.txt`: console output of the credit run.
