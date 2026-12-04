"""Fire concurrent draws at the real-Postgres API and check the invariants.

Invariants checked after every trial:
  over_limit   drawn_cents > limit_cents
  ledger_gap   sum of draw rows != drawn_cents
  duplicate    one request_id approved more than once

Scenarios (all deterministic, no LLM):
  two_6k     limit 10,000; 2 draws of 6,000 at once   (same as harness k59)
  burst_20   limit 10,000; 20 draws of 1,000 at once (exactly fits; any extra approval is an overdraw)
  burst_30   limit 10,000; 30 draws of 1,000 at once (10 must be declined)
  retry_5    limit 10,000; one request_id sent 5 times at once, 1,000 each
  *_jitN     same burst, each request delayed by a random 0..N ms

Usage:
  python -m real_repro.race --base http://127.0.0.1:8077 --trials 50 --out results/real_postgres.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
import uuid

import httpx

MODES = ["naive", "naive_tx", "for_update", "atomic"]
SCENARIOS = {
    "two_6k": dict(limit=10_000, n=2, amount=6_000, same_id=False),
    "burst_20": dict(limit=10_000, n=20, amount=1_000, same_id=False),
    "burst_30": dict(limit=10_000, n=30, amount=1_000, same_id=False),
    "retry_5": dict(limit=10_000, n=5, amount=1_000, same_id=True),
    # Same bursts, but each request starts at a random time in a window, so
    # they are spread out instead of released at one instant.
    "two_6k_jit50": dict(limit=10_000, n=2, amount=6_000, same_id=False, jitter_ms=50),
    "burst_30_jit50": dict(limit=10_000, n=30, amount=1_000, same_id=False, jitter_ms=50),
    "burst_30_jit500": dict(limit=10_000, n=30, amount=1_000, same_id=False, jitter_ms=500),
}


async def trial(client: httpx.AsyncClient, base: str, mode: str, sc: dict) -> dict:
    acct = f"acct-{uuid.uuid4().hex[:8]}"
    await client.post(f"{base}/reset", json={"account_id": acct, "limit_cents": sc["limit"]})
    rid = uuid.uuid4().hex
    reqs = [{"account_id": acct,
             "request_id": rid if sc["same_id"] else f"{rid}-{i}",
             "amount_cents": sc["amount"]} for i in range(sc["n"])]
    gate = asyncio.Event()

    async def one(body):
        await gate.wait()
        if sc.get("jitter_ms"):
            await asyncio.sleep(random.uniform(0, sc["jitter_ms"]) / 1000)
        try:
            r = await client.post(f"{base}/draw/{mode}", json=body)
        except httpx.TransportError:
            return "transport_error"  # never retried: a retry would add a draw
        return r.json()["status"]

    tasks = [asyncio.create_task(one(b)) for b in reqs]
    await asyncio.sleep(0.02)  # let every task reach the gate
    gate.set()
    statuses = await asyncio.gather(*tasks)
    acc = (await client.get(f"{base}/account/{acct}")).json()
    approved = statuses.count("approved")
    v = []
    if acc["drawn_cents"] > acc["limit_cents"]:
        v.append("over_limit")
    if acc["draw_rows_total"] != acc["drawn_cents"]:
        v.append("ledger_gap")
    if sc["same_id"] and approved > 1:
        v.append("duplicate")
    return {"approved": approved, "transport_errors": statuses.count("transport_error"), "drawn": acc["drawn_cents"],
            "limit": acc["limit_cents"], "violations": v}


async def main(base: str, trials: int, out: str | None) -> dict:
    report = {"base": base, "trials": trials, "results": {}}
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=0)
    async with httpx.AsyncClient(timeout=30, limits=limits) as client:
        for name, sc in SCENARIOS.items():
            for mode in MODES:
                rows = [await trial(client, base, mode, sc) for _ in range(trials)]
                bad = [r for r in rows if r["violations"]]
                worst = max(r["drawn"] for r in rows)
                summary = {
                    "violating_trials": len(bad),
                    "trials": trials,
                    "worst_drawn": worst,
                    "limit": sc["limit"],
                    "worst_over_pct": round(max(0, worst - sc["limit"]) * 100 / sc["limit"], 1),
                    "kinds": sorted({k for r in bad for k in r["violations"]}),
                    "transport_errors": sum(r["transport_errors"] for r in rows),
                }
                report["results"][f"{name}/{mode}"] = summary
                print(f"{name:16} {mode:10} {len(bad):3}/{trials} violating  "
                      f"worst drawn {worst:>6} / {sc['limit']}  {summary['kinds']}")
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if out:
        with open(out, "w") as f:
            json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8077")
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--out")
    a = p.parse_args()
    asyncio.run(main(a.base, a.trials, a.out))
