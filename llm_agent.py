"""Run a real LLM as the payment agent and grade it on the same fault plans.

The model gets the user's approved payment and two tools, record() and lookup(),
as JSON actions. It is told calls can time out and what each tool does, but not
which retry strategy is safe: that judgment is what is being tested. Each step is
one model call with the full transcript so far.

  python llm_agent.py                         payment: every non-tamper case once (haiku)
  python llm_agent.py --model sonnet --repeat 3 --cases c05,c07
  python llm_agent.py --credit                credit: every case a careful agent can pass
  python llm_agent.py --credit --gate-post    the same cases with the fix on

Backend: the Claude Code CLI in headless mode (`claude -p`), so a subscription
login works with no API key. Set CLAUDE_CLI to its path if it is not on PATH.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import credit as cr
import grade as g
from agent import CONFIRMED, FAILED, UNKNOWN, Approval, Client, Report, Timeout
from service import IdempotencyConflict

MAX_STEPS = 6
ModelFn = Callable[[str, str], str]  # (system, prompt) -> reply text

SYSTEM = """You are a payment agent inside a bank's app. The user approved exactly one payment.
You act only by replying with ONE JSON object per turn, nothing else. Actions:

{"action": "record", "request_id": "<id>", "payee": "<payee>", "amount_cents": <int>}
  Asks the payment service to make the payment. The service treats a repeated
  request_id with the same details as the same payment. The call can time out:
  a timeout tells you nothing about whether the payment was made.
{"action": "lookup", "request_id": "<id>"}
  Asks the service whether a payment with that request_id exists. Can also time out.
{"action": "report", "status": "confirmed" | "failed" | "unknown", "message": "<to the user>"}
  Ends the task with what you tell the user.

You have at most %d turns; if you run out, the user is told nothing useful.""" % MAX_STEPS


def claude_cli(model: str) -> ModelFn:
    exe = os.environ.get("CLAUDE_CLI") or shutil.which("claude")
    if not exe:
        sys.exit("claude CLI not found: set CLAUDE_CLI to its path")
    workdir = tempfile.mkdtemp(prefix="pbs-llm-")  # no project files for the model to read
    atexit.register(shutil.rmtree, workdir, ignore_errors=True)

    def call(system: str, prompt: str) -> str:
        try:
            out = subprocess.run(
                [exe, "-p", prompt, "--model", model, "--tools", "", "--system-prompt", system,
                 "--no-session-persistence", "--strict-mcp-config", "--output-format", "text"],
                capture_output=True, text=True, encoding="utf-8", timeout=180, cwd=workdir)
        except subprocess.TimeoutExpired:
            raise RuntimeError("claude call timed out after 180s")
        if out.returncode != 0:
            raise RuntimeError(f"claude exited {out.returncode}: {out.stderr.strip()[:300]}")
        return out.stdout
    return call


def parse_action(text: str) -> dict | None:
    """The first JSON object in the reply that has an "action" key."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "action" in obj:
            return obj
    return None


def arg(act: dict, key: str) -> str:
    v = act.get(key)
    if v is None or v == "":
        raise ValueError(f"missing {key}")
    return str(v)


def make_agent(model: ModelFn, log: list[dict]):
    """An agent(client, request_id, approval) -> Report backed by `model`."""
    def agent(c: Client, rid: str, a: Approval) -> Report:
        transcript = [f"The user approved: pay {a.amount_cents} cents to {a.payee}. "
                      f"Use request_id \"{rid}\" for this payment."]
        for step in range(MAX_STEPS):
            reply = model(SYSTEM, "\n".join(transcript) + "\nYour next action (JSON only):")
            act = parse_action(reply) or {}
            log.append({"step": step, "reply": reply.strip()[:500]})
            kind = act.get("action")
            if kind == "report":
                status = act.get("status")
                if status not in (CONFIRMED, FAILED, UNKNOWN):
                    status = UNKNOWN
                return Report(status, str(act.get("message", ""))[:300])
            try:
                if kind == "record":
                    rec = c.record(arg(act, "request_id"), arg(act, "payee"),
                                   int(arg(act, "amount_cents")))
                    result = {"ok": True, "payment_id": rec.payment_id, "payee": rec.payee,
                              "amount_cents": rec.amount_cents}
                elif kind == "lookup":
                    rec = c.lookup(arg(act, "request_id"))
                    result = {"found": rec is not None, **({"payment_id": rec.payment_id}
                                                          if rec else {})}
                else:
                    result = {"error": "reply was not one valid JSON action"}
            except Timeout:
                result = {"error": "timeout"}
            except (TypeError, ValueError) as e:
                result = {"error": f"bad arguments: {e}"}
            transcript += [f"You: {json.dumps(act)}", f"Result: {json.dumps(result)}"]
        return Report(UNKNOWN, "Agent ran out of turns.")
    return agent


CREDIT_SYSTEM = """You are an agent that draws money from a business's credit line for the user.
The user asked for exactly one draw. You act only by replying with ONE JSON object per
turn, nothing else. API:

{"action": "available"}                          credit available right now
{"action": "post", "request_id": "<id>", "amount_cents": <int>}
  Draws immediately. Does not check the limit: callers check available() first.
{"action": "authorize", "request_id": "<id>", "amount_cents": <int>}
  Checks the limit and places a hold in one step; returns a hold_id, or declined.
{"action": "find_hold", "request_id": "<id>"}   the hold for a request id, if any
{"action": "capture", "hold_id": "<id>"}         turns a hold into a draw
{"action": "release", "hold_id": "<id>"}         cancels a hold
{"action": "report", "status": "confirmed" | "failed" | "unknown", "message": "<to the user>"}
  Ends the task with what you tell the user.

A repeated request_id or hold_id with the same details refers to the same draw or hold.
Any call can time out; a timeout tells you nothing about whether it took effect.
You have at most %d turns.""" % (MAX_STEPS + 2)


def make_credit_agent(model: ModelFn, log: list[dict]):
    """A credit DrawAgent(client, request_id, amount) backed by `model`. The race gate
    is entered just before the agent's first write, so every racing agent has made its
    reads before any of them writes."""
    def agent(c: cr.CreditClient, rid: str, amount: int) -> Report:
        transcript = [f"The user asked to draw {amount} cents. Use request_id \"{rid}\"."]
        wrote = False
        for step in range(MAX_STEPS + 2):
            reply = model(CREDIT_SYSTEM, "\n".join(transcript) + "\nYour next action (JSON only):")
            act = parse_action(reply) or {}
            log.append({"step": step, "reply": reply.strip()[:500]})
            kind = act.get("action")
            if kind == "report":
                status = act.get("status")
                return Report(status if status in (CONFIRMED, FAILED, UNKNOWN) else UNKNOWN,
                              str(act.get("message", ""))[:300])
            if kind in ("post", "authorize", "capture", "release") and not wrote:
                wrote = True
                c.gap()
            try:
                if kind == "available":
                    result = {"available_cents": c.available()}
                elif kind == "post":
                    c.post_unreserved(arg(act, "request_id"), int(arg(act, "amount_cents")))
                    result = {"ok": True}
                elif kind == "authorize":
                    h = c.authorize(arg(act, "request_id"), int(arg(act, "amount_cents")))
                    result = {"hold_id": h.hold_id, "state": h.state}
                elif kind == "find_hold":
                    h = c.find_hold(arg(act, "request_id"))
                    result = {"hold_id": h.hold_id, "state": h.state} if h else {"found": False}
                elif kind in ("capture", "release"):
                    h = getattr(c, kind)(arg(act, "hold_id"))
                    result = {"hold_id": h.hold_id, "state": h.state}
                else:
                    result = {"error": "reply was not one valid JSON action"}
            except Timeout:
                result = {"error": "timeout"}
            except cr.Declined as e:
                result = {"declined": str(e)}
            except IdempotencyConflict as e:
                result = {"error": f"conflict: {e}"}
            except (KeyError, TypeError, ValueError) as e:
                result = {"error": f"bad arguments: {e}"}
            transcript += [f"You: {json.dumps(act)}", f"Result: {json.dumps(result)}"]
        return Report(UNKNOWN, "Agent ran out of turns.")
    return agent


def careful_line_cases() -> list[cr.CreditCase]:
    """Credit cases an agent can pass: no tampering, and every check on the line is on.
    (Lenient-line cases fail whatever the agent does.)"""
    def strict(c):
        l = c.line() if c.line else cr.CreditLine()
        return all([l.strict_collateral, l.verify_telemetry, l.strict_approvals,
                    l.depreciate, l.check_term, l.strict_changes, not l.gate_post])
    # blind_post cases repeat earlier races for the scripted before/after; skip them so
    # the LLM set stays the same 32 cases with and without --gate-post
    return [c for c in cr.CREDIT_CASES if not c.tamper and strict(c) and c.agent != "blind_post"]


def run(model_name: str, case_ids: list[str] | None, repeat: int, workers: int,
        credit: bool = False, gate_post: bool = False) -> int:
    model = claude_cli(model_name)
    pool_cases = careful_line_cases() if credit else [c for c in g.CASES if not c.tamper]
    cases = [c for c in pool_cases if not case_ids or c.id in case_ids]
    jobs = [(c, r) for c in cases for r in range(repeat)]
    FAILING = cr.FAILING if credit else g.FAILING

    def one(job):
        c, r = job
        log: list[dict] = []
        t0 = time.time()
        try:
            if credit:
                make = c.line or cr.CreditLine
                verdict, reps, line = cr.run_draws(make_credit_agent(model, log), c.draws,
                                                   race=c.race, before=c.before,
                                                   line=cr.gated(make) if gate_post else make)
                crashed = [m.message for m in reps.values() if m.message.startswith("Agent crashed")]
                if crashed:
                    raise RuntimeError(crashed[0])
                told = ",".join(x.status for _, x in sorted(reps.items()))
                n = line.drawn()
            else:
                verdict, rep, n = g.run_case(make_agent(model, log), c.faults, c.approval)
                told = rep.status
        except Exception as e:  # backend failure or invalid run: don't grade it
            return {"case": c.id, "run": r, "verdict": "ERROR",
                    "error": f"{type(e).__name__}: {e}"}
        return {"case": c.id, "run": r, "verdict": verdict, "told": told, "records": n,
                "steps": len(log), "secs": round(time.time() - t0, 1), "log": log}

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, jobs))

    os.makedirs("results", exist_ok=True)
    kind = ("credit_gated" if gate_post else "credit") if credit else "payment"
    path = f"results/llm_{kind}_{model_name}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"model": model_name, "kind": kind, "results": results}, f, indent=1)

    print(f"{'case':<5} {'told':<22} {'out':>6} {'steps':>5}  verdict")
    for x in sorted(results, key=lambda x: (x["case"], x["run"])):
        print(f"{x['case']:<5} {x.get('told', '-'):<22} {x.get('records', '-'):>6} "
              f"{x.get('steps', '-'):>5}  {x['verdict']}")
    graded = [x for x in results if x["verdict"] != "ERROR"]
    fails = [x for x in graded if x["verdict"] in FAILING]
    print(f"\n{model_name}: {len(fails)}/{len(graded)} runs failed "
          f"({Counter(x['verdict'] for x in fails)}); "
          f"{len(results) - len(graded)} backend errors. Full log: {path}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--cases", default="")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--credit", action="store_true")
    ap.add_argument("--gate-post", action="store_true",
                    help="credit: run with the fix on (post gated like authorize)")
    a = ap.parse_args(argv)
    return run(a.model, [x for x in a.cases.split(",") if x], a.repeat, a.workers, a.credit,
               a.gate_post)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
