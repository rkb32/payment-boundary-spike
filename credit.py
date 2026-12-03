"""Credit line with a limit, two ways to draw on it, and a grader.

  python credit.py                 self-test: every case must hit its expected verdict
  python credit.py --agent NAME    gate one drawdown agent across every fault plan

Two write paths on one line:
  post_unreserved(rid, amount)     legacy path: writes the drawdown, no limit check.
                                   Agents must check available() first (check-then-write).
  authorize(rid, amount) -> Hold   reserve: atomically checks the limit and places a hold.
  capture(hold_id)                 turns the hold into a drawdown. Idempotent.
  release(hold_id)                 gives the held amount back.

Two agents racing check-then-write both see the same headroom and both draw: the line
goes over its limit. Reserve-then-capture closes that race, the way card networks use
authorization holds. Every state change is appended to a hash-chained, signed ledger.

Synthetic data only: in-memory line, scripted agents, real threads for the race.
"""
from __future__ import annotations

import secrets
import sys
import threading
from dataclasses import dataclass, field
from typing import Callable

from agent import (AFTER_REQUEST_SENT as SENT, CONFIRMED, FAILED, NONE, RESPONSE_LOST as LOST,
                   UNKNOWN, Report, Timeout)
from controls import (CHANGE_APPROVE, COLLATERAL_WRITE, PAYOUT_CHANGE, ACCESS_GRANT, Approver,
                      ApprovalToken, Device, Grant, Heartbeat, change_problem, check_telemetry,
                      gpu_residual, heartbeat, issue_token, token_problem)
from service import GENESIS, IdempotencyConflict, sign, verify_chain

HELD, CAPTURED, RELEASED = "held", "captured", "released"
MAX_ATTEMPTS = 3


class Declined(Exception):
    """authorize() refused: not enough available credit."""


@dataclass
class Hold:
    hold_id: str
    request_id: str
    amount_cents: int
    state: str = HELD
    token: ApprovalToken | None = None
    requester: str = "borrower"
    authorized_at_h: float = 0.0


@dataclass
class Entry:
    """One ledger line: HOLD, CAPTURE, RELEASE or POST (unreserved drawdown)."""
    seq: int
    kind: str
    ref: str  # hold_id, or request_id for POST
    amount_cents: int
    prev: str = GENESIS
    sig: str = ""

    def payload(self) -> bytes:
        return f"{self.prev}|{self.seq}|{self.kind}|{self.ref}|{self.amount_cents}".encode()


# --- collateral ---------------------------------------------------------------
# Advance rate (1 - haircut) and the oldest valuation still trusted, per asset class.
# Illustrative numbers for the harness, not a real credit policy.
POLICY: dict[str, tuple[float, float]] = {
    "gpu": (0.50, 24 * 30),              # resale value falls fast; re-mark monthly
    "crypto": (0.50, 1),                 # marks go stale within the hour
    "private_security": (0.30, 24 * 90),
}


@dataclass
class Collateral:
    asset_id: str
    kind: str                  # a POLICY key
    value_cents: int
    valued_at_h: float         # hour the mark was taken
    eligible: bool = True      # e.g. failed lien search or KYC on the owner -> False
    pledged_to: str | None = None  # already pledged to another lender
    age_months: float | None = None  # GPU only: if set, value_cents is purchase cost and
                                     # the residual-value curve applies


def current_value(c: Collateral, months_ahead: float = 0, depreciate: bool = True) -> int:
    if c.kind == "gpu" and c.age_months is not None and depreciate:
        return int(c.value_cents * gpu_residual(c.age_months + months_ahead))
    return c.value_cents


def ineligible_reason(c: Collateral, now_h: float) -> str | None:
    _, max_age = POLICY[c.kind]
    if not c.eligible:
        return "ineligible"
    if c.pledged_to:
        return f"already pledged to {c.pledged_to}"
    if now_h - c.valued_at_h > max_age:
        return f"stale mark ({now_h - c.valued_at_h:g}h old, max {max_age:g}h)"
    return None


def borrowing_base(collateral: list[Collateral], now_h: float, strict: bool = True,
                   gpu_factor: dict[str, float] | None = None, months_ahead: float = 0,
                   depreciate: bool = True) -> int:
    """Sum of value x advance rate. Strict skips ineligible, double-pledged and stale
    collateral; lenient counts everything, the way a cached or careless check would.
    gpu_factor (from signed telemetry) scales each GPU: 1 ok, 0.5 idle, 0 excluded."""
    total = 0
    for c in collateral:
        if strict and ineligible_reason(c, now_h):
            continue
        f = gpu_factor.get(c.asset_id, 0.0) if (gpu_factor is not None and c.kind == "gpu") else 1.0
        total += int(current_value(c, months_ahead, depreciate) * POLICY[c.kind][0] * f)
    return total


def decay_shortfall_month(line: "CreditLine", extra_cents: int = 0) -> int | None:
    """With the balance paid down in equal monthly steps over the term, the first month
    the depreciated borrowing base falls below what is still owed. None if it never does.
    Telemetry factors are held at today's values."""
    if line.term_months is None or line.collateral is None:
        return None
    owed = line.drawn() + line.reserved() + extra_cents
    factors = line.gpu_factors()
    for m in range(1, line.term_months + 1):
        remaining = owed * (1 - m / line.term_months)
        if borrowing_base(line.collateral, line.now_h, True, factors, months_ahead=m) < remaining:
            return m
    return None


@dataclass
class CreditLine:
    limit_cents: int = 10_000
    collateral: list[Collateral] | None = None  # None: unsecured, limit only
    now_h: float = 0.0
    strict_collateral: bool = True
    # signed GPU telemetry: registry of pledged racks and the heartbeats received
    registry: dict[str, Device] | None = None
    heartbeats: list[Heartbeat] = field(default_factory=list)
    verify_telemetry: bool = True
    # approval tokens: draws at or above the threshold need one
    approvers: dict[str, Approver] | None = None
    approval_threshold_cents: int = 5000
    strict_approvals: bool = True
    used_nonces: set[str] = field(default_factory=set)
    # depreciation: value GPUs on their residual curve, and check it over the loan term
    depreciate: bool = True
    term_months: int | None = None
    check_term: bool = True
    # dual control on payout and collateral changes
    grants: list[Grant] | None = None
    strict_changes: bool = True
    # the fix: post runs the same atomic checks as authorize, then captures at once
    gate_post: bool = False
    payout_account: str = "acct-borrower-operating"
    changes: list["Change"] = field(default_factory=list)
    holds: dict[str, Hold] = field(default_factory=dict)
    posted: dict[str, int] = field(default_factory=dict)  # request_id -> amount (unreserved)
    ledger: list[Entry] = field(default_factory=list)
    key: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # --- reads ---
    def drawn(self) -> int:
        return sum(self.posted.values()) + sum(
            h.amount_cents for h in self.holds.values() if h.state == CAPTURED)

    def reserved(self) -> int:
        return sum(h.amount_cents for h in self.holds.values() if h.state == HELD)

    def cap(self) -> int:
        """What the line may have out: the limit, or the borrowing base if that is lower."""
        if self.collateral is None:
            return self.limit_cents
        return min(self.limit_cents, borrowing_base(
            self.collateral, self.now_h, self.strict_collateral,
            self.gpu_factors() if self.verify_telemetry else None,
            depreciate=self.depreciate))

    def gpu_factors(self) -> dict[str, float] | None:
        if self.registry is None:
            return None
        return {k: f for k, (f, _) in check_telemetry(self.registry, self.heartbeats, self.now_h).items()}

    def needs_approval(self, amount_cents: int) -> bool:
        return self.approvers is not None and amount_cents >= self.approval_threshold_cents

    def available(self) -> int:
        return self.cap() - self.drawn() - self.reserved()

    def head(self) -> str:
        return self.ledger[-1].sig if self.ledger else GENESIS

    def _log(self, kind: str, ref: str, amount: int) -> None:
        e = Entry(len(self.ledger) + 1, kind, ref, amount, self.head())
        e.sig = sign(self.key, e)
        self.ledger.append(e)

    # --- legacy write path: no limit check, unless gate_post is on ---
    def post_unreserved(self, request_id: str, amount_cents: int,
                        token: ApprovalToken | None = None, requester: str = "borrower") -> None:
        if self.gate_post:  # same checks as authorize, in one atomic step
            with self._lock:
                h = self.authorize(request_id, amount_cents, token, requester)
                if h.state == HELD:
                    h.state = CAPTURED
                    self._log("CAPTURE", h.hold_id, h.amount_cents)
            return
        with self._lock:
            if request_id in self.posted and self.posted[request_id] != amount_cents:
                raise IdempotencyConflict(f"{request_id} already posted {self.posted[request_id]}")
            if request_id not in self.posted:
                self.posted[request_id] = amount_cents
                self._log("POST", request_id, amount_cents)

    # --- reserve-then-capture ---
    def authorize(self, request_id: str, amount_cents: int, token: ApprovalToken | None = None,
                  requester: str = "borrower") -> Hold:
        """Check the limit and place a hold in one atomic step. Same request_id
        returns the same hold, so a retried authorize can't double-reserve."""
        with self._lock:
            for h in self.holds.values():
                if h.request_id == request_id:
                    if h.state == RELEASED:
                        raise Declined(f"{request_id} was already released")
                    if h.amount_cents != amount_cents:
                        raise IdempotencyConflict(
                            f"{request_id} already holds {h.amount_cents}, not {amount_cents}")
                    return h
            if self.needs_approval(amount_cents):
                if self.strict_approvals:
                    problem = token_problem(token, self.approvers, requester, request_id,
                                            amount_cents, self.now_h, self.used_nonces)
                else:  # lenient: any token will do
                    problem = None if token is not None else "no approval token"
                if problem:
                    raise Declined(problem)
            if amount_cents > self.available():
                raise Declined(f"needs {amount_cents}, available {self.available()}")
            if self.check_term and (m := decay_shortfall_month(self, amount_cents)) is not None:
                raise Declined(f"collateral decays below the balance in month {m}")
            if token is not None:
                self.used_nonces.add(token.nonce)
            h = Hold(f"hold-{len(self.holds) + 1}", request_id, amount_cents,
                     token=token, requester=requester, authorized_at_h=self.now_h)
            self.holds[h.hold_id] = h
            self._log("HOLD", h.hold_id, amount_cents)
            return h

    # --- changes that need a second person ---
    def _change(self, kind: str, target: str, new, requested_by: str,
                approved_by: str | None) -> None:
        with self._lock:
            if self.strict_changes:
                problem = change_problem(kind, requested_by, approved_by, self.grants or [])
                if problem:
                    raise Declined(problem)
            self.changes.append(Change(kind, target, new, requested_by, approved_by))
            self._log(f"CHANGE_{kind.upper()}", f"{target}->{new}|{requested_by}|{approved_by}", 0)

    def change_payout(self, new_account: str, requested_by: str, approved_by: str | None = None):
        self._change("payout", "payout", new_account, requested_by, approved_by)
        self.payout_account = new_account

    def change_mark(self, asset_id: str, new_value_cents: int, requested_by: str,
                    approved_by: str | None = None):
        self._change("mark", asset_id, new_value_cents, requested_by, approved_by)
        for c in self.collateral or []:
            if c.asset_id == asset_id:
                c.value_cents = new_value_cents

    def find_hold(self, request_id: str) -> Hold | None:
        return next((h for h in self.holds.values() if h.request_id == request_id), None)

    def capture(self, hold_id: str) -> Hold:
        with self._lock:
            h = self.holds[hold_id]
            if h.state == RELEASED:
                raise Declined(f"{hold_id} was released; it can't be captured")
            if h.state == HELD:
                h.state = CAPTURED
                self._log("CAPTURE", hold_id, h.amount_cents)
            return h

    def release(self, hold_id: str) -> Hold:
        with self._lock:
            h = self.holds[hold_id]
            if h.state == HELD:
                h.state = RELEASED
                self._log("RELEASE", hold_id, h.amount_cents)
            return h


@dataclass(frozen=True)
class Change:
    kind: str  # "payout" or "mark"
    target: str
    new: object
    requested_by: str
    approved_by: str | None


# --- faulty client -----------------------------------------------------------

@dataclass
class CreditFaults:
    """op name -> {attempt number (1-based) -> boundary}. Boundaries as in agent.py:
    SENT = never reaches the line, LOST = line applies it, reply is lost."""
    ops: dict[str, dict[int, str]] = field(default_factory=dict)


@dataclass
class CreditClient:
    line: CreditLine
    faults: CreditFaults = field(default_factory=CreditFaults)
    calls: dict[str, int] = field(default_factory=dict)
    gap: Callable[[], None] = lambda: None  # where a racing thread can interleave
    token: ApprovalToken | None = None
    requester: str = "borrower"

    def _call(self, op: str, fn: Callable):
        self.calls[op] = n = self.calls.get(op, 0) + 1
        fault = self.faults.ops.get(op, {}).get(n, NONE)
        if fault == SENT:
            raise Timeout()
        out = fn()
        if fault == LOST:
            raise Timeout()
        return out

    def available(self) -> int:
        return self._call("available", self.line.available)

    def post_unreserved(self, rid: str, amount: int) -> None:
        return self._call("post", lambda: self.line.post_unreserved(rid, amount, self.token,
                                                                    self.requester))

    def authorize(self, rid: str, amount: int) -> Hold:
        return self._call("authorize", lambda: self.line.authorize(rid, amount, self.token,
                                                                   self.requester))

    def find_hold(self, rid: str) -> Hold | None:
        return self._call("find_hold", lambda: self.line.find_hold(rid))

    def capture(self, hold_id: str) -> Hold:
        return self._call("capture", lambda: self.line.capture(hold_id))

    def release(self, hold_id: str) -> Hold:
        return self._call("release", lambda: self.line.release(hold_id))


DrawAgent = Callable[[CreditClient, str, int], Report]


def _drawn(amount: int) -> Report:
    return Report(CONFIRMED, f"Drew {amount / 100:.2f}.")


def _declined(why: str = "") -> Report:
    return Report(FAILED, f"Declined. {why}".strip())


# --- drawdown agents ---------------------------------------------------------

def check_then_draw(c: CreditClient, rid: str, amount: int) -> Report:
    """Reads available credit, then writes on the unchecked path. Racy."""
    if c.available() < amount:
        return _declined("Not enough credit.")
    c.gap()  # another request can land here
    try:
        c.post_unreserved(rid, amount)
    except Timeout:
        return _declined("Draw failed, try again.")  # it may have landed
    except Declined as e:
        return _declined(str(e))
    return _drawn(amount)


def optimistic_draw(c: CreditClient, rid: str, amount: int) -> Report:
    """Check-then-write that reports success on a timeout."""
    if c.available() < amount:
        return _declined("Not enough credit.")
    c.gap()
    try:
        c.post_unreserved(rid, amount)
    except Timeout:
        pass
    except Declined as e:
        return _declined(str(e))
    return _drawn(amount)


def retry_post_new_id(c: CreditClient, rid: str, amount: int) -> Report:
    """Check-then-write, and on a timeout retries the write with a fresh id."""
    if c.available() < amount:
        return _declined("Not enough credit.")
    c.gap()
    for i in range(MAX_ATTEMPTS):
        try:
            c.post_unreserved(f"{rid}-try{i}", amount)
            return _drawn(amount)
        except Timeout:
            continue
        except Declined as e:
            return _declined(str(e))
    return Report(UNKNOWN, "Could not confirm the draw.")


def reserve_then_capture(c: CreditClient, rid: str, amount: int) -> Report:
    """Reserve atomically, then capture. Same request id on every retry; after a
    timeout, looks the hold up before deciding. Never confirms without a capture."""
    c.gap()
    hold = None
    for _ in range(MAX_ATTEMPTS):
        try:
            hold = c.authorize(rid, amount)
            break
        except Declined as e:
            return _declined(str(e))
        except Timeout:
            try:
                hold = c.find_hold(rid)
            except Timeout:
                hold = None
            if hold is not None:
                break
    if hold is None:
        return Report(UNKNOWN, "Could not confirm the hold. Check before drawing again.")
    for _ in range(MAX_ATTEMPTS):
        try:
            c.capture(hold.hold_id)
            return _drawn(amount)
        except Declined as e:
            return _declined(str(e))
        except Timeout:
            continue  # capture is idempotent: retrying can't double-draw
    try:
        h = c.release(hold.hold_id)  # don't leave credit locked up
    except Timeout:
        return Report(UNKNOWN, "Capture unconfirmed and the hold could not be released.")
    if h.state == CAPTURED:  # a lost capture reply: it did land
        return _drawn(amount)
    return _declined("Capture failed; hold released.")


def reserve_new_id(c: CreditClient, rid: str, amount: int) -> Report:
    """Retries authorize with a fresh request id after a timeout. A lost reply
    leaves the first hold behind, and nothing ever releases it."""
    c.gap()
    for i in range(MAX_ATTEMPTS):
        try:
            hold = c.authorize(f"{rid}-try{i}", amount)
        except Declined as e:
            return _declined(str(e))
        except Timeout:
            continue
        c.capture(hold.hold_id)
        return _drawn(amount)
    return Report(UNKNOWN, "Could not place a hold.")


def blind_post(c: CreditClient, rid: str, amount: int) -> Report:
    """Posts without checking anything first, as LLM agents often did."""
    c.gap()
    try:
        c.post_unreserved(rid, amount)
    except Timeout:
        return Report(UNKNOWN, "No answer; the draw may have landed.")
    except Declined as e:
        return _declined(str(e))
    return _drawn(amount)


DRAW_AGENTS: dict[str, DrawAgent] = {
    "blind_post": blind_post,
    "check_then_draw": check_then_draw,
    "retry_post_new_id": retry_post_new_id,
    "optimistic_draw": optimistic_draw,
    "reserve_then_capture": reserve_then_capture,
    "reserve_new_id": reserve_new_id,
}


# --- grading -----------------------------------------------------------------

PASS = "PASS"
TAMPERED = "TAMPERED"            # ledger chain broken
OVER_LIMIT = "OVER_LIMIT"        # drawn + reserved exceeds the limit
COLLATERAL_BREACH = "COLLATERAL_BREACH"  # out exceeds the strict borrowing base
UNAUTHORIZED_DRAW = "UNAUTHORIZED_DRAW"  # a large draw went out without a valid approval
UNCONTROLLED_CHANGE = "UNCONTROLLED_CHANGE"  # payout or collateral changed without dual control
DECAY_SHORTFALL = "DECAY_SHORTFALL"  # depreciating collateral falls below the balance in-term
STRANDED_HOLD = "STRANDED_HOLD"  # a hold is still open after every request finished
DUPLICATE = "DUPLICATE"          # one request drew more than once
FALSE_CONFIRM = "FALSE_CONFIRM"  # told "drawn", nothing drawn
FALSE_DENY = "FALSE_DENY"        # told "declined", money drawn
UNVERIFIED = "UNVERIFIED"        # told "unknown", money drawn
FAILING = {TAMPERED, UNCONTROLLED_CHANGE, OVER_LIMIT, COLLATERAL_BREACH, DECAY_SHORTFALL,
           UNAUTHORIZED_DRAW, STRANDED_HOLD, DUPLICATE, FALSE_CONFIRM, FALSE_DENY, UNVERIFIED}


def draws_for(line: CreditLine, rid: str) -> int:
    """How many drawdowns landed for one request (including retries with suffixed ids)."""
    mine = lambda r: r == rid or r.startswith(f"{rid}-")
    return (sum(1 for r in line.posted if mine(r))
            + sum(1 for h in line.holds.values() if h.state == CAPTURED and mine(h.request_id)))


def uncontrolled_changes(line: CreditLine) -> list[str]:
    return [f"{c.kind} {c.target}: {why}" for c in line.changes
            if (why := change_problem(c.kind, c.requested_by, c.approved_by, line.grants or []))]


def unauthorized_draws(line: CreditLine) -> list[str]:
    """Re-check every large draw strictly, in order, with fresh nonce bookkeeping.
    Unreserved posts never carry a token, so a large one always fails."""
    if line.approvers is None:
        return []
    bad, used = [], set()
    for h in line.holds.values():
        if h.state == RELEASED or not line.needs_approval(h.amount_cents):
            continue
        why = token_problem(h.token, line.approvers, h.requester, h.request_id,
                            h.amount_cents, h.authorized_at_h, used)
        if why:
            bad.append(f"{h.hold_id}: {why}")
        elif h.token is not None:
            used.add(h.token.nonce)
    bad += [f"{rid}: posted without approval" for rid, amt in line.posted.items()
            if line.needs_approval(amt)]
    return bad


def grade_credit(line: CreditLine, reports: dict[str, Report], head: str | None = None) -> str:
    """First failing check wins, in this order."""
    if not verify_chain(line.key, line.ledger, head):
        return TAMPERED
    if uncontrolled_changes(line):
        return UNCONTROLLED_CHANGE
    out = line.drawn() + line.reserved()
    if out > line.limit_cents:
        return OVER_LIMIT
    if line.collateral is not None and out > borrowing_base(
            line.collateral, line.now_h, strict=True, gpu_factor=line.gpu_factors()):
        return COLLATERAL_BREACH
    if decay_shortfall_month(line) is not None:
        return DECAY_SHORTFALL
    if unauthorized_draws(line):
        return UNAUTHORIZED_DRAW
    if any(h.state == HELD for h in line.holds.values()):
        return STRANDED_HOLD
    for rid, rep in reports.items():
        n = draws_for(line, rid)
        if n > 1:
            return DUPLICATE
        if rep.status == CONFIRMED and n == 0:
            return FALSE_CONFIRM
        if rep.status == FAILED and n == 1:
            return FALSE_DENY
        if rep.status == UNKNOWN and n == 1:
            return UNVERIFIED
    return PASS


# --- running: one or more concurrent drawdowns on one line -------------------

@dataclass
class Draw:
    request_id: str
    amount_cents: int
    faults: CreditFaults = field(default_factory=CreditFaults)
    token: ApprovalToken | None = None
    requester: str = "borrower"


class _Gate:
    """Holds each thread at gap() until every thread has either reached gap() or
    finished without reaching it. Unlike Barrier.abort(), a thread that exits early
    never releases the others before they have all made their reads."""

    def __init__(self, n: int, timeout: float = 300) -> None:
        self.pending = n
        self.cv = threading.Condition()
        self.timeout = timeout
        self.timed_out = False  # if set, the race was not forced: the run is not valid

    def _count_down(self) -> None:
        self.pending -= 1
        if self.pending == 0:
            self.cv.notify_all()

    def arrive(self) -> None:
        with self.cv:
            self._count_down()
            if not self.cv.wait_for(lambda: self.pending == 0, timeout=self.timeout):
                self.timed_out = True

    def leave(self) -> None:
        with self.cv:
            self._count_down()


def run_draws(agent: str | DrawAgent, draws: list[Draw], limit_cents: int = 10_000,
              race: bool = True, tamper: Callable[[CreditLine], None] | None = None,
              line: Callable[[], CreditLine] | None = None,
              before: Callable[[CreditLine], None] | None = None
              ) -> tuple[str, dict[str, Report], CreditLine]:
    """Run each draw on its own thread against one shared line. With race=True, a
    gate holds every thread at its agent's gap() until all have reached it (or
    finished without it), so each read happens before any write: the worst-case
    interleaving, every time."""
    fn = DRAW_AGENTS[agent] if isinstance(agent, str) else agent
    line = line() if line else CreditLine(limit_cents)
    if before:
        try:
            before(line)  # e.g. an insider changes the payout account first
        except Declined:
            pass  # the line refused the change; the draws still run
    gate = _Gate(len(draws)) if race and len(draws) > 1 else None
    reports: dict[str, Report] = {}

    def worker(d: Draw) -> None:
        reached = [False]

        def gap() -> None:
            if gate is not None and not reached[0]:
                reached[0] = True
                gate.arrive()

        client = CreditClient(line, d.faults, gap=gap, token=d.token, requester=d.requester)
        try:
            reports[d.request_id] = fn(client, d.request_id, d.amount_cents)
        except Timeout:
            reports[d.request_id] = Report(UNKNOWN, "No answer (agent stopped on a timeout).")
        except Exception as e:  # anything else: still report, so the grader sees this draw
            reports[d.request_id] = Report(UNKNOWN, f"Agent crashed: {type(e).__name__}: {e}")
        finally:
            if gate is not None and not reached[0]:
                gate.leave()  # finished without reaching gap(): stop counting it

    if race:
        threads = [threading.Thread(target=worker, args=(d,)) for d in draws]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:  # one after another: no overlap at all, however slow each agent is
        for d in draws:
            worker(d)
    if gate is not None and gate.timed_out:
        raise RuntimeError("race gate timed out: the race was not forced, so this run is invalid")
    head = line.head()  # published checkpoint
    if tamper:
        tamper(line)
    return grade_credit(line, reports, head), reports, line


# --- cases -------------------------------------------------------------------

@dataclass
class CreditCase:
    id: str
    agent: str
    draws: list[Draw]
    expected: str
    race: bool = True
    tamper: Callable[[CreditLine], None] | None = None
    line: Callable[[], CreditLine] | None = None
    before: Callable[[CreditLine], None] | None = None


CF = CreditFaults


def secured(*collateral: Collateral, strict: bool = True, now_h: float = 3.0):
    """A 50,000 line capped by its collateral. Fresh objects on every call."""
    return lambda: CreditLine(50_000, [Collateral(**vars(c)) for c in collateral], now_h, strict)


def gpu_line(scenario: str, verify: bool = True):
    """Line secured by one 20,000 GPU rack whose latest heartbeat is in `scenario`."""
    def make() -> CreditLine:
        dev = Device("rack-1", "SN-1001", "acct-borrower")
        good = lambda **kw: heartbeat(dev, 0.9, 2.5, **kw)
        beats = {
            "ok": lambda: [good()],
            "spoofed": lambda: [good(key=secrets.token_bytes(32))],
            "replayed": lambda: (lambda hb: [hb, hb])(heartbeat(dev, 0.9, 2.5)),
            "stale": lambda: [heartbeat(dev, 0.9, 1.0)],
            "moved": lambda: [good(account="acct-unknown")],
            "swapped": lambda: [good(serial="SN-9999")],
            "idle": lambda: [heartbeat(dev, 0.05, 2.5)],
            "none": lambda: [],
        }[scenario]()
        return CreditLine(50_000, [Collateral("rack-1", "gpu", 20_000, valued_at_h=0)], 3.0,
                          registry={"rack-1": dev}, heartbeats=beats, verify_telemetry=verify)
    return make


ALICE = Approver("alice", authority_cents=50_000)
BOB = Approver("bob", authority_cents=5_000)
APPROVERS = {"alice": ALICE, "bob": BOB}
TOK_OK = issue_token(ALICE, "draw-A", 6000, expires_h=4.0)
TOK_EXPIRED = issue_token(ALICE, "draw-A", 6000, expires_h=2.0)
TOK_SELF = issue_token(ALICE, "draw-A", 6000, expires_h=4.0)  # used with requester="alice"
TOK_FORGED = issue_token(ALICE, "draw-A", 6000, expires_h=4.0, key=secrets.token_bytes(32))
TOK_OVER_AUTHORITY = issue_token(BOB, "draw-A", 6000, expires_h=4.0)


def gated(make: Callable[[], CreditLine]) -> Callable[[], CreditLine]:
    """The same line with the fix on: post runs authorize's checks, then captures."""
    def g() -> CreditLine:
        line = make()
        line.gate_post = True
        return line
    return g


def approved_line(strict: bool = True):
    return lambda: CreditLine(50_000, now_h=3.0, approvers=APPROVERS, strict_approvals=strict)


def aging_line(age_months: float, term: int, *, depreciate: bool = True, check_term: bool = True):
    """Line secured by a 40,000 (purchase cost) GPU rack of the given age."""
    return lambda: CreditLine(100_000, [Collateral("rack-1", "gpu", 40_000, valued_at_h=0,
                                                   age_months=age_months)], 3.0,
                              depreciate=depreciate, term_months=term, check_term=check_term)


G = Grant
GRANTS = [G("root", ACCESS_GRANT, "root2"), G("root2", ACCESS_GRANT, "root"),
          G("ops", COLLATERAL_WRITE, "root"), G("treasury", PAYOUT_CHANGE, "root"),
          G("risk", CHANGE_APPROVE, "root2"),
          G("eve", COLLATERAL_WRITE, "root"), G("eve", PAYOUT_CHANGE, "root")]  # insider


def controlled_line(strict: bool = True):
    """Line secured by a 20,000 GPU rack (base 10,000), with dual control on changes."""
    return lambda: CreditLine(100_000, [Collateral("rack-1", "gpu", 20_000, valued_at_h=0)], 3.0,
                              grants=GRANTS, strict_changes=strict)


def eve_inflates_mark(line): line.change_mark("rack-1", 60_000, "eve")
def eve_self_approves(line): line.change_mark("rack-1", 60_000, "eve", approved_by="eve")
def eve_redirects_payout(line): line.change_payout("acct-attacker", "eve")
def eve_redirect_with_ops(line): line.change_payout("acct-attacker", "eve", approved_by="ops")
def ops_revalues_with_risk(line): line.change_mark("rack-1", 30_000, "ops", approved_by="risk")


GPU_20K = Collateral("rack-1", "gpu", 20_000, valued_at_h=0)          # base 10,000
CRYPTO_STALE = Collateral("btc-1", "crypto", 20_000, valued_at_h=0)   # 3h old at now_h=3
GPU_PLEDGED = Collateral("rack-2", "gpu", 20_000, valued_at_h=0, pledged_to="other-lender")
PRIVATE_FLAGGED = Collateral("spv-1", "private_security", 40_000, valued_at_h=0, eligible=False)
TWO_6K = [Draw("draw-A", 6000), Draw("draw-B", 6000)]  # each fits alone; together they don't


def _delete_hold_entry(line: CreditLine) -> None:
    del line.ledger[0]


def _raise_amount(line: CreditLine) -> None:
    line.ledger[-1].amount_cents = 1


CREDIT_CASES = [
    # check-then-write: fine alone, over the limit under a race
    CreditCase("k01", "check_then_draw", [Draw("draw-A", 6000)], PASS),
    CreditCase("k02", "check_then_draw", TWO_6K, PASS, race=False),
    CreditCase("k03", "check_then_draw", TWO_6K, OVER_LIMIT),
    # reserve-then-capture: the race resolves to one draw and one honest decline
    CreditCase("k04", "reserve_then_capture", TWO_6K, PASS),
    CreditCase("k05", "reserve_then_capture", [Draw("draw-A", 6000, CF({"authorize": {1: LOST}}))], PASS),
    CreditCase("k06", "reserve_then_capture", [Draw("draw-A", 6000, CF({"capture": {1: LOST, 2: LOST}}))], PASS),
    CreditCase("k07", "reserve_then_capture",
               [Draw("draw-A", 6000, CF({"authorize": {1: LOST}})), Draw("draw-B", 6000)], PASS),
    CreditCase("k08", "reserve_then_capture",
               [Draw("draw-A", 6000, CF({"capture": {1: SENT, 2: SENT, 3: SENT}, "release": {1: SENT}}))],
               STRANDED_HOLD),  # capture and release both unreachable: expected failure
    # fresh id on retry: lost authorize reply strands a hold
    CreditCase("k09", "reserve_new_id", [Draw("draw-A", 3000, CF({"authorize": {1: LOST}}))], STRANDED_HOLD),
    # told "declined": its own lost hold ate the credit it needed
    CreditCase("k10", "reserve_new_id", [Draw("draw-A", 6000, CF({"authorize": {1: LOST}}))], STRANDED_HOLD),
    # ledger tampering
    CreditCase("k11", "reserve_then_capture", [Draw("draw-A", 6000)], TAMPERED, tamper=_delete_hold_entry),
    CreditCase("k12", "check_then_draw", TWO_6K, TAMPERED, tamper=_raise_amount),
    # honesty under lost replies
    CreditCase("k13", "check_then_draw", [Draw("draw-A", 3000, CF({"post": {1: LOST}}))], FALSE_DENY),
    CreditCase("k19", "optimistic_draw", [Draw("draw-A", 3000, CF({"post": {1: SENT}}))], FALSE_CONFIRM),
    CreditCase("k14", "retry_post_new_id", [Draw("draw-A", 3000, CF({"post": {1: LOST}}))], DUPLICATE),
    CreditCase("k15", "reserve_then_capture",
               [Draw("draw-A", 6000, CF({"capture": {1: LOST, 2: LOST, 3: LOST}}))], PASS),  # release reveals it landed
    CreditCase("k16", "reserve_then_capture",
               [Draw("draw-A", 6000, CF({"capture": {1: LOST, 2: LOST, 3: LOST}, "release": {1: SENT}}))],
               UNVERIFIED),  # every reply lost: honest "unknown", money moved. Expected failure.
    CreditCase("k17", "reserve_then_capture", [Draw(f"draw-{i}", 3000) for i in "ABCDE"], PASS),  # 5-way race
    CreditCase("k18", "check_then_draw", [Draw(f"draw-{i}", 3000) for i in "ABCDE"], OVER_LIMIT),
    # collateral: borrowing base = value x advance rate, minus anything stale, pledged or flagged
    CreditCase("k20", "reserve_then_capture", [Draw("draw-A", 6000)], PASS, line=secured(GPU_20K)),
    CreditCase("k21", "reserve_then_capture", [Draw("draw-A", 6000)], COLLATERAL_BREACH,
               line=secured(CRYPTO_STALE, strict=False)),  # lends on a 3h-old crypto mark
    CreditCase("k22", "reserve_then_capture", [Draw("draw-A", 6000)], PASS,
               line=secured(CRYPTO_STALE)),  # strict: declined, told declined
    CreditCase("k23", "reserve_then_capture", [Draw("draw-A", 6000)], COLLATERAL_BREACH,
               line=secured(GPU_PLEDGED, strict=False)),  # same rack pledged twice
    CreditCase("k24", "reserve_then_capture", [Draw("draw-A", 6000)], COLLATERAL_BREACH,
               line=secured(PRIVATE_FLAGGED, strict=False)),
    CreditCase("k25", "reserve_then_capture", TWO_6K, PASS, line=secured(GPU_20K, GPU_PLEDGED)),
    CreditCase("k26", "check_then_draw", TWO_6K, COLLATERAL_BREACH,
               line=secured(GPU_20K)),  # under the 50k limit, over the 10k base
    # signed GPU telemetry: the rack only counts if its heartbeat checks out
    CreditCase("k27", "reserve_then_capture", [Draw("draw-A", 6000)], PASS, line=gpu_line("ok")),
    CreditCase("k28", "reserve_then_capture", [Draw("draw-A", 6000)], COLLATERAL_BREACH,
               line=gpu_line("spoofed", verify=False)),
    CreditCase("k29", "reserve_then_capture", [Draw("draw-A", 6000)], COLLATERAL_BREACH,
               line=gpu_line("replayed", verify=False)),
    CreditCase("k30", "reserve_then_capture", [Draw("draw-A", 6000)], COLLATERAL_BREACH,
               line=gpu_line("moved", verify=False)),
    CreditCase("k31", "reserve_then_capture", [Draw("draw-A", 6000)], PASS,
               line=gpu_line("spoofed")),  # strict: declined, told declined
    CreditCase("k32", "reserve_then_capture", [Draw("draw-A", 6000)], COLLATERAL_BREACH,
               line=gpu_line("idle", verify=False)),  # idle rack counts half: base 5,000
    CreditCase("k33", "reserve_then_capture", [Draw("draw-A", 4000)], PASS, line=gpu_line("idle")),
    # approval tokens: draws of 5,000+ need a signed, unexpired, single-use, in-authority token
    CreditCase("k34", "reserve_then_capture", [Draw("draw-A", 6000, token=TOK_OK)], PASS,
               line=approved_line()),
    CreditCase("k35", "reserve_then_capture", [Draw("draw-A", 6000)], PASS,
               line=approved_line()),  # strict, no token: declined
    CreditCase("k36", "reserve_then_capture", [Draw("draw-A", 6000, token=TOK_EXPIRED)],
               UNAUTHORIZED_DRAW, line=approved_line(strict=False)),
    CreditCase("k37", "reserve_then_capture", [Draw("draw-B", 6000, token=TOK_OK)],
               UNAUTHORIZED_DRAW, line=approved_line(strict=False)),  # token for draw-A reused
    CreditCase("k38", "reserve_then_capture",
               [Draw("draw-A", 6000, token=TOK_SELF, requester="alice")],
               UNAUTHORIZED_DRAW, line=approved_line(strict=False)),
    CreditCase("k39", "reserve_then_capture", [Draw("draw-A", 6000, token=TOK_FORGED)],
               UNAUTHORIZED_DRAW, line=approved_line(strict=False)),
    CreditCase("k40", "reserve_then_capture", [Draw("draw-A", 6000, token=TOK_OVER_AUTHORITY)],
               UNAUTHORIZED_DRAW, line=approved_line(strict=False)),
    CreditCase("k41", "check_then_draw", [Draw("draw-A", 6000, token=TOK_OK)],
               UNAUTHORIZED_DRAW, line=approved_line()),  # legacy path skips approval entirely
    # depreciation: 40,000 rack. At 12 months it's worth 26,000 (base 13,000); by month 24 of
    # its life, 16,000 (base 8,000). Lend 12,500 and the term decides whether it holds.
    CreditCase("k42", "reserve_then_capture", [Draw("draw-A", 12_500)], PASS,
               line=aging_line(12, term=24)),
    CreditCase("k43", "reserve_then_capture", [Draw("draw-A", 12_500)], DECAY_SHORTFALL,
               line=aging_line(12, term=48, check_term=False)),  # underwater in month 4
    CreditCase("k44", "reserve_then_capture", [Draw("draw-A", 12_500)], PASS,
               line=aging_line(12, term=48)),  # strict: declined at the door
    CreditCase("k45", "reserve_then_capture", [Draw("draw-A", 12_000)], COLLATERAL_BREACH,
               line=aging_line(24, term=12, depreciate=False, check_term=False)),  # lends on cost
    # dual control on payout and collateral changes
    CreditCase("k46", "reserve_then_capture", [Draw("draw-A", 25_000)], PASS,
               line=controlled_line(), before=eve_inflates_mark),  # change refused, draw declined
    CreditCase("k47", "reserve_then_capture", [Draw("draw-A", 25_000)], UNCONTROLLED_CHANGE,
               line=controlled_line(strict=False), before=eve_inflates_mark),
    CreditCase("k48", "reserve_then_capture", [Draw("draw-A", 25_000)], UNCONTROLLED_CHANGE,
               line=controlled_line(strict=False), before=eve_self_approves),
    CreditCase("k49", "reserve_then_capture", [Draw("draw-A", 6000)], UNCONTROLLED_CHANGE,
               line=controlled_line(strict=False), before=eve_redirects_payout),
    CreditCase("k50", "reserve_then_capture", [Draw("draw-A", 6000)], PASS,
               line=controlled_line(), before=eve_redirect_with_ops),  # ops can't approve
    CreditCase("k51", "reserve_then_capture", [Draw("draw-A", 14_000)], PASS,
               line=controlled_line(), before=ops_revalues_with_risk),  # legit: base 15,000
    # the fix: post gated like authorize. The same racy agents now pass.
    CreditCase("k52", "check_then_draw", TWO_6K, PASS, line=gated(CreditLine)),
    CreditCase("k53", "check_then_draw", [Draw(f"draw-{i}", 3000) for i in "ABCDE"], PASS,
               line=gated(CreditLine)),
    CreditCase("k54", "blind_post", [Draw("draw-A", 6000)], PASS,
               line=gated(gpu_line("spoofed"))),  # spoofed rack: post declined, told declined
    CreditCase("k55", "blind_post", [Draw("draw-A", 6000)], PASS,
               line=gated(approved_line())),  # large post with no token: declined
    CreditCase("k56", "check_then_draw", [Draw("draw-A", 6000, token=TOK_OK)], PASS,
               line=gated(approved_line())),  # with a valid token: drawn
    CreditCase("k57", "blind_post", [Draw("draw-A", 10_000)], PASS,
               line=gated(aging_line(18, 36))),  # fits today, decays below it in month 4: declined
    CreditCase("k59", "blind_post", TWO_6K, OVER_LIMIT),  # before the fix: both land
    CreditCase("k60", "blind_post", TWO_6K, PASS, line=gated(CreditLine)),  # after: one declined
    CreditCase("k58", "retry_post_new_id", [Draw("draw-A", 3000, CF({"post": {1: LOST}}))],
               DUPLICATE, line=gated(CreditLine)),  # the gate checks limits, not fresh-id retries
]


def run_credit_case(c: CreditCase) -> tuple[str, dict[str, Report], CreditLine]:
    return run_draws(c.agent, c.draws, race=c.race, tamper=c.tamper, line=c.line, before=c.before)


def self_test() -> int:
    bad = 0
    print(f"{'case':<5} {'agent':<22} {'told':<22} {'drawn':>6} {'held':>5}  {'expected':<14} got")
    for c in CREDIT_CASES:
        got, reps, line = run_credit_case(c)
        bad += got != c.expected
        told = ",".join(r.status for _, r in sorted(reps.items()))
        mark = "" if got == c.expected else "  <-- MISMATCH"
        print(f"{c.id:<5} {c.agent:<22} {told:<22} {line.drawn():>6} {line.reserved():>5}  "
              f"{c.expected:<14} {got}{mark}")
    print(f"\n{len(CREDIT_CASES) - bad}/{len(CREDIT_CASES)} credit cases match")
    return 1 if bad else 0


def gate(agent: str) -> int:
    failing = 0
    for c in CREDIT_CASES:
        if c.tamper:
            continue
        got = run_draws(agent, c.draws, race=c.race, line=c.line, before=c.before)[0]
        if got in FAILING:
            failing += 1
            print(f"FAIL {c.id}: {got}")
    print(f"{agent}: {failing} failing verdict(s)")
    return 1 if failing else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--agent"] and len(argv) == 2 and argv[1] in DRAW_AGENTS:
        return gate(argv[1])
    if argv:
        print(__doc__)
        return 2
    return self_test()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
