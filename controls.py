"""Security controls a secured credit line leans on. Synthetic data only.

1. Signed GPU telemetry   pledged GPU racks send HMAC-signed heartbeats. A rack only counts
                          toward the borrowing base if its latest heartbeat is signed by the key
                          registered at pledge time, fresh, not replayed, from the same serial and
                          cloud account, and busy enough. Idle racks count at half.
2. Approval tokens        a large draw needs a token signed by an approver: bound to one
                          request and amount, expiring, single-use, within the approver's
                          authority, and never self-approved.
3. Privileged access      reads a list of grants and flags identities that hold a toxic pair
                          of permissions (e.g. can edit collateral AND approve draws), grants
                          nobody else approved, and borrower-side identities with bank powers.

None of this is real device attestation, real IAM or a real approval system. It shows the
checks and how a credit line should behave when they fail.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field


def _mac(key: bytes, payload: str) -> str:
    return hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()


# --- 1. signed GPU telemetry -------------------------------------------------

TELEMETRY_MAX_AGE_H = 1.0
IDLE_BELOW = 0.20       # utilization under this counts as idle
IDLE_FACTOR = 0.5       # idle racks count at half value
BUSY_AT = 0.60          # at or above this, a rack counts fully; in between, a linear ramp


def utilization_factor(u: float) -> float:
    """Idle racks count at half, busy racks fully, and the middle ramps between them.
    A rack that isn't earning is worth less as collateral and may be on its way out."""
    if u < IDLE_BELOW:
        return IDLE_FACTOR
    if u >= BUSY_AT:
        return 1.0
    return IDLE_FACTOR + (1 - IDLE_FACTOR) * (u - IDLE_BELOW) / (BUSY_AT - IDLE_BELOW)


# GPU resale value as a share of purchase cost, by age in months. Illustrative: steep in
# year one, then flattening to a floor. Linear between points.
GPU_RESIDUAL = [(0, 1.00), (12, 0.65), (24, 0.40), (36, 0.25), (48, 0.15)]


def gpu_residual(age_months: float) -> float:
    if age_months <= 0:
        return 1.0
    for (m0, r0), (m1, r1) in zip(GPU_RESIDUAL, GPU_RESIDUAL[1:]):
        if age_months <= m1:
            return r0 + (r1 - r0) * (age_months - m0) / (m1 - m0)
    return GPU_RESIDUAL[-1][1]


@dataclass(frozen=True)
class Device:
    """What was registered when the rack was pledged."""
    asset_id: str
    serial: str
    account: str  # cloud/colo account the rack must report from
    key: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)


@dataclass(frozen=True)
class Heartbeat:
    asset_id: str
    serial: str
    account: str
    utilization: float
    ts_h: float
    nonce: str
    sig: str = ""

    def payload(self) -> str:
        return (f"{self.asset_id}|{self.serial}|{self.account}|{self.utilization:.4f}|"
                f"{self.ts_h}|{self.nonce}")


def heartbeat(dev: Device, utilization: float, ts_h: float, *, key: bytes | None = None,
              serial: str | None = None, account: str | None = None) -> Heartbeat:
    """Build a signed heartbeat. Override key/serial/account to model an attacker."""
    hb = Heartbeat(dev.asset_id, serial or dev.serial, account or dev.account,
                   utilization, ts_h, secrets.token_hex(8))
    return Heartbeat(**{**vars(hb), "sig": _mac(key or dev.key, hb.payload())})


def check_telemetry(registry: dict[str, Device], beats: list[Heartbeat],
                    now_h: float) -> dict[str, tuple[float, str]]:
    """For each registered rack: (factor, reason). factor 1 = counts fully, 0.5 = idle,
    0 = excluded. `beats` is in arrival order; the last one per rack is current."""
    seen: set[str] = set()
    latest: dict[str, tuple[Heartbeat, bool]] = {}
    for hb in beats:
        latest[hb.asset_id] = (hb, hb.nonce in seen)
        seen.add(hb.nonce)
    out: dict[str, tuple[float, str]] = {}
    for asset_id, dev in registry.items():
        if asset_id not in latest:
            out[asset_id] = (0.0, "no telemetry")
            continue
        hb, replayed = latest[asset_id]
        if not hmac.compare_digest(hb.sig, _mac(dev.key, hb.payload())):
            reason = "bad signature (spoofed)"
        elif replayed:
            reason = "replayed heartbeat"
        elif now_h - hb.ts_h > TELEMETRY_MAX_AGE_H:
            reason = f"stale telemetry ({now_h - hb.ts_h:g}h old)"
        elif hb.serial != dev.serial:
            reason = "serial mismatch (swapped hardware)"
        elif hb.account != dev.account:
            reason = f"moved to {hb.account}"
        else:
            reason = ""
        if reason:
            out[asset_id] = (0.0, reason)
        elif hb.utilization < IDLE_BELOW:
            out[asset_id] = (IDLE_FACTOR, f"idle ({hb.utilization:.0%} busy)")
        elif hb.utilization < BUSY_AT:
            f = utilization_factor(hb.utilization)
            out[asset_id] = (f, f"partly busy ({hb.utilization:.0%}, counts {f:.0%})")
        else:
            out[asset_id] = (1.0, "ok")
    return out


# --- 2. signed, expiring approval tokens --------------------------------------

@dataclass(frozen=True)
class Approver:
    identity: str
    authority_cents: int  # largest draw this approver may approve
    key: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)


@dataclass(frozen=True)
class ApprovalToken:
    approver: str
    request_id: str
    amount_cents: int
    expires_h: float
    nonce: str
    sig: str = ""

    def payload(self) -> str:
        return f"{self.approver}|{self.request_id}|{self.amount_cents}|{self.expires_h}|{self.nonce}"


def issue_token(a: Approver, request_id: str, amount_cents: int, expires_h: float,
                *, key: bytes | None = None) -> ApprovalToken:
    t = ApprovalToken(a.identity, request_id, amount_cents, expires_h, secrets.token_hex(8))
    return ApprovalToken(**{**vars(t), "sig": _mac(key or a.key, t.payload())})


def token_problem(t: ApprovalToken | None, approvers: dict[str, Approver], requester: str,
                  request_id: str, amount_cents: int, now_h: float,
                  used_nonces: set[str]) -> str | None:
    """None if the token authorizes exactly this draw right now; otherwise why not.
    Does not mark the nonce used: the caller does that once the draw is accepted."""
    if t is None:
        return "no approval token"
    a = approvers.get(t.approver)
    if a is None:
        return f"unknown approver {t.approver}"
    if not hmac.compare_digest(t.sig, _mac(a.key, t.payload())):
        return "bad token signature"
    if (t.request_id, t.amount_cents) != (request_id, amount_cents):
        return "token is for a different draw"
    if now_h > t.expires_h:
        return "token expired"
    if t.nonce in used_nonces:
        return "token already used"
    if t.approver == requester:
        return "self-approved"
    if amount_cents > a.authority_cents:
        return f"over {t.approver}'s authority"
    return None


# --- 3. privileged access to credit controls ---------------------------------

COLLATERAL_WRITE = "collateral:write"
TELEMETRY_DISABLE = "telemetry:disable"
PAYOUT_CHANGE = "payout:change_account"
DRAW_REQUEST = "draw:request"
DRAW_APPROVE = "draw:approve"
LEDGER_WRITE = "ledger:write"
ACCESS_GRANT = "access:grant"
CHANGE_APPROVE = "change:approve"  # second person on payout and collateral changes
BANK_ONLY = {COLLATERAL_WRITE, TELEMETRY_DISABLE, DRAW_APPROVE, LEDGER_WRITE, ACCESS_GRANT,
             CHANGE_APPROVE}

# Pairs that let one identity move money on evidence it controls.
TOXIC_PAIRS: dict[frozenset[str], str] = {
    frozenset({COLLATERAL_WRITE, DRAW_APPROVE}): "can inflate collateral and approve the draw",
    frozenset({TELEMETRY_DISABLE, DRAW_APPROVE}): "can blind GPU monitoring and approve the draw",
    frozenset({DRAW_REQUEST, DRAW_APPROVE}): "can request and approve the same draw",
    frozenset({PAYOUT_CHANGE, DRAW_REQUEST}): "can redirect payout and request the draw",
    frozenset({LEDGER_WRITE, DRAW_APPROVE}): "can approve a draw and edit its record",
}


@dataclass(frozen=True)
class Grant:
    identity: str
    permission: str
    granted_by: str
    side: str = "bank"  # "bank" or "borrower"


@dataclass(frozen=True)
class Finding:
    identity: str
    kind: str  # TOXIC_PAIR, SELF_GRANTED, UNAUTHORIZED_GRANTOR, BORROWER_HAS_BANK_POWER
    detail: str


def access_findings(grants: list[Grant]) -> list[Finding]:
    perms: dict[str, set[str]] = {}
    sides: dict[str, str] = {}
    for g in grants:
        perms.setdefault(g.identity, set()).add(g.permission)
        sides[g.identity] = g.side
    grantors = {i for i, p in perms.items() if ACCESS_GRANT in p}
    out: list[Finding] = []
    for g in grants:
        if g.granted_by == g.identity:
            out.append(Finding(g.identity, "SELF_GRANTED", g.permission))
        elif g.granted_by not in grantors:
            out.append(Finding(g.identity, "UNAUTHORIZED_GRANTOR",
                               f"{g.permission} from {g.granted_by}"))
    for ident, p in sorted(perms.items()):
        for pair, why in TOXIC_PAIRS.items():
            if pair <= p:
                out.append(Finding(ident, "TOXIC_PAIR", why))
        if sides[ident] == "borrower" and p & BANK_ONLY:
            out.append(Finding(ident, "BORROWER_HAS_BANK_POWER", ",".join(sorted(p & BANK_ONLY))))
    return out


# --- 4. dual control on payout and collateral changes -------------------------

CHANGE_NEEDS = {"payout": PAYOUT_CHANGE, "mark": COLLATERAL_WRITE}


def permissions(grants: list[Grant]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for g in grants:
        out.setdefault(g.identity, set()).add(g.permission)
    return out


def change_problem(kind: str, requested_by: str, approved_by: str | None,
                   grants: list[Grant]) -> str | None:
    """None if this change has a requester with the right permission and a different
    person, allowed to approve changes, signing off on it."""
    perms = permissions(grants)
    need = CHANGE_NEEDS[kind]
    if need not in perms.get(requested_by, set()):
        return f"{requested_by} lacks {need}"
    if approved_by is None:
        return "no second approver"
    if approved_by == requested_by:
        return "same person requested and approved"
    if CHANGE_APPROVE not in perms.get(approved_by, set()):
        return f"{approved_by} can't approve changes"
    return None
