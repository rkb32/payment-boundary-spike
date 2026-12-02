import secrets

import pytest

import controls as ct
import credit as cr


# --- signed GPU telemetry ---

def _check(scenario):
    line = cr.gpu_line(scenario)()
    return ct.check_telemetry(line.registry, line.heartbeats, line.now_h)["rack-1"]


@pytest.mark.parametrize("scenario,factor,reason", [
    ("ok", 1.0, "ok"),
    ("spoofed", 0.0, "bad signature"),
    ("replayed", 0.0, "replayed"),
    ("stale", 0.0, "stale telemetry"),
    ("moved", 0.0, "moved to acct-unknown"),
    ("swapped", 0.0, "serial mismatch"),
    ("idle", 0.5, "idle"),
    ("none", 0.0, "no telemetry"),
])
def test_telemetry_reasons(scenario, factor, reason):
    f, why = _check(scenario)
    assert f == factor and why.startswith(reason)


@pytest.mark.parametrize("scenario,base", [("ok", 10_000), ("idle", 5_000), ("spoofed", 0),
                                           ("replayed", 0), ("moved", 0), ("none", 0)])
def test_strict_line_base_follows_telemetry(scenario, base):
    assert cr.gpu_line(scenario)().cap() == base


def test_lenient_line_ignores_telemetry():
    assert cr.gpu_line("spoofed", verify=False)().cap() == 10_000


def test_tampered_heartbeat_field_breaks_signature():
    dev = ct.Device("rack-1", "SN-1", "acct")
    hb = ct.heartbeat(dev, 0.9, 2.5)
    forged = ct.Heartbeat(**{**vars(hb), "utilization": 0.99, "account": "acct"})
    assert ct.check_telemetry({"rack-1": dev}, [forged], 3.0)["rack-1"][1].startswith("bad signature")


# --- approval tokens ---

def _problem(tok, requester="borrower", rid="draw-A", amount=6000, now=3.0, used=()):
    return ct.token_problem(tok, cr.APPROVERS, requester, rid, amount, now, set(used))


@pytest.mark.parametrize("tok,kw,reason", [
    (None, {}, "no approval token"),
    (cr.TOK_EXPIRED, {}, "token expired"),
    (cr.TOK_OK, {"rid": "draw-B"}, "token is for a different draw"),
    (cr.TOK_OK, {"amount": 6001}, "token is for a different draw"),
    (cr.TOK_SELF, {"requester": "alice"}, "self-approved"),
    (cr.TOK_FORGED, {}, "bad token signature"),
    (cr.TOK_OVER_AUTHORITY, {}, "over bob's authority"),
])
def test_token_problems(tok, kw, reason):
    assert _problem(tok, **kw) == reason


def test_valid_token_and_replay():
    assert _problem(cr.TOK_OK) is None
    assert _problem(cr.TOK_OK, used={cr.TOK_OK.nonce}) == "token already used"


def test_unknown_approver():
    mallory = ct.Approver("mallory", 10**9)
    assert _problem(ct.issue_token(mallory, "draw-A", 6000, 4.0)) == "unknown approver mallory"


def test_strict_line_declines_with_reason_and_burns_nonce():
    line = cr.approved_line()()
    with pytest.raises(cr.Declined, match="token expired"):
        line.authorize("draw-A", 6000, cr.TOK_EXPIRED)
    line.authorize("draw-A", 6000, cr.TOK_OK)
    assert cr.TOK_OK.nonce in line.used_nonces


def test_small_draws_need_no_token():
    line = cr.approved_line()()
    line.authorize("small", 4999)
    assert line.reserved() == 4999


@pytest.mark.parametrize("cid,reason", [("k36", "token expired"), ("k37", "different draw"),
                                        ("k38", "self-approved"), ("k39", "bad token signature"),
                                        ("k40", "over bob's authority"),
                                        ("k41", "posted without approval")])
def test_unauthorized_cases_fail_for_the_stated_reason(cid, reason):
    case = next(c for c in cr.CREDIT_CASES if c.id == cid)
    _, _, line = cr.run_credit_case(case)
    found = cr.unauthorized_draws(line)
    assert len(found) == 1 and reason in found[0]


# --- privileged access ---

G = ct.Grant
ADMIN = [G("root", ct.ACCESS_GRANT, "root-bootstrap")]  # flagged: bootstrap is not a grantor


def _kinds(grants):
    return {(f.identity, f.kind) for f in ct.access_findings(grants)}


def test_clean_separation_of_duties_has_no_findings():
    grants = [G("root", ct.ACCESS_GRANT, "root2"), G("root2", ct.ACCESS_GRANT, "root"),
              G("ops", ct.COLLATERAL_WRITE, "root"), G("credit", ct.DRAW_APPROVE, "root"),
              G("cfo", ct.DRAW_REQUEST, "root", side="borrower"),
              G("cfo", ct.PAYOUT_CHANGE, "root2", side="borrower")]
    assert ct.access_findings(grants) == [
        ct.Finding("cfo", "TOXIC_PAIR", "can redirect payout and request the draw")]


@pytest.mark.parametrize("perms,why", [
    ({ct.COLLATERAL_WRITE, ct.DRAW_APPROVE}, "inflate collateral"),
    ({ct.TELEMETRY_DISABLE, ct.DRAW_APPROVE}, "blind GPU monitoring"),
    ({ct.DRAW_REQUEST, ct.DRAW_APPROVE}, "request and approve"),
    ({ct.LEDGER_WRITE, ct.DRAW_APPROVE}, "edit its record"),
])
def test_toxic_pairs(perms, why):
    grants = [G("root", ct.ACCESS_GRANT, "root2"), G("root2", ct.ACCESS_GRANT, "root")]
    grants += [G("eve", p, "root") for p in perms]
    toxic = [f for f in ct.access_findings(grants) if f.kind == "TOXIC_PAIR"]
    assert len(toxic) == 1 and toxic[0].identity == "eve" and why in toxic[0].detail


def test_self_grant_and_unauthorized_grantor():
    grants = [G("root", ct.ACCESS_GRANT, "root2"), G("root2", ct.ACCESS_GRANT, "root"),
              G("eve", ct.DRAW_APPROVE, "eve"), G("ops", ct.COLLATERAL_WRITE, "intern")]
    k = _kinds(grants)
    assert ("eve", "SELF_GRANTED") in k and ("ops", "UNAUTHORIZED_GRANTOR") in k


def test_borrower_with_bank_power():
    grants = [G("root", ct.ACCESS_GRANT, "root2"), G("root2", ct.ACCESS_GRANT, "root"),
              G("cto", ct.TELEMETRY_DISABLE, "root", side="borrower")]
    assert ("cto", "BORROWER_HAS_BANK_POWER") in _kinds(grants)


# --- utilization and depreciation ---

@pytest.mark.parametrize("u,f", [(0.0, 0.5), (0.19, 0.5), (0.2, 0.5), (0.4, 0.75),
                                 (0.6, 1.0), (0.95, 1.0)])
def test_utilization_ramp(u, f):
    assert ct.utilization_factor(u) == pytest.approx(f)


def test_partly_busy_rack_counts_partly():
    dev = ct.Device("rack-1", "SN-1", "acct")
    f, why = ct.check_telemetry({"rack-1": dev}, [ct.heartbeat(dev, 0.4, 2.5)], 3.0)["rack-1"]
    assert f == pytest.approx(0.75) and why.startswith("partly busy")


@pytest.mark.parametrize("m,r", [(0, 1.0), (6, 0.825), (12, 0.65), (24, 0.40), (36, 0.25),
                                 (48, 0.15), (90, 0.15)])
def test_gpu_residual_curve(m, r):
    assert ct.gpu_residual(m) == pytest.approx(r)


def test_depreciated_base_and_cost_basis():
    assert cr.aging_line(12, 24)().cap() == 13_000              # 40k x 0.65 x 0.5
    assert cr.aging_line(12, 24, depreciate=False)().cap() == 20_000  # cost basis


def test_shortfall_month_is_exact():
    line = cr.aging_line(12, 48, check_term=False)()
    line.authorize("a", 12_500)
    # month 4: base 40k x residual(16) x 0.5 = 11,333 < 12,500 x 44/48 = 11,458
    assert cr.decay_shortfall_month(line) == 4
    assert cr.decay_shortfall_month(cr.aging_line(12, 24)(), 12_500) is None


def test_strict_term_check_declines_with_month():
    with pytest.raises(cr.Declined, match="month 4"):
        cr.aging_line(12, 48)().authorize("a", 12_500)


def test_shorter_term_same_draw_is_fine():
    line = cr.aging_line(12, 24)()
    line.authorize("a", 12_500)
    assert line.reserved() == 12_500


# --- dual control ---

@pytest.mark.parametrize("kind,req,appr,why", [
    ("mark", "eve", None, "no second approver"),
    ("mark", "eve", "eve", "same person requested and approved"),
    ("payout", "eve", "ops", "ops can't approve changes"),
    ("payout", "ops", "risk", "ops lacks payout:change_account"),
    ("mark", "ops", "risk", None),
    ("payout", "treasury", "risk", None),
])
def test_change_problem(kind, req, appr, why):
    assert ct.change_problem(kind, req, appr, cr.GRANTS) == why


def test_refused_change_leaves_state_alone():
    line = cr.controlled_line()()
    with pytest.raises(cr.Declined, match="no second approver"):
        cr.eve_redirects_payout(line)
    with pytest.raises(cr.Declined):
        cr.eve_inflates_mark(line)
    assert line.payout_account == "acct-borrower-operating"
    assert line.collateral[0].value_cents == 20_000 and not line.changes and not line.ledger


def test_approved_change_is_logged_in_chain():
    from service import verify_chain
    line = cr.controlled_line()()
    cr.ops_revalues_with_risk(line)
    assert line.cap() == 15_000 and line.ledger[0].kind == "CHANGE_MARK"
    assert "ops|risk" in line.ledger[0].ref
    assert verify_chain(line.key, line.ledger, line.head())


@pytest.mark.parametrize("cid,reason", [("k47", "no second approver"),
                                        ("k48", "same person"),
                                        ("k49", "no second approver")])
def test_uncontrolled_cases_fail_for_stated_reason(cid, reason):
    case = next(c for c in cr.CREDIT_CASES if c.id == cid)
    _, _, line = cr.run_credit_case(case)
    found = cr.uncontrolled_changes(line)
    assert len(found) == 1 and reason in found[0]


def test_insider_payout_redirect_succeeds_on_lenient_line():
    case = next(c for c in cr.CREDIT_CASES if c.id == "k49")
    _, _, line = cr.run_credit_case(case)
    assert line.payout_account == "acct-attacker"  # what dual control would have stopped
