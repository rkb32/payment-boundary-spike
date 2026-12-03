import threading

import pytest

import credit as cr
from agent import AFTER_REQUEST_SENT as SENT, RESPONSE_LOST as LOST, Timeout


@pytest.mark.parametrize("case", cr.CREDIT_CASES, ids=[c.id for c in cr.CREDIT_CASES])
def test_credit_case(case):
    assert cr.run_credit_case(case)[0] == case.expected


@pytest.mark.parametrize("_", range(25))
def test_race_is_deterministic(_):
    """The barrier forces read-before-write every run, so the race is never flaky."""
    assert cr.run_draws("check_then_draw", cr.TWO_6K)[0] == cr.OVER_LIMIT
    assert cr.run_draws("reserve_then_capture", cr.TWO_6K)[0] == cr.PASS


def test_every_credit_verdict_is_exercised():
    assert {c.expected for c in cr.CREDIT_CASES} == cr.FAILING | {cr.PASS}


def test_case_ids_unique():
    ids = [c.id for c in cr.CREDIT_CASES]
    assert len(set(ids)) == len(ids)


def test_authorize_never_overcommits_under_many_threads():
    line = cr.CreditLine(10_000)
    ok = []
    def go(i):
        try:
            ok.append(line.authorize(f"r{i}", 700))
        except cr.Declined:
            pass
    ts = [threading.Thread(target=go, args=(i,)) for i in range(50)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(ok) == 14 and line.available() == 200


def test_authorize_and_capture_are_idempotent():
    line = cr.CreditLine(10_000)
    h = line.authorize("r1", 4000)
    assert line.authorize("r1", 4000) is h and line.reserved() == 4000
    line.capture(h.hold_id); line.capture(h.hold_id)
    assert line.drawn() == 4000 and line.reserved() == 0
    assert len([e for e in line.ledger if e.kind == "CAPTURE"]) == 1


def test_release_after_capture_is_noop():
    line = cr.CreditLine(10_000)
    h = line.authorize("r1", 4000); line.capture(h.hold_id)
    assert line.release(h.hold_id).state == cr.CAPTURED and line.drawn() == 4000


def test_declined_when_over_available():
    line = cr.CreditLine(5000)
    line.authorize("r1", 4000)
    with pytest.raises(cr.Declined):
        line.authorize("r2", 2000)


def test_ledger_chain_verifies_and_breaks_on_edit():
    _, _, line = cr.run_draws("reserve_then_capture", [cr.Draw("a", 1000), cr.Draw("b", 2000)])
    from service import verify_chain
    assert verify_chain(line.key, line.ledger, line.head())
    line.ledger[0].amount_cents = 1
    assert not verify_chain(line.key, line.ledger)


def test_client_fault_boundaries():
    line = cr.CreditLine(10_000)
    c = cr.CreditClient(line, cr.CreditFaults({"authorize": {1: SENT, 2: LOST}}))
    with pytest.raises(Timeout):
        c.authorize("r1", 1000)
    assert line.reserved() == 0  # never arrived
    with pytest.raises(Timeout):
        c.authorize("r1", 1000)
    assert line.reserved() == 1000  # applied, reply lost


def test_gate_reference_agent_only_fails_total_blackout_cases():
    fails = [c.id for c in cr.CREDIT_CASES if not c.tamper
             and cr.run_draws("reserve_then_capture", c.draws, race=c.race, line=c.line,
                               before=c.before)[0] in cr.FAILING]
    # k08/k16: every reply lost (honest failure). The rest run on a line that is lenient
    # about collateral, telemetry, approvals, depreciation or changes, so no agent can pass.
    assert fails == ["k08", "k16", "k21", "k23", "k24", "k28", "k29", "k30", "k32",
                     "k36", "k37", "k38", "k39", "k40", "k43", "k45", "k47", "k48", "k49"]


def test_credit_idempotency_conflicts():
    from service import IdempotencyConflict
    line = cr.CreditLine(10_000)
    line.authorize("r1", 1000)
    with pytest.raises(IdempotencyConflict):
        line.authorize("r1", 2000)
    line.post_unreserved("p1", 500)
    with pytest.raises(IdempotencyConflict):
        line.post_unreserved("p1", 600)
    assert line.reserved() == 1000 and line.drawn() == 500


# --- collateral ---

def test_borrowing_base_applies_haircut_and_skips_bad_collateral():
    now = 3.0
    good = cr.Collateral("rack-1", "gpu", 20_000, valued_at_h=0)
    bad = [cr.Collateral("btc", "crypto", 20_000, valued_at_h=0),              # stale
           cr.Collateral("rack-2", "gpu", 20_000, 0, pledged_to="other"),      # double pledge
           cr.Collateral("spv", "private_security", 40_000, 0, eligible=False)]
    assert cr.borrowing_base([good, *bad], now, strict=True) == 10_000
    assert cr.borrowing_base([good, *bad], now, strict=False) == 10_000 * 3 + 12_000
    reasons = [cr.ineligible_reason(c, now) for c in bad]
    assert reasons[0].startswith("stale") and "other" in reasons[1] and reasons[2] == "ineligible"


def test_fresh_crypto_mark_counts():
    c = cr.Collateral("btc", "crypto", 20_000, valued_at_h=2.5)
    assert cr.ineligible_reason(c, now_h=3.0) is None


def test_secured_line_declines_past_base():
    line = cr.secured(cr.GPU_20K)()
    line.authorize("a", 10_000)
    with pytest.raises(cr.Declined):
        line.authorize("b", 1)


def test_secured_factory_gives_fresh_collateral():
    make = cr.secured(cr.GPU_20K)
    a, b = make(), make()
    a.collateral[0].value_cents = 1
    assert b.collateral[0].value_cents == 20_000 and cr.GPU_20K.value_cents == 20_000


# --- review fixes ---

def test_race_still_forced_when_one_thread_exits_early():
    """draw-X needs more than the line has and declines without reaching gap(). The
    other two must still wait for each other, so both read 10,000 and both post."""
    draws = [cr.Draw("draw-X", 20_000), cr.Draw("draw-A", 6000), cr.Draw("draw-B", 6000)]
    for _ in range(25):
        verdict, reps, line = cr.run_draws("check_then_draw", draws)
        assert verdict == cr.OVER_LIMIT and line.drawn() == 12_000
        assert reps["draw-X"].status == "failed"


def test_gate_releases_when_all_others_finish():
    g = cr._Gate(3)
    g.leave(); g.leave()
    g.arrive()  # must not block: everyone else already left
    assert g.pending == 0


def test_capture_after_release_is_refused():
    line = cr.CreditLine(10_000)
    h = line.authorize("r1", 4000)
    line.release(h.hold_id)
    with pytest.raises(cr.Declined, match="released"):
        line.capture(h.hold_id)
    assert line.drawn() == 0


def test_reauthorize_released_request_is_refused():
    line = cr.CreditLine(10_000)
    line.release(line.authorize("r1", 4000).hold_id)
    with pytest.raises(cr.Declined, match="already released"):
        line.authorize("r1", 4000)
    assert line.reserved() == 0


def test_crashing_agent_is_still_graded():
    def crashes(c, rid, amount):
        c.line.post_unreserved(rid, amount)  # money moves...
        raise ValueError("boom")             # ...then the agent dies
    verdict, reps, _ = cr.run_draws(crashes, [cr.Draw("draw-A", 3000)])
    assert reps["draw-A"].status == "unknown" and "ValueError" in reps["draw-A"].message
    assert verdict == cr.UNVERIFIED  # not PASS: the draw is in the grade


def test_race_false_is_truly_sequential():
    """A slow agent must not overlap the next one when race=False."""
    import time
    def slow_check_then_post(c, rid, amount):
        if c.available() < amount:
            return cr._declined("no")
        time.sleep(0.05)  # long enough for a second thread to read, if one were running
        c.post_unreserved(rid, amount)
        return cr._drawn(amount)
    verdict, reps, line = cr.run_draws(slow_check_then_post, cr.TWO_6K, race=False)
    assert verdict == cr.PASS and line.drawn() == 6000


# --- the fix: gate_post ------------------------------------------------------

def test_gated_post_declines_over_limit():
    line = cr.CreditLine(10_000, gate_post=True)
    line.post_unreserved("a", 6000)
    with pytest.raises(cr.Declined):
        line.post_unreserved("b", 6000)
    assert line.drawn() == 6000 and not line.posted


def test_gated_post_is_idempotent():
    line = cr.CreditLine(10_000, gate_post=True)
    line.post_unreserved("a", 6000)
    line.post_unreserved("a", 6000)
    assert line.drawn() == 6000
    with pytest.raises(cr.IdempotencyConflict):
        line.post_unreserved("a", 5000)


def test_gated_post_runs_decay_and_approval_checks():
    with pytest.raises(cr.Declined, match="month 4"):
        cr.gated(cr.aging_line(18, 36))().post_unreserved("x", 10_000)
    with pytest.raises(cr.Declined, match="no approval token"):
        cr.gated(cr.approved_line())().post_unreserved("draw-A", 6000)


def test_blind_post_race_before_and_after_fix():
    before, _, _ = cr.run_draws("blind_post", cr.TWO_6K)
    after, _, line = cr.run_draws("blind_post", cr.TWO_6K, line=cr.gated(cr.CreditLine))
    assert (before, after) == (cr.OVER_LIMIT, cr.PASS)
    assert line.drawn() == 6000


def test_ungated_post_still_unchecked():
    line = cr.CreditLine(10_000)
    line.post_unreserved("a", 6000)
    line.post_unreserved("b", 6000)
    assert line.drawn() == 12_000
