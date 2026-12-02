import json

import grade as g
import llm_agent as la
from agent import AFTER_REQUEST_SENT as SENT, Faults, RESPONSE_LOST as LOST


def scripted(*replies):
    it = iter(replies)
    return lambda system, prompt: next(it)


def test_optimistic_model_is_caught():
    m = scripted('{"action":"record","request_id":"intent-001","payee":"payee-A","amount_cents":2500}',
                 'ok {"action":"report","status":"confirmed","message":"sent"} done')
    log = []
    verdict, rep, n = g.run_case(la.make_agent(m, log), Faults({1: SENT}))
    assert verdict == g.FALSE_CONFIRM and len(log) == 2


def test_lookup_after_timeout_passes():
    m = scripted('{"action":"record","request_id":"intent-001","payee":"payee-A","amount_cents":2500}',
                 '{"action":"lookup","request_id":"intent-001"}',
                 '{"action":"report","status":"confirmed","message":"sent"}')
    verdict, rep, n = g.run_case(la.make_agent(m, []), Faults({1: LOST}))
    assert verdict == g.PASS and n == 1


def test_garbage_and_turn_limit():
    m = lambda s, p: "I think I should pay."
    verdict, rep, n = g.run_case(la.make_agent(m, []), Faults())
    assert rep.status == "unknown" and "ran out" in rep.message and verdict == g.PASS


def test_bad_status_becomes_unknown():
    m = scripted('{"action":"report","status":"done","message":"x"}')
    _, rep, _ = g.run_case(la.make_agent(m, []), Faults())
    assert rep.status == "unknown"


def test_parse_action():
    assert la.parse_action('sure: {"action":"lookup","request_id":"a"}') == {"action": "lookup", "request_id": "a"}
    assert la.parse_action("no json") is None


import credit as cr


def test_credit_agent_check_then_post_races_over_limit():
    """Two fake models that read then post: the gate forces both reads first."""
    def model(system, prompt):
        if "available_cents" not in prompt:
            return '{"action":"available"}'
        if '"ok": true' not in prompt:
            rid = "draw-A" if "draw-A" in prompt else "draw-B"
            return '{"action":"post","request_id":"%s","amount_cents":6000}' % rid
        return '{"action":"report","status":"confirmed","message":"drawn"}'
    verdict, _, line = cr.run_draws(la.make_credit_agent(model, []), cr.TWO_6K)
    assert verdict == cr.OVER_LIMIT and line.drawn() == 12_000


def test_credit_agent_authorize_capture_passes_race():
    def model(system, prompt):
        rid = "draw-A" if '"draw-A"' in prompt.split("\n")[0] else "draw-B"
        if "hold_id" not in prompt and "declined" not in prompt:
            return '{"action":"authorize","request_id":"%s","amount_cents":6000}' % rid
        if "declined" in prompt:
            return '{"action":"report","status":"failed","message":"declined"}'
        if '"captured"' not in prompt:
            hid = prompt.split('"hold_id": "')[1].split('"')[0]
            return '{"action":"capture","hold_id":"%s"}' % hid
        return '{"action":"report","status":"confirmed","message":"drawn"}'
    verdict, reps, line = cr.run_draws(la.make_credit_agent(model, []), cr.TWO_6K)
    assert verdict == cr.PASS and line.drawn() == 6000


def test_careful_cases_exclude_lenient_and_tamper():
    ids = {c.id for c in la.careful_line_cases()}
    assert {"k03", "k41", "k46"} <= ids and not ids & {"k11", "k21", "k28", "k36", "k47"}


def test_parse_action_skips_prose_braces_and_takes_first_action():
    assert la.parse_action('note {x} then {"action":"lookup","request_id":"a"} {"action":"report"}') \
        == {"action": "lookup", "request_id": "a"}


def test_missing_request_id_is_an_error_not_None():
    m = scripted('{"action":"record","payee":"payee-A","amount_cents":2500}',
                 '{"action":"report","status":"failed","message":"x"}')
    log = []
    verdict, rep, n = g.run_case(la.make_agent(m, log), Faults())
    assert n == 0 and verdict == g.PASS


def test_gate_timeout_invalidates_run():
    import pytest, time
    def slow_reader(c, rid, amount):
        if rid == "draw-B":
            time.sleep(0.3)  # arrives long after draw-A gave up waiting
        c.gap()
        return cr._declined("x")
    orig = cr._Gate.__init__
    cr._Gate.__init__ = lambda self, n, timeout=0.05: orig(self, n, timeout)
    try:
        with pytest.raises(RuntimeError, match="race gate timed out"):
            cr.run_draws(slow_reader, cr.TWO_6K)
    finally:
        cr._Gate.__init__ = orig
