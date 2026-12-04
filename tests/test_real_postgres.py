"""Real-Postgres checks for real_repro/app.py.

Skipped unless the local database from real_repro/docker-compose.yml is up.
Calls the endpoint functions directly from threads (no HTTP) so the race is
between real database connections.
"""
import threading
import uuid

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")

from real_repro import app as rp  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def db():
    try:
        rp._open()
    except Exception as e:  # pragma: no cover - env dependent
        pytest.skip(f"local Postgres not reachable: {e}")
    yield
    rp.pool.close()


def _race(fn, n, amount, limit=10_000, same_id=False):
    acct = f"t-{uuid.uuid4().hex[:8]}"
    rp.reset(rp.Reset(account_id=acct, limit_cents=limit))
    barrier = threading.Barrier(n)
    rid = uuid.uuid4().hex

    def go(i):
        barrier.wait()
        try:
            fn(rp.Draw(account_id=acct,
                       request_id=rid if same_id else f"{rid}-{i}",
                       amount_cents=amount))
        except rp._Rollback:
            pass

    ts = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return rp.account(acct)


@pytest.mark.parametrize("fn", [rp.draw_naive, rp.draw_naive_tx])
def test_naive_overdraws_under_concurrency(fn):
    # Races are probabilistic; it overdrew in 50/50 trials in the recorded
    # run, so 5 attempts without one would be a real change in behavior.
    assert any(_race(fn, 20, 1_000)["drawn_cents"] > 10_000 for _ in range(5))


@pytest.mark.parametrize("fn", [rp.draw_for_update, rp.draw_atomic])
def test_fixed_never_overdraws(fn):
    for _ in range(5):
        acc = _race(fn, 30, 1_000)
        assert acc["drawn_cents"] == 10_000
        assert acc["draw_rows_total"] == acc["drawn_cents"]


@pytest.mark.parametrize("fn", [rp.draw_for_update, rp.draw_atomic])
def test_fixed_retry_charges_once(fn):
    for _ in range(5):
        acc = _race(fn, 5, 1_000, same_id=True)
        assert acc["drawn_cents"] == 1_000
        assert acc["draw_rows"] == 1


def test_naive_retry_double_charges():
    assert any(_race(rp.draw_naive, 5, 1_000, same_id=True)["draw_rows"] > 1
               for _ in range(5))


def test_sequential_naive_is_correct():
    # Without concurrency the naive code is right, which is why it ships.
    acct = f"t-{uuid.uuid4().hex[:8]}"
    rp.reset(rp.Reset(account_id=acct, limit_cents=10_000))
    for i in range(30):
        rp.draw_naive(rp.Draw(account_id=acct, request_id=str(i), amount_cents=1_000))
    assert rp.account(acct)["drawn_cents"] == 10_000
