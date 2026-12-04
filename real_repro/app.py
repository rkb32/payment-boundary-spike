"""A small credit-line API on real Postgres, written three ways.

naive_tx   - naive, wrapped in one transaction at the default isolation level.
naive      - the common pattern: read the balance, check it in Python, then
             write. Each step is its own statement, the way most ORM code
             and agent tool wrappers do it. The write is a relative increment
             (drawn = drawn + x), so this is the *charitable* naive version:
             no lost updates, only the stale check.
for_update - same code, but the read takes a row lock (SELECT ... FOR UPDATE)
             inside one transaction.
atomic     - one conditional UPDATE: the check and the write are the same
             statement.

All three record each draw with a request_id. for_update and atomic insert it
in the same transaction with a unique constraint, so a retried request is a
no-op. naive inserts it after the balance write with no constraint check,
which is how duplicate charges sneak in.

Run:  uvicorn real_repro.app:app --port 8077
"""
from __future__ import annotations

import os
import time

import psycopg
from fastapi import FastAPI
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

DSN = os.environ.get(
    "REPRO_DSN", "postgresql://repro:repro@127.0.0.1:25432/repro")
# Optional pause between the check and the write, standing in for work a real
# endpoint does there (a risk-score call, a log write). 0 by default; results
# always state the value used.
CHECK_GAP_MS = float(os.environ.get("REPRO_CHECK_GAP_MS", "0"))

pool = ConnectionPool(DSN, min_size=4, max_size=64, open=False)
app = FastAPI()


@app.on_event("startup")
def _open() -> None:
    pool.open()
    with pool.connection() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS accounts (
                id TEXT PRIMARY KEY,
                limit_cents BIGINT NOT NULL,
                drawn_cents BIGINT NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS draws (
                id BIGSERIAL PRIMARY KEY,
                account_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                amount_cents BIGINT NOT NULL,
                mode TEXT NOT NULL);
            CREATE UNIQUE INDEX IF NOT EXISTS draws_req_safe
                ON draws (account_id, request_id) WHERE mode <> 'naive';
        """)


@app.on_event("shutdown")
def _close() -> None:
    pool.close()


class Draw(BaseModel):
    account_id: str
    request_id: str
    amount_cents: int


class Reset(BaseModel):
    account_id: str
    limit_cents: int


def _gap() -> None:
    if CHECK_GAP_MS:
        time.sleep(CHECK_GAP_MS / 1000)


@app.post("/reset")
def reset(r: Reset) -> dict:
    with pool.connection() as c:
        c.execute("DELETE FROM draws WHERE account_id = %s", (r.account_id,))
        c.execute(
            "INSERT INTO accounts (id, limit_cents, drawn_cents) VALUES (%s, %s, 0) "
            "ON CONFLICT (id) DO UPDATE SET limit_cents = EXCLUDED.limit_cents, drawn_cents = 0",
            (r.account_id, r.limit_cents))
    return {"ok": True}


@app.get("/account/{account_id}")
def account(account_id: str) -> dict:
    with pool.connection() as c:
        lim, drawn = c.execute(
            "SELECT limit_cents, drawn_cents FROM accounts WHERE id = %s",
            (account_id,)).fetchone()
        n, total = c.execute(
            "SELECT count(*), coalesce(sum(amount_cents), 0) FROM draws WHERE account_id = %s",
            (account_id,)).fetchone()
    return {"limit_cents": lim, "drawn_cents": drawn,
            "draw_rows": n, "draw_rows_total": int(total)}


@app.post("/draw/naive")
def draw_naive(d: Draw) -> dict:
    with pool.connection() as c:  # autocommit off, but each step is separate work
        lim, drawn = c.execute(
            "SELECT limit_cents, drawn_cents FROM accounts WHERE id = %s",
            (d.account_id,)).fetchone()
        c.commit()
        if drawn + d.amount_cents > lim:
            return {"status": "declined"}
        _gap()
        c.execute("UPDATE accounts SET drawn_cents = drawn_cents + %s WHERE id = %s",
                  (d.amount_cents, d.account_id))
        c.execute("INSERT INTO draws (account_id, request_id, amount_cents, mode) "
                  "VALUES (%s, %s, %s, 'naive')",
                  (d.account_id, d.request_id, d.amount_cents))
        c.commit()
    return {"status": "approved"}


@app.post("/draw/naive_tx")
def draw_naive_tx(d: Draw) -> dict:
    """Naive check, but inside ONE transaction at Postgres's default isolation
    (READ COMMITTED). A plain SELECT takes no lock, so this races the same way."""
    with pool.connection() as c, c.transaction():
        lim, drawn = c.execute(
            "SELECT limit_cents, drawn_cents FROM accounts WHERE id = %s",
            (d.account_id,)).fetchone()
        if drawn + d.amount_cents > lim:
            return {"status": "declined"}
        _gap()
        c.execute("UPDATE accounts SET drawn_cents = drawn_cents + %s WHERE id = %s",
                  (d.amount_cents, d.account_id))
        c.execute("INSERT INTO draws (account_id, request_id, amount_cents, mode) "
                  "VALUES (%s, %s, %s, 'naive')",
                  (d.account_id, d.request_id, d.amount_cents))
    return {"status": "approved"}


@app.post("/draw/for_update")
def draw_for_update(d: Draw) -> dict:
    with pool.connection() as c, c.transaction():
        lim, drawn = c.execute(
            "SELECT limit_cents, drawn_cents FROM accounts WHERE id = %s FOR UPDATE",
            (d.account_id,)).fetchone()
        dup = c.execute("SELECT 1 FROM draws WHERE account_id = %s AND request_id = %s",
                        (d.account_id, d.request_id)).fetchone()
        if dup:
            return {"status": "duplicate"}
        if drawn + d.amount_cents > lim:
            return {"status": "declined"}
        _gap()
        c.execute("UPDATE accounts SET drawn_cents = drawn_cents + %s WHERE id = %s",
                  (d.amount_cents, d.account_id))
        c.execute("INSERT INTO draws (account_id, request_id, amount_cents, mode) "
                  "VALUES (%s, %s, %s, 'for_update')",
                  (d.account_id, d.request_id, d.amount_cents))
    return {"status": "approved"}


@app.post("/draw/atomic")
def draw_atomic(d: Draw) -> dict:
    with pool.connection() as c, c.transaction():
        ins = c.execute(
            "INSERT INTO draws (account_id, request_id, amount_cents, mode) "
            "VALUES (%s, %s, %s, 'atomic') ON CONFLICT DO NOTHING RETURNING id",
            (d.account_id, d.request_id, d.amount_cents)).fetchone()
        if ins is None:
            return {"status": "duplicate"}
        _gap()
        row = c.execute(
            "UPDATE accounts SET drawn_cents = drawn_cents + %s "
            "WHERE id = %s AND drawn_cents + %s <= limit_cents RETURNING drawn_cents",
            (d.amount_cents, d.account_id, d.amount_cents)).fetchone()
        if row is None:
            raise _Rollback()
    return {"status": "approved"}


class _Rollback(Exception):
    pass


@app.exception_handler(_Rollback)
def _declined(_req, _exc):  # the transaction above rolled back the draws row
    from fastapi.responses import JSONResponse
    return JSONResponse({"status": "declined"})
