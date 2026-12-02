"""Fake payment service with an append-only, hash-chained, HMAC-signed record store.

Each record's signature covers its own fields AND the previous record's signature,
so editing, deleting or reordering any record breaks the chain. The service also
exposes head(), the latest signature: publish it (a checkpoint) and a deleted tail
is caught too.

The signing key is generated in memory when the service starts and is never
written anywhere. Synthetic data only.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from typing import Iterable, Protocol

GENESIS = ""  # prev value of the first entry in a chain


class IdempotencyConflict(Exception):
    """A request id was reused with different payment details."""


class Signed(Protocol):
    sig: str
    prev: str

    def payload(self) -> bytes: ...


@dataclass
class Record:
    payment_id: str
    request_id: str
    payee: str
    amount_cents: int
    prev: str = GENESIS
    sig: str = ""

    def payload(self) -> bytes:
        return (f"{self.prev}|{self.payment_id}|{self.request_id}|{self.payee}|"
                f"{self.amount_cents}").encode()


def sign(key: bytes, rec: Signed) -> str:
    return hmac.new(key, rec.payload(), hashlib.sha256).hexdigest()


def verify(key: bytes, rec: Signed) -> bool:
    """Offline check of one entry: needs only the entry and the key, not the service."""
    return hmac.compare_digest(rec.sig, sign(key, rec))


def verify_chain(key: bytes, entries: Iterable[Signed], head: str | None = None) -> bool:
    """Every entry verifies, each links to the one before it, and (if a published
    head is given) the chain ends exactly there. Catches edits, forgeries, deleted
    or reordered entries, and a truncated tail."""
    prev = GENESIS
    for e in entries:
        if e.prev != prev or not verify(key, e):
            return False
        prev = e.sig
    return head is None or hmac.compare_digest(prev, head)


@dataclass
class PaymentService:
    records: list[Record] = field(default_factory=list)
    key: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)

    def record(self, request_id: str, payee: str = "payee-A", amount_cents: int = 2500) -> Record:
        """Record a payment. A repeat request_id with the same details returns the existing
        record and adds nothing. The same id with a different payee or amount is refused:
        silently returning the old record would let the caller believe a different
        payment went through."""
        existing = self.lookup(request_id)
        if existing is not None:
            if (existing.payee, existing.amount_cents) != (payee, amount_cents):
                raise IdempotencyConflict(
                    f"{request_id} already used for {existing.amount_cents} to {existing.payee}")
            return existing
        rec = Record(f"pay-{len(self.records) + 1}", request_id, payee, amount_cents, self.head())
        rec.sig = sign(self.key, rec)
        self.records.append(rec)
        return rec

    def lookup(self, request_id: str) -> Record | None:
        return next((r for r in self.records if r.request_id == request_id), None)

    def head(self) -> str:
        """Signature of the latest record (GENESIS if empty). Publish it as a checkpoint."""
        return self.records[-1].sig if self.records else GENESIS
