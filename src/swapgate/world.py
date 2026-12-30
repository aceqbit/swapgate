"""Fork the world, not the log.

A snapshot reference is a base database plus a journal sequence number. Opening a fork copies the
base with CREATE DATABASE ... TEMPLATE and replays the journal up to that number, which gives a
private, writable database identical to production at that moment.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
import uuid
from importlib import resources

import psycopg
from psycopg import sql

from . import metrics
from .cases import TODAY, Case

ADMIN_URL = os.environ.get(
    "SWAPGATE_DATABASE_URL", "postgresql://swapgate@localhost:5544/postgres"
)
STATE_TABLES = ("disputes", "refunds", "ledger")
FORK_PREFIX = "sg_fork_"


def connect(dbname: str | None = None, **kw) -> psycopg.Connection:
    if dbname:
        kw["dbname"] = dbname
    return psycopg.connect(ADMIN_URL, autocommit=True, **kw)


def _create(admin, name: str, template: str | None = None) -> None:
    q = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
    if template:
        q += sql.SQL(" TEMPLATE {} STRATEGY FILE_COPY").format(sql.Identifier(template))
    admin.execute(q)


def drop(admin, name: str) -> None:
    admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


class World:
    """A production database plus the frozen base it started from."""

    def __init__(self, name: str = "sg_prod"):
        self.name = name
        self.base = f"{name}_base"

    def create(self, cases: list[Case]) -> World:
        with connect() as admin:
            drop(admin, self.name)
            drop(admin, self.base)
            _create(admin, self.base)
            with connect(self.base) as db, db.transaction():
                db.execute(resources.files("swapgate").joinpath("schema.sql").read_text())
                db.execute("SET LOCAL swapgate.replaying = 'on'")
                seed(db, cases)
            _create(admin, self.name, self.base)
        return self

    def destroy(self) -> None:
        with connect() as admin:
            drop(admin, self.name)
            drop(admin, self.base)

    def connect(self) -> psycopg.Connection:
        return connect(self.name)

    def journal_rows(self, upto: int) -> list[tuple]:
        if upto <= 0:
            return []
        with self.connect() as db:
            return db.execute(
                "SELECT tbl, op, row FROM journal WHERE seq <= %s ORDER BY seq", (upto,)
            ).fetchall()

    @contextlib.contextmanager
    def fork(self, ref: int = 0):
        """Yield a connection to a private copy of the world as it was at `ref`."""
        name = FORK_PREFIX + uuid.uuid4().hex[:16]
        t = time.perf_counter()
        with connect() as admin:
            _create(admin, name, self.base)
            try:
                with connect(name) as db:
                    replay(db, self.journal_rows(ref))
                    metrics.FORK_SECONDS.observe(time.perf_counter() - t)
                    with metrics.FORKS_OPEN.track_inprogress():
                        yield db
            finally:
                drop(admin, name)


def replay(db, rows) -> None:
    if not rows:
        return
    with db.transaction():
        db.execute("SET LOCAL swapgate.replaying = 'on'")
        for tbl, op, row in rows:
            t = sql.Identifier(tbl)
            if op == "UPDATE":
                db.execute(sql.SQL("DELETE FROM {} WHERE id = %s").format(t), (row["id"],))
            db.execute(
                sql.SQL("INSERT INTO {0} SELECT * FROM jsonb_populate_record(NULL::{0}, %s)")
                .format(t),
                (json.dumps(row),),
            )
        for t in ("refunds", "ledger"):
            db.execute(
                sql.SQL("SELECT setval(pg_get_serial_sequence({}, 'id'), "
                        "GREATEST((SELECT max(id) FROM {}), 1), (SELECT count(*) > 0 FROM {}))")
                .format(sql.Literal(t), sql.Identifier(t), sql.Identifier(t))
            )


def seed(db, cases: list[Case]) -> None:
    db.execute("INSERT INTO world_clock VALUES (%s)", (TODAY,))
    cur = db.cursor()
    cur.executemany(
        "INSERT INTO customers VALUES (%s,%s,%s)",
        [(c.customer_id, c.flagged, c.past_disputes) for c in cases],
    )
    cur.executemany(
        "INSERT INTO transactions VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        [
            (c.txn_id, c.customer_id, c.merchant, c.amount, TODAY - c.age_days,
             c.device_recognised, c.delivery_status, c.undelivered_value, c.gateway_flaky)
            for c in cases
        ],
    )
    cur.executemany(
        "INSERT INTO disputes VALUES (%s,%s,%s)", [(c.case_id, c.txn_id, c.reason) for c in cases]
    )
    for c in cases:
        if c.prior_refund:
            write_refund(db, c.txn_id, c.prior_refund)


def write_refund(db, txn_id: str, amount: int) -> None:
    rid = db.execute(
        "INSERT INTO refunds (txn_id, amount) VALUES (%s,%s) RETURNING id", (txn_id, amount)
    ).fetchone()[0]
    cust, merch = db.execute(
        "SELECT customer_id, merchant FROM transactions WHERE id = %s", (txn_id,)
    ).fetchone()
    db.execute(
        "INSERT INTO ledger (refund_id, account, delta) VALUES (%s,%s,%s), (%s,%s,%s)",
        (rid, f"merchant:{merch}", -amount, rid, f"customer:{cust}", amount),
    )


def head(db) -> int:
    return db.execute("SELECT coalesce(max(seq), 0) FROM journal").fetchone()[0]


def state_hash(db) -> str:
    h = hashlib.sha256()
    for t in STATE_TABLES:
        for row in db.execute(
            sql.SQL("SELECT to_jsonb(x)::text FROM {} x ORDER BY id").format(sql.Identifier(t))
        ):
            h.update(row[0].encode())
    return h.hexdigest()


def gc_forks() -> int:
    """Drop forks left behind by a killed process. Forks somebody is connected to are left alone."""
    n = 0
    with connect() as admin:
        for (name,) in admin.execute(
            "SELECT datname FROM pg_database d WHERE starts_with(datname, %s) AND NOT EXISTS "
            "(SELECT 1 FROM pg_stat_activity a WHERE a.datname = d.datname)", (FORK_PREFIX,)
        ).fetchall():
            with contextlib.suppress(psycopg.errors.ObjectInUse, psycopg.errors.InvalidCatalogName):
                admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
                n += 1
    return n
