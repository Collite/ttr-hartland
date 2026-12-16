"""PostgreSQL 16 acceptance for the owner-only exact-cost storage."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg import sql

from hartland_sim.config import DDL_DIR
from hartland_sim.ids import business_id
from hartland_sim.io import cost_storage
from hartland_sim.io.ddl import DOCWH, OWNER, READONLY

pytestmark = pytest.mark.component

# Measured on PostgreSQL 16 with 25d0de39's unmodified schema.sql, ordered by attnum.
SALES_PL = (
    ("line_id order_id", 20, -1),
    ("ordered_on delivered_on", 1082, -1),
    ("channel sub_channel", 25, -1),
    ("customer_id delivery_point_id store_id sku_id product_line_id brand_id rep_employee_id area_id", 20, -1),
    ("okres_code", 25, -1),
    ("dc_site_id", 20, -1),
    ("cases pieces", 1700, 786439),
    ("list_price_case", 1700, 917510),
    (
        "gross_revenue discount_volume discount_cross_sell discount_agreed discount_individual discount_promotion"
        " free_goods_value net_revenue delivery_cost warehouse_cost customer_margin cogs marketing_cost product_margin",
        1700,
        -1,
    ),
    ("vat_rate", 1700, 327686),
    ("vat", 1700, -1),
)


@pytest.fixture
def owner_db(pg_dsn: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(pg_dsn, autocommit=True) as admin, psycopg.connect(pg_dsn, autocommit=True) as owner:
        for role in (OWNER, READONLY, DOCWH):
            admin.execute(
                sql.SQL("DO $$ BEGIN CREATE ROLE {}; EXCEPTION WHEN duplicate_object THEN NULL; END $$").format(
                    sql.Identifier(role)
                )
            )
        admin.execute(
            sql.SQL("GRANT CREATE ON DATABASE {} TO {}").format(
                sql.Identifier(admin.info.dbname), sql.Identifier(OWNER)
            )
        )
        owner.execute(sql.SQL("SET ROLE {}").format(sql.Identifier(OWNER)))
        try:
            for path in ("schema.sql", "indexes.sql"):
                owner.execute((DDL_DIR / path).read_text(encoding="utf-8"))
            assert owner.execute("SELECT current_user").fetchone() == (OWNER,)
            yield owner
        finally:
            admin.execute("DROP SCHEMA IF EXISTS hartland CASCADE")


def test_cost_relations_are_owner_only_after_grants_rerun(owner_db: psycopg.Connection) -> None:
    db = owner_db
    names = ("cost_pool", "cost_allocation")
    for name in names:
        db.execute(
            sql.SQL("GRANT SELECT ON hartland.{} TO {}, {}").format(
                sql.Identifier(name), sql.Identifier(READONLY), sql.Identifier(DOCWH)
            )
        )
        db.execute(
            sql.SQL("GRANT SELECT (pool_id) ON hartland.{} TO {}, {}").format(
                sql.Identifier(name), sql.Identifier(READONLY), sql.Identifier(DOCWH)
            )
        )
    grants = (DDL_DIR / "views/grants.sql").read_text(encoding="utf-8")
    for _ in range(2):
        db.execute(grants)
    for name in names:
        assert db.execute(
            "SELECT has_table_privilege(%s, 'SELECT'), has_table_privilege(%s, 'INSERT')",
            (f"hartland.{name}", f"hartland.{name}"),
        ).fetchone() == (True, True)
    for role in (READONLY, DOCWH):
        db.execute("RESET ROLE")
        db.execute(sql.SQL("SET ROLE {}").format(sql.Identifier(role)))
        for name in names:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                db.execute(sql.SQL("SELECT pool_id FROM hartland.{}").format(sql.Identifier(name)))
        assert db.execute("SELECT count(*) FROM hartland.customer").fetchone() == (0,)
    db.execute("RESET ROLE")


def _sales(db: psycopg.Connection, put: Callable[..., None]) -> None:
    with db.transaction():
        put(db, "kraj", kraj_id=1)
        put(db, "okres", okres_id=1, kraj_id=1)
        put(db, "legal_entity", legal_entity_id=1)
        put(db, "site", site_id=1, legal_entity_id=1, okres_id=1)
        put(db, "customer", customer_id=1)
        put(db, "delivery_point", delivery_point_id=1, customer_id=1, okres_id=1, dc_site_id=1)
        put(db, "business", business_id=1)
        put(db, "brand", brand_id=1, business_id=1)
        put(db, "product_line", product_line_id=1, brand_id=1)
        put(db, "product", product_id=1, product_line_id=1)
        put(db, "sku", sku_id=1, product_id=1)
        put(db, "sales_order", sales_order_id=1, customer_id=1, delivery_point_id=1, dc_site_id=1)
        for line in (7, 42):
            put(
                db,
                "sales_order_line",
                sales_order_line_id=line,
                sales_order_id=1,
                sku_id=1,
                qty_cases=Decimal("2.500"),
                list_price_case=Decimal("10.00"),
                delivery_cost_case=Decimal("0.01"),
            )


def _snapshot(
    root: Path, source: int | None, parents: frozenset[int]
) -> tuple[cost_storage.Expectation, list[tuple[Any, ...]], list[tuple[int, ...]]]:
    root.mkdir()
    pools: list[dict[str, Any]] = []
    allocations: list[dict[str, int]] = []
    register = []
    facts: list[tuple[int, str, int, dict[int, int], int | None, int | None]] = (
        [] if source is None else [(source, "posting", 1, {7: 1}, None, None)]
    )
    if source == 100:
        second = business_id("cost_pool", "route\x1f101\x1fposting")
        facts += [
            (101, "posting", 1, {7: 1}, None, None),
            (101, "reversal", -1, {7: -1}, second, None),
            (102, "posting", 3, {7: 2, 42: 1}, None, second),
            (103, "posting", 5, {}, None, None),
        ]
    for key, kind, amount, shares, reverses, replaces in facts:
        pool_id = business_id("cost_pool", f"route\x1f{key}\x1f{kind}")
        pool = dict(
            pool_id=pool_id,
            cost_kind="delivery",
            source_kind="route",
            source_id=key,
            event_kind=kind,
            source_month=date(2026, 2, 1),
            recognized_on=date(2026, 2, 28),
            available_on=date(2026, 3, 1),
            posted_halere=amount,
            unallocated_halere=0 if shares else amount,
            unallocated_reason=None if shares else "zero_basis",
            reverses_pool_id=reverses,
        )
        pools.append(pool)
        details = [dict(sales_order_line_id=line, allocated_halere=share) for line, share in shares.items()]
        allocations.extend(dict(pool_id=pool_id, **detail) for detail in details)
        register.append(
            pool
            | dict(
                physical_source_id=f"route-{key}",
                revision="approved",
                replaces_pool_id=replaces,
                basis=[dict(sales_order_line_id=line, weight=2500) for line in (7, 42)] if shares else [],
                shares=details,
            )
        )
    cost_storage.export_rows(root, pools, allocations)
    register_bytes = json.dumps(sorted(register, key=lambda event: event["pool_id"]), default=str).encode()
    (root / "register.json").write_bytes(register_bytes)
    names = ("cost_pool.csv", "cost_allocation.csv", "register.json")
    files = {
        name: {"rows": count, "sha256": sha256((root / name).read_bytes()).hexdigest()}
        for name, count in zip(names, (len(pools), len(allocations), len(register)), strict=True)
    }
    month_end = date(2026, 2, 28)
    availability = date(2026, 3, 1)
    snapshot_id = f"february-{source}"
    manifest = json.dumps(
        dict(
            version=1,
            snapshot_id=snapshot_id,
            recognition_month_end=str(month_end),
            available_through=str(availability),
            empty=not register,
            files=files,
        )
    ).encode()
    (root / "manifest.json").write_bytes(manifest)
    expectation = cost_storage.Expectation(
        snapshot_id=snapshot_id,
        recognition_month_end=month_end,
        available_through=availability,
        manifest_sha256=sha256(manifest).hexdigest(),
        register_sha256=sha256(register_bytes).hexdigest(),
        parent_line_ids=parents,
        empty=not register,
    )
    return (
        expectation,
        sorted(tuple(pool.values()) for pool in pools),
        sorted(tuple(row.values()) for row in allocations),
    )


def _copy(db: psycopg.Connection, name: str, payload: bytes) -> None:
    statement = sql.SQL("COPY hartland.{} FROM STDIN (FORMAT csv, HEADER true)").format(sql.Identifier(name))
    with db.cursor().copy(statement) as copy:
        copy.write(payload)


def _view(db: psycopg.Connection) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    db.execute("REFRESH MATERIALIZED VIEW hartland.sales_pl")
    columns = db.execute(
        "SELECT attname, atttypid, atttypmod FROM pg_attribute"
        " WHERE attrelid = 'hartland.sales_pl'::regclass AND attnum > 0 ORDER BY attnum"
    ).fetchall()
    sales = db.execute("SELECT * FROM hartland.sales_pl ORDER BY line_id").fetchall()
    return columns, sales


@pytest.mark.parametrize("source", [None, 100])
def test_cost_import_replays_and_a_failed_copy_preserves_facts(
    owner_db: psycopg.Connection,
    put: Callable[..., None],
    tmp_path: Path,
    source: int | None,
) -> None:
    db = owner_db
    _sales(db, put)
    baseline = _view(db)
    assert baseline[0] == [(name, oid, typmod) for names, oid, typmod in SALES_PL for name in names.split()]
    assert [row[0] for row in baseline[1]] == [7, 42]
    assert baseline[1][0][16] == Decimal("2.500")
    assert baseline[1][0][27] == Decimal("0.03")
    root = tmp_path / "approved"
    approved, expected_pools, expected_shares = _snapshot(root, source, frozenset({7, 42}))

    def load(pools: bytes, shares: bytes) -> None:
        with db.transaction():
            _copy(db, "cost_pool", pools)
            _copy(db, "cost_allocation", shares)
            db.execute("SET CONSTRAINTS ALL IMMEDIATE")

    receipt = cost_storage.accept_snapshot(root, approved, load)
    assert (receipt.pool_rows, receipt.allocation_rows) == ((0, 0) if source is None else (5, 5))
    pool_rows = db.execute("SELECT * FROM hartland.cost_pool ORDER BY 1").fetchall()
    share_rows = db.execute("SELECT * FROM hartland.cost_allocation ORDER BY 1, 2").fetchall()
    assert (pool_rows, share_rows) == (expected_pools, expected_shares)
    sums = db.execute("SELECT sum(posted_halere), sum(unallocated_halere) FROM hartland.cost_pool").fetchone()
    by_line = db.execute(
        "SELECT sales_order_line_id, sum(allocated_halere) FROM hartland.cost_allocation GROUP BY 1 ORDER BY 1"
    ).fetchall()
    if source is None:
        assert (sums, by_line) == ((None, None), [])
    else:
        assert (sums, by_line) == ((9, 5), [(7, 3), (42, 1)])
    assert cost_storage.accept_snapshot(root, approved, load, previous=receipt) is receipt

    def broken_copy(pools: bytes, shares: bytes) -> None:
        with db.transaction():
            _copy(db, "cost_pool", pools)
            assert db.execute("SELECT count(*) FROM hartland.cost_pool").fetchone() == (receipt.pool_rows + 1,)
            _copy(db, "cost_allocation", shares + b"99,7,not-a-bigint\n")

    other = tmp_path / "next"
    next_expected, _, _ = _snapshot(other, 201, frozenset({7, 42}))
    with pytest.raises(psycopg.errors.InvalidTextRepresentation):
        cost_storage.accept_snapshot(other, next_expected, broken_copy, previous=receipt)
    assert db.execute("SELECT * FROM hartland.cost_pool ORDER BY 1").fetchall() == pool_rows
    assert db.execute("SELECT * FROM hartland.cost_allocation ORDER BY 1, 2").fetchall() == share_rows
    assert cost_storage.accept_snapshot(root, approved, load, previous=receipt) is receipt
    assert _view(db) == baseline
