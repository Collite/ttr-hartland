"""G0 S0.4 T3, the component tier: the detectors' and probes' definitions on hand-built rows. Each case writes only the
rows its SQL reads (conftest's `put`), inside a transaction that rolls back; the foreign keys are deferred, so the
rest is never missed. G5 S5.2 tunes the stories' parameters on the build; these cases pin what the SQL means."""

from __future__ import annotations

import csv
import itertools
import math
import re
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
import pytest
from psycopg import sql
from psycopg.types.json import Jsonb

from hartland_sim.checks import s3_acquisition_diagnostics, s3_skills
from hartland_sim.checks.s3 import acquisition_counts, s3
from hartland_sim.checks.s3 import counts as s3_counts
from hartland_sim.checks.s3 import rates as s3_rates
from hartland_sim.checks.stories import Build, a6, s5, s5_best_worst, s6
from hartland_sim.config import STORIES_DIR, StoriesConfig

pytestmark = pytest.mark.component

Put = Callable[..., None]  # conftest's `put`

_ids = itertools.count(10_000)


@pytest.fixture(scope="module")
def db(hartland_db: psycopg.Connection) -> psycopg.Connection:
    return hartland_db


def _one(db: psycopg.Connection, name: str) -> Any:
    """The file's one number."""
    db.execute("SET LOCAL search_path TO hartland")
    ((value,),) = db.execute((STORIES_DIR / name).read_text(encoding="utf-8")).fetchall()
    return value


def _cte(db: psycopg.Connection, name: str, cte: str) -> dict[Any, dict[str, Any]]:
    """The rows of the CTE `cte` of the file, by their first column, each as a mapping of its columns."""
    sql = (STORIES_DIR / name).read_text(encoding="utf-8")
    final = re.search(r"^SELECT", sql, re.M)  # the final SELECT starts its line; the CTEs' bodies are indented
    assert final, name
    db.execute("SET LOCAL search_path TO hartland")
    cursor = db.execute(sql[: final.start()] + f"SELECT * FROM {cte}")
    assert cursor.description is not None
    names = [column.name for column in cursor.description]
    return {row[0]: dict(zip(names, row, strict=True)) for row in cursor.fetchall()}


def _catalogue(db: psycopg.Connection, put: Put, lines: int = 1, code: str | None = None) -> None:
    """Lines 1…n, each with one product and one SKU of the same id."""
    for n in range(1, lines + 1):
        put(db, "product_line", product_line_id=n, code=code or f"L{n}")
        put(db, "product", product_id=n, product_line_id=n)
        put(db, "sku", sku_id=n, product_id=n)


def _sale(
    db: psycopg.Connection,
    put: Put,
    *,
    customer: int,
    day: date,
    gross: float = 100,
    line: int = 1,
    store: int | None = None,
    agreed: float = 0,
    channel: str = "small_retail",
) -> None:
    """One order of one case: `gross` CZK, of which `agreed` the agreed discount (sales_pl's customer margin is the
    difference). Okres 1 must exist."""
    n = next(_ids)
    put(db, "delivery_point", delivery_point_id=n, customer_id=customer, store_id=store, okres_id=1)
    put(db, "sales_order", sales_order_id=n, customer_id=customer, delivery_point_id=n, channel=channel, ordered_on=day)
    put(
        db, "sales_order_line", sales_order_line_id=n, sales_order_id=n, sku_id=line, qty_cases=1, list_price_case=gross
    )
    if agreed:
        put(db, "sales_order_line_discount", sales_order_line_id=n, seq=1, kind="agreed", amount_line=agreed)


def _last_order_day(db: psycopg.Connection, put: Put, day: date) -> None:
    """The world's last order day, which the detectors read as `as_of`."""
    put(db, "sales_order", sales_order_id=next(_ids), ordered_on=day)


TENURE = {"valid_from": date(2023, 1, 1), "valid_to": date(2026, 12, 31)}


# ── S2: like against like ────────────────────────────────────────────────────


def test_s2_compares_mechanic_with_mechanic(db: psycopg.Connection, put: Put) -> None:
    """Premium and basic gain alike per mechanic, but the premium side runs two 1+1s to one price-off: the metric is
    1.0 (a pooled mean gave 1.13)."""
    with db.transaction(force_rollback=True):
        put(db, "campaign", campaign_id=1, has_tv=True)
        for line, premium in ((1, True), (2, False)):
            put(db, "product_line", product_line_id=line, is_premium=premium)
        runs = [(1, "price_off", 20, 40), (1, "free_goods_same", None, 90), (1, "free_goods_same", None, 90)]
        runs += [(2, "price_off", 20, 40), (2, "free_goods_same", None, 90)]
        for line, mechanic, discount, uplift in runs:
            promotion = next(_ids)
            put(
                db,
                "promotion",
                promotion_id=promotion,
                campaign_id=1,
                target_product_line_id=line,
                mechanic=mechanic,
                discount_pct=discount,
            )
            put(db, "promotion_result", promotion_id=promotion, week=date(2025, 3, 3), uplift_pct=uplift)
        metric = _one(db, "detectors/s2.sql")
    assert float(metric) == pytest.approx(1.0)


def _tv_promotion(db: psycopg.Connection, put: Put) -> None:
    """Line 1's TV promotion, 2025-11-10…12-21 (42 days), and its 1+1 in the 8 weeks before, 09-08…10-05 (35 clean
    days before are left). Four okresy, one a quarter: 1 the poorest, 4 the richest."""
    _catalogue(db, put)
    for okres, affluence in ((1, 0.8), (2, 0.9), (3, 1.0), (4, 1.3)):
        put(db, "okres", okres_id=okres, affluence_index=affluence)
    put(db, "campaign", campaign_id=1, has_tv=True)
    put(
        db,
        "promotion",
        promotion_id=1,
        campaign_id=1,
        target_product_line_id=1,
        valid_from=date(2025, 11, 10),
        valid_to=date(2025, 12, 21),
    )
    put(
        db,
        "promotion",
        promotion_id=2,
        target_product_line_id=1,
        valid_from=date(2025, 9, 8),
        valid_to=date(2025, 10, 5),
    )
    _last_order_day(db, put, date(2026, 10, 31))


def _cases(
    db: psycopg.Connection,
    put: Put,
    okres: int,
    day: date,
    qty: float,
    *,
    store: bool = True,
    channel: str = "small_retail",
) -> None:
    """One order of `qty` cases of line 1, delivered in `okres`: to a store, or to a place without one (a DC, a depot,
    an own shop, a web consumer's town)."""
    n = next(_ids)
    put(db, "delivery_point", delivery_point_id=n, okres_id=okres, store_id=n if store else None)
    put(db, "sales_order", sales_order_id=n, delivery_point_id=n, channel=channel, ordered_on=day)
    put(db, "sales_order_line", sales_order_line_id=n, sales_order_id=n, sku_id=1, qty_cases=qty)


def test_s2_affluence_reads_the_clean_days_only(db: psycopg.Connection, put: Put) -> None:
    """Gold's 1+1 surges in the TV promotion's 8 weeks before; the days it ran are left out on both sides. The rich
    okres doubles its daily cases, the poor one keeps them: lift 2 over lift 1."""
    with db.transaction(force_rollback=True):
        _tv_promotion(db, put)
        _cases(db, put, 4, date(2025, 9, 20), 350)  # the 1+1's surge
        _cases(db, put, 4, date(2025, 10, 20), 35)
        _cases(db, put, 4, date(2025, 11, 20), 84)
        _cases(db, put, 1, date(2025, 10, 20), 35)
        _cases(db, put, 1, date(2025, 11, 20), 42)
        metric = _one(db, "detectors/s2_affluence.sql")
    assert float(metric) == pytest.approx(2.0)


def test_s2_affluence_reads_the_stores_and_the_web_not_the_dcs(db: psycopg.Connection, put: Put) -> None:
    """A chain that orders to its own DC puts its national volume in the DC's okres, a rich one here: the order leaves
    the metric at 2. A web consumer's order counts where the consumer lives: doubling the poor okres's cases during
    the promotion, it brings the metric to 1."""
    with db.transaction(force_rollback=True):
        _tv_promotion(db, put)
        _cases(db, put, 4, date(2025, 10, 20), 35)
        _cases(db, put, 4, date(2025, 11, 20), 84)
        _cases(db, put, 1, date(2025, 10, 20), 35)
        _cases(db, put, 1, date(2025, 11, 20), 42)
        _cases(db, put, 4, date(2025, 11, 21), 5000, store=False, channel="big_retail")  # to the chain's DC
        assert float(_one(db, "detectors/s2_affluence.sql")) == pytest.approx(2.0)
        _cases(db, put, 1, date(2025, 11, 21), 42, store=False, channel="web")
        metric = _one(db, "detectors/s2_affluence.sql")
    assert float(metric) == pytest.approx(1.0)


def test_s2_affluence_reads_the_own_shops_not_the_depots(db: psycopg.Connection, put: Put) -> None:
    """An own shop is a site, not a store, and sells where it stands: its order doubles the poor okres's cases during
    the promotion and brings the metric to 1, as a web order does. A vending operator's depot is not where its
    machines are: its order in the rich okres leaves the metric at 1."""
    with db.transaction(force_rollback=True):
        _tv_promotion(db, put)
        _cases(db, put, 4, date(2025, 10, 20), 35)
        _cases(db, put, 4, date(2025, 11, 20), 84)
        _cases(db, put, 1, date(2025, 10, 20), 35)
        _cases(db, put, 1, date(2025, 11, 20), 42)
        _cases(db, put, 1, date(2025, 11, 21), 42, store=False, channel="own_shops")
        assert float(_one(db, "detectors/s2_affluence.sql")) == pytest.approx(1.0)
        _cases(db, put, 4, date(2025, 11, 21), 5000, store=False, channel="vending")  # to the operator's depot
        metric = _one(db, "detectors/s2_affluence.sql")
    assert float(metric) == pytest.approx(1.0)


# ── S4: every street type judged ─────────────────────────────────────────────


def test_s4_is_null_when_a_street_type_has_no_ordering_store(db: psycopg.Connection, put: Put) -> None:
    """The high street's one store ordered in 2024 only: the detector cannot judge the high street, so the metric is
    NULL, not the other two types' smallest share. Its 2025 order of Gold brings the metric to 1."""

    def order(store: int, line: int, day: date) -> None:
        n = next(_ids)
        put(db, "delivery_point", delivery_point_id=n, okres_id=1, store_id=store)
        put(db, "sales_order", sales_order_id=n, delivery_point_id=n, ordered_on=day)
        put(db, "sales_order_line", sales_order_line_id=n, sales_order_id=n, sku_id=line, qty_cases=5)

    with db.transaction(force_rollback=True):
        for n, code in enumerate(("SMESI", "POLEVKY", "GOLD"), start=1):
            put(db, "product_line", product_line_id=n, code=code)
            put(db, "product", product_id=n, product_line_id=n)
            put(db, "sku", sku_id=n, product_id=n)
        for store, street in ((1, "transport_hub"), (2, "village"), (3, "high_street")):
            put(db, "store", store_id=store, street_type=street)
        order(1, 1, date(2025, 3, 3))
        order(2, 2, date(2025, 3, 3))
        order(3, 3, date(2024, 3, 4))  # 2024: outside S4's window
        assert _one(db, "detectors/s4.sql") is None
        order(3, 3, date(2025, 3, 3))
        metric = _one(db, "detectors/s4.sql")
    assert float(metric) == pytest.approx(1.0)


# ── S1: the region's weeks ───────────────────────────────────────────────────


def test_s1_weather_reads_the_stores_not_the_dcs(db: psycopg.Connection, put: Put) -> None:
    """A chain that orders to its own DC puts its national volume in the DC's okres, and so in the DC's region: the
    region's week counts the store's 10 cases alone."""
    with db.transaction(force_rollback=True):
        _catalogue(db, put, code="POLEVKY")
        put(db, "okres", okres_id=1)
        put(db, "area", area_id=1, region_id=1)
        put(db, "area_okres", area_id=1, okres_id=1)
        _cases(db, put, 1, date(2025, 1, 15), 10)
        _cases(db, put, 1, date(2025, 1, 16), 5000, store=False, channel="big_retail")  # to the chain's DC
        weeks = _cte(db, "detectors/s1_weather.sql", "weekly_cases")
    assert float(weeks[1]["cases"]) == pytest.approx(10)


# ── S3: rates over their bases ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("status", "until", "expected_rep"),
    [
        pytest.param("lost", date(2024, 2, 14), 1, id="in-window"),
        pytest.param("lost", date(2024, 2, 29), 2, id="transfer-day"),
        pytest.param("lost", date(2023, 12, 31), 1, id="first-day"),
        pytest.param("lost", date(2024, 3, 30), 2, id="last-day"),
        pytest.param("lost", date(2024, 3, 31), None, id="after-cutoff"),
        pytest.param("active", None, None, id="open-active-customer"),
        pytest.param("active", date(2024, 3, 15), None, id="censored-active-customer"),
    ],
)
def test_s3_attributes_only_effective_churn_in_the_window(
    db: psycopg.Connection, put: Put, status: str, until: date | None, expected_rep: int | None
) -> None:
    with db.transaction(force_rollback=True):
        put(db, "area", area_id=10)
        for rep, start, end in (
            (1, TENURE["valid_from"], date(2024, 2, 29)),
            (2, date(2024, 3, 1), TENURE["valid_to"]),
        ):
            put(
                db,
                "assignment",
                assignment_id=rep,
                employee_id=rep,
                kind="rep_area",
                area_id=10,
                valid_from=start,
                valid_to=end,
            )
        put(db, "store", store_id=1, area_id=10, store_class="minimarket")
        put(
            db,
            "customer",
            customer_id=1,
            channel="small_retail",
            store_id=1,
            since=date(2023, 6, 1),
            until=until,
            status=status,
        )
        _last_order_day(db, put, date(2024, 3, 31))
        losses = _cte(db, "detectors/s3.sql", "lost")
    assert {rep: row["n"] for rep, row in losses.items()} == ({} if expected_rep is None else {expected_rep: 1})


def test_s3_acquisition_is_per_potential_store_not_per_day(db: psycopg.Connection, put: Put) -> None:
    """Two reps win one store in fifty: one in an area of 50 stores, one in an area of 200. Their acquisition rates
    are equal; per duty day they were 4× apart."""
    with db.transaction(force_rollback=True):
        for rep, area, stores, won in ((1, 10, 50, 1), (2, 20, 200, 4)):
            put(db, "area", area_id=area)
            put(db, "assignment", assignment_id=rep, employee_id=rep, kind="rep_area", area_id=area, **TENURE)
            for k in range(stores):
                store = area * 1000 + k
                put(db, "store", store_id=store, area_id=area, store_class="minimarket")
                if k < won:
                    since = date(2024, 6, 1)
                    put(db, "customer", customer_id=store, channel="small_retail", store_id=store, since=since)
        _last_order_day(db, put, date(2024, 12, 31))
        rates = _cte(db, "detectors/s3.sql", "rates")
    acquisition = {rep: float(rates[rep]["acquisition"]) for rep in (1, 2)}
    assert acquisition[1] == pytest.approx(1 / (50 * 366 - 214))
    assert acquisition[2] == pytest.approx(acquisition[1])


def _s3_fixture_csv(db: psycopg.Connection, run: Path) -> Build:
    for table in (
        "area",
        "assignment",
        "chain",
        "customer",
        "product",
        "sales_order",
        "sales_order_line",
        "sku",
        "store",
        "visit",
    ):
        query = sql.SQL("COPY hartland.{} TO STDOUT WITH (FORMAT CSV, HEADER)").format(sql.Identifier(table))
        with (run / f"{table}.csv").open("wb") as out, db.cursor().copy(query) as copy:
            for chunk in copy:
                out.write(chunk)
    return Build(run)


def _assert_s3_acquisition(db: psycopg.Connection, build: Build, expected: dict[int, tuple[int, int]]) -> None:
    sql_rows = db.execute((STORIES_DIR / "s3_acquisition.sql").read_text(encoding="utf-8")).fetchall()
    assert {rep: (wins, days) for rep, wins, days, _ in sql_rows} == expected
    counts = acquisition_counts(build)
    assert dict(zip(counts.index, counts.itertuples(index=False, name=None), strict=True)) == expected
    observed = s3_counts(build, reconcile=True)
    statement = s3_skills.paired_sql(s3_skills.DETECTOR.read_text(encoding="utf-8"))
    paired = db.execute(statement, {"labels": Jsonb({}), "null": False}).fetchone()
    assert paired is not None
    for row in paired[2]:
        rep = int(row["employee_id"])
        assert (row["wins"], row["potential_days"]) == expected[rep]
        assert row["legacy_potential_days"] == observed.at[rep, "legacy_potential_days"]
    assert {int(row["employee_id"]) for row in paired[2]} == set(expected)
    actual = observed[["wins", "potential_days"]]
    assert dict(zip(actual.index, actual.itertuples(index=False, name=None), strict=True)) == expected
    appeal = pd.DataFrame({"customer_id": [1], "appeal": [1.2], "neutral_daily_hazard": [0.002]})
    opportunity = s3_acquisition_diagnostics.store_days(build, appeal).set_index("employee_id")
    for rep, (wins, days) in expected.items():
        assert opportunity.loc[rep, "eligible_days"] == days
        assert opportunity.loc[rep, "wins"] == wins
        assert opportunity.loc[rep, "expected_neutral_wins"] == pytest.approx(0.002 * days)

    old_wins = _cte(db, "detectors/s3.sql", "won")
    assert {rep: wins for rep, (wins, _) in expected.items() if wins} == {
        rep: row["n"] for rep, row in old_wins.items()
    }
    csv_rates = s3_rates(build)["acquisition"]
    for rep, wins, days, acquisition in sql_rows:
        if days:
            assert float(acquisition) == pytest.approx(wins / days)
            assert csv_rates.loc[rep] == pytest.approx(wins / days)
        else:
            assert acquisition is None and pd.isna(csv_rates.loc[rep])


def test_s3_legacy_acquisition_exposure_after_a_loss(db: psycopg.Connection, put: Put, tmp_path: Path) -> None:
    """A day-2 win and day-4 loss: the old denominator counts days 1, 4 and 5. The generator offers days 1 and 2."""
    with db.transaction(force_rollback=True):
        put(db, "area", area_id=10, code="PHA-03")
        put(db, "assignment", assignment_id=1, employee_id=1, kind="rep_area", area_id=10, **TENURE)
        put(db, "store", store_id=1, area_id=10, store_class="minimarket")
        put(
            db,
            "customer",
            customer_id=1,
            channel="small_retail",
            store_id=1,
            since=date(2024, 1, 2),
            until=date(2024, 1, 3),
            status="lost",
        )
        _last_order_day(db, put, date(2024, 1, 5))
        assert _cte(db, "detectors/s3.sql", "won")[1]["n"] == 1
        assert float(_cte(db, "detectors/s3.sql", "rates")[1]["acquisition"]) == pytest.approx(1 / 3)
        assert _one(db, "detectors/s3.sql") == 1
        build = _s3_fixture_csv(db, tmp_path)
        _assert_s3_acquisition(db, build, {1: (1, 2)})
    assert s3_rates(build, legacy_acquisition=True).loc[1, "acquisition"] == pytest.approx(1 / 3)
    assert s3(build, StoriesConfig.load()) == 1


@pytest.mark.parametrize(
    ("since", "until", "status", "opened_on", "closed_on", "expected"),
    [
        pytest.param(None, None, "potential", None, None, {1: (0, 1), 2: (0, 4)}, id="never-won"),
        pytest.param(
            date(2023, 12, 1),
            date(2024, 1, 1),
            "lost",
            None,
            None,
            {1: (0, 0), 2: (0, 0)},
            id="won-before-window",
        ),
        pytest.param(
            date(2024, 1, 2),
            date(2024, 1, 3),
            "lost",
            None,
            None,
            {1: (0, 1), 2: (1, 1)},
            id="won-on-transfer",
        ),
        pytest.param(
            None,
            None,
            "potential",
            date(2024, 1, 2),
            date(2024, 1, 4),
            {1: (0, 0), 2: (0, 3)},
            id="bounded-open-days",
        ),
    ],
)
def test_s3_acquisition_exposure_follows_territory_on_each_day(
    db: psycopg.Connection,
    put: Put,
    tmp_path: Path,
    since: date | None,
    until: date | None,
    status: str,
    opened_on: date | None,
    closed_on: date | None,
    expected: dict[int, tuple[int, int]],
) -> None:
    with db.transaction(force_rollback=True):
        put(db, "area", area_id=10)
        put(
            db,
            "assignment",
            assignment_id=1,
            employee_id=1,
            kind="rep_area",
            area_id=10,
            valid_from=TENURE["valid_from"],
            valid_to=date(2024, 1, 1),
        )
        put(
            db,
            "assignment",
            assignment_id=2,
            employee_id=2,
            kind="rep_area",
            area_id=10,
            valid_from=date(2024, 1, 2),
            valid_to=TENURE["valid_to"],
        )
        put(
            db,
            "store",
            store_id=1,
            area_id=10,
            store_class="minimarket",
            opened_on=opened_on,
            closed_on=closed_on,
        )
        put(db, "customer", customer_id=1, channel="small_retail", store_id=1, since=since, until=until, status=status)
        _last_order_day(db, put, date(2024, 1, 5))
        db.execute("SET LOCAL search_path TO hartland")
        _assert_s3_acquisition(db, _s3_fixture_csv(db, tmp_path), expected)


def test_s3_the_historys_first_orders_add_no_line(db: psycopg.Connection, put: Put) -> None:
    """A customer since 2022 buying its four usual lines in January 2024 adds nothing; a fifth line in July does."""
    with db.transaction(force_rollback=True):
        _catalogue(db, put, lines=5)
        put(db, "okres", okres_id=1)
        put(db, "area", area_id=10)
        put(db, "assignment", assignment_id=1, employee_id=1, kind="rep_area", area_id=10, **TENURE)
        put(db, "store", store_id=1, area_id=10, store_class="minimarket")
        put(db, "customer", customer_id=1, channel="small_retail", store_id=1, since=date(2022, 5, 1))
        for line in range(1, 5):
            _sale(db, put, customer=1, store=1, line=line, day=date(2024, 1, 15))
        assert _cte(db, "detectors/s3.sql", "rates")[1]["cross_sell"] == 0
        _sale(db, put, customer=1, store=1, line=5, day=date(2024, 7, 1))
        rates = _cte(db, "detectors/s3.sql", "rates")
    assert float(rates[1]["cross_sell"]) == pytest.approx(1 / 183)  # one line ÷ 2024-01-01…07-01


def test_s3_counts_small_retail_only(db: psycopg.Connection, put: Put) -> None:
    """A HoReCa customer won in the area (the KAMs') is not the rep's win."""
    with db.transaction(force_rollback=True):
        put(db, "area", area_id=10)
        put(db, "assignment", assignment_id=1, employee_id=1, kind="rep_area", area_id=10, **TENURE)
        put(db, "store", store_id=1, area_id=10, store_class="minimarket")
        put(db, "store", store_id=2, area_id=10, store_class="horeca")
        put(db, "customer", customer_id=2, channel="horeca", store_id=2, since=date(2024, 6, 1))
        _last_order_day(db, put, date(2024, 12, 31))
        rates = _cte(db, "detectors/s3.sql", "rates")
    assert rates[1]["acquisition"] == 0


def test_s3_conversion_counts_the_market_only(db: psycopg.Connection, put: Put) -> None:
    """The rep converts one visit in two at an independent. Two visits without an order at a key-account chain's
    station, whose orders come through the key account, leave the rate at a half (counted, they gave a quarter)."""
    with db.transaction(force_rollback=True):
        put(db, "area", area_id=10)
        put(db, "assignment", assignment_id=1, employee_id=1, kind="rep_area", area_id=10, **TENURE)
        put(db, "chain", chain_id=1, is_key_account=True)
        put(db, "store", store_id=1, area_id=10, store_class="minimarket")
        put(db, "store", store_id=2, area_id=10, store_class="petrol", chain_id=1)
        put(db, "customer", customer_id=1, channel="small_retail", store_id=1)
        put(db, "customer", customer_id=2, channel="gas_ka", store_id=2)
        for k, (store, outcome) in enumerate(((1, "order"), (1, "no_order"), (2, "no_order"), (2, "no_order"))):
            day = date(2024, 3, 4) + timedelta(days=k)
            put(
                db,
                "visit",
                visit_id=k,
                employee_id=1,
                store_id=store,
                customer_id=store,
                day=day,
                kind="sales",
                outcome=outcome,
            )
        _last_order_day(db, put, date(2024, 12, 31))
        rates = _cte(db, "detectors/s3.sql", "rates")
    assert float(rates[1]["conversion"]) == pytest.approx(0.5)


# ── S5: the gain of a display ────────────────────────────────────────────────


def _pos(db: psycopg.Connection, put: Put) -> None:
    _catalogue(db, put)
    put(db, "okres", okres_id=1)
    put(db, "region", region_id=1, code="PHA")
    put(db, "pos_asset", pos_asset_id=1, region_id=1, cost=36_000)


def test_s5_a_display_that_wins_a_new_store_gains(db: psycopg.Connection, put: Put) -> None:
    """No orders in the 8 weeks before and ten during: the gain is all ten. A loan without any order keeps its cost."""
    with db.transaction(force_rollback=True):
        _pos(db, put)
        for customer in (1, 2):
            put(db, "store", store_id=customer)
            put(db, "customer", customer_id=customer, store_id=customer)
            put(
                db,
                "pos_loan",
                pos_loan_id=customer,
                pos_asset_id=1,
                customer_id=customer,
                store_id=customer,
                lent_on=date(2025, 3, 3),
                returned_on=date(2025, 6, 1),
            )
        for week in range(10):
            _sale(db, put, customer=1, store=1, day=date(2025, 3, 10) + timedelta(weeks=week), gross=1000)
        db.execute("REFRESH MATERIALIZED VIEW hartland.sales_pl")
        margin = _cte(db, "detectors/s5.sql", "margin")
    assert float(margin[1]["gain"]) == pytest.approx(10_000)
    assert margin[1]["cost"] > 0
    assert (margin[2]["gain"], margin[2]["cost"] > 0) == (0, True)


def test_s5_a_display_at_a_chain_store_reads_that_store(db: psycopg.Connection, put: Put) -> None:
    """A loan at one store of a chain customer reads that store's sales, not the chain's."""
    with db.transaction(force_rollback=True):
        _pos(db, put)
        put(db, "customer", customer_id=1, channel="big_retail")
        for store in (1, 2):
            put(db, "store", store_id=store)
        put(db, "pos_loan", pos_loan_id=1, pos_asset_id=1, customer_id=1, store_id=1, lent_on=date(2025, 3, 3))
        _sale(db, put, customer=1, store=1, day=date(2025, 4, 1), gross=1000, channel="big_retail")
        _sale(db, put, customer=1, store=2, day=date(2025, 4, 1), gross=5000, channel="big_retail")
        db.execute("REFRESH MATERIALIZED VIEW hartland.sales_pl")
        margin = _cte(db, "detectors/s5.sql", "margin")
    assert float(margin[1]["gain"]) == pytest.approx(1000)


def test_s5_a_loan_outside_the_history_is_ignored(db: psycopg.Connection, put: Put) -> None:
    """Lent after the world's last order day (no negative days), or before 2024-02-26 (no 8 weeks before)."""
    with db.transaction(force_rollback=True):
        _pos(db, put)
        put(db, "customer", customer_id=1)
        for loan, lent_on in ((1, date(2025, 3, 3)), (2, date(2025, 6, 1)), (3, date(2024, 1, 15))):
            put(db, "pos_loan", pos_loan_id=loan, pos_asset_id=1, customer_id=1, lent_on=lent_on)
        _last_order_day(db, put, date(2025, 5, 31))
        db.execute("REFRESH MATERIALIZED VIEW hartland.sales_pl")
        margin = _cte(db, "detectors/s5.sql", "margin")
    assert set(margin) == {1}


def test_s5_counts_the_giveaways_from_the_loans_first_day(db: psycopg.Connection, put: Put) -> None:
    """The loans count from 2024-02-26, so the give-aways do too: one handed out in January is not charged."""
    with db.transaction(force_rollback=True):
        _pos(db, put)
        put(db, "area", area_id=1, region_id=1)
        put(db, "store", store_id=1, area_id=1)
        for k, day in enumerate((date(2024, 1, 15), date(2024, 3, 4))):
            put(db, "visit", visit_id=k, store_id=1, day=day)
            put(db, "pos_handout", pos_handout_id=k, visit_id=k, cost=100 * (k + 1))
        _last_order_day(db, put, date(2025, 5, 31))
        giveaway = _cte(db, "detectors/s5.sql", "giveaway")
    assert float(giveaway["PHA"]["cost"]) == pytest.approx(200)


def _s5_case(lifts: dict[str, float], giveaways: dict[str, float]) -> dict[str, list[dict[str, Any]]]:
    """Six regions, one store, customer and display each, lent 2025-03-03 to 2025-06-01: an order of 1 000 CZK a week in
    the 8 weeks before, × 1 + the region's lift during the loan, and one give-away of the region's cost."""
    rows: dict[str, list[dict[str, Any]]] = {
        "okres": [{"okres_id": 1}],
        "product_line": [{"product_line_id": 1, "code": "L1"}],
        "product": [{"product_id": 1, "product_line_id": 1}],
        "sku": [{"sku_id": 1, "product_id": 1}],
        "sales_order_line_discount": [],
    }
    for name in ("region", "area", "store", "customer", "delivery_point", "pos_asset", "pos_loan", "visit"):
        rows[name] = []
    for name in ("sales_order", "sales_order_line", "pos_handout"):
        rows[name] = []
    lent, back = date(2025, 3, 3), date(2025, 6, 1)
    n = itertools.count(100)
    for r, code in enumerate(lifts, start=1):
        rows["region"].append({"region_id": r, "code": code})
        rows["area"].append({"area_id": r, "region_id": r})
        rows["store"].append({"store_id": r, "area_id": r})
        rows["customer"].append({"customer_id": r, "store_id": r})
        rows["delivery_point"].append({"delivery_point_id": r, "customer_id": r, "store_id": r, "okres_id": 1})
        rows["pos_asset"].append({"pos_asset_id": r, "region_id": r, "cost": 36_000.0})
        loan = {"pos_loan_id": r, "pos_asset_id": r, "customer_id": r, "store_id": r, "lent_on": lent}
        rows["pos_loan"].append(loan | {"returned_on": back})
        for week in range(-8, 13):
            day = lent + timedelta(weeks=week)
            k = next(n)
            gross = 1000.0 * (1 + lifts[code] if day >= lent else 1)
            rows["sales_order"].append(
                {"sales_order_id": k, "customer_id": r, "delivery_point_id": r, "channel": "small_retail"}
                | {"ordered_on": day}
            )
            rows["sales_order_line"].append(
                {"sales_order_line_id": k, "sales_order_id": k, "sku_id": 1, "qty_cases": 1.0}
                | {"list_price_case": round(gross, 2), "delivery_cost_case": None, "warehouse_cost_case": None}
            )
        k = next(n)
        rows["visit"].append({"visit_id": k, "store_id": r, "day": date(2025, 4, 7)})
        rows["pos_handout"].append({"pos_handout_id": k, "visit_id": k, "cost": giveaways[code]})
    k = next(n)
    rows["sales_order"].append({"sales_order_id": k, "customer_id": 1, "delivery_point_id": 1} | {"ordered_on": back})
    rows["sales_order_line"].append(
        {"sales_order_line_id": k, "sales_order_id": k, "sku_id": 1, "qty_cases": 1.0}
        | {"list_price_case": 1000.0, "delivery_cost_case": None, "warehouse_cost_case": None}
    )
    return rows


def _csv_cell(value: Any) -> str:
    return "" if value is None else value.isoformat() if isinstance(value, date) else str(value)


def _s5_in_sql(
    db: psycopg.Connection, put: Put, rows: dict[str, list[dict[str, Any]]], run: Path
) -> tuple[Any, Any, float, float]:
    """s5.sql's and s5_best_worst.sql's metrics on `rows`, and the pandas twins' on their CSV build."""
    run.mkdir(parents=True, exist_ok=True)
    headers = {"sales_order_line_discount": ["sales_order_line_id", "seq", "kind", "amount_line"]}
    for table, found in rows.items():
        with (run / f"{table}.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(found[0]) if found else headers[table], lineterminator="\n")
            writer.writeheader()
            for row in found:
                writer.writerow({k: _csv_cell(v) for k, v in row.items()})
    build, stories = Build(run), StoriesConfig.load()
    twins = s5(build, stories), s5_best_worst(build, stories)
    with db.transaction(force_rollback=True):
        for table, found in rows.items():
            for row in found:
                put(db, table, **row)
        db.execute("REFRESH MATERIALIZED VIEW hartland.sales_pl")
        metrics = _one(db, "detectors/s5.sql"), _one(db, "historical/s5_best_worst_ratio.sql")
    return (*metrics, *twins)


def test_s5_the_twins_are_the_sql_s_values(db: psycopg.Connection, put: Put, tmp_path: Path) -> None:
    """The returns fall with the managers' skill: rho is the SQL's on average ranks (VCH and SMS share theirs), and the
    spread PHA's gain ÷ cost over VCH's, in SQL as in the twins."""
    lifts = {"PHA": 0.8, "JMV": 0.6, "SJC": 0.4, "ZSC": 0.2, "VCH": 0.15, "SMS": 0.1}
    giveaways = dict.fromkeys(lifts, 500.0)
    rho, spread, rho_twin, spread_twin = _s5_in_sql(db, put, _s5_case(lifts, giveaways), tmp_path)
    assert float(rho) == pytest.approx(rho_twin, rel=1e-9) and rho_twin > 0.98
    assert float(spread) == pytest.approx(spread_twin, rel=1e-9) and spread_twin > 3


def test_s5_a_worst_region_destroying_margin_is_null_in_both(db: psycopg.Connection, put: Put, tmp_path: Path) -> None:
    """VCH's displays lose margin: its gain ÷ cost is ≤ 0, so the spread is NULL — NaN in the twin."""
    lifts = {"PHA": 0.8, "JMV": 0.6, "SJC": 0.4, "ZSC": 0.2, "VCH": -0.3, "SMS": 0.1}
    _, spread, _, spread_twin = _s5_in_sql(db, put, _s5_case(lifts, dict.fromkeys(lifts, 500.0)), tmp_path)
    assert spread is None and math.isnan(spread_twin)


# ── S6: the twin's measure in SQL (G1 S1.5 T1(d)) ─────────────────────────────


def _s6_in_sql(db: psycopg.Connection, put: Put, s6_case: Any, run: Path) -> tuple[Any, float]:
    """s6.sql's metric on conftest's `s6_case` and the pandas twin's on its CSV build. `sales_pl`'s Customer Margin is
    the net revenue where the costs are NULL, never NULL itself."""
    s6_case.write(run)
    twin = s6(Build(run), StoriesConfig.load())
    with db.transaction(force_rollback=True):
        for table, rows in s6_case.tables.items():
            for row in rows:
                put(db, table, **row)
        db.execute("REFRESH MATERIALIZED VIEW hartland.sales_pl")
        ((nulls,),) = db.execute("SELECT count(*) FROM hartland.sales_pl WHERE customer_margin IS NULL").fetchall()
        metric = _one(db, "detectors/s6.sql")
    assert nulls == 0
    return metric, twin


def test_s6_is_the_twin_s_value_on_the_hand_built_case(
    db: psycopg.Connection, put: Put, s6_case: Any, tmp_path: Path
) -> None:
    """The disciplined customer's gain a crown less the undisciplined one's: a difference, so the negative side
    holds."""
    metric, twin = _s6_in_sql(db, put, s6_case, tmp_path)
    assert twin > 0.5 and float(metric) == pytest.approx(twin, rel=1e-6)


def test_s6_leaves_out_what_the_twin_leaves_out(
    db: psycopg.Connection, put: Put, s6_case: Any, tmp_path: Path, s6_left_out: str
) -> None:
    """Each way of `S6Case.LEFT_OUT` leaves the disciplined side with no agreement counted in SQL as in the twin —
    those on the sums too, where the twin's `< 0.0005` and the SQL's `> 0` are different code (review-225 R3)."""
    s6_case.leave_out(s6_left_out)
    metric, twin = _s6_in_sql(db, put, s6_case, tmp_path)
    assert metric is None and math.isnan(twin)


# ── the probes ───────────────────────────────────────────────────────────────


def test_a13_a_stop_after_the_third_rejection(db: psycopg.Connection, put: Put) -> None:
    """G2 S2.2: only A-13's reason counts — a rep's own rejections stop a line too (the rule), but are not the case."""
    reason = str(StoriesConfig.load().anomaly("A-13").parameters["reason_cs"])

    def prompts(customer: int, count: int, why: str = reason) -> None:
        for k in range(count):
            put(
                db,
                "rep_prompt",
                rep_prompt_id=next(_ids),
                customer_id=customer,
                kind="unsupplied_items",
                generated_on=date(2025, 1, 6) + timedelta(weeks=2 * k),
                payload='{"line": "NUDLE", "product": "NUDLE-KURECI", "skus": ["2931000000944"]}',
                outcome="rejected",
                outcome_reason=why,
            )

    with db.transaction(force_rollback=True):
        prompts(1, 5)  # rejected five times: no stop
        assert _one(db, "probes/a13.sql") == 0
        prompts(3, 3, why="podnět se pro prodejnu nehodí")  # three of the rep's own: the rule, not the case
        assert _one(db, "probes/a13.sql") == 0
        prompts(2, 3)  # rejected three times, then none
        assert _one(db, "probes/a13.sql") == 1


def test_a14_finds_the_planted_signature_not_any_hold(db: psycopg.Connection, put: Put) -> None:
    def order(customer: int, day: date, reason: str | None = "credit_limit", status: str = "released") -> None:
        put(
            db,
            "sales_order",
            sales_order_id=next(_ids),
            customer_id=customer,
            ordered_on=day,
            hold_reason=reason,
            status=status,
        )

    with db.transaction(force_rollback=True):
        order(1, date(2026, 6, 10))  # one held order: the policy, not the case
        assert _one(db, "probes/a14.sql") == 0
        order(2, date(2026, 6, 3))
        order(2, date(2026, 6, 17))  # two held, both released, none before: the case
        assert _one(db, "probes/a14.sql") == 1
        order(3, date(2026, 6, 3))
        order(3, date(2026, 6, 17))
        order(3, date(2025, 9, 8), reason="overdue")  # held before: a customer with a history of holds
        assert _one(db, "probes/a14.sql") == 1


def test_a6_is_the_twin_s_count_on_the_hand_built_arc(
    db: psycopg.Connection, put: Put, tmp_path: Path, a6_rows: Any
) -> None:
    """G2 S2.3 T7: a6.sql on conftest's `a6_case` gives the twin's count — the sightings with the arc whole, none with a
    leg missing (the facings too flat, the dip too shallow, no sighting); on a build that ends inside the weeks the
    planted dip and no other, on one that ends before the dip's `from` none (review-248 R9)."""
    a6_case, write_rows = a6_rows
    cut = date(2025, 11, 30)  # review-248 R9: a build that ends inside the weeks reads its days, as the twin
    arcs: list[tuple[int, float, float, int, date | None]] = [
        (5, 1.5, 0.88, 5, None),
        (5, 1.2, 0.88, 0, None),
        (5, 1.5, 0.96, 0, None),
        (0, 1.5, 0.88, 0, None),
        (3, 1.5, 0.88, 3, cut),
        (3, 1.5, 1.0, 0, cut),
        (1, 1.5, 0.88, 0, date(2025, 11, 7)),
    ]
    for k, (seen, lift, dip, found, ends) in enumerate(arcs):
        rows = a6_case(seen, lift, dip, cut=ends)
        write_rows(tmp_path / str(k), rows)
        twin = a6(Build(tmp_path / str(k)), StoriesConfig.load())
        with db.transaction(force_rollback=True):
            for table, held in rows.items():
                for row in held:
                    put(db, table, **row)
            db.execute("REFRESH MATERIALIZED VIEW hartland.sales_pl")
            metric = _one(db, "probes/a6.sql")
        assert (metric, twin) == (found, found)


def test_a12_sees_more_buyers_not_only_bigger_baskets(db: psycopg.Connection, put: Put) -> None:
    """Liberec sells one Premium soup in 5 of its 10 receipts, the other shop in 2 of 10: 2.5× more buyers, one unit
    each. Per buying basket both were 1."""
    with db.transaction(force_rollback=True):
        _catalogue(db, put, code="PREMIUM")
        for site, code, buyers in ((1, "SH-LIBEREC", 5), (2, "SH-JINDE", 2)):
            put(db, "site", site_id=site, code=code, kind="shop")
            for k in range(10):
                receipt = next(_ids)
                put(db, "shop_receipt", shop_receipt_id=receipt, site_id=site)
                if k < buyers:
                    put(db, "shop_receipt_line", shop_receipt_line_id=receipt, shop_receipt_id=receipt, sku_id=1, qty=1)
        assert _one(db, "probes/a12.sql") == 1
