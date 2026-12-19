"""The determinism battery (G1 S1.4 T5, `05` §7). The unit tier: the measures — a build's per-file hashes, and its
closed documents by a day, the rows a prolong to that day must give as a straight build does whatever was appended
after or in which order — and a prolong of a few days against a straight build: refused on a run of other inputs
(⚑R221-A), and run again after one that stopped, with no row written twice (review-221 R2). The build tier
(`-m build`): two 2024 builds byte-equal, prolongs from 2024-04-09 to 05-09 and across 2024-03-31 equal to the straight
2025 build on the closed documents, another seed another world."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

import hartland_sim
from hartland_sim.checks.determinism import closed, hashes
from hartland_sim.config import StoriesConfig, WorldConfig
from hartland_sim.io.csv_writer import CsvWriter
from hartland_sim.loop import build as builder
from hartland_sim.loop.build import BUILD_JSON, PROLONG_MARK, Built, build, prolong
from hartland_sim.loop.day import Loop
from hartland_sim.loop.pricing import channel_list, standard_list
from hartland_sim.loop.warmup import Output
from hartland_sim.period import month_end
from hartland_sim.setup.market import Market
from hartland_sim.setup.opening import meta
from hartland_sim.setup.run import Setup
from hartland_sim.world import Checkpoint, Meta

WORLD = WorldConfig.load()
STORIES = StoriesConfig.load()
EARLY = replace(WORLD, history=replace(WORLD.history, first_day=date(2023, 1, 1)))  # the loop writes from day one
BUILT, DAY = date(2023, 1, 3), date(2023, 1, 5)  # the miniature battery's build and its prolong's day


def _write(run: Path, table: str, header: list[str], rows: list[list[str]]) -> None:
    run.mkdir(parents=True, exist_ok=True)
    with (run / f"{table}.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _run(run: Path, orders: list[list[str]], extra_plan: bool = False) -> Path:
    _write(run, "sales_order", ["sales_order_id", "ordered_on"], orders)
    lines = [[f"{o[0]}1", o[0], "2.000"] for o in orders]
    _write(run, "sales_order_line", ["sales_order_line_id", "sales_order_id", "qty_cases"], lines)
    _write(run, "sales_order_line_discount", ["sales_order_line_id", "seq"], [[line[0], "1"] for line in lines])
    plan = [["2024-02-01", "3", "1.0"], ["2024-04-01", "1", "2.0"]]  # made 2024-01-31 · 2024-01-31
    if extra_plan:
        plan.append(["2024-05-01", "1", "9.0"])  # made 2024-02-29: after the day
    _write(run, "sales_plan", ["month", "version", "planned_cases"], plan)
    _write(run, "store", ["store_id"], [["1"], ["2"]])
    _write(run, "customer", ["customer_id", "until"], [["1", ""]])
    return run


def test_closed_documents_ignore_the_rows_after_the_day_and_the_order_appended(tmp_path: Path) -> None:
    day = date(2024, 2, 10)
    straight = _run(tmp_path / "a", [["1", "2024-02-01"], ["2", "2024-02-10"], ["3", "2024-03-01"]], extra_plan=True)
    prolonged = _run(tmp_path / "b", [["2", "2024-02-10"], ["1", "2024-02-01"]])
    _write(prolonged, "customer", ["customer_id", "until"], [["1", "2024-02-10"]])  # rendered at its end: not closed
    assert closed(straight, day) == closed(prolonged, day)
    assert set(closed(straight, day)) == {
        "sales_order",
        "sales_order_line",
        "sales_order_line_discount",
        "sales_plan",
        "store",
    }
    assert hashes(straight) != hashes(prolonged)


def test_closed_annual_sales_plan_uses_one_december_issue_date(tmp_path: Path) -> None:
    header = ["month", "version", "planned_cases"]
    jan_v1, jan_v2, jan_v3 = [["2024-01-01", str(v), str(v)] for v in (1, 2, 3)]
    feb_v3 = ["2024-02-01", "3", "4"]
    jan_v0, jul_v0 = ["2024-01-01", "0", "11"], ["2024-07-01", "0", "12"]
    rows = [jan_v0, jan_v1, jan_v2, jan_v3, feb_v3, jul_v0]
    actual = tmp_path / "actual"
    _write(actual, "sales_plan", header, rows)

    december30, december31, january31 = date(2023, 12, 30), date(2023, 12, 31), date(2024, 1, 31)
    for cutoff, included in (
        (december30, [jan_v1, jan_v2]),
        (december31, [jan_v1, jan_v2, jan_v3, jan_v0, jul_v0]),
        (january31, rows),
    ):
        control = tmp_path / cutoff.isoformat()
        _write(control, "sales_plan", header, included)
        assert closed(actual, cutoff)["sales_plan"] == closed(control, date(2025, 1, 1))["sales_plan"]

    before = [closed(actual, cutoff)["sales_plan"] for cutoff in (december30, december31)]
    jul_v0[2] = "13"
    _write(actual, "sales_plan", header, rows)
    assert closed(actual, december30)["sales_plan"] == before[0]
    assert closed(actual, december31)["sales_plan"] != before[1]


def test_closed_supply_rows_follow_their_day_or_receipt_parent(tmp_path: Path) -> None:
    short, long = tmp_path / "short", tmp_path / "long"
    cutoff = date(2024, 3, 31)
    rows = {
        "supply_plan": (["month", "planned_cases"], ["2024-04-01", "100"], ["2024-05-01", "200"]),
        "stock_day": (["day", "on_hand_cases"], ["2024-03-31", "10"], ["2024-04-01", "20"]),
        "stock_movement": (["day", "qty_cases"], ["2024-03-31", "-3"], ["2024-04-01", "10"]),
        "inbound_transport": (["day", "cost"], ["2024-03-31", "10"], ["2024-04-01", "20"]),
        "goods_receipt": (["goods_receipt_id", "received_on"], ["1", "2024-03-31"], ["2", "2024-04-01"]),
        "goods_receipt_line": (["goods_receipt_id", "qty_cases"], ["1", "10"], ["2", "20"]),
    }
    for table, (header, first, later) in rows.items():
        _write(short, table, header, [first])
        _write(long, table, header, [first, later])

    expected = closed(short, cutoff)
    assert set(expected) == set(rows)
    assert closed(long, cutoff) == expected

    previous_month = closed(short, date(2024, 3, 30))
    assert all(previous_month[table] != expected[table] for table in rows)
    _write(long, "goods_receipt_line", ["goods_receipt_id", "qty_cases"], [["1", "11"], ["2", "20"]])
    changed = closed(long, cutoff)
    assert [name for name in expected if changed[name] != expected[name]] == ["goods_receipt_line"]


def test_closed_finance_keeps_only_rows_posted_by_the_cutoff(tmp_path: Path) -> None:
    short, long = tmp_path / "short", tmp_path / "long"
    cutoff = date(2024, 3, 31)
    first, later = "2024-03-31", "2024-04-01"
    _write(short, "sales_order", ["sales_order_id", "ordered_on", "status"], [["1", first, "held"]])
    _write(long, "sales_order", ["sales_order_id", "ordered_on", "status"], [["1", first, "released"]])
    invoice = ["invoice_id", "issued_on", "net_amount", "status"]
    _write(short, "invoice", invoice, [["1", first, "100.00", "open"]])
    _write(long, "invoice", invoice, [["1", first, "100.00", "paid"], ["2", later, "50.00", "open"]])
    ap = ["ap_invoice_id", "issued_on", "paid_on"]
    _write(short, "ap_invoice", ap, [["1", first, ""]])
    _write(long, "ap_invoice", ap, [["1", first, later], ["2", later, ""]])
    regular = {
        "invoice_line": (["invoice_id", "qty_cases"], ["1", "3"], ["2", "2"]),
        "payment": (["payment_id", "received_on"], ["1", first], ["2", later]),
        "payment_allocation": (["payment_id", "invoice_id"], ["1", "1"], ["2", "1"]),
        "dunning": (["invoice_id", "sent_on"], ["1", first], ["1", later]),
        "return": (["return_id", "returned_on"], ["1", first], ["2", later]),
        "return_request_hdr": (["rr_request_number", "rr_requested_date"], ["1", first], ["2", later]),
        "return_request_line": (["rl_request_number", "rl_quantity"], ["1", "6"], ["2", "12"]),
    }
    for table, (header, row, next_row) in regular.items():
        _write(short, table, header, [row])
        _write(long, table, header, [row, next_row])
    assert closed(short, cutoff) == closed(long, cutoff)
    _write(long, "invoice", invoice, [["1", first, "110.00", "paid"], ["2", later, "50.00", "open"]])
    expected, changed = closed(short, cutoff), closed(long, cutoff)
    assert {name for name in expected if expected[name] != changed[name]} == {"invoice"}


def test_closed_finance_ignores_facts_first_posted_after_the_cutoff(tmp_path: Path) -> None:
    short, long = tmp_path / "short", tmp_path / "long"
    short.mkdir()
    _write(long, "invoice", ["invoice_id", "issued_on"], [["1", "2024-04-01"]])
    _write(long, "invoice_line", ["invoice_id", "qty_cases"], [["1", "3"]])
    assert closed(short, date(2024, 3, 31)) == closed(long, date(2024, 3, 31)) == {}
    assert set(closed(long, date(2024, 4, 1))) == {"invoice", "invoice_line"}


def test_closed_shop_receipts_follow_the_local_day_and_keep_complete_baskets(tmp_path: Path) -> None:
    short, long = tmp_path / "short", tmp_path / "long"
    first, later = ["1", "2024-03-31T23:59:00+02:00"], ["2", "2024-04-01T00:01:00+02:00"]
    header = ["shop_receipt_id", "at"]
    lines = ["shop_receipt_id", "qty"]
    _write(short, "shop_receipt", header, [first])
    _write(long, "shop_receipt", header, [first, later])
    _write(short, "shop_receipt_line", lines, [["1", "2"], ["1", "1"]])
    _write(long, "shop_receipt_line", lines, [["1", "2"], ["1", "1"], ["2", "3"]])
    cutoff = date(2024, 3, 31)
    assert closed(short, cutoff) == closed(long, cutoff)
    assert closed(long, date(2024, 3, 30)) == {}
    assert closed(long, date(2024, 4, 1)) != closed(short, cutoff)


def test_a_changed_closed_row_changes_its_table_s_hash(tmp_path: Path) -> None:
    day = date(2024, 2, 10)
    one = _run(tmp_path / "a", [["1", "2024-02-01"]])
    other = _run(tmp_path / "b", [["1", "2024-02-01"]])
    _write(other, "sales_order_line", ["sales_order_line_id", "sales_order_id", "qty_cases"], [["11", "1", "3.000"]])
    found, changed = closed(one, day), closed(other, day)
    assert [name for name in found if found[name] != changed[name]] == ["sales_order_line"]


def test_closed_documents_without_the_orders_file_skip_the_lines_parents(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", [["1", "2024-02-01"]])
    (run / "sales_order.csv").unlink()
    found = closed(run, date(2024, 2, 10))
    assert "sales_order" not in found and {"sales_order_line", "sales_order_line_discount"} <= set(found)


@pytest.fixture(scope="module")
def early(tmp_path_factory: pytest.TempPathFactory, osm_market: Market) -> tuple[Path, Path]:
    """The miniature battery's runs, built once: to the 3rd (each test prolongs a copy) and straight to the 5th."""
    built = build(tmp_path_factory.mktemp("built") / "run", BUILT, EARLY, STORIES, market=osm_market)
    straight = build(tmp_path_factory.mktemp("straight") / "run", DAY, EARLY, STORIES, market=osm_market)
    return built.run, straight.run


def _copy(run: Path, to: Path) -> Path:
    return Path(shutil.copytree(run, to / "run"))


def _order_ids(run: Path) -> list[str]:
    with (run / "sales_order.csv").open(encoding="utf-8") as source:
        return [r["sales_order_id"] for r in csv.DictReader(source)]


def test_a_prolong_is_the_straight_build_on_the_closed_documents(tmp_path: Path, early: tuple[Path, Path]) -> None:
    """T5's battery in miniature (the build tier runs it on 2024): a build to the 3rd prolonged to the 5th gives the
    closed documents of a straight build to the 5th, and only the days after the 3rd are appended."""
    day = DAY
    prolonged = _copy(early[0], tmp_path)
    assert prolong(prolonged, day, EARLY, STORIES).recovered is None
    assert closed(prolonged, day, EARLY) == closed(early[1], day, EARLY)
    assert not (prolonged / PROLONG_MARK).exists()
    assert Meta.load(prolonged).last_day_done == day and Checkpoint.load(prolonged).day == day
    with (prolonged / "sales_order.csv").open(encoding="utf-8") as source:
        days = {r["ordered_on"] for r in csv.DictReader(source)}
    assert days == {f"2023-01-0{d}" for d in range(1, 6)}
    report = json.loads((prolonged / BUILD_JSON).read_text(encoding="utf-8"))
    assert [p["until"] for p in report["prolongs"]] == ["2023-01-05"]
    with pytest.raises(ValueError, match="past"):
        prolong(prolonged, day, EARLY, STORIES)
    with pytest.raises(ValueError, match="other inputs .the master seed differ"):
        prolong(prolonged, date(2023, 1, 9), replace(EARLY, master_seed=EARLY.master_seed + 1), STORIES)


def test_a_prolong_renders_the_straight_build_s_phases_one_row_an_id(tmp_path: Path, early: tuple[Path, Path]) -> None:
    """G2 S2.6a (NH-D23): the stores the build acquires on the warm-up's first day have no potential row — every row
    is an interval under an id of its own — and a prolong across those days renders `lifecycle_phase` byte for byte
    as the straight build does."""
    prolonged = _copy(early[0], tmp_path)
    prolong(prolonged, DAY, EARLY, STORIES)
    first = EARLY.history.warm_up_from
    world = Checkpoint.load(early[1]).restore()
    gained = {
        str(c.customer_id) for c in world.customers.values() if c.since == first and c.episodes[0].phase == "potential"
    }
    assert gained  # the build's own, not forced
    assert (prolonged / "lifecycle_phase.csv").read_bytes() == (early[1] / "lifecycle_phase.csv").read_bytes()
    with (early[1] / "lifecycle_phase.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len({r["lifecycle_phase_id"] for r in rows}) == len(rows)
    assert all(r["valid_from"] <= r["valid_to"] for r in rows)
    assert {(r["phase"], r["valid_from"]) for r in rows if r["customer_id"] in gained} == {
        ("occasional", first.isoformat())
    }


def test_a_prolong_keeps_the_competitors_and_the_sightings(tmp_path: Path, early: tuple[Path, Path]) -> None:
    """G2 S2.6b (NH-D24): setup writes the competitor references once; a prolong holds them and the sightings byte for
    byte as the straight build does, none of the three empty."""
    prolonged = _copy(early[0], tmp_path)
    prolong(prolonged, DAY, EARLY, STORIES)
    for name in ("competitor.csv", "competitor_product.csv", "competitor_sighting.csv"):
        held = (prolonged / name).read_bytes()
        assert held == (early[1] / name).read_bytes() and held.count(b"\n") > 1, name


def test_the_competitor_export_moves_no_other_file(
    tmp_path: Path, early: tuple[Path, Path], osm_market: Market, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G2 S2.6b (NH-D24): rendering the references draws nothing and moves no other row — a build without it differs
    from the straight build by those two files alone, `_sim_meta` and the checkpoint included."""
    monkeypatch.setattr("hartland_sim.setup.portfolio.competitors", lambda out, root: None)
    without = hashes(build(tmp_path / "run", DAY, EARLY, STORIES, market=osm_market).run)
    straight, exported = hashes(early[1]), {"competitor.csv", "competitor_product.csv"}
    assert exported <= set(straight)
    assert {name: sha for name, sha in straight.items() if name not in exported} == without


def test_a_prolong_refuses_a_run_of_another_build_id(tmp_path: Path, early: tuple[Path, Path]) -> None:
    """⚑R221-A: the inventory, the reference files, the version and the revision are in `build_id`, not in the three
    hashes."""
    run = _copy(early[0], tmp_path)
    replace(Meta.load(run), build_id="0" * 16).save(run)
    before = hashes(run)
    with pytest.raises(ValueError, match="other inputs .the inventory, reference files, version or generator revision"):
        prolong(run, DAY, EARLY, STORIES)
    assert hashes(run) == before and not (run / PROLONG_MARK).exists()


def test_a_prolong_refuses_a_run_of_another_generator_revision(
    tmp_path: Path, early: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """⚑R221-C (re-review 1 RR1): a bump of `REVISION` alone refuses the run, by name, without touching it."""
    run = _copy(early[0], tmp_path)
    before = hashes(run)
    monkeypatch.setattr(hartland_sim, "REVISION", hartland_sim.REVISION + 1)
    with pytest.raises(ValueError, match="other inputs .the inventory, reference files, version or generator revision"):
        prolong(run, DAY, EARLY, STORIES)
    assert hashes(run) == before and not (run / PROLONG_MARK).exists()


def test_a_marker_older_than_the_meta_cuts_nothing(tmp_path: Path, early: tuple[Path, Path]) -> None:
    """RR3: a prolong that stopped after saving `_sim_meta` finished; its marker is removed, no file cut back."""
    run = _copy(early[0], tmp_path)
    builder._mark(run, BUILT)  # as the prolong below writes it
    stale = (run / PROLONG_MARK).read_text(encoding="utf-8")
    prolong(run, DAY, EARLY, STORIES)
    (run / PROLONG_MARK).write_text(stale, encoding="utf-8")
    before = hashes(run)
    with pytest.raises(ValueError, match="past"):
        prolong(run, BUILT, EARLY, STORIES)
    assert hashes(run) == before and not (run / PROLONG_MARK).exists()


def test_a_prolong_stopped_in_its_loop_runs_again_as_the_straight_build(
    tmp_path: Path, early: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2: the 4th is appended, the 5th raises; the next prolong cuts the files back and runs from the 3rd again."""
    run = _copy(early[0], tmp_path)
    ran = Loop.run

    def stopping(loop: Loop, day: date) -> None:
        if day == DAY:
            raise KeyboardInterrupt
        ran(loop, day)

    monkeypatch.setattr(Loop, "run", stopping)
    with pytest.raises(KeyboardInterrupt):
        prolong(run, DAY, EARLY, STORIES)
    assert (run / PROLONG_MARK).is_file() and "2023-01-04" in (run / "sales_order.csv").read_text(encoding="utf-8")
    monkeypatch.undo()
    assert prolong(run, DAY, EARLY, STORIES).recovered == BUILT
    assert closed(run, DAY, EARLY) == closed(early[1], DAY, EARLY)
    ids = _order_ids(run)
    assert len(ids) == len(set(ids)) == len(_order_ids(early[1]))
    assert not (run / PROLONG_MARK).exists() and Meta.load(run).last_day_done == DAY


def test_a_prolong_stopped_at_its_meta_runs_again_as_the_straight_build(
    tmp_path: Path, early: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2: the checkpoint of the 5th is saved, `_sim_meta` is not; the prolong's first day's checkpoint is kept."""
    run = _copy(early[0], tmp_path)

    def failing(meta: Meta, into: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Meta, "save", failing)
    with pytest.raises(OSError, match="disk full"):
        prolong(run, DAY, EARLY, STORIES)
    assert Checkpoint.load(run).day == DAY and Meta.load(run).last_day_done == BUILT
    monkeypatch.undo()
    assert prolong(run, DAY, EARLY, STORIES).recovered == BUILT
    assert closed(run, DAY, EARLY) == closed(early[1], DAY, EARLY)
    ids = _order_ids(run)
    assert len(ids) == len(set(ids))
    assert Checkpoint.load(run, BUILT).day == BUILT  # kept until the next prolong's end


ANNUAL_BUILT = date(2023, 12, 30)
ANNUAL_STOP = date(2024, 1, 2)


@pytest.fixture(scope="module")
def annual_runs(tmp_path_factory: pytest.TempPathFactory, opening: Setup) -> tuple[Path, Path, bytes]:
    directory = tmp_path_factory.mktemp("annual")

    def dated_setup(*args: object, **kwargs: object) -> Setup:
        state = Checkpoint.of(opening.world).restore()
        state.day = ANNUAL_BUILT - timedelta(days=1)
        standard = state.standard_list = standard_list(opening.portfolio.skus, ANNUAL_BUILT)
        state.channel_lists = {
            channel: channel_list(standard, opening.portfolio.skus, WORLD, channel, ANNUAL_BUILT)
            for channel in state.channel_lists
        }
        return replace(opening, world=state)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builder, "setup", dated_setup)
        before = build(directory / "before", ANNUAL_BUILT, WORLD, STORIES).run
        straight = build(directory / "straight", ANNUAL_STOP, WORLD, STORIES).run

    prefix = directory / "prefix"
    state = Checkpoint.load(before).restore()
    with CsvWriter(prefix) as writer:
        output = Output.of(writer, WORLD)
        loop = Loop.of(state, WORLD, STORIES, opening.portfolio.skus, output)
        month_end.plan(state, loop.closing, date(2023, 11, 30), output)
    return before, straight, (prefix / "sales_plan.csv").read_bytes()


@pytest.mark.parametrize("with_prefix", [False, True])
def test_annual_sales_plan_recovers_after_the_first_annual_batch_and_refuses_old_builds(
    tmp_path: Path, annual_runs: tuple[Path, Path, bytes], monkeypatch: pytest.MonkeyPatch, with_prefix: bool
) -> None:
    before, straight, prefix = annual_runs
    expected = (straight / "sales_plan.csv").read_bytes()
    interrupted = _copy(before, tmp_path / "interrupted")
    resumed = _copy(before, tmp_path / "resumed")
    assert not (before / "sales_plan.csv").exists()
    if with_prefix:
        for directory in (interrupted, resumed):
            (directory / "sales_plan.csv").write_bytes(prefix)
        expected = prefix + expected.split(b"\n", 1)[1]
    plan = interrupted / "sales_plan.csv"
    append = Output.append

    def stopping(output: Output, day: date, table: str, rows: Iterable[Mapping[str, Any]]) -> int:
        if table != "sales_plan":
            return append(output, day, table, rows)
        batch = list(rows)
        size = append(output, day, table, batch)
        if size and batch[0]["version"] == 0:
            raise OSError("after the first annual batch")
        return size

    with monkeypatch.context() as patch:
        patch.setattr(Output, "append", stopping)
        with pytest.raises(OSError, match="first annual batch"):
            prolong(interrupted, ANNUAL_STOP, WORLD, STORIES)
    marker = interrupted / PROLONG_MARK
    marked = marker.read_bytes()
    assert json.loads(marked)["from"] == ANNUAL_BUILT.isoformat()
    assert Meta.load(interrupted).last_day_done == ANNUAL_BUILT
    with plan.open(encoding="utf-8", newline="") as source:
        assert {r["month"] for r in csv.DictReader(source) if r["version"] == "0"} == {"2024-01-01"}
    with plan.open("ab") as out:
        out.write(b"sentinel\n")

    legacy = _copy(interrupted, tmp_path / "legacy")
    with monkeypatch.context() as patch:
        patch.setattr(hartland_sim, "REVISION", hartland_sim.REVISION - 1)
        meta(WORLD, STORIES, ANNUAL_BUILT).save(legacy)

    def inventory(tree: Path) -> dict[Path, str]:
        return {p.relative_to(tree): hashlib.sha256(p.read_bytes()).hexdigest() for p in tree.rglob("*") if p.is_file()}

    old_files = inventory(legacy)
    with pytest.raises(ValueError, match="generator revision"):
        prolong(legacy, ANNUAL_STOP, WORLD, STORIES)
    assert inventory(legacy) == old_files
    assert prolong(resumed, ANNUAL_STOP, WORLD, STORIES).recovered is None
    assert prolong(interrupted, ANNUAL_STOP, WORLD, STORIES).recovered == ANNUAL_BUILT
    assert plan.read_bytes() == (resumed / "sales_plan.csv").read_bytes() == expected
    with plan.open(encoding="utf-8", newline="") as source:
        keys = [r["sales_plan_id"] for r in csv.DictReader(source)]
    assert len(keys) == len(set(keys))
    marker.write_bytes(marked)
    with pytest.raises(ValueError, match="past"):
        prolong(interrupted, ANNUAL_STOP, WORLD, STORIES)
    assert not marker.exists() and plan.read_bytes() == expected


# ── the build tier ─────────────────────────────────────────────────────────────

DAY_100, DAY_130 = date(2024, 4, 9), date(2024, 5, 9)  # 2024's 100th and 130th days


@pytest.fixture(scope="module")
def twice(tmp_path_factory: pytest.TempPathFactory, osm_market: Market) -> tuple[Path, Path]:
    """Two builds of the same inputs to the end of January 2024."""
    runs = [tmp_path_factory.mktemp(name) / "run" for name in ("first", "second")]
    for run in runs:
        build(run, date(2024, 1, 31), WORLD, STORIES, market=osm_market)
    return runs[0], runs[1]


@pytest.mark.build
def test_two_builds_of_the_same_seed_are_byte_equal(twice: tuple[Path, Path]) -> None:
    first, second = twice
    found = hashes(first)
    assert found == hashes(second)
    assert {"sales_order.csv", "_sim_checkpoint.csv", "_sim_meta.csv", "discount_budget.csv"} <= set(found)


@pytest.mark.build
@pytest.mark.parametrize(
    ("built", "until"),
    [(DAY_100, DAY_130), (date(2024, 3, 20), date(2024, 4, 19))],  # the second pair crosses 2024-03-31's roll
    ids=["day-100-to-130", "across-2024-03-31"],
)
def test_a_prolong_is_the_straight_build_on_the_closed_documents_by_its_day(
    tmp_path: Path, osm_market: Market, story_world: Built, built: date, until: date
) -> None:
    run = tmp_path / "run"
    build(run, built, WORLD, STORIES, market=osm_market)
    prolong(run, until, WORLD, STORIES)
    prolonged, straight = closed(run, until), closed(story_world.run, until)
    assert set(prolonged) == set(straight)
    assert [name for name in straight if prolonged[name] != straight[name]] == []
    if built < date(2024, 3, 31) < until:  # the roll ran in the restored World: its list, index and budgets
        with (run / "standard_price_list.csv").open(encoding="utf-8") as source:
            assert {r["code"] for r in csv.DictReader(source)} == {"SC-2024-Q1", "SC-2024-Q2"}
        state = Checkpoint.load(run).restore()
        assert {q for _, q in state.budgets} >= {date(2024, 4, 1)}


@pytest.mark.build
def test_another_master_seed_builds_another_world(tmp_path: Path, osm_market: Market, story_world: Built) -> None:
    day = date(2024, 1, 7)
    run = tmp_path / "other"
    build(run, day, replace(WORLD, master_seed=WORLD.master_seed + 1), STORIES, market=osm_market)
    other, ours = closed(run, day), closed(story_world.run, day)
    for table in ("sales_order", "sales_order_line", "weather_daily", "customer_condition", "standard_price"):
        assert other[table] != ours[table], table
    assert Meta.load(run).build_id != story_world.meta.build_id


def test_closed_route_stops_use_route_day_and_line_cost_can_change_after_the_cut(tmp_path: Path) -> None:
    short = _run(tmp_path / "short", [["1", "2024-02-01"]])
    long = _run(tmp_path / "long", [["1", "2024-02-01"]])
    for run, later in ((short, []), (long, [["2", "2024-02-03"]])):
        _write(run, "route", ["route_id", "day"], [["1", "2024-02-02"], *later])
        _write(run, "route_stop", ["route_id", "seq"], [["1", "1"], *([["2", "1"]] if later else [])])
        _write(run, "shipment", ["shipment_id", "planned_day"], [["1", "2024-02-02"], *later])
        _write(
            run,
            "sales_order_line",
            ["sales_order_line_id", "sales_order_id", "qty_cases", "delivery_cost_case"],
            [["11", "1", "2.000", "15.00" if later else ""]],
        )
    assert closed(short, date(2024, 2, 2)) == closed(long, date(2024, 2, 2))
    assert closed(short, date(2024, 2, 3)) != closed(long, date(2024, 2, 3))
