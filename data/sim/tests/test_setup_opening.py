"""Setup step 7 and the writer (G1 S1.1 T7): the opening stock, the CSV writer, and the DONE of the stage — setup run
twice gives byte-identical files, the opening checkpoint round-trips."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from hartland_sim.config import InventoryConfig, StoriesConfig, WorldConfig
from hartland_sim.ids import row_id
from hartland_sim.io.csv_writer import CellError, CsvWriter, cell
from hartland_sim.setup.opening import STATE_TABLES, inputs, rates, state_rows, tracked, write
from hartland_sim.setup.opening import meta as opening_meta
from hartland_sim.setup.portfolio import listed
from hartland_sim.setup.rows import tables
from hartland_sim.setup.run import Setup
from hartland_sim.world import (
    CHECKPOINT_FILE,
    META_FILE,
    OPEN,
    Actor,
    Budget,
    Checkpoint,
    Customer,
    Duty,
    Episode,
    Meta,
)
from hartland_sim.world import World as WorldState

WORLD = WorldConfig.load()
STORIES = StoriesConfig.load()
INVENTORY = InventoryConfig.load()
OPENING_DAY = WORLD.history.warm_up_from - timedelta(days=1)


@pytest.fixture(scope="module")
def written(opening: Setup, tmp_path_factory: pytest.TempPathFactory) -> Path:
    run = tmp_path_factory.mktemp("build") / "opening"
    write(opening.world, opening.tables, run, WORLD, STORIES)
    return run


# ── the writer ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "kind", "text"),
    [
        (12, "bigint", "12"),
        (-(2**63), "bigint", str(-(2**63))),
        (3, "integer", "3"),
        (0.1 + 0.2, "numeric(14,2)", "0.30"),
        (999.99, "numeric(5,2)", "999.99"),
        (-0.5, "numeric(2,2)", "-0.50"),
        (10, "numeric(5,1)", "10.0"),
        (50.0870123, "numeric(9,6)", "50.087012"),
        (True, "boolean", "true"),
        (date(2024, 2, 29), "date", "2024-02-29"),
        ("06:00", "time", "06:00"),
        (time(7, 5), "time", "07:05"),
        (datetime(2024, 1, 1, 8, tzinfo=UTC), "timestamptz", "2024-01-01T08:00:00+00:00"),
        ({"b": 1, "a": "č"}, "jsonb", '{"a":"č","b":1}'),
        ("Kolín", "text", "Kolín"),
        (None, "text", None),
    ],
)
def test_a_cell_is_its_value_in_its_type_s_one_spelling(value: Any, kind: str, text: str | None) -> None:
    assert cell(value, kind) == text


@pytest.mark.parametrize(
    ("value", "kind"),
    [(True, "integer"), (1.5, "bigint"), ("1", "numeric(14,2)"), (1, "boolean"), (datetime(2024, 1, 1), "date")]
    + [(datetime(2024, 1, 1), "timestamptz"), ("6:00", "time"), ("", "text"), (3, "text")]
    + [(1e20, "numeric(5,2)"), (999.995, "numeric(5,2)"), (1, "numeric(2,2)"), (10**6, "numeric(7,1)")]
    + [(math.nan, "numeric(14,2)"), (math.inf, "numeric(7,1)"), (-math.inf, "numeric(7,1)")]
    + [({"x": math.nan}, "jsonb"), ({"x": date(2024, 1, 1)}, "jsonb")],
)
def test_a_value_its_type_cannot_hold_is_refused(value: Any, kind: str) -> None:
    with pytest.raises(CellError):
        cell(value, kind)


def test_the_writer_appends_under_one_header_and_refuses_a_null_in_a_not_null_column(tmp_path: Path) -> None:
    row = {"day": date(2024, 1, 1), "year": 2024, "quarter": 1, "month": 1, "week": 1, "iso_year": 2024}
    row |= {"weekday": 1, "weekday_cs": "pondělí", "is_working_day": False, "holiday_cs": "Nový rok", "season": "zima"}
    with CsvWriter(tmp_path) as writer:
        writer.append("calendar", [row])
    with CsvWriter(tmp_path) as writer:
        writer.append("calendar", [row | {"day": date(2024, 1, 2), "holiday_cs": None}])
    lines = (tmp_path / "calendar.csv").read_text(encoding="utf-8").splitlines()
    assert lines == [
        "day,year,quarter,month,week,iso_year,weekday,weekday_cs,is_working_day,holiday_cs,season",
        "2024-01-01,2024,1,1,1,2024,1,pondělí,false,Nový rok,zima",
        "2024-01-02,2024,1,1,1,2024,1,pondělí,false,,zima",
    ]
    with CsvWriter(tmp_path) as writer, pytest.raises(CellError, match=r"calendar\.season: NULL"):
        writer.append("calendar", [row | {"season": None}])
    with CsvWriter(tmp_path) as writer, pytest.raises(KeyError, match="not in the inventory"):
        writer.write_all({"no_such_table": []})


def test_the_writer_appends_only_under_the_inventory_s_header(tmp_path: Path) -> None:
    """review-221 R1: a run written under an older inventory is refused, not extended."""
    path = tmp_path / "calendar.csv"
    path.write_text("day,year,quarter\n2024-01-01,2024,1\n", encoding="utf-8")
    before = path.read_bytes()
    row = {"day": date(2024, 1, 2), "year": 2024, "quarter": 1, "month": 1, "week": 1, "iso_year": 2024}
    with CsvWriter(tmp_path) as writer, pytest.raises(ValueError, match="header is not the inventory's calendar"):
        writer.append("calendar", [row])
    assert path.read_bytes() == before


def test_write_all_goes_in_load_order(opening: Setup, tmp_path: Path) -> None:
    with CsvWriter(tmp_path) as writer:
        names = writer.write_all(opening.tables)
    orders = [INVENTORY.table(name).load_order for name in names]
    assert orders == sorted(orders) and set(names) == set(opening.tables)


def test_setup_writers_have_opening_rows(opening: Setup) -> None:
    pending = {"supplier", "menu_item", "gl_account"}
    empty = {table.name for table in INVENTORY.tables if "setup" in table.writer and not opening.rows(table.name)}
    assert empty == pending


# ── the opening ──────────────────────────────────────────────────────────────


def test_the_opening_stock_sits_at_each_policy_s_midpoint(opening: Setup) -> None:
    first = WORLD.history.warm_up_from
    rate = rates(WORLD, opening.portfolio, opening.customers, opening.geography, first)
    rows = opening.tables["stock_day"]
    live = [sku for sku in opening.portfolio.skus if sku.launched_on <= first <= sku.last_day]
    assert len(rows) == 2 * len(live)
    for item in rows:
        key = (item["sku_id"], item["dc_site_id"])
        low, high = opening.covers[key]
        assert item["day"] == OPENING_DAY
        assert item["on_hand_cases"] == math.ceil(rate[key] * (low + high) / 2) > 0
        assert item["days_cover"] == item["on_hand_cases"] / rate[key] >= (low + high) / 2  # the measure
        assert (item["reserved_cases"], item["in_transit_cases"], item["below_min"], item["above_max"]) == (
            0,
            0,
            False,
            False,
        )
        assert opening.world.stock[key].on_hand == item["on_hand_cases"]
    world = opening.world
    assert not (world.open_orders or world.open_shipments or world.open_invoices or world.loans or world.agreements)
    # the promotions are the committed calendar's, not open documents (S1.2 T4)


def test_every_setup_table_is_written_with_the_inventory_s_header(opening: Setup, written: Path) -> None:
    every = {**opening.tables, **opening.state}
    for name, rows in every.items():
        with (written / f"{name}.csv").open(encoding="utf-8", newline="") as source:
            reader = csv.reader(source)
            assert next(reader) == [column.name for column in INVENTORY.table(name).columns]
            assert sum(1 for _ in reader) == len(rows), name
    assert {path.stem for path in written.glob("*.csv")} == set(every) | {"_sim_meta", "_sim_checkpoint"}


def _rates_of(opening: Setup, keep: Callable[[Customer], bool]) -> dict[tuple[int, int], float]:
    made = replace(opening.customers, customers=[c for c in opening.customers.customers if keep(c)])
    return rates(WORLD, opening.portfolio, made, opening.geography, WORLD.history.warm_up_from)


def test_a_station_shop_s_rate_reads_small_retail_s_listing(opening: Setup) -> None:
    """As `channel_listing` does: the Professional packs, which small retail does not list, get no rate from the
    station shops."""
    full = _rates_of(opening, lambda c: True)
    without = _rates_of(opening, lambda c: c.sub_channel != "special_retail")
    small_retail = WORLD.channels.listings["small_retail"]
    skus = {sku.sku_id: sku for sku in opening.portfolio.skus}
    unlisted = [key for key in full if not listed(small_retail, skus[key[0]])]
    assert unlisted and all(full[key] == pytest.approx(without.get(key, 0.0)) for key in unlisted)
    assert any(full[key] > without.get(key, 0.0) * 1.001 for key in full if key not in unlisted)


def test_the_web_and_the_own_shops_add_nothing_to_the_opening_rate(opening: Setup) -> None:
    assert {"web", "own_shops"}.isdisjoint(WORLD.pricing.budgets.opening_quarter_gross)
    assert _rates_of(opening, lambda c: c.channel not in ("web", "own_shops")) == _rates_of(opening, lambda c: True)


# ── the state tables (⚑R201-A) ───────────────────────────────────────────────


def test_setup_makes_no_state_rows_the_world_renders_them(opening: Setup) -> None:
    assert not set(opening.tables) & set(STATE_TABLES)
    world = opening.world
    assert [len(opening.state[name]) for name in STATE_TABLES] == [
        len(world.actors),
        len(world.duties),
        len(world.customers),
        sum(len(c.episodes) for c in world.customers.values() if c.channel == "small_retail"),
        len(world.budgets),
        len(world.tourplans),
        len(world.assets),
        0,  # no display is lent before the warm-up's first month-end (G2 S2.3)
        0,  # nor a pilot assigned, nor decided, outside a pilot-mode build (G2 S2.6)
        0,
        0,  # no stockout or purchase orders before any days have run
        0,
        0,
    ]


def test_the_state_tables_render_from_the_checkpoint_alone(opening: Setup, written: Path) -> None:
    """A prolong has only the checkpoint: the `World` it restores renders the same rows, in the same order."""
    assert state_rows(Checkpoint.load(written).restore(), WORLD) == opening.state


def test_a_change_in_the_world_renders_into_the_state_rows() -> None:
    joined, churned = date(2023, 3, 1), date(2024, 5, 31)
    world = WorldState(date(2024, 5, 31))
    world.actors[5] = Actor(5, "novak01", "Jan", "Novák", "rep", "OU-TP-SJC", date(2019, 3, 1), manager_id=4)
    world.duties.append(Duty(5, "rep_area", "SJC-06", date(2019, 3, 1)))
    world.customers[11] = Customer(
        11, "MO-000001", "Potraviny U Lípy", "small_retail", None, "active", joined, None, "CZ0201", "SJC-06",
        "node/1", None, [Episode("potential", date(2023, 1, 1), "Neodebírá"), Episode("occasional", joined, "První")],
    )  # fmt: skip
    world.budgets[5, date(2024, 4, 1)] = Budget(25_000.0)
    before = state_rows(world, WORLD)
    customer = world.customers[11]
    customer.status, customer.until = "lost", churned
    customer.episodes.append(Episode("lost", churned + timedelta(days=1), "Odešel ke konkurenci"))
    world.actors[5].left_on = date(2024, 5, 31)
    world.duties[0].valid_to = date(2024, 5, 31)
    world.budgets[5, date(2024, 4, 1)].used_amount = 1_234.5
    after = state_rows(world, WORLD)
    assert [(c["status"], c["until"]) for c in before["customer"]] == [("active", None)]
    assert [(c["status"], c["until"]) for c in after["customer"]] == [("lost", churned)]
    assert [(e["phase"], e["valid_to"]) for e in after["lifecycle_phase"]] == [
        ("potential", joined - timedelta(days=1)),
        ("occasional", churned),
        ("lost", OPEN),
    ]
    assert after["lifecycle_phase"][:1] == before["lifecycle_phase"][:1]
    assert [e["left_on"] for e in after["employee"]] == [date(2024, 5, 31)]
    assert [(a["valid_to"], a["area_id"]) for a in after["assignment"]] == [
        (date(2024, 5, 31), row_id("area", code="SJC-06"))
    ]
    assert [(b["budget_amount"], b["used_amount"]) for b in after["discount_budget"]] == [(25_000.0, 1_234.5)]


def test_write_refuses_state_rows_from_setup(opening: Setup, tmp_path: Path) -> None:
    rows = tables()
    rows["customer"] = opening.state["customer"][:1]
    with pytest.raises(ValueError, match="rendered from the World"):
        write(opening.world, rows, tmp_path / "run", WORLD, STORIES)
    assert not (tmp_path / "run").exists()


def test_the_build_s_inputs_are_the_files_git_tracks(repo_root: Path) -> None:
    listed = subprocess.run(
        ["git", "ls-files", "data/reference"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout.split()
    folder = repo_root / "data" / "reference"
    reference = [path.relative_to(repo_root).as_posix() for path in inputs() if path.is_relative_to(folder)]
    assert reference == sorted(listed, key=PurePosixPath)  # in path order, as `tracked` sorts
    assert inputs()[:2] == [repo_root / "data" / "world.yaml", repo_root / "data" / "inventory.yaml"]


def test_outside_a_checkout_the_inputs_skip_dotfiles_and_caches(tmp_path: Path) -> None:
    for name in ("area.csv", ".DS_Store", "schemas/area.schema.json", "__pycache__/x.pyc", ".hidden/y.csv"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert tracked(tmp_path) == [tmp_path / "area.csv", tmp_path / "schemas" / "area.schema.json"]


def test_the_meta_names_the_inputs(written: Path) -> None:
    meta = Meta.load(written)
    assert meta.master_seed == WORLD.master_seed
    assert meta.stories_sha256 == STORIES.sha256
    assert meta.world_sha256 == hashlib.sha256((Path(__file__).parents[2] / "world.yaml").read_bytes()).hexdigest()
    assert meta.last_day_done == OPENING_DAY
    assert len(meta.build_id) == 16


def test_the_generator_s_revision_is_in_the_build_id_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    """⚑R221-C (re-review 1 RR1): a change to what a build writes bumps `REVISION`, and a run of the old is not this."""
    import hartland_sim

    held = opening_meta(WORLD, STORIES, OPENING_DAY)
    monkeypatch.setattr(hartland_sim, "REVISION", hartland_sim.REVISION + 1)
    bumped = opening_meta(WORLD, STORIES, OPENING_DAY)
    assert bumped.build_id != held.build_id
    assert replace(bumped, build_id=held.build_id) == held
    assert hartland_sim.__version__ == "0.11.0"


def test_the_opening_checkpoint_round_trips(opening: Setup, written: Path) -> None:
    checkpoint = Checkpoint.load(written)
    assert checkpoint.day == OPENING_DAY
    assert checkpoint.restore() == opening.world


def test_a_run_folder_is_written_once(opening: Setup, written: Path) -> None:
    with pytest.raises(FileExistsError):
        write(opening.world, opening.tables, written, WORLD, STORIES)


def _hashes(run: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(run.iterdir())}


def test_setup_run_twice_writes_byte_identical_files(written: Path, tmp_path: Path) -> None:
    """The stage's DONE: a fresh process, another hash seed, the OSM market rebuilt — the same bytes, file by file."""
    again = tmp_path / "again"
    code = (
        "import sys; from pathlib import Path; from hartland_sim.config import StoriesConfig, WorldConfig; "
        "from hartland_sim.setup.opening import write; from hartland_sim.setup.run import run; "
        "s = run(); write(s.world, s.tables, Path(sys.argv[1]), WorldConfig.load(), StoriesConfig.load())"
    )
    subprocess.run([sys.executable, "-c", code, str(again)], env=os.environ | {"PYTHONHASHSEED": "12345"}, check=True)
    assert _hashes(again) == _hashes(written)
    assert {CHECKPOINT_FILE, META_FILE} <= set(_hashes(written))
