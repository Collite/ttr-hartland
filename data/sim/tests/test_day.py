"""The day loop (G1 S1.4 T2, `05` §3): a day runs its steps in order — the stubs called, returning nothing — then the
period ends on the last calendar day of each (a quarter's: the list roll, the month-end, the budgets; 31 December the
year-end after them), and `last_day_done` moves; the warm-up switch writes nothing before 2024-01-01. The `World`s here
are the opening's moved to the days a case needs, so each case runs a few days, not the warm-up."""

from __future__ import annotations

import csv
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from hartland_sim.config import Capacity, StoriesConfig, WarehouseRate, WorldConfig
from hartland_sim.ids import row_id
from hartland_sim.io.csv_writer import CsvWriter
from hartland_sim.io.delivery_costs import DeliveryCosts
from hartland_sim.loop import carrier, dispatch, payables, warehouse
from hartland_sim.loop import day as day_loop
from hartland_sim.loop.day import STEPS, Loop
from hartland_sim.loop.events import EventDraw, EventPolicy, PlayedRoute
from hartland_sim.loop.finance import Patch
from hartland_sim.loop.pricing import channel_list, standard_list
from hartland_sim.loop.routes import (
    DeliveryPoint,
    DeliveryState,
    DeliveryTerms,
    Fleet,
    PickedCargo,
    RoadRoute,
    Shipment,
    render_route,
)
from hartland_sim.loop.supply import PickLine, PickOrder, movement, pick_day
from hartland_sim.loop.vrp import PlannedStop, RoutePlan, Vehicle
from hartland_sim.loop.warehouse import WarehousePicks
from hartland_sim.loop.warmup import Output
from hartland_sim.setup.rows import Row
from hartland_sim.setup.run import Setup
from hartland_sim.world import BillingLine, Checkpoint, Duty, Purchase, PurchaseLine, Stock, World

WORLD = WorldConfig.load()
STORIES = StoriesConfig.load()
STUBS = ("field", "delivery", "finance", "shops", "documents")


def _at(opening: Setup, day: date) -> World:
    """The opening `World` moved to `day` (the day before the case's first), its lists those of `day + 1`'s month."""
    world = Checkpoint.of(opening.world).restore()
    world.day = day
    skus = opening.portfolio.skus
    following = day + timedelta(days=1)
    world.standard_list = standard_list(skus, following)
    world.channel_lists = {c: channel_list(world.standard_list, skus, WORLD, c, following) for c in world.channel_lists}
    return world


def _loop(opening: Setup, world: World, run: Path, first_day: date = date(2023, 1, 1)) -> tuple[Loop, CsvWriter]:
    writer = CsvWriter(run)
    return Loop.of(world, WORLD, STORIES, opening.portfolio.skus, Output(writer, first_day)), writer


def _rows(run: Path, table: str) -> list[dict[str, str]]:
    path = run / f"{table}.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def test_a_day_runs_its_steps_in_order_and_the_stubs_return_nothing(
    opening: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, Any]] = []
    for name in STEPS:
        original = getattr(Loop, name)

        def spy(self: Loop, day: date, _name: str = name, _original: Any = original) -> Any:
            result = _original(self, day)
            calls.append((_name, result))
            return result

        monkeypatch.setattr(Loop, name, spy)
    loop, writer = _loop(opening, _at(opening, date(2023, 1, 9)), tmp_path)
    with writer:
        loop.run(date(2023, 1, 10))
    assert [name for name, _ in calls] == list(STEPS)
    assert STEPS.index("acquisition") < STEPS.index("demand") < STEPS.index("orders") < STEPS.index("checkpoint")
    assert all(result is None for name, result in calls if name in STUBS)
    assert (loop.world.day, loop.last_day_done) == (date(2023, 1, 10), date(2023, 1, 10))
    assert loop.report.quarters["2023-Q1"]["orders"] == len(_rows(tmp_path, "sales_order")) > 100
    assert all(float(row["on_hand_cases"]) >= 0 for row in _rows(tmp_path, "stock_day"))
    order_line_ids = {row["sales_order_line_id"] for row in _rows(tmp_path, "sales_order_line")}
    picks = [row for row in _rows(tmp_path, "stock_movement") if row["kind"] == "pick"]
    assert picks and all(row["ref_id"] in order_line_ids for row in picks)
    with pytest.raises(ValueError, match="next day"):
        loop.run(date(2023, 1, 12))


@pytest.mark.parametrize(
    ("day", "hooks"),
    [
        (date(2024, 3, 30), []),
        (date(2024, 1, 31), ["month_end"]),
        (date(2024, 2, 29), ["month_end"]),
        (date(2024, 3, 31), ["roll_lists", "month_end", "roll_budgets"]),
        (date(2024, 12, 31), ["roll_lists", "month_end", "roll_budgets", "year_end"]),
    ],
)
def test_the_period_ends_of_a_day_in_their_order(opening: Setup, tmp_path: Path, day: date, hooks: list[str]) -> None:
    loop, writer = _loop(opening, _at(opening, date(2023, 1, 9)), tmp_path)
    with writer:
        assert [name for name, _ in loop.ends(day)] == hooks


def test_a_quarter_s_last_day_rolls_the_list_then_the_month_then_the_budgets(opening: Setup, tmp_path: Path) -> None:
    loop, writer = _loop(opening, _at(opening, date(2023, 3, 29)), tmp_path)
    world = loop.world
    with writer:
        loop.until(date(2023, 4, 2))
    assert world.standard_list is not None and world.standard_list.code == "SC-2023-Q2"
    assert {listed.valid_from for listed in world.channel_lists.values()} == {date(2023, 4, 1)}
    assert {first for _, first in world.budgets} >= {date(2023, 4, 1)}
    budgets = [b.budget_amount for (_, first), b in world.budgets.items() if first == date(2023, 4, 1)]
    assert len(budgets) >= WORLD.salesforce.reps and sum(budgets) > 0
    days = {r["ordered_on"] for r in _rows(tmp_path, "sales_order")}
    assert days == {"2023-03-30", "2023-03-31", "2023-04-01", "2023-04-02"}  # April's orders at April's lists
    assert {r["valid_from"] for r in _rows(tmp_path, "standard_price_list")} == {"2023-04-01"}
    assert loop.last_day_done == date(2023, 4, 2)


def test_the_warm_up_switch_writes_from_2024_and_the_last_warm_up_day_is_kept(opening: Setup, tmp_path: Path) -> None:
    first = WORLD.history.first_day
    world = _at(opening, date(2023, 12, 29))
    loop, writer = _loop(opening, world, tmp_path, first)
    with writer:
        loop.until(date(2024, 1, 2))
    assert {r["ordered_on"] for r in _rows(tmp_path, "sales_order")} == {"2024-01-01", "2024-01-02"}
    assert {r["day"] for r in _rows(tmp_path, "weather_daily")} == {"2024-01-01", "2024-01-02"}
    assert {r["code"] for r in _rows(tmp_path, "standard_price_list")} == {"SC-2024-Q1"}
    assert {r["valid_from"] for r in _rows(tmp_path, "channel_price_list")} == {"2024-01-01"}
    assert {r["month"] for r in _rows(tmp_path, "customer_condition")} == {"2024-01-01"}
    assert min(r["month"] for r in _rows(tmp_path, "sales_plan")) == "2024-01-01"
    assert all(r["valid_from"] >= "2024-01-01" for r in _rows(tmp_path, "price_agreement"))
    prompted = _rows(tmp_path, "rep_prompt")  # G2 S2.2: none before the data (1 January is a holiday: no plan)
    assert prompted and {r["generated_on"] for r in prompted} == {"2024-01-02"}
    visits = {r["visit_id"] for r in _rows(tmp_path, "visit")}
    assert all(r["visit_id"] in visits for r in prompted if r["visit_id"])
    assert loop.warm_up_end is not None and loop.warm_up_end.day == date(2023, 12, 31)
    kept = loop.warm_up_end.restore()
    assert kept.day == date(2023, 12, 31) and kept.standard_list is not None
    assert kept.standard_list.code == "SC-2024-Q1"


def test_the_module_names_every_step_as_a_method() -> None:
    assert all(callable(getattr(Loop, name, None)) for name in STEPS)
    assert day_loop.quarter(date(2024, 12, 31)) == "2024-Q4"


def test_annual_sales_plan_issues_each_year_only_at_its_december_close(opening: Setup, tmp_path: Path) -> None:
    first = date(2024, 1, 1)
    year_end = date(2023, 12, 31)
    loop, writer = _loop(opening, _at(opening, date(2023, 12, 29)), tmp_path, first)

    def annual() -> set[str]:
        return {r["month"] for r in _rows(tmp_path, "sales_plan") if r["version"] == "0"}

    with writer:
        loop.until(date(2023, 12, 30))
    assert annual() == set()
    with writer:
        loop.until(year_end)
    plan = tmp_path / "sales_plan.csv"
    months = {f"2024-{month:02d}-01" for month in range(1, 13)}
    assert annual() == months and loop.last_day_done == year_end
    before = plan.read_bytes()

    january_end = date(2024, 1, 31)
    with writer:
        for _, hook in loop.ends(january_end):
            hook(january_end)
    assert annual() == months and plan.read_bytes().startswith(before)

    next_loop, next_writer = _loop(opening, _at(opening, date(2024, 12, 30)), tmp_path, first)
    with next_writer:
        next_loop.until(date(2024, 12, 31))
    assert annual() == months | {f"2025-{month:02d}-01" for month in range(1, 13)}
    assert plan.read_bytes().startswith(before)


def test_annual_sales_plan_applies_warmup_to_the_target_month(opening: Setup, tmp_path: Path) -> None:
    first = date(2024, 7, 15)
    loop, writer = _loop(opening, _at(opening, date(2023, 12, 30)), tmp_path, first)
    with writer:
        loop.until(date(2023, 12, 31))
    months = {r["month"] for r in _rows(tmp_path, "sales_plan") if r["version"] == "0"}
    assert months == {f"2024-{month:02d}-01" for month in range(8, 13)}


def test_a_rep_area_duty_added_mid_run_is_a_move_day(opening: Setup, tmp_path: Path) -> None:
    """review-231 R6: `Loop.moves` is built again whenever `duties` is another list or another length, as
    `World.duty`'s index is — a duty the month-end's turnover adds later re-cuts the tourplans on its first day."""
    world = Checkpoint.of(opening.world).restore()
    loop, writer = _loop(opening, world, tmp_path)
    with writer:
        before = loop.moves
        held = next(d for d in world.duties if d.kind == "rep_area")
        day = date(2024, 5, 6)
        world.duties.append(Duty(held.employee_id, "rep_area", held.target, day))
        assert day not in before and loop.moves == before | {day}
        world.duties = [d for d in world.duties if d.valid_from != day]  # another list
        assert loop.moves == before


def test_delivery_captures_picks_before_monthly_billing_clears_the_prefix(opening: Setup, tmp_path: Path) -> None:
    day = date(2024, 1, 31)
    rated, unrated, sku = 11, 22, 71
    loop, writer = _loop(opening, _at(opening, day - timedelta(days=1)), tmp_path)
    loop.config = replace(WORLD, delivery=replace(WORLD.delivery, warehouse_rates={"DC-TEST": WarehouseRate(100, 1.5)}))
    state = DeliveryState(warehouse_cases={rated: 750})
    loop.world.delivery = state
    depot = (50.0, 15.0)
    loop.delivery_terms = DeliveryTerms(
        points={dc: DeliveryPoint(dc, dc, depot, (None, None), 2) for dc in (rated, unrated)},
        depots={rated: depot, unrated: depot},
        weights={sku: 5},
        fleet=Fleet({}),
        capacities={dc: Capacity(2, 900) for dc in (rated, unrated)},
        dc_codes={rated: "DC-TEST", unrated: "DC-UNRATED"},
    )
    loop.delivery_events = EventPolicy(loop.config.delivery, None, 1, 0, 0, False)
    with writer, DeliveryCosts() as costs:
        loop.delivery_costs = costs
        loop.weather(day)
        loop.today.delivery_orders = {
            line: {
                "status": status,
                "sales_order_id": line,
                "order_no": f"OBJ-{line}",
                "delivery_point_id": dc,
                "dc_site_id": dc,
                "ordered_on": day,
            }
            for line, status, dc in ((-42, "released", rated), (7, "held", rated), (9, "released", unrated))
        }
        loop.today.picked_movements = [
            movement(day, sku, rated, "pick", -1.250, "sales_order_line", -42),
            movement(day, sku, rated, "pick", -3, "sales_order_line", 7),
            movement(day, sku, rated, "pick", -2, "sales_order_line", 8, exported_order=False),
            movement(day, sku, unrated, "pick", -0.750, "sales_order_line", 9),
        ]
        loop.delivery(day)
        assert costs.db is None  # The fixture has no payable routes or output patches.

    capture = loop.today.warehouse_picks
    assert capture is not None
    assert capture.missing_prefix == (date(2024, 1, 1), date(2024, 1, 30))
    assert capture.unobserved_prefix == ((rated, 750), (unrated, 0))
    assert capture.billed_cases == ((rated, 1250), (unrated, 750))
    assert {(f.line_id, f.dc_site_id, f.milli_cases) for f in capture.fragments} == {
        (-42, rated, 1250),
        (9, unrated, 750),
    }
    assert {(i.kind, i.line_id, i.milli_cases) for i in capture.issues} == {
        ("held_without_shipment", 7, 3000),
        ("opening_pick", None, 2000),
    }
    assert {(row["dc_site_id"], row["cases"]) for row in _rows(tmp_path, "shipment")} == {
        (str(rated), "1.250"),
        (str(unrated), "0.750"),
    }
    (invoice,) = _rows(tmp_path, "dc_invoice")
    assert invoice["dc_invoice_id"] == str(row_id("dc_invoice", dc=rated, month=date(2024, 1, 1)))
    assert (invoice["dc_site_id"], invoice["month"], invoice["cases_handled"], invoice["amount"]) == (
        str(rated),
        "2024-01-01",
        "2.000",
        "103.00",
    )
    assert state.warehouse_cases == {}


def test_restored_zero_warehouse_prefix_is_distinct_from_observed_empty_days(opening: Setup, tmp_path: Path) -> None:
    first = date(2024, 2, 1)
    tail = date(2024, 2, 2)
    next_month = date(2024, 3, 1)
    dc, sku, line = 11, 71, -42
    depot = (50.0, 15.0)
    config = replace(WORLD, delivery=replace(WORLD.delivery, warehouse_rates={"DC-TEST": WarehouseRate(100, 1.5)}))
    terms = DeliveryTerms(
        points={dc: DeliveryPoint(dc, dc, depot, (None, None), 2)},
        depots={dc: depot},
        weights={sku: 5},
        fleet=Fleet({}),
        capacities={dc: Capacity(2, 900)},
        dc_codes={dc: "DC-TEST"},
    )

    def open_loop(world: World, path: Path, costs: DeliveryCosts) -> tuple[Loop, CsvWriter]:
        loop, writer = _loop(opening, world, path)
        loop.config = config
        loop.delivery_terms = terms
        loop.delivery_costs = costs
        loop.delivery_events = EventPolicy(config.delivery, None, 1, 0, 0, False)
        return loop, writer

    def observe(loop: Loop, day: date, status: str | None = None) -> WarehousePicks:
        assert day == loop.world.day + timedelta(days=1)
        loop.weather(day)
        if status is not None:
            loop.today.delivery_orders = {
                line: {
                    "status": status,
                    "sales_order_id": line,
                    "order_no": f"OBJ-{day:%Y%m%d}",
                    "delivery_point_id": dc,
                    "dc_site_id": dc,
                    "ordered_on": day,
                }
            }
            cases = 3 if status == "held" else 2
            picked = pick_day(loop.world, day, (PickOrder(dc, dc, True, (PickLine(line, sku, cases),)),))
            loop.today.picked_movements = picked.movements
        loop.delivery(day)
        observed = loop.today.warehouse_picks
        assert observed is not None
        loop.checkpoint(day)
        return observed

    controls = []
    for mode in ("restored_hold", "restored_empty", "continuous_empty"):
        run = tmp_path / mode
        world = _at(opening, first - timedelta(days=1))
        world.stock[(sku, dc)] = Stock(10)
        world.delivery = DeliveryState()
        with DeliveryCosts() as costs:
            loop, writer = open_loop(world, run, costs)
            with writer:
                prefix = observe(loop, first, "held" if mode == "restored_hold" else None)
            assert prefix.billed_cases == ()
            assert world.delivery.warehouse_cases == {}
            if mode == "restored_hold":
                assert [(issue.kind, issue.milli_cases) for issue in prefix.issues] == [("held_without_shipment", 3000)]
                assert world.stock[(sku, dc)].on_hand == 7
            else:
                assert prefix.issues == () and world.stock[(sku, dc)].on_hand == 10
            if mode != "continuous_empty":
                if mode == "restored_empty":
                    world.delivery.warehouse_cases[dc] = 0  # Also exercise a present zero counter.
                checkpoint = Checkpoint.of(world)
                loop, writer = open_loop(checkpoint.restore(), run, costs)
            observed = []
            with writer:
                day = tail
                while day < next_month:
                    capture = observe(loop, day, "released" if day == tail else None)
                    observed.append(capture)
                    day += timedelta(days=1)
                rollover = observe(loop, next_month)
            assert costs.db is None

        (invoice,) = _rows(run, "dc_invoice")
        (fragment,) = observed[0].fragments
        assert fragment.milli_cases == 2000 and observed[0].issues == ()
        assert (invoice["month"], invoice["cases_handled"], invoice["amount"]) == ("2024-02-01", "2.000", "103.00")
        if mode == "continuous_empty":
            assert all(picks.unobserved_prefix == () and picks.missing_prefix is None for picks in observed)
        else:
            assert all(picks.unobserved_prefix == ((dc, 0),) for picks in observed)
            assert all(picks.missing_prefix == (first, first) for picks in observed)
        assert prefix.missing_prefix is None
        assert rollover.missing_prefix is None and rollover.unobserved_prefix == ()
        controls.append((observed[0].fragments, invoice))
    assert controls[0] == controls[1] == controls[2]


class _CarrierCosts(DeliveryCosts):
    """Record the existing patch calls without opening the delivery spool."""

    def __init__(self) -> None:
        super().__init__()
        self.recorded: list[Patch] = []

    def __enter__(self) -> _CarrierCosts:
        return self

    def add(self, totals: Mapping[int, int]) -> None:
        pass

    def outcome(self, table: str, ident: int, values: Mapping[str, Any]) -> None:
        self.recorded.append((table, ident, dict(values)))


def _carrier_loop(opening: Setup, world: World, run: Path, costs: DeliveryCosts) -> tuple[Loop, CsvWriter]:
    world.delivery = world.delivery if world.delivery is not None else DeliveryState()
    world.carrier_suppliers = {15: 20, 16: 21, 17: 22}
    loop, writer = _loop(opening, world, run)
    loop.delivery_terms = DeliveryTerms({}, {}, {}, Fleet({}), {}, dc_codes={11: "DC-TEST"})
    loop.delivery_costs = costs
    loop.delivery_events = EventPolicy(WORLD.delivery, None, 1, 0, 0, False)
    return loop, writer


def _test_road_route(
    day: date, vehicle: Vehicle, lines: tuple[tuple[int, float], ...], *, first_shipment: int = 1
) -> RoadRoute:
    depot = (50.0, 15.0)
    shipments = {
        index: Shipment(
            index,
            index + 100,
            DeliveryPoint(index, 11, depot, (None, None), 2),
            day,
            cases,
            cases * 2,
            (PickedCargo(ident, cases, 2),),
        )
        for index, (ident, cases) in enumerate(lines, start=first_shipment)
    }
    plan = RoutePlan(vehicle.vehicle_id, tuple(PlannedStop(i, 300 + 2 * i, False) for i in shipments), 0)
    return RoadRoute(render_route(day, 11, plan, vehicle, shipments), vehicle, depot, tuple(shipments.values()))


def _carrier_playback(day: date, entries: tuple[tuple[int, int, int, int], ...]) -> dispatch.DayPlayback:
    """Settle a small signed-key fixture while leaving the real day loop and A/P code in place."""
    playback = dispatch.DayPlayback()
    for route_id, carrier_id, cents, line_id in entries:
        vehicle = Vehicle(abs(route_id), Capacity(120, 900), carrier_id=carrier_id)
        route = _test_road_route(day, vehicle, ())
        route.rows.route["route_id"] = route_id
        playback.played.append(PlayedRoute(route, (), 0))
        playback.payable[route_id] = (carrier_id, cents)
        playback.route_charges[route_id] = dispatch.PlayedRouteCharge(
            day, carrier_id, cents, ((line_id, 1000),), ((line_id, cents),) if cents else ()
        )
    return playback


def _carrier_day(loop: Loop, day: date, monkeypatch: pytest.MonkeyPatch, playback: dispatch.DayPlayback) -> None:
    monkeypatch.setattr(dispatch, "play_day", lambda *_: playback)
    loop.weather(day)
    loop.delivery(day)
    loop.finance(day)


def _carrier_membership(loop: Loop) -> carrier.CarrierMembership:
    result = loop.today.carrier_membership
    assert result is not None, "carrier membership observation is missing"
    return result


def test_carrier_observation_leaves_no_ap_file_on_an_invoice_free_day(opening: Setup, tmp_path: Path) -> None:
    day = date(2024, 1, 2)
    world = _at(opening, day - timedelta(days=1))
    with _CarrierCosts() as costs:
        loop, writer = _carrier_loop(opening, world, tmp_path, costs)
        with writer:
            loop.weather(day)
            loop.finance(day)
        assert not _carrier_membership(loop).closed
    assert not (tmp_path / "ap_invoice.csv").exists()


def test_carrier_membership_matches_open_charges_sunday_close_and_payment(
    opening: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, close, payment = date(2024, 3, 1), date(2024, 3, 31), date(2024, 4, 30)
    world = _at(opening, first - timedelta(days=1))
    factory = row_id("legal_entity", code="HKO")
    world.factory_suppliers[factory] = 10
    world.purchase_orders[101] = Purchase("PO-101", "HKO", 1, first, close, (PurchaseLine(1, "SKU", 1, 100),), True)
    with _CarrierCosts() as costs:
        loop, writer = _carrier_loop(opening, world, tmp_path, costs)
        loop.sku_vats[1] = 1200
        with writer:
            played = _carrier_playback(first, ((9, 15, 1, 3), (-8, 15, 1, 4), (7, 15, 1, 5), (10, 16, 0, 6)))
            _carrier_day(loop, first, monkeypatch, played)
            observed = _carrier_membership(loop)
            assert observed.complete and not observed.closed
            assert [(b.carrier_id, b.expected_halere, b.observed_halere) for b in observed.batches] == [
                (15, 3, 3),
                (16, 0, 0),
            ]
            assert world.carrier_accruals == {15: 3, 16: 0}
            loop.checkpoint(first)
            day = first + timedelta(days=1)
            while day < close:
                _carrier_day(loop, day, monkeypatch, _carrier_playback(day, ()))
                loop.checkpoint(day)
                day += timedelta(days=1)
            monkeypatch.setattr(dispatch, "play_day", lambda *_: _carrier_playback(close, ()))
            loop.weather(close)
            loop.delivery(close)
            loop.today.receipts["goods_receipt"] = [
                {"goods_receipt_id": 101, "purchase_order_id": 101, "inbound_transport_id": 1}
            ]
            loop.today.receipts["goods_receipt_line"] = [{"goods_receipt_id": 101, "sku_id": 1, "qty_cases": 1}]
            loop.today.receipts["inbound_transport"] = [{"inbound_transport_id": 1, "cost": 30.01}]
            loop.today.freight_cases[1] = 1
            loop.finance(close)
            result = _carrier_membership(loop)
            assert result.complete and result.closed
            assert [tuple(ident for ident, _ in batch.members) for batch in result.batches] == [(-8, 7, 9), (10,)]
            assert [batch.verified_invoice_id for batch in result.batches] == [
                row_id("ap_invoice", supplier=supplier, ref_kind="route_batch", ref_id=carrier, issued_on=close)
                for carrier, supplier in ((15, 20), (16, 21))
            ]
            assert world.carrier_accruals == {}
            loop.checkpoint(close)
            _carrier_day(loop, payment, monkeypatch, _carrier_playback(payment, ()))
            assert _carrier_membership(loop).batches == ()
            assert world.supplier_payments_due == {}
            assert costs.db is None
            assert len(costs.recorded) == 3
    rows = _rows(tmp_path, "ap_invoice")
    assert [(r["ref_kind"], r["ref_id"], r["net_amount"], r["vat_amount"]) for r in rows] == [
        ("purchase_order", "101", "130.01", "18.30"),
        ("route_batch", "15", "0.03", "0.01"),
        ("route_batch", "16", "0.00", "0.00"),
    ]
    assert all(r["paid_on"] == "" and r["due_on"] == payment.isoformat() for r in rows)
    assert costs.recorded == [("ap_invoice", int(r["ap_invoice_id"]), {"paid_on": payment}) for r in rows]


@pytest.mark.parametrize("resolution", ["reroute", "swap_carrier", "next_day"])
def test_carrier_membership_retains_only_played_versions_across_months(
    opening: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resolution: str
) -> None:
    close, following = date(2024, 1, 31), date(2024, 2, 1)
    donor_vehicle = Vehicle(5, Capacity(120, 900), rate_base=1, carrier_id=15)
    spare = Vehicle(6, Capacity(120, 900), rate_base=100, carrier_id=16)
    donor = _test_road_route(close, donor_vehicle, ((-42, 0.750), (7, 1.750)))
    receiver = _test_road_route(close, spare, ((303, 20),), first_shipment=3)
    due = (donor, receiver) if resolution == "reroute" else (donor,)
    available = (donor_vehicle,) if resolution == "next_day" else (donor_vehicle, spare)
    monkeypatch.setattr(
        EventPolicy,
        "route_event",
        lambda self, route, *_: (EventDraw("breakdown", 2, 25), 0) if route is donor else (None, 0),
    )
    monkeypatch.setattr(Loop, "_dispatcher", lambda *_: 488)
    world = _at(opening, close - timedelta(days=1))
    with _CarrierCosts() as costs:
        loop, writer = _carrier_loop(opening, world, tmp_path, costs)
        assert loop.delivery_terms is not None and world.delivery is not None
        loop.delivery_terms = replace(loop.delivery_terms, fleet=Fleet({11: available}), depots={11: donor.depot})
        loop.config = replace(loop.config, finance=replace(loop.config.finance, return_line_share=0))
        buyer = next(customer.customer_id for customer in world.customers.values() if customer.channel == "web")
        world.billing_lines.update(
            {
                ident: BillingLine(ident, 1, buyer, qty, 100, 1200, 1, "OBJ-1", 1)
                for ident, qty in ((-42, 750), (7, 1750), (303, 20_000))
            }
        )
        world.delivery.road_routes[close] = list(due)
        with writer:
            loop.weather(close)
            loop.delivery(close)
            loop.finance(close)
            closed = _carrier_membership(loop)
            prefix = row_id("route", dc=11, day=close, vehicle=5, version=2)
            assert dict(closed.batches[0].members) == {
                prefix: dispatch.PlayedRouteCharge(close, 15, 100, ((-42, 750), (7, 1750)), ((-42, 30), (7, 70)))
            }
            assert closed.batches[0].expected_halere == 100
            if resolution == "next_day":
                assert len(closed.batches) == 1
                (planned,) = world.delivery.road_routes[following]
                (carried,) = planned.shipments
                plan = RoutePlan(6, (PlannedStop(carried.shipment_id, 302, False),), 0)
                rendered = render_route(following, 11, plan, spare, {carried.shipment_id: carried})
                world.delivery.road_routes[following] = [RoadRoute(rendered, spare, donor.depot, (carried,))]
                assert carried.original_day == close and carried.cargo[0].line_id == 7
            else:
                version = 2 if resolution == "reroute" else 1
                replacement = row_id("route", dc=11, day=close, vehicle=6, version=version)
                assert [(ident, charge.charge_halere) for ident, charge in closed.batches[1].members] == [
                    (replacement, 10_000)
                ]
            loop.checkpoint(close)
            if resolution == "next_day":
                loop.weather(following)
                loop.delivery(following)
                loop.finance(following)
                loop.checkpoint(following)
                day = following + timedelta(days=1)
                feb_close = date(2024, 2, 29)
                while day <= feb_close:
                    _carrier_day(loop, day, monkeypatch, _carrier_playback(day, ()))
                    final = _carrier_membership(loop)
                    loop.checkpoint(day)
                    day += timedelta(days=1)
                assert final.complete and final.closed
                (batch,) = final.batches
                assert batch.carrier_id == 16 and batch.expected_halere == 10_000
                assert batch.members == (
                    (
                        row_id("route", dc=11, day=following, vehicle=6, version=1),
                        dispatch.PlayedRouteCharge(following, 16, 10_000, ((7, 1750),), ((7, 10_000),)),
                    ),
                )


@pytest.mark.parametrize("fault", ["missing", "extra", "duplicate", "supplier", "date", "id", "net", "vat"])
def test_carrier_membership_disputes_invoices_with_wrong_keys_or_amounts(
    opening: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    day = date(2024, 1, 31)
    world = _at(opening, day - timedelta(days=1))
    original_ap = payables.ap_day

    def corrupt(*args: Any) -> None:
        original_ap(*args)
        invoices: list[Row] = args[-2]["ap_invoice"]
        (invoice,) = invoices
        if fault == "missing":
            invoices.clear()
        elif fault == "extra":
            invoices.append({**invoice, "ref_id": 16})
        elif fault == "duplicate":
            invoices.append(invoice.copy())
        else:
            key, wrong = {
                "supplier": ("supplier_id", 21),
                "date": ("issued_on", day - timedelta(days=1)),
                "id": ("ap_invoice_id", 4),
                "net": ("net_amount", 2.01),
                "vat": ("vat_amount", 0.41),
            }[fault]
            invoice[key] = wrong

    monkeypatch.setattr(payables, "ap_day", corrupt)
    with _CarrierCosts() as costs:
        loop, writer = _carrier_loop(opening, world, tmp_path, costs)
        with writer:
            _carrier_day(loop, day, monkeypatch, _carrier_playback(day, ((-8, 15, 100, 4), (7, 15, 100, 5))))
            result = _carrier_membership(loop)
    assert not result.complete and result.closed
    codes = {code for _, code in result.invoice_issues}
    expected = {"missing": "missing_invoice", "extra": "extra_invoice", "duplicate": "duplicate_invoice"}
    assert expected.get(fault, f"wrong_{fault}") in codes
    assert all(batch.verified_invoice_id is None for batch in result.batches)
    assert world.carrier_accruals == {}


@pytest.mark.parametrize("fault", ["changed", "missing_zero", "duplicate", "wrong_payable", "extra"])
def test_carrier_membership_disputes_route_records_by_signed_key(
    opening: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    day = date(2024, 1, 31)
    world = _at(opening, day - timedelta(days=1))
    playback = _carrier_playback(day, ((-8, 15, 100, 4), (7, 15, 100, 5), (9, 16, 0, 6)))
    if fault == "duplicate":
        playback.played.append(playback.played[0])
    if fault == "extra":
        playback.route_charges[10] = playback.route_charges[9]
    monkeypatch.setattr(dispatch, "play_day", lambda *_: playback)
    with _CarrierCosts() as costs:
        loop, writer = _carrier_loop(opening, world, tmp_path, costs)
        with writer:
            loop.weather(day)
            loop.delivery(day)
            if fault == "changed":
                playback.route_charges[-8], playback.route_charges[7] = (
                    playback.route_charges[7],
                    playback.route_charges[-8],
                )
            elif fault == "missing_zero":
                del playback.route_charges[9]
            elif fault == "wrong_payable":
                playback.payable[-8] = (16, 100)
            loop.finance(day)
            result = _carrier_membership(loop)
    disputed = {ident for ident, _ in result.route_issues}
    assert (
        disputed
        == {"changed": {-8, 7}, "missing_zero": {9}, "duplicate": {-8}, "wrong_payable": {-8}, "extra": {10}}[fault]
    )
    assert not result.complete
    assert not disputed.intersection(ident for batch in result.batches for ident, _ in batch.members)
    assert all(batch.verified_invoice_id is None for batch in result.batches)
    if fault == "changed":
        carrier = next(row for row in _rows(tmp_path, "ap_invoice") if row["ref_id"] == "15")
        assert (carrier["net_amount"], carrier["vat_amount"]) == ("2.00", "0.42")


@pytest.mark.parametrize("skipped", ["delivery", "finance", "finance_zero"])
def test_carrier_membership_reports_partial_close_when_a_step_is_missing(
    opening: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skipped: str
) -> None:
    first, close, next_close = date(2024, 1, 1), date(2024, 1, 31), date(2024, 2, 29)
    world = _at(opening, first - timedelta(days=1))
    opening_entries = ((9, 16, 0, 6),) if skipped == "finance_zero" else ((-8, 15, 4000, 4), (9, 16, 0, 6))
    inherited = {carrier: cents for _, carrier, cents, _ in opening_entries} if skipped != "delivery" else {}
    with _CarrierCosts() as costs:
        loop, writer = _carrier_loop(opening, world, tmp_path, costs)
        with writer:
            day = first
            while day < close:
                entries = opening_entries if day == first else ()
                _carrier_day(loop, day, monkeypatch, _carrier_playback(day, entries))
                loop.checkpoint(day)
                day += timedelta(days=1)
            monkeypatch.setattr(dispatch, "play_day", lambda *_: _carrier_playback(close, ((7, 16, 100, 5),)))
            loop.weather(close)
            if skipped == "delivery":
                loop.finance(close)
            else:
                loop.delivery(close)
            loop.periods(close)
            result = _carrier_membership(loop)
            assert result.closed and not result.complete
            assert result.missing_delivery_days == ((close,) if skipped == "delivery" else ())
            assert result.missing_finance_days == ((close,) if skipped != "delivery" else ())
            assert all(batch.verified_invoice_id is None for batch in result.batches)
            assert world.carrier_accruals == inherited
            loop.checkpoint(close)
            assert loop._carrier_month is None
            day = close + timedelta(days=1)
            _carrier_day(loop, day, monkeypatch, _carrier_playback(day, ((17, 16, 200, 8),)))
            new = _carrier_membership(loop)
            assert new.opening_totals == tuple(inherited.items())
            assert new.complete is (not inherited)
            assert [ident for batch in new.batches for ident, _ in batch.members] == [17]
            loop.checkpoint(day)
            day += timedelta(days=1)
            while day <= next_close:
                _carrier_day(loop, day, monkeypatch, _carrier_playback(day, ()))
                next_batch = _carrier_membership(loop)
                loop.checkpoint(day)
                day += timedelta(days=1)
            assert next_batch.closed and next_batch.complete is (not inherited)
    rows = _rows(tmp_path, "ap_invoice")
    january = [("15", "40.00", "8.40"), ("16", "0.00", "0.00")] if skipped == "delivery" else []
    february = [("15", "40.00", "8.40")] if skipped == "finance" else []
    assert [(r["ref_id"], r["net_amount"], r["vat_amount"]) for r in rows] == january + february + [
        ("16", "2.00", "0.42")
    ]


@pytest.mark.parametrize("prefix", [0, 4000])
def test_carrier_membership_replay_keeps_unknown_prefix_and_zero_key_separate(
    opening: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: int
) -> None:
    first, suffix, close = date(2024, 2, 1), date(2024, 2, 2), date(2024, 2, 29)
    original = _at(opening, first - timedelta(days=1))
    start = Checkpoint.of(original)
    results = []
    for mode in ("continuous", "start_replay", "mid_month"):
        restored = original if mode == "continuous" else start.restore()
        run = tmp_path / mode
        with _CarrierCosts() as costs:
            loop, writer = _carrier_loop(opening, restored, run, costs)
            with writer:
                _carrier_day(loop, first, monkeypatch, _carrier_playback(first, ((-8, 15, prefix, 4),)))
                loop.checkpoint(first)
            if mode == "mid_month":
                restored = Checkpoint.of(restored).restore()
                loop, writer = _carrier_loop(opening, restored, run, costs)
            with writer:
                day = suffix
                while day <= close:
                    entries = ((7, 15, 6000, 5),) if day == suffix else ()
                    _carrier_day(loop, day, monkeypatch, _carrier_playback(day, entries))
                    result = _carrier_membership(loop)
                    loop.checkpoint(day)
                    day += timedelta(days=1)
        results.append(result)
        row = _rows(run, "ap_invoice")[0]
        total = 6000 + prefix
        assert (row["net_amount"], row["vat_amount"], row["due_on"]) == (
            f"{total / 100:.2f}",
            f"{total * 21 / 10_000:.2f}",
            "2024-03-30",
        )
    continuous, replay, partial = results
    assert continuous.complete and continuous == replay
    assert continuous.missing_delivery_days == continuous.missing_finance_days == ()
    assert not partial.complete and partial.missing_prefix == (first, first)
    assert partial.opening_totals == ((15, prefix),)
    (batch,) = partial.batches
    assert (batch.expected_halere, batch.observed_halere) == (6000 + prefix, 6000)
    assert tuple(ident for ident, _ in batch.members) == (7,)
    assert batch.invoice_ids == continuous.batches[0].invoice_ids and batch.verified_invoice_id is None


def test_delivery_without_shipments_does_not_create_shipment_csv(opening: Setup, tmp_path: Path) -> None:
    day = date(2024, 1, 2)
    world = _at(opening, day - timedelta(days=1))
    world.delivery = DeliveryState()
    loop, writer = _loop(opening, world, tmp_path)
    loop.delivery_terms = DeliveryTerms({}, {}, {}, Fleet({}), {}, dc_codes={11: "DC-TEST"})
    loop.delivery_events = EventPolicy(WORLD.delivery, None, 1, 0, 0, False)

    with writer, DeliveryCosts() as costs:
        loop.delivery_costs = costs
        loop.weather(day)
        loop.delivery(day)
        picks = loop.today.warehouse_picks
        assert picks is not None and picks.billed_cases == ()
        assert costs.db is None

    assert (tmp_path / "dc_invoice.csv").is_file()
    assert not (tmp_path / "shipment.csv").exists()


@pytest.mark.parametrize("skip_final_delivery", [False, True])
def test_warehouse_handoff_precedes_checkpoint_and_preserves_writer_and_resume(
    opening: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_final_delivery: bool
) -> None:
    jan, jan_close, feb, feb_close = (date(2024, 1, 1), date(2024, 1, 31), date(2024, 2, 1), date(2024, 2, 29))
    last_pick = jan_close - timedelta(days=1)
    rated, sku = 11, 71
    depot = (50.0, 15.0)
    config = replace(WORLD, delivery=replace(WORLD.delivery, warehouse_rates={"DC-TEST": WarehouseRate(100, 1.5)}))
    terms = DeliveryTerms(
        points={rated: DeliveryPoint(rated, rated, depot, (None, None), 2)},
        depots={rated: depot},
        weights={sku: 5},
        fleet=Fleet({}),
        capacities={rated: Capacity(2, 900)},
        dc_codes={rated: "DC-TEST"},
    )
    snapshots: dict[date, warehouse.WarehouseClose] = {}
    snapshots_before_hooks: dict[date, warehouse.WarehouseClose] = {}
    counters_at_checkpoint: dict[date, dict[int, int]] = {}
    worlds = {}
    emitted = {}

    def supply_fixture(loop: Loop, day: date) -> None:
        if day not in (last_pick, feb):
            return
        line, qty = (-42, 1.250) if day == last_pick else (7, 0.750)
        loop.today.delivery_orders[line] = {
            "status": "released",
            "sales_order_id": line,
            "order_no": f"OBJ-{line}",
            "delivery_point_id": rated,
            "dc_site_id": rated,
            "ordered_on": day,
        }
        loop.today.picked_movements = [movement(day, sku, rated, "pick", -qty, "sales_order_line", line)]

    def spy_checkpoint(loop: Loop, day: date) -> None:
        close = loop.today.warehouse_close
        if close is not None:
            snapshots[day] = close
            assert loop._warehouse_month is None
        if day in (jan_close, feb_close):
            assert loop.world.delivery is not None
            counters_at_checkpoint[day] = loop.world.delivery.warehouse_cases.copy()
        checkpoint(loop, day)
        with pytest.raises(ValueError, match="weather has not run"):
            _ = loop.today

    def spy_ends(loop: Loop, day: date) -> list[tuple[str, Callable[[date], object]]]:
        if loop.today.warehouse_close is not None:
            snapshots_before_hooks[day] = loop.today.warehouse_close
        return ends(loop, day)

    def delivery_fixture(loop: Loop, day: date) -> None:
        if not (skip_final_delivery and day == jan_close):
            delivery(loop, day)

    def legacy_periods(loop: Loop, day: date) -> None:
        for _, hook in loop.ends(day):
            hook(day)

    def noop(*args: object) -> None:
        pass

    checkpoint, delivery, ends = Loop.checkpoint, Loop.delivery, Loop.ends
    close_views = {}
    for mode in ("control", "observed", "boundary-restored"):
        run = tmp_path / mode
        world = _at(opening, jan - timedelta(days=1))
        world.delivery = DeliveryState()
        if mode == "boundary-restored":
            world = Checkpoint.of(world).restore()
        snapshots.clear()
        snapshots_before_hooks.clear()
        with monkeypatch.context() as patch:
            for step in ("acquisition", "placements", "demand", "field", "orders", "finance", "shops"):
                patch.setattr(Loop, step, noop)
            patch.setattr(Loop, "supply", supply_fixture)
            patch.setattr(Loop, "delivery", delivery_fixture)
            if mode != "control":
                patch.setattr(Loop, "checkpoint", spy_checkpoint)
                patch.setattr(Loop, "ends", spy_ends)
            else:
                patch.setattr(Loop, "periods", legacy_periods)
                patch.setattr(warehouse.WarehouseLedger, "record_day", noop)
                patch.setattr(warehouse.WarehouseLedger, "record_invoices", noop)
            with CsvWriter(run) as writer, DeliveryCosts() as costs:
                loop = Loop.of(world, config, STORIES, opening.portfolio.skus, Output(writer, jan))
                loop.delivery_terms = terms
                loop.delivery_costs = costs
                loop.delivery_events = EventPolicy(config.delivery, None, 1, 0, 0, False)
                loop.until(feb_close)
                assert costs.db is None
            assert loop.last_day_done == feb_close
        worlds[mode] = Checkpoint.of(world).restore()
        emitted[mode] = {path.name: path.read_bytes() for path in run.glob("*.csv")}
        close_views[mode] = snapshots.copy()
        assert snapshots_before_hooks == snapshots
    assert emitted["control"] == emitted["observed"] == emitted["boundary-restored"]
    assert worlds["control"] == worlds["observed"] == worlds["boundary-restored"]
    assert close_views["observed"] == close_views["boundary-restored"]
    assert tuple(snapshots) == (jan_close, feb_close)
    january, february = snapshots[jan_close], snapshots[feb_close]
    assert (january.month, january.day, february.month, february.day) == (jan, jan_close, feb, feb_close)
    january_dc, february_dc = january.dcs[0], february.dcs[0]
    assert all(fragment.day.month == 2 for fragment in february_dc.fragments)
    assert february_dc.observed_cases == 750
    assert february_dc.invoice is not None and february_dc.invoice.invoice_id == row_id(
        "dc_invoice", dc=rated, month=feb
    )
    rows = _rows(tmp_path / "observed", "dc_invoice")
    assert [(row["month"], row["amount"]) for row in rows] == (
        [("2024-02-01", "103.00")] if skip_final_delivery else [("2024-01-01", "101.88"), ("2024-02-01", "101.12")]
    )
    if skip_final_delivery:
        assert january.basis.missing_dates == (jan_close,)
        assert january_dc.bills == () and january_dc.verified_roster is None
        assert "missing_invoice" in january_dc.disputes
        assert counters_at_checkpoint[jan_close] == {rated: 1250}
        assert february_dc.opening_cases == 1250 and february_dc.invoice.handled_cases == 2000
        assert february_dc.verified_roster is None
    else:
        assert january.basis.missing_dates == ()
        assert january_dc.invoice is not None and january_dc.invoice.invoice_id == row_id(
            "dc_invoice", dc=rated, month=jan
        )
        assert str(january_dc.invoice.invoice_id) == rows[0]["dc_invoice_id"]
        assert [fragment.day for fragment in january_dc.verified_roster or ()] == [last_pick]
        assert counters_at_checkpoint[jan_close] == {}
        assert february_dc.opening_cases is None and february_dc.verified_roster == february_dc.fragments
    assert counters_at_checkpoint[feb_close] == {}
