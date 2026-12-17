from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from hartland_sim.config import Capacity, WarehouseRate, WorldConfig
from hartland_sim.ids import row_id
from hartland_sim.io.delivery_costs import SALES_LINES, DeliveryCosts
from hartland_sim.loop import build as builder
from hartland_sim.loop import warehouse
from hartland_sim.loop.delivery_finance import warehouse_day
from hartland_sim.loop.routes import (
    DeliveryDay,
    DeliveryPoint,
    DeliveryState,
    DeliveryTerms,
    Fleet,
    PickedCargo,
    dispatch,
    make_shipments,
    render_route,
)
from hartland_sim.loop.supply import PickLine, PickOrder, movement, pick_day
from hartland_sim.loop.vrp import PlannedStop, RoutePlan, Vehicle
from hartland_sim.loop.warehouse import WarehouseMonth, observe_picks
from hartland_sim.setup.policies import fleet as setup_fleet
from hartland_sim.setup.rows import Row, columns, tables
from hartland_sim.world import Checkpoint, Stock, World

DC, POINT = 11, 12
LIMIT = Capacity(cases=120, kg=900)
TARGET = DeliveryPoint(POINT, DC, (50.0, 15.0), ("06:00", "09:00"), 45)


def order(day: date, status: str = "released") -> dict[str, object]:
    return {
        "sales_order_id": 9,
        "order_no": f"{day:%Y%m%d}-KA-1",
        "ordered_on": day,
        "delivery_point_id": POINT,
        "dc_site_id": DC,
        "status": status,
    }


@pytest.mark.parametrize(
    ("ordered", "planned"),
    [(date(2024, 1, 4), date(2024, 1, 5)), (date(2024, 1, 5), date(2024, 1, 8))],
)
def test_released_orders_ship_next_working_day_with_their_ka_window(ordered: date, planned: date) -> None:
    header = order(ordered)
    (shipment,) = make_shipments(header, TARGET, [PickedCargo(1, 45, 5)], LIMIT)
    assert shipment.point.window == ("06:00", "09:00")
    assert shipment.point.coordinates == (50.0, 15.0)
    row = shipment.csv_row()
    assert tuple(row) == columns("shipment")
    assert row["shipment_id"] == row_id("shipment", order_no=header["order_no"], seq=1)
    assert (row["sales_order_id"], row["delivery_point_id"], row["dc_site_id"], row["planned_day"]) == (
        9,
        POINT,
        DC,
        planned,
    )
    assert row["cases"] == 45 and row["weight_kg"] == 225


def test_shipments_split_at_case_or_weight_capacity_and_keep_their_picked_lines() -> None:
    supplied = [PickedCargo(1, 100, 8), PickedCargo(2, 70, 5)]
    first, second = make_shipments(order(date(2024, 1, 4)), TARGET, supplied, LIMIT)
    assert first.weight_kg == 900
    assert first.cases == 120
    assert [(cargo.line_id, cargo.cases) for cargo in first.cargo] == [(1, 100), (2, 20)]
    assert [(cargo.line_id, cargo.cases) for cargo in second.cargo] == [(2, 50)]
    assert second.cases == 50 and second.weight_kg == 250
    assert first.shipment_id != second.shipment_id

    light = [PickedCargo(1, 121, 2)]
    assert [s.cases for s in make_shipments(order(date(2024, 1, 4)), TARGET, light, LIMIT)] == [120, 1]
    heavy = [PickedCargo(1, 100, 10)]
    assert [s.cases for s in make_shipments(order(date(2024, 1, 4)), TARGET, heavy, LIMIT)] == [90, 10]


def test_held_or_unpicked_orders_emit_no_shipment_and_retries_use_the_actual_pick_day() -> None:
    thursday = date(2024, 1, 4)
    goods = [PickedCargo(1, 40, 4)]
    assert make_shipments(order(thursday, "held"), TARGET, goods, LIMIT) == []
    assert make_shipments(order(thursday), TARGET, [], LIMIT) == []
    (shipping,) = make_shipments(order(thursday), TARGET, goods, LIMIT, picked_on=date(2024, 1, 5), first_sequence=2)
    assert shipping.planned_day == date(2024, 1, 8)
    assert shipping.shipment_id == row_id("shipment", order_no=order(thursday)["order_no"], seq=2)


def test_fleet_uses_the_committed_carriers_and_omits_unavailable_vehicles() -> None:
    world = WorldConfig.load()
    district = row_id("site", code="DC-MODRICE")
    out = tables()
    setup_fleet(out, world)
    fleet = Fleet.of(out["carrier"], out["vehicle"])
    expected_carriers = {row["carrier_id"] for row in out["carrier"] if row["dc_site_id"] == district}
    vehicles = fleet.available(district)

    assert len(vehicles) == 27 and len(expected_carriers) == 3
    assert {v.carrier_id for v in vehicles} == expected_carriers
    assert set(v.capacity for v in vehicles) == set(world.delivery.capacity.values())
    blocked = vehicles[0].vehicle_id
    assert fleet.available(district, unavailable={blocked}) == tuple(v for v in vehicles if v.vehicle_id != blocked)
    assert fleet.available(404) == ()
    source = next(row for row in out["carrier"] if row["carrier_id"] == vehicles[0].carrier_id)
    assert (
        vehicles[0].route_cost(20, 3) == source["rate_base"] + 20 * source["rate_per_km"] + 3 * source["rate_per_stop"]
    )


def test_planned_route_exports_frozen_rows_and_allocates_the_cost_by_picked_cases() -> None:
    day = date(2024, 1, 5)
    stock = [PickedCargo(1, 20, 2), PickedCargo(2, 60, 2)]
    (shipment,) = make_shipments(order(date(2024, 1, 4)), TARGET, stock, LIMIT)
    vehicle = Vehicle(5, LIMIT, rate_base=100, rate_per_km=10, rate_per_stop=20, carrier_id=6)
    scheduled = RoutePlan(5, (PlannedStop(shipment.shipment_id, 380.5, False),), 12.02)

    rendered = render_route(day, DC, scheduled, vehicle, {shipment.shipment_id: shipment})

    assert tuple(rendered.route) == columns("route")
    assert tuple(rendered.stops[0]) == columns("route_stop")
    assert rendered.route["version"] == 1 and rendered.route["status"] == "planned"
    assert rendered.route["planned_departure"].isoformat() == "2024-01-05T05:00:00+01:00"
    assert rendered.route["planned_km"] == 12 and rendered.route["planned_cost"] == 240
    assert rendered.route["actual_km"] is None and rendered.route["actual_cost"] is None
    assert rendered.stops[0]["planned_arrival"].isoformat() == "2024-01-05T06:20:30+01:00"
    assert rendered.stops[0]["actual_arrival"] is None and rendered.stops[0]["status"] == "planned"
    assert rendered.stops[0]["shipment_id"] == shipment.csv_row()["shipment_id"]
    assert rendered.stops[0]["window_from"] == "06:00"
    assert rendered.line_cost_cents == {1: 6000, 2: 18000}


def test_a_failed_prolong_restores_sales_lines_before_its_delivery_cost_rewrite(tmp_path: Path) -> None:
    sales = tmp_path / SALES_LINES
    original = "sales_order_line_id,qty_cases,delivery_cost_case\n1,2.000,\n"
    sales.write_text(original, encoding="utf-8")
    cutoff = date(2024, 1, 4)
    builder._mark(tmp_path, cutoff)
    with sales.open("a", encoding="utf-8") as out:
        out.write("2,4.000,\n")
    with DeliveryCosts() as costs:
        costs.add({1: 159, 2: 1000})
        costs.apply(tmp_path, recoverable=True)
    assert sales.read_text(encoding="utf-8").splitlines()[1:] == ["1,2.000,0.80", "2,4.000,2.50"]
    assert builder._recover(tmp_path, cutoff) == cutoff
    assert sales.read_text(encoding="utf-8") == original


def test_a_friday_order_and_sunday_retry_share_monday_s_fleet_and_keep_distinct_shipments() -> None:
    terms = DeliveryTerms(
        {POINT: TARGET},
        {DC: (50.0, 15.0)},
        {71: 5},
        Fleet({DC: (Vehicle(21, LIMIT, rate_base=120, carrier_id=6),)}),
        {DC: LIMIT},
    )
    state = DeliveryState()
    fri = date(2024, 1, 5)
    header = order(fri)
    shipment_one = dispatch(fri, state, terms, {1: header}, [{"ref_id": 1, "sku_id": 71, "qty_cases": -60}], {1})
    shipment_two = dispatch(date(2024, 1, 7), state, terms, {}, [{"ref_id": 1, "sku_id": 71, "qty_cases": -25}], ())
    one, two = shipment_one.rows["shipment"][0], shipment_two.rows["shipment"][0]
    assert one["shipment_id"] != two["shipment_id"] and one["sales_order_id"] == two["sales_order_id"] == 9
    assert one["planned_day"] == two["planned_day"] == date(2024, 1, 8)
    assert len(shipment_two.rows["route"]) == 1
    assert {stop["shipment_id"] for stop in shipment_two.rows["route_stop"]} == {one["shipment_id"], two["shipment_id"]}
    assert shipment_two.cost_totals == {1: 12000}
    assert not state.shipments and not state.retry_headers and not state.sequences


JAN_CLOSE = date(2024, 1, 31)
FEB_START = date(2024, 2, 1)
FEB_RETRY = date(2024, 2, 2)
FEB_CLOSE = date(2024, 2, 29)
RATES = {"DC-TEST": WarehouseRate(100, 1.5)}
CODES = {DC: "DC-TEST"}


def warehouse_terms() -> DeliveryTerms:
    capacity = Capacity(cases=2, kg=900)
    return DeliveryTerms(
        {POINT: TARGET},
        {DC: (50.0, 15.0)},
        {71: 5, 72: 5},
        Fleet({DC: (Vehicle(21, capacity, rate_base=120, carrier_id=6),)}),
        {DC: capacity},
    )


def pick_for_warehouse(day: date, line: int, qty: float, *, sku: int = 71, dc: int = DC) -> Row:
    return movement(day, sku, dc, "pick", -qty, "sales_order_line", line)


def test_dispatch_retains_new_cargo_and_status_alongside_existing_rows() -> None:
    released = order(JAN_CLOSE)
    held = {**released, "sales_order_id": 10, "order_no": "20240130-KA-2", "status": "held"}
    state = DeliveryState()
    picked = [pick_for_warehouse(JAN_CLOSE, line, 0.750) for line in (-42, 7)]
    sent = dispatch(JAN_CLOSE, state, warehouse_terms(), {-42: released, 7: held}, picked, {7})

    (shipment,) = sent.new_shipments
    assert shipment.cargo == (PickedCargo(-42, 0.750, 5),)
    assert sent.rows["shipment"] == [shipment.csv_row()]
    assert sent.road_routes[0].shipments == (shipment,)
    assert sent.unshipped_status == {7: "held"}
    assert state.retry_headers == {7: held}
    assert state.sequences == {10: 0}
    assert sent.pending_lines == {-42, 7}


@pytest.mark.parametrize("restore", [False, True], ids=["straight", "restored_before_pick"])
def test_warehouse_capture_preserves_picked_line_and_unassigned_split(restore: bool) -> None:
    world = World(JAN_CLOSE - timedelta(days=1), stock={(71, DC): Stock(3)}, delivery=DeliveryState())
    if restore:
        world = Checkpoint.of(world).restore()
    request = PickOrder(POINT, DC, True, (PickLine(-42, 71, 4.250),), FEB_RETRY)
    picked = pick_day(world, JAN_CLOSE, (request,)).movements
    state = world.delivery
    assert state is not None
    header = order(JAN_CLOSE)
    sent = dispatch(JAN_CLOSE, state, warehouse_terms(), {-42: header}, picked, {-42})
    (invoice,) = warehouse_day(state, JAN_CLOSE, sent.rows["shipment"], CODES, RATES)
    first, second = sent.rows["shipment"]
    assert [first["cases"], second["cases"]] == [2, 1]
    assert sent.unassigned == 1 and len(sent.road_routes) == 1
    assert (invoice["cases_handled"], invoice["amount"]) == (3, 104.50)
    assert state.retry_headers == {-42: header}

    capture = observe_picks(JAN_CLOSE, sent, picked)
    assert capture.day == JAN_CLOSE and capture.billed_cases == ((DC, 3000),)
    assert capture.issues == () and capture.unobserved_prefix == ()
    assert [fragment.stock_movement_id for fragment in capture.fragments] == [picked[0]["stock_movement_id"]] * 2
    assert {fragment.shipment_id: fragment.milli_cases for fragment in capture.fragments} == {
        first["shipment_id"]: 2000,
        second["shipment_id"]: 1000,
    }
    assert {(fragment.line_id, fragment.sku_id, fragment.dc_site_id) for fragment in capture.fragments} == {
        (-42, 71, DC),
    }
    assert [fragment.shipment_id for fragment in capture.fragments] == sorted(
        fragment.shipment_id for fragment in capture.fragments
    )


def test_warehouse_capture_keeps_identical_same_sku_lines_distinct() -> None:
    picked = [pick_for_warehouse(JAN_CLOSE, line, 0.750) for line in (7, -42)]
    headers = dict.fromkeys((7, -42), order(JAN_CLOSE))
    sent = dispatch(JAN_CLOSE, DeliveryState(), warehouse_terms(), headers, picked, ())
    (shipment,) = sent.rows["shipment"]
    assert shipment["cases"] == 1.5

    capture = observe_picks(JAN_CLOSE, sent, picked)
    assert capture.issues == ()
    assert {
        (item.stock_movement_id, item.line_id, item.milli_cases, item.shipment_id) for item in capture.fragments
    } == {(move["stock_movement_id"], move["ref_id"], 750, shipment["shipment_id"]) for move in picked}
    assert capture == observe_picks(JAN_CLOSE, sent, picked[::-1])


@pytest.mark.parametrize("reason", ["held_without_shipment", "opening_pick"])
def test_warehouse_capture_distinguishes_unbilled_picks_from_zero(reason: str) -> None:
    pick = pick_for_warehouse(JAN_CLOSE, -42, 3)
    headers = {-42: order(JAN_CLOSE, "held")}
    if reason == "opening_pick":
        pick = movement(JAN_CLOSE, 71, DC, "pick", -3, "sales_order_line", -42, exported_order=False)
        headers = {}
    state = DeliveryState()
    sent = dispatch(JAN_CLOSE, state, warehouse_terms(), headers, [pick], ())
    assert not sent.rows["shipment"]
    (invoice,) = warehouse_day(state, JAN_CLOSE, sent.rows["shipment"], CODES, RATES)
    assert (invoice["cases_handled"], invoice["amount"]) == (0, 100)

    capture = observe_picks(JAN_CLOSE, sent, [pick])
    assert capture.fragments == () and capture.billed_cases == ()
    (issue,) = capture.issues
    assert (issue.kind, issue.stock_movement_id, issue.line_id, issue.dc_site_id, issue.milli_cases) == (
        reason,
        pick["stock_movement_id"],
        pick["ref_id"],
        DC,
        3000,
    )
    empty = observe_picks(JAN_CLOSE, sent, [])
    assert empty.issues == () and empty.fragments == ()


@pytest.mark.parametrize("reason", ["duplicate_movement", "ambiguous_line", "dc_mismatch"])
def test_warehouse_capture_refuses_disputed_membership_without_changing_billing(reason: str) -> None:
    pick = pick_for_warehouse(JAN_CLOSE, -42, 0.750)
    if reason == "dc_mismatch":
        picked = [pick_for_warehouse(JAN_CLOSE, -42, 1.500, dc=22)]
    else:
        second = dict(pick) if reason == "duplicate_movement" else pick_for_warehouse(JAN_CLOSE, -42, 0.750, sku=72)
        picked = [pick, second]
    state = DeliveryState()
    sent = dispatch(JAN_CLOSE, state, warehouse_terms(), {-42: order(JAN_CLOSE)}, picked, ())
    (invoice,) = warehouse_day(state, JAN_CLOSE, sent.rows["shipment"], CODES, RATES)
    assert (invoice["cases_handled"], invoice["amount"]) == (1.5, 102.25)

    capture = observe_picks(JAN_CLOSE, sent, picked)
    assert capture.fragments == () and capture.billed_cases == ((DC, 1500),)
    assert {issue.kind for issue in capture.issues} == {reason}
    assert sum(issue.milli_cases for issue in capture.issues) == 1500
    assert capture == observe_picks(JAN_CLOSE, sent, picked[::-1])


@pytest.mark.parametrize(
    ("fault", "issues", "basis", "amount"),
    [
        ("missing", {"shipment_quantity_mismatch", "quantity_mismatch"}, 3, 104.50),
        ("surplus", {"surplus_fragment", "quantity_mismatch"}, 3, 104.50),
        ("duplicate", {"duplicate_shipment", "quantity_mismatch"}, 5, 107.50),
    ],
)
def test_warehouse_capture_refuses_disputed_fragments_without_changing_billing(
    fault: str, issues: set[str], basis: int, amount: float
) -> None:
    picked = [pick_for_warehouse(JAN_CLOSE, -42, 3)]
    state = DeliveryState()
    sent = dispatch(JAN_CLOSE, state, warehouse_terms(), {-42: order(JAN_CLOSE)}, picked, ())
    first = sent.new_shipments[0]
    if fault == "missing":
        sent.new_shipments[0] = replace(first, cargo=())
    elif fault == "surplus":
        sent.new_shipments[0] = replace(first, cargo=(replace(first.cargo[0], line_id=7),))
    else:
        sent.new_shipments.append(first)
        sent.rows["shipment"].append(first.csv_row())
    (invoice,) = warehouse_day(state, JAN_CLOSE, sent.rows["shipment"], CODES, RATES)
    assert (invoice["cases_handled"], invoice["amount"]) == (basis, amount)

    capture = observe_picks(JAN_CLOSE, sent, picked)
    assert capture.fragments == () and capture.billed_cases == ((DC, basis * 1000),)
    assert {issue.kind for issue in capture.issues} == issues


def test_warehouse_capture_reports_conflicting_shipment_rows_in_either_order() -> None:
    picked = [pick_for_warehouse(JAN_CLOSE, -42, 3)]
    state = DeliveryState()
    sent = dispatch(JAN_CLOSE, state, warehouse_terms(), {-42: order(JAN_CLOSE)}, picked, ())
    first = sent.rows["shipment"][0]
    sent.rows["shipment"].append({**first, "dc_site_id": 22, "cases": 0.750})
    capture = observe_picks(JAN_CLOSE, sent, picked)
    assert capture.fragments == ()
    assert capture.billed_cases == ((DC, 3000), (22, 750))

    sent.rows["shipment"].reverse()
    assert capture == observe_picks(JAN_CLOSE, sent, picked)
    (invoice,) = warehouse_day(state, JAN_CLOSE, sent.rows["shipment"], {**CODES, 22: "DC-UNRATED"}, RATES)
    assert (invoice["cases_handled"], invoice["amount"]) == (3, 104.50)


def test_warehouse_capture_replays_pick_tail_and_keeps_carry_out_of_the_next_month() -> None:
    state = DeliveryState()
    world = World(JAN_CLOSE, stock={(71, DC): Stock(3)}, delivery=state)
    terms = warehouse_terms()
    header = order(JAN_CLOSE)
    jan_picks = pick_day(world, JAN_CLOSE, (PickOrder(POINT, DC, True, (PickLine(-42, 71, 4.250),), FEB_RETRY),))
    original = dispatch(JAN_CLOSE, state, terms, {-42: header}, jan_picks.movements, {-42})
    assert world.stock_backorders[FEB_RETRY][0].cases == 1.25
    (jan_invoice,) = warehouse_day(state, JAN_CLOSE, original.rows["shipment"], CODES, RATES)
    assert (jan_invoice["cases_handled"], jan_invoice["amount"]) == (3, 104.50)

    (road,) = original.road_routes
    assert road.shipments[0].shipment_id in {shipment["shipment_id"] for shipment in original.rows["shipment"]}
    state.carry(FEB_START, road.shipments)
    prefix_move = pick_for_warehouse(FEB_START, 7, 0.750)
    prefix_order = {**order(FEB_START), "sales_order_id": 10}
    first = dispatch(FEB_START, state, terms, {7: prefix_order}, [prefix_move], {-42})
    assert sum(row["cases"] for row in first.rows["shipment"]) == 0.750
    first_capture = observe_picks(FEB_START, first, [prefix_move])
    (first_fragment,) = first_capture.fragments
    assert (first_fragment.line_id, first_fragment.milli_cases) == (7, 750)
    assert first_fragment.shipment_id not in {shipment.shipment_id for shipment in road.shipments}
    assert not warehouse_day(state, FEB_START, first.rows["shipment"], CODES, RATES)
    assert state.warehouse_cases == {DC: 750}
    world.day = FEB_START
    world.stock[(71, DC)].on_hand = 1.250
    restored = Checkpoint.of(world).restore()
    assert restored == world

    results = []
    for current in (world, restored):
        current_state = current.delivery
        assert current_state is not None
        retry = pick_day(current, FEB_RETRY, ()).movements
        (retry_move,) = retry
        assert (retry_move["ref_id"], retry_move["day"], retry_move["qty_cases"]) == (-42, FEB_RETRY, -1.250)
        assert retry_move["stock_movement_id"] != jan_picks.movements[0]["stock_movement_id"]
        later = dispatch(FEB_RETRY, current_state, terms, {}, retry, ())
        assert sum(row["cases"] for row in later.rows["shipment"]) == 1.250
        prefix = current_state.warehouse_cases.copy()
        assert not warehouse_day(current_state, FEB_RETRY, later.rows["shipment"], CODES, RATES)
        (feb_invoice,) = warehouse_day(current_state, FEB_CLOSE, [], CODES, RATES)
        assert feb_invoice["dc_invoice_id"] == row_id("dc_invoice", dc=DC, month=FEB_START)
        assert (feb_invoice["month"], feb_invoice["cases_handled"], feb_invoice["amount"]) == (
            FEB_START,
            2,
            103,
        )
        coverage = WarehouseMonth.start(FEB_RETRY, CODES, prefix)
        capture = observe_picks(FEB_RETRY, later, retry, coverage)
        assert capture.missing_prefix == (FEB_START, FEB_START)
        assert capture.unobserved_prefix == ((DC, 750),)
        assert capture.billed_cases == ((DC, 1250),)
        (fragment,) = capture.fragments
        assert (fragment.line_id, fragment.milli_cases) == (-42, 1250)
        assert fragment.stock_movement_id != prefix_move["stock_movement_id"]
        results.append((capture, feb_invoice))
    assert results[0] == results[1]
    assert world == restored


def record_warehouse_day(ledger: warehouse.WarehouseLedger, day: date, sent: DeliveryDay, picked: list[Row]) -> None:
    ledger.record_day(observe_picks(day, sent, picked, ledger.coverage), sent.rows["shipment"], picked)


def record_empty_warehouse_days(ledger: warehouse.WarehouseLedger, first: date, stop: date) -> None:
    for offset in range((stop - first).days):
        record_warehouse_day(ledger, first + timedelta(days=offset), DeliveryDay(), [])


def close_warehouse(
    ledger: warehouse.WarehouseLedger,
    state: DeliveryState,
    day: date,
    shipments: list[Row],
    codes: dict[int, str] = CODES,
    rates: dict[str, WarehouseRate] = RATES,
) -> warehouse.WarehouseClose:
    before = state.warehouse_cases.copy()
    bills = warehouse_day(state, day, shipments, codes, rates)
    ledger.record_invoices(day, before, bills, codes, rates)
    return ledger.close(codes, rates)


@pytest.mark.parametrize("damage", ["swapped", "missing", "extra"])
def test_warehouse_close_requires_the_exact_dated_signed_roster(damage: str) -> None:
    jan = JAN_CLOSE.replace(day=1)
    day, state = JAN_CLOSE, DeliveryState()
    other_header = {**order(day), "sales_order_id": 10, "order_no": "20240131-KA-2"}
    picked = [pick_for_warehouse(day, line, 0.750) for line in (-42, 7)]
    sent = dispatch(day, state, warehouse_terms(), {-42: order(day), 7: other_header}, picked, ())
    expected = tuple(
        sorted(
            (
                day,
                row_id(
                    "stock_movement", ref_table="sales_order_line", ref_id=line, sku=71, dc=DC, day=day, kind="pick"
                ),
                row_id("shipment", order_no=f"20240131-KA-{sequence}", seq=1),
                line,
                71,
                DC,
                750,
            )
            for line, sequence in ((-42, 1), (7, 2))
        )
    )
    assert tuple(sorted((s["shipment_id"], s["cases"]) for s in sent.rows["shipment"])) == tuple(
        sorted((member[2], 0.750) for member in expected)
    )

    month = warehouse.WarehouseLedger.start(jan, CODES, {})
    record_empty_warehouse_days(month, jan, day)
    record_warehouse_day(month, day, sent, picked)
    close = close_warehouse(month, state, day, sent.rows["shipment"])
    (verified,) = close.dcs
    assert verified.verified_roster == expected
    assert verified.invoice is not None
    assert (verified.invoice.invoice_id, verified.invoice.amount_halere) == (
        row_id("dc_invoice", dc=DC, month=jan),
        10225,
    )
    a, b = month.roster
    if damage == "swapped":
        month.roster[:] = [a._replace(shipment_id=b.shipment_id), b._replace(shipment_id=a.shipment_id)]
    elif damage == "missing":
        month.roster.pop()
    else:
        month.roster.append(a)
    (disputed,) = month.close(CODES, RATES).dcs
    assert disputed.invoice == verified.invoice
    assert disputed.fragments == expected
    assert disputed.verified_roster is None and "roster_mismatch" in disputed.disputes


@pytest.mark.parametrize(
    "damage", ["unchanged", "crossed", "wrong_month", "missing", "duplicate", "extra", "wrong_amount", "wrong_terms"]
)
def test_warehouse_close_keeps_actual_bills_but_refuses_bad_links(damage: str) -> None:
    jan = JAN_CLOSE.replace(day=1)
    codes = {DC: "DC-TEST", 22: "DC-TEST"}
    state = DeliveryState()
    bills = warehouse_day(state, JAN_CLOSE, [], codes, RATES)
    assert [bill["dc_site_id"] for bill in bills] == [DC, 22]
    original_ids = tuple(row_id("dc_invoice", dc=dc, month=jan) for dc in codes)
    assert [(bill["dc_invoice_id"], bill["amount"]) for bill in bills] == [(ident, 100) for ident in original_ids]
    if damage == "crossed":
        bills[0]["dc_invoice_id"], bills[1]["dc_invoice_id"] = reversed(original_ids)
    elif damage == "wrong_month":
        bills[0]["month"] = FEB_START
    elif damage == "missing":
        del bills[0]
    elif damage == "duplicate":
        bills.append(bills[0].copy())
    elif damage == "extra":
        bills.append({**bills[0], "dc_invoice_id": 123, "dc_site_id": 33})
    elif damage == "wrong_amount":
        bills[0]["amount"] = 100.01
    elif damage == "wrong_terms":
        bills[0]["rate_per_case"] = 0.75

    month = warehouse.WarehouseLedger.start(jan, codes, {})
    record_empty_warehouse_days(month, jan, FEB_START)
    month.record_invoices(JAN_CLOSE, {}, bills, codes, RATES)
    result = {dc.dc_site_id: dc for dc in month.close(codes, RATES).dcs}
    for dc, evidence in result.items():
        matching = [bill for bill in bills if bill["dc_site_id"] == dc]
        assert [(bill.invoice_id, bill.amount_halere) for bill in evidence.bills] == [
            (bill["dc_invoice_id"], round(100 * bill["amount"])) for bill in matching
        ]
    if damage in {"unchanged", "extra"}:
        assert result[DC].verified_roster == () and result[DC].invoice is not None
    else:
        assert result[DC].verified_roster is None and result[DC].invoice is None
    if damage == "crossed":
        assert result[22].invoice is None
    if damage == "extra":
        assert result[33].invoice is None and result[33].disputes == ("unexpected_invoice",)


def test_warehouse_close_checks_observed_basis_against_the_actual_writer_counter() -> None:
    month = warehouse.WarehouseLedger.start(FEB_START, CODES, {})
    record_empty_warehouse_days(month, FEB_START, FEB_CLOSE + timedelta(days=1))
    state = DeliveryState(warehouse_cases={DC: 1250})
    (dc,) = close_warehouse(month, state, FEB_CLOSE, []).dcs
    (bill,) = dc.bills
    assert (bill.handled_cases, bill.amount_halere) == (1250, 10188)
    assert dc.observed_cases == 0 and dc.opening_cases is None
    assert dc.invoice is None and dc.verified_roster is None
    assert dc.disputes == ("invoice_basis_mismatch",)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "repeat_identity"])
def test_warehouse_month_evidence_distinguishes_empty_dates_and_duplicate_keys(damage: str) -> None:
    third = FEB_START + timedelta(days=2)
    month = warehouse.WarehouseLedger.start(FEB_START, CODES, {})
    if damage == "repeat_identity":
        picked = [pick_for_warehouse(FEB_START, -42, 0.750)]
        sent = dispatch(FEB_START, DeliveryState(), warehouse_terms(), {-42: order(FEB_START)}, picked, ())
        record_warehouse_day(month, FEB_START, sent, picked)
        record_warehouse_day(month, FEB_RETRY, sent, [{**picked[0], "day": FEB_RETRY}])
        sent.rows["shipment"][0]["cases"] = 99
        picked[0]["stock_movement_id"] = 99
    else:
        if damage == "duplicate":
            record_warehouse_day(month, FEB_START, DeliveryDay(), [])
            record_warehouse_day(month, FEB_START, DeliveryDay(), [])
        record_warehouse_day(month, FEB_RETRY, DeliveryDay(), [])
    record_empty_warehouse_days(month, third, FEB_CLOSE + timedelta(days=1))
    basis = month.basis()
    assert basis.missing_dates == ((FEB_START,) if damage == "missing" else ())
    assert basis.duplicate_dates == ((FEB_START,) if damage == "duplicate" else ())
    assert basis.observed_cases == (((DC, 1500),) if damage == "repeat_identity" else ())
    if damage == "repeat_identity":
        assert set(basis.disputes) == {(DC, "duplicate_movement"), (DC, "duplicate_shipment")}
        assert month.days[0].shipments[0].milli_cases == 750


def test_warehouse_month_evidence_checks_each_shipment_basis_at_unchanged_dc_total() -> None:
    picked = [pick_for_warehouse(FEB_START, -42, 3)]
    sent = dispatch(FEB_START, DeliveryState(), warehouse_terms(), {-42: order(FEB_START)}, picked, ())
    evidence = observe_picks(FEB_START, sent, picked)
    first, second = sent.rows["shipment"]
    assert (first["cases"], second["cases"]) == (2, 1)
    first["cases"], second["cases"] = 1, 2
    month = warehouse.WarehouseLedger.start(FEB_START, CODES, {})
    month.record_day(evidence, sent.rows["shipment"], picked)
    basis = month.basis()
    assert basis.observed_cases == ((DC, 3000),)
    assert basis.disputes == ((DC, "shipment_basis_mismatch"),)


@pytest.mark.parametrize("prefix", [None, 0, 750], ids=["uninterrupted", "restored-zero", "restored-positive"])
def test_warehouse_close_keeps_restored_dates_totals_and_observed_suffix_separate(prefix: int | None) -> None:
    state = DeliveryState(warehouse_cases={} if prefix is None else {DC: prefix})
    if prefix is not None:
        world = Checkpoint.of(World(FEB_START, delivery=state)).restore()
        assert world.delivery is not None
        state = world.delivery
    first = FEB_START if prefix is None else FEB_RETRY
    month = warehouse.WarehouseLedger.start(first, CODES, state.warehouse_cases)
    record_empty_warehouse_days(month, first, FEB_CLOSE)
    picked = [pick_for_warehouse(FEB_CLOSE, -42, 2)]
    sent = dispatch(FEB_CLOSE, state, warehouse_terms(), {-42: order(FEB_CLOSE)}, picked, ())
    record_warehouse_day(month, FEB_CLOSE, sent, picked)
    close = close_warehouse(month, state, FEB_CLOSE, sent.rows["shipment"])
    (dc,) = close.dcs
    assert close.basis.missing_dates == (() if prefix is None else (FEB_START,))
    assert close.basis.observed_dates[0] == first
    assert dc.opening_cases == prefix and dc.observed_cases == 2000
    assert dc.invoice is not None and dc.invoice.amount_halere == (10412 if prefix == 750 else 10300)
    assert dc.verified_roster == (dc.fragments if prefix is None else None)


def test_warehouse_close_keeps_new_unassigned_and_retry_fragments_but_excludes_carry() -> None:
    jan = JAN_CLOSE.replace(day=1)
    world = World(JAN_CLOSE, stock={(71, DC): Stock(3)}, delivery=DeliveryState())
    state = world.delivery
    assert state is not None
    terms = warehouse_terms()
    carried_line = order(JAN_CLOSE)
    request = PickOrder(POINT, DC, True, (PickLine(-42, 71, 4.250),), FEB_RETRY)
    picked = pick_day(world, JAN_CLOSE, (request,)).movements
    jan_sent = dispatch(JAN_CLOSE, state, terms, {-42: carried_line}, picked, {-42})
    assert jan_sent.unassigned == 1
    month = warehouse.WarehouseLedger.start(jan, CODES, {})
    record_empty_warehouse_days(month, jan, JAN_CLOSE)
    record_warehouse_day(month, JAN_CLOSE, jan_sent, picked)
    (january,) = close_warehouse(month, state, JAN_CLOSE, jan_sent.rows["shipment"]).dcs
    assert january.invoice is not None and january.invoice.amount_halere == 10450
    assert january.verified_roster == tuple(
        sorted(
            (
                JAN_CLOSE,
                picked[0]["stock_movement_id"],
                row_id("shipment", order_no="20240131-KA-1", seq=seq),
                -42,
                71,
                DC,
                cases,
            )
            for seq, cases in ((1, 2000), (2, 1000))
        )
    )

    (road,) = jan_sent.road_routes
    state.carry(FEB_START, road.shipments)
    month = warehouse.WarehouseLedger.start(FEB_START, CODES, state.warehouse_cases)
    first_pick = pick_for_warehouse(FEB_START, 7, 0.750)
    first = dispatch(FEB_START, state, terms, {7: {**order(FEB_START), "sales_order_id": 10}}, [first_pick], {-42})
    record_warehouse_day(month, FEB_START, first, [first_pick])
    assert warehouse_day(state, FEB_START, first.rows["shipment"], CODES, RATES) == []
    world.stock[(71, DC)].on_hand = 1.250
    retry = pick_day(world, FEB_RETRY, ()).movements
    second = dispatch(FEB_RETRY, state, terms, {}, retry, ())
    record_warehouse_day(month, FEB_RETRY, second, retry)
    assert warehouse_day(state, FEB_RETRY, second.rows["shipment"], CODES, RATES) == []
    record_empty_warehouse_days(month, FEB_RETRY + timedelta(days=1), FEB_CLOSE + timedelta(days=1))
    (february,) = close_warehouse(month, state, FEB_CLOSE, []).dcs
    assert february.invoice is not None and february.invoice.amount_halere == 10300
    assert february.verified_roster == (
        (
            FEB_START,
            first_pick["stock_movement_id"],
            row_id("shipment", order_no="20240201-KA-1", seq=1),
            7,
            71,
            DC,
            750,
        ),
        (
            FEB_RETRY,
            retry[0]["stock_movement_id"],
            row_id("shipment", order_no="20240131-KA-1", seq=3),
            -42,
            71,
            DC,
            1250,
        ),
    )


@pytest.mark.parametrize("exclusion", [None, "held_without_shipment", "opening_pick"])
def test_warehouse_close_retains_terms_fixed_only_exclusions_and_unrated_membership(exclusion: str | None) -> None:
    rates = {"A": WarehouseRate(100, 8.5), "B": WarehouseRate(200, 9.25), "C": WarehouseRate(100, 1.5)}
    codes = {11: "A", 22: "B", 33: "C", 44: "UNRATED"}
    depot = (50.0, 15.0)
    terms = DeliveryTerms(
        {dc: DeliveryPoint(dc, dc, depot, (None, None), 2) for dc in codes},
        dict.fromkeys(codes, depot),
        {71: 5},
        Fleet({}),
        {dc: Capacity(2, 900) for dc in codes},
    )
    state = DeliveryState()
    month = warehouse.WarehouseLedger.start(FEB_START, codes, {})
    for day, cases in ((FEB_START, (0.020, 0.020, 0.750)), (FEB_RETRY, (0.030, 0.040, 0.250))):
        picked = [pick_for_warehouse(day, -dc, qty, dc=dc) for dc, qty in zip((11, 22, 44), cases, strict=True)]
        headers = {
            -dc: {
                **order(day),
                "sales_order_id": dc,
                "order_no": f"{day:%Y%m%d}-{dc}",
                "dc_site_id": dc,
                "delivery_point_id": dc,
            }
            for dc in (11, 22, 44)
        }
        if exclusion == "held_without_shipment" and day == FEB_START:
            headers[-33] = {**order(day, "held"), "sales_order_id": 33, "dc_site_id": 33, "delivery_point_id": 33}
            picked.append(pick_for_warehouse(day, -33, 3, dc=33))
        if exclusion == "opening_pick" and day == FEB_START:
            picked.append(movement(day, 71, 33, "pick", -3, "sales_order_line", -33, exported_order=False))
        sent = dispatch(day, state, terms, headers, picked, ())
        record_warehouse_day(month, day, sent, picked)
        assert warehouse_day(state, day, sent.rows["shipment"], codes, rates) == []
    record_empty_warehouse_days(month, FEB_RETRY + timedelta(days=1), FEB_CLOSE + timedelta(days=1))
    a, b, fixed, unrated = close_warehouse(month, state, FEB_CLOSE, [], codes, rates).dcs
    assert a.invoice is not None and b.invoice is not None and fixed.invoice is not None
    assert (a.invoice.fixed_halere, a.invoice.rate_halere, a.invoice.handled_cases, a.invoice.amount_halere) == (
        10000,
        850,
        50,
        10042,
    )
    assert (b.invoice.fixed_halere, b.invoice.rate_halere, b.invoice.handled_cases, b.invoice.amount_halere) == (
        20000,
        925,
        60,
        20056,
    )
    assert (fixed.invoice.handled_cases, fixed.invoice.amount_halere) == (0, 10000)
    assert fixed.verified_roster == (() if exclusion is None else None)
    assert tuple(issue.kind for issue in month.days[0].picks.issues) == (() if exclusion is None else (exclusion,))
    assert unrated.invoice is None and unrated.bills == () and unrated.verified_roster == unrated.fragments
    assert unrated.observed_cases == 1000
