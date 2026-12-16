from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from hartland_sim.config import Capacity, WarehouseRate, WorldConfig
from hartland_sim.ids import row_id
from hartland_sim.io.delivery_costs import SALES_LINES, DeliveryCosts
from hartland_sim.loop import build as builder
from hartland_sim.loop.delivery_finance import warehouse_day
from hartland_sim.loop.routes import (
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
