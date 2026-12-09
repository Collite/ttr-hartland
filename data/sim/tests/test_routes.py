from datetime import date
from pathlib import Path

import pytest

from hartland_sim.config import Capacity, WorldConfig
from hartland_sim.ids import row_id
from hartland_sim.io.delivery_costs import SALES_LINES, DeliveryCosts
from hartland_sim.loop import build as builder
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
from hartland_sim.loop.vrp import PlannedStop, RoutePlan, Vehicle
from hartland_sim.setup.policies import fleet as setup_fleet
from hartland_sim.setup.rows import columns, tables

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
