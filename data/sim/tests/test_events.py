from datetime import date
from pathlib import Path

import pytest

from hartland_sim.config import Capacity
from hartland_sim.io.csv_writer import CsvWriter
from hartland_sim.io.delivery_costs import DeliveryCosts
from hartland_sim.loop import build, events
from hartland_sim.loop.routes import DeliveryPoint, PickedCargo, RoadRoute, Shipment, render_route
from hartland_sim.loop.vrp import PlannedStop, RoutePlan, Vehicle
from hartland_sim.rng import using_master_seed

DAY = date(2024, 1, 8)


def road_route() -> RoadRoute:
    depot = (50.0, 15.0)
    venue = DeliveryPoint(100, 11, depot, ("06:00", "06:15"), 2)
    no_window = DeliveryPoint(101, 11, depot, (None, None), 2)
    shipments = (
        Shipment(1, 201, venue, DAY, 10, 20, (PickedCargo(301, 10, 2),)),
        Shipment(2, 202, no_window, DAY, 12, 24, (PickedCargo(302, 12, 2),)),
    )
    vehicle = Vehicle(5, Capacity(120, 900), rate_base=100, carrier_id=6)
    planned = RoutePlan(5, (PlannedStop(1, 360, False), PlannedStop(2, 362, False)), 0)
    return RoadRoute(
        render_route(DAY, 11, planned, vehicle, {s.shipment_id: s for s in shipments}), vehicle, depot, shipments
    )


def test_play_route_is_keyed_and_observes_opening_closing_and_fallback() -> None:
    route = road_route()
    with using_master_seed(4237):
        normal = events.play_route(route)
        assert normal == events.play_route(route)
        delayed = events.play_route(route, delays={2: 65})
    first, second = normal.stops
    assert first.arrival.hour == 6 and first.arrival.minute == 0
    assert first.arrival < first.departure <= second.arrival < second.departure
    assert first.otif and second.otif
    assert delayed.stops[0] == first
    assert not delayed.stops[1].otif
    assert delayed.stops[1].delivered_cases == second.shipment.cases


def test_recovery_restores_preplay_rows_and_preserves_unrouted_shipments(tmp_path: Path) -> None:
    route = road_route()
    unrouted = Shipment(3, 203, DeliveryPoint(102, 11, None, (None, None), 2), DAY, 6, 12, ())
    with CsvWriter(tmp_path) as writer:
        writer.append("route", (route.rows.route,))
        writer.append("route_stop", route.rows.stops)
        writer.append("shipment", (s.csv_row() for s in (*route.shipments, unrouted)))
    original = {file: file.read_bytes() for file in tmp_path.glob("*.csv")}
    build._mark(tmp_path, DAY)
    with using_master_seed(4237), DeliveryCosts() as patches:
        for table, ident, values in events.play_route(route).outcomes():
            patches.outcome(table, ident, values)
        patches.apply(tmp_path, recoverable=True)
    changed = (tmp_path / "shipment.csv").read_text(encoding="utf-8").splitlines()
    assert changed[-1].endswith(",planned,,")
    assert changed[1].endswith(",true")
    assert build._recover(tmp_path, DAY) == DAY
    assert {file: file.read_bytes() for file in original} == original


def test_event_draw_rates_and_mix_on_ten_thousand_routes() -> None:
    from collections import Counter

    from hartland_sim.config import WorldConfig

    policy = events.EventPolicy(WorldConfig.load().delivery, 6, 1, 0.6, 45, True)
    with using_master_seed(4237):
        base = Counter(event.kind for i in range(10_000) if (event := policy.draw(i, 20, monday=False, severe=False)))
        monday = sum(policy.draw(i, 20, monday=True, severe=False) is not None for i in range(10_000))
        severe = Counter(event.kind for i in range(10_000) if (event := policy.draw(i, 20, monday=False, severe=True)))
    assert 270 <= base.total() <= 330
    assert 1_100 <= monday <= 1_300
    assert 1_600 <= severe.total() <= 2_000
    assert set(base) == set(policy.config.events.kind_weights)
    assert severe["weather"] > severe.total() / 2
    for kind, expected in policy.config.events.kind_weights.items():
        assert abs(base[kind] / base.total() - expected) < 0.065


def test_story_lateness_is_independent_of_incident_rate_and_disabled_in_null() -> None:
    from hartland_sim.config import StoriesConfig, WorldConfig
    from hartland_sim.loop.routes import DeliveryTerms, Fleet
    from hartland_sim.loop.weather import Climate

    route = road_route()
    terms = DeliveryTerms({}, {}, {}, Fleet({}), {}, {100: "SJC"}, {"DC-MODRICE": (6,)})
    stories = StoriesConfig.load()
    config = WorldConfig.load().delivery
    story = events.EventPolicy.of(config, stories, terms)
    null = events.EventPolicy.of(config, stories.null(), terms)
    climate = Climate.load()
    with using_master_seed(4237):
        _, null_delay = null.route_event(route, DAY, terms, climate)
        played = events.play_route(route, story_delay=story.late_minutes)
    assert story.monday_carrier == 6 and null.monday_carrier is None
    assert story.severe_story and not null.severe_story
    assert null_delay == 0
    assert (played.stops[0].arrival - played.stops[0].planned["planned_arrival"]).total_seconds() >= 45 * 60


def dispatch_route(vehicle: Vehicle, first_shipment: int, cases: int = 20, *, departure: int = 300) -> RoadRoute:
    depot = (50.0, 15.0)
    venue = DeliveryPoint(first_shipment + 100, 11, depot, (None, None), 2)
    shipment = Shipment(
        first_shipment,
        first_shipment + 200,
        venue,
        DAY,
        cases,
        cases * 2,
        (PickedCargo(first_shipment + 300, cases, 2),),
    )
    sched = RoutePlan(vehicle.vehicle_id, (PlannedStop(first_shipment, departure, False),), 0)
    rendered = render_route(DAY, 11, sched, vehicle, {first_shipment: shipment}, departure_minutes=departure)
    return RoadRoute(rendered, vehicle, depot, (shipment,))


@pytest.mark.parametrize("resolution", ["reroute", "swap_carrier", "next_day", "partial"])
def test_dispatch_replaces_routes_or_resolves_refusal_through_frozen_fields(
    resolution: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hartland_sim.config import WorldConfig
    from hartland_sim.loop.dispatch import play_day
    from hartland_sim.loop.routes import DeliveryState, DeliveryTerms, Fleet
    from hartland_sim.loop.weather import Climate

    vehicle, spare = (Vehicle(i, Capacity(120, 900), rate_base=100, carrier_id=i + 10) for i in (5, 6))
    donor, receiver = dispatch_route(vehicle, 1), dispatch_route(spare, 2)
    due = (donor, receiver) if resolution == "reroute" else (donor,)
    available = (vehicle, spare) if resolution in ("reroute", "swap_carrier") else (vehicle,)
    terms = DeliveryTerms({}, {}, {}, Fleet({11: available}), {})
    policy = events.EventPolicy(WorldConfig.load().delivery, None, 1, 0.6, 45, True)
    kind = "refused" if resolution == "partial" else "breakdown"
    monkeypatch.setattr(
        events.EventPolicy,
        "route_event",
        lambda self, route, *_: (events.EventDraw(kind, 1, 25), 0) if route is donor else (None, 0),
    )
    with using_master_seed(4237):
        played = play_day(due, DAY, terms, policy, Climate.load(), lambda _: 488)
    (case,) = played.rows["dispatch_case"]
    (event,) = played.rows["delivery_event"]
    assert case["resolution"] == resolution and case["dispatcher_employee_id"] == 488
    assert event["kind"] == kind and case["delivery_event_id"] == event["delivery_event_id"]
    outcomes = [patch for table, ident, patch in played.patches if table == "shipment" and ident == 1]
    if resolution == "partial":
        assert outcomes == [{"delivered_at": None, "status": "failed", "otif": False}]
        assert not played.rows["route"]
        return
    assert any(patch.get("superseded_by_route_id") for table, _, patch in played.patches if table == "route")
    current_stops = [stop for trip in played.played for stop in trip.stops]
    assert len({stop.shipment.shipment_id for stop in current_stops}) == len(current_stops)
    assert all(
        trip.route.rows.route["route_id"] == stop.planned["route_id"] for trip in played.played for stop in trip.stops
    )
    if resolution == "next_day":
        assert [shipment.shipment_id for shipment in played.carried] == [1]
        assert outcomes == [{"status": "rescheduled", "otif": None}]
        state = DeliveryState()
        state.carry(DAY, played.carried)
        (carried,) = state.shipments[date(2024, 1, 9)]
        assert carried.original_day == DAY and carried.shipment_id == 1
    else:
        assert outcomes[0]["status"] == "delivered"
        assert outcomes[0]["delivered_at"] >= case["closed_at"]
        assert event["route_id"] in {route.rows.route["route_id"] for route in [trip.route for trip in played.played]}


@pytest.mark.parametrize("second_resolution", ["reroute", "swap_carrier"])
def test_second_dispatch_preserves_per_shipment_handoff_times(
    second_resolution: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hartland_sim.config import WorldConfig
    from hartland_sim.loop.dispatch import play_day
    from hartland_sim.loop.routes import DeliveryTerms, Fleet
    from hartland_sim.loop.weather import Climate

    a = Vehicle(5, Capacity(120, 900), carrier_id=15)
    b = Vehicle(6, Capacity(120, 900), carrier_id=16)
    c = Vehicle(7, Capacity(120 if second_resolution == "reroute" else 20, 900), carrier_id=17)
    spare = Vehicle(8, Capacity(120, 900), carrier_id=18)
    first, second, unaffected = dispatch_route(a, 1), dispatch_route(b, 2, departure=310), dispatch_route(c, 3)
    terms = DeliveryTerms({}, {}, {}, Fleet({11: (a, b, c, spare)}), {})
    policy = events.EventPolicy(WorldConfig.load().delivery, None, 1, 0.6, 45, True)
    incidents = {a.vehicle_id: events.EventDraw("breakdown", 1, 60), b.vehicle_id: events.EventDraw("breakdown", 1, 20)}
    monkeypatch.setattr(
        events.EventPolicy, "route_event", lambda self, route, *_: (incidents.get(route.vehicle.vehicle_id), 0)
    )

    with using_master_seed(4237):
        unaffected_arrival = events.play_route(unaffected).stops[0].arrival
        playback = play_day((first, second, unaffected), DAY, terms, policy, Climate.load(), lambda _: 488)

    initial, later = playback.rows["dispatch_case"]
    assert (initial["resolution"], later["resolution"]) == ("reroute", second_resolution)
    assert (initial["closed_at"].hour, initial["closed_at"].minute) == (6, 0)
    assert (later["closed_at"].hour, later["closed_at"].minute) == (5, 30)
    delivered = {s.shipment.shipment_id: (trip.route, s) for trip in playback.played for s in trip.stops}
    final_route, twice_moved = delivered[1]
    assert twice_moved.arrival >= initial["closed_at"]
    assert final_route.hold_until == {1: 360, 2: 330}
    assert later["closed_at"] <= delivered[2][1].arrival < initial["closed_at"]
    assert delivered[3][1].arrival == unaffected_arrival


def test_carried_route_cost_keeps_previous_share_and_replaces_new_plan() -> None:
    from hartland_sim.loop.delivery_finance import replace_planned_costs
    from hartland_sim.loop.routes import DeliveryState

    route = road_route()
    line, planned = next(iter(route.rows.line_cost_cents.items()))
    state = DeliveryState(line_cost_cents={line: 1700 + planned})
    other = next(key for key in route.rows.line_cost_cents if key != line)
    state.line_cost_cents[other] = route.rows.line_cost_cents[other]
    result = replace_planned_costs(state, (route,), {line: 1900, other: 150})
    assert result == {line: 3600, other: 150}
    assert state.line_cost_cents == result


def test_warehouse_invoices_use_synthetic_tariffs_only_at_month_close() -> None:
    from hartland_sim.config import WarehouseRate
    from hartland_sim.loop.delivery_finance import warehouse_day
    from hartland_sim.loop.routes import DeliveryState

    state = DeliveryState()
    rates = {"DC-TEST": WarehouseRate(fixed_amount=100, rate_per_case=1.5)}
    codes = {11: "DC-TEST", 22: "DC-TARIFF-PENDING"}
    assert not warehouse_day(state, date(2024, 1, 8), [{"dc_site_id": 11, "cases": 6.25}], codes, rates)
    (invoice,) = warehouse_day(state, date(2024, 1, 31), [{"dc_site_id": 11, "cases": 3.75}], codes, rates)
    assert (invoice["month"], invoice["cases_handled"], invoice["amount"]) == (date(2024, 1, 1), 10, 115)
    assert state.warehouse_cases == {}
    assert not warehouse_day(state, date(2024, 2, 29), [{"dc_site_id": 22, "cases": 5}], codes, {})


def test_warehouse_invoice_rounds_fractional_cases_to_even_halere() -> None:
    from hartland_sim.config import WarehouseRate
    from hartland_sim.loop.delivery_finance import warehouse_day
    from hartland_sim.loop.routes import DeliveryState

    invoices = warehouse_day(
        DeliveryState(),
        date(2024, 2, 29),
        [{"dc_site_id": 11, "cases": 0.050}, {"dc_site_id": 22, "cases": 0.060}],
        {11: "DC-A", 22: "DC-B"},
        {"DC-A": WarehouseRate(100, 8.50), "DC-B": WarehouseRate(200, 9.25)},
    )
    assert [invoice["amount"] for invoice in invoices] == [100.42, 200.56]
