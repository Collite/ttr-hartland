from collections import defaultdict
from datetime import date
from pathlib import Path

import pytest

from hartland_sim.config import Capacity, WorldConfig
from hartland_sim.ids import row_id
from hartland_sim.io.csv_writer import CsvWriter
from hartland_sim.io.delivery_costs import DeliveryCosts
from hartland_sim.loop import build, events
from hartland_sim.loop.dispatch import DayPlayback, play_day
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
from hartland_sim.loop.vrp import PlannedStop, RoutePlan, Vehicle
from hartland_sim.loop.weather import Climate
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


def dispatch_shipment(shipment_id: int, cargo: tuple[PickedCargo, ...], day: date = DAY) -> Shipment:
    venue = DeliveryPoint(shipment_id + 100, 11, (50.0, 15.0), (None, None), 2)
    return Shipment(
        shipment_id,
        shipment_id + 200,
        venue,
        day,
        sum(item.cases for item in cargo),
        sum(item.cases * item.case_weight_kg for item in cargo),
        cargo,
    )


def plan_dispatch_route(vehicle: Vehicle, shipments: tuple[Shipment, ...], *, departure: int = 300) -> RoadRoute:
    depot = (50.0, 15.0)
    stops = tuple(PlannedStop(shipment.shipment_id, departure + 2 * i, False) for i, shipment in enumerate(shipments))
    plan = RoutePlan(vehicle.vehicle_id, stops, 0)
    rendered = render_route(
        shipments[0].planned_day,
        11,
        plan,
        vehicle,
        {shipment.shipment_id: shipment for shipment in shipments},
        departure_minutes=departure,
    )
    return RoadRoute(rendered, vehicle, depot, shipments)


def dispatch_route(vehicle: Vehicle, first_shipment: int, cases: int = 20, *, departure: int = 300) -> RoadRoute:
    shipment = dispatch_shipment(first_shipment, (PickedCargo(first_shipment + 300, cases, 2),))
    return plan_dispatch_route(vehicle, (shipment,), departure=departure)


def play_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    due: tuple[RoadRoute, ...],
    *,
    day: date = DAY,
    vehicles: tuple[Vehicle, ...] = (),
    incident: tuple[RoadRoute, events.EventDraw] | None = None,
) -> DayPlayback:
    terms = DeliveryTerms({}, {}, {}, Fleet({11: vehicles}), {})
    policy = events.EventPolicy(WorldConfig.load().delivery, None, 1, 0.6, 45, True)
    monkeypatch.setattr(
        events.EventPolicy,
        "route_event",
        lambda self, route, *_: (incident[1], 0) if incident is not None and route is incident[0] else (None, 0),
    )
    with using_master_seed(4237):
        playback = play_day(due, day, terms, policy, Climate.load(), lambda _: 488)
    assert_route_charge_rollups(playback)
    return playback


def assert_route_charge_rollups(playback: DayPlayback) -> None:
    played_ids = {trip.route.rows.route["route_id"] for trip in playback.played}
    assert len(played_ids) == len(playback.played)
    assert set(playback.route_charges) == played_ids
    charge_payable = {
        ident: (charge.carrier_id, charge.charge_halere) for ident, charge in playback.route_charges.items()
    }
    assert charge_payable == playback.payable
    costs = {
        ident: patch["actual_cost"]
        for table, ident, patch in playback.patches
        if table == "route" and "actual_cost" in patch
    }
    assert costs == {ident: cents / 100 for ident, (_, cents) in charge_payable.items()}

    by_line: defaultdict[int, int] = defaultdict(int)
    by_carrier: defaultdict[int, int] = defaultdict(int)
    for charge in playback.route_charges.values():
        by_carrier[charge.carrier_id] += charge.charge_halere
        shares = dict(charge.shares)
        assert sum(shares.values()) == (charge.charge_halere if charge.basis else 0)
        for line, _ in charge.basis:
            by_line[line] += shares.get(line, 0)
    legacy_by_carrier: defaultdict[int, int] = defaultdict(int)
    for carrier, cents in playback.payable.values():
        legacy_by_carrier[carrier] += cents
    assert by_carrier == legacy_by_carrier
    assert by_line == playback.actual_line_cents


def test_played_route_charges_keep_fractional_signed_ties_per_route(monkeypatch: pytest.MonkeyPatch) -> None:
    cargo = (PickedCargo(7, 1.250, 2), PickedCargo(-42, 0.750, 2), PickedCargo(-42, 0.500, 2))
    vehicles = tuple(Vehicle(i, Capacity(120, 900), rate_base=0.01, carrier_id=6) for i in (5, 6))
    due = tuple(
        plan_dispatch_route(vehicle, (dispatch_shipment(i, items),))
        for i, (vehicle, items) in enumerate(zip(vehicles, (cargo, cargo[::-1]), strict=True), start=1)
    )
    playback = play_dispatch(monkeypatch, due)
    ids = {row_id("route", dc=11, day=DAY, vehicle=vehicle.vehicle_id, version=1) for vehicle in vehicles}

    assert playback.payable == {ident: (6, 1) for ident in ids}
    assert playback.actual_line_cents == {-42: 2, 7: 0}
    assert set(playback.route_charges) == ids
    for charge in playback.route_charges.values():
        assert (charge.day, charge.carrier_id, charge.charge_halere) == (DAY, 6, 1)
        assert charge.basis == ((-42, 1250), (7, 1250))
        assert charge.shares == ((-42, 1),)
    assert play_dispatch(monkeypatch, ()).route_charges == {}
    assert set(playback.route_charges) == ids


def test_played_empty_route_retains_charge_without_shares(monkeypatch: pytest.MonkeyPatch) -> None:
    vehicle = Vehicle(5, Capacity(120, 900), rate_base=1, carrier_id=6)
    plan = RoutePlan(vehicle.vehicle_id, (), 0)
    route = RoadRoute(render_route(DAY, 11, plan, vehicle, {}), vehicle, (50.0, 15.0), ())
    playback = play_dispatch(monkeypatch, (route,))
    ident = row_id("route", dc=11, day=DAY, vehicle=5, version=1)

    assert playback.payable == {ident: (6, 100)}
    assert playback.actual_line_cents == {}
    assert set(playback.route_charges) == {ident}
    charge = playback.route_charges[ident]
    assert (charge.day, charge.carrier_id, charge.charge_halere) == (DAY, 6, 100)
    assert charge.basis == charge.shares == ()


@pytest.mark.parametrize("resolution", ["reroute", "swap_carrier", "next_day"])
def test_dispatch_replaces_routes_through_frozen_fields(
    resolution: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    day = date(2024, 1, 31)
    vehicle = Vehicle(5, Capacity(120, 900), rate_base=1, carrier_id=15)
    spare = Vehicle(6, Capacity(120, 900), rate_base=100, carrier_id=16)
    first = dispatch_shipment(1, (PickedCargo(-42, 0.750, 2),), day)
    interrupted = dispatch_shipment(2, (PickedCargo(7, 1.750, 2),), day)
    receiver = plan_dispatch_route(spare, (dispatch_shipment(3, (PickedCargo(303, 20, 2),), day),))
    donor = plan_dispatch_route(vehicle, (first, interrupted))
    due = (donor, receiver) if resolution == "reroute" else (donor,)
    available = (vehicle,) if resolution == "next_day" else (vehicle, spare)
    playback = play_dispatch(
        monkeypatch,
        due,
        day=day,
        vehicles=available,
        incident=(donor, events.EventDraw("breakdown", 2, 25)),
    )

    (case,) = playback.rows["dispatch_case"]
    (event,) = playback.rows["delivery_event"]
    prefix = row_id("route", dc=11, day=day, vehicle=5, version=2)
    old = row_id("route", dc=11, day=day, vehicle=5, version=1)
    assert case["resolution"] == resolution and case["dispatcher_employee_id"] == 488
    assert case["extra_cost"] == (100 if resolution == "swap_carrier" else 0)
    assert event["kind"] == "breakdown" and case["delivery_event_id"] == event["delivery_event_id"]
    assert event["route_id"] == prefix
    route_patch = {
        ident: patch for table, ident, patch in playback.patches if table == "route" and "actual_cost" in patch
    }
    assert route_patch[prefix] == {"actual_km": 0.0, "actual_cost": 1.0}
    assert ("route", old, {"status": "superseded", "superseded_by_route_id": prefix}) in playback.patches
    outcomes = [patch for table, ident, patch in playback.patches if table == "shipment" and ident == 2]
    current_stops = [stop for trip in playback.played for stop in trip.stops]
    assert len({stop.shipment.shipment_id for stop in current_stops}) == len(current_stops)
    assert all(
        trip.route.rows.route["route_id"] == stop.planned["route_id"] for trip in playback.played for stop in trip.stops
    )

    payable = {prefix: (15, 100)}
    daily_cents = {-42: 30, 7: 70}
    if resolution == "next_day":
        assert playback.carried == [interrupted]
        assert outcomes == [{"status": "rescheduled", "otif": None}]
    else:
        replacement = row_id("route", dc=11, day=day, vehicle=6, version=2 if resolution == "reroute" else 1)
        payable[replacement] = (16, 10_000)
        assert outcomes[0]["status"] == "delivered"
        assert outcomes[0]["delivered_at"] >= case["closed_at"]
        if resolution == "reroute":
            daily_cents.update({7: 875, 303: 9195})
        else:
            daily_cents[7] = 10_070
    assert playback.payable == payable
    assert playback.actual_line_cents == daily_cents

    assert set(playback.route_charges) == set(payable)
    charge = playback.route_charges[prefix]
    assert (charge.day, charge.carrier_id, charge.charge_halere) == (day, 15, 100)
    assert charge.basis == ((-42, 750), (7, 1750))
    assert charge.shares == ((-42, 30), (7, 70))
    if resolution == "next_day":
        state = DeliveryState()
        state.carry(day, playback.carried)
        following_day = date(2024, 2, 1)
        (carried,) = state.shipments[following_day]
        assert (carried.original_day, carried.shipment_id) == (day, interrupted.shipment_id)
        following = play_dispatch(monkeypatch, (plan_dispatch_route(spare, (carried,)),), day=following_day)
        following_id = row_id("route", dc=11, day=following_day, vehicle=6, version=1)
        assert set(following.route_charges) == {following_id}
        next_charge = following.route_charges[following_id]
        assert (next_charge.day, next_charge.carrier_id, next_charge.charge_halere) == (following_day, 16, 10_000)
        assert next_charge.basis == ((7, 1750),)
        assert next_charge.shares == ((7, 10_000),)
    else:
        resumed = playback.route_charges[replacement]
        assert (resumed.day, resumed.carrier_id, resumed.charge_halere) == (day, 16, 10_000)
        if resolution == "reroute":
            assert resumed.basis == ((7, 1750), (303, 20_000))
            assert resumed.shares == ((7, 805), (303, 9195))
        else:
            assert resumed.basis == ((7, 1750),)
            assert resumed.shares == ((7, 10_000),)


def test_no_show_captures_zero_against_interrupted_cargo(monkeypatch: pytest.MonkeyPatch) -> None:
    vehicle = Vehicle(5, Capacity(120, 900), rate_base=1, carrier_id=15)
    donor = dispatch_route(vehicle, 1)
    playback = play_dispatch(
        monkeypatch,
        (donor,),
        vehicles=(vehicle,),
        incident=(donor, events.EventDraw("no_show", 1, 25)),
    )
    prefix = row_id("route", dc=11, day=DAY, vehicle=5, version=2)
    assert donor.rows.route["planned_cost"] == 1
    assert playback.carried == list(donor.shipments)
    assert playback.payable == {prefix: (15, 0)}
    assert playback.actual_line_cents == {301: 0}
    assert set(playback.route_charges) == {prefix}
    charge = playback.route_charges[prefix]
    assert (charge.day, charge.carrier_id, charge.charge_halere) == (DAY, 15, 0)
    assert charge.basis == ((301, 20_000),)
    assert charge.shares == ()


@pytest.mark.parametrize(("kind", "delivered"), [("refused", 0), ("short_picked", 1.250)])
def test_partial_stop_retains_full_picked_charge_basis(
    kind: str, delivered: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    vehicle = Vehicle(5, Capacity(120, 900), rate_base=1, carrier_id=15)
    donor = plan_dispatch_route(vehicle, (dispatch_shipment(1, (PickedCargo(301, 2.500, 2),)),))
    playback = play_dispatch(monkeypatch, (donor,), incident=(donor, events.EventDraw(kind, 1, 25)))
    (case,) = playback.rows["dispatch_case"]
    (trip,) = playback.played
    (stop,) = trip.stops
    ident = row_id("route", dc=11, day=DAY, vehicle=5, version=1)
    outcomes = [patch for table, key, patch in playback.patches if table == "shipment" and key == 1]

    assert case["resolution"] == "partial" and case["dispatcher_employee_id"] == 488
    assert stop.delivered_cases == delivered
    assert outcomes == [
        {
            "delivered_at": stop.arrival if delivered else None,
            "status": "partial" if delivered else "failed",
            "otif": False,
        }
    ]
    assert not playback.rows["route"]
    assert playback.payable == {ident: (15, 100)}
    assert playback.actual_line_cents == {301: 100}
    assert set(playback.route_charges) == {ident}
    charge = playback.route_charges[ident]
    assert (charge.day, charge.carrier_id, charge.charge_halere) == (DAY, 15, 100)
    assert charge.basis == ((301, 2500),)
    assert charge.shares == ((301, 100),)


@pytest.mark.parametrize("second_resolution", ["reroute", "swap_carrier"])
def test_second_dispatch_preserves_per_shipment_handoff_times(
    second_resolution: str, monkeypatch: pytest.MonkeyPatch
) -> None:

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

    route = road_route()
    line, planned = next(iter(route.rows.line_cost_cents.items()))
    future = plan_dispatch_route(route.vehicle, (dispatch_shipment(99, (PickedCargo(999, 1, 2),), date(2024, 1, 9)),))
    state = DeliveryState(
        line_cost_cents={line: 1700 + planned, **future.rows.line_cost_cents},
        road_routes={date(2024, 1, 9): [future]},
    )
    other = next(key for key in route.rows.line_cost_cents if key != line)
    state.line_cost_cents[other] = route.rows.line_cost_cents[other]
    result = replace_planned_costs(state, (route,), {line: 1900, other: 150})
    assert result == {line: 3600, other: 150}
    assert state.line_cost_cents == {**result, 999: 10_000}


def test_warehouse_invoices_use_synthetic_tariffs_only_at_month_close() -> None:
    from hartland_sim.config import WarehouseRate
    from hartland_sim.loop.delivery_finance import warehouse_day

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

    invoices = warehouse_day(
        DeliveryState(),
        date(2024, 2, 29),
        [{"dc_site_id": 11, "cases": 0.050}, {"dc_site_id": 22, "cases": 0.060}],
        {11: "DC-A", 22: "DC-B"},
        {"DC-A": WarehouseRate(100, 8.50), "DC-B": WarehouseRate(200, 9.25)},
    )
    assert [invoice["amount"] for invoice in invoices] == [100.42, 200.56]
