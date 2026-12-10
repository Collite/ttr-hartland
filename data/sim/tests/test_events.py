from datetime import date
from pathlib import Path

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
