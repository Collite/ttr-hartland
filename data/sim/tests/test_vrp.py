import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from hartland_sim.config import Capacity
from hartland_sim.loop.vrp import Stop, Vehicle, plan_routes, road_distances, travel_minutes

DAY = date(2024, 1, 5)


def district_centroid(reference: Path, code: str) -> tuple[float, float]:
    """Area-weighted (lat, lon) from the committed GeoJSON, subtracting holes."""
    features = json.loads((reference / "osm" / "okres-boundaries.geojson").read_text(encoding="utf-8"))["features"]
    (feature,) = [f for f in features if f["properties"]["code"] == code]
    geometry = feature["geometry"]
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    total = lat = lon = 0.0
    for polygon in polygons:
        for hole, ring in enumerate(polygon):
            a = x = y = 0.0
            for (x1, y1), (x2, y2) in zip(ring, ring[1:], strict=False):
                cross = x1 * y2 - x2 * y1
                a += cross
                x += (x1 + x2) * cross
                y += (y1 + y2) * cross
            area = abs(a) if hole == 0 else -abs(a)
            total += area
            lon += area * x / (3 * a)
            lat += area * y / (3 * a)
    return lat / total, lon / total


def test_road_matrix_matches_the_district_centroid_reference_and_is_symmetric(ref: Path) -> None:
    jirny = district_centroid(ref, "CZ0209")
    brno = district_centroid(ref, "CZ0642")
    matrix = road_distances([jirny, brno, jirny])
    assert matrix.shape == (3, 3)
    assert np.array_equal(matrix, matrix.T)
    assert np.array_equal(matrix.diagonal(), np.zeros(3))
    assert matrix[0, 2] == 0
    # The centroid differences are about 95 km north/south and 138 km east/west at 50° N.
    assert matrix[0, 1] == pytest.approx(218, rel=0.05)


def test_travel_minutes_use_synthetic_speed_and_the_destination_service_time() -> None:
    assert travel_minutes(25, 10) == 40
    assert travel_minutes(25, 45, speed_kmh=60) == 70
    assert travel_minutes(0, 2) == 2
    with pytest.raises(ValueError, match="positive"):
        travel_minutes(25, 10, speed_kmh=0)


def test_the_ten_stop_plan_is_feasible_near_optimal_and_byte_stable() -> None:
    fixture = yaml.safe_load((Path(__file__).parent / "fixtures" / "vrp-10.yaml").read_text(encoding="utf-8"))
    vehicles = [Vehicle(v["id"], Capacity(v["cases"], v["kg"])) for v in fixture["vehicles"]]
    stops = [
        Stop(s["id"], tuple(s["coordinates"]), s["cases"], s["kg"], tuple(s["window"]), s["unload"])
        for s in fixture["stops"]
    ]
    depot = tuple(fixture["depot"])
    plan = plan_routes(depot, stops, vehicles, dc_site_id=7, day=DAY)
    repeat = plan_routes(depot, list(reversed(stops)), vehicles, dc_site_id=7, day=DAY)
    assert json.dumps(asdict(plan), sort_keys=True).encode() == json.dumps(asdict(repeat), sort_keys=True).encode()
    assert plan.unassigned == ()
    assert sorted(stop.shipment_id for route in plan.routes for stop in route.stops) == list(range(1, 11))
    assert sum(route.road_km for route in plan.routes) == pytest.approx(fixture["optimal_road_km"], rel=0.1)
    assert len({route.vehicle_id for route in plan.routes}) == len(vehicles)
    for route in plan.routes:
        capacity = next(v.capacity for v in vehicles if v.vehicle_id == route.vehicle_id)
        assigned = [stops[item.shipment_id - 1] for item in route.stops]
        assert sum(stop.cases for stop in assigned) <= capacity.cases
        assert sum(stop.weight_kg for stop in assigned) <= capacity.kg
        for item, stop in zip(route.stops, assigned, strict=True):
            first, last = stop.window
            assert first is not None and last is not None
            assert first <= item.arrival_minutes <= last
            assert not item.window_missed


def test_impossible_window_is_flagged_and_excess_load_stays_visible() -> None:
    depot = (50.0, 15.0)
    stops = [Stop(1, (50.0, 15.1), 2, 20, (60, 120), 5), Stop(2, depot, 10, 100, (None, None), 5)]
    result = plan_routes(depot, stops, [Vehicle(50, Capacity(5, 50))], dc_site_id=7, day=DAY)
    (route,) = result.routes
    (planned,) = route.stops
    assert planned.shipment_id == 1 and planned.window_missed
    assert result.unassigned == (2,)


def test_routes_choose_the_cheapest_eligible_vehicle_for_their_distance() -> None:
    depot = (50.0, 15.0)
    high_base = Vehicle(50, Capacity(50, 500), rate_base=300, rate_per_km=10, rate_per_stop=1)
    low_base = Vehicle(51, Capacity(50, 500), rate_base=100, rate_per_km=40, rate_per_stop=1)
    undersized = Vehicle(52, Capacity(2, 20))
    vehicles = [high_base, undersized, low_base]

    def vehicle_at(east: float) -> int:
        stops = [Stop(1, (50.0, east), 3, 30, (None, None), 5)]
        (route,) = plan_routes(depot, stops, vehicles, dc_site_id=7, day=DAY).routes
        return route.vehicle_id

    assert vehicle_at(15.005) == low_base.vehicle_id
    assert vehicle_at(15.1) == high_base.vehicle_id
