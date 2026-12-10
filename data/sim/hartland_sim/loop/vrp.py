"""Distances and routing for the offline delivery planner."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from math import atan2, cos, isfinite, radians

import numpy as np
from numpy.typing import NDArray

from hartland_sim.config import Capacity
from hartland_sim.rng import rng

EARTH_RADIUS_KM = 6371.0088
ROAD_FACTOR = 1.3
AVERAGE_SPEED_KMH = 50.0
DEPARTURE_MINUTES = 300
MAX_MATRIX_STOPS = 400


def road_distances(coordinates: Sequence[tuple[float, float]]) -> NDArray[np.float64]:
    """The symmetric road-km matrix estimated from the locations' (latitude, longitude)."""
    points = np.asarray(coordinates, dtype=np.float64).reshape(-1, 2)
    if not np.all(np.isfinite(points) & (np.abs(points) <= (90, 180))):
        raise ValueError("route coordinates must be finite latitudes and longitudes")
    lat, lon = np.radians(points).T
    delta_lat = lat[:, None] - lat
    delta_lon = lon[:, None] - lon
    chord = np.sin(delta_lat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin(delta_lon / 2) ** 2
    return np.asarray(2 * EARTH_RADIUS_KM * ROAD_FACTOR * np.arcsin(np.sqrt(np.clip(chord, 0, 1))))


def travel_minutes(road_km: float, unloading_minutes: int, *, speed_kmh: float = AVERAGE_SPEED_KMH) -> float:
    """Minutes driving a road leg and unloading its stop at the synthetic planning speed."""
    if not isfinite(speed_kmh) or speed_kmh <= 0:
        raise ValueError("route planning speed must be positive")
    return 60 * road_km / speed_kmh + unloading_minutes


@dataclass(frozen=True, slots=True)
class Stop:
    shipment_id: int
    coordinates: tuple[float, float]
    cases: float
    weight_kg: float
    window: tuple[int | None, int | None]  # minutes after midnight
    unloading_minutes: int


@dataclass(frozen=True, slots=True)
class Vehicle:
    vehicle_id: int
    capacity: Capacity
    rate_base: float = 0.0
    rate_per_km: float = 0.0
    rate_per_stop: float = 0.0
    carrier_id: int | None = None

    def route_cost(self, road_km: float, stops: int) -> float:
        return self.rate_base + road_km * self.rate_per_km + stops * self.rate_per_stop


@dataclass(frozen=True, slots=True)
class PlannedStop:
    shipment_id: int
    arrival_minutes: float
    window_missed: bool


@dataclass(frozen=True, slots=True)
class RoutePlan:
    vehicle_id: int
    stops: tuple[PlannedStop, ...]
    road_km: float


@dataclass(frozen=True, slots=True)
class Plan:
    routes: tuple[RoutePlan, ...]
    unassigned: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Load:
    stops: tuple[int, ...]
    cases: float
    weight_kg: float

    def fits(self, capacity: Capacity) -> bool:
        return self.cases <= capacity.cases + 1e-8 and self.weight_kg <= capacity.kg + 1e-8


def _end_at(path: tuple[int, ...], stop: int) -> tuple[int, ...]:
    if path[-1] == stop:
        return path
    if path[0] == stop:
        return path[::-1]
    return ()


@dataclass(frozen=True, slots=True)
class _Geometry:
    stops: tuple[Stop, ...]
    km: NDArray[np.float64]
    departure: float
    drive_per_km: float

    def schedule(self, path: tuple[int, ...], *, require_windows: bool = True) -> tuple[PlannedStop, ...] | None:
        elapsed = float(self.departure)
        last = 0
        planned = []
        for node in path:
            stop = self.stops[node - 1]
            elapsed += float(self.km[last, node]) * self.drive_per_km
            first, final = stop.window
            if first is not None:
                elapsed = max(elapsed, first)
            missed = final is not None and elapsed > final
            if require_windows and missed:
                return None
            planned.append(PlannedStop(stop.shipment_id, elapsed, missed))
            elapsed += stop.unloading_minutes
            last = node
        return tuple(planned)

    def distance(self, path: tuple[int, ...]) -> float:
        return sum(float(self.km[a, b]) for a, b in zip((0, *path), (*path, 0), strict=True))

    def improve(self, path: tuple[int, ...]) -> tuple[int, ...]:
        for first in range(len(path) - 1):
            for last in range(first + 1, len(path)):
                before = path[first - 1] if first else 0
                after = path[last + 1] if last + 1 < len(path) else 0
                a, b = path[first], path[last]
                if self.km[before, b] + self.km[a, after] >= self.km[before, a] + self.km[b, after] - 1e-8:
                    continue
                switched = (*path[:first], *reversed(path[first : last + 1]), *path[last + 1 :])
                if self.schedule(switched) is not None:
                    path = switched
        return path


def _consolidate(geometry: _Geometry, capacities: tuple[Capacity, ...], dc: int, day: date) -> list[_Load]:
    loads = {i: _Load((i,), stop.cases, stop.weight_kg) for i, stop in enumerate(geometry.stops, start=1)}
    group = list(range(len(loads) + 1))
    left, right = np.triu_indices(len(loads), k=1)
    left, right = left + 1, right + 1  # the matrix's zero is the depot
    km = geometry.km
    savings = km[0, left] + km[0, right] - km[left, right]
    order = np.lexsort((rng("route", dc, day).random(savings.size), -savings))
    for i, j in zip(left[order].tolist(), right[order].tolist(), strict=True):
        a, b = group[i], group[j]
        if a == b:
            continue
        one, two = loads[a], loads[b]
        tail, head = _end_at(one.stops, i), _end_at(two.stops, j)
        if not tail or not head:
            continue
        candidate = _Load((*tail, *reversed(head)), one.cases + two.cases, one.weight_kg + two.weight_kg)
        if not any(candidate.fits(capacity) for capacity in capacities):
            continue
        path = candidate.stops
        if geometry.schedule(path) is None:
            path = path[::-1]
            if geometry.schedule(path) is None:
                continue
        loads[a] = _Load(path, candidate.cases, candidate.weight_kg)
        del loads[b]
        for node in two.stops:
            group[node] = a
    return list(loads.values())


def _assign(loads: Sequence[_Load], distances: Sequence[float], vehicles: Sequence[Vehicle]) -> dict[int, int]:
    """Assign as many loads as possible, preferring the cheapest eligible vehicles."""
    options = []
    for load, distance in zip(loads, distances, strict=True):
        eligible = (i for i, vehicle in enumerate(vehicles) if load.fits(vehicle.capacity))
        options.append(sorted(eligible, key=lambda i: vehicles[i].route_cost(distance, len(load.stops))))
    assigned: dict[int, int] = {}  # vehicle index -> load index

    def use(load: int, tried: set[int]) -> bool:
        for vehicle in options[load]:
            if vehicle not in tried and vehicle not in assigned:
                assigned[vehicle] = load
                return True
        for vehicle in options[load]:
            if vehicle not in tried:
                tried.add(vehicle)
                if use(assigned[vehicle], tried):
                    assigned[vehicle] = load
                    return True
        return False

    for index in sorted(range(len(loads)), key=lambda i: (len(options[i]), -loads[i].cases, -loads[i].weight_kg)):
        use(index, set())
    return assigned


def plan_in_order(
    depot: tuple[float, float], stops: Sequence[Stop], vehicle: Vehicle, departure_minutes: float
) -> RoutePlan | None:
    """Check a dispatch amendment without reordering stops already on the plan."""
    ordered = tuple(stops)
    if not _Load(tuple(range(len(ordered))), sum(s.cases for s in ordered), sum(s.weight_kg for s in ordered)).fits(
        vehicle.capacity
    ):
        return None
    matrix = road_distances([depot, *(stop.coordinates for stop in ordered)])
    geometry = _Geometry(ordered, matrix, departure_minutes, travel_minutes(1, 0))
    path = tuple(range(1, len(ordered) + 1))
    arrival = geometry.schedule(path)
    return RoutePlan(vehicle.vehicle_id, arrival, geometry.distance(path)) if arrival is not None else None


def plan_routes(
    depot: tuple[float, float],
    stops: Sequence[Stop],
    vehicles: Sequence[Vehicle],
    *,
    dc_site_id: int,
    day: date,
    departure_minutes: int = DEPARTURE_MINUTES,
    speed_kmh: float = AVERAGE_SPEED_KMH,
) -> Plan:
    """Build deterministic savings routes, retaining shipments that the fleet cannot carry."""
    ordered = tuple(sorted(stops, key=lambda stop: stop.shipment_id))
    if len({stop.shipment_id for stop in ordered}) != len(ordered):
        raise ValueError("a shipment occurs more than once in the route inputs")
    if len({vehicle.vehicle_id for vehicle in vehicles}) != len(vehicles):
        raise ValueError("a vehicle occurs more than once in the route inputs")
    if not ordered or not vehicles:
        return Plan((), tuple(stop.shipment_id for stop in ordered))
    for stop in ordered:
        first, final = stop.window
        if first is not None and final is not None and first > final:
            raise ValueError(f"shipment {stop.shipment_id} has a reversed time window")
        if not all(isfinite(qty) and qty >= 0 for qty in (stop.cases, stop.weight_kg, stop.unloading_minutes)):
            raise ValueError(f"shipment {stop.shipment_id} has invalid load or unloading time")
    drive_per_km = travel_minutes(1, 0, speed_kmh=speed_kmh)
    capacities = tuple(dict.fromkeys(vehicle.capacity for vehicle in vehicles))
    groups = _regions(depot, ordered)
    loads, distances, schedules = [], [], []
    for group in groups:
        geometry = _Geometry(
            group, road_distances([depot, *(stop.coordinates for stop in group)]), departure_minutes, drive_per_km
        )
        for load in _consolidate(geometry, capacities, dc_site_id, day):
            path = geometry.improve(load.stops)
            arrivals = geometry.schedule(path, require_windows=False)
            assert arrivals is not None
            loads.append(load)
            distances.append(geometry.distance(path))
            schedules.append(arrivals)
    allocated = _assign(loads, distances, vehicles)
    routes = [
        RoutePlan(vehicles[vehicle].vehicle_id, schedules[load], distances[load])
        for vehicle, load in sorted(allocated.items())
    ]
    routed = {stop.shipment_id for route in routes for stop in route.stops}
    return Plan(tuple(routes), tuple(stop.shipment_id for stop in ordered if stop.shipment_id not in routed))


def _regions(depot: tuple[float, float], stops: tuple[Stop, ...]) -> list[tuple[Stop, ...]]:
    """Keep large batches within the matrix limit using a sweep around the depot."""
    if len(stops) <= MAX_MATRIX_STOPS:
        return [stops]
    lat, lon = depot
    longitude_scale = cos(radians(lat))
    swept = sorted(stops, key=lambda s: atan2(s.coordinates[0] - lat, (s.coordinates[1] - lon) * longitude_scale))
    return [tuple(swept[i : i + MAX_MATRIX_STOPS]) for i in range(0, len(swept), MAX_MATRIX_STOPS)]
