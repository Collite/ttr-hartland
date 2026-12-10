"""Play the planned road routes on their delivery day (G3 S3.3)."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, time, timedelta

from hartland_sim.loop.routes import RoadRoute, Shipment
from hartland_sim.loop.vrp import road_distances, travel_minutes
from hartland_sim.rng import rng
from hartland_sim.setup.rows import Row

TRAVEL_SIGMA = 0.15
FALLBACK_MINUTES = 60


@dataclass(frozen=True, slots=True)
class StopOutcome:
    planned: Row
    shipment: Shipment
    arrival: datetime
    departure: datetime
    delivered_cases: float
    on_time: bool

    @property
    def otif(self) -> bool:
        return self.on_time and self.delivered_cases == self.shipment.cases


@dataclass(frozen=True, slots=True)
class PlayedRoute:
    route: RoadRoute
    stops: tuple[StopOutcome, ...]
    actual_km: float

    def outcomes(self) -> Iterator[tuple[str, int, Row]]:
        yield "route", self.route.rows.route["route_id"], {"actual_km": self.actual_km, "status": "done"}
        for stop in self.stops:
            status = "delivered" if stop.on_time else "late"
            yield "route_stop", stop.planned["route_stop_id"], {"actual_arrival": stop.arrival, "status": status}
            yield (
                "shipment",
                stop.shipment.shipment_id,
                {"delivered_at": stop.arrival, "status": "delivered", "otif": stop.otif},
            )


def play_route(route: RoadRoute, *, delays: Mapping[int, float] | None = None) -> PlayedRoute:
    """Use the frozen route and service stream; arrival respects each stop's opening time."""
    planned = route.rows.route
    points = [route.depot]
    for shipment in route.shipments:
        coordinates = shipment.point.coordinates
        if coordinates is None:
            raise ValueError(f"routed shipment {shipment.shipment_id} has no coordinates")
        points.append(coordinates)
    km = road_distances(points)
    left: datetime = planned["planned_departure"]
    outcomes: list[StopOutcome] = []
    for seq, (stop, shipment) in enumerate(zip(route.rows.stops, route.shipments, strict=True), start=1):
        draw = rng("route", planned["route_id"], seq)
        drive_noise, service_noise = draw.lognormal(-(TRAVEL_SIGMA**2) / 2, TRAVEL_SIGMA, size=2)
        drive = travel_minutes(float(km[seq - 1, seq]), 0) * drive_noise
        at = left + timedelta(minutes=float(drive) + (delays.get(seq, 0.0) if delays is not None else 0.0))
        opens, closes = shipment.point.window
        planned_arrival: datetime = stop["planned_arrival"]
        if opens is not None:
            at = max(at, datetime.combine(planned_arrival.date(), time.fromisoformat(opens), planned_arrival.tzinfo))
        limit = (
            datetime.combine(planned_arrival.date(), time.fromisoformat(closes), planned_arrival.tzinfo)
            if closes is not None
            else planned_arrival + timedelta(minutes=FALLBACK_MINUTES)
        )
        left = at + timedelta(minutes=float(shipment.point.unloading_minutes * service_noise))
        outcomes.append(StopOutcome(stop, shipment, at, left, shipment.cases, at <= limit))
    total_km = sum(float(km[i - 1, i]) for i in range(1, len(points))) + float(km[-1, 0])
    return PlayedRoute(route, tuple(outcomes), round(total_km, 1))
