"""Play the planned road routes on their delivery day (G3 S3.3)."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from hartland_sim.config import Delivery, StoriesConfig
from hartland_sim.loop.routes import DeliveryTerms, RoadRoute, Shipment
from hartland_sim.loop.vrp import road_distances, travel_minutes
from hartland_sim.loop.weather import Climate
from hartland_sim.rng import rng
from hartland_sim.setup.rows import Row

TRAVEL_SIGMA = 0.15
FALLBACK_MINUTES = 60


@dataclass(frozen=True, slots=True)
class EventDraw:
    kind: str
    seq: int
    minutes_lost: int


@dataclass(frozen=True, slots=True)
class EventPolicy:
    config: Delivery
    monday_carrier: int | None
    story_weekday: int
    late_share: float
    late_minutes: int
    severe_story: bool

    @classmethod
    def of(cls, config: Delivery, stories: StoriesConfig, terms: DeliveryTerms) -> "EventPolicy":
        monday = stories.anomaly("A-4")
        params = monday.parameters
        carrier = None
        if monday.enabled:
            roster = terms.carriers_by_dc_code[params["dc"]]
            rank = int(params["carrier_rank"])
            if rank < 1 or rank > len(roster):
                raise ValueError(f"A-4 carrier rank {rank} outside the {params['dc']} roster")
            carrier = roster[rank - 1]
        return cls(
            config,
            carrier,
            int(params["weekday"]),
            float(params["late_share"]),
            int(params["late_minutes"]),
            stories.anomaly("A-5").enabled,
        )

    def draw(self, route_id: int, stop_count: int, *, monday: bool, severe: bool) -> EventDraw | None:
        knobs = self.config.events
        multiplier = knobs.severe_multiplier if severe else knobs.monday_multiplier if monday else 1
        draw = rng("event", route_id)
        if draw.random() >= self.config.events_per_route_day * multiplier:
            return None
        kinds, weights = zip(*knobs.kind_weights.items(), strict=True)
        kind = (
            "weather" if severe and draw.random() < knobs.severe_weather_share else str(draw.choice(kinds, p=weights))
        )
        seq = 1 if kind == "no_show" else int(draw.integers(1, stop_count + 1))
        return EventDraw(kind, seq, int(draw.integers(20, 61)))

    def route_event(
        self, route: RoadRoute, day: date, terms: DeliveryTerms, climate: Climate
    ) -> tuple[EventDraw | None, int]:
        route_id: int = route.rows.route["route_id"]
        monday = self.monday_carrier is not None and route.vehicle.carrier_id == self.monday_carrier
        monday = monday and day.isoweekday() == self.story_weekday
        regions = (terms.point_regions.get(shipment.point.delivery_point_id) for shipment in route.shipments)
        severe = self.severe_story and any(region is not None and (region, day) in climate.severe for region in regions)
        # A-4's visible lateness is a route outcome even on Mondays without an incident report.
        story_delay = (
            self.late_minutes if monday and rng("event", route_id, "story-lateness").random() < self.late_share else 0
        )
        return self.draw(route_id, len(route.shipments), monday=monday, severe=severe), story_delay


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
            full = stop.delivered_cases == stop.shipment.cases
            stop_status = ("delivered" if stop.on_time else "late") if full else "failed"
            shipment_status = "delivered" if full else "partial" if stop.delivered_cases else "failed"
            yield "route_stop", stop.planned["route_stop_id"], {"actual_arrival": stop.arrival, "status": stop_status}
            yield (
                "shipment",
                stop.shipment.shipment_id,
                {
                    "delivered_at": stop.arrival if stop.delivered_cases else None,
                    "status": shipment_status,
                    "otif": stop.otif,
                },
            )


def play_route(
    route: RoadRoute,
    *,
    delays: Mapping[int, float] | None = None,
    story_delay: int = 0,
    fraction: Mapping[int, float] | None = None,
) -> PlayedRoute:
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
        draw = rng("route", route.noise_route_id if route.noise_route_id is not None else planned["route_id"], seq)
        drive_noise, service_noise = draw.lognormal(-(TRAVEL_SIGMA**2) / 2, TRAVEL_SIGMA, size=2)
        drive = travel_minutes(float(km[seq - 1, seq]), 0) * drive_noise
        at = left + timedelta(minutes=float(drive) + (delays.get(seq, 0.0) if delays is not None else 0.0))
        opens, closes = shipment.point.window
        planned_arrival: datetime = stop["planned_arrival"]
        hold = route.hold_until.get(shipment.shipment_id)
        if hold is not None:
            midnight = datetime.combine(planned_arrival.date(), time.min, planned_arrival.tzinfo)
            at = max(at, midnight + timedelta(minutes=hold))
        if opens is not None:
            at = max(at, datetime.combine(planned_arrival.date(), time.fromisoformat(opens), planned_arrival.tzinfo))
        if seq == 1 and story_delay:
            at = max(at, planned_arrival + timedelta(minutes=story_delay))
        limit = (
            datetime.combine(planned_arrival.date(), time.fromisoformat(closes), planned_arrival.tzinfo)
            if closes is not None
            else planned_arrival + timedelta(minutes=FALLBACK_MINUTES)
        )
        left = at + timedelta(minutes=float(shipment.point.unloading_minutes * service_noise))
        delivered = shipment.cases * (fraction.get(seq, 1.0) if fraction is not None else 1.0)
        on_time = at <= limit and (shipment.original_day is None or shipment.original_day == at.date())
        outcomes.append(StopOutcome(stop, shipment, at, left, delivered, on_time))
    total_km = sum(float(km[i - 1, i]) for i in range(1, len(points))) + float(km[-1, 0])
    return PlayedRoute(route, tuple(outcomes), round(total_km, 1))
