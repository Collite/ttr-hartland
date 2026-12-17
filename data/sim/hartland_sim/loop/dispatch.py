"""Resolve incidents on routed deliveries without changing the outbound planner."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from math import ceil

from hartland_sim.ids import row_id
from hartland_sim.loop.events import EventDraw, EventPolicy, PlayedRoute, play_route
from hartland_sim.loop.pricing import halere
from hartland_sim.loop.routes import DeliveryTerms, RoadRoute, Shipment, _minute, line_cost_breakdown, render_route
from hartland_sim.loop.vrp import Stop, Vehicle, plan_in_order, road_distances
from hartland_sim.loop.weather import Climate
from hartland_sim.setup.rows import Row, Tables, row, tables

SHIFT_END = 18 * 60
TRANSFER_SLACK = 90
BLOCKED_ROUTE = frozenset({"breakdown", "no_show", "road_closure"})


@dataclass(frozen=True, slots=True)
class PlayedRouteCharge:
    """One route version's charge with its picked milli-cases and nonzero shares in haléře."""

    day: date
    carrier_id: int
    charge_halere: int
    basis: tuple[tuple[int, int], ...]
    shares: tuple[tuple[int, int], ...]


@dataclass
class DayPlayback:
    rows: Tables = field(default_factory=tables)
    patches: list[tuple[str, int, Row]] = field(default_factory=list)
    carried: list[Shipment] = field(default_factory=list)
    played: list[PlayedRoute] = field(default_factory=list)
    actual_line_cents: defaultdict[int, int] = field(default_factory=lambda: defaultdict(int))
    payable: dict[int, tuple[int, int]] = field(default_factory=dict)
    route_charges: dict[int, PlayedRouteCharge] = field(default_factory=dict)


@dataclass
class Trip:
    route: RoadRoute
    story_delay: int = 0
    delays: dict[int, float] = field(default_factory=dict)
    fraction: dict[int, float] = field(default_factory=dict)
    stopped: bool = False
    no_show: bool = False
    additional_km: float = 0.0
    interrupted: tuple[Shipment, ...] = ()
    closed_case: Row | None = None
    original_cost: float = 0.0

    @property
    def vehicle_id(self) -> int:
        return self.route.vehicle.vehicle_id

    @property
    def dc(self) -> int:
        return int(self.route.rows.route["dc_site_id"])


def _elapsed(at: datetime) -> float:
    return (at - at.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds() / 60


def _amend(
    route: RoadRoute,
    shipments: tuple[Shipment, ...],
    vehicle: Vehicle,
    *,
    departure: float,
    handoffs: Mapping[int, float] | None = None,
    enforce_shift: bool = True,
) -> RoadRoute | None:
    stops = []
    holds = {}
    for shipment in shipments:
        point = shipment.point
        if point.coordinates is None:
            raise ValueError(f"shipment {shipment.shipment_id} on a route has no coordinates")
        opens, closes = map(_minute, point.window)
        shipment_id = shipment.shipment_id
        hold = route.hold_until.get(shipment_id, 0.0)
        if handoffs is not None:
            hold = max(hold, handoffs.get(shipment_id, 0.0))
        if hold:
            holds[shipment_id] = hold
            opens = max(opens or 0, ceil(hold))
        stops.append(
            Stop(
                shipment.shipment_id,
                point.coordinates,
                shipment.cases,
                shipment.weight_kg,
                (opens, closes),
                point.unloading_minutes,
            )
        )
    scheduled = plan_in_order(route.depot, stops, vehicle, departure)
    if scheduled is None:
        return None
    if (
        enforce_shift
        and scheduled.stops
        and scheduled.stops[-1].arrival_minutes + stops[-1].unloading_minutes > SHIFT_END
    ):
        return None
    plan = route.rows.route
    same_vehicle = route.vehicle.vehicle_id == vehicle.vehicle_id
    version = plan["version"] + 1 if same_vehicle else 1
    rendered = render_route(
        plan["day"],
        plan["dc_site_id"],
        scheduled,
        vehicle,
        {shipment.shipment_id: shipment for shipment in shipments},
        version=version,
        departure_minutes=departure,
    )
    source_id = route.noise_route_id if route.noise_route_id is not None else plan["route_id"]
    return RoadRoute(rendered, vehicle, route.depot, shipments, source_id if same_vehicle else None, holds)


def _register(result: DayPlayback, new: RoadRoute, old: RoadRoute | None = None) -> None:
    result.rows["route"].append(new.rows.route)
    result.rows["route_stop"].extend(new.rows.stops)
    if old is not None:
        result.patches.append(
            (
                "route",
                old.rows.route["route_id"],
                {
                    "status": "superseded",
                    "superseded_by_route_id": new.rows.route["route_id"],
                },
            )
        )
        kept = {shipment.shipment_id for shipment in new.shipments}
        result.patches.extend(
            ("route_stop", stop["route_stop_id"], {"status": "moved"})
            for stop in old.rows.stops
            if stop["shipment_id"] not in kept
        )


def _transfer(
    trip: Trip,
    trips: Sequence[Trip],
    cargo: tuple[Shipment, ...],
    ready: float,
    handoffs: Mapping[int, float],
    result: DayPlayback,
) -> float | None:
    for other in trips:
        if other is trip or other.dc != trip.dc or other.stopped:
            continue
        route = other.route
        if not route.rows.stops:
            continue
        last = _elapsed(route.rows.stops[-1]["planned_arrival"]) + route.shipments[-1].point.unloading_minutes
        if SHIFT_END - max(last, ready) < TRANSFER_SLACK:
            continue
        new = _amend(
            route,
            route.shipments + cargo,
            route.vehicle,
            departure=_elapsed(route.rows.route["planned_departure"]),
            handoffs=handoffs,
        )
        if new is not None:
            _register(result, new, route)
            other.route = new
            return float(new.rows.route["planned_cost"] - route.rows.route["planned_cost"])
    return None


def _reassign(
    trip: Trip,
    trips: list[Trip],
    fleet: Sequence[Vehicle],
    cargo: tuple[Shipment, ...],
    ready: float,
    result: DayPlayback,
) -> tuple[str, float]:
    handoffs = {s.shipment_id: max(ready, trip.route.hold_until.get(s.shipment_id, 0.0)) for s in cargo}
    added_cost = _transfer(trip, trips, cargo, ready, handoffs, result)
    if added_cost is not None:
        return "reroute", added_cost
    on_duty = {other.vehicle_id for other in trips}
    for spare in fleet:
        if spare.vehicle_id in on_duty or spare.carrier_id == trip.route.vehicle.carrier_id:
            continue
        new = _amend(trip.route, cargo, spare, departure=ready, handoffs=handoffs)
        if new is not None:
            _register(result, new)
            trips.append(Trip(new))
            return "swap_carrier", float(new.rows.route["planned_cost"])
    result.carried.extend(cargo)
    result.patches.extend(("shipment", part.shipment_id, {"status": "rescheduled", "otif": None}) for part in cargo)
    return "next_day", 0.0


_NOTES = {
    "reroute": "Zásilky převzala jiná trasa.",
    "swap_carrier": "Zásilky převzal náhradní dopravce.",
    "next_day": "Zásilky se odvezou v dalším provozním dni.",
    "refused": "Zákazník odmítl zásilku. Zásilka se vrací do distribučního centra.",
    "short_picked": "Zásilka byla doručena jen zčásti.",
    "late": "Trasa pokračovala se zpožděním.",
    "weather": "Trasa pokračovala po zdržení kvůli počasí.",
}
_DESCRIPTIONS = {
    "breakdown": "Porucha vozidla přerušila trasu.",
    "no_show": "Dopravce nepřijel k nakládce.",
    "road_closure": "Uzavřená komunikace přerušila trasu.",
    **{kind: _NOTES[kind] for kind in ("refused", "short_picked", "late", "weather")},
}


def _incident(
    trip: Trip,
    event: EventDraw,
    occurred_at: datetime,
    trips: list[Trip],
    terms: DeliveryTerms,
    result: DayPlayback,
    dispatcher: Callable[[int], int],
) -> None:
    plan = trip.route
    ready = _elapsed(occurred_at) + event.minutes_lost
    extra_cost, moved, slipped = 0.0, 0, 0
    if event.kind in BLOCKED_ROUTE:
        split = event.seq - 1
        cargo = plan.shipments[split:]
        resolution, extra_cost = _reassign(trip, trips, terms.fleet.available(trip.dc), cargo, ready, result)
        prefix = _amend(
            plan,
            plan.shipments[:split],
            plan.vehicle,
            departure=_elapsed(plan.rows.route["planned_departure"]),
            enforce_shift=False,
        )
        if prefix is None:
            raise ValueError(
                f"a route prefix no longer fits its existing vehicle and windows: {plan.rows.route['route_id']}"
            )
        _register(result, prefix, plan)
        trip.route, trip.stopped = prefix, True
        trip.interrupted = cargo
        trip.no_show = event.kind == "no_show"
        if not trip.no_show:
            last = prefix.shipments[-1].point.coordinates if prefix.shipments else plan.depot
            incident = cargo[0].point.coordinates
            if last is None or incident is None:
                raise ValueError(f"missing coordinates on interrupted route {plan.rows.route['route_id']}")
            km = road_distances((last, incident, plan.depot))
            trip.additional_km = float(km[0, 1] + km[1, 2] - km[0, 2])
        moved = len(cargo) if resolution != "next_day" else 0
        slipped = len(cargo) if resolution == "next_day" else 0
        note = _NOTES[resolution]
    else:
        resolution, note = "partial", _NOTES[event.kind]
        if event.kind in ("refused", "short_picked"):
            trip.fraction[event.seq] = 0.0 if event.kind == "refused" else 0.5
            slipped = 1
        else:
            trip.delays[event.seq] = float(event.minutes_lost)
    route_id: int = trip.route.rows.route["route_id"]
    event_id = row_id("delivery_event", route=route_id, occurred_at=occurred_at, kind=event.kind)
    event_stop_id = (
        trip.route.rows.stops[event.seq - 1]["route_stop_id"] if event.seq <= len(trip.route.rows.stops) else None
    )
    result.rows["delivery_event"].append(
        row(
            "delivery_event",
            delivery_event_id=event_id,
            route_id=route_id,
            route_stop_id=event_stop_id,
            occurred_at=occurred_at,
            kind=event.kind,
            severity="high" if trip.stopped else "medium",
            description=_DESCRIPTIONS[event.kind],
            reported_by="customer" if event.kind == "refused" else "driver",
        )
    )
    case = row(
        "dispatch_case",
        dispatch_case_id=row_id("dispatch_case", delivery_event=event_id),
        delivery_event_id=event_id,
        opened_at=occurred_at,
        closed_at=occurred_at + timedelta(minutes=event.minutes_lost),
        dispatcher_employee_id=dispatcher(trip.dc),
        resolution=resolution,
        extra_cost=extra_cost,
        stops_moved=moved,
        stops_slipped=slipped,
        note=note,
    )
    result.rows["dispatch_case"].append(case)
    if trip.stopped:
        trip.closed_case = case
        trip.original_cost = float(plan.rows.route["planned_cost"])


def play_day(
    due: Sequence[RoadRoute],
    day: date,
    terms: DeliveryTerms,
    policy: EventPolicy,
    climate: Climate,
    dispatcher: Callable[[int], int],
) -> DayPlayback:
    result = DayPlayback()
    trips = []
    incidents = []
    for route in due:
        event, delay = policy.route_event(route, day, terms, climate)
        trip = Trip(route, story_delay=delay)
        trips.append(trip)
        if event is not None:
            at = (
                route.rows.route["planned_departure"]
                if event.kind == "no_show"
                else play_route(route, story_delay=delay).stops[event.seq - 1].arrival
            )
            incidents.append((at, trip.vehicle_id, trip, event))
    for at, _, trip, event in sorted(incidents, key=lambda item: item[:2]):
        _incident(trip, event, at, trips, terms, result, dispatcher)
    for trip in trips:
        played = play_route(trip.route, delays=trip.delays, story_delay=trip.story_delay, fraction=trip.fraction)
        result.played.append(played)
        result.patches.extend(played.outcomes())
        _charge(result, trip, played)
    return result


def _charge(result: DayPlayback, trip: Trip, played: PlayedRoute) -> None:
    route_id: int = trip.route.rows.route["route_id"]
    vehicle = trip.route.vehicle
    if vehicle.carrier_id is None:
        raise ValueError(f"route {route_id} has no contracted carrier")
    km = round(played.actual_km + trip.additional_km, 1)
    cents = 0 if trip.no_show else halere(vehicle.route_cost(km, len(played.stops)))
    result.patches.append(("route", route_id, {"actual_km": km, "actual_cost": cents / 100}))
    result.payable[route_id] = (vehicle.carrier_id, cents)
    if trip.closed_case is not None:
        extra = halere(trip.closed_case["extra_cost"]) + cents - halere(trip.original_cost)
        trip.closed_case["extra_cost"] = extra / 100
    cargo = [line for shipment in (*trip.route.shipments, *trip.interrupted) for line in shipment.cargo]
    basis, shares = line_cost_breakdown(cargo, cents)
    result.route_charges[route_id] = PlayedRouteCharge(
        day=trip.route.rows.route["day"],
        carrier_id=vehicle.carrier_id,
        charge_halere=cents,
        basis=tuple(sorted(basis.items())),
        shares=tuple(sorted((line, share) for line, share in shares.items() if share)),
    )
    for line, share in shares.items():
        result.actual_line_cents[line] += share
