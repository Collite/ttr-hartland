"""Shipment preparation and fleet access for the offline delivery planner."""

from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from math import floor, isfinite
from zoneinfo import ZoneInfo

from hartland_sim.config import Capacity
from hartland_sim.dates import is_working_day, next_working_day
from hartland_sim.ids import row_id
from hartland_sim.loop.pricing import halere, milli
from hartland_sim.loop.vrp import DEPARTURE_MINUTES, RoutePlan, Stop, Vehicle, plan_routes
from hartland_sim.setup.rows import Row, Tables, row, tables


@dataclass(frozen=True, slots=True)
class DeliveryPoint:
    delivery_point_id: int
    dc_site_id: int
    coordinates: tuple[float, float] | None
    window: tuple[str | None, str | None]
    unloading_minutes: int

    @classmethod
    def of(cls, point: Row) -> "DeliveryPoint":
        lat, lon = point["lat"], point["lon"]
        return cls(
            int(point["delivery_point_id"]),
            int(point["dc_site_id"]),
            (float(lat), float(lon)) if lat is not None and lat != "" and lon is not None and lon != "" else None,
            (point["time_window_from"] or None, point["time_window_to"] or None),
            int(point["unloading_minutes"]),
        )


@dataclass(frozen=True, slots=True)
class PickedCargo:
    """The picked cases for an order line and their catalogue weight per case."""

    line_id: int
    cases: float
    case_weight_kg: float


@dataclass(frozen=True, slots=True)
class Shipment:
    shipment_id: int
    sales_order_id: int
    point: DeliveryPoint
    planned_day: date
    cases: float
    weight_kg: float
    cargo: tuple[PickedCargo, ...]
    original_day: date | None = None

    def csv_row(self) -> Row:
        return row(
            "shipment",
            shipment_id=self.shipment_id,
            sales_order_id=self.sales_order_id,
            dc_site_id=self.point.dc_site_id,
            delivery_point_id=self.point.delivery_point_id,
            planned_day=self.planned_day,
            cases=self.cases,
            weight_kg=round(self.weight_kg, 1),
            status="planned",
            delivered_at=None,
            otif=None,
        )


def _loads(cargo: Sequence[PickedCargo], capacity: Capacity) -> Iterator[tuple[PickedCargo, ...]]:
    if capacity.cases <= 0 or capacity.kg <= 0:
        raise ValueError("shipment capacity must be positive in cases and kilograms")
    limit_cases, limit_grams = capacity.cases * 1000, capacity.kg * 1000
    free_cases, free_grams = limit_cases, float(limit_grams)
    load: list[PickedCargo] = []
    for line in cargo:
        weight = line.case_weight_kg  # grams per thousandth of a case
        if not isfinite(line.cases) or line.cases < 0 or not isfinite(weight) or weight <= 0:
            raise ValueError(f"invalid picked quantity or case weight for order line {line.line_id}")
        pending = milli(line.cases)
        while pending:
            fits = min(pending, free_cases, floor((free_grams + 1e-8) / weight))
            if not fits:
                if not load:
                    raise ValueError(f"order line {line.line_id} cannot fit in a vehicle")
                yield tuple(load)
                load = []
                free_cases, free_grams = limit_cases, float(limit_grams)
                continue
            load.append(PickedCargo(line.line_id, fits / 1000, weight))
            pending -= fits
            free_cases -= fits
            free_grams -= fits * weight
    if load:
        yield tuple(load)


def make_shipments(
    order: Row,
    point: DeliveryPoint,
    cargo: Sequence[PickedCargo],
    capacity: Capacity,
    *,
    picked_on: date | None = None,
    first_sequence: int = 1,
) -> list[Shipment]:
    """Split released picked cargo for delivery on the working day after the pick."""
    if order["status"] != "released" or not cargo:
        return []
    if (point.delivery_point_id, point.dc_site_id) != (order["delivery_point_id"], order["dc_site_id"]):
        raise ValueError(f"delivery point or DC does not match order {order['order_no']}")
    ordered: date = order["ordered_on"]
    planned_day = next_working_day(max(ordered, picked_on) if picked_on is not None else ordered)
    return [
        Shipment(
            row_id("shipment", order_no=order["order_no"], seq=sequence),
            order["sales_order_id"],
            point,
            planned_day,
            sum(milli(line.cases) for line in load) / 1000,
            sum(line.cases * line.case_weight_kg for line in load),
            load,
        )
        for sequence, load in enumerate(_loads(cargo, capacity), start=first_sequence)
    ]


@dataclass(frozen=True, slots=True)
class Fleet:
    """The available outbound truck and van roster, assembled from the setup tables."""

    by_dc: Mapping[int, tuple[Vehicle, ...]]

    @classmethod
    def of(cls, carriers: Sequence[Row], vehicles: Sequence[Row]) -> "Fleet":
        contracts = {
            int(carrier["carrier_id"]): carrier for carrier in carriers if carrier["dc_site_id"] not in (None, "")
        }
        grouped: defaultdict[int, list[Vehicle]] = defaultdict(list)
        for vehicle in vehicles:
            contract = contracts.get(int(vehicle["carrier_id"]))
            if contract is None:
                continue
            grouped[int(contract["dc_site_id"])].append(
                Vehicle(
                    int(vehicle["vehicle_id"]),
                    Capacity(int(vehicle["capacity_cases"]), int(vehicle["capacity_kg"])),
                    rate_base=float(contract["rate_base"]),
                    rate_per_km=float(contract["rate_per_km"]),
                    rate_per_stop=float(contract["rate_per_stop"]),
                    carrier_id=int(contract["carrier_id"]),
                )
            )
        return cls({dc: tuple(held) for dc, held in grouped.items()})

    def available(self, dc_site_id: int, *, unavailable: Collection[int] = ()) -> tuple[Vehicle, ...]:
        return tuple(v for v in self.by_dc.get(dc_site_id, ()) if v.vehicle_id not in unavailable)


@dataclass(frozen=True, slots=True)
class RouteRows:
    route: Row
    stops: tuple[Row, ...]
    line_cost_cents: dict[int, int]


@dataclass(frozen=True, slots=True)
class RoadRoute:
    rows: RouteRows
    vehicle: Vehicle
    depot: tuple[float, float]
    shipments: tuple[Shipment, ...]
    noise_route_id: int | None = None
    hold_until: Mapping[int, float] = field(default_factory=dict)


def line_costs(cargo: Sequence[PickedCargo], cents: int) -> dict[int, int]:
    return line_cost_breakdown(cargo, cents)[1]


def line_cost_breakdown(cargo: Sequence[PickedCargo], cents: int) -> tuple[dict[int, int], dict[int, int]]:
    """Return each line's picked milli-cases and its share, including zero shares."""
    by_line: defaultdict[int, int] = defaultdict(int)
    for item in cargo:
        by_line[item.line_id] += milli(item.cases)
    total_cases = sum(by_line.values())
    costs: dict[int, int] = {}
    remainders = []
    for line, cases in by_line.items():
        costs[line], remainder = divmod(cents * cases, total_cases)
        remainders.append((line, remainder))
    missing = cents - sum(costs.values())
    for line, _ in sorted(remainders, key=lambda entry: (-entry[1], entry[0]))[:missing]:
        costs[line] += 1
    return by_line, costs


def render_route(
    day: date,
    dc_site_id: int,
    scheduled: RoutePlan,
    vehicle: Vehicle,
    shipments: Mapping[int, Shipment],
    *,
    version: int = 1,
    departure_minutes: float = DEPARTURE_MINUTES,
) -> RouteRows:
    """Render a route and its planned stops using the frozen delivery tables."""
    if vehicle.carrier_id is None or vehicle.vehicle_id != scheduled.vehicle_id:
        raise ValueError(f"missing carrier or vehicle for planned route {scheduled.vehicle_id}")
    midnight = datetime.combine(day, time.min, tzinfo=ZoneInfo("Europe/Prague"))
    route_id = row_id("route", dc=dc_site_id, day=day, vehicle=vehicle.vehicle_id, version=version)
    distance = round(scheduled.road_km, 1)
    cents = halere(vehicle.route_cost(distance, len(scheduled.stops)))
    route = row(
        "route",
        route_id=route_id,
        dc_site_id=dc_site_id,
        day=day,
        carrier_id=vehicle.carrier_id,
        vehicle_id=vehicle.vehicle_id,
        version=version,
        superseded_by_route_id=None,
        planned_departure=midnight + timedelta(minutes=departure_minutes),
        planned_km=distance,
        planned_stops=len(scheduled.stops),
        planned_cost=cents / 100,
        actual_km=None,
        actual_cost=None,
        planner="heuristic",
        status="planned",
    )
    stops: list[Row] = []
    cargo: list[PickedCargo] = []
    for seq, planned in enumerate(scheduled.stops, start=1):
        shipment = shipments[planned.shipment_id]
        if shipment.point.dc_site_id != dc_site_id or shipment.planned_day != day:
            raise ValueError(f"shipment {shipment.shipment_id} belongs to another route day or DC")
        stops.append(
            row(
                "route_stop",
                route_stop_id=row_id("route_stop", route=route_id, seq=seq),
                route_id=route_id,
                seq=seq,
                shipment_id=shipment.shipment_id,
                delivery_point_id=shipment.point.delivery_point_id,
                planned_arrival=midnight + timedelta(minutes=planned.arrival_minutes),
                window_from=shipment.point.window[0],
                window_to=shipment.point.window[1],
                actual_arrival=None,
                status="planned",
            )
        )
        cargo.extend(shipment.cargo)
    return RouteRows(route, tuple(stops), line_costs(cargo, cents) if cargo else {})


@dataclass(frozen=True, slots=True)
class DeliveryTerms:
    points: Mapping[int, DeliveryPoint]
    depots: Mapping[int, tuple[float, float]]
    weights: Mapping[int, float]
    fleet: Fleet
    capacities: Mapping[int, Capacity]
    point_regions: Mapping[int, str] = field(default_factory=dict)
    carriers_by_dc_code: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    dc_codes: Mapping[int, str] = field(default_factory=dict)

    @classmethod
    def of(cls, reference: Tables) -> "DeliveryTerms":
        fleet = Fleet.of(reference["carrier"], reference["vehicle"])
        regions = {int(region["region_id"]): region["code"] for region in reference["region"]}
        areas = {int(area["area_id"]): regions[int(area["region_id"])] for area in reference["area"]}
        districts = {int(link["okres_id"]): areas[int(link["area_id"])] for link in reference["area_okres"]}
        carriers: defaultdict[int, list[int]] = defaultdict(list)
        for carrier in sorted(reference["carrier"], key=lambda item: item["code"]):
            if carrier["dc_site_id"] not in (None, ""):
                carriers[int(carrier["dc_site_id"])].append(int(carrier["carrier_id"]))
        return cls(
            {point.delivery_point_id: point for point in map(DeliveryPoint.of, reference["delivery_point"])},
            {
                int(site["site_id"]): (float(site["lat"]), float(site["lon"]))
                for site in reference["site"]
                if site["kind"] == "dc"
            },
            {int(sku["sku_id"]): float(sku["case_weight_kg"]) for sku in reference["sku"]},
            fleet,
            {
                dc: max((v.capacity for v in roster), key=lambda c: (c.cases, c.kg))
                for dc, roster in fleet.by_dc.items()
            },
            {
                int(point["delivery_point_id"]): districts[int(point["okres_id"])]
                for point in reference["delivery_point"]
                if point["okres_id"] not in (None, "") and int(point["okres_id"]) in districts
            },
            {site["code"]: tuple(carriers[int(site["site_id"])]) for site in reference["site"] if site["kind"] == "dc"},
            {int(site["site_id"]): site["code"] for site in reference["site"] if site["kind"] == "dc"},
        )


@dataclass
class DeliveryState:
    """The picked shipments waiting for a route and any original orders with an outstanding stock retry."""

    shipments: dict[date, list[Shipment]] = field(default_factory=dict)
    retry_headers: dict[int, Row] = field(default_factory=dict)
    sequences: dict[int, int] = field(default_factory=dict)
    line_cost_cents: dict[int, int] = field(default_factory=dict)
    road_routes: dict[date, list[RoadRoute]] = field(default_factory=dict)
    carrier_payable: dict[int, tuple[int, int]] = field(default_factory=dict)  # route version -> carrier, haléře
    warehouse_cases: dict[int, int] = field(default_factory=dict)  # DC -> picked thousandths of a case this month

    def carry(self, day: date, shipments: Sequence[Shipment]) -> None:
        when = next_working_day(day)
        pending = self.shipments.setdefault(when, [])
        for shipment in shipments:
            pending.append(
                replace(shipment, planned_day=when, original_day=shipment.original_day or shipment.planned_day)
            )


@dataclass
class DeliveryDay:
    rows: Tables = field(default_factory=tables)
    cost_totals: dict[int, int] = field(default_factory=dict)
    route_day: date | None = None
    missing_coordinates: int = 0
    unassigned: int = 0
    missed_windows: int = 0
    road_routes: list[RoadRoute] = field(default_factory=list)
    initial_shipments: int = 0
    geocoded_shipments: int = 0
    geocoded_cases: int = 0
    initial_routed: int = 0
    initial_routed_cases: int = 0
    pending_lines: set[int] = field(default_factory=set)
    new_shipments: list[Shipment] = field(default_factory=list)
    unshipped_status: dict[int, str] = field(default_factory=dict)


def _minute(clock: str | None) -> int | None:
    if clock is None:
        return None
    at = time.fromisoformat(clock)
    return at.hour * 60 + at.minute


def _plan_day(day: date, shipments: Sequence[Shipment], terms: DeliveryTerms, result: DeliveryDay) -> None:
    by_dc: defaultdict[int, list[Stop]] = defaultdict(list)
    for shipment in shipments:
        point = shipment.point
        initial = shipment.original_day is None
        result.initial_shipments += initial
        if point.coordinates is None:
            result.missing_coordinates += initial
            continue
        if initial:
            result.geocoded_shipments += 1
            result.geocoded_cases += milli(shipment.cases)
        by_dc[point.dc_site_id].append(
            Stop(
                shipment.shipment_id,
                point.coordinates,
                shipment.cases,
                shipment.weight_kg,
                (_minute(point.window[0]), _minute(point.window[1])),
                point.unloading_minutes,
            )
        )
    by_id = {shipment.shipment_id: shipment for shipment in shipments}
    for dc, stops in by_dc.items():
        roster = terms.fleet.available(dc)
        by_vehicle = {v.vehicle_id: v for v in roster}
        plan = plan_routes(terms.depots[dc], stops, roster, dc_site_id=dc, day=day)
        result.unassigned += sum(by_id[ident].original_day is None for ident in plan.unassigned)
        for route in plan.routes:
            result.missed_windows += sum(stop.window_missed for stop in route.stops)
            vehicle = by_vehicle[route.vehicle_id]
            rendered = render_route(day, dc, route, vehicle, by_id)
            cargo = tuple(by_id[stop.shipment_id] for stop in route.stops)
            result.road_routes.append(RoadRoute(rendered, vehicle, terms.depots[dc], cargo))
            result.initial_routed += sum(shipment.original_day is None for shipment in cargo)
            result.initial_routed_cases += sum(
                milli(shipment.cases) for shipment in cargo if shipment.original_day is None
            )
            result.rows["route"].append(rendered.route)
            result.rows["route_stop"].extend(rendered.stops)
            for line, cents in rendered.line_cost_cents.items():
                result.cost_totals[line] = result.cost_totals.get(line, 0) + cents


def dispatch(
    day: date,
    state: DeliveryState,
    terms: DeliveryTerms,
    orders_by_line: Mapping[int, Row],
    movements: Sequence[Row],
    pending_retries: Collection[int],
) -> DeliveryDay:
    """Queue every pick against its original order, then plan the next operating day once."""
    result = DeliveryDay()
    headers = {**state.retry_headers, **orders_by_line}
    outbound: dict[int, tuple[Row, list[PickedCargo]]] = {}
    for movement in movements:
        line = movement["ref_id"]
        header = headers.get(line)
        if header is None:
            if line is not None:
                raise ValueError(f"visible stock pick {line} has no retained order")
            continue
        _, cargo = outbound.setdefault(header["sales_order_id"], (header, []))
        cargo.append(PickedCargo(line, -movement["qty_cases"], terms.weights[movement["sku_id"]]))
    for order_id, (header, cargo) in outbound.items():
        point = terms.points[header["delivery_point_id"]]
        sequence = state.sequences.get(order_id, 0)
        made = make_shipments(
            header, point, cargo, terms.capacities[point.dc_site_id], picked_on=day, first_sequence=sequence + 1
        )
        result.new_shipments.extend(made)
        if not made:
            result.unshipped_status.update((item.line_id, header["status"]) for item in cargo)
        state.sequences[order_id] = sequence + len(made)
        for shipment in made:
            state.shipments.setdefault(shipment.planned_day, []).append(shipment)
            result.rows["shipment"].append(shipment.csv_row())
    state.retry_headers = {line: header for line, header in headers.items() if line in pending_retries}
    open_orders = {header["sales_order_id"] for header in state.retry_headers.values()}
    state.sequences = {order: seq for order, seq in state.sequences.items() if order in open_orders}

    tomorrow = day + timedelta(days=1)
    if is_working_day(tomorrow):
        result.route_day = tomorrow
        planned = state.shipments.pop(tomorrow, [])
        _plan_day(tomorrow, planned, terms, result)
        carried = [shipment for shipment in planned if shipment.original_day is not None]
        if carried:
            routed = {shipment.shipment_id for route in result.road_routes for shipment in route.shipments}
            waiting = [shipment for shipment in carried if shipment.shipment_id not in routed]
            if waiting:
                state.carry(tomorrow, waiting)
    for line, cents in result.cost_totals.items():
        state.line_cost_cents[line] = result.cost_totals[line] = state.line_cost_cents.get(line, 0) + cents
    pending = set(state.retry_headers)
    pending.update(
        cargo.line_id for batches in state.shipments.values() for shipment in batches for cargo in shipment.cargo
    )
    pending.update(
        cargo.line_id for road in result.road_routes for shipment in road.shipments for cargo in shipment.cargo
    )
    state.line_cost_cents = {line: cents for line, cents in state.line_cost_cents.items() if line in pending}
    result.pending_lines = pending
    return result
