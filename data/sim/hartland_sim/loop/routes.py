"""Shipment preparation and fleet access for the offline delivery planner."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from math import floor, isfinite

from hartland_sim.config import Capacity
from hartland_sim.dates import next_working_day
from hartland_sim.ids import row_id
from hartland_sim.loop.pricing import milli
from hartland_sim.setup.rows import Row, row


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
            point["delivery_point_id"],
            point["dc_site_id"],
            (float(lat), float(lon)) if lat is not None and lon is not None else None,
            (point["time_window_from"], point["time_window_to"]),
            point["unloading_minutes"],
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
