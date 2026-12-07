"""Step 5 of the day loop: DC picks, replenishment and the stock ledger."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from hartland_sim.ids import row_id
from hartland_sim.loop.pricing import milli
from hartland_sim.setup.rows import Row, row
from hartland_sim.world import World


@dataclass(frozen=True, slots=True)
class PickLine:
    line_id: int
    sku_id: int
    cases: float


@dataclass(frozen=True, slots=True)
class PickOrder:
    delivery_point_id: int
    dc_site_id: int
    released: bool
    lines: tuple[PickLine, ...]


@dataclass(frozen=True, slots=True)
class ShortLine:
    line_id: int
    delivery_point_id: int
    sku_id: int
    dc_site_id: int
    cases: float


@dataclass
class Picks:
    movements: list[Row]
    shorts: list[ShortLine]


def movement(day: date, sku: int, dc: int, kind: str, cases: float, ref_table: str, ref_id: int) -> Row:
    return row(
        "stock_movement",
        stock_movement_id=row_id(
            "stock_movement", ref_table=ref_table, ref_id=ref_id, sku=sku, dc=dc, day=day, kind=kind
        ),
        sku_id=sku,
        dc_site_id=dc,
        day=day,
        kind=kind,
        qty_cases=cases,
        ref_table=ref_table,
        ref_id=ref_id,
    )


def pick_day(world: World, day: date, orders: Sequence[PickOrder], *, write: bool = True) -> Picks:
    """Allocate released orders in placement order. Picks consume their allocation immediately."""
    picked = Picks([], [])
    for order in orders:
        if not order.released:
            continue
        dc = order.dc_site_id
        for line in order.lines:
            sku = line.sku_id
            wanted = milli(line.cases)
            stock = world.stock.get((sku, dc))
            filled = 0
            if stock is not None:
                on_hand = milli(stock.on_hand)
                filled = min(wanted, max(0, on_hand - milli(stock.reserved)))
                stock.on_hand = (on_hand - filled) / 1000
            if filled and write:
                picked.movements.append(
                    movement(day, sku, dc, "pick", -filled / 1000, "sales_order_line", line.line_id)
                )
            if filled < wanted:
                picked.shorts.append(
                    ShortLine(line.line_id, order.delivery_point_id, sku, dc, (wanted - filled) / 1000)
                )
    return picked
