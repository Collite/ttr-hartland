"""Step 5 of the day loop: DC picks, replenishment and the stock ledger."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from hartland_sim.ids import row_id
from hartland_sim.loop.pricing import milli
from hartland_sim.setup.rows import Row, row
from hartland_sim.world import StockBackorder, Stockout, World


@dataclass(frozen=True, slots=True)
class PickLine:
    line_id: int
    sku_id: int
    cases: float
    retryable: bool = True


@dataclass(frozen=True, slots=True)
class PickOrder:
    delivery_point_id: int
    dc_site_id: int
    released: bool
    lines: tuple[PickLine, ...]
    retry_on: date | None = None


@dataclass(frozen=True, slots=True)
class ShortLine:
    line_id: int
    delivery_point_id: int
    sku_id: int
    dc_site_id: int
    cases: float
    retry_on: date | None


@dataclass
class Picks:
    movements: list[Row]
    shorts: list[ShortLine]


def movement(
    day: date, sku: int, dc: int, kind: str, cases: float, ref_table: str, ref_id: int, *, exported_order: bool = True
) -> Row:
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
        ref_table=ref_table if exported_order else None,
        ref_id=ref_id if exported_order else None,
    )


def _pick(world: World, day: date, order: PickOrder, picked: Picks, *, write: bool, exported_order: bool) -> None:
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
                movement(
                    day,
                    sku,
                    dc,
                    "pick",
                    -filled / 1000,
                    "sales_order_line",
                    line.line_id,
                    exported_order=exported_order,
                )
            )
        if filled < wanted:
            retry = order.retry_on if line.retryable else None
            picked.shorts.append(
                ShortLine(line.line_id, order.delivery_point_id, sku, dc, (wanted - filled) / 1000, retry)
            )


def pick_day(world: World, day: date, orders: Sequence[PickOrder], *, write: bool = True) -> Picks:
    """Retry the earlier baskets due today, then allocate released orders in placement order."""
    picked = Picks([], [])
    retries = {item.line_id: item for item in world.stock_backorders.pop(day, [])}
    for item in retries.values():
        line = PickLine(item.line_id, item.episode.sku_id, item.cases)
        retry = PickOrder(item.delivery_point_id, item.episode.dc_site_id, True, (line,))
        _pick(world, day, retry, picked, write=write, exported_order=item.exported_order)
    for order in orders:
        if order.released:
            _pick(world, day, order, picked, write=write, exported_order=write)
    _record_shortages(world, day, picked.shorts, retries, write)
    return picked


def _record_shortages(
    world: World, day: date, shorts: Sequence[ShortLine], retries: dict[int, StockBackorder], write: bool
) -> None:
    short_keys = {(line.sku_id, line.dc_site_id) for line in shorts}
    for key in list(world.stockouts):
        if key not in short_keys or (write and not world.stockouts[key].exported):
            world.stockouts.pop(key).to_day = day
    for line in shorts:
        key = line.sku_id, line.dc_site_id
        episode = world.stockouts.get(key)
        if episode is None:
            episode = world.stockouts[key] = Stockout(*key, day, write)
            world.stockout_history.append(episode)
        prior = retries.get(line.line_id)
        if prior is None or prior.episode is not episode:
            episode.lost_order_lines += 1
        if prior is not None:
            prior.episode.lost_cases = round(prior.episode.lost_cases + line.cases, 3)
        elif line.retry_on is not None:
            world.stock_backorders.setdefault(line.retry_on, []).append(
                StockBackorder(line.line_id, line.delivery_point_id, line.cases, episode, write)
            )
        else:
            episode.lost_cases = round(episode.lost_cases + line.cases, 3)


def stockout_rows(world: World) -> list[Row]:
    return [
        row(
            "stockout",
            stockout_id=row_id("stockout", sku=episode.sku_id, dc=episode.dc_site_id, from_day=episode.from_day),
            sku_id=episode.sku_id,
            dc_site_id=episode.dc_site_id,
            from_day=episode.from_day,
            to_day=episode.to_day,
            lost_order_lines=episode.lost_order_lines,
        )
        for episode in world.stockout_history
        if episode.exported
    ]
