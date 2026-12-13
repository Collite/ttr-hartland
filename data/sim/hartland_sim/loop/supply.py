"""Step 5 of the day loop: DC picks, replenishment and the stock ledger."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from math import asin, ceil, cos, radians, sin, sqrt

from hartland_sim.config import StoriesConfig, WorldConfig
from hartland_sim.dates import add_months, month_end, next_working_day
from hartland_sim.ids import row_id
from hartland_sim.io.reference import read
from hartland_sim.loop.pricing import milli
from hartland_sim.rng import rng
from hartland_sim.setup.policies import stock_policy_periods
from hartland_sim.setup.portfolio import Sku
from hartland_sim.setup.rows import Row, Tables, row, tables
from hartland_sim.world import (
    InboundArrival,
    InboundCost,
    Purchase,
    PurchaseLine,
    Stock,
    StockBackorder,
    Stockout,
    World,
)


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


PLAN_DAYS = 14


@dataclass(frozen=True)
class Replenishment:
    config: WorldConfig
    skus: Mapping[int, Sku]
    dcs: Mapping[int, str]
    periods: Mapping[tuple[int, int], list[tuple[date, date, int, int]]]
    launch_cover: Mapping[tuple[int, int], float]

    @classmethod
    def of(cls, config: WorldConfig, stories: StoriesConfig, skus: Sequence[Sku]) -> "Replenishment":
        dcs = {row_id("site", code=code): code for code in config.sites.dcs}
        anomaly = stories.anomaly("A-3")
        periods = {
            (sku.sku_id, dc): stock_policy_periods(sku, code, config, anomaly)
            for sku in skus
            for dc, code in dcs.items()
        }
        launch = stories.anomaly("A-2")
        params = launch.parameters
        launch_cover = {
            (sku.sku_id, dc): 7 * float(params["initial_cover_weeks"])
            for sku in skus
            for dc, code in dcs.items()
            if launch.enabled
            and (sku.code, sku.launched_on, code) == (params["sku"], params["launched_on"], params["dc"])
        }
        return cls(config, {sku.sku_id: sku for sku in skus}, dcs, periods, launch_cover)

    def cover(self, key: tuple[int, int], day: date) -> tuple[int, int] | None:
        return next(((low, high) for first, last, low, high in self.periods[key] if first <= day <= last), None)


def plan_weights(day: date) -> tuple[tuple[date, float], ...]:
    start = day + timedelta(days=1)
    end = month_end(start)
    days = min(PLAN_DAYS, (end - start).days + 1)
    weights = [(start.replace(day=1), days / end.day)]
    if days < PLAN_DAYS:
        next_month = end + timedelta(days=1)
        weights.append((next_month, (PLAN_DAYS - days) / month_end(next_month).day))
    return tuple(weights)


def fortnight_plan(world: World, key: tuple[int, int], weights: Sequence[tuple[date, float]]) -> float:
    return sum(world.stock_plan.get(month, {}).get(key, 0.0) * fraction for month, fraction in weights)


def launch_stock(world: World, terms: Replenishment, day: date, *, write: bool = True) -> list[Row]:
    """Place opening stock for a newly listed SKU and record the introduction in the ledger."""
    movements = []
    weights = plan_weights(day)
    for key in terms.periods:
        sku, dc = key
        if terms.skus[sku].launched_on != day or key in world.stock:
            continue
        cover = terms.cover(key, day)
        if cover is None:
            continue
        days = terms.launch_cover.get(key, sum(cover) / 2)
        cases = ceil(fortnight_plan(world, key, weights) * days / PLAN_DAYS)
        world.stock[key] = Stock(cases)
        if cases and write:
            movements.append(movement(day, sku, dc, "receipt", cases, "sku", sku))
    return movements


def reorder_if_monday(world: World, terms: Replenishment, day: date, *, write: bool = True) -> None:
    """Group the stock below minimum into one PO per factory and DC."""
    if day.weekday() != 0:
        return
    standard = world.standard_list
    if standard is None or not standard.valid_from <= day <= standard.valid_to:
        raise ValueError(f"missing purchase price list on {day}")
    rules = terms.config.suppliers
    items: defaultdict[tuple[str, int], list[PurchaseLine]] = defaultdict(list)
    weights = plan_weights(day)
    for key, stock in world.stock.items():
        sku, dc = key
        cover = terms.cover(key, day)
        if cover is None:
            continue
        planned = fortnight_plan(world, key, weights)
        rate = planned / PLAN_DAYS
        projected = stock.on_hand - stock.reserved + stock.in_transit - planned
        minimum, maximum = cover
        if rate <= 0 or projected >= rate * minimum:
            continue
        amount = rate * maximum - projected
        product = terms.skus[sku]
        price = standard.prices[sku].purchase_case
        if price is None:
            raise ValueError(f"missing purchase price for {product.code} on {day}")
        sourcing = product.suppliers or (rules.fallback,)
        suppliers = (
            ((code, float(rules.coffee_split[code])) for code in sourcing)
            if len(sourcing) > 1
            else ((sourcing[0], 1.0),)
        )
        for supplier, share in suppliers:
            pallet = rules.min_lot_cases[supplier]
            cases = ceil(amount * share / pallet) * pallet
            items[supplier, dc].append(PurchaseLine(sku, product.code, cases, price))
            stock.in_transit += cases
    for (supplier, dc), lines in items.items():
        number = f"NO-{day:%Y%m%d}-{supplier}-{terms.dcs[dc]}"
        due = add_working_days(day, rules.lead_time_days[supplier])
        po_id = row_id("purchase_order", po_no=number)
        world.purchase_orders[po_id] = Purchase(number, supplier, dc, day, due, tuple(lines), write)
        dates = receipt_dates(po_id, due, rules.reliability_pct[supplier])
        for part, arrival in enumerate(dates, start=0 if len(dates) == 1 else 1):
            world.pending_inbound.setdefault(arrival, []).append(InboundArrival(po_id, part))


def purchase_rows(world: World) -> tuple[list[Row], list[Row]]:
    orders: list[Row] = []
    lines: list[Row] = []
    for po_id, purchase in world.purchase_orders.items():
        if not purchase.exported:
            continue
        orders.append(
            row(
                "purchase_order",
                purchase_order_id=po_id,
                po_no=purchase.number,
                supplier_entity_id=row_id("legal_entity", code=purchase.supplier),
                dc_site_id=purchase.dc_site_id,
                ordered_on=purchase.ordered_on,
                requested_on=purchase.requested_on,
                status="received" if purchase.received else "open",
                raised_by="buyer",
            )
        )
        lines.extend(
            row(
                "purchase_order_line",
                purchase_order_line_id=row_id("purchase_order_line", po_no=purchase.number, sku=line.sku_code),
                purchase_order_id=po_id,
                sku_id=line.sku_id,
                qty_cases=line.cases,
                purchase_price_case=line.price_case,
            )
            for line in purchase.lines
        )
    return orders, lines


def add_working_days(day: date, count: int) -> date:
    for _ in range(count):
        day = next_working_day(day)
    return day


def receipt_dates(po_id: int, due: date, reliability_pct: float) -> tuple[date, ...]:
    draw = rng("supply", po_id)
    if draw.random() < reliability_pct / 100:
        return (due,)
    late = add_working_days(due, int(draw.integers(1, 4)))
    return late, next_working_day(late)


@dataclass(frozen=True)
class Inbound:
    carrier_id: int
    factory_ids: Mapping[str, int]
    costs: Mapping[tuple[str, int], float]
    shelf_life: Mapping[str, int]

    @classmethod
    def of(cls, dcs: Mapping[int, str]) -> "Inbound":
        sites = read("site")
        factories = {site["legal_entity"]: site for site in sites if site["kind"] == "factory"}
        sites_by_code = {site["code"]: site for site in sites}
        (carrier,) = [carrier for carrier in read("carrier") if carrier["kind"] == "inbound"]
        rate = float(carrier["rate_per_km"])
        return cls(
            row_id("carrier", code=carrier["code"]),
            {supplier: row_id("site", code=site["code"]) for supplier, site in factories.items()},
            {
                (supplier, dc): round(rate * distance_km(site, sites_by_code[code]), 2)
                for supplier, site in factories.items()
                for dc, code in dcs.items()
            },
            {sku["sku_code"]: sku["shelf_life_days"] for sku in read("catalogue")},
        )


def distance_km(origin: Row, destination: Row) -> float:
    lat1, lat2 = radians(origin["lat"]), radians(destination["lat"])
    delta_lon = radians(destination["lon"] - origin["lon"])
    chord = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin(delta_lon / 2) ** 2
    return 2 * 6371.0088 * asin(sqrt(chord))


def _arriving_cases(cases: int, part: int) -> int:
    if part == 1:
        return cases // 2
    if part == 2:
        return cases - cases // 2
    return cases


def receive_due(
    world: World, terms: Inbound, day: date, *, write: bool = True, freight_cases: dict[int, int] | None = None
) -> Tables:
    arrivals = world.pending_inbound.pop(day, [])
    output = tables()
    trip_cases: defaultdict[tuple[str, int], int] = defaultdict(int)
    for item in arrivals:
        purchase = world.purchase_orders[item.po_id]
        trip_cases[purchase.supplier, purchase.dc_site_id] += sum(
            _arriving_cases(line.cases, item.part) for line in purchase.lines
        )
    trip_ids = {}
    for item in arrivals:
        purchase = world.purchase_orders[item.po_id]
        purchase.received = item.part != 1
        dc, supplier = purchase.dc_site_id, purchase.supplier
        key = supplier, dc
        total = trip_cases[key]
        if not total:
            continue
        trip_cost = terms.costs[key]
        written = write and purchase.exported
        if written and key not in trip_ids:
            factory = terms.factory_ids[supplier]
            trip_id = trip_ids[key] = row_id("inbound_transport", from_site=factory, to_site=dc, day=day)
            if freight_cases is not None:
                freight_cases[trip_id] = total
            output["inbound_transport"].append(
                row(
                    "inbound_transport",
                    inbound_transport_id=trip_id,
                    carrier_id=terms.carrier_id,
                    from_site_id=factory,
                    to_site_id=dc,
                    day=day,
                    cost=trip_cost,
                )
            )
        receipt_id = row_id("goods_receipt", po_no=purchase.number, received_on=day)
        receipt_lines = []
        for line in purchase.lines:
            cases = _arriving_cases(line.cases, item.part)
            if not cases:
                continue
            sku = line.sku_id
            stock = world.stock[sku, dc]
            stock.in_transit -= cases
            stock.on_hand = (milli(stock.on_hand) + cases * 1000) / 1000
            account = world.inbound_monthly.setdefault((day.replace(day=1), sku, dc), InboundCost())
            account.cases += cases
            account.cost += trip_cost * (cases / total)
            batch = f"SAR-{day:%Y%m%d}-{supplier}-{line.sku_code}"
            line_id = row_id("goods_receipt_line", goods_receipt=receipt_id, sku=line.sku_code, batch=batch)
            if write:
                output["stock_movement"].append(
                    movement(day, sku, dc, "receipt", cases, "goods_receipt_line", line_id, exported_order=written)
                )
            if written:
                receipt_lines.append(
                    row(
                        "goods_receipt_line",
                        goods_receipt_line_id=line_id,
                        goods_receipt_id=receipt_id,
                        sku_id=sku,
                        qty_cases=cases,
                        batch=batch,
                        best_before=day + timedelta(days=terms.shelf_life[line.sku_code]),
                    )
                )
        if receipt_lines:
            output["goods_receipt_line"].extend(receipt_lines)
            output["goods_receipt"].append(
                row(
                    "goods_receipt",
                    goods_receipt_id=receipt_id,
                    purchase_order_id=item.po_id,
                    dc_site_id=dc,
                    received_on=day,
                    inbound_transport_id=trip_ids[key],
                )
            )
    return output


def inbound_cost_case(world: World, day: date, sku: int, dc: int) -> float:
    last_month = add_months(day.replace(day=1), -1)
    account = world.inbound_monthly.get((last_month, sku, dc))
    return round(account.cost / account.cases, 2) if account and account.cases else 0.0


def roll_stock_day(world: World, terms: Replenishment, day: date) -> list[Row]:
    weights = plan_weights(day)
    snapshots = []
    for key, stock in world.stock.items():
        sku, dc = key
        rate = fortnight_plan(world, key, weights) / PLAN_DAYS
        cover = stock.on_hand / rate if rate else None
        policy = terms.cover(key, day)
        snapshots.append(
            row(
                "stock_day",
                sku_id=sku,
                dc_site_id=dc,
                day=day,
                on_hand_cases=stock.on_hand,
                reserved_cases=stock.reserved,
                in_transit_cases=stock.in_transit,
                days_cover=min(cover, 999999.9) if cover is not None else None,
                below_min=cover is not None and policy is not None and cover < policy[0],
                above_max=cover is not None and policy is not None and cover > policy[1],
            )
        )
    return snapshots
