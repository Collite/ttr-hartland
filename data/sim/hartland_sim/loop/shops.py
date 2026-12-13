"""Own-shop tills and stock. A serving and a sale draw on the same SKU in milligrams."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from itertools import chain
from math import ceil
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from hartland_sim.config import Shops, StoriesConfig, TillHours, WorldConfig
from hartland_sim.ids import row_id
from hartland_sim.io.reference import read
from hartland_sim.loop.demand import CHANNELS, BasketReady, Demand, Seasons
from hartland_sim.loop.pricing import halere, list_in_force, milli
from hartland_sim.rng import rng
from hartland_sim.setup.portfolio import Sku
from hartland_sim.setup.rows import Row, Tables, row, tables
from hartland_sim.world import BillingLine, World

CHANNEL = "own_shops"
SHOP = CHANNELS.index(CHANNEL)
PRAGUE = ZoneInfo("Europe/Prague")
REGISTERS = 2
LINES = 2.5  # expected items for a uniform draw of 1–4
RETAIL_WEIGHTS = {
    "2931000000036": 0.06,  # Classic 200 g
    "2931000000180": 0.07,  # Gold 200 g
    "2931000000296": 0.05,  # Espresso 100 g
    "2931000000586": 0.04,  # chicken soup
    "2931000000944": 0.04,  # instant noodles
    "2931000001125": 0.025,  # Premium forest mushroom cream
    "2931000001149": 0.025,  # Premium French onion soup
}


@dataclass(frozen=True)
class MenuItem:
    code: str
    name: str
    item_id: int
    price: int  # gross haléře
    vat: float
    sku: Sku
    portion: int  # mg of its SKU

    def csv_row(self) -> Row:
        return row(
            "menu_item",
            menu_item_id=self.item_id,
            code=self.code,
            name=self.name,
            price_gross=self.price / 100,
            vat_rate=self.vat,
            consumes_sku_id=self.sku.sku_id,
            consumes_qty_g=self.portion / 1000,
        )


def menu(skus: Sequence[Sku]) -> tuple[MenuItem, ...]:
    by_code: Mapping[str, Sku] = {sku.code: sku for sku in skus}
    return tuple(
        MenuItem(
            item["code"],
            item["name"],
            row_id("menu_item", code=item["code"]),
            halere(item["price_gross"]),
            item["vat_rate"],
            by_code[item["sku_code"]],
            round(item["consumes_qty_g"] * 1000),
        )
        for item in read("menu_item")
    )


def consume(stock: dict[int, int], sku: int, amount: int) -> bool:
    """Sell one line only when its full quantity is available."""
    available = stock.get(sku, 0)
    if available < amount:
        return False
    stock[sku] = available - amount
    return True


@dataclass
class ShopStock:
    stock: dict[int, int]
    opening: int
    received: int = 0
    consumed: int = 0
    ordered: int = 0
    receipts: int = 0
    servings: int = 0
    lost: int = 0


@dataclass(frozen=True)
class Till:
    code: str
    site: int
    customer: int
    point: int
    hours: TillHours


@dataclass(frozen=True)
class Item:
    sku: Sku
    weight: float
    menu: MenuItem | None = None

    @property
    def amount(self) -> int:
        return self.menu.portion if self.menu else self.sku.unit_grams * 1000


@dataclass(frozen=True)
class ShopTerms:
    settings: Shops
    sample: int
    tills: tuple[Till, ...]
    items: tuple[Item, ...]
    season: Seasons
    line_indices: tuple[int, ...]
    pin: str
    premium: tuple[int, ...]
    boost: float
    lag: timedelta
    first: date

    @classmethod
    def of(cls, world: World, config: WorldConfig, stories: StoriesConfig, skus: Sequence[Sku]) -> ShopTerms | None:
        settings, demand = config.shops, world.demand
        if settings is None or demand is None:
            return None
        tills = _tills(world, settings, demand)
        if not tills:
            return None
        items = tuple(Item(sku, RETAIL_WEIGHTS[sku.code]) for sku in skus if sku.code in RETAIL_WEIGHTS)
        items += tuple(Item(item.sku, 0.075 if item.vat == 21 else 0.027, item) for item in menu(skus))
        anomaly = stories.anomaly("A-12")
        parameters = anomaly.parameters
        lines = {line.code: i for i, line in enumerate(demand.lines)}
        return cls(
            settings,
            config.dials.receipts_per_shop_day,
            tills,
            items,
            Seasons.of(stories, demand.lines),
            tuple(lines[item.sku.line] for item in items),
            str(parameters["shop"]),
            tuple(i for i, item in enumerate(items) if item.menu is None and item.sku.line == parameters["line"]),
            float(parameters["over_others"]) if anomaly.enabled else 1.0,
            timedelta(weeks=int(parameters["sell_in_lag_weeks"])),
            config.history.first_day,
        )

    def weights(self, day: date) -> tuple[float, np.ndarray]:
        base = np.array([item.weight for item in self.items])
        weights = base * self.season.of_day(day)[SHOP, list(self.line_indices)]
        return self.settings.base_receipts_day * float(weights.sum() / base.sum()), weights / weights.sum()

    def mix(self, weights: np.ndarray, till: Till, day: date, *, replenishment: bool = False) -> np.ndarray:
        starts = self.first + self.lag if replenishment else self.first
        if till.code != self.pin or day < starts or self.boost == 1:
            return weights
        affected = list(self.premium)
        share = float(weights[affected].sum())
        lifted = min(self.boost * share, 0.95)
        result = weights * ((1 - lifted) / (1 - share))
        result[affected] = weights[affected] * (lifted / share)
        return result


def _tills(world: World, settings: Shops, demand: Demand) -> tuple[Till, ...]:
    points = {
        int(demand.customer_ids[index]): int(point)
        for index, point, channel in zip(demand.point_customer, demand.point_ids, demand.point_channel, strict=True)
        if channel == SHOP
    }
    return tuple(
        Till(code, row_id("site", code=code), customer.customer_id, points[customer.customer_id], settings.sites[code])
        for customer in world.customers.values()
        if customer.channel == CHANNEL
        for code in (f"SH-{customer.code.removeprefix('VP-')}",)
    )


def _forecast(terms: ShopTerms, count: float, weights: np.ndarray) -> Counter[int]:
    run_rate: Counter[int] = Counter()
    for item, frequency in zip(terms.items, weights, strict=True):
        run_rate[item.sku.sku_id] += ceil(count * float(frequency) * LINES * item.amount)
    return run_rate


def _opening(terms: ShopTerms, till: Till, count: float, weights: np.ndarray, day: date) -> ShopStock:
    normal = _forecast(terms, count, weights)
    sold = _forecast(terms, count, terms.mix(weights, till, day))
    # Opening shelves cover the normal cycle plus the extra display stock used during Liberec's sell-in lag.
    stock = {
        sku: qty * (2 * terms.settings.cover_days + 2) + max(0, sold[sku] - qty) * terms.lag.days
        for sku, qty in normal.items()
    }
    return ShopStock(stock, sum(stock.values()))


def receipts_day(
    terms: ShopTerms,
    till: Till,
    stock: ShopStock,
    day: date,
    count: float,
    weights: np.ndarray,
    prices: Mapping[int, int],
    output: Tables,
) -> None:
    if day.weekday() == 6 and not till.hours.sunday_open:
        return
    draw = rng("shop", till.site, day)
    size = int(draw.poisson(count))
    opens = datetime.combine(day, time.fromisoformat(till.hours.opens), tzinfo=PRAGUE)
    closes = datetime.combine(day, time.fromisoformat(till.hours.closes), tzinfo=PRAGUE)
    slots = sorted(draw.choice(int((closes - opens).total_seconds()) * REGISTERS, size, replace=False).tolist())
    selected = draw.choice(len(terms.items), (size, 4), p=terms.mix(weights, till, day)).tolist()
    lengths = draw.integers(1, 5, size).tolist()
    cards = draw.random(size) < 0.72
    made: list[tuple[int, int, str, dict[int, int], int]] = []
    for slot, picks, length, card in zip(slots, selected, lengths, cards, strict=True):
        basket: dict[int, int] = {}
        gross = 0
        for index in picks[:length]:
            item = terms.items[index]
            if not consume(stock.stock, item.sku.sku_id, item.amount):
                stock.lost += 1
                continue
            stock.consumed += item.amount
            stock.servings += int(item.menu is not None)
            basket[index] = basket.get(index, 0) + 1
            gross += item.menu.price if item.menu else prices[item.sku.sku_id]
        if basket:
            seconds, register = divmod(slot, REGISTERS)
            made.append((seconds, register + 1, "card" if card else "cash", basket, gross))
    stock.receipts += len(made)
    keep = round(len(made) * terms.sample / terms.settings.base_receipts_day)
    indices = (
        range(len(made))
        if keep == len(made)
        else sorted(rng("shop", "sample", till.site, day).choice(len(made), keep, replace=False).tolist())
    )
    for i in indices:
        seconds, register, method, basket, gross = made[i]
        at = opens + timedelta(seconds=seconds)
        ident = row_id("shop_receipt", site=till.code, register_no=register, at=at)
        output["shop_receipt"].append(
            row(
                "shop_receipt",
                shop_receipt_id=ident,
                site_id=till.site,
                at=at,
                register_no=register,
                gross_amount=gross / 100,
                payment_method=method,
            )
        )
        for line, (index, qty) in enumerate(basket.items(), 1):
            item = terms.items[index]
            output["shop_receipt_line"].append(
                row(
                    "shop_receipt_line",
                    shop_receipt_line_id=row_id("shop_receipt_line", shop_receipt=ident, line=line),
                    shop_receipt_id=ident,
                    sku_id=None if item.menu else item.sku.sku_id,
                    menu_item_id=item.menu.item_id if item.menu else None,
                    qty=qty,
                    unit_price_gross=(item.menu.price if item.menu else prices[item.sku.sku_id]) / 100,
                    vat_rate=item.menu.vat if item.menu else item.sku.vat_rate,
                )
            )


def replenish_if_low(
    terms: ShopTerms,
    till: Till,
    stock: ShopStock,
    day: date,
    forecast: Mapping[int, int],
    skus: Mapping[int, Sku],
    pending: Mapping[int, int],
) -> BasketReady | None:
    lines: list[tuple[int, float, float]] = []
    for ident, rate in forecast.items():
        cover = terms.settings.cover_days * rate
        available = stock.stock.get(ident, 0) + pending.get(ident, 0)
        if available < cover:
            sku = skus[ident]
            pieces = ceil((2 * cover - available) / (sku.unit_grams * 1000))
            stock.ordered += pieces * sku.unit_grams * 1000
            lines.append((ident, pieces / sku.units_per_case, pieces))
    if not lines:
        return None
    return BasketReady(day + timedelta(days=1), till.customer, till.point, CHANNEL, tuple(lines))


def _incoming_cases(world: World) -> Counter[int]:
    """Live shop cargo and stock retries by line ID, in thousandths of a case."""
    incoming: Counter[int] = Counter()
    if not world.shop_pending:
        return incoming
    for batch in world.stock_backorders.values():
        for retry in batch:
            if retry.exported_order and retry.line_id in world.shop_pending:
                incoming[retry.line_id] += milli(retry.cases)
    delivery = world.delivery
    if delivery is not None:
        # A shipment leaves the waiting queue when it gets a route. Any active stock retry covers unpicked cases.
        waiting = chain.from_iterable(delivery.shipments.values())
        routed = (
            shipment for routes in delivery.road_routes.values() for route in routes for shipment in route.shipments
        )
        for shipment in chain(waiting, routed):
            for cargo in shipment.cargo:
                if cargo.line_id in world.shop_pending:
                    incoming[cargo.line_id] += milli(cargo.cases)
    return incoming


def step(
    world: World,
    terms: ShopTerms,
    day: date,
    delivered: Sequence[BillingLine],
    issued: Sequence[tuple[Row, list[Row]]],
) -> Tables:
    skus = {item.sku.sku_id: item.sku for item in terms.items}
    by_customer = {till.customer: till for till in terms.tills}
    count, weights = terms.weights(day)
    run_rate = count / terms.season.weekday[SHOP, day.weekday()]
    for till in terms.tills:
        if till.customer not in world.shop_stock:
            world.shop_stock[till.customer] = _opening(terms, till, run_rate, weights, day)
    for line in delivered:
        if line.customer_id in by_customer:
            sku = skus[line.sku_id]
            amount = line.qty * sku.units_per_case * sku.unit_grams  # thousandths of a case to mg
            stock = world.shop_stock[line.customer_id]
            stock.stock[line.sku_id] = stock.stock.get(line.sku_id, 0) + amount
            stock.received += amount
    for order, lines in issued:
        if order["channel"] == CHANNEL:
            world.shop_pending.update(dict.fromkeys(line["sales_order_line_id"] for line in lines))
    incoming = _incoming_cases(world)
    pending: dict[int, Counter[int]] = {till.customer: Counter() for till in terms.tills}
    for ident in tuple(world.shop_pending):
        open_line = world.billing_lines.get(ident)
        if open_line is None or not incoming[ident]:
            del world.shop_pending[ident]
            continue
        sku = skus[open_line.sku_id]
        pending[open_line.customer_id][open_line.sku_id] += incoming[ident] * sku.units_per_case * sku.unit_grams
    standard = list_in_force(world, "small_retail", day).prices
    prices = {
        ident: halere(standard[ident].piece * (1 + sku.vat_rate / 100))
        for ident, sku in skus.items()
        if ident in standard
    }
    output = tables()
    for till in terms.tills:
        stock = world.shop_stock[till.customer]
        receipts_day(terms, till, stock, day, count, weights, prices, output)
        forecast = _forecast(terms, run_rate, terms.mix(weights, till, day, replenishment=True))
        restock = replenish_if_low(terms, till, stock, day, forecast, skus, pending[till.customer])
        if restock is not None:
            world.shop_orders.append(restock)
    return output


def report(run: Path, world: World, terms: ShopTerms, max_seconds: float) -> None:
    label = (
        "Full receipt output"
        if terms.sample == terms.settings.base_receipts_day
        else (f"Sampled receipt output ({terms.sample}/{terms.settings.base_receipts_day}). Figures use full demand.")
    )
    lines = [
        "# Own shops",
        "",
        label,
        "",
        f"Slowest shop step in this invocation: {max_seconds:.3f} s/day.",
        "",
        "| Shop | Receipts | Servings | Lost | Ordered kg | Delivered kg | Consumed kg | Opening kg | Closing kg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for till in terms.tills:
        if till.customer in world.shop_stock:
            stock = world.shop_stock[till.customer]
            end = sum(stock.stock.values())
            lines.append(
                f"| {till.code} | {stock.receipts} | {stock.servings} | {stock.lost} | "
                f"{stock.ordered / 1e6:.3f} | {stock.received / 1e6:.3f} | {stock.consumed / 1e6:.3f} | "
                f"{stock.opening / 1e6:.3f} | {end / 1e6:.3f} |"
            )
    (run / "shops.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
