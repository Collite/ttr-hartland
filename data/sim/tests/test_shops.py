"""Own-shop checks on the landed menu, till and order boundaries."""

from collections import Counter
from dataclasses import replace
from datetime import date, time, timedelta

import pytest

from hartland_sim.checks.czech import assert_czech_all
from hartland_sim.config import StoriesConfig
from hartland_sim.loop.shops import ShopStock, ShopTerms, consume, menu, receipts_day, replenish_if_low
from hartland_sim.setup.rows import tables
from hartland_sim.setup.run import Setup


def test_shared_menu_has_recipes_and_reaches_the_setup(opening: Setup) -> None:
    items = menu(opening.portfolio.skus)
    assert opening.rows("menu_item") == [item.csv_row() for item in items]
    assert sum(item.vat == 21 for item in items) == 8
    assert sum(item.vat == 12 for item in items) == 4
    assert_czech_all(
        (item.name for item in items), what="shop menu", allow=("ristretto", "lungo", "americano", "macchiato")
    )
    cappuccino = next(item for item in items if item.code == "CAPPUCCINO")
    assert cappuccino.sku.code == "2931000000180"
    assert cappuccino.portion == 7000
    stock = {cappuccino.sku.sku_id: 10000}
    assert consume(stock, cappuccino.sku.sku_id, cappuccino.portion)
    assert not consume(stock, cappuccino.sku.sku_id, cappuccino.portion)
    assert stock == {cappuccino.sku.sku_id: 3000}


@pytest.fixture(scope="module")
def terms(opening: Setup) -> ShopTerms:
    made = ShopTerms.of(opening.world, opening.config, StoriesConfig.load(), opening.portfolio.skus)
    assert made is not None
    return made


def test_till_hours_and_receipt_sample_keep_complete_baskets(terms: ShopTerms) -> None:
    till = next(till for till in terms.tills if till.code == "SH-ZLIN")
    day = date(2024, 7, 6)
    prices = {item.sku.sku_id: 7500 for item in terms.items}
    opening = {sku: 10**9 for sku in prices}
    full, sample, sunday = tables(), tables(), tables()
    a = ShopStock(opening.copy(), sum(opening.values()))
    b = ShopStock(opening.copy(), sum(opening.values()))
    count, weights = terms.weights(day)
    receipts_day(terms, till, a, day, count, weights, prices, full)
    receipts_day(replace(terms, sample=50), till, b, day, count, weights, prices, sample)
    receipts_day(terms, till, a, day + timedelta(days=1), count, weights, prices, sunday)
    assert not sunday and a == b
    assert {r["payment_method"] for r in full["shop_receipt"]} == {"card", "cash"}
    assert all(time(9) <= r["at"].time() < time(18) for r in full["shop_receipt"])
    chosen = {r["shop_receipt_id"] for r in sample["shop_receipt"]}
    assert len(chosen) == round(len(full["shop_receipt"]) / 3)
    assert sample["shop_receipt"] == [r for r in full["shop_receipt"] if r["shop_receipt_id"] in chosen]
    assert sample["shop_receipt_line"] == [r for r in full["shop_receipt_line"] if r["shop_receipt_id"] in chosen]
    totals: Counter[int] = Counter()
    for line in full["shop_receipt_line"]:
        assert (line["sku_id"] is None) != (line["menu_item_id"] is None)
        totals[line["shop_receipt_id"]] += round(line["unit_price_gross"] * 100) * line["qty"]
    assert totals == {r["shop_receipt_id"]: round(r["gross_amount"] * 100) for r in full["shop_receipt"]}


def test_shop_orders_on_five_day_cover_after_counting_pending_stock(terms: ShopTerms) -> None:
    till = terms.tills[0]
    sku = next(item.sku for item in terms.items if item.sku.code == "2931000000180")
    ident = sku.sku_id
    date_ordered = date(2024, 1, 2)
    stock = ShopStock({ident: 200000}, 200000)
    assert replenish_if_low(terms, till, stock, date_ordered, {ident: 100000}, {ident: sku}, {ident: 300000}) is None
    order = replenish_if_low(terms, till, stock, date_ordered, {ident: 100000}, {ident: sku}, {})
    assert order is not None
    assert (order.day, order.channel, order.customer_id) == (date(2024, 1, 3), "own_shops", till.customer)
    assert order.lines == ((ident, 4 / sku.units_per_case, 4),)
    assert stock.stock == {ident: 200000} and stock.ordered == 800000


def test_liberec_sell_out_increases_before_its_replenishment_forecast(terms: ShopTerms, opening: Setup) -> None:
    pinned = next(till for till in terms.tills if till.code == "SH-LIBEREC")
    peer = next(till for till in terms.tills if till.code == "SH-OSTRAVA")
    _, weights = terms.weights(terms.first)
    premium = list(terms.premium)
    expected = weights[premium].sum()
    assert expected > 0
    assert terms.mix(weights, peer, terms.first)[premium].sum() == expected
    assert terms.mix(weights, pinned, terms.first)[premium].sum() == pytest.approx(expected * 2.5)
    assert terms.mix(weights, pinned, terms.first + terms.lag - timedelta(days=1), replenishment=True) is weights
    assert terms.mix(weights, pinned, terms.first + terms.lag, replenishment=True)[premium].sum() == pytest.approx(
        expected * 2.5
    )
    null = ShopTerms.of(opening.world, opening.config, StoriesConfig.load().null(), opening.portfolio.skus)
    assert null is not None and null.mix(weights, pinned, terms.first) is weights
