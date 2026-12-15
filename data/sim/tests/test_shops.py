"""Own-shop checks on the landed menu, till and order boundaries."""

from collections import Counter
from dataclasses import replace
from datetime import date, time, timedelta

import pytest

from hartland_sim.checks.czech import assert_czech_all
from hartland_sim.config import Capacity, StoriesConfig
from hartland_sim.loop import finance, routes, shops, supply
from hartland_sim.loop.shops import ShopStock, ShopTerms, consume, menu, receipts_day, replenish_if_low
from hartland_sim.loop.vrp import Vehicle
from hartland_sim.setup.rows import tables
from hartland_sim.setup.run import Setup
from hartland_sim.world import Stock, World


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


@pytest.mark.parametrize("retry_day", [date(2024, 1, 4), date(2024, 1, 5)], ids=["routed", "waiting-for-route"])
def test_final_partial_pick_only_counts_the_case_still_in_flight(
    opening: Setup,
    terms: ShopTerms,
    retry_day: date,
) -> None:
    till = terms.tills[0]
    sku = next(item.sku for item in terms.items if item.sku.code == "2931000000180")
    terms = replace(terms, tills=(till,))
    day, dc, line_id = date(2024, 1, 3), 11, 42
    dc_stock = Stock(0)
    delivery = routes.DeliveryState()
    capacity = Capacity(cases=120, kg=900)
    point = routes.DeliveryPoint(till.point, dc, (50.0, 15.0), ("06:00", "09:00"), 15)
    dispatch_terms = routes.DeliveryTerms(
        {till.point: point},
        {dc: (50.0, 15.0)},
        {sku.sku_id: 5},
        routes.Fleet({dc: (Vehicle(21, capacity, rate_base=120, carrier_id=6),)}),
        {dc: capacity},
    )
    stock = {item.sku.sku_id: 10**9 for item in terms.items}
    stock[sku.sku_id] = 0
    world = World(
        day,
        customers={till.customer: opening.world.customers[till.customer]},
        stock={(sku.sku_id, dc): dc_stock},
        delivery=delivery,
        shop_stock={till.customer: ShopStock(stock, sum(stock.values()))},
        standard_list=opening.world.standard_list,
        channel_lists={
            "small_retail": replace(opening.world.channel_lists["small_retail"], valid_from=day, valid_to=retry_day)
        },
    )
    header = dict(
        sales_order_id=9,
        order_no="OBJ-9",
        ordered_on=day,
        customer_id=till.customer,
        delivery_point_id=till.point,
        dc_site_id=dc,
        channel="own_shops",
        status="released",
    )
    line = dict(
        sales_order_line_id=line_id, sku_id=sku.sku_id, line_no=1, qty_cases=30, invoice_price_case=100, vat_rate=12
    )
    issued = [(header, [line])]
    basket = supply.PickOrder(till.point, dc, True, (supply.PickLine(line_id, sku.sku_id, 30),), retry_day)
    first = supply.pick_day(world, day, [basket])
    initial = routes.dispatch(day, delivery, dispatch_terms, {line_id: header}, first.movements, {line_id})
    finance.invoice_day(world, opening.config, day, issued, [], initial.pending_lines)
    shops.step(world, terms, day, [], issued)
    assert world.stock_backorders[retry_day][0].cases == 30
    assert shops._incoming_cases(world) == {line_id: 30000}
    assert not world.shop_orders  # All 30 cases still have a live retry and cover demand.

    dc_stock.on_hand = 1
    picked = supply.pick_day(world, retry_day, [])
    final = routes.dispatch(retry_day, delivery, dispatch_terms, {}, picked.movements, ())
    if final.route_day is not None and final.road_routes:
        delivery.road_routes[final.route_day] = final.road_routes
    assert bool(delivery.road_routes) == (retry_day.weekday() == 3)
    assert bool(delivery.shipments) == (retry_day.weekday() == 4)
    assert world.stockout_history[0].lost_cases == 29
    assert not world.stock_backorders
    finance.invoice_day(world, opening.config, retry_day, [], [], final.pending_lines)
    assert world.billing_lines[line_id].qty == 30000
    assert shops._incoming_cases(world) == {line_id: 1000}
    shops.step(world, terms, retry_day, [], [])
    (restock,) = world.shop_orders
    assert restock.day == retry_day + timedelta(days=1)
    assert {ident for ident, _, _ in restock.lines} == {sku.sku_id}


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
