from dataclasses import replace
from datetime import date, timedelta

import pytest

from hartland_sim.config import StoriesConfig, WorldConfig
from hartland_sim.loop.supply import PickLine, PickOrder, pick_day, stockout_rows
from hartland_sim.setup import portfolio
from hartland_sim.setup.policies import stock_policy_periods
from hartland_sim.setup.rows import tables
from hartland_sim.world import Stock, World

DAY = date(2024, 1, 2)
SKU, DC = 11, 21


def order(line_id: int, cases: float, *, released: bool = True) -> PickOrder:
    return PickOrder(31, DC, released, (PickLine(line_id, SKU, cases),))


def test_picks_in_order_time_and_records_only_available_cases() -> None:
    world = World(DAY, stock={(SKU, DC): Stock(100)})
    orders = [order(1, 60), order(2, 60)]

    picks = pick_day(world, DAY, orders)

    assert world.stock[SKU, DC].on_hand == 0
    assert world.stock[SKU, DC].reserved == 0
    assert [(row["kind"], row["qty_cases"], row["ref_table"], row["ref_id"]) for row in picks.movements] == [
        ("pick", -60, "sales_order_line", 1),
        ("pick", -40, "sales_order_line", 2),
    ]
    assert [line.cases for order in orders for line in order.lines] == [60, 60]
    assert [(short.line_id, short.cases) for short in picks.shorts] == [(2, 20)]


def test_held_orders_and_reserved_stock_are_unavailable() -> None:
    world = World(DAY, stock={(SKU, DC): Stock(1.2, reserved=0.135)})
    orders = [order(1, 200, released=False), *(order(i, 0.167) for i in range(2, 23))]

    picks = pick_day(world, DAY, orders)

    assert world.stock[SKU, DC].on_hand == 0.135
    assert world.stock[SKU, DC].reserved == 0.135
    assert sum(row["qty_cases"] for row in picks.movements) == pytest.approx(-1.065)
    assert all(row["ref_id"] != 1 for row in picks.movements)
    assert all(short.line_id != 1 for short in picks.shorts)


def test_warmup_picks_change_stock_without_movement_rows() -> None:
    world = World(DAY, stock={(SKU, DC): Stock(4)})

    picks = pick_day(world, DAY, [order(1, 6)], write=False)

    assert world.stock[SKU, DC].on_hand == 0
    assert picks.movements == []
    assert [short.cases for short in picks.shorts] == [2]


def test_stockout_extends_on_short_days_and_closes_on_first_full_day() -> None:
    world = World(DAY, stock={(SKU, DC): Stock(0)})
    day = DAY
    pick_day(world, day, [order(1, 4), order(2, 5)])
    day += timedelta(days=1)
    pick_day(world, day, [order(3, 5)])
    (first,) = stockout_rows(world)
    assert (first["from_day"], first["to_day"], first["lost_order_lines"]) == (DAY, None, 3)

    day += timedelta(days=1)
    world.stock[SKU, DC].on_hand = 6
    pick_day(world, day, [order(4, 6)])
    (first,) = stockout_rows(world)
    assert (first["from_day"], first["to_day"], first["lost_order_lines"]) == (DAY, day, 3)


def test_backorder_gets_one_retry_and_expired_cases_remain_in_the_episode() -> None:
    world = World(DAY, stock={(SKU, DC): Stock(0)})
    tomorrow = DAY + timedelta(days=1)
    picked = pick_day(world, DAY, [replace(order(1, 6), retry_on=tomorrow)])
    assert [(short.line_id, short.cases) for short in picked.shorts] == [(1, 6)]
    assert world.stockout_history[0].lost_cases == 0

    world.stock[SKU, DC].on_hand = 2
    retried = pick_day(world, tomorrow, [])
    assert [(row["ref_id"], row["qty_cases"]) for row in retried.movements] == [(1, -2)]
    assert world.stockout_history[0].lost_cases == 4
    assert world.stockout_history[0].lost_order_lines == 1
    assert world.stock_backorders == {}
    assert pick_day(world, tomorrow + timedelta(days=1), []).shorts == []


def test_a3_policy_only_lowers_the_configured_sku_dc_and_year() -> None:
    world, stories = WorldConfig.load(), StoriesConfig.load()
    anomaly = stories.anomaly("A-3")
    sku = portfolio.build(tables(), world, stories).sku(anomaly.parameters["sku"])
    dc = anomaly.parameters["dc"]

    before, during, after = stock_policy_periods(sku, dc, world, anomaly)

    assert before[1:] == (date(2024, 12, 31), 10, 35)
    assert during == (date(2025, 1, 1), date(2025, 12, 31), 4, 35)
    assert after[0] == date(2026, 1, 1)
    assert after[2:] == (10, 35)
    assert stock_policy_periods(sku, "DC-MODRICE", world, anomaly) == [(sku.launched_on, sku.last_day, 10, 35)]
    assert stock_policy_periods(sku, dc, world, stories.null().anomaly("A-3")) == [
        (sku.launched_on, sku.last_day, 10, 35)
    ]
