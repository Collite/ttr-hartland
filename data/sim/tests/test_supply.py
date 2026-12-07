from datetime import date

import pytest

from hartland_sim.loop.supply import PickLine, PickOrder, pick_day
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
