from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import pytest

from hartland_sim.checks.recon import stock_issues
from hartland_sim.config import StoriesConfig, WorldConfig
from hartland_sim.ids import row_id
from hartland_sim.loop import supply
from hartland_sim.loop.supply import (
    PickLine,
    PickOrder,
    Replenishment,
    add_working_days,
    launch_stock,
    pick_day,
    receipt_dates,
    reorder_if_monday,
    stockout_rows,
)
from hartland_sim.setup import portfolio
from hartland_sim.setup.policies import price_lists, stock_policy_periods
from hartland_sim.setup.rows import tables
from hartland_sim.world import InboundArrival, Purchase, PurchaseLine, Stock, World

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


def test_monday_reorder_subtracts_the_fortnight_and_splits_coffee_by_supplier() -> None:
    config, stories = WorldConfig.load(), StoriesConfig.load()
    products = portfolio.build(tables(), config, stories)
    sku = products.sku(stories.anomaly("A-3").parameters["sku"])
    policy = Replenishment.of(config, stories, [sku])
    day = date(2023, 1, 2)
    dc = row_id("site", code="DC-JIRNY")
    key = sku.sku_id, dc
    state = World(day, stock={key: Stock(90)})
    state.standard_list, _ = price_lists(config, products)
    state.stock_plan[day.replace(day=1)] = {key: 310.0}

    reorder_if_monday(state, policy, day + timedelta(days=1))
    assert state.purchase_orders == {}
    reorder_if_monday(state, policy, day)

    kolin, hodonin = state.purchase_orders.values()
    assert (kolin.supplier, hodonin.supplier) == ("HKO", "HHO")
    assert [purchase.lines[0].cases for purchase in (kolin, hodonin)] == [240, 160]
    assert kolin.lines[0].price_case == state.standard_list.prices[sku.sku_id].purchase_case
    assert state.stock[key].in_transit == 400
    reorder_if_monday(state, policy, day + timedelta(days=7))
    assert len(state.purchase_orders) == 2


def test_a2_initial_cover_comes_from_the_launch_fixture() -> None:
    config, stories = WorldConfig.load(), StoriesConfig.load()
    params = stories.anomaly("A-2").parameters
    sku = portfolio.build(tables(), config, stories).sku(params["sku"])
    day = sku.launched_on
    modrice, jirny = (row_id("site", code=code) for code in (params["dc"], "DC-JIRNY"))
    plans = {day: {(sku.sku_id, dc): 300.0 for dc in (modrice, jirny)}}
    story = World(day, stock_plan=plans)
    null = World(day, stock_plan=plans)

    launch_stock(story, Replenishment.of(config, stories, [sku]), day)
    launch_stock(null, Replenishment.of(config, stories.null(), [sku]), day)

    assert story.stock[sku.sku_id, modrice].on_hand == 420
    assert story.stock[sku.sku_id, jirny].on_hand == 225
    assert null.stock[sku.sku_id, modrice].on_hand == 225


def test_receipt_reliability_uses_the_po_draw_and_late_receipts_split(monkeypatch: pytest.MonkeyPatch) -> None:
    class Draw:
        def __init__(self, value: float):
            self.value = value

        def random(self) -> float:
            return self.value

        def integers(self, low: int, high: int) -> int:
            assert (low, high) == (1, 4)
            return 2

    def draws(stream: str, po_id: int) -> Draw:
        assert stream == "supply"
        return Draw((po_id - 0.5) / 10)

    monkeypatch.setattr(supply, "rng", draws)
    day = date(2024, 1, 8)
    due = add_working_days(day, 5)
    assert due == date(2024, 1, 15)
    schedules = [receipt_dates(po_id, due, 90) for po_id in range(1, 11)]
    assert schedules.count((due,)) == 9
    assert schedules[-1] == (date(2024, 1, 17), date(2024, 1, 18))


def test_split_receipts_tie_to_purchased_cases_and_allocate_inbound_cost() -> None:
    terms = supply.Inbound.of({DC: "DC-MODRICE"})
    sku_code = "2931000000180"
    day = date(2024, 1, 23)
    tomorrow = day + timedelta(days=1)
    inventory = {(SKU, DC): Stock(7, in_transit=41)}
    world = World(day, stock=inventory)
    world.purchase_orders[1] = Purchase(
        "NO-test", "HKO", DC, day - timedelta(days=7), day, (PurchaseLine(SKU, sku_code, 41, 12.0),), True
    )
    world.pending_inbound = {day: [InboundArrival(1, 1)], tomorrow: [InboundArrival(1, 2)]}

    first = supply.receive_due(world, terms, day)
    assert world.stock[SKU, DC].in_transit == 21
    assert not world.purchase_orders[1].received
    last = supply.receive_due(world, terms, tomorrow)

    assert world.stock[SKU, DC].on_hand == 48
    assert world.stock[SKU, DC].in_transit == 0
    assert world.purchase_orders[1].received
    assert [rows["goods_receipt_line"][0]["qty_cases"] for rows in (first, last)] == [20, 21]
    for received in (first, last):
        assert received["goods_receipt"][0]["purchase_order_id"] == 1
        trip = received["inbound_transport"][0]
        assert received["goods_receipt"][0]["inbound_transport_id"] == trip["inbound_transport_id"]
        assert received["stock_movement"][0]["ref_id"] == received["goods_receipt_line"][0]["goods_receipt_line_id"]
    expected = round(sum(rows["inbound_transport"][0]["cost"] for rows in (first, last)) / 41, 2)
    assert supply.inbound_cost_case(world, date(2024, 2, 1), SKU, DC) == expected > 0
    assert supply.inbound_cost_case(world, day, SKU, DC) == 0


def test_stock_roll_records_plan_cover_and_reconciles_every_movement() -> None:
    config, stories = WorldConfig.load(), StoriesConfig.load()
    sku = portfolio.build(tables(), config, stories).sku(stories.anomaly("A-3").parameters["sku"])
    terms = Replenishment.of(config, stories, [sku])
    day = date(2024, 1, 24)
    dc = row_id("site", code="DC-JIRNY")
    key = sku.sku_id, dc
    state = World(day, stock={key: Stock(20, reserved=3, in_transit=300)})
    opening = {key: 20.0}
    state.stock_plan = {date(2024, 1, 1): {key: 31}, date(2024, 2, 1): {key: 58}}
    orders = [PickOrder(31, dc, True, (PickLine(1, sku.sku_id, 8),))]

    picks = pick_day(state, day, orders)
    (snapshot,) = supply.roll_stock_day(state, terms, day)

    assert snapshot["on_hand_cases"] == 12
    assert snapshot["days_cover"] == 8
    assert snapshot["reserved_cases"] == 3
    assert snapshot["in_transit_cases"] == 300
    assert snapshot["below_min"] and not snapshot["above_max"]
    snapshots, movements = pd.DataFrame([snapshot]), pd.DataFrame(picks.movements)
    assert stock_issues(snapshots, movements, opening).empty
    snapshots.loc[0, "on_hand_cases"] = 11
    assert len(stock_issues(snapshots, movements, opening)) == 1
