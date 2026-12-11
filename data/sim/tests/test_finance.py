from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

from hartland_sim.config import WorldConfig
from hartland_sim.loop.events import StopOutcome
from hartland_sim.loop.finance import Patch, dun_day, invoice_day, open_receivable, pay_day, write_invoice
from hartland_sim.loop.routes import DeliveryPoint, PickedCargo, Shipment
from hartland_sim.setup.rows import Row, tables
from hartland_sim.world import BillingLine, Customer, ScheduledPayment, World

CONFIG = WorldConfig.load()
DAY = date(2024, 1, 30)


def customer(ident: int, channel: str) -> Customer:
    return Customer(ident, f"C-{ident}", "Zákazník", channel, None, "active", None, None, None, None, None, None, [])


def billing_order(ident: int, customer_id: int, first_line: int) -> tuple[Row, list[Row]]:
    return (
        {"sales_order_id": ident, "customer_id": customer_id},
        [
            {"sales_order_line_id": first_line, "invoice_price_case": 101.11, "vat_rate": 12, "qty_cases": 3},
            {"sales_order_line_id": first_line + 1, "invoice_price_case": 25, "vat_rate": 21, "qty_cases": 1},
        ],
    )


def drop(
    ident: int,
    order: int,
    line: int,
    cases: float,
    day: date = DAY,
    cargo: tuple[PickedCargo, ...] | None = None,
) -> StopOutcome:
    picked = cargo or (PickedCargo(line, 3, 5), PickedCargo(line + 1, 1, 5))
    point = DeliveryPoint(1, 1, (50.0, 14.0), (None, None), 10)
    shipment = Shipment(ident, order, point, day, sum(item.cases for item in picked), 20, picked)
    arrival = datetime(day.year, day.month, day.day, 10, tzinfo=UTC)
    return StopOutcome({}, shipment, arrival, arrival, cases, True)


def test_invoice_uses_actual_delivered_quantities_and_prepaid_order() -> None:
    world = World(DAY, customers={1: customer(1, "small_retail"), 2: customer(2, "web")})
    made, _ = invoice_day(
        world,
        CONFIG,
        DAY,
        [billing_order(11, 1, 21), billing_order(12, 2, 31)],
        [drop(100, 11, 21, 2.001), drop(101, 11, 21, 0)],
        set(),
    )
    web, road = made["invoice"]
    assert web["due_on"] == DAY and web["sales_order_id"] == 12 and web["shipment_id"] is None
    assert road["issued_on"] == DAY and road["due_on"] == date(2024, 2, 13)
    assert road["shipment_id"] == 100
    road_lines = [line for line in made["invoice_line"] if line["invoice_id"] == road["invoice_id"]]
    assert [(line["qty_cases"], line["net_amount"], line["vat_amount"]) for line in road_lines] == [
        (1.501, 151.77, 18.21),
        (0.5, 12.5, 2.62),
    ]
    assert round(sum(line["qty_cases"] for line in road_lines), 3) == 2.001


def test_collective_bills_each_ka_at_month_close_and_adds_retries_to_their_line() -> None:
    world = World(DAY, customers={1: customer(1, "big_retail"), 2: customer(2, "gas_ka")})
    january, _ = invoice_day(
        world,
        CONFIG,
        DAY,
        [billing_order(11, 1, 21), billing_order(12, 2, 31)],
        [
            drop(100, 11, 21, 2, cargo=(PickedCargo(21, 2, 5),)),
            drop(101, 12, 31, 4),
        ],
        {21},
    )
    assert january["invoice"] == []
    close = date(2024, 1, 31)
    made, _ = invoice_day(
        world,
        CONFIG,
        close,
        [],
        [drop(102, 11, 21, 1, close, (PickedCargo(21, 1, 5),))],
        set(),
    )
    assert [r["due_on"] for r in made["invoice"]] == [date(2024, 3, 31), date(2024, 3, 16)]
    assert all(r["shipment_id"] is None and r["sales_order_id"] is None for r in made["invoice"])
    assert sum(line["sales_order_line_id"] == 21 for line in made["invoice_line"]) == 1
    assert next(line for line in made["invoice_line"] if line["sales_order_line_id"] == 21)["qty_cases"] == 3


def test_prepaid_and_refund_settle_their_gross_through_matching_allocations() -> None:
    world = World(DAY, customers={2: customer(2, "web")})
    made, _ = invoice_day(world, CONFIG, DAY, [billing_order(12, 2, 31)], [], set())
    invoice = made["invoice"][0]
    open_receivable(world, CONFIG, invoice)
    patches: list[Patch] = []
    assert pay_day(world, DAY, made, patches) == {2}
    assert made["payment"][0]["method"] == "prepaid"
    assert made["payment"][0]["amount"] == invoice["gross_amount"] == made["payment_allocation"][0]["amount"]
    assert not world.open_invoices
    credit = write_invoice(
        made,
        CONFIG,
        DAY,
        "DOB-31",
        [BillingLine(31, 12, 2, -1000, 10111, 1200)],
        0,
        credit_reason="damaged",
    )
    open_receivable(world, CONFIG, credit)
    pay_day(world, DAY + timedelta(days=1), made, patches)
    assert made["payment_allocation"][-1]["amount"] == credit["gross_amount"] < 0
    assert not world.open_invoices


def test_payment_allocates_gross_fifo_and_stops_second_dunning() -> None:
    picked = BillingLine(21, 11, 1, 1000, 10000, 1200)
    world = World(DAY, customers={1: customer(1, "small_retail")})
    out = tables()
    a = write_invoice(out, CONFIG, DAY, "FV-1", [picked], 14)
    b = write_invoice(out, CONFIG, DAY, "FV-2", [replace(picked, line_id=22)], 14)
    open_receivable(world, CONFIG, a)
    open_receivable(world, CONFIG, b)
    due = a["due_on"]
    patches: list[Patch] = []
    world.scheduled_payments.clear()
    world.scheduled_payments[due + timedelta(days=8)] = [ScheduledPayment(1, 16800, "transfer")]
    dun_day(world, due + timedelta(days=7), out, patches)
    pay_day(world, due + timedelta(days=8), out, patches)
    assert [(item["invoice_id"], item["amount"]) for item in out["payment_allocation"]] == [
        (a["invoice_id"], 112),
        (b["invoice_id"], 56),
    ]
    assert world.open_invoices[b["invoice_id"]].open_amount == 50
    dun_day(world, due + timedelta(days=21), out, patches)
    assert [(item["invoice_id"], item["level"]) for item in out["dunning"]] == [
        (a["invoice_id"], 1),
        (b["invoice_id"], 1),
        (b["invoice_id"], 2),
    ]
