from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

from hartland_sim.checks.czech import assert_czech_all
from hartland_sim.config import WorldConfig, inventory
from hartland_sim.ids import row_id
from hartland_sim.loop.events import StopOutcome
from hartland_sim.loop.finance import Patch, dun_day, invoice_day, open_receivable, pay_day, release_held, write_invoice
from hartland_sim.loop.finance_returns import returns_day
from hartland_sim.loop.payables import ap_day
from hartland_sim.loop.pricing import credit_check
from hartland_sim.loop.routes import DeliveryPoint, PickedCargo, Shipment
from hartland_sim.loop.supply import PickOrder
from hartland_sim.setup.rows import Row, columns, tables
from hartland_sim.world import BillingLine, Customer, HeldOrder, Purchase, PurchaseLine, ScheduledPayment, World

CONFIG = WorldConfig.load()
DAY = date(2024, 1, 30)


def customer(ident: int, channel: str) -> Customer:
    return Customer(ident, f"C-{ident}", "Zákazník", channel, None, "active", None, None, None, None, None, None, [])


def billing_order(ident: int, customer_id: int, first_line: int) -> tuple[Row, list[Row]]:
    return (
        {"sales_order_id": ident, "customer_id": customer_id, "order_no": f"OBJ-{ident}"},
        [
            {
                "sales_order_line_id": first_line,
                "sku_id": 1,
                "line_no": 1,
                "invoice_price_case": 101.11,
                "vat_rate": 12,
                "qty_cases": 3,
            },
            {
                "sales_order_line_id": first_line + 1,
                "sku_id": 2,
                "line_no": 2,
                "invoice_price_case": 25,
                "vat_rate": 21,
                "qty_cases": 1,
            },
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


def test_delivered_own_shop_replenishment_stays_out_of_external_collections() -> None:
    world = World(DAY, customers={1: customer(1, "own_shops"), 2: customer(2, "small_retail")})
    made, delivered = invoice_day(
        world,
        CONFIG,
        DAY,
        [billing_order(11, 1, 21), billing_order(12, 2, 31)],
        [drop(100, 11, 21, 2), drop(101, 12, 31, 4)],
        set(),
    )
    internal, external = made["invoice"]
    assert (internal["kind"], internal["status"], internal["due_on"]) == ("intercompany", "paid", DAY)
    assert sum(r["qty_cases"] for r in made["invoice_line"] if r["invoice_id"] == internal["invoice_id"]) == 2
    for header in made["invoice"]:
        open_receivable(world, CONFIG, header)
    assert set(world.open_invoices) == {external["invoice_id"]}
    assert all(payment.customer_id == 2 for payments in world.scheduled_payments.values() for payment in payments)
    assert all(ident == external["invoice_id"] for due in world.scheduled_dunning.values() for ident, _ in due)
    returns_day(world, CONFIG, DAY, [line for line in delivered if line.customer_id == 1], set(), {1: 6, 2: 6}, made)
    assert not made["return"] and len(made["invoice"]) == 2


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


def test_held_orders_wait_for_capacity_then_release_or_expire() -> None:
    store = customer(1, "small_retail")
    world = World(DAY, customers={1: store})
    head, lines = billing_order(11, 1, 21)
    head["ordered_on"] = DAY
    item = HeldOrder(head, lines, 60_000, PickOrder(1, 1, True, ()))
    old_head = {**head, "sales_order_id": 10, "ordered_on": DAY - timedelta(days=29)}
    world.held_orders[1] = {10: replace(item, head=old_head), 11: item}
    out = tables()
    invoice = write_invoice(out, CONFIG, DAY, "FV-OLD", [BillingLine(99, 99, 1, 1000, 100, 1200)], 14)
    open_receivable(world, CONFIG, invoice)
    assert credit_check(world, CONFIG, store, DAY, 60_000) == ("held", "credit_limit")
    patches: list[Patch] = []
    assert release_held(world, CONFIG, DAY + timedelta(days=1), patches) == []
    assert patches == [("sales_order", 10, {"status": "cancelled"})]
    world.scheduled_payments.clear()
    world.scheduled_payments[DAY + timedelta(days=1)] = [ScheduledPayment(1, 112, "transfer")]
    pay_day(world, DAY + timedelta(days=1), out, patches)
    assert release_held(world, CONFIG, DAY + timedelta(days=2), patches) == [item]
    assert patches[-1] == ("sales_order", 11, {"status": "released"})
    assert not world.held_orders


def test_fractional_delivered_return_has_signed_credit_and_au_piece_grain() -> None:
    config = replace(
        CONFIG,
        finance=replace(CONFIG.finance, return_line_share=1),
        documents=replace(CONFIG.documents, letter_share_per_return=1),
    )
    world = World(DAY, customers={1: customer(1, "small_retail")})
    line = BillingLine(21, 11, 1, 500, 10000, 1200, 1, "OBJ-11", 1)
    made = tables()
    returns_day(world, config, DAY, [line], {21}, {1: 12}, made)
    returns_day(world, config, DAY + timedelta(days=1), [line], set(), {1: 12}, made)
    assert len(made["return"]) == 1
    assert made["return"][0]["qty_cases"] == 0.5
    assert made["invoice_line"][0]["qty_cases"] == -0.5
    assert made["invoice"][0]["gross_amount"] == -56
    head, item = made["return_request_hdr"][0], made["return_request_line"][0]
    assert tuple(head) == columns("return_request_hdr") and tuple(item) == columns("return_request_line")
    assert head["source"] == "generated" and head["document_id"] is None
    assert item["rl_quantity"] == 6 and item["rl_unit_price"] == 8.33
    assert_czech_all(inventory().codes["return_reason"].values(), what="return reasons")


def test_payables_count_receipt_freight_once_and_only_actual_carrier_costs() -> None:
    day = date(2024, 1, 31)
    factory = row_id("legal_entity", code="HKO")
    world = World(day, factory_suppliers={factory: 10}, carrier_suppliers={50: 20})
    for ident in (101, 102):
        world.purchase_orders[ident] = Purchase(
            f"PO-{ident}",
            "HKO",
            1,
            DAY,
            day,
            (PurchaseLine(1, "SKU", 1, 100),),
            True,
        )
    receipts = tables()
    receipts["goods_receipt"] = [
        {"goods_receipt_id": ident, "purchase_order_id": ident, "inbound_transport_id": 1} for ident in (101, 102)
    ]
    receipts["goods_receipt_line"] = [{"goods_receipt_id": ident, "sku_id": 1, "qty_cases": 1} for ident in (101, 102)]
    receipts["inbound_transport"] = [{"inbound_transport_id": 1, "cost": 30.01}]
    made = tables()
    patches: list[Patch] = []
    ap_day(world, CONFIG, day, receipts, {1: 2}, {15: (50, 18000), 16: (50, 200)}, {1: 1200}, made, patches)
    first, second, carrier = made["ap_invoice"]
    assert (first["net_amount"], second["net_amount"], carrier["net_amount"]) == (115, 115.01, 182)
    assert carrier["paid_on"] is None
    assert not patches
    due = day + timedelta(days=30)
    ap_day(world, CONFIG, due, tables(), {}, {}, {}, made, patches)
    assert patches == [
        ("ap_invoice", invoice["ap_invoice_id"], {"paid_on": due}) for invoice in (first, second, carrier)
    ]
