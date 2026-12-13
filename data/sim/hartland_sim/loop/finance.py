"""Invoice actual road deliveries, plus the separate prepaid web order path."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import replace
from datetime import date, timedelta

from hartland_sim.config import StoriesConfig, WorldConfig
from hartland_sim.dates import is_working_day, next_working_day
from hartland_sim.ids import row_id
from hartland_sim.loop.events import StopOutcome
from hartland_sim.loop.pricing import credit_check, halere, milli, times
from hartland_sim.loop.routes import line_costs
from hartland_sim.rng import rng, seed_of
from hartland_sim.setup.customers import payment_days
from hartland_sim.setup.rows import Row, Tables, row, tables
from hartland_sim.world import BillingLine, HeldOrder, OpenInvoice, ScheduledPayment, World

COLLECTIVE = {"big_retail", "gas_ka"}
Patch = tuple[str, int, Row]


def round_ratio(num: int, den: int) -> int:
    whole, rest = divmod(num, den)
    return whole + (2 * rest > den or (2 * rest == den and whole % 2 == 1))


def _vat(net: Sequence[int], lines: Sequence[BillingLine]) -> list[int]:
    """Round VAT once per rate, allocating any residual haléře to the closest line amounts."""
    groups: defaultdict[int, list[int]] = defaultdict(list)
    for i, line in enumerate(lines):
        groups[line.vat_rate].append(i)
    vat = [0] * len(lines)
    for rate, group in groups.items():
        residuals = []
        total = 0
        for i in group:
            exact = net[i] * rate
            vat[i], remainder = divmod(exact, 10_000)
            residuals.append((i, remainder))
            total += exact
        missing = round_ratio(total, 10_000) - sum(vat[i] for i in group)
        for i, _ in sorted(residuals, key=lambda x: (-x[1], lines[x[0]].line_id))[:missing]:
            vat[i] += 1
    return vat


def write_invoice(
    out: Tables,
    config: WorldConfig,
    day: date,
    number: str,
    lines: Sequence[BillingLine],
    days: int,
    *,
    order_id: int | None = None,
    shipment_id: int | None = None,
    credit_reason: str | None = None,
    intercompany: bool = False,
) -> Row:
    invoice_id = row_id("invoice", invoice_no=number)
    net = [times(line.net_case, line.qty) for line in lines]
    vat = _vat(net, lines)
    header = row(
        "invoice",
        invoice_id=invoice_id,
        invoice_no=number,
        kind="intercompany" if intercompany else "credit_note" if credit_reason else "invoice",
        customer_id=lines[0].customer_id,
        legal_entity_id=row_id("legal_entity", code=config.company.center),
        issued_on=day,
        due_on=day + timedelta(days=days),
        net_amount=sum(net) / 100,
        vat_amount=sum(vat) / 100,
        gross_amount=(sum(net) + sum(vat)) / 100,
        shipment_id=shipment_id,
        sales_order_id=order_id,
        status="paid" if intercompany else "open",
    )
    out["invoice"].append(header)
    for line, amount, tax in zip(lines, net, vat, strict=True):
        out["invoice_line"].append(
            row(
                "invoice_line",
                invoice_line_id=row_id("invoice_line", invoice_no=number, line=line.line_id),
                invoice_id=invoice_id,
                sales_order_line_id=line.line_id,
                qty_cases=line.qty / 1000,
                net_amount=amount / 100,
                vat_rate=line.vat_rate / 100,
                vat_amount=tax / 100,
                credit_reason=credit_reason,
            )
        )
    return header


def invoice_day(
    world: World,
    config: WorldConfig,
    day: date,
    orders: Sequence[tuple[Row, list[Row]]],
    drops: Sequence[StopOutcome],
    pending: Collection[int],
) -> tuple[Tables, list[BillingLine]]:
    out = tables()
    for order, rows in orders:
        customer_id: int = order["customer_id"]
        order_id: int = order["sales_order_id"]
        lines = [
            BillingLine(
                r["sales_order_line_id"],
                order_id,
                customer_id,
                milli(r["qty_cases"]),
                halere(r["invoice_price_case"]),
                halere(r["vat_rate"]),
                r["sku_id"],
                order["order_no"],
                r["line_no"],
            )
            for r in rows
        ]
        world.billing_lines.update((line.line_id, line) for line in lines)
        if lines and world.customers[customer_id].channel == "web":
            write_invoice(out, config, day, f"FV-W-{order_id}", lines, 0, order_id=order_id)

    delivered = []
    month = day.replace(day=1)
    for stop in drops:
        qty = milli(stop.delivered_cases)
        if not qty:
            continue
        shipment = stop.shipment
        # The same largest-remainder allocator as route charges, here allocating thousandths of a case.
        quantities = line_costs(shipment.cargo, qty)
        lines = [replace(world.billing_lines[line], qty=cases) for line, cases in quantities.items() if cases]
        delivered.extend(lines)
        customer = world.customers[lines[0].customer_id]
        if customer.channel in COLLECTIVE:
            collective = world.collective_billing.setdefault((month, customer.customer_id), {})
            accrued = world.collective_exposure.get(customer.customer_id, 0)
            for line in lines:
                previous = collective.get(line.line_id)
                merged = replace(line, qty=line.qty + previous.qty) if previous else line
                collective[line.line_id] = merged
                accrued += times(merged.net_case, merged.qty) - (
                    times(previous.net_case, previous.qty) if previous else 0
                )
            world.collective_exposure[customer.customer_id] = accrued
        elif customer.channel != "web":
            days = payment_days(customer, config)
            write_invoice(
                out,
                config,
                day,
                f"FV-D-{shipment.shipment_id}",
                lines,
                days,
                order_id=shipment.sales_order_id,
                shipment_id=shipment.shipment_id,
                intercompany=config.shops is not None and customer.channel == "own_shops",
            )

    if is_working_day(day) and next_working_day(day).month != day.month:
        for key in sorted(world.collective_billing):
            held_month, customer_id = key
            if held_month == month:
                lines = list(world.collective_billing.pop(key).values())
                customer = world.customers[customer_id]
                days = payment_days(customer, config)
                write_invoice(out, config, day, f"FV-K-{month:%Y%m}-{customer.code}", lines, days)
                world.collective_exposure.pop(customer_id, None)
    consume_delivery(world, delivered, pending)
    return out, delivered


def reserve_order(world: World, order: Row, lines: Sequence[Row]) -> None:
    customer_id: int = order["customer_id"]
    if world.customers[customer_id].channel == "web":
        return
    amounts = world.open_orders.setdefault(customer_id, {})
    amounts.update(
        {r["sales_order_line_id"]: times(halere(r["invoice_price_case"]), milli(r["qty_cases"])) for r in lines}
    )


def consume_delivery(world: World, delivered: Sequence[BillingLine], pending: Collection[int]) -> None:
    for line in delivered:
        held = world.billing_lines[line.line_id]
        if line.qty > held.qty:
            raise ValueError(f"deliveries exceed ordered cases for sales order line {line.line_id}")
        left = replace(held, qty=held.qty - line.qty)
        world.billing_lines[line.line_id] = left
        if (exposure := world.open_orders.get(line.customer_id)) is not None and line.line_id in exposure:
            exposure[line.line_id] = times(left.net_case, left.qty)
    for ident in world.billing_lines.keys() - pending:
        line = world.billing_lines.pop(ident)
        exposure = world.open_orders.get(line.customer_id)
        if exposure is not None:
            exposure.pop(ident, None)
            if not exposure:
                del world.open_orders[line.customer_id]


def release_held(world: World, config: WorldConfig, day: date, patches: list[Patch]) -> list[HeldOrder]:
    released = []
    for customer_id in tuple(world.held_orders):
        held = world.held_orders[customer_id]
        customer = world.customers[customer_id]
        for ident, item in tuple(held.items()):
            ordered_on: date = item.head["ordered_on"]
            if (day - ordered_on).days >= 30:
                status = "cancelled"
            else:
                status, _ = credit_check(world, config, customer, day, item.value)
                if status == "held":
                    continue
                reserve_order(world, item.head, item.lines)
                released.append(item)
            patches.append(("sales_order", ident, {"status": status}))
            del held[ident]
        if not held:
            del world.held_orders[customer_id]
    return released


def _behaviour(customer_id: int, config: WorldConfig) -> str:
    mix = config.finance.payment_behaviour
    draw = rng("payment", customer_id, "behaviour").random()
    if draw < mix.on_time:
        return "punctual"
    if draw < mix.on_time + mix.late_14:
        return "slow"
    if draw < mix.on_time + mix.late_14 + mix.late_30:
        return "chronic_late"
    return "occasional_late"


def setup_payments(world: World, config: WorldConfig, stories: StoriesConfig) -> None:
    world.payment_behaviour = {ident: _behaviour(ident, config) for ident in world.customers}
    credit = stories.anomaly("A-14")
    if credit.enabled:
        world.credit_series_month = credit.parameters["month"]
        pins = [c.customer_id for c in world.customers.values() if "crosses_credit_limit" in c.traits]
        if pins:
            (world.credit_series_customer,) = pins
            world.payment_behaviour[pins[0]] = "punctual"
    anomaly = stories.anomaly("A-1")
    if not anomaly.enabled:
        return
    low, high = anomaly.parameters["chronic_days_late"]
    world.chronic_days = (low, high)
    world.occasional_late_share = anomaly.parameters["occasional_share_late"]
    pool = []
    for customer in world.customers.values():
        if "chronic_late_payer" in customer.traits:
            world.payment_behaviour[customer.customer_id] = "chronic_late"
        elif customer.status == "active" and not customer.traits and customer.channel in {"small_retail", "horeca"}:
            pool.append(customer.customer_id)
    pool.sort(key=lambda ident: seed_of("payment", ident, "occasional-pin"))
    world.occasional_pins = tuple(pool[: anomaly.parameters["occasional"]])
    world.payment_behaviour.update(dict.fromkeys(world.occasional_pins, "occasional_late"))


def _offset(world: World, config: WorldConfig, customer_id: int, invoice_id: int) -> int:
    draw = rng("payment", customer_id, invoice_id, "offset")
    kind = world.payment_behaviour.get(customer_id)
    if kind is None:
        kind = world.payment_behaviour[customer_id] = _behaviour(customer_id, config)
    if "chronic_late_payer" in world.customers[customer_id].traits:
        low, high = world.chronic_days
    elif kind == "chronic_late":
        low, high = 15, 45
    elif kind == "slow":
        low, high = 1, 10
    elif kind == "occasional_late" and draw.random() < (
        world.occasional_late_share if customer_id in world.occasional_pins else 0.15
    ):
        low, high = 20, 40
    else:
        low, high = -3, 2
    return int(draw.integers(low, high + 1))


def open_receivable(world: World, config: WorldConfig, header: Row) -> None:
    """Keep the original gross for cash allocation and original net for the credit limit."""
    if header["kind"] == "intercompany":
        return
    ident: int = header["invoice_id"]
    customer_id: int = header["customer_id"]
    day: date = header["issued_on"]
    due: date = header["due_on"]
    net, gross = halere(header["net_amount"]), halere(header["gross_amount"])
    if not gross:
        header["status"] = "paid"
        return
    if world.invoice_index is None:
        world.invoice_index = {}
        for existing in world.open_invoices.values():
            world.invoice_index.setdefault(existing.customer_id, {})[existing.invoice_id] = None
    world.open_invoices[ident] = OpenInvoice(
        ident, customer_id, day, due, net / 100, gross, gross, net, header["invoice_no"]
    )
    world.invoice_index.setdefault(customer_id, {})[ident] = None
    if gross < 0 or world.customers[customer_id].channel == "web":
        # A signed customer refund clears its credit note via the same incoming-cash ledger.
        method = "transfer" if gross < 0 else "prepaid"
        when = day + timedelta(days=1) if gross < 0 else day
        world.scheduled_payments.setdefault(when, []).append(ScheduledPayment(customer_id, gross, method, ident))
        return
    when = max(day, due + timedelta(days=_offset(world, config, customer_id, ident)))
    partial = rng("payment", customer_id, ident, "partial").random() < 0.03 and gross > 1
    first = gross // 2 if partial else gross
    world.scheduled_payments.setdefault(when, []).append(ScheduledPayment(customer_id, first, "transfer"))
    if partial:
        world.scheduled_payments.setdefault(when + timedelta(days=7), []).append(
            ScheduledPayment(customer_id, gross - first, "transfer")
        )
    world.scheduled_dunning.setdefault(due + timedelta(days=1), []).append((ident, 0))
    for level, delay in enumerate(config.finance.dunning_days_overdue, start=1):
        world.scheduled_dunning.setdefault(due + timedelta(days=delay), []).append((ident, level))


def pay_day(world: World, day: date, out: Tables, patches: list[Patch]) -> set[int]:
    seq: Counter[int] = Counter()
    paid_customers = set()
    for payment in world.scheduled_payments.pop(day, ()):
        customer_id = payment.customer_id
        specific = payment.invoice_id
        invoices = [world.open_invoices[specific]] if specific is not None else world.customer_invoices(customer_id)
        remaining = payment.amount
        allocations = []
        seq[customer_id] += 1
        payment_id = row_id("payment", customer=customer_id, received_on=day, seq=seq[customer_id])
        for invoice in invoices:
            if not remaining:
                break
            if invoice.gross_open <= 0 and specific is None:
                continue
            applied = min(remaining, invoice.gross_open) if remaining > 0 else remaining
            ident = invoice.invoice_id
            balance = invoice.gross_open - applied
            remaining -= applied
            allocations.append(row("payment_allocation", payment_id=payment_id, invoice_id=ident, amount=applied / 100))
            if balance:
                net = round_ratio(balance * invoice.net_original, invoice.gross_original)
                world.open_invoices[ident] = replace(invoice, open_amount=net / 100, gross_open=balance)
            else:
                del world.open_invoices[ident]
                assert world.invoice_index is not None
                del world.invoice_index[customer_id][ident]
                if not world.invoice_index[customer_id]:
                    del world.invoice_index[customer_id]
            status = "paid" if not balance else "overdue" if day > invoice.due_on else "partly_paid"
            patches.append(("invoice", ident, {"status": status}))
        if remaining:
            raise ValueError(f"unallocated receipt for customer {customer_id} on {day}: {remaining} haléře")
        out["payment"].append(
            row(
                "payment",
                payment_id=payment_id,
                customer_id=customer_id,
                received_on=day,
                amount=payment.amount / 100,
                method=payment.method,
            )
        )
        out["payment_allocation"].extend(allocations)
        paid_customers.add(customer_id)
    return paid_customers


def dun_day(world: World, day: date, out: Tables, patches: list[Patch]) -> None:
    for ident, level in world.scheduled_dunning.pop(day, ()):
        invoice = world.open_invoices.get(ident)
        if invoice is None:
            continue
        if level == 0:
            patches.append(("invoice", ident, {"status": "overdue"}))
        else:
            out["dunning"].append(
                row(
                    "dunning",
                    dunning_id=row_id("dunning", invoice_no=invoice.invoice_no, level=level),
                    invoice_id=ident,
                    level=level,
                    sent_on=day,
                )
            )
