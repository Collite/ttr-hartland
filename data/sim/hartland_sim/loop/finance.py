"""Invoice actual road deliveries, plus the separate prepaid web order path."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import replace
from datetime import date, timedelta

from hartland_sim.config import WorldConfig
from hartland_sim.dates import is_working_day, next_working_day
from hartland_sim.ids import row_id
from hartland_sim.loop.events import StopOutcome
from hartland_sim.loop.pricing import halere, milli, times
from hartland_sim.loop.routes import line_costs
from hartland_sim.setup.customers import payment_days
from hartland_sim.setup.rows import Row, Tables, row, tables
from hartland_sim.world import BillingLine, World

COLLECTIVE = {"big_retail", "gas_ka"}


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
) -> Row:
    invoice_id = row_id("invoice", invoice_no=number)
    net = [times(line.net_case, line.qty) for line in lines]
    vat = _vat(net, lines)
    header = row(
        "invoice",
        invoice_id=invoice_id,
        invoice_no=number,
        kind="credit_note" if credit_reason else "invoice",
        customer_id=lines[0].customer_id,
        legal_entity_id=row_id("legal_entity", code=config.company.center),
        issued_on=day,
        due_on=day + timedelta(days=days),
        net_amount=sum(net) / 100,
        vat_amount=sum(vat) / 100,
        gross_amount=(sum(net) + sum(vat)) / 100,
        shipment_id=shipment_id,
        sales_order_id=order_id,
        status="open",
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
            for line in lines:
                previous = collective.get(line.line_id)
                collective[line.line_id] = replace(line, qty=line.qty + previous.qty) if previous else line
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
            )

    if is_working_day(day) and next_working_day(day).month != day.month:
        for key in sorted(world.collective_billing):
            held_month, customer_id = key
            if held_month == month:
                lines = list(world.collective_billing.pop(key).values())
                customer = world.customers[customer_id]
                days = payment_days(customer, config)
                write_invoice(out, config, day, f"FV-K-{month:%Y%m}-{customer.code}", lines, days)
    world.billing_lines = {ident: line for ident, line in world.billing_lines.items() if ident in pending}
    return out, delivered
