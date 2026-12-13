"""Accrue factory receipts and actual carrier charges on the landed A/P schema."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta

from hartland_sim.config import WorldConfig
from hartland_sim.dates import month_end
from hartland_sim.ids import row_id
from hartland_sim.loop.finance import Patch, round_ratio
from hartland_sim.loop.pricing import halere, times
from hartland_sim.setup.rows import Tables, row
from hartland_sim.world import World

TERMS_DAYS = 30


def setup_suppliers(world: World, out: Tables) -> None:
    for entity in out["legal_entity"]:
        if entity["role"] != "factory":
            continue
        ident = row_id("supplier", code=entity["code"])
        world.factory_suppliers[entity["legal_entity_id"]] = ident
        out["supplier"].append(
            row(
                "supplier",
                supplier_id=ident,
                code=entity["code"],
                name=entity["name"],
                kind="factory",
                legal_entity_id=entity["legal_entity_id"],
            )
        )
    for carrier in out["carrier"]:
        ident = row_id("supplier", code=carrier["code"])
        world.carrier_suppliers[carrier["carrier_id"]] = ident
        out["supplier"].append(
            row(
                "supplier",
                supplier_id=ident,
                code=carrier["code"],
                name=carrier["name"],
                kind="carrier",
                legal_entity_id=None,
            )
        )


def _invoice(world: World, day: date, supplier: int, kind: str, ref: int, net: int, vat: int, out: Tables) -> None:
    due = day + timedelta(days=TERMS_DAYS)
    ident = row_id("ap_invoice", supplier=supplier, ref_kind=kind, ref_id=ref, issued_on=day)
    out["ap_invoice"].append(
        row(
            "ap_invoice",
            ap_invoice_id=ident,
            supplier_id=supplier,
            issued_on=day,
            due_on=due,
            net_amount=net / 100,
            vat_amount=vat / 100,
            ref_kind=kind,
            ref_id=ref,
            paid_on=None,
        )
    )
    world.supplier_payments_due.setdefault(due, []).append(ident)


def ap_day(
    world: World,
    config: WorldConfig,
    day: date,
    receipts: Tables,
    freight_cases: Mapping[int, int],
    carriers: Mapping[int, tuple[int, int]],
    vats: Mapping[int, int],
    out: Tables,
    patches: list[Patch],
) -> None:
    booked: dict[int, list[tuple[int, int]]] = {}
    for line in receipts["goods_receipt_line"]:
        booked.setdefault(line["goods_receipt_id"], []).append((line["sku_id"], line["qty_cases"]))
    inbound = {trip["inbound_transport_id"]: halere(trip["cost"]) for trip in receipts["inbound_transport"]}
    service_rate = halere(config.finance.vat_pct.served)
    # Split each trip by cumulative cases, preserving its exact cost when all receipts are visible.
    seen: dict[int, int] = {}
    for receipt in receipts["goods_receipt"]:
        po_id: int = receipt["purchase_order_id"]
        purchase = world.purchase_orders[po_id]
        prices = {line.sku_id: halere(line.price_case) for line in purchase.lines}
        receipt_lines = booked[receipt["goods_receipt_id"]]
        goods: dict[int, int] = {}
        for sku, qty in receipt_lines:
            rate = vats[sku]
            goods[rate] = goods.get(rate, 0) + times(prices[sku], qty * 1000)
        trip_id: int = receipt["inbound_transport_id"]
        earlier = seen.get(trip_id, 0)
        now = earlier + sum(qty for _, qty in receipt_lines)
        seen[trip_id] = now
        cost = inbound[trip_id]
        basis = freight_cases[trip_id]
        freight = round_ratio(cost * now, basis) - round_ratio(cost * earlier, basis)
        goods[service_rate] = goods.get(service_rate, 0) + freight
        vat = sum(round_ratio(cents * rate, 10_000) for rate, cents in goods.items())
        factory = row_id("legal_entity", code=purchase.supplier)
        _invoice(world, day, world.factory_suppliers[factory], "purchase_order", po_id, sum(goods.values()), vat, out)

    for carrier, actual_cents in carriers.values():
        world.carrier_accruals[carrier] = world.carrier_accruals.get(carrier, 0) + actual_cents
    if day == month_end(day):
        for carrier, net in sorted(world.carrier_accruals.items()):
            vat = round_ratio(net * service_rate, 10_000)
            _invoice(world, day, world.carrier_suppliers[carrier], "route_batch", carrier, net, vat, out)
        world.carrier_accruals.clear()
    for invoice in world.supplier_payments_due.pop(day, ()):
        patches.append(("ap_invoice", invoice, {"paid_on": day}))
