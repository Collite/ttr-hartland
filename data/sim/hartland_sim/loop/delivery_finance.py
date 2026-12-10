"""Delivery charges on existing sales lines and monthly warehouse accruals."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date

from hartland_sim.config import WarehouseRate
from hartland_sim.dates import month_end
from hartland_sim.ids import row_id
from hartland_sim.loop.pricing import halere, milli, times
from hartland_sim.loop.routes import DeliveryState, RoadRoute
from hartland_sim.setup.rows import Row, row


def replace_planned_costs(state: DeliveryState, due: Sequence[RoadRoute], actual: Mapping[int, int]) -> dict[int, int]:
    """Replace the due plans' charges while keeping previous-day and future-day shares."""
    difference: defaultdict[int, int] = defaultdict(int, actual)
    for route in due:
        for line, cents in route.rows.line_cost_cents.items():
            difference[line] -= cents
    totals = {line: state.line_cost_cents.get(line, 0) + change for line, change in difference.items()}
    state.line_cost_cents.update(totals)
    return totals


def warehouse_day(
    state: DeliveryState,
    day: date,
    new_shipments: Sequence[Row],
    dc_codes: Mapping[int, str],
    rates: Mapping[str, WarehouseRate],
) -> list[Row]:
    """Count original warehouse picks once, including shipments awaiting a road assignment."""
    for shipment in new_shipments:
        dc: int = shipment["dc_site_id"]
        state.warehouse_cases[dc] = state.warehouse_cases.get(dc, 0) + milli(shipment["cases"])
    if day != month_end(day):
        return []
    month = day.replace(day=1)
    invoices = []
    for dc, code in sorted(dc_codes.items()):
        rate = rates.get(code)
        if rate is None:
            continue
        cases = state.warehouse_cases.get(dc, 0)
        fixed, handling = halere(rate.fixed_amount), halere(rate.rate_per_case)
        amount = fixed + times(handling, cases)
        invoices.append(
            row(
                "dc_invoice",
                dc_invoice_id=row_id("dc_invoice", dc=dc, month=month),
                dc_site_id=dc,
                month=month,
                fixed_amount=fixed / 100,
                cases_handled=cases / 1000,
                rate_per_case=handling / 100,
                amount=amount / 100,
            )
        )
    state.warehouse_cases.clear()
    return invoices
