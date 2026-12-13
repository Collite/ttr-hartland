"""Goods returns and AU request facts use only quantities that reached a customer."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from datetime import date

from hartland_sim.config import WorldConfig
from hartland_sim.ids import row_id
from hartland_sim.loop.finance import open_receivable, round_ratio, write_invoice
from hartland_sim.rng import rng
from hartland_sim.setup.rows import Tables, row
from hartland_sim.world import BillingLine, World

REASONS = ("damaged", "wrong", "expired")
RESOLUTIONS = ("refund", "exchange", "replacement")


def returns_day(
    world: World,
    config: WorldConfig,
    day: date,
    delivered: Sequence[BillingLine],
    pending: Collection[int],
    units: Mapping[int, int],
    out: Tables,
) -> None:
    by_line: dict[int, BillingLine] = {}
    for line in delivered:
        if config.shops is not None and world.customers[line.customer_id].channel == "own_shops":
            continue  # Internal transfers don't generate consumer credit notes or external refunds.
        prior = by_line.get(line.line_id)
        by_line[line.line_id] = replace(line, qty=line.qty + prior.qty) if prior else line
    for ident, line in by_line.items():
        if ident in world.returned_lines:
            continue
        draw = rng("return", ident)
        if draw.random() >= config.finance.return_line_share:
            continue
        world.returned_lines[ident] = None
        reason = REASONS[int(draw.integers(len(REASONS)))]
        qty = min(line.qty, 1000)
        number = f"DOB-{ident}"
        credit = write_invoice(
            out,
            config,
            day,
            number,
            [replace(line, qty=-qty)],
            0,
            order_id=line.order_id,
            credit_reason=reason,
        )
        open_receivable(world, config, credit)
        out["return"].append(
            row(
                "return",
                return_id=row_id("return", order_no=line.order_no, line_no=line.line_no, returned_on=day),
                customer_id=line.customer_id,
                sales_order_line_id=ident,
                returned_on=day,
                qty_cases=qty / 1000,
                reason=reason,
                credit_invoice_id=credit["invoice_id"],
            )
        )
        pieces = round_ratio(qty * units[line.sku_id], 1000)
        if pieces and draw.random() < config.documents.letter_share_per_return:
            resolution = RESOLUTIONS[int(draw.integers(len(RESOLUTIONS)))]
            _request(world, day, line, pieces, units[line.sku_id], reason, resolution, out)
    for ident in world.returned_lines.keys() - pending:
        del world.returned_lines[ident]


def _request(
    world: World, day: date, line: BillingLine, pieces: int, case_size: int, reason: str, resolution: str, out: Tables
) -> None:
    request = row_id("return_request_hdr", customer=line.customer_id, requested_date=day, seq=line.line_id)
    out["return_request_hdr"].append(
        row(
            "return_request_hdr",
            rr_request_number=request,
            rr_customer_sk=line.customer_id,
            rr_order_number=line.order_id,
            rr_channel=world.customers[line.customer_id].channel,
            rr_requested_date=day,
            document_id=None,
            source="generated",
        )
    )
    out["return_request_line"].append(
        row(
            "return_request_line",
            rl_line_id=row_id("return_request_line", request=request, line_no=1),
            rl_request_number=request,
            rl_line_no=1,
            rl_item_sk=line.sku_id,
            rl_quantity=pieces,
            rl_unit_price=round_ratio(line.net_case, case_size) / 100,
            rl_reason="damaged" if reason == "damaged" else "other",
            rl_requested_resolution=resolution,
            rl_requested_variant_sk=None,
            rl_state="received",
            rl_way=None,
            rl_customer_sk=line.customer_id,
        )
    )
