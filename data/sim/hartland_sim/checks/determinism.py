"""The determinism battery's measures (`05` §7, G1 S1.4 T5). A CSV build's identity is its tables, never its
checkpoint: a restored `World` pickles equal, not byte-identical (⚑R201-B, `world.py`).

- `hashes(run)`: the sha256 of each CSV of a build by its table, so two builds of the same inputs compare file by file.
- `closed(run, day)`: the sha256 of each table's rows closed by `day` — what a prolong to `day` must give as a straight
  build to any later day does. Those are setup's tables whole, and of the loop's:
  - the orders of `ordered_on` ≤ `day`, with their lines and their discounts;
  - the visit plans of `planned_day` ≤ `day`, the visits of `day` ≤ `day` with their observations, sightings and
    give-aways, the rep prompts of `generated_on` ≤ `day` (classified on that day);
  - the agreements, conditions, price lists (with their prices), weather and asset purchases (`asset_register`) from a
    day ≤ `day`;
  - the sales plan rows made by `day` (a row of month M, version v is made on the day before M − (E − v) months,
    E the months the roll plans), and supply plan rows issued on the preceding month-end;
  - the stock snapshots, movements, inbound trips and goods receipts (with their lines) through `day`;
  - the shipments, routes, stops, incidents and their cases through `day`, and closed monthly DC invoices.
  - the finance facts posted through `day`: invoices (with their lines), payments (with their allocations),
    dunning, returns (with their requests and request lines) and supplier invoices.
  - shop receipts through the local trading day, with the lines of those receipts.
  A later day can update shipment outcomes, line delivery costs, order and invoice statuses and supplier payment
  dates. These fields are excluded here and compared in full exports ending on the same day.
  The tables a build's end renders (the state tables, the promotions' status) and its own files (`_sim_meta`,
  `_sim_checkpoint`) are not closed documents. Each table's rows count as a sorted list of their text, so the order
  they were appended in does not.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

from hartland_sim.config import WorldConfig
from hartland_sim.dates import add_months, month_end
from hartland_sim.setup.opening import OWN, RENDERED

Keep = Callable[[dict[str, str]], bool]
POSTED_FACTS = {
    "invoice",
    "invoice_line",
    "payment",
    "payment_allocation",
    "dunning",
    "return",
    "return_request_hdr",
    "return_request_line",
    "ap_invoice",
    "shop_receipt",
    "shop_receipt_line",
}


def hashes(run: Path) -> dict[str, str]:
    """Each CSV's sha256 by its file name."""
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(run.glob("*.csv"))}


def _digest(
    path: Path, keep: Keep | None = None, column: str | None = None, *, mutable: tuple[str, ...] = ()
) -> tuple[str, set[str], bool]:
    """The sha256 of `path`'s rows that `keep` keeps (module docstring), and their values of `column` — the ids the
    children's rows are kept by (none without a `column`), and whether any rows were kept."""
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        header = next(reader, [])
        rows = [row for row in reader if keep is None or keep(dict(zip(header, row, strict=True)))]
    for changed in (header.index(name) for name in mutable if name in header):
        for row in rows:
            row[changed] = ""
    out = hashlib.sha256(",".join(header).encode() + b"\n")
    for row in sorted(rows):
        out.update("\x1f".join(row).encode() + b"\n")
    at = header.index(column) if column is not None else None
    return out.hexdigest(), {row[at] for row in rows} if at is not None else set(), bool(rows)


def _within(column: str, parents: set[str]) -> Keep:
    """A row whose `column` names one of `parents`."""
    return lambda row: row[column] in parents


def closed(run: Path, day: date, world: WorldConfig | None = None) -> dict[str, str]:
    """Each table's sha256 over its rows closed by `day` (module docstring), by table."""
    world = world or WorldConfig.load()
    last = day.isoformat()
    ahead = len(world.policies.sales_plan.error_pct)

    def made(row: dict[str, str]) -> bool:
        month = date.fromisoformat(row["month"])
        version = int(row["version"])
        if version == 0:
            return date(month.year - 1, 12, 31) <= day
        return add_months(month, version - ahead) - timedelta(days=1) <= day

    by_date: dict[str, Keep] = {
        "sales_order": lambda row: row["ordered_on"] <= last,
        "price_agreement": lambda row: row["valid_from"] <= last,
        "customer_condition": lambda row: row["month"] <= last,
        "standard_price_list": lambda row: row["valid_from"] <= last,
        "channel_price_list": lambda row: row["valid_from"] <= last,
        "weather_daily": lambda row: row["day"] <= last,
        "visit_plan": lambda row: row["planned_day"] <= last,
        "visit": lambda row: row["day"] <= last,
        "rep_prompt": lambda row: row["generated_on"] <= last,  # generated and classified on its day (G2 S2.2)
        "asset_register": lambda row: row["acquired_on"] <= last,  # setup's, then a purchase's on its day (G2 S2.3)
        "sales_plan": made,
        "supply_plan": lambda row: date.fromisoformat(row["month"]) - timedelta(days=1) <= day,
        "goods_receipt": lambda row: row["received_on"] <= last,
        "inbound_transport": lambda row: row["day"] <= last,
        "stock_day": lambda row: row["day"] <= last,
        "stock_movement": lambda row: row["day"] <= last,
        "shipment": lambda row: row["planned_day"] <= last,
        "route": lambda row: row["day"] <= last,
        "dc_invoice": lambda row: month_end(date.fromisoformat(row["month"])) <= day,
        "invoice": lambda row: row["issued_on"] <= last,
        "payment": lambda row: row["received_on"] <= last,
        "dunning": lambda row: row["sent_on"] <= last,
        "return": lambda row: row["returned_on"] <= last,
        "return_request_hdr": lambda row: row["rr_requested_date"] <= last,
        "ap_invoice": lambda row: row["issued_on"] <= last,
        "shop_receipt": lambda row: row["at"][:10] <= last,
    }
    keys = {
        "sales_order": "sales_order_id",
        "goods_receipt": "goods_receipt_id",
        "route": "route_id",
        "visit": "visit_id",
        "standard_price_list": "standard_price_list_id",
        "channel_price_list": "channel_price_list_id",
        "invoice": "invoice_id",
        "payment": "payment_id",
        "return_request_hdr": "rr_request_number",
        "shop_receipt": "shop_receipt_id",
    }
    mutable_by_table = {
        "shipment": ("status", "delivered_at", "otif"),
        "sales_order": ("status",),
        "invoice": ("status",),
        "ap_invoice": ("paid_on",),
    }
    out = {}
    empty = set()
    ids: dict[str, set[str]] = {}
    for name, keep in by_date.items():
        path = run / f"{name}.csv"
        if path.is_file():
            out[name], ids[name], populated = _digest(
                path, keep, keys.get(name), mutable=mutable_by_table.get(name, ())
            )
            if not populated:
                empty.add(name)
    children = {  # a child's rows by its parent's kept ids, and its own ids when a grandchild needs them
        "sales_order_line": ("sales_order", "sales_order_id", "sales_order_line_id"),
        "goods_receipt_line": ("goods_receipt", "goods_receipt_id", None),
        "route_stop": ("route", "route_id", None),
        "delivery_event": ("route", "route_id", "delivery_event_id"),
        "dispatch_case": ("delivery_event", "delivery_event_id", None),
        "sales_order_line_discount": ("sales_order_line", "sales_order_line_id", None),
        "standard_price": ("standard_price_list", "standard_price_list_id", None),
        "channel_price": ("channel_price_list", "channel_price_list_id", None),
        "visit_observation": ("visit", "visit_id", None),
        "competitor_sighting": ("visit", "visit_id", None),
        "pos_handout": ("visit", "visit_id", None),
        "invoice_line": ("invoice", "invoice_id", None),
        "payment_allocation": ("payment", "payment_id", None),
        "return_request_line": ("return_request_hdr", "rl_request_number", None),
        "shop_receipt_line": ("shop_receipt", "shop_receipt_id", None),
    }
    for name, (parent, column, key) in children.items():
        path = run / f"{name}.csv"
        if path.is_file() and (parent in by_date or parent in ids):  # discounts without the lines' file: whole, below
            out[name], ids[name], populated = _digest(
                path,
                _within(column, ids.get(parent, set())),
                key,
                mutable=("delivery_cost_case",) if name == "sales_order_line" else (),
            )
            if not populated:
                empty.add(name)
    for path in sorted(run.glob("*.csv")):
        name = path.stem
        if name not in out and name not in RENDERED and path.name not in OWN:
            out[name] = _digest(path)[0]
    # A posted fact file may first appear after the cutoff.
    for name in empty & POSTED_FACTS:
        del out[name]
    return dict(sorted(out.items()))
