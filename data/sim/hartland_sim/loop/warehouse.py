"""Observe the relationship between accepted picks and the shipments used for warehouse billing."""

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import NamedTuple

from hartland_sim.loop.pricing import milli
from hartland_sim.loop.routes import DeliveryDay
from hartland_sim.setup.rows import Row


class PickFragment(NamedTuple):
    stock_movement_id: int
    shipment_id: int
    line_id: int
    sku_id: int
    dc_site_id: int
    milli_cases: int


@dataclass(frozen=True, slots=True)
class PickIssue:
    kind: str
    dc_site_id: int
    milli_cases: int
    stock_movement_id: int | None = None
    line_id: int | None = None
    shipment_id: int | None = None
    fragment_milli_cases: int | None = None


@dataclass(frozen=True, slots=True)
class WarehousePicks:
    """One day's evidence. Earlier billed totals carry no line membership in this observation."""

    day: date
    fragments: tuple[PickFragment, ...]
    issues: tuple[PickIssue, ...]
    billed_cases: tuple[tuple[int, int], ...]  # DC, milli-cases from the invoice input rows
    unobserved_prefix: tuple[tuple[int, int], ...]  # DC, billed milli-cases before observation began
    missing_prefix: tuple[date, date] | None = None  # inclusive first and last unobserved dates


@dataclass(frozen=True, slots=True)
class WarehouseMonth:
    """Coverage and opening totals fixed when this loop first observes the month."""

    month: date
    missing_prefix: tuple[date, date] | None = None
    opening_cases: tuple[tuple[int, int], ...] = ()

    @classmethod
    def start(cls, day: date, dcs: Collection[int], cases: Mapping[int, int]) -> "WarehouseMonth":
        month = day.replace(day=1)
        if day == month:
            return cls(month)
        opening = tuple(sorted((dc, cases.get(dc, 0)) for dc in set(dcs) | cases.keys()))
        return cls(month, (month, day - timedelta(days=1)), opening)


class _Load(NamedTuple):
    shipment_id: int
    dc_site_id: int
    milli_cases: int


def _shipment_loads(
    day: DeliveryDay, issues: list[PickIssue]
) -> tuple[dict[int, list[_Load]], dict[int, int], set[int]]:
    billed_cases: Counter[int] = Counter()
    billed: dict[int, tuple[int, int]] = {}
    rows = day.rows.get("shipment", ())
    row_counts = Counter(row["shipment_id"] for row in rows)
    typed_counts = Counter(shipment.shipment_id for shipment in day.new_shipments)
    duplicates = {ident for counts in (row_counts, typed_counts) for ident, count in counts.items() if count > 1}
    disputed = set(duplicates)
    for row in rows:
        shipment_id: int = row["shipment_id"]
        dc: int = row["dc_site_id"]
        qty = milli(row["cases"])
        billed_cases[dc] += qty
        if shipment_id in duplicates:
            issues.append(PickIssue("duplicate_shipment", dc, qty, shipment_id=shipment_id))
            continue
        billed[shipment_id] = (dc, qty)
        if shipment_id not in typed_counts:
            issues.append(PickIssue("missing_shipment", dc, qty, shipment_id=shipment_id))

    by_line: defaultdict[int, list[_Load]] = defaultdict(list)
    for shipment in day.new_shipments:
        ident, dc, qty = shipment.shipment_id, shipment.point.dc_site_id, milli(shipment.cases)
        cargo: Counter[int] = Counter()
        for item in shipment.cargo:
            cargo[item.line_id] += milli(item.cases)
        for line, cases in cargo.items():
            by_line[line].append(_Load(ident, dc, cases))

        if ident in duplicates:
            if ident not in row_counts:
                issues.append(PickIssue("duplicate_shipment", dc, qty, shipment_id=ident))
            continue
        if billed.get(ident) != (dc, qty):
            kind = "shipment_row_mismatch"
        elif cargo.total() != qty or any(cases <= 0 for cases in cargo.values()):
            kind = "shipment_quantity_mismatch"
        else:
            continue
        disputed.add(ident)
        issues.append(PickIssue(kind, dc, qty, shipment_id=ident, fragment_milli_cases=cargo.total()))
    return by_line, billed_cases, disputed


def _line_problem(
    day: date, pick: Row, qty: int, cargo: Sequence[_Load], disputed: set[int], unshipped_status: str | None
) -> str | None:
    if pick["day"] != day or pick["kind"] != "pick" or pick["ref_table"] != "sales_order_line" or qty <= 0:
        return "invalid_movement"
    if not cargo:
        return "held_without_shipment" if unshipped_status == "held" else "quantity_mismatch"
    if any(load.dc_site_id != pick["dc_site_id"] for load in cargo):
        return "dc_mismatch"
    if sum(load.milli_cases for load in cargo) != qty:
        return "quantity_mismatch"
    if any(load.shipment_id in disputed for load in cargo):
        return "disputed_shipment"
    return None


def _issue_order(issue: PickIssue) -> tuple[str, int, int, int, int, int, int]:
    absent = -(2**63) - 1
    return (
        issue.kind,
        issue.dc_site_id,
        issue.milli_cases,
        issue.stock_movement_id if issue.stock_movement_id is not None else absent,
        issue.line_id if issue.line_id is not None else absent,
        issue.shipment_id if issue.shipment_id is not None else absent,
        issue.fragment_milli_cases if issue.fragment_milli_cases is not None else absent,
    )


def observe_picks(
    day: date, delivered: DeliveryDay, movements: Sequence[Row], coverage: WarehouseMonth | None = None
) -> WarehousePicks:
    """Join by original line and DC using only this dispatch's new shipments and written picks."""
    issues: list[PickIssue] = []
    loads, billed, disputed = _shipment_loads(delivered, issues)
    movement_ids = Counter(pick["stock_movement_id"] for pick in movements)
    line_counts = Counter(pick["ref_id"] for pick in movements)

    fragments: list[PickFragment] = []
    for pick in movements:
        movement_id: int = pick["stock_movement_id"]
        line: int | None = pick["ref_id"]
        dc: int = pick["dc_site_id"]
        qty = milli(-pick["qty_cases"])
        if movement_ids[movement_id] > 1:
            issues.append(PickIssue("duplicate_movement", dc, qty, movement_id, line))
            continue
        if line is None:
            kind = "opening_pick" if pick["ref_table"] is None else "invalid_movement"
            issues.append(PickIssue(kind, dc, qty, movement_id))
            continue
        cargo = loads.get(line, [])
        problem = (
            "ambiguous_line"
            if line_counts[line] > 1
            else _line_problem(day, pick, qty, cargo, disputed, delivered.unshipped_status.get(line))
        )
        if problem is not None:
            fragment_cases = sum(load.milli_cases for load in cargo) if line_counts[line] == 1 else None
            issues.append(PickIssue(problem, dc, qty, movement_id, line, fragment_milli_cases=fragment_cases))
            continue
        fragments.extend(
            PickFragment(movement_id, load.shipment_id, line, pick["sku_id"], dc, load.milli_cases) for load in cargo
        )
    for line in loads.keys() - line_counts.keys():
        issues.extend(
            PickIssue("surplus_fragment", load.dc_site_id, load.milli_cases, line_id=line, shipment_id=load.shipment_id)
            for load in loads[line]
        )

    return WarehousePicks(
        day,
        tuple(sorted(fragments)),
        tuple(sorted(issues, key=_issue_order)),
        tuple(sorted(billed.items())),
        coverage.opening_cases if coverage is not None else (),
        coverage.missing_prefix if coverage is not None else None,
    )
