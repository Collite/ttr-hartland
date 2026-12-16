"""Validate the two exact-cost CSVs against an independently approved version-1 register."""

from __future__ import annotations

import calendar
import csv
import io
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Literal, NamedTuple

from hartland_sim.config import inventory
from hartland_sim.ids import row_id
from hartland_sim.io.csv_writer import CsvWriter, cells

_POOL = "cost_pool.csv"
_ALLOCATION = "cost_allocation.csv"
_REGISTER = "register.json"
_SOURCE = {"delivery": "route", "warehouse": "dc_invoice", "marketing": "campaign_charge"}


@dataclass(frozen=True)
class Expectation:
    snapshot_id: str
    recognition_month_end: date
    available_through: date
    manifest_sha256: str
    register_sha256: str
    parent_line_ids: frozenset[int]
    empty: bool


@dataclass(frozen=True)
class Receipt:
    snapshot_id: str
    manifest_sha256: str
    pool_rows: int
    allocation_rows: int


class _Pool(NamedTuple):
    pool_id: int
    cost_kind: str
    source_kind: str
    source_id: int
    event_kind: str
    source_month: date
    recognized_on: date
    available_on: date
    posted_halere: int
    unallocated_halere: int
    unallocated_reason: str | None
    reverses_pool_id: int | None


@dataclass(frozen=True)
class _Event:
    pool: _Pool
    replaces_pool_id: int | None
    basis: dict[int, int]
    shares: dict[int, int]


_POOL_COLUMNS = _Pool._fields
_ALLOCATION_COLUMNS = ("pool_id", "sales_order_line_id", "allocated_halere")
_POOL_INTEGERS = ("pool_id", "source_id", "posted_halere", "unallocated_halere", "reverses_pool_id")
_REGISTER_COLUMNS = (*_POOL_COLUMNS, "physical_source_id", "revision", "replaces_pool_id", "basis", "shares")


def _index[K, V](pairs: Iterable[tuple[K, V]], label: str) -> dict[K, V]:
    result: dict[K, V] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate {label}: {key!r}")
        result[key] = value
    return result


def _ordered_index[V](pairs: Iterable[tuple[int, V]], label: str) -> dict[int, V]:
    result = _index(pairs, label)
    if any(first > second for first, second in pairwise(result)):
        raise ValueError(f"{label} must be in signed ascending order")
    return result


def _json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    return _index(pairs, "JSON field")


def _read_json(payload: bytes) -> object:
    return json.loads(payload.decode("utf-8"), object_pairs_hook=_json_object)


def _fields(value: object, names: tuple[str, ...], label: str) -> dict[str, object]:
    if not isinstance(value, dict) or value.keys() != set(names):
        raise ValueError(f"unexpected fields in {label}")
    return value


def _array(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError(f"{label} must be nonempty text")
    return value


def _integer(value: object, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be an integer")
    return value


def _bigint(value: object, label: str) -> int:
    number = _integer(value, label)
    if not -(2**63) <= number < 2**63:
        raise ValueError(f"{label} is outside signed BIGINT")
    return number


def _nullable_id(value: object, label: str) -> int | None:
    return None if value is None else _bigint(value, label)


def _date(value: object, label: str) -> date:
    text = _text(value, label)
    day = date.fromisoformat(text)
    if day.isoformat() != text:
        raise ValueError(f"{label} must use YYYY-MM-DD")
    return day


def _pool(row: Mapping[str, object]) -> _Pool:
    reason = row["unallocated_reason"]
    return _Pool(
        _bigint(row["pool_id"], "pool_id"),
        _text(row["cost_kind"], "cost_kind"),
        _text(row["source_kind"], "source_kind"),
        _bigint(row["source_id"], "source_id"),
        _text(row["event_kind"], "event_kind"),
        _date(row["source_month"], "source_month"),
        _date(row["recognized_on"], "recognized_on"),
        _date(row["available_on"], "available_on"),
        _bigint(row["posted_halere"], "posted_halere"),
        _bigint(row["unallocated_halere"], "unallocated_halere"),
        None if reason is None else _text(reason, "unallocated_reason"),
        _nullable_id(row["reverses_pool_id"], "reverses_pool_id"),
    )


def _line_values(value: object, array: Literal["basis", "shares"]) -> dict[int, int]:
    name = "weight" if array == "basis" else "allocated_halere"
    rows = (_fields(item, ("sales_order_line_id", name), array) for item in _array(value, array))
    return _ordered_index(
        (
            (
                _bigint(row["sales_order_line_id"], "sales_order_line_id"),
                _integer(row[name], name) if name == "weight" else _bigint(row[name], name),
            )
            for row in rows
        ),
        f"{array} line ID",
    )


def _event(value: object) -> _Event:
    row = _fields(value, _REGISTER_COLUMNS, "register entry")
    _text(row["physical_source_id"], "physical_source_id")
    _text(row["revision"], "revision")
    return _Event(
        _pool(row),
        _nullable_id(row["replaces_pool_id"], "replaces_pool_id"),
        _line_values(row["basis"], "basis"),
        _line_values(row["shares"], "shares"),
    )


def _weighted_shares(amount: int, basis: Mapping[int, int], total_weight: int) -> dict[int, int]:
    """Apply the v1 remainder rule to the independently approved basis with exact integers."""
    shares: dict[int, int] = {}
    remainders: list[tuple[int, int]] = []
    for line, weight in basis.items():
        shares[line], remainder = divmod(amount * weight, total_weight)
        remainders.append((line, remainder))
    missing = amount - sum(shares.values())
    if missing:
        for line, _ in sorted(remainders, key=lambda entry: (-entry[1], entry[0]))[:missing]:
            shares[line] += 1
    return {line: share for line, share in shares.items() if share}


def _posting(event: _Event) -> None:
    pool = event.pool
    if pool.reverses_pool_id is not None or pool.posted_halere < 0 or any(v <= 0 for v in event.shares.values()):
        raise ValueError(f"invalid posting {pool.pool_id}")
    total_weight = sum(event.basis.values())
    unallocated: tuple[int, str | None]
    if pool.posted_halere and not total_weight:
        unallocated = (pool.posted_halere, "zero_basis")
    else:
        unallocated = (0, None)
    if (pool.unallocated_halere, pool.unallocated_reason) != unallocated:
        raise ValueError(f"invalid unallocated cost in posting {pool.pool_id}")
    if pool.posted_halere and total_weight:
        if event.shares != _weighted_shares(pool.posted_halere, event.basis, total_weight):
            raise ValueError(f"posting {pool.pool_id} differs from the exact weighted shares")


def _reversal(event: _Event, original: _Event | None) -> None:
    pool = event.pool
    if original is None or original.pool.event_kind != "posting" or event.replaces_pool_id is not None:
        raise ValueError(f"reversal {pool.pool_id} requires its original posting")
    first = original.pool
    if (
        (pool.cost_kind, pool.source_kind, pool.source_id) != (first.cost_kind, first.source_kind, first.source_id)
        or pool.source_month != first.source_month
        or pool.recognized_on < first.recognized_on
        or pool.available_on < first.available_on
        or pool.unallocated_reason != first.unallocated_reason
        or pool.posted_halere != _bigint(-first.posted_halere, "negated posted_halere")
        or pool.unallocated_halere != _bigint(-first.unallocated_halere, "negated unallocated_halere")
        or event.basis != original.basis
        or event.shares
        != {line: _bigint(-amount, "negated allocated_halere") for line, amount in original.shares.items()}
    ):
        raise ValueError(f"reversal {pool.pool_id} differs from a full reversal of {first.pool_id}")


def _corrections(events: dict[int, _Event], reversals: dict[int, _Pool]) -> None:
    successors = _index(
        ((event.replaces_pool_id, event.pool) for event in events.values() if event.replaces_pool_id is not None),
        "replaced posting ID",
    )
    for first_id, replacement in successors.items():
        reversal = reversals.get(first_id)
        if (
            reversal is None
            or replacement.source_id == events[first_id].pool.source_id
            or replacement.recognized_on < reversal.recognized_on
            or replacement.available_on < reversal.available_on
        ):
            raise ValueError(f"replacement {replacement.pool_id} requires a prior visible reversal of {first_id}")
    visited: set[int] = set()
    for first_id in successors:
        chain: set[int] = set()
        current = first_id
        while current in successors and current not in visited:
            if current in chain:
                raise ValueError(f"cyclic replacement chain at {current}")
            chain.add(current)
            current = successors[current].pool_id
        visited.update(chain)


def _validate_events(events: dict[int, _Event], expected: Expectation) -> None:
    reversals: list[tuple[int, _Pool]] = []
    for event in events.values():
        pool = event.pool
        if (
            _SOURCE.get(pool.cost_kind) != pool.source_kind
            or pool.event_kind not in ("posting", "reversal")
            or pool.pool_id
            != row_id("cost_pool", source_kind=pool.source_kind, source_id=pool.source_id, event_kind=pool.event_kind)
        ):
            raise ValueError(f"invalid business key or source for pool {pool.pool_id}")
        if (
            pool.source_month.day != 1
            or pool.recognized_on > expected.recognition_month_end
            or pool.available_on > expected.available_through
        ):
            raise ValueError(f"pool {pool.pool_id} is outside the approved dates")
        if any(line not in expected.parent_line_ids or weight < 0 for line, weight in event.basis.items()):
            raise ValueError(f"pool {pool.pool_id} has a missing parent or negative basis")
        if any(not amount or event.basis.get(line, 0) <= 0 for line, amount in event.shares.items()):
            raise ValueError(f"pool {pool.pool_id} has a zero share or an ineligible recipient")
        if sum(event.shares.values()) + pool.unallocated_halere != pool.posted_halere:
            raise ValueError(f"pool {pool.pool_id} does not balance")
        if pool.event_kind == "posting":
            _posting(event)
        else:
            first_id = pool.reverses_pool_id
            if first_id is None:
                raise ValueError(f"reversal {pool.pool_id} is missing the original ID")
            _reversal(event, events.get(first_id))
            reversals.append((first_id, pool))
    _corrections(events, _index(reversals, "reversed posting ID"))


def _read_csv(payload: bytes, columns: tuple[str, ...], integers: tuple[str, ...]) -> list[dict[str, object]]:
    text = payload.decode("utf-8")
    rows: list[dict[str, object]] = []
    canonical = io.StringIO(newline="")
    writer = csv.writer(canonical, lineterminator="\n")
    writer.writerow(columns)
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        if next(reader, []) != list(columns):
            raise ValueError(f"wrong CSV header for {columns[0]}")
        for fields in reader:
            if len(fields) != len(columns):
                raise ValueError(f"wrong number of values in {columns[0]} row")
            writer.writerow(fields)
            parsed: dict[str, object] = {}
            for name, value in zip(columns, fields, strict=True):
                if value and name in integers:
                    number = int(value)
                    if str(number) != value:
                        raise ValueError(f"noncanonical integer in {name}")
                    parsed[name] = number
                else:
                    parsed[name] = value or None
            rows.append(parsed)
    except csv.Error as error:
        raise ValueError(f"malformed cost CSV: {error}") from error
    # COPY distinguishes a quoted empty string from an empty NULL field. Verify the writer's exact encoding.
    if canonical.getvalue() != text:
        raise ValueError("cost CSV does not use the snapshot writer's encoding")
    return rows


def _read(root: Path, name: str, digest: object) -> bytes:
    try:
        payload = (root / name).read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read {name}: {error}") from error
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"{name} does not match its approved SHA-256")
    return payload


def _manifest(root: Path, expected: Expectation) -> dict[str, dict[str, object]]:
    names = ("version", "snapshot_id", "recognition_month_end", "available_through", "empty", "files")
    data = _fields(_read_json(_read(root, "manifest.json", expected.manifest_sha256)), names, "manifest")
    end = _date(data["recognition_month_end"], "recognition_month_end")
    if (
        _integer(data["version"], "version") != 1
        or _text(data["snapshot_id"], "snapshot_id") != expected.snapshot_id
        or end.day != calendar.monthrange(end.year, end.month)[1]
        or end != expected.recognition_month_end
        or _date(data["available_through"], "available_through") != expected.available_through
        or data["empty"] is not expected.empty
        or type(expected.empty) is not bool
    ):
        raise ValueError("manifest identity, dates or empty assertion differ from the expectation")
    rows = _fields(data["files"], (_POOL, _ALLOCATION, _REGISTER), "manifest files")
    files = {name: _fields(value, ("rows", "sha256"), name) for name, value in rows.items()}
    if files[_REGISTER]["sha256"] != expected.register_sha256:
        raise ValueError("manifest register digest differs from the independently approved register")
    return files


def accept_snapshot(
    root: Path, expected: Expectation, commit: Callable[[bytes, bytes], None], *, previous: Receipt | None = None
) -> Receipt:
    """Verify all inputs before passing the checked bytes to the caller's single transaction."""
    files = _manifest(root, expected)
    pool_bytes = _read(root, _POOL, files[_POOL]["sha256"])
    share_bytes = _read(root, _ALLOCATION, files[_ALLOCATION]["sha256"])
    register = _array(_read_json(_read(root, _REGISTER, expected.register_sha256)), _REGISTER)
    events = _ordered_index(((event.pool.pool_id, event) for event in map(_event, register)), "register pool ID")
    if (not events) != expected.empty:
        raise ValueError("register does not match the independent empty assertion")
    for parent in expected.parent_line_ids:
        _bigint(parent, "parent line ID")
    _validate_events(events, expected)
    pools = _index(
        ((pool.pool_id, pool) for pool in map(_pool, _read_csv(pool_bytes, _POOL_COLUMNS, _POOL_INTEGERS))),
        "CSV pool ID",
    )
    rows = _read_csv(share_bytes, _ALLOCATION_COLUMNS, _ALLOCATION_COLUMNS)
    shares = _index(
        (
            (
                (_bigint(row["pool_id"], "pool_id"), _bigint(row["sales_order_line_id"], "sales_order_line_id")),
                _bigint(row["allocated_halere"], "allocated_halere"),
            )
            for row in rows
        ),
        "CSV allocation key",
    )
    if any(
        _integer(files[name]["rows"], f"{name} rows") != count
        for name, count in ((_POOL, len(pools)), (_ALLOCATION, len(shares)), (_REGISTER, len(events)))
    ):
        raise ValueError("cost snapshot file counts differ from the manifest")
    if pools != {key: event.pool for key, event in events.items()} or shares != {
        (key, line): amount for key, event in events.items() for line, amount in event.shares.items()
    }:
        raise ValueError("cost CSV facts differ from the independent register")
    receipt = Receipt(expected.snapshot_id, expected.manifest_sha256, len(pools), len(shares))
    if previous is not None and previous.snapshot_id == receipt.snapshot_id:
        if receipt != previous:
            raise ValueError("cost snapshot identity was reused with different bytes")
        return previous
    commit(pool_bytes, share_bytes)
    return receipt


def export_rows(root: Path, pools: Sequence[Mapping[str, object]], shares: Sequence[Mapping[str, object]]) -> None:
    """Write both CSVs once, including empty headers, in signed primary-key order."""
    if (root / _POOL).exists() or (root / _ALLOCATION).exists():
        raise ValueError("cost snapshot CSVs already exist")
    tables = inventory()
    outputs = []
    for name, rows in (("cost_pool", pools), ("cost_allocation", shares)):
        table = tables.table(name)
        integers = [column for column in table.columns if column.type == "bigint"]
        for row in rows:
            for column in integers:
                value = row[column.name]
                if value is not None or not column.nullable:
                    _bigint(value, column.name)
            cells(table, row)
        by_key = _index(((tuple(_bigint(row[key], key) for key in table.pk), row) for row in rows), f"{name} key")
        outputs.append((name, [by_key[key] for key in sorted(by_key)]))
    with CsvWriter(root) as writer:
        for name, rows in outputs:
            writer.append(name, rows)
