"""The independent register binds the visible cost facts in both CSVs."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from hartland_sim.ids import business_id
from hartland_sim.io import cost_storage

POOL = "cost_pool.csv"
DETAIL = "cost_allocation.csv"
HEADER = (
    "pool_id",
    "cost_kind",
    "source_kind",
    "source_id",
    "event_kind",
    "source_month",
    "recognized_on",
    "available_on",
    "posted_halere",
    "unallocated_halere",
    "unallocated_reason",
    "reverses_pool_id",
)
DETAIL_HEADER = ("pool_id", "sales_order_line_id", "allocated_halere")
END = date(2026, 2, 28)
AVAILABLE = date(2026, 3, 5)


def event(source: int, paid: int, shares: dict[int, int], **overrides: Any) -> dict[str, Any]:
    row = {
        "pool_id": business_id("cost_pool", f"route\x1f{source}\x1f{overrides.get('event_kind', 'posting')}"),
        "cost_kind": "delivery",
        "source_kind": "route",
        "source_id": source,
        "event_kind": "posting",
        "source_month": "2026-02-01",
        "recognized_on": "2026-02-27",
        "available_on": "2026-03-01",
        "posted_halere": paid,
        "unallocated_halere": 0,
        "unallocated_reason": None,
        "reverses_pool_id": None,
        "physical_source_id": f"route-{source}",
        "revision": "approved-1",
        "replaces_pool_id": None,
        "basis": [{"sales_order_line_id": line, "weight": 2500} for line in (7, 42)],
        "shares": [{"sales_order_line_id": line, "allocated_halere": value} for line, value in shares.items()],
    }
    return row | overrides


def csv_bytes(header: tuple[str, ...], rows: list[tuple[Any, ...]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode()


def fixture_snapshot(
    root: Path,
    register: list[dict[str, Any]],
    *,
    csv_events: list[dict[str, Any]] | None = None,
    empty: bool = False,
    change_manifest: Callable[[dict[str, Any]], None] | None = None,
    change_register: Callable[[list[dict[str, Any]]], None] | None = None,
    parents: frozenset[int] = frozenset({7, 42}),
) -> cost_storage.Expectation:
    root.mkdir(exist_ok=True)
    events = (register if csv_events is None else csv_events)[::-1]
    pools = [tuple(row[key] for key in HEADER) for row in events]
    allocations = [
        (row["pool_id"], share["sales_order_line_id"], share["allocated_halere"])
        for row in events
        for share in row["shares"][::-1]
    ]
    ordered = [
        row | {name: sorted(row[name], key=lambda line: line["sales_order_line_id"]) for name in ("basis", "shares")}
        for row in sorted(register, key=lambda row: row["pool_id"])
    ]
    if change_register is not None:
        change_register(ordered)
    register_bytes = json.dumps(ordered).encode()
    files = {
        POOL: (csv_bytes(HEADER, pools), len(pools)),
        DETAIL: (csv_bytes(DETAIL_HEADER, allocations), len(allocations)),
        "register.json": (register_bytes, len(register)),
    }
    for name, (payload, _) in files.items():
        (root / name).write_bytes(payload)
    manifest = {
        "version": 1,
        "snapshot_id": "february",
        "recognition_month_end": str(END),
        "available_through": str(AVAILABLE),
        "empty": empty,
        "files": {
            name: {"rows": count, "sha256": sha256(payload).hexdigest()} for name, (payload, count) in files.items()
        },
    }
    if change_manifest is not None:
        change_manifest(manifest)
    payload = json.dumps(manifest).encode()
    (root / "manifest.json").write_bytes(payload)
    return cost_storage.Expectation(
        snapshot_id="february",
        recognition_month_end=END,
        available_through=AVAILABLE,
        manifest_sha256=sha256(payload).hexdigest(),
        register_sha256=sha256(register_bytes).hexdigest(),
        parent_line_ids=parents,
        empty=empty,
    )


def never_write(pools: bytes, allocations: bytes) -> None:
    pytest.fail("rejected or repeated snapshots must not write")


def test_exact_shares_and_corrections_survive_export_and_replay(tmp_path: Path) -> None:
    first, second = event(100, 1, {7: 1}), event(101, 1, {7: 1})
    reverse = event(101, -1, {7: -1}, event_kind="reversal", reverses_pool_id=second["pool_id"])
    replacement = event(102, 3, {7: 2, 42: 1}, replaces_pool_id=second["pool_id"])
    zero_basis = event(103, 5, {}, basis=[], unallocated_halere=5, unallocated_reason="zero_basis")
    events = [second, reverse, zero_basis, first, replacement]
    writes: list[tuple[bytes, bytes]] = []
    expected = fixture_snapshot(tmp_path, events)
    receipt = cost_storage.accept_snapshot(tmp_path, expected, lambda p, a: writes.append((p, a)))
    assert (receipt.snapshot_id, receipt.manifest_sha256, receipt.pool_rows, receipt.allocation_rows) == (
        "february",
        expected.manifest_sha256,
        5,
        5,
    )
    pool_ids = [int(row["pool_id"]) for row in csv.DictReader(io.StringIO(writes[0][0].decode()))]
    assert pool_ids != sorted(pool_ids)
    rows = list(csv.DictReader(io.StringIO(writes[0][1].decode())))
    share_keys = [(int(row["pool_id"]), int(row["sales_order_line_id"])) for row in rows]
    assert share_keys != sorted(share_keys)
    shares = {(int(row["pool_id"]), int(row["sales_order_line_id"])): int(row["allocated_halere"]) for row in rows}
    assert [shares.get((row["pool_id"], 7), 0) for row in (first, second)] == [1, 1]
    assert tuple(sum(amount for (_, line), amount in shares.items() if line == wanted) for wanted in (7, 42)) == (3, 1)
    assert cost_storage.accept_snapshot(tmp_path, expected, never_write, previous=receipt) is receipt

    export = tmp_path / "export"
    pools = [{key: row[key] for key in HEADER} for row in events]
    for row in pools:
        for key in ("source_month", "recognized_on", "available_on"):
            row[key] = date.fromisoformat(row[key])
    allocations = [dict(zip(DETAIL_HEADER, (*key, shares[key]), strict=True)) for key in reversed(sorted(shares))]
    cost_storage.export_rows(export, pools, allocations)
    assert (export / DETAIL).read_bytes() == csv_bytes(DETAIL_HEADER, [(*key, shares[key]) for key in sorted(shares)])
    assert (export / POOL).read_bytes() == csv_bytes(
        HEADER,
        [tuple(row[key] for key in HEADER) for row in sorted(events, key=lambda row: row["pool_id"])],
    )


def test_attested_empty_has_two_headers_and_replays(tmp_path: Path) -> None:
    expected = fixture_snapshot(tmp_path, [], empty=True)
    writes: list[tuple[bytes, bytes]] = []
    receipt = cost_storage.accept_snapshot(tmp_path, expected, lambda p, a: writes.append((p, a)))
    assert (receipt.pool_rows, receipt.allocation_rows) == (0, 0)
    assert writes == [(csv_bytes(HEADER, []), csv_bytes(DETAIL_HEADER, []))]
    assert cost_storage.accept_snapshot(tmp_path, expected, never_write, previous=receipt) is receipt
    export = tmp_path / "export"
    cost_storage.export_rows(export, [], [])
    assert ((export / POOL).read_bytes(), (export / DETAIL).read_bytes()) == writes[0]


@pytest.mark.parametrize("missing", [POOL, DETAIL, "register.json", "manifest.json"])
def test_even_empty_requires_all_files(tmp_path: Path, missing: str) -> None:
    expected = fixture_snapshot(tmp_path, [], empty=True)
    (tmp_path / missing).unlink()
    with pytest.raises(ValueError):
        cost_storage.accept_snapshot(tmp_path, expected, never_write)


@pytest.mark.parametrize("fault", ["amount", "moved", "omitted", "parent", "date", "late", "overflow", "partial"])
def test_rejects_bad_facts_before_writing(tmp_path: Path, fault: str) -> None:
    first = event(100, 1, {7: 1})
    cases = {
        "amount": ([first], [event(100, 2, {7: 2})]),
        "moved": ([first], [event(100, 1, {42: 1})]),
        "omitted": ([first, event(101, 1, {7: 1})], [first]),
        "parent": ([event(100, 1, {99: 1}, basis=[{"sales_order_line_id": 99, "weight": 1}])], None),
        "date": ([event(100, 1, {7: 1}, recognized_on=None)], None),
        "late": ([event(100, 1, {7: 1}, available_on="2026-03-06")], None),
        "overflow": ([event(100, 2**63, {7: 2**63})], None),
        "partial": ([first, event(100, 0, {}, event_kind="reversal", reverses_pool_id=first["pool_id"])], None),
    }
    register, rows = cases[fault]
    expectation = fixture_snapshot(tmp_path, register, csv_events=rows)
    with pytest.raises(ValueError):
        cost_storage.accept_snapshot(tmp_path, expectation, never_write)


def test_rejects_unknown_empty_and_missing_manifest_cutoff(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        cost_storage.accept_snapshot(tmp_path, fixture_snapshot(tmp_path, []), never_write)

    def omit_cutoff(manifest: dict[str, Any]) -> None:
        del manifest["available_through"]

    expected = fixture_snapshot(tmp_path, [], empty=True, change_manifest=omit_cutoff)
    with pytest.raises(ValueError):
        cost_storage.accept_snapshot(tmp_path, expected, never_write)


def test_rejects_early_duplicate_or_missing_reversal_and_identity_reuse(tmp_path: Path) -> None:
    posting = event(100, 1, {7: 1})
    reversal = event(
        100,
        -1,
        {7: -1},
        event_kind="reversal",
        reverses_pool_id=posting["pool_id"],
        available_on="2026-03-04",
    )
    replacement = event(101, 3, {7: 2, 42: 1}, replaces_pool_id=posting["pool_id"])
    for rows in ([posting, replacement, reversal], [posting, reversal, reversal], [reversal]):
        with pytest.raises(ValueError):
            cost_storage.accept_snapshot(tmp_path, fixture_snapshot(tmp_path, rows), never_write)
    receipt = cost_storage.accept_snapshot(tmp_path, fixture_snapshot(tmp_path, [posting]), lambda p, a: None)
    with pytest.raises(ValueError):
        cost_storage.accept_snapshot(
            tmp_path,
            fixture_snapshot(tmp_path, [posting, reversal]),
            never_write,
            previous=receipt,
        )


def test_exact_bigint_edge_and_unrepresentable_reversal(tmp_path: Path) -> None:
    maximum = 2**63 - 1
    basis = [{"sales_order_line_id": 7, "weight": maximum}, {"sales_order_line_id": 42, "weight": 0}]
    first = event(100, maximum, {7: maximum}, basis=basis)
    reversal = event(
        100, -maximum, {7: -maximum}, basis=basis, event_kind="reversal", reverses_pool_id=first["pool_id"]
    )
    expected = fixture_snapshot(tmp_path, [first, reversal])
    receipt = cost_storage.accept_snapshot(tmp_path, expected, lambda p, a: None)
    assert (receipt.pool_rows, receipt.allocation_rows) == (2, 2)
    impossible = event(
        100, -(2**63), {7: -(2**63)}, basis=basis, event_kind="reversal", reverses_pool_id=first["pool_id"]
    )
    with pytest.raises(ValueError, match="full reversal"):
        cost_storage.accept_snapshot(tmp_path, fixture_snapshot(tmp_path, [first, impossible]), never_write)
    with pytest.raises(ValueError, match="signed BIGINT"):
        cost_storage.export_rows(
            tmp_path / "overflow", [], [{"pool_id": 1, "sales_order_line_id": 7, "allocated_halere": 2**63}]
        )
    assert not (tmp_path / "overflow").exists()


def test_same_day_replacement_cycle_is_rejected(tmp_path: Path) -> None:
    first, second = event(100, 1, {7: 1}), event(101, 1, {7: 1})
    first_reverse = event(100, -1, {7: -1}, event_kind="reversal", reverses_pool_id=first["pool_id"])
    second_reverse = event(101, -1, {7: -1}, event_kind="reversal", reverses_pool_id=second["pool_id"])
    first["replaces_pool_id"] = second["pool_id"]
    second["replaces_pool_id"] = first["pool_id"]
    approved = fixture_snapshot(tmp_path, [first, second, first_reverse, second_reverse])
    with pytest.raises(ValueError, match="cyclic replacement"):
        cost_storage.accept_snapshot(tmp_path, approved, never_write)


@pytest.mark.parametrize(
    ("lower_line", "weights", "agreed_shares", "correct_shares"),
    [(7, (2500, 2500), {42: 1}, {7: 1}), (7, (1, 3), {7: 1}, {42: 1}), (-7, (2500, 2500), {42: 1}, {-7: 1})],
    ids=["approved-files-agree-on-wrong-tie", "unequal-remainders", "signed-line-id-tie"],
)
def test_rejects_agreed_but_wrong_weighted_shares(
    tmp_path: Path,
    lower_line: int,
    weights: tuple[int, int],
    agreed_shares: dict[int, int],
    correct_shares: dict[int, int],
) -> None:
    lines = (lower_line, 42)
    basis = [{"sales_order_line_id": line, "weight": weight} for line, weight in zip(lines, weights, strict=True)]
    parents = frozenset(lines)
    correct = fixture_snapshot(tmp_path, [event(100, 1, correct_shares, basis=basis)], parents=parents)
    assert cost_storage.accept_snapshot(tmp_path, correct, lambda p, a: None).allocation_rows == 1
    wrong = fixture_snapshot(tmp_path, [event(100, 1, agreed_shares, basis=basis)], parents=parents)
    with pytest.raises(ValueError, match="weighted shares"):
        cost_storage.accept_snapshot(tmp_path, wrong, never_write)


@pytest.mark.parametrize("array", ["register", "basis", "shares"])
def test_requires_signed_ascending_register_arrays(tmp_path: Path, array: str) -> None:
    basis = [{"sales_order_line_id": line, "weight": 1} for line in (-7, 42)]
    events = [event(source, 2, {-7: 1, 42: 1}, basis=basis) for source in (100, 101)]
    parents = frozenset({-7, 42})
    correct = fixture_snapshot(tmp_path, events, parents=parents)
    assert cost_storage.accept_snapshot(tmp_path, correct, lambda p, a: None).allocation_rows == 4

    def reverse_array(register: list[dict[str, Any]]) -> None:
        if array == "register":
            register.reverse()
        else:
            register[0][array].reverse()

    unordered = fixture_snapshot(tmp_path, events, parents=parents, change_register=reverse_array)
    with pytest.raises(ValueError, match=rf"{array}.*signed ascending"):
        cost_storage.accept_snapshot(tmp_path, unordered, never_write)
