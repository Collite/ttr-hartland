"""Apply costs and outcomes to CSV rows that were exported before delivery."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections.abc import Mapping
from functools import cache
from itertools import batched
from pathlib import Path
from types import TracebackType
from typing import Any

from hartland_sim.config import inventory
from hartland_sim.io.csv_writer import cell
from hartland_sim.loop.pricing import milli

SALES_LINES = "sales_order_line.csv"
LINE_PARTIAL = "sales_order_line.delivery-partial"
LINE_BACKUP = ".sales_order_line.before-delivery-costs"
OUTCOME_TABLES = ("route", "route_stop", "shipment", "invoice", "sales_order", "ap_invoice")
BACKUPS = {SALES_LINES: LINE_BACKUP, **{f"{name}.csv": f".{name}.before-delivery" for name in OUTCOME_TABLES}}
PARTIALS = {SALES_LINES: LINE_PARTIAL, **{f"{name}.csv": f".{name}.delivery-partial" for name in OUTCOME_TABLES}}


@cache
def _column_types(table: str) -> dict[str, str]:
    return {col.name: col.type for col in next(item for item in inventory().tables if item.name == table).columns}


class DeliveryCosts:
    """Spool changes outside the checkpoint and stream them into the final sales-line CSV."""

    def __init__(self) -> None:
        self.db: sqlite3.Connection | None = None

    def __enter__(self) -> DeliveryCosts:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        if self.db is not None:
            self.db.close()

    def _database(self) -> sqlite3.Connection:
        if self.db is None:
            self.db = sqlite3.connect("")  # SQLite removes this temporary database when its connection closes.
            self.db.execute("CREATE TABLE charge (line_id INTEGER PRIMARY KEY, cents INTEGER NOT NULL)")
            self.db.execute("CREATE TABLE outcome (name TEXT, id INTEGER, cells TEXT, PRIMARY KEY (name, id))")
        return self.db

    def add(self, totals: Mapping[int, int]) -> None:
        if totals:
            self._database().executemany("INSERT OR REPLACE INTO charge VALUES (?, ?)", totals.items())

    def outcome(self, table: str, ident: int, values: Mapping[str, Any]) -> None:
        if table not in OUTCOME_TABLES:
            raise ValueError(f"{table} does not accept a delivery outcome")
        db = self._database()
        types = _column_types(table)
        old = db.execute("SELECT cells FROM outcome WHERE name = ? AND id = ?", (table, ident)).fetchone()
        cells = json.loads(old[0]) if old else {}
        cells.update({key: cell(value, types[key]) for key, value in values.items()})
        db.execute("INSERT OR REPLACE INTO outcome VALUES (?, ?, ?)", (table, ident, json.dumps(cells)))

    def apply(self, run: Path, *, recoverable: bool = False) -> None:
        db = self.db
        if db is None:
            return
        if db.execute("SELECT 1 FROM charge LIMIT 1").fetchone():
            self._apply_file(db, run, SALES_LINES, recoverable)
        for (table,) in db.execute("SELECT DISTINCT name FROM outcome ORDER BY name"):
            self._apply_file(db, run, f"{table}.csv", recoverable)

    def _apply_file(self, db: sqlite3.Connection, run: Path, filename: str, recoverable: bool) -> None:
        path, pending = run / filename, run / PARTIALS[filename]
        try:
            if filename == SALES_LINES:
                self._rewrite(db, path, pending)
            else:
                self._rewrite_outcomes(db, path, pending)
            if recoverable:
                (run / BACKUPS[filename]).hardlink_to(path)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

    @staticmethod
    def _rewrite_outcomes(db: sqlite3.Connection, path: Path, pending: Path) -> None:
        table = path.stem
        with path.open(encoding="utf-8", newline="") as source, pending.open("x", encoding="utf-8", newline="") as out:
            rows = csv.reader(source)
            header = next(rows)
            index = {name: position for position, name in enumerate(header)}
            ident = index[f"{table}_id"]
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(header)
            remaining = db.execute("SELECT count(*) FROM outcome WHERE name = ?", (table,)).fetchone()[0]
            for batch in batched(rows, 512, strict=False):
                ids = tuple(int(cells[ident]) for cells in batch)
                bind = ",".join("?" for _ in ids)
                patches = dict(
                    db.execute(f"SELECT id,cells FROM outcome WHERE name = ? AND id IN ({bind})", (table, *ids))
                )
                remaining -= len(patches)
                for row_id, cells in zip(ids, batch, strict=True):
                    if row_id in patches:
                        for key, value in json.loads(patches[row_id]).items():
                            cells[index[key]] = value
                writer.writerows(batch)
            if remaining:
                raise ValueError(f"{remaining} delivery outcomes have no {table} row")

    @staticmethod
    def _rewrite(db: sqlite3.Connection, path: Path, pending: Path) -> None:
        with path.open(encoding="utf-8", newline="") as source, pending.open("x", encoding="utf-8", newline="") as out:
            rows = csv.reader(source)
            header = next(rows)
            ident = header.index("sales_order_line_id")
            quantity = header.index("qty_cases")
            cost = header.index("delivery_cost_case")
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(header)
            remaining = db.execute("SELECT count(*) FROM charge").fetchone()[0]
            for batch in batched(rows, 512, strict=False):
                ids = tuple(int(cells[ident]) for cells in batch)
                bind = ",".join("?" for _ in ids)
                charges = dict(db.execute(f"SELECT line_id,cents FROM charge WHERE line_id IN ({bind})", ids))
                remaining -= len(charges)
                for line_id, cells in zip(ids, batch, strict=True):
                    if line_id in charges:
                        # sales_pl multiplies this rate by ordered cases, including any unpicked part.
                        cases = milli(float(cells[quantity]))
                        cents, remainder = divmod(charges[line_id] * 1000, cases)
                        cents += int(remainder * 2 > cases or (remainder * 2 == cases and cents % 2 == 1))
                        cells[cost] = f"{cents // 100}.{cents % 100:02d}"
                writer.writerows(batch)
            if remaining:
                raise ValueError(f"{remaining} planned delivery costs have no sales order line")
