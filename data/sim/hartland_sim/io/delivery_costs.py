"""Apply delivery costs to sales CSV rows once their routes have been planned."""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Mapping
from itertools import batched
from pathlib import Path
from types import TracebackType

from hartland_sim.loop.pricing import milli

SALES_LINES = "sales_order_line.csv"
LINE_PARTIAL = "sales_order_line.delivery-partial"
LINE_BACKUP = ".sales_order_line.before-delivery-costs"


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

    def add(self, totals: Mapping[int, int]) -> None:
        if not totals:
            return
        if self.db is None:
            self.db = sqlite3.connect("")  # SQLite removes this temporary database when its connection closes.
            self.db.execute("CREATE TABLE charge (line_id INTEGER PRIMARY KEY, cents INTEGER NOT NULL)")
        self.db.executemany("INSERT OR REPLACE INTO charge VALUES (?, ?)", totals.items())

    def apply(self, run: Path, *, recoverable: bool = False) -> None:
        db = self.db
        if db is None:
            return
        path = run / SALES_LINES
        pending = run / LINE_PARTIAL
        try:
            self._rewrite(db, path, pending)
            if recoverable:
                (run / LINE_BACKUP).hardlink_to(path)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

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
