import csv
import json
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from hartland_sim.config import WorldConfig, inventory
from hartland_sim.documents.golden import document_rows
from hartland_sim.documents.render import DocumentFact, Renderer
from hartland_sim.documents.templates import TemplateLibrary
from hartland_sim.io.csv_writer import CsvWriter
from hartland_sim.loop.build import build
from hartland_sim.loop.day import Loop
from hartland_sim.rng import rng
from hartland_sim.setup.market import Market
from hartland_sim.world import World


def test_january_document_build_has_empty_csv_tables_and_no_files(
    tmp_path: Path, osm_market: Market, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = WorldConfig.load()
    assert world.documents.letter_share_per_return == 0.40 and world.documents.scan_share == 0.10
    world = replace(
        world,
        history=replace(world.history, warm_up_from=date(2023, 12, 31), first_day=date(2024, 1, 1)),
        documents=replace(world.documents, enabled=True),
    )
    closed = []
    real_month_end = Loop.documents_month_end

    def record_month_end(loop: Loop, day: date) -> None:
        closed.append(day)
        real_month_end(loop, day)

    monkeypatch.setattr(Loop, "documents_month_end", record_month_end)
    built = build(tmp_path, date(2024, 1, 31), world, market=osm_market)
    assert built.meta.last_day_done == date(2024, 1, 31)
    assert closed == [date(2024, 1, 31)]
    assert (tmp_path / "documents").is_dir() and not list((tmp_path / "documents").iterdir())
    for table in ("document", "document_golden"):
        with (tmp_path / f"{table}.csv").open(encoding="utf-8", newline="") as handle:
            assert list(csv.reader(handle)) == [[column.name for column in inventory().table(table).columns]]


def test_registry_and_golden_rows_use_the_inventory_csv_writer(
    tmp_path: Path, facts: dict[str, dict[str, str]]
) -> None:
    renderer = Renderer(World(date(2025, 6, 8)), TemplateLibrary.load(), tmp_path / "documents")
    truth = {"customer_id": 101, "kind": "quality", "description": "rozbité sklenice"}
    fact = DocumentFact(facts, truth, datetime(2025, 6, 8, 9, tzinfo=UTC), "Stížnost k dodávce", sender_customer_id=101)
    rendered = renderer.render(fact, "complaint", rng("letter", 12), injectors=())
    registry, golden = document_rows(rendered)
    assert golden is not None
    with CsvWriter(tmp_path) as writer:
        assert writer.write_all({"document": [registry], "document_golden": [golden]}) == [
            "document",
            "document_golden",
        ]
    with (tmp_path / "document_golden.csv").open(encoding="utf-8", newline="") as handle:
        [entry] = list(csv.DictReader(handle))
    assert json.loads(entry["payload"]) == {"complaints": [truth]}
    assert json.loads(entry["mentions"]) == []
