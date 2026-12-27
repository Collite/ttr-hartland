"""Regression checks for direct relation generation with mixed binding targets."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts/gen_relations.py"
BINDINGS = ROOT / "model/binding/er2db.ttrm"
RELATIONS = ROOT / "model/er/relations.ttrm"


class DirectRelationsTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "rendered.ttrm"

    def run_generator(self, script: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", str(script), "--output", str(self.output)],
            text=True,
            capture_output=True,
            check=False,
        )

    def fixture(self, bindings: str) -> Path:
        for folder in ("scripts", "model/binding", "model/er", "model/db"):
            (self.root / folder).mkdir(parents=True)
        script = self.root / "scripts/gen_relations.py"
        script.write_bytes(GENERATOR.read_bytes())
        (self.root / "model/binding/er2db.ttrm").write_text(bindings, encoding="utf-8")
        (self.root / "model/er/relations.ttrm").write_text("", encoding="utf-8")
        (self.root / "model/db/fks.ttrm").write_text(
            "def fk forward { from: [db.hartland.requests.id], to: [db.hartland.orders.id] }\n"
            "def fk reverse { from: [db.hartland.orders.id], to: [db.hartland.requests.id] }\n",
            encoding="utf-8",
        )
        return script

    bindings = (
        "def er2db_entity ord { entity: er.entity.order, target: { table: db.hartland.orders } }\n"
        "def er2db_attribute oid { attribute: er.entity.order.id, target: { column: db.hartland.orders.id } }\n"
        "def er2db_entity req { entity: er.entity.request, target: { view: db.hartland.requests } }\n"
        "def er2db_attribute rid { attribute: er.entity.request.id, target: { column: db.hartland.requests.id } }\n"
    )

    def test_complete_model_preserves_reviewed_relations(self) -> None:
        self.assertIn("view: db.hartland.return_request", BINDINGS.read_text(encoding="utf-8"))
        result = self.run_generator(GENERATOR)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = [s for s in RELATIONS.read_text(encoding="utf-8").splitlines() if s.startswith("def relation ")]
        actual = [s for s in self.output.read_text(encoding="utf-8").splitlines() if s.startswith("def relation ")]
        self.assertTrue(expected)
        self.assertCountEqual(actual, expected)

    def test_view_attributes_validate_without_becoming_physical_fk_endpoints(self) -> None:
        result = self.run_generator(self.fixture(self.bindings))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("def relation ", self.output.read_text(encoding="utf-8"))

    def test_missing_entity_still_fails(self) -> None:
        result = self.run_generator(self.fixture(self.bindings.replace("view:", "unknown:")))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Attribute mapping has no matching entity: request.id", result.stderr)
        self.assertFalse(self.output.exists())

    def test_view_column_cannot_belong_to_another_entity(self) -> None:
        result = self.run_generator(self.fixture(self.bindings.replace("entity.request.id", "entity.other.id")))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Attribute mapping has no matching entity: other.id", result.stderr)
        self.assertFalse(self.output.exists())

    def test_table_and_view_cannot_claim_same_target(self) -> None:
        collision = "def er2db_entity alt { entity: er.entity.alt, target: { table: db.hartland.requests } }\n"
        result = self.run_generator(self.fixture(self.bindings + collision))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Duplicate mapping: requests", result.stderr)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
