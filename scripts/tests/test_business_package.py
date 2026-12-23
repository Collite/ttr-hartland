"""Synthetic, standalone contract checks for the offline profile builder."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BUILDER = Path(__file__).resolve().parents[1] / "business_package.py"
SOURCE = """package example

model er

// private comment with { braces }
def entity keep {
    description: "quote with // and { }",
    attributes: [def attribute field { type: text }]
}

// remove this definition
def entity remove { description: "not selected" }
"""
PROJECTED = """package example

model er

def entity keep {
    description: "quote with // and { }",
    attributes: [def attribute field { type: text }]
}
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.source = self.root / "input"
        (self.source / "model").mkdir(parents=True)
        (self.source / "model/example.ttrm").write_text(SOURCE, encoding="utf-8")
        (self.source / "modeler.toml").write_bytes(b'name = "example"\n')
        self.project = self.root / "project"
        self.manifest = self.root / "manifest.json"
        self.policy = self.root / "policy.json"
        self.data = {
            "input": {"model/example.ttrm": sha(SOURCE.encode()), "modeler.toml": sha(b'name = "example"\n')},
            "output": {"model/example.ttrm": sha(PROJECTED.encode()), "modeler.toml": sha(b'name = "example"\n')},
            "counts": {"entity": 1},
            "declarations": ["entity.keep"],
        }
        self.save_policy()

    def tearDown(self):
        self.tmp.cleanup()

    def save_policy(self):
        self.policy.write_text(json.dumps(self.data), encoding="utf-8")

    def run_builder(self, project=None, manifest=None, policy=None):
        return subprocess.run(
            [
                sys.executable,
                str(BUILDER),
                "--policy",
                str(policy or self.policy),
                str(self.source),
                str(project or self.project),
                str(manifest or self.manifest),
            ],
            capture_output=True,
            check=False,
        )

    def refused(self):
        result = self.run_builder()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")
        self.assertEqual(result.stderr, b"business package refused\n")
        self.assertFalse(self.project.exists())
        self.assertFalse(self.manifest.exists())

    def test_projection_is_deterministic(self):
        a = self.run_builder()
        self.assertEqual(a.returncode, 0)
        self.assertEqual((self.project / "model/example.ttrm").read_text(), PROJECTED)
        self.assertEqual((self.project / "modeler.toml").read_bytes(), b'name = "example"\n')
        second = self.root / "second"
        manifest = self.root / "second.json"
        self.assertEqual(self.run_builder(second, manifest).returncode, 0)
        self.assertEqual(self.manifest.read_bytes(), manifest.read_bytes())
        self.assertEqual(
            (second / "model/example.ttrm").read_bytes(), (self.project / "model/example.ttrm").read_bytes()
        )
        actual = json.loads(self.manifest.read_text())
        self.assertEqual(actual, self.data)

    def test_modified_input_and_unknown_file_refused(self):
        (self.source / "model/example.ttrm").write_text(SOURCE + " ", encoding="utf-8")
        self.refused()
        (self.source / "model/example.ttrm").write_text(SOURCE, encoding="utf-8")
        (self.source / "unexpected").write_bytes(b"")
        self.refused()

    def test_malformed_policy_refused(self):
        self.policy.write_text('{"input": {}, "input": {}}', encoding="utf-8")
        self.refused()
        self.data["declarations"] = ["entity.keep", "entity.keep"]
        self.save_policy()
        self.refused()
        self.data["declarations"] = ["entity.keep"]
        self.data["counts"] = {"entity": 2}
        self.save_policy()
        self.refused()

    def test_path_escape_refused(self):
        self.data["output"]["../escape"] = sha(b"")
        self.save_policy()
        self.refused()

    def test_link_refused(self):
        path = self.source / "model/example.ttrm"
        target = self.root / "other"
        path.rename(target)
        path.symlink_to(target)
        self.refused()

    def test_ambiguous_declaration_refused(self):
        ambiguous = SOURCE + '\ndef entity keep { description: "duplicate" }\n'
        (self.source / "model/example.ttrm").write_text(ambiguous, encoding="utf-8")
        self.data["input"]["model/example.ttrm"] = sha(ambiguous.encode())
        self.save_policy()
        self.refused()

    def test_manifest_inside_input_refused_without_partial_output(self):
        result = self.run_builder(manifest=self.source / "manifest.json")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.project.exists())
        self.assertFalse((self.source / "manifest.json").exists())

    def test_existing_manifest_refused_without_partial_output(self):
        self.manifest.write_bytes(b"existing")
        result = self.run_builder()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.project.exists())
        self.assertEqual(self.manifest.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
