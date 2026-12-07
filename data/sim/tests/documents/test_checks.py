import csv
import hashlib
import shutil
from pathlib import Path

import pytest

from hartland_sim import config
from hartland_sim.checks.documents import check
from hartland_sim.cli import main


def _index(registry: Path, documents: Path, names: list[str]) -> None:
    with registry.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("path", "sha256"))
        writer.writerows((name, hashlib.sha256((documents / name).read_bytes()).hexdigest()) for name in names)


def test_english_in_a_registered_file_is_reported_by_the_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "documents"
    root.mkdir()
    name = "DOC-2025-000001.md"
    (root / name).write_text("Dear customer, this is a letter about your order.", encoding="utf-8")
    registry = tmp_path / "document.csv"
    _index(registry, root, [name])
    assert main(["documents-check", "--dir", str(root), "--registry", str(registry)]) == 1
    error = capsys.readouterr().err
    assert name in error and "English words" in error


def test_default_ci_command_checks_a_registered_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "documents"
    shutil.copytree(Path(__file__).parent / "fixtures" / "corpus", root)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert main(["documents-check"]) == 0
    assert "1 file" in capsys.readouterr().out
    name = "2025/06/DOC-2025-000001.md"
    (root / name).write_text("Dear customer, this is a letter about your order.", encoding="utf-8")
    _index(root / "document.csv", root, [name])
    assert main(["documents-check"]) == 1
    assert name in (error := capsys.readouterr().err) and "English words" in error


def test_every_file_is_hashed_and_5_percent_is_sampled(tmp_path: Path) -> None:
    root = tmp_path / "documents"
    root.mkdir()
    (root / "NOTICE.md").write_text("Údaje z OpenStreetMap", encoding="utf-8")
    names = [f"DOC-2025-{i:06d}.md" for i in range(1, 22)]
    body = "Dobrý den, potvrzujeme přijetí žádosti."
    for name in names:
        (root / name).write_text(body, encoding="utf-8")
    registry = tmp_path / "document.csv"
    _index(registry, root, names)
    report = check(root, registry)
    assert (report.files, report.sampled, report.size) == (21, 2, 21 * len(body.encode()))
    with pytest.raises(ValueError, match="exceed the .*byte document limit"):
        check(root, registry, size_limit=1)
    (root / names[-1]).write_text("Jiný obsah", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{names[-1]}.*SHA-256"):
        check(root, registry)
    (root / "extra.md").write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=r"extra\.md.*missing registry row"):
        check(root, registry)
