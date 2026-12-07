"""Check the document corpus against its CSV registry and sample the Czech text."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from importlib import import_module
from pathlib import Path

from docx import Document

from hartland_sim.checks.czech import assert_czech

MAX_BYTES = 60_000_000
TEXT_FORMATS = frozenset({".eml", ".json", ".md", ".docx", ".xlsx"})


@dataclass(frozen=True)
class Report:
    files: int
    size: int
    sampled: int


def _index(registry: Path) -> dict[str, dict[str, str]]:
    with registry.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "sha256"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{registry}: missing path or sha256 column")
        rows = {}
        for entry in reader:
            name = entry["path"]
            if not name or not entry["sha256"]:
                raise ValueError(f"{registry}:{reader.line_num} missing document path or SHA-256")
            if name in rows:
                raise ValueError(f"{registry}: duplicate document path {name}")
            rows[name] = entry
    return rows


def check(root: Path, registry: Path, *, size_limit: int = MAX_BYTES) -> Report:
    if not root.is_dir():
        raise ValueError(f"{root}: document directory does not exist")
    paths = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"{path}: symbolic links are not document files")
        if path.is_file() and path != root / "NOTICE.md" and path.resolve() != registry.resolve():
            paths[path.relative_to(root).as_posix()] = path
    size = sum(path.stat().st_size for path in paths.values())
    if size > size_limit:
        raise ValueError(f"{root}: {size:,} bytes exceed the {size_limit:,}-byte document limit")
    rows = _index(registry) if paths or registry.is_file() else {}
    if unregistered := sorted(paths.keys() - rows.keys()):
        raise ValueError(f"{root / unregistered[0]}: missing registry row")
    if absent := sorted(rows.keys() - paths.keys()):
        raise ValueError(f"{absent[0]}: registry row has no document file under {root}")
    for name, path in paths.items():
        if path.suffix not in TEXT_FORMATS and path.suffix != ".pdf":
            raise ValueError(f"{path}: unsupported document format")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != rows[name]["sha256"]:
                raise ValueError(f"{path}: SHA-256 differs from the registry")

    # Scans can use their text twin. A scan without readable text still gets an exact hash and size check.
    candidates = {}
    for name, path in paths.items():
        if path.suffix in TEXT_FORMATS:
            candidates[name] = path
            continue
        for extension in (".md", ".eml", ".json"):
            if twin := paths.get(Path(name).with_suffix(extension).as_posix()):
                candidates[name] = twin
                break
    count = (len(paths) + 19) // 20
    if len(candidates) < count:
        raise ValueError(f"{root}: insufficient readable documents for the 5% Czech text sample")
    sample = sorted(candidates, key=lambda name: hashlib.sha256(name.encode()).digest())[:count]
    for name in sample:
        path = candidates[name]
        try:
            text = _text(path)
        except Exception as error:
            raise ValueError(f"{path}: could not read document text ({error})") from error
        sender = rows[name].get("sender_name") or ""
        assert_czech(text, what=str(path), allow=(sender,))
    return Report(len(paths), size, len(sample))


def _text(path: Path) -> str:
    match path.suffix:
        case ".eml":
            message = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
            body = message.get_body(preferencelist=("plain",))
            if body is None:
                raise ValueError(f"{path}: no plain-text email body")
            return f"{message['Subject']}\n{body.get_content()}"
        case ".json":
            form = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(form, dict) or not isinstance(form.get("zprava"), str):
                raise ValueError(f"{path}: no Czech web-form body field")
            return f"{form.get('predmet', '')}\n{form['zprava']}"
        case ".docx":
            word = Document(str(path))
            paragraphs = [
                *word.paragraphs,
                *(p for t in word.tables for r in t.rows for c in r.cells for p in c.paragraphs),
            ]
            paragraphs.extend(
                p for section in word.sections for part in (section.header, section.footer) for p in part.paragraphs
            )
            return "\n".join(p.text for p in paragraphs)
        case ".xlsx":
            workbook = import_module("openpyxl").load_workbook(path, read_only=True, data_only=True)
            try:
                return "\n".join(
                    cell
                    for sheet in workbook.worksheets
                    for row in sheet.iter_rows(values_only=True)
                    for cell in row
                    if isinstance(cell, str)
                )
            finally:
                workbook.close()
        case _:
            return path.read_text(encoding="utf-8")
