#!/usr/bin/env python3
"""Render approved direct ER relations to a new file from local model sources.

Existing relation declarations supply reviewed identities and cardinalities;
FKs and explicit er2db mappings determine eligibility. This does not generate
query-based joins and never opens individual scorer source files.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model"
FK_SOURCE = MODEL / "db/fks.ttrm"
BINDING_SOURCE = MODEL / "binding/er2db.ttrm"
RELATION_SOURCE = MODEL / "er/relations.ttrm"
IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
SCORER = "document_golden"

FK = re.compile(rf"\bdef\s+fk\s+({IDENT})\s*\{{(.*?)\}}", re.S)
END = re.compile(r"\b(from|to)\s*:\s*\[([^\]]*)\]")
COLUMN = re.compile(rf"db\.hartland\.({IDENT})\.({IDENT})")
ENTITY_MAP = re.compile(
    rf"\bdef\s+er2db_entity\s+{IDENT}\s*\{{\s*entity:\s*er\.entity\.({IDENT})\s*,\s*"
    rf"target:\s*\{{\s*(table|view):\s*db\.hartland\.({IDENT})\s*\}}\s*\}}"
)
ATTRIBUTE_MAP = re.compile(
    rf"\bdef\s+er2db_attribute\s+{IDENT}\s*\{{\s*attribute:\s*er\.entity\.({IDENT})\.({IDENT})\s*,\s*"
    rf"target:\s*\{{\s*column:\s*db\.hartland\.({IDENT})\.({IDENT})\s*\}}\s*\}}"
)
RELATION = re.compile(
    rf'^def relation ({IDENT})\s*\{{\s*from:\s*er\.entity\.({IDENT})\s*,\s*'
    rf'to:\s*er\.entity\.({IDENT})\s*,\s*cardinality:\s*\{{\s*from:\s*"(0\.\.\*|0\.\.1|1)"\s*,\s*'
    rf'to:\s*"(0\.\.1|1)"\s*\}}\s*,\s*binding:\s*\{{\s*fk:\s*db\.hartland\.({IDENT})\s*\}}\s*\}}\s*$'
)


def put_unique[K, V](mapping: dict[K, V], key: K, value: V) -> None:
    if key in mapping:
        raise ValueError(f"Duplicate mapping: {key}")
    mapping[key] = value


def safe_lines(path: Path) -> str:
    # Do not carry scorer references into any lookup or emitted declaration.
    return "\n".join(
        line for line in path.read_text(encoding="utf-8").splitlines()
        if SCORER not in line.casefold()
    )


def collect_fks(text: str) -> dict[str, tuple[list[tuple[str, str]], list[tuple[str, str]]]]:
    result: dict[str, tuple[list[tuple[str, str]], list[tuple[str, str]]]] = {}
    for match in FK.finditer(text):
        name, body = match.groups()
        if SCORER in name.casefold():
            continue
        ends = dict(END.findall(body))
        if set(ends) != {"from", "to"}:
            raise ValueError(f"Malformed foreign key: {name}")
        source, target = (COLUMN.findall(ends[end]) for end in ("from", "to"))
        if not source or len(source) != len(target):
            raise ValueError(f"Invalid foreign-key columns: {name}")
        if any(SCORER in table.casefold() for table, _ in source + target):
            continue
        put_unique(result, name, (source, target))
    return result


def render() -> str:
    bindings = safe_lines(BINDING_SOURCE)
    # Validate attribute ownership for both kinds. Only tables can anchor
    # a physical foreign key. A view link needs an explicit logical join.
    owners: dict[str, str] = {}
    table_to_entity: dict[str, str] = {}
    for entity, kind, target_name in ENTITY_MAP.findall(bindings):
        put_unique(owners, target_name, entity)
        if kind == "table":
            table_to_entity[target_name] = entity
    columns: dict[tuple[str, str], tuple[str, str]] = {}
    for entity, attribute, target_name, column in ATTRIBUTE_MAP.findall(bindings):
        if owners.get(target_name) != entity:
            raise ValueError(f"Attribute mapping has no matching entity: {entity}.{attribute}")
        put_unique(columns, (target_name, column), (entity, attribute))
    fks = collect_fks(safe_lines(FK_SOURCE))
    approved: dict[str, tuple[str, str, str, str, str]] = {}
    for line in safe_lines(RELATION_SOURCE).splitlines():
        match = RELATION.fullmatch(line.strip())
        if match:
            name, source, target, from_card, to_card, fk = match.groups()
            put_unique(approved, fk, (name, source, target, from_card, to_card))

    output = ["package hartland", "", "model er", "", "// Vygenerované přímé vazby podle schválených identit.", ""]
    names: set[str] = set()
    for fk, (from_cols, to_cols) in sorted(fks.items()):
        source_tables = {table for table, _ in from_cols}
        target_tables = {table for table, _ in to_cols}
        if len(source_tables) != 1 or len(target_tables) != 1:
            raise ValueError(f"Foreign key crosses multiple source or target tables: {fk}")
        source = table_to_entity.get(next(iter(source_tables)))
        target = table_to_entity.get(next(iter(target_tables)))
        if source is None or target is None:
            continue
        if any(col not in columns for col in from_cols + to_cols):
            continue
        if any(columns[col][0] != source for col in from_cols) or any(columns[col][0] != target for col in to_cols):
            raise ValueError(f"Foreign-key attribute belongs to another entity: {fk}")
        if fk not in approved:
            raise ValueError(f"Missing approved relation identity and cardinality for {fk}")
        name, approved_source, approved_target, from_card, to_card = approved[fk]
        if (source, target) != (approved_source, approved_target) or name in names:
            raise ValueError(f"Ambiguous or mismatched relation identity: {fk}")
        names.add(name)
        output.append(
            f'def relation {name} {{ from: er.entity.{source}, to: er.entity.{target}, '
            f'cardinality: {{ from: "{from_card}", to: "{to_card}" }}, '
            f'binding: {{ fk: db.hartland.{fk} }} }}'
        )
    return "\n".join(output) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new output file outside model/")
    args = parser.parse_args()
    parent = args.output.parent.resolve(strict=True)
    if parent == MODEL.resolve() or MODEL.resolve() in parent.parents:
        parser.error("output must be outside model/")
    output = parent / args.output.name
    contents = render()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(output, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(contents)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
