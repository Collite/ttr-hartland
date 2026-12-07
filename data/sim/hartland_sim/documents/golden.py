"""The document registry and the extraction truth derived from the logical rendered text."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Literal

from jsonschema import Draft202012Validator

from hartland_sim.config import DATA_DIR
from hartland_sim.ids import row_id
from hartland_sim.setup.rows import Row, row

if TYPE_CHECKING:
    from hartland_sim.documents.render import Rendered

SEARCH_ONLY = frozenset({"campaign_brief", "competitor_note"})
SCHEMA_DIR = DATA_DIR.parent / "run-set" / "docwh" / "schemas"


@dataclass(frozen=True)
class EntityRef:
    entity: Literal["customer", "invoice", "sku", "promotion", "employee", "okres"]
    id: int


@dataclass(frozen=True)
class LinkedSpan:
    entity: EntityRef
    start: int
    end: int

    def shifted(self, offset: int) -> LinkedSpan:
        return LinkedSpan(self.entity, self.start + offset, self.end + offset)


@cache
def golden_validator(family: str) -> Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / f"{family}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def document_rows(rendered: Rendered) -> tuple[Row, Row | None]:
    """Use the natural document code for identity and preserve the private sender link in the registry."""
    fact = rendered.fact
    document_id = row_id("document", code=rendered.code)
    registry = row(
        "document",
        document_id=document_id,
        code=rendered.code,
        family=rendered.family,
        received_at=fact.received_at,
        channel=rendered.channel,
        sender_name=fact.sender_name,
        sender_email=fact.sender_address,
        sender_customer_id=fact.sender_customer_id,
        format=rendered.format,
        path=rendered.path.as_posix(),
        sha256=rendered.sha256,
        language="cs",
    )
    if rendered.family in SEARCH_ONLY:
        return registry, None
    truth = rendered.golden
    payload = dict(truth.payload)
    if rendered.family == "complaint":
        payload = {"complaints": [payload, *(dict(extra) for extra in truth.delta.extra_complaints)]}
    golden_validator(rendered.family).validate(payload)
    linked = list(truth.delta.extra_mentions)
    for span in truth.delta.spans:
        entity = fact.entities.get(truth.slots[span.slot])
        if entity is not None and span.start < span.end:
            linked.append(LinkedSpan(entity, span.start, span.end))
    mentions = [
        {
            "span": [span.start, span.end],
            "text": rendered.text[span.start : span.end],
            "entity": span.entity.entity,
            "id": span.entity.id,
        }
        for span in sorted(linked, key=lambda span: (span.start, span.end))
    ]
    return registry, row(
        "document_golden", document_id=document_id, schema=rendered.family, payload=payload, mentions=mentions
    )
