"""The committed Czech document templates and their named slots."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

from jinja2 import Environment, StrictUndefined, TemplateError, meta
from jinja2 import Template as JinjaTemplate

from hartland_sim.config import DATA_DIR, ConfigError, build, read_yaml, validate
from hartland_sim.rng import Generator

TEMPLATE_DIR = DATA_DIR / "reference" / "templates"
LETTERS = frozenset({"return_request", "complaint"})
_ENV = Environment(undefined=StrictUndefined, keep_trailing_newline=True, autoescape=False)
_MARK = re.compile(r"\x00([0-9]+)\x00")


@dataclass(frozen=True)
class Variant:
    tone: str
    completeness: str


@dataclass(frozen=True)
class _Definition:
    family: str
    variant: Variant
    channel: str
    body: str
    slots: Mapping[str, str]
    injectors: tuple[str, ...]


@dataclass(frozen=True)
class SlotSpan:
    slot: str
    start: int
    end: int


@dataclass(frozen=True)
class GoldenDelta:
    spans: tuple[SlotSpan, ...]
    extra_complaints: tuple[Mapping[str, object], ...] = ()


@dataclass(frozen=True)
class Draft:
    text: str
    golden: GoldenDelta


@dataclass(frozen=True)
class Template:
    source: Path
    family: str
    variant: Variant
    channel: str
    slots: Mapping[str, str]
    injectors: tuple[str, ...]
    _compiled: JinjaTemplate

    def values(self, fact: Mapping[str, object]) -> dict[str, str]:
        """Resolve each dotted source against the fact and its supplied joins."""
        values = {}
        for name, path in self.slots.items():
            value: object = fact
            for part in path.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    raise ConfigError(f"{self.source.name}: missing slot {name} at {path}")
                value = value[part]
            if value is None or isinstance(value, Mapping | list | tuple):
                raise ConfigError(f"{self.source.name}: slot {name} at {path} needs a scalar value")
            values[name] = str(value)
        return values

    def render(self, fact: Mapping[str, object]) -> str:
        return self.render_slots(self.values(fact))

    def render_slots(self, values: Mapping[str, str]) -> str:
        return self._compiled.render(values)

    def draft(self, fact: Mapping[str, object]) -> Draft:
        """Record where a named slot occurs, even when two slots have the same surface."""
        values = self.values(fact)
        names = tuple(values)
        marked = self.render_slots({name: f"\x00{i}\x00" for i, name in enumerate(names)})
        parts: list[str] = []
        spans: list[SlotSpan] = []
        end = length = 0
        for mark in _MARK.finditer(marked):
            slot = names[int(mark[1])]
            prefix, value = marked[end : mark.start()], values[slot]
            parts.extend((prefix, value))
            start = length + len(prefix)
            length = start + len(value)
            spans.append(SlotSpan(slot, start, length))
            end = mark.end()
        parts.append(marked[end:])
        text = "".join(parts)
        if text != self.render_slots(values):
            raise ConfigError(f"{self.source.name}: document slots need plain interpolation to track their spans")
        return Draft(text, GoldenDelta(tuple(spans)))


@dataclass(frozen=True)
class InvoiceReference:
    number: str
    customer_id: int
    issued_on: date


@dataclass(frozen=True)
class ExtraComplaint:
    text: str
    payload: Mapping[str, object]


@dataclass(frozen=True)
class InjectionContext:
    sku_nickname: str | None = None
    invoice: InvoiceReference | None = None
    nearby_invoices: tuple[InvoiceReference, ...] = ()
    extra_complaint: ExtraComplaint | None = None


class Injector(StrEnum):
    MISSING_INVOICE = "missing_invoice_number"
    SKU_NICKNAME = "nickname_for_sku"
    TWO_COMPLAINTS = "two_complaints_in_one_letter"
    WRONG_INVOICE = "wrong_invoice_number"

    def apply(self, draft: Draft, context: InjectionContext, rng: Generator) -> Draft:
        """Edit displayed text and mention spans while keeping the original fact available to the golden writer."""
        match self:
            case Injector.MISSING_INVOICE:
                return _replace_slot(draft, "invoice", "neuvedeno", keep_mention=False)
            case Injector.SKU_NICKNAME:
                return _replace_slot(draft, "sku", context.sku_nickname) if context.sku_nickname else draft
            case Injector.TWO_COMPLAINTS:
                extra = context.extra_complaint
                if extra is None:
                    return draft
                golden = replace(draft.golden, extra_complaints=(*draft.golden.extra_complaints, extra.payload))
                separator = "\n" if draft.text.endswith("\n") else "\n\n"
                return Draft(f"{draft.text}{separator}Ještě jedna stížnost. {extra.text}\n", golden)
            case Injector.WRONG_INVOICE:
                invoice = context.invoice
                if invoice is None:
                    return draft
                eligible = sorted(
                    {
                        other.number
                        for other in context.nearby_invoices
                        if other.customer_id == invoice.customer_id
                        and other.number != invoice.number
                        and abs((other.issued_on - invoice.issued_on).days) <= 7
                    }
                )
                if not eligible:
                    return draft
                return _replace_slot(draft, "invoice", eligible[int(rng.integers(len(eligible)))], keep_mention=False)


def _replace_slot(draft: Draft, slot: str, replacement: str, *, keep_mention: bool = True) -> Draft:
    parts, spans = [], []
    end = offset = 0
    for span in draft.golden.spans:
        parts.append(draft.text[end : span.start])
        start = span.start + offset
        value = replacement if span.slot == slot else draft.text[span.start : span.end]
        parts.append(value)
        if span.slot != slot or keep_mention:
            spans.append(SlotSpan(span.slot, start, start + len(value)))
        offset += len(value) - (span.end - span.start)
        end = span.end
    parts.append(draft.text[end:])
    return Draft("".join(parts), replace(draft.golden, spans=tuple(spans)))


def _load_template(path: Path, group: str) -> Template:
    data = read_yaml(path)
    validate(data, "document_template", path.name)
    spec = build(_Definition, data)
    if spec.family != path.parent.name or (spec.family in LETTERS) != (group == "letters"):
        raise ConfigError(f"{path.name}: family does not match the template directory")
    if (spec.channel == "internal") != (group == "marketing"):
        raise ConfigError(f"{path.name}: channel does not match the template group")
    try:
        names = meta.find_undeclared_variables(_ENV.parse(spec.body))
        compiled = _ENV.from_string(spec.body)
    except TemplateError as error:
        raise ConfigError(f"{path.name}: {error}") from error
    if names != spec.slots.keys():
        raise ConfigError(
            f"{path.name}: body and slot declarations differ: {', '.join(sorted(names ^ spec.slots.keys()))}"
        )
    return Template(path, spec.family, spec.variant, spec.channel, spec.slots, spec.injectors, compiled)


@dataclass(frozen=True)
class TemplateLibrary:
    templates: Mapping[str, tuple[Template, ...]]

    @classmethod
    def load(cls, root: Path = TEMPLATE_DIR) -> TemplateLibrary:
        grouped: dict[str, list[Template]] = {}
        for group in ("letters", "marketing"):
            for path in sorted((root / group).glob("*/*.yaml")):
                template = _load_template(path, group)
                grouped.setdefault(template.family, []).append(template)
        if not grouped:
            raise ConfigError(f"{root}: no document templates")
        return cls(MappingProxyType({family: tuple(templates) for family, templates in grouped.items()}))

    def pick(self, family: str, rng: Generator, *, channel: str | None = None) -> Template:
        """Pick in path order using a caller-owned draw from the `letter` stream."""
        choices = self.templates.get(family, ())
        if channel is not None:
            choices = tuple(template for template in choices if template.channel == channel)
        if not choices:
            raise ConfigError(f"no document template for {family!r} in channel {channel!r}")
        return choices[int(rng.integers(len(choices)))]
