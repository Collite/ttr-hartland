"""The committed Czech document templates and their named slots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from jinja2 import Environment, StrictUndefined, TemplateError, meta
from jinja2 import Template as JinjaTemplate
from numpy.random import Generator

from hartland_sim.config import DATA_DIR, ConfigError, build, read_yaml, validate

TEMPLATE_DIR = DATA_DIR / "reference" / "templates"
LETTERS = frozenset({"return_request", "complaint"})
_ENV = Environment(undefined=StrictUndefined, keep_trailing_newline=True, autoescape=False)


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
