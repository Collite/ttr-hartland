"""Render a document from a fact and its supplied joins, with stable text and bytes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from email.headerregistry import Address
from email.message import EmailMessage
from email.policy import SMTP
from pathlib import Path
from threading import Lock

from hartland_sim.checks.czech import assert_czech
from hartland_sim.config import DATA_DIR
from hartland_sim.documents.golden import EntityRef
from hartland_sim.documents.templates import GoldenDelta, InjectionContext, Injector, TemplateLibrary
from hartland_sim.rng import Generator
from hartland_sim.world import World

DOCUMENT_DIR = DATA_DIR / "documents"
FORMATS = {"email": "eml", "web_form": "json", "letter": "md", "internal": "md"}
CHANNELS = {"email": "email", "web_form": "web_form", "letter": "letter_scan", "internal": "internal"}


@dataclass(frozen=True)
class DocumentFact:
    """The fact's display joins, extraction truth and delivery metadata."""

    fields: Mapping[str, object]
    payload: Mapping[str, object]
    received_at: datetime
    subject: str
    sender_name: str | None = None
    sender_email: str | None = None
    sender_customer_id: int | None = None
    injections: InjectionContext = InjectionContext()
    allow_names: tuple[str, ...] = ()
    entities: Mapping[str, EntityRef] = field(default_factory=dict)

    @property
    def sender_address(self) -> str | None:
        if self.sender_email is not None or self.sender_customer_id is None:
            return self.sender_email
        key = f"hartland-document-sender/{self.sender_customer_id}".encode()
        alias = hashlib.sha256(key).hexdigest()[:16]
        return f"zakaznik-{alias}@example.test"


@dataclass(frozen=True)
class Golden:
    payload: Mapping[str, object]
    delta: GoldenDelta
    slots: Mapping[str, str]


@dataclass(frozen=True)
class Rendered:
    text: str
    format: str
    path: Path  # relative to the document root
    code: str
    family: str
    channel: str
    sha256: str
    golden: Golden
    fact: DocumentFact


class Renderer:
    def __init__(self, world: World, library: TemplateLibrary, root: Path = DOCUMENT_DIR) -> None:
        self.world = world
        self.library = library
        self.root = root
        self._numbering = Lock()

    def render(
        self,
        fact: DocumentFact,
        family: str,
        rng: Generator,
        *,
        channel: str | None = None,
        injectors: tuple[Injector, ...] | None = None,
    ) -> Rendered:
        """Draw a variant and an optional admitted error. Explicit errors also support fixture coverage."""
        if fact.received_at.utcoffset() is None:
            raise ValueError("a received timestamp must include an offset")
        template = self.library.pick(family, rng, channel=channel)
        draft = template.draft(fact.fields)
        allowed = tuple(Injector(name) for name in template.injectors)
        if injectors is None:
            index = int(rng.integers(len(allowed) + 1))
            injectors = allowed[index : index + 1]
        if any(injector not in allowed for injector in injectors):
            raise ValueError(f"{template.source.name}: document injector is not admitted")
        context = fact.injections
        for injector in injectors:
            if injector == Injector.SKU_NICKNAME and context.sku_nickname is None:
                context = replace(context, sku_nickname=_catalogue_nickname(fact.fields, rng))
            draft = injector.apply(draft, context, rng)
        assert_czech(fact.subject, what="document subject", allow=fact.allow_names)
        assert_czech(draft.text, what=str(template.source), allow=fact.allow_names)
        format = FORMATS[template.channel]
        output = _encode(draft.text, format, fact)
        prefix = f"DOC-{fact.received_at.year:04d}"
        with self._numbering:
            number = self.world.counters.get(prefix, 0) + 1
            if number > 999_999:
                raise ValueError(f"{prefix}: document numbering exhausted")
            code = f"{prefix}-{number:06d}"
            relative = Path(f"{fact.received_at.year:04d}", f"{fact.received_at.month:02d}", f"{code}.{format}")
            _write_once(self.root / relative, output)
            self.world.counters[prefix] = number
        return Rendered(
            draft.text,
            format,
            relative,
            code,
            family,
            CHANNELS[template.channel],
            hashlib.sha256(output).hexdigest(),
            Golden(fact.payload, draft.golden, template.slots),
            fact,
        )


def _catalogue_nickname(fields: Mapping[str, object], rng: Generator) -> str | None:
    sku = fields.get("sku")
    held = (sku.get("nickname_cs") or sku.get("nicknames_cs")) if isinstance(sku, Mapping) else None
    names = [name.strip() for name in held.split(";") if name.strip()] if isinstance(held, str) else []
    return names[int(rng.integers(len(names)))] if names else None


def _encode(text: str, format: str, fact: DocumentFact) -> bytes:
    if format == "eml":
        email = fact.sender_address
        if email is None:
            raise ValueError("email documents need a synthetic sender address or a customer ID")
        message = EmailMessage(policy=SMTP)
        message["From"] = Address(fact.sender_name or "", addr_spec=email)
        message["Subject"] = fact.subject
        message["Date"] = fact.received_at
        message.set_content(text, cte="quoted-printable")
        return message.as_bytes()
    if format == "json":
        form = {"predmet": fact.subject, "jmeno": fact.sender_name, "email": fact.sender_address, "zprava": text}
        return (json.dumps(form, ensure_ascii=False, indent=2) + "\n").encode()
    return text.encode()


def _write_once(path: Path, output: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("xb")
    try:
        with handle:
            handle.write(output)
    except OSError:
        path.unlink()
        raise
