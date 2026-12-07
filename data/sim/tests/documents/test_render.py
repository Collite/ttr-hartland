import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, date, datetime
from email import policy
from email.parser import BytesParser
from pathlib import Path
from threading import Event

import pytest

from hartland_sim.checks.czech import assert_czech
from hartland_sim.documents import render as render_module
from hartland_sim.documents.render import DocumentFact, Renderer
from hartland_sim.documents.templates import (
    ExtraComplaint,
    InjectionContext,
    Injector,
    InvoiceReference,
    TemplateLibrary,
)
from hartland_sim.rng import rng
from hartland_sim.world import Checkpoint, World


@pytest.fixture
def return_fact(facts: dict[str, dict[str, str]]) -> DocumentFact:
    return DocumentFact(
        facts,
        {"invoice_number": "F-2025-0127", "sku_id": 9, "quantity": 2},
        datetime(2025, 6, 8, 9, tzinfo=UTC),
        "Žádost o vrácení zboží",
        "Jana Malá",
        sender_customer_id=101,
    )


@pytest.mark.parametrize(("channel", "extension"), [("email", "eml"), ("web_form", "json"), ("letter", "md")])
def test_a_return_renders_to_each_channel_with_stable_bytes(
    tmp_path: Path, return_fact: DocumentFact, channel: str, extension: str
) -> None:
    library = TemplateLibrary.load()
    siblings = []
    for tag in ("first", "second"):
        folder = tmp_path / tag
        world = World(date(2025, 6, 8))
        rendered = Renderer(world, library, folder).render(
            return_fact, "return_request", rng("letter", 17), channel=channel
        )
        assert rendered.path == Path(f"2025/06/DOC-2025-000001.{extension}")
        raw = (folder / rendered.path).read_bytes()
        assert rendered.sha256 == hashlib.sha256(raw).hexdigest()
        siblings.append(raw)
        assert world.counters == {"DOC-2025": 1}
        assert rendered.golden.payload == return_fact.payload
        if extension == "eml":
            message = BytesParser(policy=policy.default).parsebytes(raw)
            assert str(message["From"]) == f"Jana Malá <{return_fact.sender_address}>"
            assert "zakaznik101" not in str(message["From"])
            assert str(message["Subject"]) == return_fact.subject
            assert str(message["Date"]) == "Sun, 08 Jun 2025 09:00:00 +0000"
            assert message.get_content().replace("\r\n", "\n") == rendered.text
        elif extension == "json":
            form = json.loads(raw)
            assert form["predmet"] == return_fact.subject
            assert form["zprava"] == rendered.text
        else:
            assert raw.decode() == rendered.text
        assert_czech(rendered.text)
    assert siblings[0] == siblings[1]


def test_existing_file_leaves_world_counter_unchanged(tmp_path: Path, return_fact: DocumentFact) -> None:
    path = tmp_path / "2025/06/DOC-2025-000001.eml"
    path.parent.mkdir(parents=True)
    path.write_text("Původní obsah", encoding="utf-8")
    world = World(date(2025, 6, 8))
    renderer = Renderer(world, TemplateLibrary.load(), tmp_path)
    with pytest.raises(FileExistsError):
        renderer.render(return_fact, "return_request", rng("letter", 0), channel="email")
    assert not world.counters
    assert path.read_text(encoding="utf-8") == "Původní obsah"


def test_concurrent_renderers_use_one_counter_for_the_year(
    tmp_path: Path, return_fact: DocumentFact, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World(date(2025, 6, 8))
    library = TemplateLibrary.load()
    waiting, second_started, second_at_write = Event(), Event(), Event()
    real_write = render_module._write_once

    def coordinated_write(path: Path, output: bytes) -> None:
        if path.suffix == ".eml":
            waiting.set()
            assert second_started.wait(5)
            second_at_write.wait(0.5)
        else:
            second_at_write.set()
        real_write(path, output)

    monkeypatch.setattr(render_module, "_write_once", coordinated_write)

    def render(channel: str) -> str:
        renderer = Renderer(world, library, tmp_path)
        if channel == "web_form":
            second_started.set()
        return renderer.render(return_fact, "return_request", rng("letter", channel), channel=channel).code

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(render, "email")
        assert waiting.wait(5)
        second = pool.submit(render, "web_form")
        codes = {first.result(), second.result()}
    assert codes == {"DOC-2025-000001", "DOC-2025-000002"}
    assert world.counters == {"DOC-2025": 2}
    restored = Checkpoint.of(world).restore()
    resumed = Renderer(restored, library, tmp_path).render(return_fact, "return_request", rng("letter", 3))
    assert resumed.code == "DOC-2025-000003"


def test_each_template_renders_with_every_admitted_injector(tmp_path: Path, return_fact: DocumentFact) -> None:
    state = World(date(2025, 6, 8))
    fields = {**return_fact.fields, "sku": {"name_cs": "Harcafé Gold 200 g", "nicknames_cs": "zlatá káva"}}
    dated = date(2025, 6, 8)
    fact = replace(
        return_fact,
        fields=fields,
        injections=InjectionContext(
            invoice=InvoiceReference("F-2025-0127", 101, dated),
            nearby_invoices=(InvoiceReference("F-2025-0128", 101, dated),),
            extra_complaint=ExtraComplaint("Zásilka navíc dorazila pozdě.", {"description": "pozdní dodání"}),
        ),
    )
    for family, templates in TemplateLibrary.load().templates.items():
        for template in templates:
            renderer = Renderer(state, TemplateLibrary({family: (template,)}), tmp_path)
            for errors in ((), *((Injector(name),) for name in template.injectors)):
                rendered = renderer.render(fact, family, rng("letter", template.source.name), injectors=errors)
                assert rendered.text and "{{" not in rendered.text
                assert rendered.golden.payload == fact.payload
                if errors == (Injector.SKU_NICKNAME,):
                    assert "zlatá káva" in rendered.text
