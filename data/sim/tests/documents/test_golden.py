import hashlib
from dataclasses import replace
from datetime import UTC, date, datetime
from importlib import import_module
from pathlib import Path

import pytest

from hartland_sim.documents.golden import EntityRef, LinkedSpan, document_rows
from hartland_sim.documents.render import DocumentFact, Renderer
from hartland_sim.documents.templates import ExtraComplaint, InjectionContext, Injector, TemplateLibrary
from hartland_sim.rng import rng
from hartland_sim.world import World


def _return_fact(facts: dict[str, dict[str, str]]) -> DocumentFact:
    return DocumentFact(
        facts,
        {
            "customer_id": 101,
            "invoice_number": "F-2025-0127",
            "items": [{"sku_id": 9, "quantity": 2.0}],
            "requested_resolution": "výměna zboží",
        },
        datetime(2025, 6, 8, 9, tzinfo=UTC),
        "Žádost o vrácení zboží",
        "Jana Malá",
        sender_customer_id=101,
        injections=InjectionContext(sku_nickname="zlatá káva"),
        entities={
            "customer.name": EntityRef("customer", 101),
            "invoice.number": EntityRef("invoice", 6),
            "sku.name_cs": EntityRef("sku", 9),
            "document.sender_name": EntityRef("employee", 24),
        },
    )


def test_registry_and_golden_keep_true_ids_with_changed_surfaces(
    tmp_path: Path, facts: dict[str, dict[str, str]]
) -> None:
    fact = _return_fact(facts)
    library = TemplateLibrary.load()
    template = next(t for t in library.templates["return_request"] if t.source.name == "formalni-uplny-email.yaml")
    renderer = Renderer(World(date(2025, 6, 8)), TemplateLibrary({"return_request": (template,)}), tmp_path)
    rendered = renderer.render(
        fact, "return_request", rng("letter", 1), injectors=(Injector.SKU_NICKNAME, Injector.MISSING_INVOICE)
    )
    registry, golden = document_rows(rendered)
    assert golden is not None
    assert registry["document_id"] == golden["document_id"]
    assert registry["sender_customer_id"] == 101 and registry["language"] == "cs"
    assert registry["path"] == rendered.path.as_posix()
    assert registry["sha256"] == hashlib.sha256((tmp_path / rendered.path).read_bytes()).hexdigest()
    assert golden["schema"] == "return_request" and golden["payload"] == fact.payload
    assert [(m["entity"], m["id"], m["text"]) for m in golden["mentions"]] == [
        ("customer", 101, "Potraviny U Lípy"),
        ("sku", 9, "zlatá káva"),
        ("employee", 24, "Jana Malá"),
    ]
    for mention in golden["mentions"]:
        start, end = mention["span"]
        assert rendered.text[start:end] == mention["text"]


def test_pdf_twin_keeps_the_logical_golden(tmp_path: Path, facts: dict[str, dict[str, str]]) -> None:
    renderer = Renderer(World(date(2025, 6, 8)), TemplateLibrary.load(), tmp_path)
    letter = renderer.render(_return_fact(facts), "return_request", rng("letter", 5), channel="letter", injectors=())
    pdf_path = letter.path.with_suffix(".pdf")
    canvas = import_module("reportlab.pdfgen.canvas").Canvas(str(tmp_path / pdf_path))
    for i, line in enumerate(letter.text.splitlines()):
        canvas.drawString(35, 800 - 16 * i, line)
    canvas.save()
    twin = replace(
        letter, path=pdf_path, format="pdf", sha256=hashlib.sha256((tmp_path / pdf_path).read_bytes()).hexdigest()
    )
    registry, golden = document_rows(twin)
    assert registry["format"] == "pdf"
    assert registry["sha256"] != letter.sha256
    assert golden == document_rows(letter)[1]


def test_second_complaint_is_a_second_extraction_record(tmp_path: Path, facts: dict[str, dict[str, str]]) -> None:
    first = {"customer_id": 101, "kind": "quality", "description": "rozbité sklenice", "sku_id": 9}
    second = {"customer_id": 101, "kind": "delivery", "description": "chybějící výrobek", "sku_id": 63}
    added_sku = "Čaj s mátou"
    added_text = f"V dalším balení chyběl {added_sku}."
    start = added_text.index(added_sku)
    extra = ExtraComplaint(added_text, second, (LinkedSpan(EntityRef("sku", 63), start, start + len(added_sku)),))
    fact = replace(
        _return_fact(facts),
        payload=first,
        injections=InjectionContext(sku_nickname="zlatá káva", extra_complaint=extra),
    )
    library = TemplateLibrary.load()
    template = next(t for t in library.templates["complaint"] if t.source.name == "formalni-uplny-email.yaml")
    renderer = Renderer(World(date(2025, 6, 8)), TemplateLibrary({"complaint": (template,)}), tmp_path)
    letter = renderer.render(
        fact, "complaint", rng("letter", 5), injectors=(Injector.TWO_COMPLAINTS, Injector.SKU_NICKNAME)
    )
    assert (found := document_rows(letter)[1]) is not None
    assert found["payload"] == {"complaints": [first, second]}
    mentions = [m for m in found["mentions"] if m["entity"] == "sku"]
    assert [(m["id"], m["text"]) for m in mentions] == [(9, "zlatá káva"), (63, added_sku)]
    for mention in mentions:
        start = letter.text.index(mention["text"])
        assert mention["span"] == [start, start + len(mention["text"])]


@pytest.mark.parametrize("channel", ["email", "web_form"])
def test_service_complaint_does_not_need_an_invoice_or_sku(
    tmp_path: Path, facts: dict[str, dict[str, str]], channel: str
) -> None:
    fields = {name: row for name, row in facts.items() if name not in {"invoice", "sku"}}
    fields["complaint"] = {"issue_cs": "nesprávný termín návštěvy"}
    service = {"customer_id": 101, "kind": "service", "description": "nesprávný termín návštěvy"}
    fact = replace(_return_fact(facts), fields=fields, payload=service)
    renderer = Renderer(World(date(2025, 6, 8)), TemplateLibrary.load(), tmp_path)
    letter = renderer.render(fact, "complaint", rng("letter", 15), channel=channel, injectors=())
    record, golden = document_rows(letter)
    assert record["channel"] == channel and record["sender_customer_id"] == 101
    assert golden is not None and golden["payload"] == {"complaints": [service]}
    assert [(m["entity"], m["id"], m["text"]) for m in golden["mentions"]] == [
        ("customer", 101, "Potraviny U Lípy"),
    ]
    assert "nesprávný termín návštěvy" in letter.text
