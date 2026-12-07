import re
from pathlib import Path

import pytest
from docx import Document

from hartland_sim.checks.czech import assert_czech
from hartland_sim.config import ConfigError
from hartland_sim.documents.templates import TEMPLATE_DIR, TemplateLibrary
from hartland_sim.rng import rng


@pytest.fixture(scope="module")
def library() -> TemplateLibrary:
    return TemplateLibrary.load()


def test_every_template_fills_its_declared_slots(library: TemplateLibrary, facts: dict[str, dict[str, str]]) -> None:
    families = {
        "return_request",
        "complaint",
        "promotion_sheet",
        "price_memo",
        "product_announcement",
        "policy",
        "campaign_brief",
        "competitor_note",
    }
    assert library.templates.keys() == families
    for family, templates in library.templates.items():
        letters = family in {"return_request", "complaint"}
        assert len(templates) >= (6 if letters else 3)
        assert len({template.variant for template in templates}) == len(templates)
        assert {t.channel for t in templates} == ({"email", "web_form", "letter"} if letters else {"internal"})
        for template in templates:
            text = template.render(facts)
            assert text and "{{" not in text
            assert all(value in text for value in template.values(facts).values())
            assert_czech(text, what=str(template.source), allow=["Harcafé"])


def test_selection_uses_the_letter_stream_and_can_select_a_channel(library: TemplateLibrary) -> None:
    family = "return_request"
    first = rng("letter", "DOC-2025-000001")
    second = rng("letter", "DOC-2025-000001")
    selected = [library.pick(family, first, channel="web_form") for _ in range(10)]
    assert all(template.channel == "web_form" for template in selected)
    assert selected == [library.pick(family, second, channel="web_form") for _ in range(10)]


def test_missing_fact_names_the_source_slot(library: TemplateLibrary, facts: dict[str, dict[str, str]]) -> None:
    fact = {**facts, "invoice": {}}
    chosen = next(t for t in library.templates["return_request"] if "invoice" in t.slots)
    with pytest.raises(ConfigError, match=r"formalni-uplny-email\.yaml.*invoice\.number"):
        chosen.render(fact)


def test_loader_refuses_an_undeclared_slot(tmp_path: Path) -> None:
    seed = tmp_path / "letters" / "return_request" / "bad.yaml"
    seed.parent.mkdir(parents=True)
    seed.write_text(
        "family: return_request\nvariant: {tone: formální, completeness: úplný}\n"
        "channel: email\nbody: 'Dobrý den, {{ chybí }}'\nslots: {}\ninjectors: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=r"bad\.yaml.*chybí"):
        TemplateLibrary.load(tmp_path)


def test_word_house_uses_the_same_fields_as_the_promotion_sheet(library: TemplateLibrary) -> None:
    house = Document(str(TEMPLATE_DIR / "marketing" / "house.docx"))
    paragraphs = house.paragraphs + [
        p for table in house.tables for row in table.rows for cell in row.cells for p in cell.paragraphs
    ]
    fields = {field for p in paragraphs for field in re.findall(r"{{ (\w+) }}", p.text)}
    source = next(t for t in library.templates["promotion_sheet"] if t.source.name == "promocni-list.yaml")
    assert fields == source.slots.keys()
