from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from jsonschema import ValidationError

from hartland_sim.documents.golden import EntityRef, document_rows, golden_validator
from hartland_sim.documents.render import DocumentFact, Renderer
from hartland_sim.documents.templates import TemplateLibrary
from hartland_sim.ids import row_id
from hartland_sim.rng import rng
from hartland_sim.world import World

CUSTOMER = row_id("customer", code="fixture-0")
SKU = row_id("sku", sku_code="fixture-0")
EMPLOYEE = row_id("employee", code="fixture-0")


@pytest.mark.parametrize(
    ("family", "concept", "payload"),
    [
        (
            "return_request",
            "ReturnRequest",
            {
                "customer_id": CUSTOMER,
                "requested_resolution": "výměna zboží",
                "items": [{"sku_id": SKU, "quantity": 2.0}],
            },
        ),
        (
            "complaint",
            "Complaint",
            {"customer_id": CUSTOMER, "sku_id": SKU, "kind": "quality", "description": "rozbité sklenice"},
        ),
        (
            "promotion_sheet",
            "PromotionSheet",
            {
                "code": "PR-2025-10-014",
                "name": "Podzimní nabídka",
                "mechanic": "druhý kus za polovinu",
                "valid_from": "2025-10-06",
                "valid_to": "2025-10-19",
                "owner_employee_id": EMPLOYEE,
            },
        ),
        (
            "price_memo",
            "PriceMemo",
            {
                "code": "C-2025-11",
                "valid_from": "2025-11-01",
                "summary": "úprava cen kávy",
                "items": [{"sku_id": SKU, "unit_price_czk": 280.0}],
            },
        ),
        (
            "product_announcement",
            "ProductAnnouncement",
            {"sku_id": SKU, "name": "Harcafé Jemná", "launch_on": "2025-11-03", "summary": "jemná směs"},
        ),
        (
            "policy",
            "Policy",
            {
                "title": "Pravidla pro vystavení zboží",
                "version": 3,
                "effective_on": "2025-11-01",
                "change": "stojany zůstávají u pokladny",
                "owner_employee_id": EMPLOYEE,
            },
        ),
    ],
)
def test_each_registered_schema_validates_its_renderer_golden_and_rejects_an_extra_field(
    tmp_path: Path, facts: dict[str, dict[str, str]], family: str, concept: str, payload: dict[str, object]
) -> None:
    assert max(CUSTOMER, SKU, EMPLOYEE) < 0
    renderer = Renderer(World(date(2025, 6, 8)), TemplateLibrary.load(), tmp_path)
    fact = DocumentFact(
        facts,
        payload,
        datetime(2025, 6, 8, 9, tzinfo=UTC),
        "Podklady k vyřízení",
        sender_customer_id=CUSTOMER,
        entities={
            "promotion.name": EntityRef("promotion", 17),
            "promotion.owner_name": EntityRef("employee", EMPLOYEE),
        },
    )
    rendered = renderer.render(fact, family, rng("letter", family), injectors=())
    registry, golden = document_rows(rendered)
    assert golden is not None and golden["document_id"] == registry["document_id"]
    validator = golden_validator(family)
    assert not isinstance(validator.schema, bool)
    assert validator.schema["x-cn"] == f"Document.{concept}"
    validator.validate(golden["payload"])
    if family == "promotion_sheet":
        assert any(mention["entity"] == "promotion" for mention in golden["mentions"])
    with pytest.raises(ValidationError, match="Additional properties"):
        validator.validate({**golden["payload"], "outside_contract": True})


@pytest.mark.parametrize("family", ["campaign_brief", "competitor_note"])
def test_search_only_documents_have_registry_only(
    tmp_path: Path, facts: dict[str, dict[str, str]], family: str
) -> None:
    renderer = Renderer(World(date(2025, 6, 8)), TemplateLibrary.load(), tmp_path)
    fact = DocumentFact(facts, {}, datetime(2025, 6, 8, 9, tzinfo=UTC), "Přehled nabídky")
    registry, golden = document_rows(renderer.render(fact, family, rng("letter", family)))
    assert registry["family"] == family and golden is None
