from datetime import date

import pytest

from hartland_sim.checks.czech import assert_czech
from hartland_sim.documents.templates import (
    Draft,
    ExtraComplaint,
    InjectionContext,
    Injector,
    InvoiceReference,
    TemplateLibrary,
)
from hartland_sim.rng import rng


@pytest.fixture
def letter(facts: dict[str, dict[str, str]]) -> Draft:
    template = next(
        item
        for item in TemplateLibrary.load().templates["return_request"]
        if item.source.name == "formalni-uplny-email.yaml"
    )
    return template.draft(facts)


def surfaces(draft: Draft) -> list[tuple[str, str]]:
    return [(span.slot, draft.text[span.start : span.end]) for span in draft.golden.spans]


def test_missing_invoice_leaves_the_true_fact_available(letter: Draft, facts: dict[str, dict[str, str]]) -> None:
    changed = Injector.MISSING_INVOICE.apply(letter, InjectionContext(), rng("letter", "missing"))
    true_number = facts["invoice"]["number"]
    assert true_number not in changed.text
    assert ("invoice", true_number) in surfaces(letter)
    assert surfaces(changed) == [(slot, text) for slot, text in surfaces(letter) if slot != "invoice"]
    assert "neuvedeno" in changed.text


def test_the_nickname_moves_the_sku_span_and_composes_with_a_missing_invoice(letter: Draft) -> None:
    draw = rng("letter", "nickname")
    nickname = Injector.SKU_NICKNAME.apply(letter, InjectionContext(sku_nickname="zlatá káva"), draw)
    composed = Injector.MISSING_INVOICE.apply(nickname, InjectionContext(), draw)
    expected = [(slot, "zlatá káva" if slot == "sku" else text) for slot, text in surfaces(letter)]
    assert surfaces(nickname) == expected
    assert surfaces(composed) == [(slot, text) for slot, text in expected if slot != "invoice"]
    assert "Harcafé Gold 200 g" not in composed.text
    assert_czech(composed.text)


def test_only_another_invoice_for_the_same_customer_within_a_week_can_replace_it(letter: Draft) -> None:
    invoice = InvoiceReference("F-2025-0127", 101, date(2025, 6, 8))
    context = InjectionContext(
        invoice=invoice,
        nearby_invoices=(
            invoice,
            InvoiceReference("F-2025-0066", 102, date(2025, 6, 8)),
            InvoiceReference("F-2025-0011", 101, date(2025, 5, 31)),
            InvoiceReference("F-2025-0142", 101, date(2025, 6, 15)),
        ),
    )
    changed = Injector.WRONG_INVOICE.apply(letter, context, rng("letter", "wrong"))
    assert "F-2025-0142" in changed.text and invoice.number not in changed.text
    assert ("invoice", invoice.number) in surfaces(letter)
    assert not any(slot == "invoice" for slot, _ in surfaces(changed))


def test_two_complaints_keep_both_reasons_and_the_original_mentions(letter: Draft) -> None:
    extra = ExtraComplaint(
        "Zásilka navíc dorazila o den později.", {"kind": "delivery", "description": "pozdní dodání"}
    )
    changed = Injector.TWO_COMPLAINTS.apply(letter, InjectionContext(extra_complaint=extra), rng("letter", "two"))
    assert changed.text.startswith(letter.text)
    assert extra.text in changed.text
    assert surfaces(changed) == surfaces(letter)
    assert changed.golden.extra_complaints == (extra.payload,)
    assert letter.golden.extra_complaints == ()
    assert_czech(changed.text, allow=["Harcafé"])
