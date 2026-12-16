"""Synthetic inputs for the standalone Czech statement formatter."""

from __future__ import annotations

from collections.abc import Iterable
from html import unescape
from typing import cast

import pytest

from hartland_sim.checks.statement import RevenueBridge, UnresolvedMemo, render_statement

EXAMPLE = (
    ("gross_revenue", "Hrubé tržby", 100_000),
    ("discounts", "Objemové slevy a slevy za šíři sortimentu", -4_000),
    ("sales_promotions", "Dohodnuté slevy, individuální ceny a retro bonusy", -4_000),
    ("marketing_promotions", "Promoční slevy a zboží zdarma", -4_000),
    ("net_revenue", "Čisté tržby / NNS", 88_000),
    ("delivery_costs", "Distribuční náklady", -8_000),
    ("customer_margin", "Zákaznická marže", 80_000),
    ("cogs", "Náklady na prodané zboží", -30_000),
    ("marketing_costs", "Marketingové náklady", -6_000),
    ("product_margin", "Produktová marže", 44_000),
    ("administration_costs", "Správní náklady", -2_500),
    ("financing_costs", "Finanční náklady", -1_500),
    ("journal_net_pl", "Čistý výsledek hospodaření", 31_199),
)
AMOUNTS = tuple((key, amount) for key, _, amount in EXAMPLE)
LABELS = tuple((key, label) for key, label, _ in EXAMPLE)
MEMO_LABEL = "Hrubé tržby včetně DPH"
MEMO_REASON = "Chybí rozpis původních objednávek podle ceníku a sazby DPH."
UNRESOLVED_MEMO = UnresolvedMemo(MEMO_REASON)
BRIDGE = RevenueBridge(order_net=88_000, issued_net=80_199, journal_net=79_699)


def _render(
    *,
    amounts: Iterable[tuple[str, int]] = AMOUNTS,
    labels: Iterable[tuple[str, str]] = LABELS,
    memo_label: str = MEMO_LABEL,
    memo: int | UnresolvedMemo = UNRESOLVED_MEMO,
    bridge: RevenueBridge = BRIDGE,
    unallocated_cost: int = 500,
) -> str:
    return render_statement(
        amounts=amounts,
        labels=labels,
        memo_label=memo_label,
        memo=memo,
        bridge=bridge,
        unallocated_cost=unallocated_cost,
    )


def _read_rows(document: str, heading: str, column_count: int) -> list[list[str]]:
    table = document.split(f"\n## {heading}\n\n", 1)[1].split("\n\n", 1)[0]
    rows = []
    for line in table.splitlines():
        boundary_start, *cells, boundary_end = line.split("|")
        assert boundary_start == boundary_end == ""
        assert len(cells) == column_count
        rows.append([unescape(cell.strip()) for cell in cells])
    return rows[2:]


def _body_cells(document: str) -> list[list[str]]:
    return _read_rows(document, "Výkaz", 4)


def _read_amount(text: str) -> int:
    return int(text.replace(" ", "").replace("−", "-"))


def test_all_thirteen_amounts_appear_in_twelve_body_rows() -> None:
    document = _render()
    assert "Částky jsou v haléřích." in document
    rows = _body_cells(document)
    assert len(rows) == 12
    for row, (_, label, amount) in zip(rows[:10], EXAMPLE[:10], strict=True):
        assert row[0] == label
        assert _read_amount(row[1]) == amount
        assert row[2:] == ["", ""]
    assert rows[10][::2] == ["Správní náklady", "Finanční náklady"]
    assert [_read_amount(cell) for cell in rows[10][1::2]] == [-2_500, -1_500]
    assert rows[11] == ["Čistý výsledek hospodaření", "+31 199", "", ""]


@pytest.mark.parametrize("amount, expected", [(-31_199, "−31 199"), (0, "0")])
def test_journal_result_is_supplied_even_for_a_loss_or_zero(amount: int, expected: str) -> None:
    document = _render(amounts=(*AMOUNTS[:-1], ("journal_net_pl", amount)))
    assert _body_cells(document)[11][1] == expected


def test_shuffled_keyed_inputs_render_identically() -> None:
    amounts = iter((*AMOUNTS[3:], *AMOUNTS[:3]))
    assert _render(amounts=amounts, labels=reversed(LABELS)) == _render()


@pytest.mark.parametrize("memo", [0, 8_487, UNRESOLVED_MEMO])
def test_memo_above_the_body_distinguishes_known_amount_from_unresolved(memo: int | UnresolvedMemo) -> None:
    before_body, _ = _render(memo=memo).split("## Výkaz", 1)
    (memo_line,) = [line for line in before_body.splitlines() if MEMO_LABEL in line]
    label, value = memo_line.split(" · ", 1)
    assert label == f"**{MEMO_LABEL}**"
    if isinstance(memo, UnresolvedMemo):
        assert value == f"Částka neurčena. {MEMO_REASON}"
    else:
        assert _read_amount(value) == memo


def test_bridge_and_unallocated_cost_are_separate_from_the_body() -> None:
    document = _render()
    bridge_rows = _read_rows(document, "Odsouhlasení tržeb a výsledku", 2)
    assert [(label, _read_amount(value)) for label, value in bridge_rows] == [
        ("Čisté tržby z objednávek", 88_000),
        ("Čisté tržby podle vystavených dokladů", 80_199),
        ("Čisté tržby podle účetního deníku", 79_699),
        ("Nepřiřazené náklady", 500),
    ]
    assert document.index("## Výkaz") < document.index("## Odsouhlasení tržeb a výsledku")


def test_one_haler_deltas_survive_without_recalculating_the_result() -> None:
    body = _body_cells(_render())
    amounts = tuple((key, -4_001 if key == "sales_promotions" else value) for key, value in AMOUNTS)
    bridge = RevenueBridge(order_net=88_000, issued_net=80_198, journal_net=79_699)
    document = _render(amounts=amounts, bridge=bridge, unallocated_cost=501)

    body[2][1] = "−4 001"
    assert _body_cells(document) == body
    bridge_rows = _read_rows(document, "Odsouhlasení tržeb a výsledku", 2)
    assert [_read_amount(value) for _, value in bridge_rows] == [88_000, 80_198, 79_699, 501]


def test_label_delimiters_and_line_breaks_stay_inside_the_cell() -> None:
    label = r"Správní | **náklady** \ [pozn.] <i> &"
    labels = tuple(
        (key, f"{label}\r\nčlenění\t  služeb" if key == "administration_costs" else value) for key, value in LABELS
    )
    rows = _body_cells(_render(labels=labels))
    assert len(rows) == 12
    assert rows[10] == [f"{label} členění služeb", "−2 500", "Finanční náklady", "−1 500"]


@pytest.mark.parametrize(
    "amounts, error",
    [
        (AMOUNTS[:-1], "missing amount key"),
        ((*AMOUNTS, AMOUNTS[0]), "duplicate amount key"),
        ((*AMOUNTS, ("extra", 42)), "unexpected amount key"),
    ],
)
def test_amount_keys_are_exhaustive(amounts: tuple[tuple[str, int], ...], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _render(amounts=amounts)


@pytest.mark.parametrize(
    "labels, error",
    [
        (LABELS[:-1], "missing label key"),
        ((*LABELS, LABELS[0]), "duplicate label key"),
        ((*LABELS, ("extra", "Navíc")), "unexpected label key"),
        ((("gross_revenue", " \t\n"), *LABELS[1:]), "gross_revenue.*nonblank"),
        ((("gross_revenue", LABELS[1][1]), *LABELS[1:]), "distinct labels"),
    ],
)
def test_labels_are_complete_and_identifiable(labels: tuple[tuple[str, str], ...], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _render(labels=labels)


@pytest.mark.parametrize(
    "financing_label",
    [
        "Režijní  náklady",
        "Režijní\t\u00a0náklady",
        "Režijní\u200b náklady",
        "Rez\u030cijni\u0301 na\u0301klady",
    ],
    ids=["repeated-space", "mixed-space", "zero-width-space", "decomposed-czech"],
)
def test_row_11_requires_distinct_rendered_labels(financing_label: str) -> None:
    labels = (
        *LABELS[:10],
        ("administration_costs", "Režijní náklady"),
        ("financing_costs", financing_label),
        LABELS[-1],
    )
    with pytest.raises(ValueError, match="distinct labels"):
        _render(labels=labels)


@pytest.mark.parametrize("label", ["\u200b", "\u200c \u2060", "\ufeff\u034f"], ids=["zwsp", "joiners", "format-mark"])
def test_invisible_body_label_is_rejected(label: str) -> None:
    labels = (*LABELS[:10], ("administration_costs", label), *LABELS[11:])
    with pytest.raises(ValueError, match="administration_costs.*nonblank"):
        _render(labels=labels)


@pytest.mark.parametrize("value", [True, False, 4_000.0, "4000", None])
def test_amounts_must_be_integers(value: object) -> None:
    with pytest.raises(ValueError, match="gross_revenue.*integer"):
        _render(amounts=(("gross_revenue", cast(int, value)), *AMOUNTS[1:]))


@pytest.mark.parametrize("value", [True, 1.0, "0", None, UnresolvedMemo(" \n"), UnresolvedMemo(cast(str, 0))])
def test_memo_requires_integer_or_explicit_valid_reason(value: object) -> None:
    with pytest.raises(ValueError, match="memo"):
        _render(memo=cast(int | UnresolvedMemo, value))


@pytest.mark.parametrize("label", ["\u00a0", "\u200b\ufeff"])
def test_memo_label_must_be_nonblank(label: str) -> None:
    with pytest.raises(ValueError, match="memo label.*nonblank"):
        _render(memo_label=label)


@pytest.mark.parametrize("field", ["order_net", "issued_net", "journal_net"])
def test_bridge_amounts_must_be_integers(field: str) -> None:
    values = {"order_net": 1, "issued_net": 2, "journal_net": 3, field: True}
    with pytest.raises(ValueError, match=rf"{field}.*integer"):
        _render(bridge=RevenueBridge(**values))


def test_unallocated_cost_must_be_an_integer() -> None:
    with pytest.raises(ValueError, match="unallocated_cost.*integer"):
        _render(unallocated_cost=cast(int, 500.0))


def test_grapheme_joiner_cannot_distinguish_row_11_labels() -> None:
    labels = (
        *LABELS[:10],
        ("administration_costs", "Režijní náklady"),
        ("financing_costs", "Režijní\u034f náklady"),
        LABELS[-1],
    )
    with pytest.raises(ValueError, match="financing_costs.*unsupported"):
        _render(labels=labels)


@pytest.mark.parametrize(
    "character",
    ["\ufe0f", "\U000e0100", "\u115f", "\u1160", "\u3164", "\uffa0", "\u2800", "α", "Ł", "١", "\x00", "\x7f"],
    ids=[
        "selector",
        "supplementary-selector",
        "hangul-leading",
        "hangul-vowel",
        "hangul",
        "halfwidth",
        "braille-blank",
        "greek",
        "non-czech-letter",
        "non-ascii-digit",
        "nul",
        "delete",
    ],
)
def test_labels_reject_unsupported_characters_inside_visible_text(character: str) -> None:
    label = f"Správní{character} náklady"
    labels = (*LABELS[:10], ("administration_costs", label), *LABELS[11:])
    with pytest.raises(ValueError, match="administration_costs.*unsupported"):
        _render(labels=labels)
    with pytest.raises(ValueError, match="memo label.*unsupported"):
        _render(memo_label=label)


def test_memo_label_policy_does_not_limit_the_free_text_reason() -> None:
    reason = "Chybí položka Ł–2.\nČástku 10 € ověřit | ručně."
    with pytest.raises(ValueError, match="memo label.*unsupported"):
        _render(memo_label="Podklad\u034f DPH", memo=UnresolvedMemo(reason))
    before_body = _render(memo=UnresolvedMemo(reason)).split("\n## Výkaz", 1)[0]
    assert "Částka neurčena. Chybí položka Ł–2. Částku 10 € ověřit &#124; ručně." in before_body


def test_labels_require_a_supported_letter_or_digit() -> None:
    punctuation = "( — / ? )"
    labels = (*LABELS[:10], ("administration_costs", punctuation), *LABELS[11:])
    with pytest.raises(ValueError, match="administration_costs.*letter or digit"):
        _render(labels=labels)
    with pytest.raises(ValueError, match="memo label.*letter or digit"):
        _render(memo_label=punctuation)
    assert "**2025** · 0" in _render(memo_label="2025", memo=0)


def test_czech_label_normalization_keeps_visible_accents_and_punctuation() -> None:
    raw_label = "\ufeff  U\u0301c\u030cetni\u0301\tna\u0301klady\u00a0–  „Část 2“\u200b  "
    expected = "Účetní náklady – „Část 2“"
    labels = (*LABELS[:10], ("administration_costs", raw_label), *LABELS[11:])
    document = _render(labels=labels, memo_label=raw_label)
    assert _body_cells(document)[10][0] == expected
    assert f"**{expected}** ·" in document


def test_generated_visible_label_boundary() -> None:
    czech = "áčďéěíňóřšťúůýž"
    visible = "".join(chr(codepoint) for codepoint in range(0x21, 0x7F)) + czech + czech.upper() + "„“‚‘’–—…−"
    for character in visible:
        label = f"Položka {character} 2"
        labels = (*LABELS[:-1], ("journal_net_pl", label))
        document = _render(labels=labels, memo_label=label)
        assert _body_cells(document)[11][0] == label, f"U+{ord(character):04X}"
        memo_line = document.splitlines()[2]
        assert unescape(memo_line).startswith(f"**{label}** ·"), f"U+{ord(character):04X}"


def test_generated_unsupported_mark_and_selector_boundary() -> None:
    for codepoint in (*range(0x300, 0x370), *range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0)):
        # ASCII punctuation before the mark prevents composition into an approved Czech letter.
        label = f"Položka ({chr(codepoint)} 2"
        labels = (*LABELS[:-1], ("journal_net_pl", label))
        with pytest.raises(ValueError, match="journal_net_pl.*unsupported"):
            _render(labels=labels)
        with pytest.raises(ValueError, match="memo label.*unsupported"):
            _render(memo_label=label)
