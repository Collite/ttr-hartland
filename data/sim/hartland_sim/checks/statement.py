"""Internal Czech Markdown layout for already valued statement inputs.

The caller supplies signed integer haléře and Czech labels. This module has no
data access or file output. It preserves valuation, posting and reconciliation
results as supplied, including the journal result and any unallocated cost.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from string import ascii_letters, digits, punctuation
from unicodedata import category, normalize

_AMOUNT_KEYS = (
    "gross_revenue",
    "discounts",
    "sales_promotions",
    "marketing_promotions",
    "net_revenue",
    "delivery_costs",
    "customer_margin",
    "cogs",
    "marketing_costs",
    "product_margin",
    "administration_costs",
    "financing_costs",
    "journal_net_pl",
)
_CZECH_LETTERS = "áčďéěíňóřšťúůýž"
_LABEL_TEXT = frozenset(ascii_letters + _CZECH_LETTERS + _CZECH_LETTERS.upper() + digits)
_LABEL_CHARACTERS = _LABEL_TEXT | frozenset(" " + punctuation + "„“‚‘’–—…−")
_MARKDOWN_ESCAPES = str.maketrans({character: f"&#{ord(character)};" for character in "&<>|\\`*_[]!~"})


@dataclass(frozen=True)
class RevenueBridge:
    """Net amounts in haléře, independently supplied for each basis."""

    order_net: int
    issued_net: int
    journal_net: int


@dataclass(frozen=True)
class UnresolvedMemo:
    """Why the list gross including VAT is unresolved."""

    reason: str


def _keyed[T](pairs: Iterable[tuple[str, T]], kind: str) -> dict[str, T]:
    values: dict[str, T] = {}
    for key, value in pairs:
        if key not in _AMOUNT_KEYS:
            raise ValueError(f"unexpected {kind} key: {key}")
        if key in values:
            raise ValueError(f"duplicate {kind} key: {key}")
        values[key] = value
    missing = [key for key in _AMOUNT_KEYS if key not in values]
    if missing:
        raise ValueError(f"missing {kind} key(s): {', '.join(missing)}")
    return values


def _require_amount(value: object, key: str) -> None:
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer number of haléře")


def _required_text(value: object, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be nonblank text")
    return " ".join(line.strip() for line in value.strip().splitlines())


def _required_label(value: object, key: str) -> str:
    """Normalize body and memo labels, then require visible Czech or ASCII label text.

    Remove formatting controls, collapse whitespace to ASCII spaces and compose to NFC. Require at least one
    Czech or basic Latin letter or ASCII digit. Other characters are limited to spaces, ASCII punctuation and the
    typographic quotes, dashes, ellipsis and minus sign listed above. Apply this policy only to labels.
    """
    if not isinstance(value, str):
        raise ValueError(f"{key} must be nonblank text")
    without_format_controls = "".join(character for character in value if category(character) != "Cf")
    label = normalize("NFC", " ".join(without_format_controls.split()))
    if not any(character in _LABEL_TEXT for character in label):
        raise ValueError(f"{key} must be nonblank text with a Czech or ASCII letter or digit")
    for character in label:
        if character not in _LABEL_CHARACTERS:
            raise ValueError(f"{key} contains an unsupported label character U+{ord(character):04X}")
    return label


def _format_amount(amount: int, *, show_plus: bool = False) -> str:
    grouped = f"{amount:+,}" if show_plus and amount > 0 else f"{amount:,}"
    return grouped.replace(",", " ").replace("-", "−")


def render_statement(
    *,
    amounts: Iterable[tuple[str, int]],
    labels: Iterable[tuple[str, str]],
    memo_label: str,
    memo: int | UnresolvedMemo,
    bridge: RevenueBridge,
    unallocated_cost: int,
) -> str:
    """Render supplied signed haléře and labels without calculating financial values."""
    body_amounts = _keyed(amounts, "amount")
    for key, amount in body_amounts.items():
        _require_amount(amount, key)
    body_labels = {key: _required_label(label, key) for key, label in _keyed(labels, "label").items()}
    if len(set(body_labels.values())) != len(body_labels):
        raise ValueError("statement keys require distinct labels")
    memo_heading = _required_label(memo_label, "memo label").translate(_MARKDOWN_ESCAPES)
    if isinstance(memo, UnresolvedMemo):
        reason = _required_text(memo.reason, "memo reason").translate(_MARKDOWN_ESCAPES)
        memo_text = f"Částka neurčena. {reason}"
    else:
        _require_amount(memo, "memo amount")
        memo_text = _format_amount(memo)
    _require_amount(bridge.order_net, "order_net")
    _require_amount(bridge.issued_net, "issued_net")
    _require_amount(bridge.journal_net, "journal_net")
    _require_amount(unallocated_cost, "unallocated_cost")

    cells = [
        (
            body_labels[key].translate(_MARKDOWN_ESCAPES),
            _format_amount(body_amounts[key], show_plus=key == "journal_net_pl"),
        )
        for key in _AMOUNT_KEYS
    ]
    rows = [f"| {label} | {value} | | |" for label, value in cells[:10]]
    (admin_label, admin), (financing_label, financing), (result_label, result) = cells[10:]
    rows.append(f"| {admin_label} | {admin} | {financing_label} | {financing} |")
    rows.append(f"| {result_label} | {result} | | |")
    return "\n".join(
        (
            "Částky jsou v haléřích.",
            "",
            f"**{memo_heading}** · {memo_text}",
            "",
            "## Výkaz",
            "",
            "| Položka | Částka | Položka | Částka |",
            "| --- | ---: | --- | ---: |",
            *rows,
            "",
            "## Odsouhlasení tržeb a výsledku",
            "",
            "| Položka | Částka |",
            "| --- | ---: |",
            f"| Čisté tržby z objednávek | {_format_amount(bridge.order_net)} |",
            f"| Čisté tržby podle vystavených dokladů | {_format_amount(bridge.issued_net)} |",
            f"| Čisté tržby podle účetního deníku | {_format_amount(bridge.journal_net)} |",
            f"| Nepřiřazené náklady | {_format_amount(unallocated_cost)} |",
            "",
        )
    )
