"""Internal Czech Markdown layout for already valued statement inputs."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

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
    for key, amount in _keyed(amounts, "amount").items():
        _require_amount(amount, key)
    body_labels = [_required_text(label, key) for key, label in _keyed(labels, "label").items()]
    if len(set(body_labels)) != len(body_labels):
        raise ValueError("statement keys require distinct labels")
    _required_text(memo_label, "memo label")
    if isinstance(memo, UnresolvedMemo):
        _required_text(memo.reason, "memo reason")
    else:
        _require_amount(memo, "memo amount")
    _require_amount(bridge.order_net, "order_net")
    _require_amount(bridge.issued_net, "issued_net")
    _require_amount(bridge.journal_net, "journal_net")
    _require_amount(unallocated_cost, "unallocated_cost")
    raise NotImplementedError("statement layout is not rendered yet")
