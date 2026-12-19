"""In-memory evidence for the played routes that contribute to carrier invoices."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from math import isfinite

from hartland_sim.dates import month_end
from hartland_sim.ids import row_id
from hartland_sim.loop.dispatch import DayPlayback, PlayedRouteCharge
from hartland_sim.loop.finance import round_ratio
from hartland_sim.loop.pricing import halere
from hartland_sim.setup.rows import Row

Member = tuple[int, PlayedRouteCharge]
RouteIssue = tuple[int, str]
InvoiceIssue = tuple[int | None, str]


@dataclass(frozen=True, slots=True)
class CarrierDelivery:
    """The signed route IDs and immutable charges captured at delivery, before A/P groups them."""

    played_ids: tuple[int, ...]
    charges: tuple[Member, ...]

    @classmethod
    def capture(cls, played: DayPlayback) -> CarrierDelivery:
        return cls(
            tuple(trip.route.rows.route["route_id"] for trip in played.played),
            tuple(played.route_charges.items()),
        )


@dataclass
class CarrierMonth:
    """The route IDs observed in a single calendar month of this Loop."""

    month: date
    first_day: date
    opening_totals: tuple[tuple[int, int], ...]
    members: dict[int, PlayedRouteCharge] = field(default_factory=dict)
    route_issues: set[RouteIssue] = field(default_factory=set)
    _seen: set[int] = field(default_factory=set)
    _delivery_days: set[date] = field(default_factory=set)
    _finance_days: set[date] = field(default_factory=set)

    @classmethod
    def start(cls, day: date, accrued_before: Mapping[int, int]) -> CarrierMonth:
        return cls(day.replace(day=1), day, tuple(sorted(accrued_before.items())))

    def retain(
        self,
        day: date,
        delivery: CarrierDelivery,
        charges: Mapping[int, PlayedRouteCharge],
        payable: Mapping[int, tuple[int, int]],
    ) -> None:
        self._delivery_days.add(day)
        originals = dict(delivery.charges)
        played = Counter(delivery.played_ids)
        for ident in played.keys() | originals.keys() | charges.keys() | payable.keys():
            original = originals.get(ident)
            if ident in self._seen or played[ident] > 1:
                self.route_issues.add((ident, "duplicate_route"))
                self.members.pop(ident, None)
            elif not played[ident]:
                self.route_issues.add((ident, "extra_route"))
            elif original is None or ident not in charges:
                self.route_issues.add((ident, "missing_charge"))
            elif original != charges[ident]:
                self.route_issues.add((ident, "changed_charge"))
            elif original.day != day:
                self.route_issues.add((ident, "wrong_route_day"))
            elif payable.get(ident) != (original.carrier_id, original.charge_halere):
                self.route_issues.add((ident, "wrong_payable"))
            else:
                self.members[ident] = original
            self._seen.add(ident)

    def observe(
        self,
        day: date,
        accrued_before: Mapping[int, int],
        payable: Mapping[int, tuple[int, int]],
        invoice_rows: Iterable[Row],
        suppliers: Mapping[int, int],
        service_rate: int,
        *,
        financed: bool,
    ) -> CarrierMembership:
        closed = day == month_end(day)
        if financed:
            self._finance_days.add(day)
        missing_prefix = (self.month, self.first_day - timedelta(days=1)) if self.first_day > self.month else None
        elapsed = tuple(self.first_day + timedelta(days=offset) for offset in range((day - self.first_day).days + 1))
        missing_delivery = tuple(held for held in elapsed if held not in self._delivery_days)
        missing_finance = tuple(held for held in elapsed if held not in self._finance_days)
        expected = dict(accrued_before)
        for carrier, amount in payable.values():
            expected[carrier] = expected.get(carrier, 0) + amount

        members: dict[int, list[Member]] = defaultdict(list)
        observed: dict[int, int] = defaultdict(int)
        for ident, charge in sorted(self.members.items()):
            members[charge.carrier_id].append((ident, charge))
            observed[charge.carrier_id] += charge.charge_halere
        unreconciled = tuple(
            carrier
            for carrier in sorted(expected.keys() | observed.keys())
            if expected.get(carrier) != observed.get(carrier)
        )
        invoices, issues = _invoices_by_carrier(invoice_rows)
        expected_invoices = expected if closed and financed else {}
        for carrier in sorted(expected_invoices.keys() | invoices.keys()):
            if carrier in expected_invoices:
                issues.extend(
                    _invoice_issues(
                        carrier,
                        day,
                        expected_invoices[carrier],
                        service_rate,
                        suppliers.get(carrier),
                        invoices.get(carrier, ()),
                    )
                )
            else:
                issues.append((carrier, "extra_invoice"))

        complete = not any(
            (
                missing_prefix,
                self.opening_totals,
                missing_delivery,
                missing_finance,
                unreconciled,
                self.route_issues,
                issues,
            )
        )
        batches = tuple(
            CarrierBatch(
                carrier,
                expected.get(carrier),
                tuple(members.get(carrier, ())),
                tuple(invoices.get(carrier, ())),
                invoices[carrier][0].invoice_id if closed and complete else None,
            )
            for carrier in sorted(expected.keys() | members.keys() | invoices.keys())
        )
        return CarrierMembership(
            day,
            closed,
            batches,
            tuple(sorted(self.route_issues)),
            tuple(issues),
            unreconciled,
            missing_prefix,
            self.opening_totals,
            missing_delivery,
            missing_finance,
            complete,
        )


@dataclass(frozen=True, slots=True)
class CarrierInvoice:
    """The typed fields of a same-call route batch, even when its values are disputed."""

    invoice_id: int | None
    supplier_id: int | None
    issued_on: date | None
    net_halere: int | None
    vat_halere: int | None

    @classmethod
    def from_row(cls, row: Row) -> CarrierInvoice:
        issued = row.get("issued_on")
        return cls(
            _integer(row.get("ap_invoice_id")),
            _integer(row.get("supplier_id")),
            issued if type(issued) is date else None,
            _exact_halere(row.get("net_amount")),
            _exact_halere(row.get("vat_amount")),
        )


def _integer(value: object) -> int | None:
    return value if type(value) is int else None


def _exact_halere(value: object) -> int | None:
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not isfinite(value):
        return None
    amount = halere(value)
    return amount if amount / 100 == value else None


@dataclass(frozen=True, slots=True)
class CarrierBatch:
    carrier_id: int
    expected_halere: int | None
    members: tuple[Member, ...]
    invoices: tuple[CarrierInvoice, ...]
    verified_invoice_id: int | None

    @property
    def observed_halere(self) -> int:
        return sum(charge.charge_halere for _, charge in self.members)

    @property
    def invoice_ids(self) -> tuple[int, ...]:
        return tuple(sorted(invoice.invoice_id for invoice in self.invoices if invoice.invoice_id is not None))


@dataclass(frozen=True, slots=True)
class CarrierMembership:
    day: date
    closed: bool
    batches: tuple[CarrierBatch, ...]
    route_issues: tuple[RouteIssue, ...]
    invoice_issues: tuple[InvoiceIssue, ...]
    unreconciled_carriers: tuple[int, ...]
    missing_prefix: tuple[date, date] | None
    opening_totals: tuple[tuple[int, int], ...]
    missing_delivery_days: tuple[date, ...]
    missing_finance_days: tuple[date, ...]
    complete: bool


def _invoices_by_carrier(
    rows: Iterable[Row],
) -> tuple[dict[int, list[CarrierInvoice]], list[InvoiceIssue]]:
    invoices: dict[int, list[CarrierInvoice]] = defaultdict(list)
    issues: list[InvoiceIssue] = []
    for row in rows:
        if row.get("ref_kind") != "route_batch":
            continue
        carrier = _integer(row.get("ref_id"))
        if carrier is None:
            issues.append((None, "wrong_carrier"))
        else:
            invoices[carrier].append(CarrierInvoice.from_row(row))
    return invoices, issues


def _invoice_issues(
    carrier: int,
    day: date,
    net: int,
    service_rate: int,
    supplier: int | None,
    invoices: Sequence[CarrierInvoice],
) -> list[InvoiceIssue]:
    if not invoices:
        return [(carrier, "missing_invoice")]
    if len(invoices) > 1:
        return [(carrier, "duplicate_invoice")]
    (invoice,) = invoices
    ident = row_id("ap_invoice", supplier=supplier, ref_kind="route_batch", ref_id=carrier, issued_on=day)
    problems = (
        ("wrong_id", invoice.invoice_id != ident),
        ("wrong_supplier", supplier is None or invoice.supplier_id != supplier),
        ("wrong_date", invoice.issued_on != day),
        ("wrong_net", invoice.net_halere != net),
        ("wrong_vat", invoice.vat_halere != round_ratio(net * service_rate, 10_000)),
    )
    return [(carrier, reason) for reason, wrong in problems if wrong]
