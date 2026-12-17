"""In-memory evidence for the played routes that contribute to carrier invoices."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

from hartland_sim.loop.dispatch import DayPlayback, PlayedRouteCharge

Member = tuple[int, PlayedRouteCharge]
RouteIssue = tuple[int, str]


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
    members: dict[int, PlayedRouteCharge] = field(default_factory=dict)
    route_issues: set[RouteIssue] = field(default_factory=set)
    _seen: set[int] = field(default_factory=set)

    def retain(
        self,
        day: date,
        delivery: CarrierDelivery,
        charges: Mapping[int, PlayedRouteCharge],
        payable: Mapping[int, tuple[int, int]],
    ) -> None:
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
