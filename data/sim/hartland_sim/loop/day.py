"""The day loop (`05` §3, G1 S1.4 T2): one simulated day, its steps in their order, then the period ends; a run moves
the `World` a day at a time from the warm-up's first day, its rows written through the warm-up switch (`Output`: none
before `history.first_day`).

**The steps** (`STEPS`), each a method of `Loop` taking the day:
- `weather`: the regions' temperatures of the day (S1's weather term) and its `weather_daily` rows;
- 3 `acquisition` — the acquisitions, losses and cross-sales — first, as S1.2 built it: a store acquired today
  orders today, and one lost today buys nothing;
- `placements` (G2 S2.5, `loop.pos.revalidate`): the displays the month-end lent from today, revalidated after the
  acquisitions — one at a customer not active today (lost today) is cancelled: no loan, its asset in stock and its
  cost in the region's display budget again — before the demand reads the running loans and the visits the budget;
  a pilot-mode build keeps the cancelled one's decision as `cancelled` (G2 S2.6, `loop.pilot.revalidate`);
- `conditions`, on a month's first day: the month's `customer_condition` from what the month before booked
  (`month_end.conditions`), after the acquisitions, so a store lost on the 1st has none and one acquired on the 1st
  has one; the warm-up's first month has none (no month before it);
- 1 `demand`: the day's latent demand into the baskets, and the baskets that order;
- 2 `field` (`loop.field`): the tourplans re-cut on a rep's area move (`field.recut`: the stores won and lost
  since the month-end too), the day's visit plan and its rep prompts (`loop.prompts.generate`; on a month's 1st
  the month's figures first, `prompts.refresh`, before step 4 books the day's orders), the visits, their
  observations and competitor sightings — a converting one then takes its customer's basket as its order, among the
  day's baskets the orders step makes — the give-aways (`field.handouts`, G2 S2.3), the stores' conversion counts
  (`field.tally`), the prompts classified after them (`prompts.classify`) and the notes; in the warm-up only the
  visits, their orders and the counts, which move the `World` (nothing else is written, and every draw is the visit's
  or the prompt's own: no prompt is made before the data, so their memory starts with it);
- 4 `orders`: the customers' asks, then the baskets' orders, priced (`loop.orders`);
- 5 `supply`: allocate released orders, replenish from the weekly plan, receive due factory deliveries and roll stock;
- 6 `delivery`: ship picked orders and plan the next operating day;
- 7 `finance`, 8 `shops` (G4), 8b `documents` (DOC): stubs, called and returning nothing;
- the period ends (`periods`), on the last calendar day of each: a quarter's runs `quarter_end.roll_lists` — M+1's
  channel lists need Q+1's standard list — then `month_end.close` (its last step the point of sale's: the displays,
  the asset ledger, G2 S2.3), then `quarter_end.roll_budgets`, which reads the
  month-end's plan of M+1…M+3 (= Q+1); 31 December then `year_end.close`; any other month's last day
  `month_end.close`;
- 9 `checkpoint`: `World.day` and `last_day_done` move to the day. The checkpoint row itself is written when the
  build ends (`cli build-world`); the warm-up's last day keeps one (`warm_up_end`), from which a null-world or
  re-parameterised build can start.

`Loop` holds what a run reads beside the `World` — the demand's and the reps' terms, the order desk, the period ends'
terms, the climate, the visits' crew, the prompts' rulebook — built again from the configs for a run (never pickled),
and what the run did (`Report`).
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np

from hartland_sim.config import StoriesConfig, WorldConfig
from hartland_sim.dates import month_end, quarter_end
from hartland_sim.io.delivery_costs import DeliveryCosts
from hartland_sim.loop import (
    acquisition,
    carrier,
    delivery_finance,
    demand,
    dispatch,
    events,
    finance,
    finance_returns,
    orders,
    payables,
    pilot,
    pricing,
    routes,
    shops,
    supply,
    warehouse,
)
from hartland_sim.loop.events import StopOutcome
from hartland_sim.loop.field import (
    Crew,
    calls,
    handouts,
    note,
    observe,
    plan,
    recut,
    sight,
    sighting_row,
    take_orders,
    tally,
    visit,
    visit_plan_row,
    visit_row,
)
from hartland_sim.loop.pricing import Rules
from hartland_sim.loop.prompts import Prompt, Rulebook, classify, generate, prompt_row, refresh
from hartland_sim.loop.warmup import Output
from hartland_sim.loop.weather import Climate
from hartland_sim.period import Closing
from hartland_sim.period import month_end as month_end_hook
from hartland_sim.period import quarter_end as quarter_end_hook
from hartland_sim.period import year_end as year_end_hook
from hartland_sim.setup.portfolio import Sku
from hartland_sim.setup.rows import Row, Tables, tables
from hartland_sim.world import BillingLine, Checkpoint, World

STEPS = (
    "weather",
    "acquisition",
    "placements",
    "conditions",
    "demand",
    "field",
    "orders",
    "supply",
    "delivery",
    "finance",
    "shops",
    "documents",
    "periods",
    "checkpoint",
)
Array = np.ndarray[Any, Any]


def quarter(day: date) -> str:
    return f"{day.year}-Q{(day.month - 1) // 3 + 1}"


@dataclass
class Report:
    """What a run did, by quarter (`2024-Q1`): its orders and lines, the asks granted and refused by reason, the orders
    held by reason, and its days and the seconds they took (`checks.timing`)."""

    quarters: dict[str, Counter[str]] = field(default_factory=dict)
    delivery: dict[str, dict[str, int | str | dict[str, int]]] = field(default_factory=dict)

    def timed(self, day: date, seconds: float) -> None:
        held = self.quarters.setdefault(quarter(day), Counter())
        held["days"] += 1
        held["seconds"] += seconds  # type: ignore[assignment]  # a Counter holds the float too

    def timed_supply(self, day: date, started: float) -> None:
        held = self.quarters.setdefault(quarter(day), Counter())
        elapsed = round((time.perf_counter() - started) * 1_000_000)
        held["supply_max_us"] = max(held["supply_max_us"], elapsed)

    def add(self, day: date, done: orders.Day) -> None:
        held = self.quarters.setdefault(quarter(day), Counter())
        held["orders"] += done.orders
        held["lines"] += done.lines
        held["granted"] += done.granted
        for reason, n in done.refused.items():
            held[f"refused:{reason}"] += n
        for reason, n in done.held.items():
            held[f"held:{reason}"] += n


@dataclass
class Today:
    """What a day's steps hand on to the next ones."""

    temps: Array
    shares: demand.Shares
    events: list[demand.BasketReady] = field(default_factory=list)
    picks: list[supply.PickOrder] = field(default_factory=list)
    picked_movements: list[Row] = field(default_factory=list)
    delivery_orders: dict[int, Row] = field(default_factory=dict)
    billing: list[tuple[Row, list[Row]]] = field(default_factory=list)
    drops: list[StopOutcome] = field(default_factory=list)
    delivered: list[BillingLine] = field(default_factory=list)
    pending_lines: set[int] = field(default_factory=set)
    receipts: Tables = field(default_factory=tables)
    freight_cases: dict[int, int] = field(default_factory=dict)
    carrier_charges: dict[int, tuple[int, int]] = field(default_factory=dict)
    carrier_delivery: carrier.CarrierDelivery | None = None
    carrier_route_charges: dict[int, dispatch.PlayedRouteCharge] = field(default_factory=dict)
    carrier_membership: carrier.CarrierMembership | None = None
    warehouse_picks: warehouse.WarehousePicks | None = None
    warehouse_close: warehouse.WarehouseClose | None = None


@dataclass
class Loop:
    """A run's day loop (module docstring)."""

    world: World
    config: WorldConfig
    output: Output
    terms: demand.Terms
    reps: acquisition.Reps
    desk: orders.Desk
    closing: Closing
    replenishment: supply.Replenishment
    inbound: supply.Inbound
    climate: Climate
    crew: Crew
    rulebook: Rulebook
    last_day_done: date
    report: Report = field(default_factory=Report)
    warm_up_end: Checkpoint | None = None
    _today: Today | None = field(default=None, repr=False)
    delivery_terms: routes.DeliveryTerms | None = None
    delivery_costs: DeliveryCosts | None = None
    delivery_events: events.EventPolicy | None = None
    sku_units: dict[int, int] = field(default_factory=dict)
    sku_vats: dict[int, int] = field(default_factory=dict)
    shop_terms: shops.ShopTerms | None = None
    shop_seconds: float = 0
    _warehouse_month: warehouse.WarehouseLedger | None = field(default=None, init=False, repr=False)
    _carrier_month: carrier.CarrierMonth | None = field(default=None, init=False, repr=False)

    @classmethod
    def of(
        cls,
        world: World,
        config: WorldConfig,
        stories: StoriesConfig,
        skus: Sequence[Sku],
        output: Output,
        *,
        delivery_terms: routes.DeliveryTerms | None = None,
        delivery_costs: DeliveryCosts | None = None,
    ) -> Loop:
        state = world.demand
        if state is None:
            raise ValueError("the World has no demand state (setup makes it)")
        rules = Rules.of(world, config, stories)
        closing = Closing.of(world, config, stories, skus, rules)
        replenishment = supply.Replenishment.of(config, stories, skus)
        if not world.stock_plan:
            month_end_hook.first_stock_plan(world, closing, world.day + timedelta(days=1))
        if delivery_terms is not None and world.delivery is None:
            world.delivery = routes.DeliveryState()
        return cls(
            world,
            config,
            output,
            demand.Terms.of(state, stories),
            acquisition.Reps.of(world, stories),
            orders.Desk.of(world, rules, config),
            closing,
            replenishment,
            supply.Inbound.of(replenishment.dcs),
            Climate.load(),
            Crew.of(world, config, stories),
            Rulebook.of(world, config, stories),
            world.day,
            delivery_terms=delivery_terms,
            delivery_costs=delivery_costs,
            delivery_events=events.EventPolicy.of(config.delivery, stories, delivery_terms) if delivery_terms else None,
            sku_units={sku.sku_id: sku.units_per_case for sku in skus},
            sku_vats={sku.sku_id: round(sku.vat_rate * 100) for sku in skus},
            shop_terms=shops.ShopTerms.of(world, config, stories, skus) if delivery_terms is not None else None,
        )

    def run(self, day: date) -> None:
        """One day (module docstring): the day after the `World`'s."""
        if day != self.world.day + timedelta(days=1):
            raise ValueError(f"the World is after {self.world.day}: the next day is not {day}")
        started = time.perf_counter()
        for step in STEPS:
            getattr(self, step)(day)
        self.report.timed(day, time.perf_counter() - started)

    def until(self, last: date) -> None:
        """Every day from the `World`'s next to `last`, both included."""
        day = self.world.day + timedelta(days=1)
        while day <= last:
            self.run(day)
            day += timedelta(days=1)

    @property
    def moves(self) -> frozenset[date]:
        """The days a rep takes another area (`04` S3's area moves): its duty's first day, after the opening; built
        again, as `World.duty`'s index is, whenever `duties` is another list or another length (a duty added later)."""
        duties = self.world.duties
        held = self.__dict__.get("_moves")
        if held is None or held[0] is not duties or held[1] != len(duties):
            opening = self.config.history.warm_up_from
            found = frozenset(d.valid_from for d in duties if d.kind == "rep_area" and d.valid_from > opening)
            held = self.__dict__["_moves"] = (duties, len(duties), found)
        return held[2]

    @property
    def today(self) -> Today:
        if self._today is None:
            raise ValueError("the day's weather has not run")
        return self._today

    # ── the steps ──────────────────────────────────────────────────────────────

    def weather(self, day: date) -> None:
        state = self.world.demand
        assert state is not None
        temps = np.array([self.climate.day(region, day).temp_mean_c for region in state.regions])
        self.output.append(day, "weather_daily", self.climate.rows(day))
        self._today = Today(temps, state.catalogue.shares(day, len(state.lines)))

    def acquisition(self, day: date) -> None:
        acquisition.step(self.world, self.reps, day, self.today.shares)

    def placements(self, day: date) -> None:
        pilot.revalidate(self.world, day)

    def conditions(self, day: date) -> None:
        if day.day == 1 and day != self.config.history.warm_up_from:
            month_end_hook.conditions(self.world, self.closing, day, self.output)

    def demand(self, day: date) -> None:
        today = self.today
        today.events = demand.step(self.world, self.terms, day, today.temps, today.shares)

    def field(self, day: date) -> None:
        """Step 2: a rep's area move re-cuts the tourplans on its day; the day's visit plan, the visits and their
        orders; on a written day the plan's prompts before the visits, then the observations, sightings, the prompts'
        outcomes and the notes (module docstring); G2 S2.1–S2.3."""
        if day in self.moves:
            recut(self.world, day, self.config.field)
        planned = plan(self.world, day)
        self.output.append(day, "visit_plan", (visit_plan_row(p, day) for p in planned))
        written = self.output.writes(day)
        briefed: list[Prompt] = []
        if written:
            refresh(self.world, self.rulebook, day)  # on the 1st, before its orders (step 4) book into the ring
            briefed = generate(self.world, self.rulebook, self.desk.rules, day, planned)
        made = visit(self.world, self.crew, day, calls(self.world, self.crew, day, planned))
        today = self.today
        if not written:  # the warm-up: the visits and their orders move the World, the rest is dropped
            today.events = take_orders(self.world, self.crew, day, made, today.events, today.shares)
            tally(made)
            return
        observations = observe(self.world, self.crew, day, made, today.events)
        self.output.append(day, "visit_observation", observations)
        sightings = sight(self.world, self.crew, day, made)
        self.output.append(day, "competitor_sighting", (sighting_row(s) for s in sightings))
        today.events = take_orders(self.world, self.crew, day, made, today.events, today.shares)
        self.output.append(day, "pos_handout", handouts(self.world, self.crew, day, made, today.events))
        tally(made)
        listings = classify(self.world, self.rulebook, day, briefed, made, today.events)
        note(self.world, self.crew, day, made, observations, sightings, listings)
        self.output.append(day, "visit", (visit_row(v, day) for v in made))
        self.output.append(day, "rep_prompt", (prompt_row(p, day) for p in briefed))

    def orders(self, day: date) -> None:
        events = self.today.events
        if self.shop_terms is not None and self.output.writes(day):
            events = [event for event in events if event.channel != shops.CHANNEL]
            events.extend(self.world.shop_orders)
            self.world.shop_orders.clear()
        done = orders.step(self.world, self.desk, day, events, self.output, deliver=self.delivery_terms is not None)
        self.today.picks = done.picks
        self.today.delivery_orders = done.delivery_orders
        self.today.billing = done.billing
        if self.delivery_costs is not None:
            for table, ident, values in done.order_patches:
                self.delivery_costs.outcome(table, ident, values)
        self.report.add(day, done)

    def supply(self, day: date) -> None:
        started = time.perf_counter()
        world, output = self.world, self.output
        written = output.writes(day)
        output.append(day, "stock_movement", supply.launch_stock(world, self.replenishment, day, write=written))
        picked = supply.pick_day(world, day, self.today.picks, write=written)
        self.today.picked_movements = picked.movements
        output.append(day, "stock_movement", picked.movements)
        supply.reorder_if_monday(world, self.replenishment, day, write=written)
        today = self.today
        today.receipts = supply.receive_due(world, self.inbound, day, write=written, freight_cases=today.freight_cases)
        for table, rows in today.receipts.items():
            output.append(day, table, rows)
        if written:
            output.append(day, "stock_day", supply.roll_stock_day(world, self.replenishment, day))
        self.report.timed_supply(day, started)

    def delivery(self, day: date) -> None:
        """Play today's plans, then schedule the next operating day's picks and retries."""
        state, terms, costs, policy = (
            self.world.delivery,
            self.delivery_terms,
            self.delivery_costs,
            self.delivery_events,
        )
        if state is None or terms is None or costs is None or policy is None or not self.output.writes(day):
            return
        due = state.road_routes.pop(day, [])
        played = dispatch.play_day(
            due,
            day,
            terms,
            policy,
            self.climate,
            lambda dc: self._dispatcher(terms.dc_codes[dc], day),
        )
        self.today.drops = [stop for route in played.played for stop in route.stops]
        self.today.carrier_charges = played.payable
        self.today.carrier_delivery = carrier.CarrierDelivery.capture(played)
        self.today.carrier_route_charges = played.route_charges
        for table, rows in played.rows.items():
            self.output.append(day, table, rows)
        for table in ("delivery_event", "dispatch_case"):
            if table not in played.rows:
                self.output.append(day, table, ())
        for table, ident, values in played.patches:
            costs.outcome(table, ident, values)
        costs.add(delivery_finance.replace_planned_costs(state, due, played.actual_line_cents))
        state.carrier_payable.update(played.payable)
        if played.carried:
            state.carry(day, played.carried)
        started = time.perf_counter()
        retries = {
            item.line_id for items in self.world.stock_backorders.values() for item in items if item.exported_order
        }
        done = routes.dispatch(day, state, terms, self.today.delivery_orders, self.today.picked_movements, retries)
        self.today.pending_lines = done.pending_lines
        if self._warehouse_month is None or self._warehouse_month.coverage.month != day.replace(day=1):
            self._warehouse_month = warehouse.WarehouseLedger.start(day, terms.dc_codes, state.warehouse_cases)
        picks = warehouse.observe_picks(day, done, self.today.picked_movements, self._warehouse_month.coverage)
        self.today.warehouse_picks = picks
        self._warehouse_month.record_day(picks, done.rows.get("shipment", []), self.today.picked_movements)
        for table, rows in done.rows.items():
            self.output.append(day, table, rows)
        before_warehouse = state.warehouse_cases.copy()
        rates = self.config.delivery.warehouse_rates
        invoices = delivery_finance.warehouse_day(state, day, done.rows["shipment"], terms.dc_codes, rates)
        self._warehouse_month.record_invoices(day, before_warehouse, invoices, terms.dc_codes, rates)
        self.output.append(day, "dc_invoice", invoices)
        if done.route_day is not None and done.road_routes:
            state.road_routes[done.route_day] = done.road_routes
        costs.add(done.cost_totals)
        eligible = {
            shipment.shipment_id for route in due for shipment in route.shipments if shipment.original_day is None
        }
        in_full_on_time = sum(
            stop.otif and stop.shipment.shipment_id in eligible for route in played.played for stop in route.stops
        )
        self.report.delivery[day.isoformat()] = {
            "planned_day": done.route_day.isoformat() if done.route_day is not None else "",
            "shipments": len(done.rows["shipment"]),
            "routes": len(done.rows["route"]),
            "stops": len(done.rows["route_stop"]),
            "missing_coordinates": done.missing_coordinates,
            "unassigned": done.unassigned,
            "window_missed": done.missed_windows,
            "elapsed_us": round((time.perf_counter() - started) * 1_000_000),
            "eligible": len(eligible),
            "otif": in_full_on_time,
            "initial_shipments": done.initial_shipments,
            "initial_routed": done.initial_routed,
            "geocoded_shipments": done.geocoded_shipments,
            "geocoded_cases": done.geocoded_cases,
            "initial_routed_cases": done.initial_routed_cases,
            "events": dict(Counter(item["kind"] for item in played.rows["delivery_event"])),
            "resolutions": dict(Counter(item["resolution"] for item in played.rows["dispatch_case"])),
            "replans": sum(item["version"] > 1 for item in played.rows["route"]),
        }

    def _dispatcher(self, code: str, day: date) -> int:
        duty = self.world.duty("dispatcher_dc", code, day)
        if duty is None:
            raise ValueError(f"no dispatcher assigned to {code} on {day}")
        return duty.employee_id

    def finance(self, day: date) -> None:
        costs = self.delivery_costs
        if self.delivery_terms is None or costs is None or not self.output.writes(day):
            return
        today = self.today
        made, delivered = finance.invoice_day(
            self.world, self.config, day, today.billing, today.drops, today.pending_lines
        )
        today.delivered = delivered
        for header in made["invoice"]:
            finance.open_receivable(self.world, self.config, header)
        patches: list[finance.Patch] = []
        finance.pay_day(self.world, day, made, patches)
        finance.dun_day(self.world, day, made, patches)
        finance_returns.returns_day(self.world, self.config, day, delivered, today.pending_lines, self.sku_units, made)
        accrued_before = self.world.carrier_accruals.copy()
        invoice_start = len(made.get("ap_invoice", []))
        payables.ap_day(
            self.world,
            self.config,
            day,
            today.receipts,
            today.freight_cases,
            today.carrier_charges,
            self.sku_vats,
            made,
            patches,
        )
        self._observe_carrier_day(day, accrued_before, made.get("ap_invoice", [])[invoice_start:], financed=True)
        for table, rows in made.items():
            self.output.append(day, table, rows)
        for table, ident, values in patches:
            costs.outcome(table, ident, values)

    def _observe_carrier_day(
        self, day: date, accrued_before: dict[int, int], invoice_rows: Sequence[Row], *, financed: bool
    ) -> None:
        today = self.today
        month = self._carrier_month
        if month is None or month.month != day.replace(day=1):
            month = self._carrier_month = carrier.CarrierMonth.start(day, accrued_before)
        if today.carrier_delivery is not None:
            month.retain(day, today.carrier_delivery, today.carrier_route_charges, today.carrier_charges)
        today.carrier_membership = month.observe(
            day,
            accrued_before,
            today.carrier_charges if financed else {},
            invoice_rows,
            self.world.carrier_suppliers,
            pricing.halere(self.config.finance.vat_pct.served),
            financed=financed,
        )

    def _finish_carrier_day_if_needed(self, day: date) -> None:
        today = self._today
        if (
            today is not None
            and today.carrier_membership is None
            and self.delivery_terms is not None
            and self.delivery_costs is not None
            and self.output.writes(day)
        ):
            self._observe_carrier_day(day, self.world.carrier_accruals, (), financed=False)

    def shops(self, day: date) -> None:
        """Step 8: receive actual drops, serve till demand and queue the next day's replenishment."""
        if self.shop_terms is not None and self.output.writes(day):
            started = time.perf_counter()
            for table, rows in shops.step(
                self.world, self.shop_terms, day, self.today.delivered, self.today.billing
            ).items():
                self.output.append(day, table, rows)
            self.shop_seconds = max(self.shop_seconds, time.perf_counter() - started)

    def documents(self, day: date) -> None:
        """Step 8b for customer letters. DOC.2 supplies the finance and complaint facts."""

    def documents_month_end(self, day: date) -> None:
        """Month-end marketing documents. DOC.3 supplies the facts and their files."""

    def periods(self, day: date) -> None:
        self._finish_carrier_day_if_needed(day)
        ledger = self._warehouse_month
        if ledger is not None and day == month_end(ledger.coverage.month):
            self.today.warehouse_close = ledger.close(self.config.delivery.warehouse_rates)
            self._warehouse_month = None
        for _, hook in self.ends(day):
            hook(day)

    def checkpoint(self, day: date) -> None:
        self._finish_carrier_day_if_needed(day)
        if self._carrier_month is not None and day == month_end(day):
            self._carrier_month = None
        self.world.day = self.last_day_done = day
        self._today = None
        if day == self.config.history.first_day - timedelta(days=1):
            self.warm_up_end = Checkpoint.of(self.world)

    # ── the period ends ────────────────────────────────────────────────────────

    def ends(self, day: date) -> list[tuple[str, Callable[[date], object]]]:
        """The period-end hooks of `day`, in the order they run (module docstring)."""
        world, closing, output = self.world, self.closing, self.output
        out: list[tuple[str, Callable[[date], object]]] = []
        last_of_quarter = day == quarter_end(day)
        if last_of_quarter:
            out.append(("roll_lists", lambda d: quarter_end_hook.roll_lists(world, closing, d, output)))
        if day == month_end(day):
            out.append(("month_end", lambda d: month_end_hook.close(world, closing, d, output)))
            if self.config.documents.enabled and output.writes(day):
                out.append(("documents_month_end", self.documents_month_end))
        if last_of_quarter:
            out.append(("roll_budgets", lambda d: quarter_end_hook.roll_budgets(world, closing, d)))
        if (day.month, day.day) == (12, 31):
            out.append(("year_end", lambda d: year_end_hook.close(world, closing, d, output)))
        return out
