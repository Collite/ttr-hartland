"""The pricing engine (`01` §5, contracts §4, `05` §3 step 4): what an order line costs and why.

**The price lists** (`01` §5.1). The standard list is a quarterly version: each SKU sold in the quarter at the
catalogue's `base_price_case`, per piece ÷ `units_per_case`, with the factories' standard price (`cogs_case`) as its
purchase price, both × its line's price index (the quarter-end's drift, S1.4). A channel's list is a monthly
version: the standard × `world.yaml pricing.channel_factor[channel]`, or × the factor of Marketing's hero override for
that SKU in that channel. Both carry their validity; the `World` holds the versions in force (`World.standard_list`,
`World.channel_lists`), which S1.4's period ends roll: the month-end the channel lists, the quarter-end the standard
list with its price drift. A channel's list is made from the standard list of its month only. Every list is without
VAT but the web's, a shelf price incl. VAT (`01` §4.4), and its `channel_price` rows stay so; an order line is priced
without VAT on every channel (`price_order`).

**The discounts** (contracts §4). A line qualifies for `Term`s — a tier, an agreement, a promotion — and `apply` takes
them in the pricing order, each on the price the earlier ones left: a percentage off it, or an individual price down
to it. Each applied term is a `Discount`, a `sales_order_line_discount` row without its line id: `seq` is its place
in the order, `amount_case` what it took off a case. Money is counted in whole haléře, so the invariant holds exactly:
Σ `amount_case` × `cases` = the line's `discount_total`, rounded to the haléř half to even; the cases are the line's
`qty_cases`, to three decimals.

**The tiers** (`01` §5.2, ⚑NH-7): a small-retail customer's previous month sets its conditions for the month
(`condition`, S1.4's month-end): the volume tier its net revenue reached (`world.yaml pricing.tiers.volume`), the
cross-sell tier its product lines reached (`tiers.cross_sell`) with `cross_sell_both_brands_pct` more when it bought
both brands, up to `cross_sell_max_pct`. The bonus rides on a reached tier: two lines of two brands are no breadth.
`tiers` reads the month's `Condition` off the customer: a volume and a cross-sell term on every line, from the sales
budget, coded with the tier's code (the cross-sell tier's code with the bonus in its percentage).

**The agreements** (`01` §5.2–5.3, `04` S6 as amended 11-04). A customer asks for a discount on a line; `grant`
answers as the person who holds the customer that day — the rep of its area (small retail: an agreed discount) or its
KAM (the other channels: an individual price). Their `discount_discipline` decides (`s6.yaml`). Every granter grants
with the chance (elasticity ÷ high) ^ (`disciplined_choice_exponent` × (discipline − the range's floor)) (`chance`):
the least disciplined to whoever asks, each step of discipline sharper, so mostly to the customer-lines that answer a
discount. A disciplined one (at or above `disciplined_from`) sizes it at a share of the cap
(`disciplined_share_of_max`), a less disciplined one at a flat `undisciplined_discount_pct`, up to the cap. The cap
is the line's `max_agreed_discount_pct`, for a rep × the share its customer's phase allows
(`policies.lifecycle.concession_share`). An agreement runs to the quarter's end and reserves its expected cost — its
percentage of the customer-line's expected gross until then (`loop.demand`'s base at flat terms, lifted by the
discount itself through the line's elasticity) — from the granter's budget of the quarter; one the budget cannot
hold is refused. So is an ask of a customer not active on the day, on a line it does not buy (`Demand.carried`: S1.4
asks for the lines bought), or on a line that has one running. The draws are stream `pricing_agree`'s, by customer,
line and day: the first decides, the next sizes. On the order, `agreed` is the running agreed discount's term and
`individual` a line's percentage, never above the line's maximum.

**Individual prices** (`01` §5.3). A KAM's customer (big retail, gas KA, vending, HoReCa) buys a line at its
individual price: a running agreement for the SKU sets its price (a negotiated price, as agreed), else one for the
line sets the channel list less its percentage (at most the line's maximum). `individual`'s term takes the price the
earlier steps left down to it: the channel list less the individual price, from the sales budget (the trade-spend
line "Sales promotions"). Small retail never has one.

**Promotions** (`01` §5.4, ⚑NH-8). The `World`'s promotions running on the day whose eligibility the order's point
admits — every scope kind it names holds: channel, chain, region, store class, the customer's phase — and that touch
one of its lines are the order's candidates. Exclusions (`not_with`) act on the order: taken in the order they were
issued (`valid_from`, then the code), a candidate that excludes, or is excluded by, one already taken is dropped from
the whole order, so the earlier-issued one stays (the calendar's pairs are of two lines, e.g. Gold's and Classic's TV
price-offs: an order gets one). A promotion touches the order only when it gives it something — a 1 + 1 needs n + m
units of its line — so one that gives nothing excludes nothing. Then each mechanic, from Marketing's budget:
- `price_off`: the promotion's line (or its target SKU) gets `discount_pct` off (kind promotion);
- `conditional_price_off`: when the order holds `condition_qty` cases of the condition SKU, the reward SKU gets
  `discount_pct` off;
- `free_goods_same` (n + m): of each line's units in its grain, m of every n + m are free — the demand counted the
  cases that move (S1.2) — split off as a free line of the same SKU;
- `free_goods_other`: every `condition_qty` cases of the condition SKU bring `reward_qty` cases of the reward SKU
  free, a line of their own.
A free line carries the channel list and one row of 100 % (kind free_goods), so revenue and trade spend stay honest.
A mandatory promotion's code is flagged on the lines it touches, for the rep prompts (S2.2).

**The order** (`price_order`, contracts §4, `05` §3 step 4): each line at its channel's list in force on the day
(`World.channel_lists`; one of another month is refused — the month-end rolls it), without VAT (a web line at its
list ÷ (1 + the SKU's VAT rate), to the haléř, so S4.1 adds VAT one way on every channel), then in the pricing
order: the volume tier → the cross-sell tier → the agreed discount → the individual price → the promotions, each on
the price the one before left (`apply`); a free line has its 100 % alone. The `Priced` line holds
`sales_order_line`'s pricing columns — `discount_total_case` the Σ of its rows' `amount_case`, `discount_total` that
× its cases, the invoice price the list less the former — and its discount list.

**The credit check** (A-14, `world.yaml finance.hold`): an order is `held` when its customer has an open invoice more
than `overdue_days_over` days past due (`overdue`, checked first), or when its open invoices and the order's value
would pass the credit limit of its terms (`policies.credit_limit`: a station shop has special retail's; `credit_limit`
while `exposure_over_limit`); else `released`. It reads the `World`'s open invoices, which G4 S4.1 keeps — until
then there are none and every order is released; A-14's customer crosses its limit when its invoices go unpaid
(G4's payment behaviour).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from hartland_sim.config import StoriesConfig, Tiers, WorldConfig
from hartland_sim.dates import month_end, quarter_end, quarter_start
from hartland_sim.ids import row_id
from hartland_sim.io.reference import Row
from hartland_sim.loop.demand import BasketReady, Spot, elasticity
from hartland_sim.rng import rng
from hartland_sim.setup.customers import credit_limit
from hartland_sim.setup.portfolio import Sku
from hartland_sim.setup.rows import row
from hartland_sim.world import Agreement, Condition, Customer, Price, PriceList, Promotion, World

STANDARD_CODE = "SC-{year}-Q{quarter}"  # `standard_price_list.code`: SC = standardní ceník


def _sold(sku: Sku, first: date, last: date) -> bool:
    return sku.launched_on <= last and sku.last_day >= first


def standard_list(skus: Sequence[Sku], day: date, index: Mapping[str, float] | None = None) -> PriceList:
    """The standard list of the quarter holding `day`: each SKU sold in the quarter at its base price and its standard
    purchase price, each × its line's price `index` (1.0 without one: the catalogue's prices), to the haléř; per piece
    the case price ÷ its units."""
    first, last = quarter_start(day), quarter_end(day)
    prices = {}
    for sku in skus:
        if _sold(sku, first, last):
            factor = index[sku.line] if index is not None else 1.0
            case = round(sku.base_price_case * factor, 2)
            prices[sku.sku_id] = Price(case, round(case / sku.units_per_case, 2), round(sku.cogs_case * factor, 2))
    code = STANDARD_CODE.format(year=first.year, quarter=(first.month - 1) // 3 + 1)
    return PriceList(None, code, first, last, 1.0, prices)


def channel_list(standard: PriceList, skus: Sequence[Sku], world: WorldConfig, channel: str, day: date) -> PriceList:
    """`channel`'s list of the month holding `day`: the standard's SKUs sold in the month × the channel's factor, a
    hero override's factor for its SKU. `ValueError` when `standard` is not the list of `day`'s quarter (a SKU
    launched since would be missing)."""
    if not standard.valid_from <= day <= standard.valid_to:
        raise ValueError(
            f"the standard list {standard.code} runs {standard.valid_from}–{standard.valid_to}, not {day}: "
            "roll the standard list first"
        )
    first, last = day.replace(day=1), month_end(day)
    factor = {str(name): value for name, value in world.pricing.channel_factor.items()}[channel]
    heroes = {hero.sku: hero.factor for hero in world.pricing.hero_overrides if hero.channel == channel}
    prices = {}
    for sku in skus:
        standard_price = standard.prices.get(sku.sku_id)
        if standard_price is None or not _sold(sku, first, last):
            continue
        own = heroes.get(sku.code, factor)
        case = round(standard_price.case * own, 2)
        prices[sku.sku_id] = Price(case, round(case / sku.units_per_case, 2), is_override=sku.code in heroes)
    return PriceList(channel, None, first, last, factor, prices)


def standard_rows(standard: PriceList, issuer: int) -> tuple[Row, list[Row]]:
    """The `standard_price_list` row of `standard` and its `standard_price` rows; `issuer` is Marketing's director."""
    list_id = row_id("standard_price_list", code=standard.code)
    head = row(
        "standard_price_list",
        standard_price_list_id=list_id,
        code=standard.code,
        valid_from=standard.valid_from,
        valid_to=standard.valid_to,
        issued_by_employee_id=issuer,
        document_id=None,
    )
    items = [
        row(
            "standard_price",
            standard_price_list_id=list_id,
            sku_id=sku_id,
            price_case=price.case,
            price_piece=price.piece,
            purchase_price_case=price.purchase_case,
        )
        for sku_id, price in standard.prices.items()
    ]
    return head, items


def channel_rows(channel_list_: PriceList) -> tuple[Row, list[Row]]:
    """The `channel_price_list` row of a channel's list and its `channel_price` rows."""
    list_id = row_id("channel_price_list", channel=channel_list_.channel, valid_from=channel_list_.valid_from)
    head = row(
        "channel_price_list",
        channel_price_list_id=list_id,
        channel=channel_list_.channel,
        valid_from=channel_list_.valid_from,
        valid_to=channel_list_.valid_to,
        factor=channel_list_.factor,
        document_id=None,
    )
    items = [
        row(
            "channel_price",
            channel_price_list_id=list_id,
            sku_id=sku_id,
            price_case=price.case,
            price_piece=price.piece,
            is_override=price.is_override,
        )
        for sku_id, price in channel_list_.prices.items()
    ]
    return head, items


# ── the discounts (T2–T6) ────────────────────────────────────────────────────

SALES, MARKETING = "sales", "marketing"  # `budget`: whose budget bears a discount
TIERED = ("small_retail",)  # the channel whose customers have monthly conditions (`customer_condition`)


@dataclass(frozen=True)
class Term:
    """A discount a line qualifies for, before its amount: `pct` off the price it meets, or the individual
    `price_case` it sets."""

    kind: str  # volume · cross_sell · agreed · individual · promotion · free_goods
    code: str
    budget: str
    pct: float | None = None
    price_case: float | None = None
    promotion_id: int | None = None
    price_agreement_id: int | None = None


@dataclass(frozen=True)
class Discount:
    """An applied term: a `sales_order_line_discount` row without its line id (`discount_row`)."""

    seq: int
    kind: str
    code: str
    promotion_id: int | None
    price_agreement_id: int | None
    pct: float | None
    amount_case: float
    amount_line: float
    budget: str


def halere(czk: float) -> int:
    return round(czk * 100)


def milli(cases: float) -> int:
    """`cases` in thousandths, as `qty_cases` (numeric(12,3)) holds them."""
    return round(cases * 1000)


def times(amount: int, cases: int) -> int:
    """`amount` haléře a case × `cases` thousandths, to the haléř, half to even."""
    whole, rest = divmod(amount * cases, 1000)
    return whole + (rest > 500 or (rest == 500 and whole % 2 == 1))


def apply(list_price_case: float, cases: float, terms: Sequence[Term]) -> tuple[Discount, ...]:
    """`terms` in order, each on the price the earlier ones left (module docstring). A term that takes nothing (an
    individual price at or above the price already reached) is no row."""
    price = halere(list_price_case)
    count = milli(cases)
    out: list[Discount] = []
    for term in terms:
        if term.price_case is not None:
            amount = max(0, price - halere(term.price_case))
        elif term.pct is not None:
            amount = round(price * term.pct / 100)
        else:
            raise ValueError(f"{term.code}: a term needs a pct or a price")
        if amount <= 0:
            continue
        price -= amount
        out.append(
            Discount(
                len(out) + 1,
                term.kind,
                term.code,
                term.promotion_id,
                term.price_agreement_id,
                term.pct,
                amount / 100,
                times(amount, count) / 100,
                term.budget,
            )
        )
    return tuple(out)


def condition(tiers: Tiers, month: date, net_revenue: float, lines_bought: int, both_brands: bool) -> Condition:
    """A small-retail customer's conditions for `month` from its previous month (module docstring)."""
    volume = [tier for tier in tiers.volume if net_revenue >= tier.min_net_revenue]
    cross = [tier for tier in tiers.cross_sell if lines_bought >= tier.min_lines]
    top_volume = max(volume, key=lambda tier: tier.min_net_revenue) if volume else None
    top_cross = max(cross, key=lambda tier: tier.min_lines) if cross else None
    cross_pct = 0.0
    if top_cross is not None:
        bonus = tiers.cross_sell_both_brands_pct if both_brands else 0.0
        cross_pct = min(top_cross.pct + bonus, tiers.cross_sell_max_pct)
    return Condition(
        month,
        top_volume.code if top_volume else None,
        top_volume.pct if top_volume else 0.0,
        top_cross.code if top_cross else None,
        cross_pct,
        net_revenue,
        lines_bought,
        both_brands,
    )


def condition_row(customer_id: int, held: Condition) -> Row:
    """The `customer_condition` row of a customer's month."""
    return row(
        "customer_condition",
        customer_id=customer_id,
        month=held.month,
        prev_month_net_revenue=held.net_revenue,
        volume_tier=held.volume_tier,
        volume_pct=held.volume_pct,
        prev_month_lines_bought=held.lines_bought,
        both_brands=held.both_brands,
        cross_sell_tier=held.cross_sell_tier,
        cross_sell_pct=held.cross_sell_pct,
    )


def tiers(customer: Customer, month: date) -> tuple[Term, ...]:
    """The tier terms of `customer`'s lines in `month` (its first day): its `Condition` of that month, none without
    one (a customer gained this month) or outside small retail."""
    held = customer.condition
    if customer.channel not in TIERED or held is None or held.month != month:
        return ()
    out = []
    if held.volume_tier and held.volume_pct > 0:
        out.append(Term("volume", held.volume_tier, SALES, pct=held.volume_pct))
    if held.cross_sell_tier and held.cross_sell_pct > 0:
        out.append(Term("cross_sell", held.cross_sell_tier, SALES, pct=held.cross_sell_pct))
    return tuple(out)


def discount_row(line_id: int, discount: Discount) -> Row:
    """The `sales_order_line_discount` row of `discount` on the line `line_id`."""
    return row(
        "sales_order_line_discount",
        sales_order_line_id=line_id,
        seq=discount.seq,
        kind=discount.kind,
        code=discount.code,
        promotion_id=discount.promotion_id,
        price_agreement_id=discount.price_agreement_id,
        pct=discount.pct,
        amount_case=discount.amount_case,
        amount_line=discount.amount_line,
        budget=discount.budget,
    )


# ── the agreements (T3, T4) ──────────────────────────────────────────────────

AGREEMENT_CODE = "AG-{year}-{n:05d}"  # `price_agreement.code`, numbered within the year
KAM_CHANNELS = ("big_retail", "gas_ka", "vending", "horeca")  # a KAM's customers: individual prices (`01` §5.3)
INCL_VAT = ("web",)  # the channels whose list is a shelf price incl. VAT (`01` §4.4)
Array = np.ndarray[Any, Any]


@dataclass(frozen=True)
class Rules:
    """What pricing reads beside the `World`, for a run (never pickled): `world.yaml`, S6's grant behaviour, each
    customer × line's hidden elasticity (`demand.elasticity`), and the indices of the customers, lines, points and
    SKUs — which a run never adds to. The points' attributes are read off the `World`'s demand, never kept here."""

    world: WorldConfig
    s6: Mapping[str, Any]
    elasticity: Array  # (C, L)
    customers: Mapping[int, int]  # customer_id → its row of `elasticity`
    lines: Mapping[str, int]  # line code → its column
    points: Mapping[int, int]  # delivery_point_id → its index in the demand's points
    sku_line: Mapping[int, str]  # sku_id → its line's code
    sku_ids: Mapping[str, int]  # catalogue sku_code → sku_id
    columns: Mapping[int, int]  # sku_id → its column in the catalogue's order
    units: Mapping[int, int]  # sku_id → units per case
    vat: Mapping[int, float]  # sku_id → its VAT rate, %

    @classmethod
    def of(cls, world: World, config: WorldConfig, stories: StoriesConfig) -> Rules:
        demand = world.demand
        if demand is None:
            raise ValueError("the World has no demand state (setup makes it)")
        goods = demand.catalogue
        sku_ids = [int(sku) for sku in goods.sku_ids]
        return cls(
            config,
            stories.story("S6").parameters,
            elasticity(demand, stories),
            {int(customer): c for c, customer in enumerate(demand.customer_ids)},
            {line.code: i for i, line in enumerate(demand.lines)},
            {int(point): p for p, point in enumerate(demand.point_ids)},
            {sku: demand.lines[int(line)].code for sku, line in zip(sku_ids, goods.line, strict=True)},
            dict(zip(goods.sku_codes, sku_ids, strict=True)),
            {sku: s for s, sku in enumerate(sku_ids)},
            {sku: int(units) for sku, units in zip(sku_ids, goods.units, strict=True)},
            {sku: float(rate) for sku, rate in zip(sku_ids, goods.vat, strict=True)},
        )

    def max_pct(self, line: str) -> float:
        return float(self.world.pricing.max_agreed_discount_pct[line])


@dataclass(frozen=True)
class Refusal:
    """An ask not granted, and why: no rep or KAM holds the customer that day (`no_granter`), it is not active that
    day (`inactive`), it does not buy the line (`not_bought`), the line has an agreement running (`held`), its phase
    allows no concession (`phase`), the granter chose not to (`declined`), the quarter has no budget (`no_budget`) or
    too little left (`budget`)."""

    customer_id: int
    line: str
    day: date
    reason: str
    employee_id: int | None = None


def granter(world: World, customer: Customer, day: date) -> int | None:
    """Who answers `customer`'s ask on `day`: its area's rep (small retail) or its KAM; None without one."""
    duty = None
    if customer.channel in TIERED and customer.area:
        duty = world.duty("rep_area", customer.area, day)
    elif customer.channel in KAM_CHANNELS:
        duty = world.duty("kam_customer", customer.code, day)
    return duty.employee_id if duty else None


def expected_gross(world: World, rules: Rules, customer_id: int, line: str, first: date, last: date) -> float:
    """The customer-line's expected gross from `first` to `last` at flat terms, on `first`'s listings and prices at the
    line's current price index (`World.price_index`: the list its orders are priced at, as the quarter's budget is):
    what its points order (`loop.demand.expected_gross`'s rule), so 0 on a line it does not buy."""
    demand = world.demand
    assert demand is not None
    c, i = rules.customers[customer_id], rules.lines[line]
    points = slice(int(demand.customer_start[c]), int(demand.customer_start[c + 1]))
    _, listed, price_line = demand.catalogue.shares(first, len(demand.lines))
    groups = demand.point_group[points]
    daily = (demand.base[points, i] * (listed * price_line)[groups, i]).sum() * demand.carried[c, i]
    return float(daily) * ((last - first).days + 1) * world.price_index.get(line, 1.0)


def chance(elasticity: float, discipline: float, s6: Mapping[str, Any]) -> float:
    """The chance a granter of `discipline` grants an ask on a customer-line of `elasticity` (module docstring): 1 at
    the discipline range's floor and on a high elasticity, a low one's falling with each step of discipline."""
    exponent = s6["disciplined_choice_exponent"] * (discipline - s6["discipline_range"][0])
    return float((elasticity / s6["elasticity"]["high"]) ** exponent)


def grant(world: World, rules: Rules, customer_id: int, line: str, day: date) -> Agreement | Refusal:
    """`customer_id`'s ask for a discount on `line` on `day` (module docstring): the agreement, added to the `World`
    with its budget reserved, or the refusal."""
    customer = world.customers[customer_id]
    employee = granter(world, customer, day)
    if employee is None:
        return Refusal(customer_id, line, day, "no_granter")
    if not customer.active_on(day):
        return Refusal(customer_id, line, day, "inactive", employee)
    demand = world.demand
    assert demand is not None
    c, i = rules.customers[customer_id], rules.lines[line]
    if not demand.carried[c, i]:
        return Refusal(customer_id, line, day, "not_bought", employee)
    if world.agreements_on(customer_id, line, day):
        return Refusal(customer_id, line, day, "held", employee)
    retail = customer.channel in TIERED
    cap = rules.max_pct(line)
    if retail:
        shares = {str(phase): share for phase, share in rules.world.policies.lifecycle.concession_share.items()}
        cap *= shares.get(customer.phase_on(day), 0.0)  # a lost customer: none
    if cap <= 0:
        return Refusal(customer_id, line, day, "phase", employee)
    s6 = rules.s6
    discipline = world.actors[employee].skills.discount_discipline
    draw = rng("pricing_agree", "grant", customer_id, line, day)
    if draw.random() >= chance(rules.elasticity[c, i], discipline, s6):
        return Refusal(customer_id, line, day, "declined", employee)
    if discipline >= s6["disciplined_from"]:
        pct = round(cap * draw.uniform(*s6["disciplined_share_of_max"]), 1)
    else:
        pct = min(round(draw.uniform(*s6["undisciplined_discount_pct"]), 1), cap)
    last = quarter_end(day)
    budget = world.budgets.get((employee, quarter_start(day)))
    if budget is None:
        return Refusal(customer_id, line, day, "no_budget", employee)
    lift = 1 + rules.elasticity[c, i] * pct / 100  # the discount's own lift (S6), as `loop.demand` applies it
    charge = round(pct / 100 * expected_gross(world, rules, customer_id, line, day, last) * lift, 2)
    if charge > budget.budget_amount - budget.used_amount - budget.reserved:
        return Refusal(customer_id, line, day, "budget", employee)
    budget.reserved = round(budget.reserved + charge, 2)
    prefix = f"AG-{day.year}"
    world.counters[prefix] = number = world.counters.get(prefix, 0) + 1
    code = AGREEMENT_CODE.format(year=day.year, n=number)
    kind = "agreed_discount" if retail else "individual_price"
    agreement = Agreement(customer_id, line, pct, day, last, code, kind, employee, budget_charge=charge)
    world.add_agreement(row_id("price_agreement", code=code), agreement)
    return agreement


def agreed(world: World, rules: Rules, customer: Customer, line: str, day: date) -> Term | None:
    """The agreed-discount term of `customer`'s `line` on `day`: its running agreement's, at most the line's maximum."""
    if customer.channel not in TIERED:
        return None
    for agreement_id, agreement in world.agreements_on(customer.customer_id, line, day):
        if agreement.kind == "agreed_discount":
            pct = min(agreement.discount_pct, rules.max_pct(line))
            return Term("agreed", agreement.code, SALES, pct=pct, price_agreement_id=agreement_id)
    return None


def individual(
    world: World, rules: Rules, customer: Customer, sku_id: int, line: str, list_price_case: float, day: date
) -> Term | None:
    """The individual-price term of `customer`'s SKU on `day` (module docstring); None outside a KAM's channels or
    without a running individual price. A line's percentage is at most the line's maximum, as `agreed`'s."""
    if customer.channel not in KAM_CHANNELS:
        return None
    running = [
        (agreement_id, agreement)
        for agreement_id, agreement in world.agreements_on(customer.customer_id, line, day)
        if agreement.kind == "individual_price" and agreement.sku_id in (sku_id, None)
    ]
    if not running:
        return None
    agreement_id, agreement = min(running, key=lambda found: found[1].sku_id is None)  # the SKU's own first
    price = agreement.price_case
    if price is None:
        pct = min(agreement.discount_pct, rules.max_pct(line))
        price = round(list_price_case * (1 - pct / 100), 2)
    return Term("individual", agreement.code, SALES, price_case=price, price_agreement_id=agreement_id)


def agreement_row(agreement_id: int, agreement: Agreement) -> Row:
    """The `price_agreement` row of an agreement."""
    if agreement.employee_id is None:
        raise ValueError(f"{agreement.code}: an agreement names who agreed it")
    return row(
        "price_agreement",
        price_agreement_id=agreement_id,
        code=agreement.code,
        customer_id=agreement.customer_id,
        sku_id=agreement.sku_id,
        product_line_id=row_id("product_line", code=agreement.line),
        kind=agreement.kind,
        discount_pct=agreement.discount_pct,
        price_case=agreement.price_case,
        valid_from=agreement.valid_from,
        valid_to=agreement.valid_to,
        agreed_by_employee_id=agreement.employee_id,
        budget_charge=agreement.budget_charge,
    )


# ── promotions (T5) ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Draft:
    """An order line before its price: the SKU and its quantity (cases and pieces), whether it is free goods, its
    promotions' terms, and the mandatory promotions it carries."""

    sku_id: int
    cases: float
    pieces: float
    is_free_goods: bool = False
    promotions: tuple[Term, ...] = ()
    mandatory: tuple[str, ...] = ()


def admits(promotion: Promotion, spot: Spot, customer: Customer, day: date) -> bool:
    """Whether `promotion` runs on `day` and its eligibility admits the order of `customer` at `spot`: the scope
    rules of `loop.demand.eligible`, which lifts the points this admits, read per order (a test ties the two)."""
    if not promotion.valid_from <= day <= promotion.valid_to:
        return False
    for kind, values in promotion.eligibility:
        if kind == "channel":
            held: str | None = customer.channel
        elif kind == "chain":
            held = spot.chain
        elif kind == "region":
            held = spot.region
        elif kind == "store_class":
            held = spot.store.store_class if spot.store else None
        elif kind == "phase":
            held = customer.phase_on(day)
        else:
            raise ValueError(f"{promotion.code}: no scope kind {kind!r}")
        if held not in values:
            return False
    return True


def _targets(promotion: Promotion, rules: Rules, sku_id: int) -> bool:
    """Whether a price-off or a 1 + 1 touches `sku_id`: its target SKU, or any SKU of its line."""
    if promotion.target_sku is not None:
        return rules.sku_ids.get(promotion.target_sku) == sku_id
    return rules.sku_line[sku_id] == promotion.line


def _given(promotion: Promotion, whole: int) -> int:
    """Of `whole` units in a line's grain, how many a 1 + 1 (n + m) gives free: m of every n + m."""
    n, m = int(promotion.condition_qty or 1), int(promotion.reward_qty or 1)
    return whole // (n + m) * m


def _whole(cases: float, pieces: float, pieces_grain: bool) -> int:
    """A line's units in its point's grain: its pieces, or its cases."""
    return round(pieces if pieces_grain else cases)


def _touches(promotion: Promotion, rules: Rules, cases: Mapping[int, float], whole: Mapping[int, int]) -> bool:
    """Whether `promotion` gives anything to an order of `cases` by SKU; `whole` is each SKU's units in the point's
    grain (a 1 + 1 frees nothing below n + m)."""
    if promotion.mechanic == "price_off":
        return any(_targets(promotion, rules, sku) for sku in cases)
    if promotion.mechanic == "free_goods_same":
        return any(_targets(promotion, rules, sku) and _given(promotion, held) > 0 for sku, held in whole.items())
    condition = rules.sku_ids.get(promotion.condition_sku or "")
    if cases.get(condition or 0, 0.0) < (promotion.condition_qty or 0):
        return False
    if promotion.mechanic == "conditional_price_off":
        return rules.sku_ids.get(promotion.reward_sku or "") in cases
    return True  # free_goods_other


def taken(candidates: Sequence[tuple[int, Promotion]]) -> list[tuple[int, Promotion]]:
    """The candidates an order keeps: in the order issued, each one that neither excludes nor is excluded by one
    already kept."""
    kept: list[tuple[int, Promotion]] = []
    for promotion_id, promotion in sorted(candidates, key=lambda found: (found[1].valid_from, found[1].code)):
        if not any(promotion.code in other.excludes or other.code in promotion.excludes for _, other in kept):
            kept.append((promotion_id, promotion))
    return kept


def running(world: World, day: date) -> list[tuple[int, Promotion]]:
    """The `World`'s promotions running on `day`, in its order: what `promotions` looks through for an order."""
    return [
        (pid, promotion)
        for pid, promotion in world.promotions.items()
        if promotion.valid_from <= day <= promotion.valid_to
    ]


def promotions(
    world: World,
    rules: Rules,
    customer: Customer,
    delivery_point_id: int,
    day: date,
    lines: Sequence[tuple[int, float, float]],
    today: Sequence[tuple[int, Promotion]] | None = None,
) -> list[Draft]:
    """The order's lines — (sku_id, cases, pieces) — with the day's promotions applied (module docstring): each line
    with its promotion terms (less the free part of a 1 + 1), then the free lines the promotions add. `today` is
    `running(world, day)`, when the caller has it for the day's orders."""
    demand = world.demand
    if demand is None:
        raise ValueError("the World has no demand state (setup makes it)")
    point = rules.points[delivery_point_id]
    spot, pieces_grain = demand.spots[point], bool(demand.pieces[point])
    cases = {sku: count for sku, count, _ in lines}
    whole = {sku: _whole(count, each, pieces_grain) for sku, count, each in lines}
    candidates = [
        (promotion_id, promotion)
        for promotion_id, promotion in (running(world, day) if today is None else today)
        if admits(promotion, spot, customer, day) and _touches(promotion, rules, cases, whole)
    ]
    drafts = [Draft(sku, count, each) for sku, count, each in lines]
    free: list[Draft] = []
    for promotion_id, promotion in taken(candidates):
        mandatory = (promotion.code,) if promotion.mandatory else ()
        if promotion.mechanic == "free_goods_other":
            reward = rules.sku_ids[promotion.reward_sku or ""]
            given = cases[rules.sku_ids[promotion.condition_sku or ""]] // (promotion.condition_qty or 1)
            count = given * (promotion.reward_qty or 0)
            if count > 0:
                gift = Term("free_goods", promotion.code, MARKETING, pct=100.0, promotion_id=promotion_id)
                free.append(Draft(reward, count, count * rules.units[reward], True, (gift,), mandatory))
            continue
        for n, draft in enumerate(drafts):
            if promotion.mechanic == "conditional_price_off":
                hit = draft.sku_id == rules.sku_ids.get(promotion.reward_sku or "")
            else:
                hit = _targets(promotion, rules, draft.sku_id)
            if not hit:
                continue
            if promotion.mechanic == "free_goods_same":
                drafts[n], gift_line = _split(draft, promotion, promotion_id, pieces_grain, rules.units[draft.sku_id])
                if gift_line is not None:
                    free.append(gift_line)
                continue
            off = Term("promotion", promotion.code, MARKETING, pct=promotion.discount_pct, promotion_id=promotion_id)
            drafts[n] = Draft(
                draft.sku_id, draft.cases, draft.pieces, False, (*draft.promotions, off), (*draft.mandatory, *mandatory)
            )
    return [*drafts, *free]


def _split(
    draft: Draft, promotion: Promotion, promotion_id: int, pieces_grain: bool, units: int
) -> tuple[Draft, Draft | None]:
    """A 1 + 1 (n + m) on `draft`: of every n + m units of its grain, m free, as a free line of the same SKU."""
    whole = _whole(draft.cases, draft.pieces, pieces_grain)
    given = _given(promotion, whole)
    mandatory = (promotion.code,) if promotion.mandatory else ()
    flagged = (*draft.mandatory, *mandatory)
    if given == 0:
        return Draft(draft.sku_id, draft.cases, draft.pieces, False, draft.promotions, flagged), None
    paid = whole - given
    if pieces_grain:
        kept = Draft(draft.sku_id, paid / units, float(paid), False, draft.promotions, flagged)
        gift_cases, gift_pieces = given / units, float(given)
    else:
        kept = Draft(draft.sku_id, float(paid), float(paid * units), False, draft.promotions, flagged)
        gift_cases, gift_pieces = float(given), float(given * units)
    gift = Term("free_goods", promotion.code, MARKETING, pct=100.0, promotion_id=promotion_id)
    return kept, Draft(draft.sku_id, gift_cases, gift_pieces, True, (gift,), mandatory)


# ── the order (T6) ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Priced:
    """A priced order line: `sales_order_line`'s quantity and pricing columns, its discount list, the mandatory
    promotions it carries."""

    sku_id: int
    cases: float  # qty_cases, to three decimals
    pieces: float
    list_price_case: float
    discount_total_case: float
    discount_total: float
    invoice_price_case: float
    is_free_goods: bool
    discounts: tuple[Discount, ...]
    mandatory: tuple[str, ...] = ()


def price_line(list_price_case: float, draft: Draft, terms: Sequence[Term]) -> Priced:
    """`draft` at `list_price_case`: `terms` (the tiers, the agreed discount, the individual price) then its
    promotions, each on the price the one before left; a free line its free-goods term alone."""
    cases = milli(draft.cases) / 1000
    applied = draft.promotions if draft.is_free_goods else (*terms, *draft.promotions)
    discounts = apply(list_price_case, cases, applied)
    per_case = sum(halere(discount.amount_case) for discount in discounts)
    return Priced(
        draft.sku_id,
        cases,
        draft.pieces,
        list_price_case,
        per_case / 100,
        times(per_case, milli(cases)) / 100,
        (halere(list_price_case) - per_case) / 100,
        draft.is_free_goods,
        discounts,
        draft.mandatory,
    )


def list_in_force(world: World, channel: str, day: date) -> PriceList:
    """`channel`'s list in force on `day`; `ValueError` when the `World` holds another month's (not rolled)."""
    found = world.channel_lists.get(channel)
    if found is None or not found.valid_from <= day <= found.valid_to:
        held = f"{found.valid_from}–{found.valid_to}" if found else "none"
        raise ValueError(f"the {channel} list in force on {day} is not in the World (it holds {held}): roll it")
    return found


def price_order(
    world: World, rules: Rules, basket: BasketReady, today: Sequence[tuple[int, Promotion]] | None = None
) -> list[Priced]:
    """`basket`'s lines priced (module docstring): its own lines, then the free lines its promotions add. `today` is
    `running(world, basket.day)`, when the caller has it."""
    customer = world.customers[basket.customer_id]
    day = basket.day
    prices = list_in_force(world, basket.channel, day).prices
    drafts = promotions(world, rules, customer, basket.delivery_point_id, day, basket.lines, today)
    tiered = tiers(customer, day.replace(day=1))
    out = []
    for draft in drafts:
        price = prices.get(draft.sku_id)
        if price is None:
            raise ValueError(f"SKU {draft.sku_id} is not on the {basket.channel} list of {day}")
        listed = price.case
        if basket.channel in INCL_VAT:
            listed = round(listed / (1 + rules.vat[draft.sku_id] / 100), 2)
        terms: list[Term] = []
        if not draft.is_free_goods:
            line = rules.sku_line[draft.sku_id]
            terms = [*tiered]
            for found in (
                agreed(world, rules, customer, line, day),
                individual(world, rules, customer, draft.sku_id, line, listed, day),
            ):
                if found is not None:
                    terms.append(found)
        out.append(price_line(listed, draft, terms))
    return out


# ── the credit check (T7) ────────────────────────────────────────────────────


def order_value(priced: Sequence[Priced]) -> float:
    """What an order adds to its customer's exposure: Σ invoice price × cases, without VAT."""
    return sum(times(halere(line.invoice_price_case), milli(line.cases)) for line in priced) / 100


def credit_check(
    world: World, config: WorldConfig, customer: Customer, day: date, value: float
) -> tuple[str, str | None]:
    """An order's (status, hold_reason) on `day` (module docstring); `value` is `order_value`'s."""
    hold = config.finance.hold
    owed = world.customer_invoices(customer.customer_id)
    if any(invoice.open_amount > 0 and (day - invoice.due_on).days > hold.overdue_days_over for invoice in owed):
        return "held", "overdue"
    limit = credit_limit(customer, config)
    uninvoiced = sum(world.open_orders.get(customer.customer_id, {}).values()) + world.collective_exposure.get(
        customer.customer_id, 0
    )
    exposure = sum(max(halere(invoice.open_amount), 0) for invoice in owed) + uninvoiced + halere(value)
    if hold.exposure_over_limit and limit is not None and exposure > halere(limit):
        return "held", "credit_limit"
    return "released", None
