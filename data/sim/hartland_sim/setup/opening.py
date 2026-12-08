"""Setup step 7 (`05` §2): the opening balances, and writing the opening to a run folder.

**Stock.** Each SKU on sale on the warm-up's first day opens at both DCs at its policy's midpoint, `(min + max) / 2`
days of cover at the opening rate, rounded up to whole cases, and nothing is reserved or in transit; there are no open
orders, shipments or invoices. `days_cover` is the measure, `on_hand ÷ rate`, not the target. A day of cover needs a
rate, and the demand model is S1.2's: the opening rate is the opening plan's — the same
`pricing.budgets.opening_quarter_gross` the opening discount budgets read — for every customer active on that day,
its quarter's gross spread over its delivery points' DCs, then over the SKUs its channel lists (by importance + 1),
in cases at the SKU's list price for the channel. The channel is the one `channel_listing` keys: a station shop
reads small retail's listing, as its rows do, until the listing has a sub-channel. The opening plan covers the
channels that hold a budget, a rep's or a KAM's: the web consumers and the own shops add nothing to the opening rate.
The warm-up year's reorder runs (G3) bring the stock to the plan's own rate, theirs included, before the first written
day. The opening `stock_day` rows are dated the day before the warm-up.

**The state tables** (`STATE_TABLES`, ⚑R201-A): `employee`, `assignment`, `customer`, `lifecycle_phase`,
`discount_budget`, `tourplan` (G2 S2.1), `pos_asset` and `pos_loan` (G2 S2.3), `pos_pilot_assignment` and
`pos_placement_decision` (G2 S2.6, empty outside a pilot-mode build) hold state the loop changes — a churned
customer's `until`, a closed phase episode or duty, a budget's `used_amount`, a re-cut tourplan's `valid_to`, an asset
written off, a display returned, a pilot placement cancelled on its effective day (NH-D22). They are rendered from
the `World` when a build ends (`state_rows`), never appended, and a prolong renders them from the checkpoint alone.
The opening is a build of zero days: setup makes no rows for them.

**Writing** (`write`): setup's other tables and the state tables, through the CSV writer in `load_order`,
`_sim_meta` (the inputs' hashes, the day before the warm-up as `last_day_done`) and the opening checkpoint. A run
folder is written once. The inputs are the committed files a build reads (`inputs`): `world.yaml`, the inventory, the
stories and the reference files git tracks, each named by its path in the repo, so an untracked `.DS_Store` never
changes a `build_id`. `build_id` hashes them, the seed, the package version and the generator's revision
(`hartland_sim.REVISION`, bumped by a change to what a build writes), so `prolong` extends only a run of the same.

**A run's files** (`RENDERED`, `OWN`): the tables a build's end renders whole — the state tables and the promotions,
their status of the last day — and the run's own files, `_sim_meta` and `_sim_checkpoint`. A prolong appends to every
other file (`loop.build`), and the determinism battery's closed documents leave both out (`checks.determinism`).
"""

from __future__ import annotations

import hashlib
import math
import subprocess
from collections import defaultdict
from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path

import hartland_sim
from hartland_sim.config import DATA_DIR, INVENTORY_FILE, STORIES_DIR, WORLD_FILE, StoriesConfig, WorldConfig
from hartland_sim.dates import quarter_end
from hartland_sim.ids import row_id
from hartland_sim.io.csv_writer import CsvWriter
from hartland_sim.io.reference import REFERENCE_DIR
from hartland_sim.loop import pilot
from hartland_sim.loop.field import tourplan_row
from hartland_sim.loop.pos import asset_row, loan_row
from hartland_sim.loop.supply import purchase_rows, stockout_rows
from hartland_sim.protocol import PROTOCOL_FILE
from hartland_sim.setup.customers import Customers, customer_row, phases
from hartland_sim.setup.org import assignment, employee_row
from hartland_sim.setup.policies import budget_row
from hartland_sim.setup.portfolio import Portfolio, listed
from hartland_sim.setup.reference import Geography
from hartland_sim.setup.rows import Tables, row, tables
from hartland_sim.world import CHECKPOINT_FILE, META_FILE, Checkpoint, Meta, Stock, World, digest

REPO_DIR = DATA_DIR.parent
STATE_TABLES = (
    "employee",
    "assignment",
    "customer",
    "lifecycle_phase",
    "discount_budget",
    "tourplan",
    "pos_asset",
    "pos_loan",
    "pos_pilot_assignment",
    "pos_placement_decision",
    "stockout",
    "purchase_order",
    "purchase_order_line",
)
RENDERED = ("promotion", *STATE_TABLES)  # rendered at a build's end, never appended to (module docstring)
OWN = (CHECKPOINT_FILE, META_FILE)  # the run's own files


def rates(
    world: WorldConfig, portfolio: Portfolio, made: Customers, geography: Geography, day: date
) -> dict[tuple[int, int], float]:
    """Cases a day per (sku_id, dc_site_id) at the opening (module docstring)."""
    gross = world.pricing.budgets.opening_quarter_gross
    quarter_days = (quarter_end(day) - day).days + 1
    by_key: dict[tuple[str, str], float] = defaultdict(float)  # (channel, DC) → gross a day
    for customer in made.customers:
        if customer.channel not in gross or not customer.active_on(day):
            continue
        places = made.places[customer.code]
        for place in places:
            by_key[customer.channel, geography.dc_for(place.okres)] += (
                gross[customer.channel] / quarter_days / len(places)
            )
    live = [sku for sku in portfolio.skus if sku.launched_on <= day <= sku.last_day]
    factors = {str(channel): factor for channel, factor in world.pricing.channel_factor.items()}
    listings = {str(channel): listing for channel, listing in world.channels.listings.items()}
    out: dict[tuple[int, int], float] = defaultdict(float)
    for (key, dc), daily in sorted(by_key.items()):
        skus = [sku for sku in live if listed(listings[key], sku)]
        weight = sum(sku.importance + 1 for sku in skus)
        for sku in skus:
            price = sku.base_price_case * factors[key]
            out[sku.sku_id, row_id("site", code=dc)] += daily * (sku.importance + 1) / weight / price
    return dict(out)


def stock(
    out: Tables,
    world: WorldConfig,
    portfolio: Portfolio,
    covers: Mapping[tuple[int, int], tuple[float, float]],
    made: Customers,
    geography: Geography,
) -> dict[tuple[int, int], Stock]:
    """The opening `stock_day` rows into `out`; the `World`'s stock."""
    first = world.history.warm_up_from
    opening = first - timedelta(days=1)
    rate = rates(world, portfolio, made, geography, first)
    state = {}
    for sku in portfolio.skus:
        if not sku.launched_on <= first <= sku.last_day:
            continue
        for dc in world.sites.dcs:
            key = (sku.sku_id, row_id("site", code=dc))
            low, high = covers[key]
            cases = float(math.ceil(rate.get(key, 0.0) * (low + high) / 2))
            state[key] = Stock(cases)
            out["stock_day"].append(
                row(
                    "stock_day",
                    sku_id=sku.sku_id,
                    dc_site_id=key[1],
                    day=opening,
                    on_hand_cases=cases,
                    reserved_cases=0.0,
                    in_transit_cases=0.0,
                    days_cover=cases / rate[key] if cases else None,
                    below_min=False,
                    above_max=False,
                )
            )
    return state


def inputs() -> list[Path]:
    """The committed files a build reads (module docstring)."""
    return [WORLD_FILE, INVENTORY_FILE, *sorted(STORIES_DIR.glob("*.yaml")), *tracked(REFERENCE_DIR)]


def tracked(folder: Path) -> list[Path]:
    """The files under `folder` that git tracks, in path order; outside a checkout, every file but dotfiles and
    caches."""
    try:
        listed = subprocess.run(["git", "ls-files", "-z", "--", "."], cwd=folder, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            path
            for path in folder.rglob("*")
            if path.is_file()
            and not any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(folder).parts)
        )
    names = listed.stdout.decode().split("\0")
    return sorted(folder / name for name in names if name and (folder / name).is_file())


def meta(
    world: WorldConfig,
    stories: StoriesConfig,
    last_day_done: date,
    held: pilot.Pilot | None = None,
    mode: str | None = None,
) -> Meta:
    """`_sim_meta` for a build of the committed inputs (`world.Meta`): the files on disk, the seed, the package version,
    the generator's revision (`hartland_sim.REVISION`) and the stories' `sha256` — the files' own, or the null world's
    (`StoriesConfig.null`), so a null build has an id of its own — and a pilot-mode build's mode and protocol file
    (G2 S2.6), from its pilot (`held`, whose metadata it carries) or by name (`mode`, a prolong's check). A default
    build reads no protocol, so the protocol file is no input of its id (review-295 N3)."""
    mode = held.mode if held is not None else mode
    return Meta(
        master_seed=world.master_seed,
        stories_sha256=stories.sha256,
        world_sha256=hashlib.sha256(WORLD_FILE.read_bytes()).hexdigest(),
        last_day_done=last_day_done,
        build_id=digest(
            REPO_DIR,
            inputs(),
            str(world.master_seed),
            hartland_sim.__version__,
            str(hartland_sim.REVISION),
            stories.sha256,
            *([f"pilot:{mode}", hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest()] if mode is not None else []),
        )[:16],
        pilot=pilot.metadata(held, world) if held is not None else (),
    )


def state_rows(world_state: World, world: WorldConfig) -> Tables:
    """The state tables' rows, rendered from `world_state` in its own order (module docstring)."""
    out = tables()
    codes = {employee: actor.code for employee, actor in world_state.actors.items()}
    out["employee"] = [employee_row(actor) for actor in world_state.actors.values()]
    out["assignment"] = [assignment(duty, codes) for duty in world_state.duties]
    out["customer"] = [customer_row(customer, world) for customer in world_state.customers.values()]
    out["lifecycle_phase"] = phases(world_state.customers.values())
    out["discount_budget"] = [budget_row(*key, budget) for key, budget in world_state.budgets.items()]
    out["tourplan"] = [tourplan_row(tourplan_id, held) for tourplan_id, held in world_state.tourplans.items()]
    out["pos_asset"] = [asset_row(asset_id, asset) for asset_id, asset in world_state.assets.items()]
    out["pos_loan"] = [loan_row(loan_id, loan) for loan_id, loan in world_state.loans.items()]
    out["pos_pilot_assignment"], out["pos_placement_decision"] = pilot.state_rows(world_state.pilot)
    out["stockout"] = stockout_rows(world_state)
    out["purchase_order"], out["purchase_order_line"] = purchase_rows(world_state)
    return out


def write(world_state: World, setup_rows: Tables, run: Path, world: WorldConfig, stories: StoriesConfig) -> Meta:
    """The opening into `run`: setup's tables, the state tables rendered from `world_state`, `_sim_meta`, the opening
    checkpoint. `FileExistsError` when `run` already holds a CSV; `ValueError` when `setup_rows` holds a state table's
    rows, which only the `World` may give."""
    held = [name for name in STATE_TABLES if setup_rows.get(name)]
    if held:
        raise ValueError(f"{held} are rendered from the World, not written from setup's rows")
    if run.exists() and any(run.glob("*.csv")):
        raise FileExistsError(f"{run} already holds a build")
    with CsvWriter(run) as writer:
        writer.write_all({**setup_rows, **state_rows(world_state, world)})
    opening = meta(world, stories, world_state.day)
    opening.save(run)
    Checkpoint.of(world_state).save(run)
    return opening
