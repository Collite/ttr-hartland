"""Opportunity diagnostics for the corrected acquisition readout."""

from pathlib import Path
from typing import Any

import pandas as pd

from hartland_sim.checks import s3
from hartland_sim.checks.s3_skills import WARM_UP_END
from hartland_sim.checks.stories import Build
from hartland_sim.config import StoriesConfig
from hartland_sim.loop import acquisition
from hartland_sim.world import Checkpoint


def store_days(build: Build, appeal: pd.DataFrame) -> pd.DataFrame:
    duty, _ = s3._duties(build)
    eligible = s3._retail(build).merge(s3._market(build), on="store_id")
    if set(eligible["customer_id"]) != set(appeal["customer_id"]):
        raise ValueError("acquisition opportunity and checkpoint customer populations differ")
    span = duty[duty["area_id"].notna()].merge(eligible, on="area_id").merge(appeal, on="customer_id")
    first = span[["from_day", "opened_on"]].max(axis="columns")
    last = span[["to_day", "closed_on", "since"]].min(axis="columns")
    span["eligible_days"] = ((last - first).dt.days + 1).clip(lower=0)
    span["wins"] = span["since"].between(span["from_day"], span["to_day"]).astype(int)
    span["appeal_days"] = span["appeal"] * span["eligible_days"]
    span["expected_neutral_wins"] = span["neutral_daily_hazard"] * span["eligible_days"]
    return span


def report(run: Path, stories: StoriesConfig, out: Path, observed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    world = Checkpoint.load(run, WARM_UP_END).restore()
    demand = world.demand
    if demand is None:
        raise ValueError("warm-up checkpoint has no demand")
    reps = acquisition.Reps.of(world, stories)
    sizes = acquisition.store_appeal(demand, reps.small)
    appeal = pd.DataFrame(
        {
            "customer_id": demand.customer_ids[reps.small],
            "appeal": sizes,
            "neutral_daily_hazard": acquisition.daily(reps.rates.acquisition * sizes),
        }
    )
    build = Build(run)
    span = store_days(build, appeal)
    measured = span.groupby("employee_id")[["wins", "eligible_days"]].sum()
    want = {int(row["employee_id"]): (row["wins"], row["potential_days"]) for row in observed}
    if {rep: (wins, days) for rep, wins, days in measured.itertuples()} != want:
        raise ValueError("opportunity diagnostics do not reconcile to evaluated acquisition counts")

    keys = ["employee_id", "area_id", "from_day", "to_day"]
    fields = ["eligible_days", "wins", "appeal_days", "expected_neutral_wins"]
    by_spell = span.groupby(keys)[fields].sum().reset_index()
    positive = span.loc[span["eligible_days"].gt(0)]
    bounds = positive.groupby(keys)["appeal"].agg(["min", "max"]).reset_index()
    by_spell = by_spell.merge(bounds, on=keys, how="left")
    by_spell["mean_appeal_per_eligible_day"] = by_spell["appeal_days"] / by_spell["eligible_days"].where(
        by_spell["eligible_days"].gt(0)
    )
    by_spell = by_spell.rename(columns={"min": "min_appeal", "max": "max_appeal"}).drop(columns="appeal_days")

    detail = [
        "customer_id",
        "store_id",
        "eligible_days",
        "wins",
        "appeal",
        "neutral_daily_hazard",
        "expected_neutral_wins",
    ]
    span.loc[span["eligible_days"].gt(0) | span["wins"].gt(0), keys + detail].sort_values(
        keys + ["customer_id"]
    ).to_csv(out, index=False)
    clean = by_spell.assign(
        from_day=by_spell["from_day"].dt.strftime("%Y-%m-%d"),
        to_day=by_spell["to_day"].dt.strftime("%Y-%m-%d"),
    ).astype(object)
    return [
        {str(key): value for key, value in row.items()}
        for row in clean.where(pd.notna(clean), None).to_dict(orient="records")
    ]
