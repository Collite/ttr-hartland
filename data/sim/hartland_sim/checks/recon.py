"""Reconcile the stock CSV ledger to the daily snapshots in exact thousandths of a case."""

from collections.abc import Mapping
from datetime import date
from pathlib import Path

import pandas as pd

from hartland_sim.world import Checkpoint

KEY = ["sku_id", "dc_site_id", "day"]
POSITION = KEY[:2]


def stock_issues(
    snapshots: pd.DataFrame, movements: pd.DataFrame, opening: Mapping[tuple[int, int], float]
) -> pd.DataFrame:
    """Return exceptions to previous on-hand plus today's movements equalling today's on-hand."""
    stock = snapshots[KEY + ["on_hand_cases"]].copy().sort_values(KEY, ignore_index=True)
    flow = movements[KEY + ["qty_cases"]].copy()
    stock["day"] = pd.to_datetime(stock["day"])
    flow["day"] = pd.to_datetime(flow["day"])
    if stock.duplicated(KEY).any():
        raise ValueError("stock_day contains duplicate snapshots")
    stock["on_hand"] = stock["on_hand_cases"].mul(1000).round().astype("int64")
    flow["delta"] = flow["qty_cases"].mul(1000).round().astype("int64")
    grouped = stock.groupby(POSITION, sort=False)
    previous_day = grouped["day"].shift()
    prior = grouped["on_hand"].shift()
    first = stock["day"].eq(stock["day"].min())
    if first.any():
        stock_open = [
            round(opening.get(key, 0.0) * 1000) for key in stock.loc[first, POSITION].itertuples(index=False, name=None)
        ]
        prior.loc[first] = stock_open
    stock["previous"] = prior.fillna(0).astype("int64")
    stock["gap"] = previous_day.notna() & (stock["day"] - previous_day).dt.days.ne(1)
    result = stock.merge(
        flow.groupby(KEY, as_index=False, sort=False)["delta"].sum(), on=KEY, how="outer", indicator=True
    )
    delta = result["delta"].fillna(0)
    invalid = (
        result["_merge"].eq("right_only")
        | result["gap"].eq(True)
        | result["on_hand"].lt(0)
        | result["on_hand"].ne(result["previous"] + delta)
    )
    return result.loc[invalid, KEY + ["on_hand", "previous", "delta", "gap"]]


def stock_csv_issues(run: Path, first_day: date) -> pd.DataFrame:
    stock = pd.read_csv(run / "stock_day.csv", usecols=KEY + ["on_hand_cases"])
    movements = pd.read_csv(run / "stock_movement.csv", usecols=KEY + ["qty_cases"])
    anchor = Checkpoint.load(run, first_day.fromordinal(first_day.toordinal() - 1)).restore()
    return stock_issues(stock, movements, {key: held.on_hand for key, held in anchor.stock.items()})
