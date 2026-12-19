"""The year-end hook (`05` §3 year-end) runs on 31 December, after the quarter-end budgets.

The December month-end issues annual sales plan version 0. Retro bonus credit notes (A-11) belong to G4 S4.3.
"""

from __future__ import annotations

from datetime import date

from hartland_sim.loop.warmup import Output
from hartland_sim.period import Closing
from hartland_sim.world import World


def close(world: World, closing: Closing, day: date, output: Output) -> None:
    """The year-end of `day`'s year, on 31 December."""
    if (day.month, day.day) != (12, 31):
        raise ValueError(f"{day} is not a year's last day")
    del world, closing, output
    # S4.3: the retro credit notes (A-11).
