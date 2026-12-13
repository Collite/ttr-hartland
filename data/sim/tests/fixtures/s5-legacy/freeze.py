"""Extract NH-D71's historical legacy rank inputs from exact-base CSV builds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from hartland_sim.checks.stories import Build, s5_loan_inputs
from hartland_sim.config import StoriesConfig

BASE = "d6c3f4e303ff87b2b3f2db10d1633cb09941ba43"
SEED = 31102026
CUTOFF = "2025-12-31"
WORLD = "c814da33050c800e14a43b8038a1b54ba61772fe57872be9338fa8cd0ff0a0db"
SOURCES = (
    "area",
    "delivery_point",
    "pos_asset",
    "pos_handout",
    "pos_loan",
    "product",
    "region",
    "sales_order",
    "sales_order_line",
    "sales_order_line_discount",
    "sku",
    "store",
    "visit",
)


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def freeze(run: Path, destination: Path, stories: StoriesConfig, *, null: bool) -> dict[str, Any]:
    meta = json.loads((run / "build.json").read_text(encoding="utf-8"))
    expected = {
        "git_sha": BASE,
        "git_dirty": False,
        "until": CUTOFF,
        "master_seed": SEED,
        "world_sha256": WORLD,
        "stories_sha256": (stories.null() if null else stories).sha256,
        "null": null,
    }
    if any(meta.get(key) != value for key, value in expected.items()) or meta.get("pilot") is not None:
        raise ValueError(f"{run} is not the frozen NH-D71 legacy build")
    loans, handouts = s5_loan_inputs(Build(run))
    loans.to_csv(destination, index=False, lineterminator="\n", mode="x")
    return {
        "null": null,
        "build_id": meta["build_id"],
        "stories_sha256": meta["stories_sha256"],
        "loan_count": len(loans),
        "loan_inputs_sha256": sha256(destination),
        "handout_cost": handouts.to_dict(),
        "source_csv_sha256": {name: sha256(run / f"{name}.csv") for name in SOURCES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("story", type=Path)
    parser.add_argument("full_null", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    stories = StoriesConfig.load()
    manifest = {
        "source_commit": BASE,
        "master_seed": SEED,
        "until": CUTOFF,
        "world_sha256": WORLD,
        "pos_skill": dict(stories.story("S5").parameters["pos_skill"]),
        "modes": {
            "story": freeze(args.story, args.output / "story.csv", stories, null=False),
            "full-null": freeze(args.full_null, args.output / "full-null.csv", stories, null=True),
        },
    }
    with (args.output / "manifest.json").open("x", encoding="utf-8") as output:
        json.dump(manifest, output, allow_nan=False, sort_keys=True, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
