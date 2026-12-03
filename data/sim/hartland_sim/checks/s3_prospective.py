"""Freeze and run the three NH-D42 development pairs in order."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import yaml
from psycopg.conninfo import conninfo_to_dict

from hartland_sim.checks import s3_acquisition_diagnostics, s3_skills
from hartland_sim.checks.s5_development import expected, source
from hartland_sim.checks.s5_monthly_development import sha256, write_json
from hartland_sim.config import StoriesConfig, WorldConfig
from hartland_sim.evaluation import admit
from hartland_sim.setup import opening
from hartland_sim.world import Meta

REPO = opening.REPO_DIR
STAGE = "NH-D42/v1"
BASE = "1fba5ff8e45deabbc7e6edb631282b2406420c3e"
REVIEWED = "a4621b42970fcd19eb987702a4a3facb27c74836"
MODES = ("story", "full-null")
EVALUATOR_FILES = {
    "data/sim/hartland_sim/checks/s3.py",
    "data/sim/hartland_sim/checks/s3_skills.py",
    "data/sim/hartland_sim/checks/s3_prospective.py",
    "data/sim/hartland_sim/checks/s3_acquisition_diagnostics.py",
    "data/stories/detectors/s3.sql",
    "data/stories/s3_skill_queries.sql",
    "data/sim/tests/test_s3_skills.py",
    "data/sim/tests/test_stories_cases_component.py",
}


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def seeds(revision: str, suite: str, count: int) -> list[int]:
    """The registered manifest's SHA-256 first-eight-bytes mapping to the seed domain."""
    return [
        1 + int.from_bytes(hashlib.sha256(f"{revision}/{suite}/{i}".encode()).digest()[:8], "big") % (2**31 - 2)
        for i in range(1, count + 1)
    ]


def registered() -> tuple[list[int], list[int], dict[str, int]]:
    development = seeds(STAGE, "development", 3)
    earlier = seeds("NH-D34/v1", "development", 3) + seeds("NH-D34/v1", "certification", 10)
    prior_builds = {}
    for worktree in sorted(REPO.parent.glob("ttr-hartland*")):
        for path in sorted((worktree / "data/build").rglob("build.json")):
            prior_builds[str(path.relative_to(REPO.parent))] = json.loads(path.read_text())["master_seed"]
    known = {WorldConfig.load().master_seed, *earlier, *prior_builds.values()}
    for name in ("s5_evaluation.yaml", "s5_protocol.yaml"):
        for suite in yaml.safe_load((REPO / "data" / name).read_text())["seeds"].values():
            known.update(suite)
    if len(set(development)) != 3 or not set(development).isdisjoint(known):
        raise ValueError("a prospective development identity collides with a prior or reserved seed")
    for seed in development:
        admit(seed)
    pattern = re.compile(r"\b(?:" + "|".join(map(str, development)) + r")\b")
    history = REPO.parent / "project/hartland"
    ledger = [*history.glob("STATUS*.md"), history / "design/00-control-room.md"]
    if any(pattern.search(path.read_text()) for path in ledger):
        raise ValueError("a proposed seed is already present in the NH status or decision ledger")
    return development, earlier, prior_builds


def clean_head() -> str:
    head = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        raise ValueError("the candidate checkout has changes")
    git("merge-base", "--is-ancestor", BASE, head)
    if git("rev-parse", f"{BASE}^{{tree}}") != git("rev-parse", f"{REVIEWED}^{{tree}}"):
        raise ValueError("#30 merge tree differs from its reviewed head")
    changes = set(git("diff", "--name-only", BASE, head).splitlines())
    if not changes <= EVALUATOR_FILES:
        raise ValueError(f"out-of-scope changes from #30: {sorted(changes - EVALUATOR_FILES)}")
    return head


def venue(dsn: str) -> dict[str, str | int]:
    conninfo = conninfo_to_dict(dsn)
    if conninfo.get("host") != "127.0.0.1" or platform.system() != "Darwin":
        raise ValueError("NH-D42 requires the terminal Mac and locally bound scratch PostgreSQL")
    with psycopg.connect(dsn) as conn:
        pg = conn.info.server_version
    if pg // 10_000 != 16:
        raise ValueError("NH-D42 requires PostgreSQL 16")
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "psycopg": psycopg.__version__,
        "postgres": pg,
    }


def freeze(root: Path, dsn: str, image: str) -> None:
    head = clean_head()
    development, earlier, prior_builds = registered()
    world, stories = WorldConfig.load(), StoriesConfig.load()
    files = set(opening.inputs()) | {
        REPO / name
        for name in EVALUATOR_FILES
        | {
            "data/stories/s3_acquisition.sql",
            "data/s5_protocol.yaml",
            "data/s5_evaluation.yaml",
            "data/s5_evaluation_group.yaml",
            "uv.lock",
            "toolchain.lock",
            "data/ddl/schema.sql",
            "data/ddl/indexes.sql",
            "data/ddl/views/grants.sql",
        }
    }
    cases = []
    for seed in development:
        for mode in MODES:
            meta = expected(seed, mode, world, stories, s3_skills.LAST_DAY)
            cases.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "build_id": meta.build_id,
                    "world_sha256": meta.world_sha256,
                    "stories_sha256": meta.stories_sha256,
                }
            )
    stage = REPO.parent / "project/hartland/plan/tasks/g2-s2.16-prospective-skill-development.md"
    design = REPO.parent / "project/hartland/design/13-s3-sales-force-skills.md"
    receipt = {
        "revision": STAGE,
        "head": head,
        "tree": git("rev-parse", "HEAD^{tree}"),
        "acquisition_base": BASE,
        "reviewed_acquisition_head": REVIEWED,
        "sha256": {str(path.relative_to(REPO)): sha256(path) for path in sorted(files)},
        "stage_sha256": sha256(stage),
        "design_sha256": sha256(design),
        "venue": {**venue(dsn), "postgres_image": image},
        "development": development,
        "seed_derivation": "SHA256(NH-D42/v1/development/{1..3}) prefix 8 bytes big-endian mod (2**31-2) + 1",
        "prior_registration_count": len(earlier),
        "prior_builds": prior_builds,
        "window": ["2024-01-01", s3_skills.LAST_DAY.isoformat()],
        "modes": MODES,
        "rule": {
            "story_min": s3_skills.STORY_MIN,
            "story_retention_min": s3_skills.STORY_RETENTION_MIN,
            "absolute_full_null_max_exclusive": s3_skills.NULL_MAX,
            "reps": s3_skills.REP_COUNT,
            "paired_by": "warm-up employee ID and slot; null measured against story skills",
            "parity_abs_tolerance": s3_skills.TOLERANCE,
            "integrity": "exact counts/ranks, defined fractions, both moves, linked orders, A-6/7/8/13",
            "stop": "first missing, invalid or failed pair",
        },
        "worlds": cases,
    }
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "freeze.json", receipt)
    print(f"Frozen {head} · {sha256(root / 'freeze.json')} · {development}", flush=True)


def verify(frozen: dict[str, Any], dsn: str) -> None:
    if clean_head() != frozen["head"]:
        raise ValueError("the candidate differs from the frozen head")
    for name, digest in frozen["sha256"].items():
        if sha256(REPO / name) != digest:
            raise ValueError(f"frozen input changed: {name}")
    if any(frozen["venue"][key] != value for key, value in venue(dsn).items()):
        raise ValueError("the compute venue differs from the freeze")


def run_pair(
    root: Path, seed: int, frozen: dict[str, Any], dsn: str, world: WorldConfig, stories: StoriesConfig
) -> tuple[int, dict[str, str]]:
    for mode in MODES:
        path = root / mode
        want = expected(seed, mode, world, stories, s3_skills.LAST_DAY)
        identity = next(case for case in frozen["worlds"] if case["seed"] == seed and case["mode"] == mode)
        if any(getattr(want, key) != identity[key] for key in ("build_id", "world_sha256", "stories_sha256")):
            raise ValueError(f"{mode}: the expected source identity differs from the freeze")
        command = [
            sys.executable,
            "-m",
            "hartland_sim.cli",
            "build-world",
            "--until",
            frozen["window"][1],
            "--csv",
            "--pilot",
            mode,
            "--seed",
            str(seed),
            "--run",
            str(path),
        ]
        with (root / f"{mode}-build.log").open("w") as log:
            print(f"{seed} {mode}: building", flush=True)
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        problems = source(path, seed, mode, frozen["head"], want)
        if problems or Meta.load(path).last_day_done != s3_skills.LAST_DAY:
            raise ValueError(f"{mode}: source/authentication failed: {problems}")
    readout_path = root / "readout.json"
    result = s3_skills.read_pair(root / "story", root / "full-null", dsn, readout_path)
    readout = json.loads(readout_path.read_text())
    diagnostic_errors = {}
    for mode in MODES:
        out = root / f"{mode}-acquisition.csv"
        comparisons = readout["comparisons"][mode]
        try:
            diagnostics = s3_acquisition_diagnostics.report(
                root / mode, stories.null() if mode == "full-null" else stories, out, comparisons["csv"]["reps"]
            )
            write_json(
                out.with_suffix(".json"), {"store_spell_csv_sha256": sha256(out), "by_rep_territory": diagnostics}
            )
        except Exception as error:
            diagnostic_errors[mode] = f"{type(error).__name__}: {error}"
    return result, diagnostic_errors


def run(root: Path, dsn: str, freeze_sha: str) -> int:
    freeze_file = root / "freeze.json"
    if sha256(freeze_file) != freeze_sha:
        raise ValueError("freeze SHA-256 differs from the published receipt")
    frozen = json.loads(freeze_file.read_text())
    if frozen["revision"] != STAGE or frozen["development"] != seeds(STAGE, "development", 3):
        raise ValueError("the published seed order differs from NH-D42")
    execution = root / "execution.json"
    if execution.exists():
        raise ValueError("this frozen suite has already been started")
    world, stories = WorldConfig.load(), StoriesConfig.load()
    attempts: list[dict[str, Any]] = []
    for i, seed in enumerate(frozen["development"]):
        folder = root / str(seed)
        attempts.append({"seed": seed, "status": "started"})
        state = {"freeze_sha256": freeze_sha, "attempts": attempts, "unrun": frozen["development"][i + 1 :]}
        write_json(execution, state)
        try:
            verify(frozen, dsn)
            folder.mkdir(exist_ok=False)
            result, diagnostics = run_pair(folder, seed, frozen, dsn, world, stories)
            receipt = json.loads((folder / "readout.json").read_text())
            invalid = any("threshold failed" not in f and "control failed" not in f for f in receipt["failures"])
            attempts[-1]["status"] = ("invalid" if invalid else "failed") if result else "passed"
            if diagnostics:
                attempts[-1]["diagnostics_errors"] = diagnostics
        except Exception as error:
            attempts[-1].update(status="invalid", error=f"{type(error).__name__}: {error}")
        readout = folder / "readout.json"
        if readout.is_file():
            attempts[-1]["readout_sha256"] = sha256(readout)
        attempts[-1]["diagnostics_sha256"] = {p.name: sha256(p) for p in sorted(folder.glob("*-acquisition.*"))}
        write_json(execution, state)
        print(attempts[-1], flush=True)
        if attempts[-1]["status"] != "passed":
            return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument("root", type=Path)
    parser.add_argument("receipt", help="PostgreSQL image identity for freeze, published SHA-256 for run")
    parser.add_argument("--dsn", required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        freeze(args.root.resolve(), args.dsn, args.receipt)
        return 0
    return run(args.root.resolve(), args.dsn, args.receipt)


if __name__ == "__main__":
    raise SystemExit(main())
