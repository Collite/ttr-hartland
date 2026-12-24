"""Verify configured Metadata readers from reviewed local inputs. See README.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")

REPOSITORY = "ghcr.io/collite/metadata"
PARSER = "94588020578a5b85914774998d9c2c63577aa6ed"
PARSER_SHA256 = "ee23a00dc366dc18fd53482722959d6ed93081fbf68e3d970c425c5d7d0e1383"
SHA = r"[0-9a-f]{40}"
VERSION = r"[0-9]+\.[0-9]+\.[0-9]+"
DIGEST = r"sha256:[0-9a-f]{64}"
LIMIT = 1024 * 1024


class Invalid(Exception):
    """Missing or untrusted evidence."""


class Mismatch(Exception):
    """Comparable evidence disagrees."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise Invalid(message)


def matches(value: object, pattern: str) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def git(repo: Path, *args: str) -> bytes:
    # Ignore ambient object stores, ref replacements, credentials and partial-clone fetches.
    env = {
        "PATH": os.environ["PATH"],
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    try:
        return subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo), *args],
            env=env,
            check=True,
            capture_output=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise Invalid("required local Git object or ref unavailable") from exc


def commit(repo: Path, rev: str) -> None:
    require(matches(rev, SHA), "expected full commit ID")
    require(git(repo, "rev-parse", "--show-prefix") == b"\n", "expected repository root")
    require(
        git(repo, "rev-parse", "--verify", rev) == rev.encode() + b"\n"
        and git(repo, "cat-file", "-t", rev) == b"commit\n",
        "expected commit",
    )


def blob(repo: Path, rev: str, path: str) -> tuple[str, bytes]:
    entry = git(repo, "ls-tree", "-z", rev, "--", path)
    match = re.fullmatch(rb"100(?:644|755) blob ([a-f0-9]{40})\t" + re.escape(path.encode()) + rb"\x00", entry)
    require(match is not None, f"missing or irregular {path}")
    assert match
    oid = match[1].decode()
    require(int(git(repo, "cat-file", "-s", oid)) <= LIMIT, f"oversized {path}")
    return oid, git(repo, "cat-file", "blob", oid)


def pins(repo: Path, rev: str) -> dict[str, str]:
    commit(repo, rev)
    parser_id, parser = blob(repo, rev, "scripts/toolchain-lock.py")
    lock_id, lock = blob(repo, rev, "toolchain.lock")
    print(f"Hartland {rev} parser {parser_id} lock {lock_id}")
    require(parser_id == PARSER and hashlib.sha256(parser).hexdigest() == PARSER_SHA256, "unreviewed parser")
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "toolchain-lock.py"
        path = Path(tmp) / "toolchain.lock"
        script.write_bytes(parser)
        path.write_bytes(lock)
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(script), str(path)],
            capture_output=True,
            timeout=10,
        )
    require(result.returncode == 0, "invalid lock")
    lines = result.stdout.decode().splitlines()
    exports = dict(line.split("=", 1) for line in lines)
    require(list(exports) == ["TTR_CORE_REF", "VELES_IMAGE", "VELES_TTR_METADATA", "STRICT_LOAD"], "invalid exports")
    print(*lines, sep="\n")
    return exports


def check_tag(repo: Path, rev: str, tag: str) -> None:
    commit(repo, rev)
    # Resolve the exact tag ref first. No remote or same-number library tag is a substitute.
    target = git(repo, "show-ref", "--verify", "--hash", f"refs/tags/{tag}").decode().strip()
    require(matches(target, SHA), "invalid image tag object")
    peeled = git(repo, "rev-parse", "--verify", target + "^{commit}").decode().strip()
    print(f"{tag} {peeled} expected {rev}")
    if peeled != rev:
        raise Mismatch("image tag source")


def check_catalog(repo: Path, rev: str, reader: str) -> None:
    commit(repo, rev)
    _, catalog = blob(repo, rev, "gradle/libs.versions.toml")
    versions = tomllib.loads(catalog.decode())["versions"]
    for key in ("tatrman-grammar", "tatrman-ttr-metadata"):
        require(matches(versions[key], VERSION), "invalid catalog version")
    if any(versions[key] != reader for key in ("tatrman-grammar", "tatrman-ttr-metadata")):
        raise Mismatch("catalog and locked reader disagree")


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate key")
    return result


def reject_constant(_: str) -> None:
    raise Invalid("invalid JSON number")


def json_object(raw: bytes) -> dict[str, Any]:
    try:
        obj = json.loads(raw.decode(), object_pairs_hook=unique, parse_constant=reject_constant)
    except (ValueError, RecursionError) as exc:
        raise Invalid("invalid JSON") from exc
    if not isinstance(obj, dict):
        raise Invalid("expected JSON object")
    return obj


def release_record(path: Path, approved: str) -> dict[str, Any]:
    require(matches(approved, r"[a-f0-9]{64}"), "missing or invalid record approval")
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "expected regular file")
            raw = stream.read(LIMIT + 1)
    except OSError as exc:
        raise Invalid("release record unavailable") from exc
    require(len(raw) <= LIMIT and hashlib.sha256(raw).hexdigest() == approved, "untrusted record")
    record = json_object(raw)
    require(record.keys() == {"repository", "tag", "source", "job_id", "conclusion", "digest"}, "invalid fields")
    require(
        type(record["job_id"]) is int and record["job_id"] > 0 and record["conclusion"] == "success",
        "expected successful image job",
    )
    require(
        matches(record["repository"], r"[a-z0-9./_-]+")
        and matches(record["tag"], "metadata/v" + VERSION)
        and matches(record["source"], SHA)
        and matches(record["digest"], DIGEST),
        "invalid image evidence",
    )
    return record


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        mapping = super().construct_mapping(node, deep=deep)
        require(len(mapping) == len(node.value), "duplicate YAML key")
        return mapping


def selected_digest(data: dict[str, Any]) -> str:
    version = data.get("version")
    require(matches(version, VERSION) and isinstance(data.get("imageDigests"), dict), "invalid image configuration")
    digest = data["imageDigests"].get(version)
    require(matches(digest, DIGEST), "missing or invalid selected digest")
    return str(digest)


def image_repository(values: bytes) -> str:
    try:
        repository = yaml.load(values.decode(), Loader=UniqueLoader)["image"]["repository"]
    except (yaml.YAMLError, KeyError, TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise Invalid("invalid image values") from exc
    require(matches(repository, r"[a-z0-9./_:-]+"), "invalid image repository")
    return str(repository)


class Report:
    status = 0

    def compare(self, name: str, actual: object, expected: object) -> None:
        if actual == expected:
            print(f"ok {name}")
        else:
            print(f"FAIL {name} - mismatch")
            self.status = max(self.status, 1)

    def check(self, name: str, action: Callable[[], T]) -> T | None:
        try:
            result = action()
        except Mismatch as exc:
            print(f"FAIL {name} - {exc}")
            self.status = max(self.status, 1)
        except Invalid as exc:
            print(f"INCOMPLETE {name} - {exc}")
            self.status = 2
        except (OSError, KeyError, TypeError, ValueError, RecursionError, subprocess.SubprocessError):
            print(f"INCOMPLETE {name} - unavailable or malformed input")
            self.status = 2
        else:
            print(f"ok {name}")
            return result
        return None


def check_estate(report: Report, name: str, repo: Path, rev: str, image: str, expected: str | None) -> None:
    def read(filename: str) -> bytes:
        commit(repo, rev)
        return blob(repo, rev, f"clusters/{name}/apps/metadata/{filename}")[1]

    data = report.check(f"{name} config", lambda: json_object(read("config.json")))
    if data is not None:
        if matches(data.get("version"), VERSION):
            report.compare(f"{name} version", data["version"], image)
        digest = report.check(f"{name} selected digest", lambda: selected_digest(data))
        if digest is not None and expected is not None:
            report.compare(f"{name} digest vs record", digest, expected)
        elif expected is None:
            print(f"INCOMPLETE {name} digest comparison blocked")
            report.status = 2
    repository = report.check(f"{name} values", lambda: image_repository(read("values.yaml")))
    if repository is not None:
        report.compare(f"{name} repository", repository, REPOSITORY)


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--hartland-commit", required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--image-source", required=True)
    parser.add_argument("--olymp", type=Path, required=True)
    parser.add_argument("--olymp-commit", required=True)
    parser.add_argument("--release-record", type=Path)
    parser.add_argument("--record-sha256")
    args = parser.parse_args()
    report = Report()
    print("Offline configuration only")
    locked = report.check("lock", lambda: pins(Path(__file__).resolve().parents[1], args.hartland_commit))
    if locked is None:
        return 2
    image = locked["VELES_IMAGE"]
    tag = f"metadata/v{image}"
    if locked["STRICT_LOAD"] != "true":
        print("FAIL strict loading disabled")
        report.status = 1
    report.check("source tag", lambda: check_tag(args.server, args.image_source, tag))
    report.check("source catalog", lambda: check_catalog(args.server, args.image_source, locked["VELES_TTR_METADATA"]))

    def evidence() -> dict[str, Any]:
        require(args.release_record is not None and args.record_sha256 is not None, "release evidence required")
        return release_record(args.release_record, args.record_sha256)

    record = report.check("release evidence", evidence)
    if record is not None:
        # Keep the independent digest comparison visible even if the record describes a different image.
        report.compare(
            "release identity",
            (record["repository"], record["tag"], record["source"]),
            (REPOSITORY, tag, args.image_source),
        )
    if matches(args.olymp_commit, SHA):
        print(f"Olymp {args.olymp_commit}")
    for name in ("bp-dsk", "hartland"):
        check_estate(report, name, args.olymp, args.olymp_commit, image, record["digest"] if record else None)
    return report.status


if __name__ == "__main__":
    sys.exit(main())
