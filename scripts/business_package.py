#!/usr/bin/env python3
"""Project a verified model using an externally supplied, trusted policy."""

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import NoReturn, TypedDict, cast


class Policy(TypedDict):
    input: dict[str, str]
    output: dict[str, str]
    counts: dict[str, int]
    declarations: list[str]


class Refusal(Exception):
    pass


def fail() -> NoReturn:
    raise Refusal


def checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            fail()
        result[key] = value
    return result


def canonical(name: object) -> str:
    if not isinstance(name, str) or not name or "\\" in name or any(ord(c) < 32 for c in name):
        fail()
    p = PurePosixPath(name)
    if p.is_absolute() or str(p) != name or any(part in {".", ".."} for part in p.parts):
        fail()
    return name


def has_repository_ancestor(path: Path) -> bool:
    return any(os.path.lexists(parent / ".git") for parent in (path, *path.parents))


def absolute(path: str | Path, must_exist: bool) -> Path:
    path = Path(path).absolute()
    target = path if must_exist else path.parent
    if target.resolve() != target or not target.exists():
        fail()
    return path


def overlap(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def read_regular(path: Path) -> bytes:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        fail()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        opened = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or (info.st_dev, info.st_ino) != (opened.st_dev, opened.st_ino)
        ):
            fail()
        return stream.read()


def read_policy(path: Path) -> Policy:
    data: object = json.loads(read_regular(path), object_pairs_hook=unique_pairs)
    if not isinstance(data, dict) or set(data) != {"input", "output", "counts", "declarations"}:
        fail()
    for key in ("input", "output"):
        mapping = data[key]
        if not isinstance(mapping, dict) or not mapping:
            fail()
        for name, value in mapping.items():
            canonical(name)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                fail()
    if not set(data["output"]) <= set(data["input"]):
        fail()
    for name in data["output"]:
        if name not in {"modeler.toml", "toolchain.lock"} and not (
            name.startswith("model/") and name.endswith(".ttrm")
        ):
            fail()
    counts = data["counts"]
    ids = data["declarations"]
    if not isinstance(counts, dict) or not isinstance(ids, list):
        fail()
    if any(
        not isinstance(key, str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key)
        or type(value) is not int
        or value <= 0
        for key, value in counts.items()
    ):
        fail()
    if any(
        not isinstance(item, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*", item)
        for item in ids
    ):
        fail()
    if ids != sorted(set(ids)) or Counter(item.split(".")[0] for item in ids) != counts:
        fail()
    return cast(Policy, data)


def read_tree(root: Path, expected: dict[str, str]) -> dict[str, bytes]:
    if not root.is_dir() or root.is_symlink():
        fail()
    directories = set()
    content: dict[str, bytes] = {}

    def walk_error(error: OSError) -> NoReturn:
        raise error

    for current, dirs, names in os.walk(root, followlinks=False, onerror=walk_error):
        for name in dirs + names:
            path = Path(current) / name
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                fail()
        for name in dirs:
            directories.add((Path(current) / name).relative_to(root).as_posix())
        for name in names:
            path = Path(current) / name
            content[path.relative_to(root).as_posix()] = read_regular(path)
    expected_dirs = {p.as_posix() for name in expected for p in PurePosixPath(name).parents if str(p) != "."}
    if directories != expected_dirs or {name: checksum(value) for name, value in content.items()} != expected:
        fail()
    return content


def lexical(source: str) -> tuple[str, str]:
    """Produce comment-free source and an equal-length code mask for structural scanning."""
    clean = list(source)
    mask = list(source)
    i = 0
    while i < len(source):
        if source.startswith("//", i):
            end = source.find("\n", i)
            if end < 0:
                end = len(source)
            for k in range(i, end):
                clean[k] = "\0"
                mask[k] = " "
            i = end
        elif source[i] == '"':
            delimiter = '"""' if source.startswith('"""', i) else '"'
            end = i + len(delimiter)
            while end < len(source):
                if source[end] == "\\":
                    end += 2
                elif source.startswith(delimiter, end):
                    end += len(delimiter)
                    break
                else:
                    end += 1
            else:
                fail()
            for k in range(i, end):
                if source[k] != "\n":
                    mask[k] = " "
            i = end
        else:
            i += 1
    return "".join(clean), "".join(mask)


def project_model(data: bytes, approved: set[str], used: set[str]) -> bytes:
    source = data.decode("utf-8", errors="strict")
    if "\0" in source:
        fail()
    clean, mask = lexical(source)
    pattern = re.compile(r"(?m)^def\s+([A-Za-z_][A-Za-z_0-9]*)\s+([A-Za-z_][A-Za-z_0-9]*)\s*\{")
    matches = list(pattern.finditer(mask))
    if not matches:
        fail()
    header = clean[: matches[0].start()].replace("\0", "").strip()
    if not re.fullmatch(r"package\s+[A-Za-z_][A-Za-z_0-9.]*\s+model\s+[^\n]+", header):
        fail()
    cursor = matches[0].start()
    chosen = []
    for match in matches:
        if mask[cursor : match.start()].strip():
            fail()
        depth = 1
        end = match.end()
        while end < len(mask) and depth:
            depth += (mask[end] == "{") - (mask[end] == "}")
            end += 1
        if depth:
            fail()
        identity = match.group(1) + "." + match.group(2)
        if identity in approved:
            if identity in used:
                fail()
            used.add(identity)
            chosen.append(clean[match.start() : end].replace("\0", ""))
        cursor = end
    if mask[cursor:].strip() or not chosen:
        fail()
    return (header + "\n\n" + "\n\n".join(chosen) + "\n").encode("utf-8")


def run(policy_path: str, input_path: str, project_path: str, manifest_path: str) -> None:
    source = absolute(input_path, True)
    policy_file = absolute(policy_path, True)
    project = absolute(project_path, False)
    manifest = absolute(manifest_path, False)
    if not project.parent.is_dir() or not manifest.parent.is_dir():
        fail()
    if any(
        overlap(a, b)
        for a, b in (
            (source, project),
            (source, manifest),
            (source, policy_file),
            (project, manifest),
            (project, policy_file),
            (manifest, policy_file),
        )
    ):
        fail()
    if any(has_repository_ancestor(p) for p in (policy_file, project.parent, manifest.parent)):
        fail()
    if project.exists() or project.is_symlink() or manifest.exists() or manifest.is_symlink():
        fail()
    policy = read_policy(policy_file)
    snapshot = read_tree(source, policy["input"])
    used: set[str] = set()
    output = {}
    for name in sorted(policy["output"]):
        raw = snapshot[name]
        output[name] = project_model(raw, set(policy["declarations"]), used) if name.endswith(".ttrm") else raw
    if used != set(policy["declarations"]):
        fail()
    counts = dict(sorted(Counter(item.split(".")[0] for item in used).items()))
    output_hashes = {name: checksum(raw) for name, raw in output.items()}
    if counts != policy["counts"] or output_hashes != policy["output"]:
        fail()
    if read_tree(source, policy["input"]) != snapshot:
        fail()
    report = {
        "input": {name: checksum(raw) for name, raw in sorted(snapshot.items())},
        "output": output_hashes,
        "counts": counts,
        "declarations": sorted(used),
    }
    stage = Path(tempfile.mkdtemp(prefix=".project-", dir=project.parent))
    temp_manifest = None
    published = False
    try:
        for name, data in output.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        fd, name = tempfile.mkstemp(prefix=".manifest-", dir=manifest.parent)
        temp_manifest = Path(name)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        if project.exists() or project.is_symlink():
            fail()
        os.rename(stage, project)
        published = True
        os.link(temp_manifest, manifest, follow_symlinks=False)
    except BaseException:
        if published:
            shutil.rmtree(project)
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        if temp_manifest is not None:
            temp_manifest.unlink(missing_ok=True)


class FixedParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        fail()


def main() -> int:
    parser = FixedParser(add_help=False)
    parser.add_argument("--policy", required=True)
    parser.add_argument("input")
    parser.add_argument("project")
    parser.add_argument("manifest")
    try:
        args = parser.parse_args()
        run(args.policy, args.input, args.project, args.manifest)
    except (Refusal, OSError, ValueError, UnicodeError, RecursionError):
        print("business package refused", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
