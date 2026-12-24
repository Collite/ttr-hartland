"""Small malformed-input cases independent of Git. The CLI suite covers the full comparison."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path

import pytest

API = runpy.run_path(str(Path(__file__).resolve().parents[3] / "scripts/check_reader_offline.py"))
REPO = "ghcr.io/collite/metadata"
TAG = "metadata/v1.2.3"
DIGEST = "sha256:" + "a" * 64
RECORD = dict(repository=REPO, tag=TAG, source="a" * 40, job_id=42, conclusion="success", digest=DIGEST)


def reject_record(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    with pytest.raises(API["Invalid"]):
        API["release_record"](path, hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("repository", None),
        ("tag", "server-libs/v1.2.3"),
        ("source", "a" * 39),
        ("source", "A" * 40),
        ("job_id", True),
        ("job_id", 0),
        ("job_id", "1"),
        ("job_id", 1.5),
        ("conclusion", "failure"),
        ("conclusion", "Success"),
        ("digest", DIGEST.upper()),
        ("digest", DIGEST[:-1]),
        ("extra", True),
    ],
)
def test_invalid_record_fields(tmp_path: Path, field: str, value: object) -> None:
    reject_record(tmp_path / "record", json.dumps({**RECORD, field: value}).encode())


@pytest.mark.parametrize("field", sorted(RECORD))
def test_incomplete_record(tmp_path: Path, field: str) -> None:
    reject_record(tmp_path / "record", json.dumps({k: v for k, v in RECORD.items() if k != field}).encode())


def test_duplicate_job_and_symlink_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "record"
    data = json.dumps(RECORD).encode()
    reject_record(path, data[:-1] + b',"job_id":42}')
    path.write_bytes(data)
    link = tmp_path / "alias"
    link.symlink_to(path)
    with pytest.raises(API["Invalid"]):
        API["release_record"](link, hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize("data", [b"", b"{", b"[]", b"null", b"\xff", b'{"a":NaN}', b'{"a":{"x":1,"x":1}}'])
def test_invalid_object(data: bytes) -> None:
    with pytest.raises(API["Invalid"]):
        API["json_object"](data)


@pytest.mark.parametrize("digest", [None, True, "", DIGEST[:-1], DIGEST + "0", DIGEST.upper(), DIGEST + "\n"])
def test_wrong_selected_format_with_matching_sibling(digest: object) -> None:
    with pytest.raises(API["Invalid"]):
        API["selected_digest"]({"version": "1.2.3", "imageDigests": {"9.9.9": DIGEST, "1.2.3": digest}})


@pytest.mark.parametrize(
    "values",
    [
        b"[",
        b"\xff",
        b"image: []",
        b"image: {repository: true}",
        b"image: {repository: ''}",
        b"image: {repository: !!python/object:example {}}",
        f"image: {{repository: {REPO}, repository: {REPO}}}".encode(),
        f"image: {{repository: {REPO}}}\nimage: {{repository: {REPO}}}".encode(),
    ],
)
def test_ambiguous_or_malformed_values(values: bytes) -> None:
    with pytest.raises(API["Invalid"]):
        API["image_repository"](values)
