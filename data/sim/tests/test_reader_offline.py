"""Synthetic offline CLI integration tests; every Git repository is disposable."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[3]
REAL_GIT = shutil.which("git")
REAL_BASH = shutil.which("bash")
IMAGE = "1.2.3"
READER = "3.4.5"
REPOSITORY = "ghcr.io/collite/metadata"
DIGEST = "sha256:" + "a" * 64
OTHER_DIGEST = "sha256:" + "b" * 64
PARSER_BLOB = "94588020578a5b85914774998d9c2c63577aa6ed"


def run(args: list[str], cwd: Path, env: dict[str, str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, env=env, text=True, capture_output=True, check=check, timeout=20)


def put(root: Path, name: str, content: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def init(root: Path, env: dict[str, str]) -> None:
    root.mkdir()
    run([str(REAL_GIT), "init", "-q", "-b", "main"], root, env)
    run([str(REAL_GIT), "config", "user.name", "Synthetic Test"], root, env)
    run([str(REAL_GIT), "config", "user.email", "synthetic@example.invalid"], root, env)
    run([str(REAL_GIT), "config", "commit.gpgsign", "false"], root, env)
    run([str(REAL_GIT), "config", "tag.gpgsign", "false"], root, env)


def commit(root: Path, env: dict[str, str], message: str = "synthetic") -> str:
    run([str(REAL_GIT), "add", "-A"], root, env)
    run([str(REAL_GIT), "commit", "-qm", message], root, env)
    return run([str(REAL_GIT), "rev-parse", "HEAD"], root, env).stdout.strip()


def lock(*, image: str = IMAGE, reader: str = READER, strict: bool = True) -> str:
    return (
        '[ttr-core]\nref = "grammar/v9.8.7"\n'
        f'[veles]\nimage = "{image}"\nttr-metadata = "{reader}"\n'
        f"strict-load = {'true' if strict else 'false'}\n"
    )


def catalog(*, metadata: str = READER, grammar: str = READER) -> str:
    return f'[versions]\ntatrman-ttr-metadata = "{metadata}"\ntatrman-grammar = "{grammar}"\n'


def estate(version: str = IMAGE, digest: str = DIGEST, repository: str = REPOSITORY) -> tuple[str, str]:
    config = json.dumps({"version": version, "imageDigests": {version: digest}}) + "\n"
    values = f'image:\n  repository: "{repository}"\n'
    return config, values


def record_bytes(commit_id: str, **changes: object) -> bytes:
    record: dict[str, object] = {
        "repository": REPOSITORY,
        "tag": f"metadata/v{IMAGE}",
        "source": commit_id,
        "job_id": 42,
        "conclusion": "success",
        "digest": DIGEST,
    }
    record.update(changes)
    return (json.dumps(record, sort_keys=True) + "\n").encode()


class Lab:
    """All inputs originate in this pytest temp tree; no actual release or estate is read."""

    def __init__(self, base: Path) -> None:
        assert REAL_GIT and REAL_BASH
        self.base = base
        self.home = base / "home"
        self.home.mkdir()
        self.bin = base / "bin"
        self.bin.mkdir()
        self.net_marker = base / "network-attempt"
        self.env = {
            "HOME": str(self.home),
            # Keep stubs first and Python beside its virtual environment so -I finds PyYAML.
            "PATH": os.pathsep.join((str(self.bin), str(Path(sys.executable).parent), "/usr/bin", "/bin")),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "LC_ALL": "C",
        }
        for name in ("gh", "curl", "wget"):
            stub = self.bin / name
            stub.write_text(f'#!/bin/sh\nprintf blocked > "{self.net_marker}"\nexit 97\n')
            stub.chmod(0o700)
        # Deny Git network commands even if an accidental call slips through the CLI.
        guard = self.bin / "git"
        guard.write_text(
            "#!/bin/sh\n"
            'for arg in "$@"; do\n'
            '  case "$arg" in fetch|pull|push|clone|ls-remote) '
            f'printf blocked > "{self.net_marker}"; exit 97;; esac\n'
            "done\n"
            f'exec "{REAL_GIT}" "$@"\n'
        )
        guard.chmod(0o700)
        self.hartland = base / "hartland-repo"
        self.olymp = base / "olymp-repo"
        self.server = base / "server-repo"
        for root in (self.hartland, self.olymp, self.server):
            init(root, self.env)
        self.scripts = self.hartland / "scripts"
        self.scripts.mkdir()
        for name in ("check-veles-pin.sh", "toolchain-lock.py", "check_reader_offline.py"):
            shutil.copyfile(SOURCE / "scripts" / name, self.scripts / name)
        parser = run(
            [str(REAL_GIT), "hash-object", "scripts/toolchain-lock.py"], self.hartland, self.env
        ).stdout.strip()
        assert parser == PARSER_BLOB, "integration fixture must contain the reviewed parser bytes"
        put(self.hartland, "toolchain.lock", lock())
        self.hartland_commit = commit(self.hartland, self.env)
        put(self.server, "gradle/libs.versions.toml", catalog())
        self.server_commit = commit(self.server, self.env)
        run(
            [str(REAL_GIT), "tag", "-a", f"metadata/v{IMAGE}", "-m", "synthetic", self.server_commit],
            self.server,
            self.env,
        )
        for name in ("bp-dsk", "hartland"):
            self.write_estate(name)
        self.olymp_commit = commit(self.olymp, self.env)
        self.record = base / "release-record.json"
        self.set_record()

    def write_estate(
        self, name: str, *, version: str = IMAGE, digest: str = DIGEST, repository: str = REPOSITORY
    ) -> None:
        config, values = estate(version, digest, repository)
        prefix = f"clusters/{name}/apps/metadata"
        put(self.olymp, f"{prefix}/config.json", config)
        put(self.olymp, f"{prefix}/values.yaml", values)

    def set_record(self, **changes: object) -> None:
        data = record_bytes(self.server_commit, **changes)
        self.record.write_bytes(data)
        self.record_hash = hashlib.sha256(data).hexdigest()

    def execute(self, *changes: str) -> subprocess.CompletedProcess[str]:
        args = [
            str(REAL_BASH),
            str(self.scripts / "check-veles-pin.sh"),
            "--offline",
            "--hartland-commit",
            self.hartland_commit,
            "--olymp",
            str(self.olymp),
            "--olymp-commit",
            self.olymp_commit,
            "--server",
            str(self.server),
            "--image-source",
            self.server_commit,
            "--release-record",
            str(self.record),
            "--record-sha256",
            self.record_hash,
        ]
        for pair in changes:
            key, value = pair.split("=", 1)
            pos = args.index(key)
            args[pos + 1] = value
        result = run(args, self.hartland, self.env, check=False)
        assert not self.net_marker.exists(), "offline mode attempted network or a remote client"
        return result


def require_estates(result: subprocess.CompletedProcess[str]) -> None:
    assert "bp-dsk" in result.stdout
    assert "hartland" in result.stdout


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    return Lab(tmp_path)


def test_exact_alignment_without_matching_library_tag(lab: Lab) -> None:
    assert run([str(REAL_GIT), "tag", "--list", f"server-libs/v{IMAGE}"], lab.server, lab.env).stdout == ""
    result = lab.execute()
    assert result.returncode == 0, (result.stdout, result.stderr)
    require_estates(result)
    for key in ("TTR_CORE_REF", "VELES_IMAGE", "VELES_TTR_METADATA", "STRICT_LOAD"):
        assert key in result.stdout


def test_lightweight_metadata_tag_is_peeled(lab: Lab) -> None:
    run([str(REAL_GIT), "tag", "-d", f"metadata/v{IMAGE}"], lab.server, lab.env)
    run([str(REAL_GIT), "tag", f"metadata/v{IMAGE}", lab.server_commit], lab.server, lab.env)
    result = lab.execute()
    assert result.returncode == 0, (result.stdout, result.stderr)
    require_estates(result)


@pytest.mark.parametrize("estate_name", ["bp-dsk", "hartland", "both"])
def test_each_estate_digest_mismatch_is_reported(lab: Lab, estate_name: str) -> None:
    for name in ("bp-dsk", "hartland") if estate_name == "both" else (estate_name,):
        lab.write_estate(name, digest=OTHER_DIGEST)
    lab.olymp_commit = commit(lab.olymp, lab.env, "wrong digest")
    result = lab.execute()
    assert result.returncode == 1, (result.stdout, result.stderr)
    require_estates(result)


@pytest.mark.parametrize("estate_name", ["bp-dsk", "hartland"])
def test_matching_sibling_digest_does_not_override_selected_digest(lab: Lab, estate_name: str) -> None:
    prefix = f"clusters/{estate_name}/apps/metadata/config.json"
    put(lab.olymp, prefix, json.dumps({"version": IMAGE, "imageDigests": {"9.9.9": DIGEST, IMAGE: OTHER_DIGEST}}))
    lab.olymp_commit = commit(lab.olymp, lab.env)
    result = lab.execute()
    assert result.returncode == 1, (result.stdout, result.stderr)
    require_estates(result)


@pytest.mark.parametrize("estate_name", ["bp-dsk", "hartland"])
def test_wrong_image_repository_is_mismatch(lab: Lab, estate_name: str) -> None:
    lab.write_estate(estate_name, repository="ghcr.io/example/not-metadata")
    lab.olymp_commit = commit(lab.olymp, lab.env)
    result = lab.execute()
    assert result.returncode == 1, (result.stdout, result.stderr)
    require_estates(result)


@pytest.mark.parametrize("estate_name", ["bp-dsk", "hartland"])
def test_wrong_selected_version_is_mismatch(lab: Lab, estate_name: str) -> None:
    lab.write_estate(estate_name, version="9.9.9")
    lab.olymp_commit = commit(lab.olymp, lab.env)
    result = lab.execute()
    assert result.returncode == 1, (result.stdout, result.stderr)
    require_estates(result)


@pytest.mark.parametrize("which", ["metadata", "grammar", "both"])
def test_server_catalog_pair_mismatch(lab: Lab, which: str) -> None:
    put(
        lab.server,
        "gradle/libs.versions.toml",
        catalog(
            metadata="7.7.7" if which in ("metadata", "both") else READER,
            grammar="7.7.7" if which in ("grammar", "both") else READER,
        ),
    )
    lab.server_commit = commit(lab.server, lab.env, "different catalog")
    run([str(REAL_GIT), "tag", "-f", f"metadata/v{IMAGE}", lab.server_commit], lab.server, lab.env)
    lab.set_record()
    result = lab.execute()
    assert result.returncode == 1, (result.stdout, result.stderr)


def test_metadata_tag_pointing_to_another_commit_is_mismatch(lab: Lab) -> None:
    put(lab.server, "unrelated.txt", "synthetic\n")
    other = commit(lab.server, lab.env)
    run([str(REAL_GIT), "tag", "-f", f"metadata/v{IMAGE}", other], lab.server, lab.env)
    result = lab.execute()
    assert result.returncode == 1, (result.stdout, result.stderr)


def test_matching_library_tag_cannot_replace_missing_image_tag(lab: Lab) -> None:
    run([str(REAL_GIT), "tag", "-d", f"metadata/v{IMAGE}"], lab.server, lab.env)
    run([str(REAL_GIT), "tag", f"server-libs/v{IMAGE}", lab.server_commit], lab.server, lab.env)
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)


@pytest.mark.parametrize("target", ["--hartland-commit", "--olymp-commit", "--image-source"])
def test_commit_must_be_full_sha_and_exist(lab: Lab, target: str) -> None:
    for value in ("abc123", "0" * 40, "main"):
        result = lab.execute(f"{target}={value}")
        assert result.returncode == 2, (result.stdout, result.stderr)


@pytest.mark.parametrize("missing", ["toolchain.lock", "scripts/toolchain-lock.py"])
def test_missing_committed_lock_or_parser_cannot_fallback(lab: Lab, missing: str) -> None:
    (lab.hartland / missing).unlink()
    lab.hartland_commit = commit(lab.hartland, lab.env, "missing file")
    # Restore a plausible current working-tree file; committed-object checking must still refuse.
    if missing == "toolchain.lock":
        put(lab.hartland, missing, lock())
    else:
        shutil.copyfile(SOURCE / missing, lab.hartland / missing)
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)


def test_wrong_parser_blob_never_executed(lab: Lab) -> None:
    parser = lab.hartland / "scripts/toolchain-lock.py"
    parser.write_text('from pathlib import Path\nPath("parser-executed").write_text("bad")\n')
    lab.hartland_commit = commit(lab.hartland, lab.env, "unreviewed parser")
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)
    assert not (lab.hartland / "parser-executed").exists()


def test_symlink_lock_blob_is_not_accepted(lab: Lab) -> None:
    path = lab.hartland / "toolchain.lock"
    path.unlink()
    path.symlink_to("other.lock")
    put(lab.hartland, "other.lock", lock())
    lab.hartland_commit = commit(lab.hartland, lab.env)
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)


def test_strict_load_false_is_ineligible(lab: Lab) -> None:
    put(lab.hartland, "toolchain.lock", lock(strict=False))
    lab.hartland_commit = commit(lab.hartland, lab.env)
    result = lab.execute()
    assert result.returncode == 1, (result.stdout, result.stderr)


def test_mismatch_and_incomplete_report_both_estates_and_exit_two(lab: Lab) -> None:
    lab.write_estate("bp-dsk", digest=OTHER_DIGEST)
    put(lab.olymp, "clusters/hartland/apps/metadata/config.json", json.dumps({"version": IMAGE}))
    lab.olymp_commit = commit(lab.olymp, lab.env)
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)
    require_estates(result)


def test_output_uses_chosen_commits_after_worktrees_move(lab: Lab) -> None:
    before = lab.execute()
    assert before.returncode == 0, (before.stdout, before.stderr)
    put(lab.hartland, "toolchain.lock", lock(image="8.8.8"))
    commit(lab.hartland, lab.env, "later hartland")
    lab.write_estate("bp-dsk", digest=OTHER_DIGEST)
    commit(lab.olymp, lab.env, "later olymp")
    put(lab.server, "gradle/libs.versions.toml", catalog(grammar="8.8.8"))
    commit(lab.server, lab.env, "later server")
    after = lab.execute()
    assert after.returncode == 0, (after.stdout, after.stderr)
    require_estates(after)
    assert after.stdout == before.stdout


@pytest.mark.parametrize("estate_name", ["bp-dsk", "hartland"])
@pytest.mark.parametrize("filename", ["config.json", "values.yaml"])
def test_missing_estate_blob_reports_incomplete_without_skipping_other(
    lab: Lab, estate_name: str, filename: str
) -> None:
    path = lab.olymp / f"clusters/{estate_name}/apps/metadata/{filename}"
    path.unlink()
    lab.olymp_commit = commit(lab.olymp, lab.env)
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)
    require_estates(result)


def test_olymp_symlink_blob_is_not_a_regular_file(lab: Lab) -> None:
    path = lab.olymp / "clusters/bp-dsk/apps/metadata/config.json"
    path.unlink()
    path.symlink_to("values.yaml")
    lab.olymp_commit = commit(lab.olymp, lab.env)
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)
    require_estates(result)


def test_missing_server_catalog_is_incomplete(lab: Lab) -> None:
    (lab.server / "gradle/libs.versions.toml").unlink()
    lab.server_commit = commit(lab.server, lab.env)
    run([str(REAL_GIT), "tag", "-f", f"metadata/v{IMAGE}", lab.server_commit], lab.server, lab.env)
    lab.set_record()
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)


def test_malformed_server_catalog_is_incomplete(lab: Lab) -> None:
    put(lab.server, "gradle/libs.versions.toml", "[versions\ninvalid")
    lab.server_commit = commit(lab.server, lab.env)
    run([str(REAL_GIT), "tag", "-f", f"metadata/v{IMAGE}", lab.server_commit], lab.server, lab.env)
    lab.set_record()
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)


def test_release_record_hash_mismatch_is_incomplete(lab: Lab) -> None:
    result = lab.execute(f"--record-sha256={'0' * 64}")
    assert result.returncode == 2, (result.stdout, result.stderr)


def test_wrong_well_formed_record_source_is_mismatch(lab: Lab) -> None:
    put(lab.server, "unrelated.txt", "synthetic\n")
    other = commit(lab.server, lab.env)
    lab.set_record(source=other)
    result = lab.execute()
    assert result.returncode == 1, (result.stdout, result.stderr)


def test_missing_release_record_is_incomplete(lab: Lab) -> None:
    lab.record.unlink()
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)


def test_metadata_tag_pointing_to_blob_is_incomplete(lab: Lab) -> None:
    blob = run([str(REAL_GIT), "hash-object", "-w", "gradle/libs.versions.toml"], lab.server, lab.env).stdout.strip()
    run([str(REAL_GIT), "tag", "-f", f"metadata/v{IMAGE}", blob], lab.server, lab.env)
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)


def test_symlink_parser_blob_is_not_accepted(lab: Lab) -> None:
    parser = lab.hartland / "scripts/toolchain-lock.py"
    parser.unlink()
    parser.symlink_to("check_reader_offline.py")
    lab.hartland_commit = commit(lab.hartland, lab.env)
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)


def test_duplicate_estate_config_rejects_but_reports_both(lab: Lab) -> None:
    config = '{"version":"1.2.3","version":"1.2.3","imageDigests":{"1.2.3":"' + DIGEST + '"}}'
    put(lab.olymp, "clusters/bp-dsk/apps/metadata/config.json", config)
    lab.olymp_commit = commit(lab.olymp, lab.env)
    result = lab.execute()
    assert result.returncode == 2, (result.stdout, result.stderr)
    require_estates(result)


def test_wrong_version_and_missing_digest_in_same_estate(lab: Lab) -> None:
    put(lab.olymp, "clusters/bp-dsk/apps/metadata/config.json", '{"version":"9.9.9"}')
    lab.olymp_commit = commit(lab.olymp, lab.env)
    result = lab.execute()
    assert result.returncode == 2
    assert "FAIL bp-dsk version" in result.stdout
    assert "INCOMPLETE bp-dsk selected digest" in result.stdout
    assert "ok hartland digest vs record" in result.stdout


def test_record_mismatch_still_checks_both_digests(lab: Lab) -> None:
    lab.set_record(tag="metadata/v9.9.9", digest=OTHER_DIGEST)
    result = lab.execute()
    assert result.returncode == 1
    assert "FAIL release identity" in result.stdout
    for name in ("bp-dsk", "hartland"):
        assert f"FAIL {name} digest vs record" in result.stdout


def test_missing_record_preserves_catalog_result(lab: Lab) -> None:
    lab.record.unlink()
    result = lab.execute()
    assert result.returncode == 2
    assert "ok source catalog" in result.stdout
    assert "INCOMPLETE release evidence" in result.stdout
