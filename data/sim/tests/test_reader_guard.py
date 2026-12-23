"""Malformed requests must stop before legacy or network access."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]


def executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.parametrize(
    "args",
    [
        ["--offline"],
        ["--offline", "--hartland-commit"],
        ["--offline", "--hartland-commit", "a" * 40],
        ["--offline", "--unknown-option"],
        ["--offine"],
        ["--off-line"],
        ["--offlin"],
        ["--olymp", "unused", "--offline"],
        ["unused", "--offline"],
        ["--offline=1"],
    ],
    ids=[
        "offline-missing-all",
        "offline-missing-value",
        "offline-missing-rest",
        "offline-unknown-option",
        "misspelled-offline",
        "hyphenated-offline",
        "truncated-offline",
        "offline-after-option",
        "offline-after-positional",
        "offline-attached-value",
    ],
)
def test_invalid_dispatch_never_reaches_legacy_or_network(tmp_path: Path, args: list[str]) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("check-veles-pin.sh", "check_reader_offline.py"):
        shutil.copyfile(REPO / "scripts" / name, scripts / name)

    # The legacy shell calls this before gh or git. Its marker makes accidental
    # fallback observable even if legacy subsequently exits non-zero.
    legacy_marker = tmp_path / "legacy-called"
    executable(
        scripts / "toolchain-lock.py",
        "from pathlib import Path\n"
        "import os\n"
        "Path(os.environ['GUARD_LEGACY']).touch()\n"
        "print('VELES_IMAGE=1.2.3')\n"
        "print('VELES_TTR_METADATA=1.2.3')\n",
    )
    # Even on the error path, neither command can perform real network I/O.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    events = tmp_path / "external-commands"
    executable(
        bin_dir / "gh",
        "#!/bin/sh\nprintf '%s\\n' gh >> \"$GUARD_EVENTS\"\nexit 97\n",
    )
    executable(
        bin_dir / "git",
        '#!/bin/sh\nprintf \'%s\\n\' "git $*" >> "$GUARD_EVENTS"\nexit 97\n',
    )
    # Use the same interpreter as pytest, without relying on an ambient venv.
    (bin_dir / "python3").symlink_to(sys.executable)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "GUARD_EVENTS": str(events),
        "GUARD_LEGACY": str(legacy_marker),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        ["/bin/bash", str(scripts / "check-veles-pin.sh"), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    calls = events.read_text(encoding="utf-8").splitlines() if events.exists() else []
    assert result.returncode == 2, "malformed offline intent must fail as incomplete"
    assert not legacy_marker.exists(), "invalid offline invocation fell through to legacy"
    assert not any(line == "gh" for line in calls), "offline invocation called gh"
    fetched = any(line.startswith("git ") and "fetch" in line.split()[1:] for line in calls)
    assert not fetched, "offline invocation fetched"
