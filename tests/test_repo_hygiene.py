"""Guards for what must never end up in git: secrets, data, warehouses, unpinned dependencies."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(
    r"(^|/)\.env$|\.duckdb(\.wal)?$|\.parquet$|\.jsonl$|^data/|^reports/|^dbt/(target|logs)/|^\.venv/"
)
SECRET = re.compile(r"sk-[A-Za-z0-9_-]{16,}|sk-ant-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}")


def _tracked_files() -> list[str]:
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line]


def test_no_generated_artifacts_or_env_files_are_tracked():
    offenders = [f for f in _tracked_files() if FORBIDDEN.search(f)]
    assert offenders == []


def test_no_secrets_in_tracked_text_files():
    offenders = []
    for name in _tracked_files():
        path = REPO_ROOT / name
        if path.suffix in {".png", ".jpg", ".gif"} or not path.is_file():
            continue
        if SECRET.search(path.read_text(errors="ignore")):
            offenders.append(name)
    assert offenders == []


def test_every_dependency_is_pinned():
    for lock in ("requirements.in", "requirements.txt"):
        for line in (REPO_ROOT / lock).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line and not line.startswith("-"):
                assert re.match(r"^[A-Za-z0-9_.\-\[\]]+==[^=\s]+", line), f"{lock}: {line}"
