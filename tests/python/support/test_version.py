"""Tests for the packaging version script."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unittest]
VERSION_SCRIPT = Path(__file__).resolve().parents[3] / "version.py"


@pytest.mark.parametrize("git_describe", [False, True])
def test_print_version_without_git(tmp_path, git_describe):
    command = [sys.executable, str(VERSION_SCRIPT), "--print-version"]
    if git_describe:
        command.append("--git-describe")
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env={**os.environ, "PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == runpy.run_path(str(VERSION_SCRIPT))["__version__"]
    if not git_describe:
        assert result.stderr == ""
