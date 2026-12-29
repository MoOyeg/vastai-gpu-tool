"""Local integration tests: real processes on loopback, nothing beyond this machine.

The gateway under test runs as its own process, exactly as on a box. By
default the sshd it supervises is the stand-in in bin/sshd, so these tests
need nothing installed and open no SSH port. test_share_sshd.py swaps in the
real sshd and skips where there is none.
"""
import os
from pathlib import Path

import pytest

FAKE_SSHD = str(Path(__file__).parent / "bin" / "sshd")


def pytest_collection_modifyitems(items):
    for item in items:
        if "integration" in Path(str(item.fspath)).parts:
            item.add_marker(pytest.mark.integration)


@pytest.fixture(autouse=True)
def stand_in_sshd(monkeypatch):
    monkeypatch.setenv("GPUCTL_GATE_SSHD", FAKE_SSHD)
    # A temporary directory sits under a world-writable one, which sshd's
    # StrictModes refuses; /opt/gpuctl on a box does not.
    monkeypatch.setenv("GPUCTL_GATE_SSHD_STRICT", "no")
    monkeypatch.setenv("GPUCTL_GATE_SSH_LISTEN", "127.0.0.1")
    os.chmod(FAKE_SSHD, 0o755)
