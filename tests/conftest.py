"""Keep every test off the developer's real config, state and recipe dirs."""
import importlib
import os

import pytest


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUCTL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("GPUCTL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("GPUCTL_RECIPES_DIR", raising=False)
    from gpuctl import config, recipes, state
    importlib.reload(config)
    importlib.reload(state)
    importlib.reload(recipes)
    yield
    recipes.all_recipes.cache_clear()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Nothing in the suite may touch the network.

    Without this, a phase-machine test that resolves an endpoint will really try
    to connect to it and sit there for the full timeout. Tests that need a
    serving probe override this with their own monkeypatch.
    """
    from gpuctl import health, track

    def refuse(*_a, **_k):
        return health.Probe(False, False, [], "stubbed: no network in tests")

    monkeypatch.setattr(track, "probe", refuse)
    monkeypatch.setattr(health, "probe", refuse)


@pytest.fixture
def recipe_dir(tmp_path, monkeypatch):
    """A custom recipe directory on the search path."""
    d = tmp_path / "recipes.custom"
    d.mkdir()
    monkeypatch.setenv("GPUCTL_RECIPES_DIR", str(d))
    from gpuctl import recipes
    recipes.all_recipes.cache_clear()
    return d


class FakeSsh:
    """One machine's worth of ssh: which keys the box accepts, what is running."""

    def __init__(self, monkeypatch, tmp_path):
        from gpuctl import tunnel

        self.authorised = True
        self.host_key_ok = True
        self.running: dict[int, int] = {}   # supervisor pid -> local port
        self.spawned: list[tuple] = []
        self.killed: list[int] = []
        self.preflights = 0
        self.next_pid = 5000
        monkeypatch.setattr(tunnel, "_preflight", self.preflight)
        monkeypatch.setattr(tunnel, "_spawn", self.spawn)
        monkeypatch.setattr(tunnel, "_listening", lambda port: port in self.running.values())
        monkeypatch.setattr(tunnel, "_is_supervisor", lambda pid: pid in self.running)
        monkeypatch.setattr(tunnel, "_kill", self.kill)
        monkeypatch.setattr(tunnel, "_free_port", lambda preferred: next(p for p in preferred if p))
        monkeypatch.setattr(tunnel.shutil, "which", lambda name: "/usr/bin/ssh")
        monkeypatch.setattr(tunnel.time, "sleep", lambda s: None)
        monkeypatch.setattr(tunnel, "RETRY_SECONDS", 0)
        home = tmp_path / "home"
        (home / ".ssh").mkdir(parents=True)
        (home / ".ssh" / "id_ecdsa.pub").write_text("ecdsa-sha2-nistp256 AAAAbody someone@laptop\n")
        monkeypatch.setattr(tunnel.Path, "home", lambda: home)
        monkeypatch.delenv("GPUCTL_SSH_KEY", raising=False)

    def preflight(self, instance_id, host, port):
        self.preflights += 1
        if not self.host_key_ok:
            return False, "Host key verification failed."
        return (True, "") if self.authorised else (False, "root@host: Permission denied (publickey).")

    def spawn(self, instance_id, host, port, local_port, remote_port):
        self.next_pid += 1
        self.running[self.next_pid] = local_port
        self.spawned.append((instance_id, host, port, local_port, remote_port))
        return self.next_pid

    def kill(self, pid):
        self.killed.append(pid)
        self.running.pop(pid, None)


@pytest.fixture
def ssh(monkeypatch, tmp_path):
    """No test runs ssh: this stands in for one machine's worth of it."""
    return FakeSsh(monkeypatch, tmp_path)
