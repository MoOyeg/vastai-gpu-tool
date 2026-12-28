"""The ssh tunnel: clients on localhost, and the serving key off the public port.

No test here runs ssh or opens a socket. The four functions that touch the
outside world (`_preflight`, `_spawn`, `_listening`, `_is_supervisor`) are
replaced by a small fake that behaves like one detached supervisor.
"""
import time
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from gpuctl import cli, cline, health, opencode, state, track, tunnel

PUBLIC = "http://192.0.2.4:34100"


class FakeSsh:
    """One machine's worth of ssh: which keys the box accepts, what is running."""

    def __init__(self, monkeypatch, tmp_path):
        self.authorised = True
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
    return FakeSsh(monkeypatch, tmp_path)


@pytest.fixture
def box(monkeypatch, tmp_path, ssh):
    """A serving deployment, and a record of every URL that was sent the key."""
    monkeypatch.setenv("GPUCTL_CLINE_DIR", str(tmp_path / "cline"))
    dep = state.Deployment(42, "build-a", "org/checkpoint", "fallback", 3, 8000,
                           "test-serving-key", time.time(), 1, 0.50)
    state.save(dep)
    client = Mock()
    client.get_instance.return_value = {
        "id": 42, "actual_status": "running", "public_ipaddr": "192.0.2.4",
        "ports": {"8000/tcp": [{"HostPort": "34100"}]},
        "ssh_host": "ssh9.vast.example", "ssh_port": 15404,
    }
    probed: list[str] = []

    def probe(endpoint, key, **kw):
        probed.append(endpoint)
        return health.Probe(True, True, ["served"], "ok", {"served": 16384})

    monkeypatch.setattr(cli, "_client", lambda: nullcontext(client))
    monkeypatch.setattr(opencode, "OPENCODE_GLOBAL_CONFIG", tmp_path / "opencode.json")
    monkeypatch.setattr(track, "probe", probe)
    client.probed = probed
    return client


def invoke(*args, code=0):
    result = CliRunner().invoke(cli.app, list(args))
    assert result.exit_code == code, (result.output, result.exception)
    assert "test-serving-key" not in result.output
    return result.output


def opencode_url():
    return cline.read(opencode.target_path())["provider"]["vast-42"]["options"]["baseURL"]


def cline_urls():
    root = cline.data_dir()
    return {
        cline.read(root / cline.STATE)["openAiBaseUrl"],
        cline.read(root / cline.PROVIDERS)["providers"][cline.PROVIDER]["settings"]["baseUrl"],
        cline.read(root / cline.MODELS)["providers"][cline.PROVIDER]["provider"]["baseUrl"],
    }


# ------------------------------------------------------------------- the module


def test_ssh_command_binds_loopback_and_pins_the_host_key_per_deployment(monkeypatch):
    monkeypatch.delenv("GPUCTL_SSH_KEY", raising=False)
    cmd = tunnel.ssh_command(42, "ssh9.vast.example", 15404, 8000, 8000)
    assert cmd[0] == "ssh" and "-N" in cmd
    assert cmd[cmd.index("-L") + 1] == "127.0.0.1:8000:localhost:8000"
    assert cmd[-3:] == ["-p", "15404", "root@ssh9.vast.example"]
    assert "BatchMode=yes" in cmd and "ExitOnForwardFailure=yes" in cmd
    assert f"UserKnownHostsFile={tunnel.known_hosts_path(42)}" in cmd
    assert "-i" not in cmd


def test_ssh_command_honours_an_explicit_key(monkeypatch):
    monkeypatch.setenv("GPUCTL_SSH_KEY", "/keys/vast")
    cmd = tunnel.ssh_command(42, "h", 1, 8000, 8000)
    assert cmd[cmd.index("-i") + 1] == "/keys/vast"
    assert "IdentitiesOnly=yes" in cmd


def test_public_key_is_sent_without_its_comment(ssh):
    path, key = tunnel.public_key()
    assert path.name == "id_ecdsa.pub"
    assert key == "ecdsa-sha2-nistp256 AAAAbody"


def test_ensure_is_idempotent(box, ssh):
    dep = state.find(42)
    assert tunnel.ensure(dep, "h", 1) == "http://127.0.0.1:8000"
    assert tunnel.ensure(dep, "h", 1) == "http://127.0.0.1:8000"
    assert len(ssh.spawned) == 1
    assert state.find(42).notes["tunnel"]["local_port"] == 8000


def test_ensure_restarts_when_the_ssh_address_moves(box, ssh):
    dep = state.find(42)
    tunnel.ensure(dep, "h", 1)
    tunnel.ensure(dep, "h", 2)
    assert [s[2] for s in ssh.spawned] == [1, 2]
    assert len(ssh.killed) == 1 and len(ssh.running) == 1


def test_refused_key_is_attached_once_then_retried(box, ssh):
    ssh.authorised = False
    attached = []

    def attach(key):
        attached.append(key)
        ssh.authorised = True

    dep = state.find(42)
    assert tunnel.ensure(dep, "h", 1, attach=attach) == "http://127.0.0.1:8000"
    assert attached == ["ecdsa-sha2-nistp256 AAAAbody"]
    assert state.find(42).notes["tunnel"]["key_attached"] is True


def test_refusal_with_nothing_to_attach_is_fatal(box, ssh):
    ssh.authorised = False
    with pytest.raises(tunnel.TunnelError) as exc:
        tunnel.ensure(state.find(42), "h", 1, attach=None)
    assert exc.value.fatal
    assert not ssh.spawned


def test_refusal_after_attaching_is_fatal_and_does_not_attach_again(box, ssh, monkeypatch):
    ssh.authorised = False
    monkeypatch.setattr(tunnel, "KEY_SETTLE_TIMEOUT", 0)
    attach = Mock()
    dep = state.find(42)
    for _ in range(2):
        with pytest.raises(tunnel.TunnelError) as exc:
            tunnel.ensure(dep, "h", 1, attach=attach)
        assert exc.value.fatal
    attach.assert_called_once()


def test_other_ssh_failures_are_worth_retrying(box, ssh, monkeypatch):
    monkeypatch.setattr(tunnel, "_preflight", lambda *a: (False, "Connection refused"))
    with pytest.raises(tunnel.TunnelError) as exc:
        tunnel.ensure(state.find(42), "h", 1)
    assert not exc.value.fatal and "Connection refused" in str(exc.value)


def test_supervisor_exits_when_replaced_or_untracked(box, monkeypatch):
    runs = []

    class Ssh:
        def __init__(self, cmd, **kw):
            runs.append(cmd)

        def wait(self):
            return 255

        def poll(self):
            return 255

    monkeypatch.setattr(tunnel.subprocess, "Popen", Ssh)
    monkeypatch.setattr(tunnel.signal, "signal", lambda *a: None)
    monkeypatch.setattr(tunnel.time, "sleep", lambda s: None)
    monkeypatch.setattr(tunnel.os, "getpid", lambda: 777)

    dep = state.find(42)
    dep.notes["tunnel"] = {"pid": 778}          # someone else owns the tunnel now
    state.save(dep)
    tunnel.supervise(42, "h", 1, 8000, 8000)
    assert len(runs) == 1                        # connected once, did not reconnect

    runs.clear()
    dep.close("manual")
    state.save(dep)
    tunnel.supervise(42, "h", 1, 8000, 8000)
    assert len(runs) == 1


# ---------------------------------------------------------------------- the CLI


def test_link_tunnel_points_both_clients_at_localhost(box, ssh):
    out = invoke("link", "42", "--tunnel", "--cline")
    assert "127.0.0.1:8000" in out
    assert opencode_url() == "http://127.0.0.1:8000/v1"
    assert cline_urls() == {"http://127.0.0.1:8000/v1"}
    assert ssh.spawned == [(42, "ssh9.vast.example", 15404, 8000, 8000)]
    # The serving key only ever went down the tunnel.
    assert box.probed and set(box.probed) == {"http://127.0.0.1:8000"}
    assert state.find(42).endpoint == "http://127.0.0.1:8000"


def test_link_tunnel_moves_an_existing_cline_link_without_being_asked(box, ssh):
    invoke("link", "42", "--cline")
    assert opencode_url() == PUBLIC + "/v1" and cline_urls() == {PUBLIC + "/v1"}
    invoke("link", "42", "--tunnel")
    assert opencode_url() == "http://127.0.0.1:8000/v1"
    assert cline_urls() == {"http://127.0.0.1:8000/v1"}


def test_plain_link_keeps_the_tunnel_and_reopens_a_dead_one(box, ssh):
    invoke("link", "42", "--tunnel", "--cline")
    ssh.running.clear()                          # supervisor died, e.g. a reboot
    box.probed.clear()
    invoke("link", "42")
    assert len(ssh.spawned) == 2
    assert opencode_url() == "http://127.0.0.1:8000/v1"
    assert cline_urls() == {"http://127.0.0.1:8000/v1"}
    assert PUBLIC not in box.probed


def test_link_attaches_a_key_when_the_box_refuses_ours(box, ssh):
    ssh.authorised = False
    box.attach_ssh_key.side_effect = lambda *a: setattr(ssh, "authorised", True)
    out = invoke("link", "42", "--tunnel")
    box.attach_ssh_key.assert_called_once_with(42, "ecdsa-sha2-nistp256 AAAAbody")
    assert "this instance only" in out
    assert opencode_url() == "http://127.0.0.1:8000/v1"


def test_link_tunnel_fails_cleanly_when_ssh_cannot_connect(box, ssh, monkeypatch):
    monkeypatch.setattr(tunnel, "_preflight", lambda *a: (False, "Connection refused"))
    out = invoke("link", "42", "--tunnel", code=1)
    assert "Connection refused" in out
    assert not opencode.target_path().exists()
    assert not box.probed                        # no fallback to the public port


@pytest.mark.parametrize("cleanup", ["unlink", "down", "reap"])
def test_cleanup_closes_the_tunnel_and_restores_cline(box, ssh, cleanup):
    root = cline.data_dir()
    cline.write(root / cline.STATE, {"actModeApiProvider": "other"})
    invoke("link", "42", "--tunnel", "--cline")
    pid = state.find(42).notes["tunnel"]["pid"]
    if cleanup == "reap":
        dep = state.find(42)
        dep.created_at -= 7200
        state.save(dep)
        invoke("reap", "--yes")
    elif cleanup == "down":
        invoke("down", "42", "--yes")
    else:
        invoke("unlink", "42")
    assert ssh.killed == [pid] and not ssh.running
    assert "tunnel" not in state.find(42, include_destroyed=True).notes
    assert not tunnel.known_hosts_path(42).exists()
    assert cline.read(root / cline.STATE) == {"actModeApiProvider": "other"}
    assert "vast-42" not in cline.read(opencode.target_path()).get("provider", {})


def test_unlink_returns_the_deployment_to_the_public_address(box, ssh):
    invoke("link", "42", "--tunnel")
    invoke("unlink", "42")
    invoke("link", "42")
    assert opencode_url() == PUBLIC + "/v1"
    assert len(ssh.spawned) == 1


def test_watch_opens_a_wanted_tunnel_before_it_probes(box, ssh):
    dep = state.find(42)
    tunnel.want(dep)                             # what `up --tunnel` records at rent time
    state.save(dep)
    invoke("watch", "42", "--cline")
    assert set(box.probed) == {"http://127.0.0.1:8000"}
    assert opencode_url() == "http://127.0.0.1:8000/v1"
    assert cline_urls() == {"http://127.0.0.1:8000/v1"}


def test_watch_stops_on_a_key_it_cannot_fix_and_says_the_box_is_billing(box, ssh):
    dep = state.find(42)
    tunnel.want(dep)
    state.save(dep)
    ssh.authorised = False
    box.attach_ssh_key.side_effect = cli.VastError("no such instance")
    out = invoke("watch", "42", code=1)
    assert "still running and billing" in out
    assert not box.probed
    box.destroy_instance.assert_not_called()


def test_up_tunnel_records_the_intent_at_rent_time(box, ssh, monkeypatch):
    def rent(*a, **k):
        return state.Deployment(43, "build-a", "org/checkpoint", "x", 3, 8000,
                                "test-serving-key", time.time(), 1, 0.50)

    offer = {"id": 3, "dph_total": 0.5, "num_gpus": 2, "gpu_name": "RTX 3090"}
    monkeypatch.setattr(cli.provision, "search", lambda *a, **k: [offer])
    monkeypatch.setattr(cli.provision, "launch", rent)
    invoke("up", "build-a", "--tunnel", "--yes", "--no-watch")
    assert tunnel.wanted(state.find(43))
    assert not ssh.spawned and not box.probed    # nothing to connect to yet

    invoke("up", "build-a", "--yes", "--no-watch")
    assert not tunnel.wanted(state.find(43))     # and it is opt-in


def test_launch_tunnel_records_the_intent_at_rent_time(box, ssh, monkeypatch):
    from types import SimpleNamespace

    offer = {"id": 3, "dph_total": 0.5, "num_gpus": 2, "gpu_name": "RTX 3090"}
    fit = SimpleNamespace(offer=offer, num_gpus=2, gpu_name="RTX 3090", vram_gib=48.0,
                          parallel="TP=2", max_context=32768, est_tokps=30.0, dph=0.5)
    monkeypatch.setattr(cli.planner, "fetch_market", lambda c: [offer])
    monkeypatch.setattr(cli.planner, "fit_model", lambda *a, **k: [fit])
    monkeypatch.setattr(cli, "_recipe_for", lambda *a, **k: cli.recipe_mod.get("build-a"))
    monkeypatch.setattr(cli.provision, "launch", lambda *a, **k: state.Deployment(
        44, "llama70b", "org/checkpoint", "x", 3, 8000, "test-serving-key", time.time(), 1, 0.50))
    invoke("launch", "llama70b", "--tunnel", "--yes", "--no-watch")
    assert tunnel.wanted(state.find(44))
    assert not ssh.spawned and not box.probed

    invoke("launch", "llama70b", "--yes", "--no-watch")
    assert not tunnel.wanted(state.find(44))


@pytest.mark.parametrize("command,target", [("up", "build-a"), ("launch", "llama70b"), ("watch", "42")])
def test_tunnel_needs_ssh_before_anything_is_rented_or_changed(box, monkeypatch, command, target):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    out = invoke(command, target, "--tunnel", "--yes" if command != "watch" else "--no-reap", code=1)
    assert "ssh" in out
    assert not box.mock_calls
    assert not tunnel.wanted(state.find(42))


def test_watch_tunnel_opens_one_before_the_first_probe(box, ssh):
    invoke("watch", "42", "--tunnel", "--cline")
    assert set(box.probed) == {"http://127.0.0.1:8000"}
    assert opencode_url() == "http://127.0.0.1:8000/v1"
    assert cline_urls() == {"http://127.0.0.1:8000/v1"}


def test_watch_tunnel_moves_a_publicly_linked_deployment(box, ssh):
    invoke("link", "42", "--cline", "--config", str(opencode.target_path()))
    assert opencode_url() == PUBLIC + "/v1" and cline_urls() == {PUBLIC + "/v1"}
    box.probed.clear()
    out = invoke("watch", "42", "--tunnel")       # Cline follows without --cline
    assert "opencode configured" in out
    assert opencode_url() == "http://127.0.0.1:8000/v1"
    assert cline_urls() == {"http://127.0.0.1:8000/v1"}
    assert set(box.probed) == {"http://127.0.0.1:8000"}
    assert state.find(42).endpoint == "http://127.0.0.1:8000"


def test_watch_relinks_when_the_tunnel_returns_on_another_port(box, ssh, monkeypatch):
    invoke("link", "42", "--tunnel", "--cline")
    ssh.running.clear()                          # supervisor gone, and 8000 now taken
    monkeypatch.setattr(tunnel, "_free_port", lambda preferred: 8011)
    invoke("watch", "42")
    assert opencode_url() == "http://127.0.0.1:8011/v1"
    assert cline_urls() == {"http://127.0.0.1:8011/v1"}


def test_watch_leaves_a_linked_deployment_alone_when_nothing_moved(box, ssh):
    invoke("link", "42", "--tunnel")
    before = opencode.target_path().stat().st_mtime_ns
    spawned = len(ssh.spawned)
    out = invoke("watch", "42", "--tunnel")
    assert "opencode configured" not in out
    assert opencode.target_path().stat().st_mtime_ns == before
    assert len(ssh.spawned) == spawned


# ------------------------------------------------------------ phases and stalls


def test_a_down_tunnel_means_no_probe_and_no_stall_for_a_box_that_served(box, ssh, monkeypatch):
    dep = state.find(42)
    dep.served_at = time.time() - 7200
    dep.progress_at = time.time() - 7200          # long past every stall threshold
    tunnel.want(dep)
    state.save(dep)
    dep.progress_marker = track.progress_marker(box.get_instance.return_value, track.Phase.RUNNING)
    state.save(dep)
    snap = track.snapshot(box, dep)
    assert snap.tunnel_down and snap.phase is track.Phase.RUNNING
    assert "tunnel" in snap.detail
    assert snap.endpoint is None and not box.probed


def test_a_down_tunnel_does_not_hide_a_box_that_never_served(box, ssh):
    dep = state.find(42)
    tunnel.want(dep)
    dep.progress_marker = track.progress_marker(box.get_instance.return_value, track.Phase.RUNNING)
    dep.progress_at = time.time() - 7200
    state.save(dep)
    box.logs.return_value = ""
    snap = track.snapshot(box, dep)
    assert snap.phase is track.Phase.STALLED
