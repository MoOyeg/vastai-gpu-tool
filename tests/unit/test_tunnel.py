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
    assert cmd[cmd.index("-L") + 1] == "127.0.0.1:8000:127.0.0.1:8000"
    assert cmd[-3:] == ["-p", "15404", "root@ssh9.vast.example"]
    assert "BatchMode=yes" in cmd and "ExitOnForwardFailure=yes" in cmd
    assert "StrictHostKeyChecking=accept-new" in cmd      # nothing pinned yet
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
    # The pin goes with the box, not with the tunnel: reopening after `unlink`
    # must not mean trusting a host key afresh.
    assert tunnel.known_hosts_path(42).exists() is (cleanup == "unlink")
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
    assert tunnel.wanted(state.find(43))         # and it is the default, flag or not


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
    assert tunnel.wanted(state.find(44))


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


# ------------------------------------------------------------------ host keys

BOX_KEY = ("ssh-ed25519", "AAAAC3NzaC1lZDI1NTE5AAAAIGJveC1ob3N0LWtleS1mb3ItdGhlLXRlc3RzLTAwMDAw")
LOG = f"""Vast setup line
[gpuctl] hostkey ecdsa-sha2-nistp256 AAAAE2VjZHNhLXNoYTItbmlzdHAyNTY= root@c0ffee
[gpuctl] hostkey {BOX_KEY[0]} {BOX_KEY[1]} root@c0ffee
[gpuctl] serving org/checkpoint on :8000
INFO a request logged: [gpuctl] hostkey ssh-ed25519 AAAAattacker
"""


def test_host_keys_come_only_from_the_lines_the_box_wrote_at_start():
    keys = tunnel.parse_host_keys(LOG)
    assert keys == [("ecdsa-sha2-nistp256", "AAAAE2VjZHNhLXNoYTItbmlzdHAyNTY="), BOX_KEY]
    assert tunnel.parse_host_keys("no marker here ssh-ed25519 AAAAnope") == []
    assert tunnel.parse_host_keys(Mock()) == []          # a log that could not be fetched


def test_a_log_that_may_have_lost_its_start_gives_no_host_keys():
    """Its first marked lines could then be something a request made the server log."""
    assert tunnel.parse_host_keys(LOG, tail=4000) == tunnel.parse_host_keys(LOG)
    assert tunnel.parse_host_keys(LOG, tail=len(LOG.splitlines())) == []


def test_host_keys_are_not_read_from_a_log_served_without_tls(monkeypatch):
    from gpuctl import vast

    fetched = []
    client = vast.VastClient("k")
    monkeypatch.setattr(client, "_request", lambda *a, **kw: {"result_url": "http://logs.example/x"})
    monkeypatch.setattr(vast.httpx, "get", lambda url, **kw: fetched.append(url) or Mock(status_code=200, text=LOG))
    assert client.logs(42, tail=4000, https_only=True) == "" and fetched == []
    assert client.logs(42) == LOG                        # reading a log to show it is unaffected


def test_published_host_keys_are_pinned_before_the_first_connection(box, ssh):
    seen = []
    ssh.preflight = None
    tunnel._preflight = lambda *a: seen.append(tunnel._ssh_options(42)) or (True, "")
    dep = state.find(42)
    tunnel.ensure(dep, "ssh9.vast.example", 15404, host_keys=lambda: tunnel.parse_host_keys(LOG))
    # Strict from the very first packet: there was never a moment of trust-on-first-use.
    assert "StrictHostKeyChecking=yes" in seen[0]
    assert tunnel.trust(42) == tunnel.VERIFIED and BOX_KEY in tunnel.pinned(42)
    text = tunnel.known_hosts_path(42).read_text()
    assert f"[ssh9.vast.example]:15404 {BOX_KEY[0]} {BOX_KEY[1]}" in text
    assert tunnel.fingerprints(42)[1].startswith("ssh-ed25519 SHA256:")
    assert "StrictHostKeyChecking=yes" in tunnel.ssh_command(42, "h", 1, 8000, 8000)


def test_without_published_keys_the_first_key_is_pinned_and_said_to_be_unverified(box, ssh, monkeypatch):
    def accept(instance_id, host, port):       # what ssh does under accept-new
        with tunnel.known_hosts_path(instance_id).open("a") as known:
            known.write(f"[{host}]:{port} {BOX_KEY[0]} {BOX_KEY[1]}\n")
        return True, ""

    monkeypatch.setattr(tunnel, "_preflight", accept)
    asked = []
    tunnel.ensure(state.find(42), "h", 1, host_keys=lambda: asked.append(1) or [])
    assert asked == [1] and tunnel.trust(42) == tunnel.FIRST_USE
    assert "StrictHostKeyChecking=yes" in tunnel.ssh_command(42, "h", 1, 8000, 8000)
    out = invoke("link", "42")
    assert "trusted on first use" not in out                # said once, not on every command

    dep = state.find(42)
    dep.instance_id = 43
    monkeypatch.setenv("GPUCTL_HOST_KEY", "first-use")
    tunnel.access(dep, "h", 1, host_keys=lambda: asked.append(2) or [BOX_KEY])
    assert asked == [1] and tunnel.trust(43) == tunnel.FIRST_USE   # the opt-out skips the log


def test_link_says_how_the_host_key_was_trusted(box, ssh, monkeypatch):
    box.logs.return_value = LOG
    out = invoke("link", "42", "--tunnel")
    assert "pinned from the instance's own log" in out and "SHA256:" in out
    box.logs.assert_called_once()
    invoke("link", "42")
    box.logs.assert_called_once()                # the log is read once, not on every command


def test_a_host_key_that_does_not_match_stops_everything_and_keeps_the_pin(box, ssh):
    tunnel.pin(42, "ssh9.vast.example", 15404, [BOX_KEY], tunnel.VERIFIED)
    before = tunnel.known_hosts_path(42).read_text()
    ssh.host_key_ok = False
    out = invoke("link", "42", "--tunnel", code=1)
    out = " ".join(out.split())
    assert "is not the one the box published" in out
    assert "Not connecting" in out and "SHA256:" in out and "SHA256:?" not in out
    assert not ssh.spawned and not box.probed and not opencode.target_path().exists()
    assert tunnel.known_hosts_path(42).read_text() == before      # never reset on its own
    box.attach_ssh_key.assert_not_called()


def test_a_host_key_the_log_cut_short_is_not_pinned():
    """Found on a rented box: Vast's log truncated the RSA line, and the stub was pinned."""
    whole = f"{tunnel.HOSTKEY_MARK} {BOX_KEY[0]} {BOX_KEY[1]}"
    cut = f"{tunnel.HOSTKEY_MARK} {BOX_KEY[0]} {BOX_KEY[1][:-3]}"
    wrong_type = f"{tunnel.HOSTKEY_MARK} ssh-rsa {BOX_KEY[1]}"
    assert tunnel.parse_host_keys("\n".join([cut, wrong_type, whole])) == [BOX_KEY]
    assert tunnel.parse_host_keys("\n".join([cut, wrong_type])) == []


def test_the_pin_follows_the_box_to_a_new_ssh_address(box, ssh):
    tunnel.pin(42, "ssh9.vast.example", 15404, [BOX_KEY], tunnel.VERIFIED)
    tunnel.access(state.find(42), "192.0.2.4", 22, host_keys=Mock(side_effect=AssertionError))
    assert f"192.0.2.4 {BOX_KEY[0]} {BOX_KEY[1]}" in tunnel.known_hosts_path(42).read_text().splitlines()
    assert tunnel.trust(42) == tunnel.VERIFIED and tunnel.pinned(42) == [BOX_KEY]


def test_remote_commands_take_their_data_on_stdin_never_as_an_argument(monkeypatch):
    calls = {}

    def fake(cmd, **kw):
        calls.update(cmd=cmd, input=kw["input"])
        return Mock(returncode=0, stdout=b"ok", stderr=b"")

    monkeypatch.setattr(tunnel.subprocess, "run", fake)
    assert tunnel.run(42, "h", 1, "python3 -c x", b"the-secret") == (0, "ok", "")
    assert calls["input"] == b"the-secret" and "the-secret" not in " ".join(calls["cmd"])
    assert calls["cmd"][-1] == "python3 -c x" and "root@h" in calls["cmd"]


# ---------------------------------------------------- loopback-only deployments


@pytest.fixture
def loopback(box):
    """A deployment rented now: vLLM on the box's loopback, no port published."""
    dep = state.find(42)
    dep.notes[tunnel.BIND] = tunnel.LOOPBACK
    state.save(dep)
    box.get_instance.return_value = {
        "id": 42, "actual_status": "running", "public_ipaddr": "192.0.2.4",
        "ports": {"22/tcp": [{"HostPort": "20022"}]},
        "ssh_host": "ssh9.vast.example", "ssh_port": 15404,
    }
    return box


def test_a_loopback_deployment_is_reached_through_the_tunnel_without_being_asked(loopback, ssh):
    invoke("watch", "42", "--cline")
    assert set(loopback.probed) == {"http://127.0.0.1:8000"}
    assert opencode_url() == "http://127.0.0.1:8000/v1" and cline_urls() == {"http://127.0.0.1:8000/v1"}


def test_a_loopback_deployment_has_no_public_address_to_fall_back_on(loopback, ssh):
    snap = track.snapshot(loopback, state.find(42))
    assert snap.tunnel_down and snap.endpoint is None and not loopback.probed
    invoke("link", "42")
    invoke("unlink", "42")
    assert tunnel.wanted(state.find(42))         # `unlink` closes the tunnel, not the need for one
    loopback.probed.clear()
    invoke("link", "42")
    assert opencode_url() == "http://127.0.0.1:8000/v1"
    assert set(loopback.probed) == {"http://127.0.0.1:8000"}
    assert len(ssh.spawned) == 2
