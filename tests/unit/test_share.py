"""`gpuctl share`, end to end with nothing mocked that decides access.

The CLI tests drive the real command against a real gateway: the "box" is a
temporary directory holding the gateway and an authorized_keys file, reached by
running the very command gpuctl would send over ssh, here in a local shell. A
stand-in model server behind it accepts only the owner's serving key, and a
fake Vast keeps the list of attached keys. Whether a share works is therefore
decided by the same code that decides it on a rented machine.

The script tests run what is handed to the other machine against a stand-in
`ssh`, in a HOME of its own.
"""
import base64
import gzip
import json
import os
import re
import shutil
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from gpuctl import cli, cline, gate, health, opencode, share, state, track, tunnel

OWNER_KEY = "test-serving-key"
PRIVATE = "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAAfake\n-----END OPENSSH PRIVATE KEY-----\n"
HOST_BLOB = base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00 " + b"h" * 32).decode()
HOST_KEY = f"[ssh9.vast.example]:15404 ssh-ed25519 {HOST_BLOB}"
OWNER_LINE = "ecdsa-sha2-nistp256 AAAAE2owner"

# Stands in for ssh on the other machine: records every call, holds a "control
# master" as a marker file, and fails the way ssh does when a marker says so.
FAKE_SSH = r"""#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FAKE_LOG"
case " $* " in
  *" -O check "*) [ -f "$FAKE_STATE/master" ]; exit $? ;;
  *" -O exit "*) rm -f "$FAKE_STATE/master"; exit 0 ;;
esac
[ -f "$FAKE_STATE/bad-host-key" ] && { echo "Host key verification failed." >&2; exit 255; }
[ -f "$FAKE_STATE/denied" ] && { echo "root@box: Permission denied (publickey)." >&2; exit 255; }
[ -f "$FAKE_STATE/closed" ] && { echo "ssh: connect to host box port 22: Connection refused" >&2; exit 255; }
[ -f "$FAKE_STATE/port-taken" ] && { echo "bind: Address already in use" >&2; exit 255; }
touch "$FAKE_STATE/master"
"""


def pause(seconds):
    """A real wait: the `ssh` fixture turns time.sleep into a no-op."""
    threading.Event().wait(seconds)


def free_port():
    import socket
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def block(model="served", key="share-token"):
    return opencode.provider_block(
        display_name="Vast test (42)", endpoint="http://127.0.0.1:8000",
        serve_key=key, model_id=model, context_len=16384, max_output=4096)


def script(with_cline=False, **over):
    args = dict(instance_id=42, share_id="s1234567", label="2x RTX 3090",
                ssh_host="ssh9.vast.example", ssh_port=15404, remote_port=8001, local_port=8000,
                private_key=PRIVATE, known_hosts=[HOST_KEY], block=block(), model_id="served",
                with_cline=with_cline, expires="2030-01-01T00:00:00Z")
    args.update(over)
    return share.build_script(**args)


# ------------------------------------------------------------------ the pieces


@pytest.mark.parametrize("text,seconds", [("30m", 1800), ("8h", 28800), ("7d", 604800),
                                          ("90s", 90), (" 2W ", 1209600), ("1.5h", 5400)])
def test_durations(text, seconds):
    assert share.parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "8", "h", "8 hours", "-1h", "0m", "30s", "366d", "1e9h",
                                  "8h; rm -rf /", "nan"])
def test_a_bad_duration_is_refused_with_the_way_to_write_one(text):
    with pytest.raises(share.ShareError, match="30m|at least a minute|365d"):
        share.parse_duration(text)


def test_the_share_sshd_allows_one_forward_and_nothing_else(tmp_path):
    """The whole policy for a share's SSH session, said once, for every key."""
    store = gate.Store(str(tmp_path))
    text = gate.sshd_config_text(store, {"ssh_port": 8003, "listen_port": 8001})
    lines = text.splitlines()
    for wanted in ("Port 8003", "AllowTcpForwarding local", "PermitOpen 127.0.0.1:8001",
                   "AllowStreamLocalForwarding no", "AllowAgentForwarding no", "GatewayPorts no",
                   "X11Forwarding no", "PermitTunnel no", "PermitTTY no", "ForceCommand /bin/false",
                   "PasswordAuthentication no", "AuthenticationMethods publickey",
                   f"AuthorizedKeysFile {tmp_path}/share_keys", f"HostKey {tmp_path}/ssh_host_ed25519_key"):
        assert wanted in lines, wanted
    # Its files are its own: nothing of the box's sshd is named.
    assert "/etc/ssh" not in text and "/root/.ssh" not in text
    line = gate.key_line({"id": "s0000001", "pubkey": "ssh-ed25519 AAAA"}, 8001)
    assert line == ('restrict,port-forwarding,permitopen="127.0.0.1:8001",command="/bin/false" '
                    'ssh-ed25519 AAAA s0000001')


def test_credentials_are_fresh_random_and_never_look_like_an_instance_id():
    ids = {share.new_share_id() for _ in range(200)}
    tokens = {share.new_token() for _ in range(200)}
    assert len(ids) == len(tokens) == 200
    assert all(re.fullmatch(r"s[0-9a-f]{7}", i) and gate.ID_RE.match(i) for i in ids)
    assert all(len(t) >= 43 and t.startswith("gps-") for t in tokens)
    private, public = share.new_keypair()
    assert "PRIVATE KEY" in private and public.startswith("ssh-ed25519 ")
    assert len(public.split()) == 2 and gate.KEY_RE.match(public)
    assert share.new_keypair()[1] != public


def test_names_and_hosts_are_validated():
    assert share.check_name("laptop-2.home") == "laptop-2.home"
    for bad in ("", "-x", "a b", "x" * 33, "a/b", "a;b"):
        with pytest.raises(share.ShareError):
            share.check_name(bad)
    assert share.check_host("me@laptop") == "me@laptop"
    for bad in ("", "-oProxyCommand=evil", "a b", "a;b", "$(x)"):
        with pytest.raises(share.ShareError):
            share.check_host(bad)


def test_a_credential_file_is_private_from_creation_and_never_replaces_another(tmp_path):
    path = tmp_path / "share.sh"
    share.write_private(path, "secret")
    assert path.read_text() == "secret" and stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(share.ShareError, match="already exists"):
        share.write_private(path, "other")
    assert path.read_text() == "secret"
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(share.ShareError, match="already exists"):
        share.write_private(link, "x")
    with pytest.raises(share.ShareError, match="not a directory"):
        share.write_private(tmp_path / "missing" / "x", "x")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["link", "share.sh"]   # no temp file left


def test_install_sends_the_script_on_stdin_and_nothing_secret_as_an_argument(tmp_path, monkeypatch):
    fake = tmp_path / "ssh"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$OUT/argv"\ncat > "$OUT/stdin"\necho installed\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("OUT", str(tmp_path))
    assert share.install_to("me@laptop", "the script with a secret") == (0, "installed\n")
    assert (tmp_path / "stdin").read_text() == "the script with a secret"
    argv = (tmp_path / "argv").read_text()
    assert "secret" not in argv and argv.splitlines()[-3:] == ["--", "me@laptop", "bash -s"]


def test_nothing_asks_the_network_for_a_host_key():
    for module in (share, tunnel, cli):
        assert "keyscan" not in Path(module.__file__).read_text()


@pytest.mark.parametrize("with_cline", [False, True])
def test_script_is_valid_bash_and_the_one_liner_decodes_to_it(with_cline):
    text = script(with_cline)
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    line = share.one_liner(text)
    assert "\n" not in line and line.endswith("| base64 --decode | gunzip | bash")
    assert gzip.decompress(base64.b64decode(line.split()[1])).decode() == text
    assert "share-token" not in line and "PRIVATE KEY" not in line
    assert ("GPUCTL_CLINE_PY" in text) is with_cline
    assert "StrictHostKeyChecking=yes" in text and "accept-new" not in text


def test_a_value_cannot_end_a_heredoc_early():
    with pytest.raises(share.ShareError, match="reserved marker"):
        script(private_key="x\nGPUCTL_KEY\ntouch /tmp/owned\n")
    with pytest.raises(share.ShareError, match="ssh host"):
        script(ssh_host="box; touch /tmp/owned")
    with pytest.raises(share.ShareError, match="reserved marker"):
        share.public_script(instance_id=42, share_id="s1", label="x", url="https://192.0.2.4:1/v1",
                            token="t", model_id="m", cert="x\nGPUCTL_CA\ntouch /tmp/owned")


def test_a_script_is_never_built_without_a_host_key_to_check():
    for bad in ([], ["[h]:1 not-a-key"]):
        with pytest.raises(share.ShareError, match="no host key"):
            script(known_hosts=bad)
    with pytest.raises(share.ShareError, match="ssh user"):
        script(ssh_user="root; rm -rf /")
    assert "SSH_USER=root" in script() and '"$SSH_USER@$SSH_HOST"' in script()


def test_reading_the_gateway_never_installs_or_changes_anything(tmp_path):
    """`--status` runs the copy on the box as it is, or says there is none."""
    home = tmp_path / "gate"
    env = dict(os.environ, GPUCTL_GATE_DIR=str(home))
    client = share.GateClient(lambda command, data: (lambda d: (
        d.returncode, d.stdout.decode(), d.stderr.decode()))(
        subprocess.run(["bash", "-c", command], input=data, env=env, capture_output=True)))
    with pytest.raises(share.GateError, match=share.NOT_INSTALLED):
        client.read("status")
    assert not home.exists()
    home.mkdir(mode=0o700)
    shutil.copy(gate.__file__, home / "gate.py")
    before = sorted(p.name for p in home.iterdir())
    report = client.read("status")
    assert report["daemon"]["running"] is False and report["shares"] == {"active": 0, "expired": 0, "revoked": 0}
    assert sorted(p.name for p in home.iterdir()) == before
    with pytest.raises(share.GateError, match="unknown op"):
        client.read("nonsense")


def test_the_bootstrap_installs_the_gateway_and_passes_the_request_on(tmp_path):
    home = tempfile.mkdtemp(prefix="gate")
    try:
        env = dict(os.environ, GPUCTL_GATE_DIR=home)
        client = share.GateClient(lambda command, data: (lambda d: (
            d.returncode, d.stdout.decode(), d.stderr.decode()))(
            subprocess.run(["bash", "-c", command], input=data, env=env, capture_output=True)))
        assert client.call_ok({"op": "list"})[-1]["shares"] == []
        installed = Path(home) / "gate.py"
        assert installed.read_text() == Path(gate.__file__).read_text()
        assert stat.S_IMODE(installed.stat().st_mode) == 0o700
        # Nothing secret rides in the command line: it is the same text every time.
        assert share.remote_command() == share.remote_command() and "source" in share.BOOTSTRAP
        with pytest.raises(share.GateError, match="unknown op"):
            client.call_ok({"op": "nonsense"})
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_an_unreachable_box_is_an_error_that_shows_no_payload():
    client = share.GateClient(lambda command, data: (255, "", "ssh: connect to host x: Connection refused\n"))
    with pytest.raises(share.GateError, match="Connection refused"):
        client.call({"op": "list"})


# ----------------------------------------------------- run on the other machine


@pytest.fixture
def other(tmp_path):
    """Another machine: its own HOME, Cline data dir and ssh."""
    home, bin_, fake = tmp_path / "home", tmp_path / "bin", tmp_path / "fake"
    for d in (home, bin_, fake):
        d.mkdir()
    (bin_ / "ssh").write_text(FAKE_SSH)
    (bin_ / "ssh").chmod(0o755)
    env = dict(os.environ, HOME=str(home), PATH=f"{bin_}{os.pathsep}{os.environ['PATH']}",
               FAKE_LOG=str(fake / "log"), FAKE_STATE=str(fake),
               GPUCTL_CLINE_DIR=str(home / "cline"))
    env.pop("GPUCTL_LOCAL_PORT", None)

    def run(command, code=0, **extra):
        done = subprocess.run(["bash", "-c", command], env={**env, **extra},
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == code, (done.stdout, done.stderr)
        return done.stdout + done.stderr

    run.home, run.fake, run.dir = home, fake, home / ".gpuctl-share" / "42"
    run.calls = lambda: (fake / "log").read_text().splitlines()
    return run


def test_the_command_opens_a_tunnel_to_the_gateway_and_checks_the_pinned_host_key(other):
    out = other(share.one_liner(script()))
    assert "tunnel up: http://127.0.0.1:8000/v1 -> Vast instance 42 (served)" in out
    assert "share s1234567, expires 2030-01-01T00:00:00Z" in out
    assert "share-token" not in out
    connect = [c for c in other.calls() if " -N " in f" {c} "]
    assert len(connect) == 1
    assert "-L 127.0.0.1:8000:127.0.0.1:8001" in connect[-1]
    assert "StrictHostKeyChecking=yes" in connect[-1] and "IdentitiesOnly=yes" in connect[-1]
    assert connect[-1].endswith("-p 15404 root@ssh9.vast.example")
    # Relative, so a long home directory cannot exceed the Unix socket path limit.
    assert "ControlPath=ctl " in connect[-1]
    key = other.dir / "key"
    assert key.read_text() == PRIVATE and stat.S_IMODE(key.stat().st_mode) == 0o600
    assert stat.S_IMODE(other.dir.stat().st_mode) == 0o700
    for name in ("env", "known_hosts", "share"):
        assert stat.S_IMODE((other.dir / name).stat().st_mode) & 0o077 == 0, name
    assert (other.dir / "known_hosts").read_text().strip() == HOST_KEY
    assert not (other.dir / "cline.py").exists()


def test_a_wrong_host_key_stops_the_other_machine_and_leaves_nothing_behind(other):
    (other.fake / "bad-host-key").touch()
    out = other(script(with_cline=True), code=1)
    assert "not the one this share was made for" in " ".join(out.split())
    assert len([c for c in other.calls() if " -N " in f" {c} "]) == 1     # no retry
    assert not other.dir.exists()            # no key, no token, on a machine that got nowhere
    assert not (other.home / "cline" / cline.STATE).exists()


@pytest.mark.parametrize("marker,said", [
    ("denied", "the key was refused: this share has expired (2030-01-01T00:00:00Z) or been revoked"),
    ("closed", "nothing on the instance is accepting shares"),
])
def test_an_ended_share_fails_at_once_and_says_why(other, marker, said):
    """Nothing about a share's key is installed later, so there is nothing to wait for."""
    (other.fake / marker).touch()
    out = other(script(), code=1)
    assert said in " ".join(out.split()) and "GPUCTL_LOCAL_PORT" not in out
    assert len([c for c in other.calls() if " -N " in f" {c} "]) == 1     # no retry
    assert not other.dir.exists()


def test_cline_is_linked_at_the_local_port_and_restored_by_down(other):
    root = other.home / "cline"
    cline.write(root / cline.STATE, {"actModeApiProvider": "other"})
    out = other(share.one_liner(script(with_cline=True)))
    assert "Linked vast-42 to Cline Plan and Act" in out
    data = cline.read(root / cline.STATE)
    assert data["openAiBaseUrl"] == "http://127.0.0.1:8000/v1"
    assert data["actModeOpenAiModelId"] == data["planModeOpenAiModelId"] == "served"
    assert data["planModeOpenAiModelInfo"]["contextWindow"] == 16384
    assert cline.read(root / cline.SECRETS)["openAiApiKey"] == "share-token"

    # Run again on another port: the old tunnel is closed and Cline follows.
    other(share.one_liner(script(with_cline=True)), GPUCTL_LOCAL_PORT="8011")
    assert cline.read(root / cline.STATE)["openAiBaseUrl"] == "http://127.0.0.1:8011/v1"
    assert any("-L 127.0.0.1:8011:127.0.0.1:8001" in c for c in other.calls())

    # `up` with the tunnel already open reconnects nothing and keeps the link.
    before = len([c for c in other.calls() if " -N " in f" {c} "])
    other(f"{other.dir}/share up")
    assert len([c for c in other.calls() if " -N " in f" {c} "]) == before
    assert cline.read(root / cline.STATE)["openAiBaseUrl"] == "http://127.0.0.1:8011/v1"

    out = other(f"{other.dir}/share down")
    assert "closed the tunnel" in out
    assert cline.read(root / cline.STATE) == {"actModeApiProvider": "other"}
    assert not other.dir.exists() and not (other.fake / "master").exists()


def test_a_taken_port_fails_with_the_way_out_and_leaves_cline_and_the_disk_alone(other):
    root = other.home / "cline"
    cline.write(root / cline.STATE, {"actModeApiProvider": "other"})
    (other.fake / "port-taken").touch()
    out = other(script(with_cline=True), code=1)
    assert "Address already in use" in out and "GPUCTL_LOCAL_PORT" in out
    assert cline.read(root / cline.STATE) == {"actModeApiProvider": "other"}
    assert not other.dir.exists()


def test_a_bad_port_override_is_refused_before_anything_is_written(other):
    out = other(script(), code=1, GPUCTL_LOCAL_PORT="80; touch owned")
    assert "must be a port number" in out and not other.dir.exists()


def test_awkward_model_ids_and_keys_survive_as_data(other):
    model, key = "org/it's $(touch owned) `x`", "k'e\"y $HOME"
    other(script(with_cline=True, block=block(model, key), model_id=model))
    shown = other(f'. {other.dir}/env; printf "%s|%s" "$MODEL" "$API_KEY"')
    assert shown == f"{model}|{key}"
    root = other.home / "cline"
    assert cline.read(root / cline.STATE)["actModeOpenAiModelId"] == model
    assert cline.read(root / cline.SECRETS)["openAiApiKey"] == key
    assert not list(other.home.rglob("owned"))


def test_the_public_script_writes_an_endpoint_a_token_and_a_certificate(other):
    text = share.public_script(instance_id=42, share_id="s1234567", label="2x RTX 3090",
                               url="https://192.0.2.4:40123/v1", token="tok'en $HOME", model_id="served",
                               cert="-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n",
                               expires="never")
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    out = other(text)
    assert "endpoint: https://192.0.2.4:40123/v1 (model served)" in out and "tok'en" not in out
    shown = other(f'. {other.dir}/env; printf "%s|%s|%s" "$BASE_URL" "$API_KEY" "$CA_CERT"')
    assert shown == f"https://192.0.2.4:40123/v1|tok'en $HOME|{other.dir}/ca.pem"
    assert "BEGIN CERTIFICATE" in (other.dir / "ca.pem").read_text()
    assert stat.S_IMODE((other.dir / "env").stat().st_mode) == 0o600
    assert not (other.fake / "log").exists()         # no ssh involved
    other(f"{other.dir}/share down")
    assert not other.dir.exists()


