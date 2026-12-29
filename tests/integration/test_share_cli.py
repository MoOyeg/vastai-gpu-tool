"""`gpuctl share`, end to end with nothing mocked that decides access.

These drive the real command against a real gateway: the "box" is a temporary
directory holding the gateway, reached by running the very command gpuctl
would send over ssh, here in a local shell. A stand-in model server behind it
accepts only the owner's serving key. Whether a share works is therefore
decided by the same code that decides it on a rented machine.

Vast is a fake that records what was asked of it, so a test can say that a
share asked for nothing: only shares from before the gateway have keys there.
The sshd the gateway supervises is the stand-in from conftest.py;
test_share_sshd.py covers the real one.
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

from gpuctl import cli, gate, health, opencode, share, state, track, tunnel

OWNER_KEY = "test-serving-key"
HOST_BLOB = base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00 " + b"h" * 32).decode()
OWNER_LINE = "ecdsa-sha2-nistp256 AAAAE2owner"
SHARE_AT = ("192.0.2.4", 40222)          # where Vast publishes the share sshd's port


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


class Model(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.server.seen.append(self.headers.get("Authorization"))
        ok = self.headers.get("Authorization") == f"Bearer {OWNER_KEY}"
        payload = json.dumps({"data": [{"id": "served"}]}).encode() if ok else b"{}"
        self.send_response(200 if ok else 401)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class FakeVast:
    """Vast's side: the keys attached to the instance, and root's authorized_keys.

    A share made now asks nothing of it. A share from before the gateway has a
    key here; detaching only edits the list, because Vast takes about half a
    minute to rewrite the file and revocation must not depend on that.
    """

    def __init__(self, keys_file: Path, instance: dict):
        self.keys_file, self.instance = keys_file, instance
        self.keys = {7: OWNER_LINE}
        self.attached, self.detached = [], []
        self.fail_detach = False
        self.destroyed = False
        keys_file.write_text(OWNER_LINE)                 # no trailing newline, like the real file

    def get_instance(self, instance_id):
        return None if self.destroyed else self.instance

    def attach_ssh_key(self, instance_id, line):
        self.attached.append(line)

    def instance_ssh_keys(self, instance_id):
        return [{"id": key_id, "public_key": line} for key_id, line in self.keys.items()]

    def detach_ssh_key(self, instance_id, key_id):
        if self.fail_detach:
            raise cli.VastError("HTTP 500 from Vast")
        self.keys.pop(key_id)
        self.detached.append(key_id)

    def destroy_instance(self, instance_id):
        self.destroyed = True
        return {}

    def logs(self, instance_id, tail=200, **_):
        return ""


class World:
    def __init__(self, vast, model, home, port, public_port, env):
        self.vast, self.model, self.home, self.port, self.public_port = vast, model, home, port, public_port
        self.env = env                       # the box's environment: a test may change it
        self.url = f"http://127.0.0.1:{port}"
        self.reachable = True

    def get(self, token):
        return httpx.get(self.url + "/v1/models", headers={"Authorization": f"Bearer {token}"}, timeout=10)

    def keys(self):
        """root's authorized_keys on the box: the owner's way in."""
        return self.vast.keys_file.read_text()

    def share_keys(self):
        """The share sshd's key file: one line per live tunnel share."""
        path = Path(self.home) / "share_keys"
        return path.read_text().splitlines() if path.is_file() else []

    def host_key(self):
        """The share sshd's own host key, as the box holds it."""
        return " ".join((Path(self.home) / "ssh_host_ed25519_key.pub").read_text().split()[:2])

    def sshd_running(self):
        return gate.sshd_pid(gate.Store(self.home)) is not None

    def on_box(self):
        path = Path(self.home) / "shares.json"
        return json.loads(path.read_text())["shares"] if path.exists() else {}

    def record(self, n=-1):
        return state.find(42, include_destroyed=True).notes[share.NOTE][n]

    def events(self, where="owner"):
        path = (state.STATE_FILE.parent / "share-audit.log") if where == "owner" else Path(self.home) / "audit.log"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def untouched(self):
        """Nothing was asked of Vast's key list, and root's authorized_keys is as it was."""
        return not self.vast.attached and not self.vast.detached and self.keys() == OWNER_LINE


@pytest.fixture
def world(monkeypatch, ssh):
    """A serving loopback deployment with its tunnel up, and a box to share from."""
    model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    model.daemon_threads, model.seen = True, []
    threading.Thread(target=model.serve_forever, daemon=True).start()
    home = tempfile.mkdtemp(prefix="gate")
    port, public_port, share_port = free_port(), free_port(), free_port()
    vast = FakeVast(Path(home) / "authorized_keys", {
        "id": 42, "actual_status": "running", "public_ipaddr": SHARE_AT[0],
        "ports": {"22/tcp": [{"HostPort": "20022"}],
                  f"{public_port}/tcp": [{"HostPort": "40123"}],
                  f"{share_port}/tcp": [{"HostPort": str(SHARE_AT[1])}]},
        "ssh_host": "ssh9.vast.example", "ssh_port": 15404})
    env = dict(os.environ, GPUCTL_GATE_DIR=home, GPUCTL_GATE_AUTHORIZED_KEYS=str(vast.keys_file))
    made = World(vast, model, home, port, public_port, env)

    def run(instance_id, host, ssh_port, command, data=b"", timeout=60):
        if not made.reachable:
            return 255, "", "ssh: connect to host ssh9.vast.example port 15404: Connection timed out"
        done = subprocess.run(["bash", "-c", command], input=data, env=env, capture_output=True)
        return done.returncode, done.stdout.decode(), done.stderr.decode()

    dep = state.Deployment(42, "build-a", "org/checkpoint", "fallback", 3, model.server_address[1],
                           OWNER_KEY, time.time(), 1, 0.50, gpu_label="2x RTX 3090")
    dep.notes.update({tunnel.BIND: tunnel.LOOPBACK, share.GATE: {"port": port},
                      share.SHARE_PORT: share_port})
    state.save(dep)
    tunnel.pin(42, "ssh9.vast.example", 15404, [("ssh-ed25519", HOST_BLOB)], tunnel.VERIFIED)
    tunnel.ensure(dep, "ssh9.vast.example", 15404)
    monkeypatch.setattr(tunnel, "run", run)
    monkeypatch.setattr(cli, "_client", lambda: nullcontext(vast))
    monkeypatch.setattr(track, "probe", lambda *a, **kw: health.Probe(
        True, True, ["served"], "ok", {"served": 16384}))
    yield made
    subprocess.run([sys.executable, gate.__file__, "stop"], env=env, capture_output=True)
    model.shutdown()
    model.server_close()
    shutil.rmtree(home, ignore_errors=True)


def invoke(*args, code=0):
    result = CliRunner().invoke(cli.app, list(args))
    assert result.exit_code == code, (result.output, result.exception)
    assert OWNER_KEY not in result.output            # the owner's key is never shown, anywhere
    result.err = " ".join(result.stderr.split())
    return result


def creds(text):
    """What a script hands over: the token, and the key if it has one."""
    if "\n" not in text.strip():
        text = gzip.decompress(base64.b64decode(text.split()[1])).decode()
    token = re.search(r"^API_KEY=(\S+)$", text, re.M).group(1)
    return token, text


def wait_for_401(world, tokens, seconds=5.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if all(world.get(token).status_code == 401 for token in tokens):
            return True
        pause(0.1)
    return False


def old_share(world, key_id=55, **record):
    """A share from before the gateway: its key is in Vast's list and root's authorized_keys."""
    old = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIlegacy"
    world.vast.keys[key_id] = f'restrict,port-forwarding,permitopen="localhost:8000",command="/bin/false" {old}'
    world.vast.keys_file.write_text(f"{OWNER_LINE}\n{world.vast.keys[key_id]}\n")
    dep = state.find(42)
    dep.notes[share.NOTE] = [{"key_id": key_id, "created_at": time.time() - 3600, **record}]
    state.save(dep)
    return old.split()[1]


# ------------------------------------------------------------------- creating


def test_a_share_gets_its_own_token_and_key_and_never_the_owners(world):
    result = invoke("share", "42", "--name", "laptop", "--cline", "--script")
    token, text = creds(result.stdout)
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    assert text.startswith("#!/usr/bin/env bash")
    assert token.startswith("gps-") and token != OWNER_KEY and OWNER_KEY not in text

    # The token works at the gateway, which passes it on with the key that never left the box.
    assert world.get(token).status_code == 200
    assert world.model.seen == [f"Bearer {OWNER_KEY}"]

    # The other machine connects to the share sshd, at the port Vast publishes
    # for it, and accepts that sshd's host key: not the one the owner connects to.
    assert f"SSH_HOST={SHARE_AT[0]}" in text and f"SSH_PORT={SHARE_AT[1]}" in text
    assert f"REMOTE_PORT={world.port}" in text and "ssh9.vast.example" not in text
    assert f"[{SHARE_AT[0]}]:{SHARE_AT[1]} {world.host_key()}" in text and HOST_BLOB not in text
    assert re.search(r"^SSH_USER=[a-z_][a-z0-9_-]*$", text, re.M)

    # Its key is in the share sshd's key file and nowhere else: it can forward
    # the gateway port, and that is all. Vast and root's authorized_keys never heard of it.
    (line,) = world.share_keys()
    record = world.record()
    assert line.startswith(f'restrict,port-forwarding,permitopen="127.0.0.1:{world.port}",'
                           f'command="/bin/false" ssh-ed25519 ') and line.endswith(" " + record["id"])
    public = line.split()[-2]
    assert public not in text and "PRIVATE KEY" in text and world.untouched() and world.sshd_running()
    assert json.loads(base64.b64decode(re.search(r'b64decode\("([^"]+)"', text).group(1)))["options"]["apiKey"] == token

    # What this machine keeps: who and until when. Nothing that grants access.
    assert record["name"] == "laptop" and record["status"] == "active" and record["cline"] is True
    assert record["key_fp"] == tunnel.fingerprint(public) and "pubkey" not in record and "key_id" not in record
    assert record["expires_at"] == pytest.approx(time.time() + 8 * 3600, abs=60)     # the default
    for kept in (state.STATE_FILE.read_text(), json.dumps(world.events())):
        assert token not in kept and "PRIVATE KEY" not in kept
    # And the box keeps a digest of the token, never the token.
    stored = (Path(world.home) / "shares.json").read_text()
    assert token not in stored and share.token_digest(token) in stored

    assert token not in result.stderr and "PRIVATE KEY" not in result.stderr
    assert "It contains credentials" in result.err and "Your serving key is not in it" in result.err
    assert "a separate sshd on the box, for shares only" in result.err
    assert tunnel.fingerprint(world.host_key().split()[1]) in result.err
    assert "itself checked against the instance's Vast log" in result.err
    assert [e["event"] for e in world.events()] == ["created", "delivered"]


@pytest.mark.parametrize("delivery", [(), ("--base64",)])
def test_base64_delivery_is_one_line_with_optional_expiry(world, delivery):
    line = invoke("share", "42", *delivery).stdout.strip()
    assert "\n" not in line and line.endswith("| base64 --decode | gunzip | bash")
    token, text = creds(line)
    assert f'PORT="${{GPUCTL_LOCAL_PORT:-{world.model.server_address[1]}}}"' in text
    assert "GPUCTL_CLINE_PY" not in text and world.get(token).status_code == 200
    assert 'PORT="${GPUCTL_LOCAL_PORT:-8011}"' in invoke(
        "share", "42", "--local-port", "8011", "--ttl", "30m", "--script").stdout
    assert world.record()["expires_at"] == pytest.approx(time.time() + 1800, abs=60)
    out = invoke("share", "42", "--no-expiry", "--script")
    assert world.record()["expires_at"] is None and "EXPIRES=never" in out.stdout
    assert "no expiry" in out.err and world.on_box()[world.record()["id"]]["expires_at"] is None


def test_two_shares_have_nothing_in_common(world):
    one, one_text = creds(invoke("share", "42", "--name", "laptop", "--script").stdout)
    two, two_text = creds(invoke("share", "42", "--name", "desktop", "--script").stdout)
    key = re.compile(r"-----BEGIN OPENSSH PRIVATE KEY-----.*?-----END", re.S)
    assert one != two and key.search(one_text).group() != key.search(two_text).group()
    assert world.record(0)["id"] != world.record(1)["id"]
    assert world.record(0)["key_fp"] != world.record(1)["key_fp"]
    assert world.get(one).status_code == world.get(two).status_code == 200
    assert "already live" in invoke("share", "42", "--name", "laptop", code=1).err
    assert len(world.share_keys()) == 2              # the refused one added nothing


def test_the_host_key_of_a_first_use_connection_is_described_as_such(world):
    """The share still works; the owner is told what its host key rests on."""
    tunnel.pin(42, "ssh9.vast.example", 15404, [("ssh-ed25519", HOST_BLOB)], tunnel.FIRST_USE)
    result = invoke("share", "42", "--name", "laptop")
    assert "itself trusted on first use, not verified" in result.err
    assert world.get(creds(result.stdout)[0]).status_code == 200


# ------------------------------------------------------------------- revoking


def test_revoking_one_share_ends_it_on_the_box_and_touches_nothing_else(world):
    one, _ = creds(invoke("share", "42", "--name", "laptop").stdout)
    two, _ = creds(invoke("share", "42", "--name", "desktop").stdout)
    ids = [world.record(n)["id"] for n in (0, 1)]
    assert sorted(line.split()[-1] for line in world.share_keys()) == sorted(ids)

    result = invoke("share", "42", "--revoke", "laptop")
    assert "revoked" in result.err and "token revoked, key removed" in result.err
    assert world.get(one).status_code == 401                              # the token, at once
    assert [line.split()[-1] for line in world.share_keys()] == [ids[1]]  # and the key, on the box
    assert world.record(0)["status"] == "revoked" and "pending" not in world.record(0)
    # The owner's key, the owner's tunnel and the other share are as they were;
    # nothing was asked of Vast, so there is nothing of Vast's to wait for.
    assert world.untouched() and world.sshd_running()
    assert world.get(two).status_code == 200 and world.record(1)["status"] == "active"
    assert tunnel.local_url(state.find(42))

    again = invoke("share", "42", "--revoke", "laptop")        # safe to repeat
    assert "revoked" in again.err and world.get(two).status_code == 200
    assert "no share called" in invoke("share", "42", "--revoke", "nobody", code=1).err
    assert [e["event"] for e in world.events()].count("revoked") == 2


@pytest.mark.parametrize("form", [("42", "--revoke"), ("42", "--revoke-all"), ("--revoke", "42"),
                                  ("--revoke", "--json")])
def test_every_way_of_saying_revoke_everything(world, form):
    tokens = [creds(invoke("share", "42", "--name", n).stdout)[0] for n in ("laptop", "desktop")]
    result = invoke("share", *form)
    assert all(world.get(t).status_code == 401 for t in tokens)
    assert world.share_keys() == [] and world.untouched()
    assert not world.sshd_running()                  # with no share left, nothing listens for one
    assert [world.record(n)["status"] for n in (0, 1)] == ["revoked", "revoked"]
    if "--json" in form:
        report = json.loads(result.stdout)
        assert report["complete"] is True and len(report["shares"]) == 2
        assert tokens[0] not in result.stdout
    assert "nothing to revoke" in invoke("share", "42", "--revoke-all").err


def test_revoke_all_reports_ssh_sessions_once_per_instance(world, monkeypatch):
    for name in ("laptop", "desktop"):
        invoke("share", "42", "--name", name)
    call = share.GateClient.call

    def with_sessions(self, *ops):
        results = call(self, *ops)
        if ops[-1]["op"] == "revoke":
            results[-1]["killed"] = [101, 102, 103]
        return results

    monkeypatch.setattr(share.GateClient, "call", with_sessions)
    result = invoke("share", "42", "--revoke-all", "--json")
    report = json.loads(result.stdout)
    assert report["ssh_sessions_ended"] == 3
    assert len(report["shares"]) == 2
    assert "ssh session" not in json.dumps(report["shares"]).lower()
    assert result.err.lower().count("ssh session") == 1
    assert "3 SSH session(s) ended on instance 42" in result.err


def test_a_revocation_the_box_did_not_complete_is_not_called_done(world):
    token, _ = creds(invoke("share", "42", "--name", "laptop").stdout)
    keys = Path(world.home) / "share_keys"
    listed = keys.read_text()
    keys.unlink()
    keys.mkdir()                                     # the key file cannot be rewritten now
    (keys / "was").write_text(listed)
    result = invoke("share", "42", "--revoke", "laptop", code=1)
    assert "not revoked" in result.err and "key still in the share key file" in result.err
    assert "Revocation is incomplete" in result.err
    # What could be done was done: the token is dead.
    assert world.get(token).status_code == 401
    record = world.record()
    assert record["status"] == "revoking" and record["pending"] == ["box"]
    assert "revoking" in invoke("share", "42", "--list").stdout
    assert world.events()[-1]["event"] == "revoke_incomplete"

    shutil.rmtree(keys)
    done = invoke("share", "42", "--revoke", "laptop")          # the retry finishes it
    assert "revoked" in done.err and world.record()["status"] == "revoked"
    assert world.share_keys() == []


def test_a_box_that_cannot_be_reached_is_not_called_revoked(world):
    token, _ = creds(invoke("share", "42", "--name", "laptop").stdout)
    world.reachable = False
    result = invoke("share", "42", "--revoke", "laptop", "--json", code=1)
    report = json.loads(result.stdout)
    assert report["complete"] is False and "not reached" in report["shares"][0]["steps"]["box"]
    assert world.record()["status"] == "revoking" and world.record()["pending"] == ["box"]
    assert world.get(token).status_code == 200                   # and it says so: the token still works

    world.reachable = True
    invoke("share", "42", "--revoke-all")
    assert world.get(token).status_code == 401 and world.record()["status"] == "revoked"


def test_a_share_the_owner_lost_track_of_is_still_found_and_revoked(world):
    token, _ = creds(invoke("share", "42", "--name", "laptop").stdout)
    state.update(42, lambda dep: dep.notes.pop(share.NOTE))      # this machine's record is gone
    listed = json.loads(invoke("share", "42", "--list", "--json").stdout)["shares"]
    assert listed[0]["name"] == "laptop" and listed[0]["untracked"] is True
    result = invoke("share", "42", "--revoke-all")
    assert "revoked" in result.err and world.get(token).status_code == 401
    assert world.share_keys() == [] and world.untouched()


def test_revoking_works_even_if_the_boxs_share_table_is_unreadable(world):
    token, _ = creds(invoke("share", "42", "--name", "laptop").stdout)
    assert len(world.share_keys()) == 1
    (Path(world.home) / "shares.json").write_text("{ not json")
    result = invoke("share", "42", "--revoke", "laptop")
    assert "unreadable share table replaced" in result.err
    assert world.share_keys() == [] and world.get(token).status_code == 401
    assert world.record()["status"] == share.REVOKED


def test_revoke_all_finishes_after_the_boxs_share_table_was_damaged(world):
    """Found on a rented box: it reset the table and then reported every share not revoked."""
    tokens = [creds(invoke("share", "42", "--name", n).stdout)[0] for n in ("laptop", "desktop")]
    (Path(world.home) / "shares.json").write_text("{ not json")
    assert wait_for_401(world, tokens)               # nobody is let in on a table that cannot be read
    result = invoke("share", "42", "--revoke-all")
    assert "unreadable share table replaced" in result.err and "not revoked" not in result.err
    assert [world.record(n)["status"] for n in (0, 1)] == ["revoked", "revoked"]
    assert world.share_keys() == [] and not world.sshd_running()
    assert json.loads(invoke("share", "42", "--status", "--json").stdout)["problems"] == []
    assert world.get(creds(invoke("share", "42", "--name", "laptop").stdout)[0]).status_code == 200


def test_status_flags_a_share_sshd_that_is_down_while_tunnel_shares_are_live(world):
    invoke("share", "42", "--name", "laptop")
    world.env["FAKE_SSHD_REJECT"] = "1"              # from now on a new sshd will not start
    store = gate.Store(world.home)
    subprocess.run([sys.executable, gate.__file__, "stop"], env=world.env, capture_output=True)
    subprocess.run([sys.executable, gate.__file__, "start"], env=world.env, capture_output=True)
    pause(1.5)
    assert gate.daemon_alive(store) and not world.sshd_running()
    report = json.loads(invoke("share", "42", "--status", "--json", code=1).stdout)
    assert report["gateway"]["share_sshd_needed"] and not report["gateway"]["share_sshd_running"]
    assert any("share sshd is not running" in p for p in report["problems"])
    assert "not running, though tunnel shares are live" in " ".join(invoke("share", "42", "--status", code=1).stdout.split())


def test_rotation_replaces_a_shares_credentials_and_keeps_its_name(world):
    old, _ = creds(invoke("share", "42", "--name", "laptop", "--ttl", "7d", "--rpm", "30").stdout)
    old_line = world.share_keys()[0]
    result = invoke("share", "42", "--rotate", "laptop")
    new, _ = creds(result.stdout)
    assert new != old and world.get(old).status_code == 401 and world.get(new).status_code == 200
    first, second = world.record(0), world.record(1)
    assert (first["status"], second["status"], second["name"]) == ("revoked", "active", "laptop")
    assert second["id"] != first["id"] and second["limits"] == {"rpm": 30}
    assert second["key_fp"] != first["key_fp"] and world.share_keys() != [old_line]
    assert len(world.share_keys()) == 1                         # the old key is out, the new one in
    assert second["expires_at"] == pytest.approx(first["expires_at"], abs=5)   # the same deadline
    assert "no live share" in invoke("share", "42", "--rotate", "nobody", code=1).err


# ------------------------------------------------- shares from before the gateway


def test_a_share_from_before_the_gateway_is_listed_and_honestly_half_revoked(world):
    """It holds the owner's serving key, on a box whose model port is public."""
    blob = old_share(world, cline=True)
    dep = state.find(42)
    del dep.notes[tunnel.BIND]
    world.vast.instance["ports"]["%d/tcp" % dep.port] = [{"HostPort": "34100"}]
    state.save(dep)

    row = json.loads(invoke("share", "42", "--list", "--json").stdout)["shares"][0]
    assert row["id"] == "legacy-55" and row["kind"] == "legacy" and row["status"] == "legacy"

    result = invoke("share", "42", "--revoke", code=1)
    assert "SSH key removed" in result.err and "cannot be withdrawn" in result.err
    assert "gpuctl down 42" in result.err
    assert world.vast.detached == [55] and blob not in world.keys()
    assert world.keys().startswith(OWNER_LINE)                   # only that key went
    assert world.record()["status"] == share.LEGACY_KEY_ONLY
    assert "nothing to revoke" in invoke("share", "42", "--revoke").err   # nothing more can be done


@pytest.mark.parametrize("failing", ["box", "vast"])
def test_a_legacy_key_is_not_called_removed_until_both_places_confirm(world, failing):
    old_share(world, cline=False)
    world.reachable, world.vast.fail_detach = failing != "box", failing == "vast"
    result = invoke("share", "42", "--revoke", code=1)
    assert "SSH key NOT confirmed removed" in result.err
    assert ("box: not reached" if failing == "box" else "HTTP 500") in result.err
    assert world.record().get("status") != share.LEGACY_KEY_ONLY     # still listed as live


def test_a_rental_from_before_share_ports_is_refused_before_the_box_is_touched(world):
    state.update(42, lambda dep: dep.notes.pop(share.SHARE_PORT))
    result = invoke("share", "42", "--name", "laptop", code=1)
    assert "has no port for share connections" in result.err and "Rent a new instance" in result.err
    assert not (Path(world.home) / "gate.py").exists() and share.NOTE not in state.find(42).notes
    assert world.untouched()


def test_a_share_port_vast_has_not_mapped_yet_is_said_plainly(world):
    port = state.find(42).notes[share.SHARE_PORT]
    del world.vast.instance["ports"][f"{port}/tcp"]
    result = invoke("share", "42", code=1)
    assert "Vast lists no mapping for it yet" in result.err
    assert not (Path(world.home) / "gate.py").exists()


# -------------------------------------------------------- listing and expiry


def test_listing_shows_every_share_and_no_secret(world, monkeypatch):
    token, _ = creds(invoke("share", "42", "--name", "laptop", "--ttl", "7d", "--max-requests", "5").stdout)
    other_token, _ = creds(invoke("share", "42", "--no-expiry").stdout)
    world.get(token)
    result = invoke("share", "42", "--list", "--json")
    listing = json.loads(result.stdout)
    assert listing["instance_id"] == 42 and listing["gateway"] == "ok"
    first, second = listing["shares"]
    assert set(first) >= {"id", "name", "created_at", "expires_at", "status", "last_used"}
    assert first["name"] == "laptop" and first["status"] == "active" and first["requests"] == 1
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", first["created_at"])
    assert first["expires_at"] > first["created_at"] and first["last_used"] >= first["created_at"]
    assert first["limits"] == {"requests": 5}
    assert second["name"] == "" and second["expires_at"] is None and second["last_used"] is None
    secrets = [token, other_token, "PRIVATE", share.token_digest(token)] \
        + [line.split()[-2] for line in world.share_keys()]
    for secret in secrets:
        assert secret not in result.stdout
    assert result.stderr == ""                       # stdout is the data, and only the data

    table = invoke("share", "42", "--list").stdout
    assert first["id"] in table and "laptop" in table and "never" in table and token not in table

    world.reachable = False                          # the box is away: this machine's records still list
    away = invoke("share", "42", "--list", "--json")
    assert json.loads(away.stdout)["gateway"] == "unreachable" and "could not ask the box" in away.err
    assert json.loads(away.stdout)["shares"][0]["last_used"] is None


def test_expiry_needs_nothing_from_the_owner_or_from_vast(world, monkeypatch):
    monkeypatch.setattr(share, "MIN_TTL", 0.5)
    token, _ = creds(invoke("share", "42", "--name", "brief", "--ttl", "2s").stdout)
    keep, _ = creds(invoke("share", "42", "--name", "long").stdout)
    brief = world.record(0)["id"]
    assert world.get(token).status_code == 200 and len(world.share_keys()) == 2
    pause(3.2)
    # No gpuctl command has run since: the box did this by itself.
    assert world.get(token).status_code == 401 and world.get(keep).status_code == 200
    assert [line.split()[-1] for line in world.share_keys()] == [world.record(1)["id"]]
    assert any(e["event"] == "share.expired" and e["id"] == brief for e in world.events("box"))
    assert world.record(0)["status"] == "active"     # this machine has not looked yet

    rows = json.loads(invoke("share", "42", "--list", "--json").stdout)["shares"]
    assert [r["status"] for r in rows] == ["expired", "active"]
    assert world.record(0)["status"] == "expired" and world.untouched()
    assert [e["event"] for e in world.events()][-1] == "expired"


def test_the_share_sshd_stops_when_the_last_tunnel_share_expires(world, monkeypatch):
    monkeypatch.setattr(share, "MIN_TTL", 0.5)
    invoke("share", "42", "--ttl", "1s")
    assert world.sshd_running()
    pause(2.5)
    assert not world.sshd_running() and world.share_keys() == []


def test_reap_clears_expired_shares_without_touching_a_live_deployment(world, monkeypatch):
    monkeypatch.setattr(share, "MIN_TTL", 0.5)
    invoke("share", "42", "--ttl", "1s")
    pause(1.2)
    out = invoke("reap", "--yes")
    assert "1 share(s) on 42 have expired" in out.output
    assert world.record()["status"] == "expired" and not world.vast.destroyed


@pytest.mark.parametrize("cleanup", ["down", "reap"])
def test_destroying_the_instance_ends_its_shares_and_its_records(world, cleanup):
    invoke("share", "42", "--name", "laptop")
    if cleanup == "reap":
        dep = state.find(42)
        dep.created_at -= 7200
        state.save(dep)
        out = invoke("reap", "--yes")
    else:
        out = invoke("down", "42", "--yes")
    assert "ended 1 share(s) with the instance" in out.output and world.vast.destroyed
    gone = state.find(42, include_destroyed=True)
    assert gone.notes[share.NOTE][0]["status"] == "destroyed" and share.GATE not in gone.notes
    assert not tunnel.known_hosts_path(42).exists() and "tunnel" not in gone.notes
    assert world.events()[-1]["event"] == "destroyed"
    assert not list(state.STATE_FILE.parent.glob("*.tmp"))


# ------------------------------------------------------------------ delivery


def test_output_writes_a_private_file_and_prints_no_credential(world, tmp_path):
    path = tmp_path / "share.sh"
    result = invoke("share", "42", "--name", "laptop", "--output", str(path))
    assert result.stdout == "" and stat.S_IMODE(path.stat().st_mode) == 0o600
    token, text = creds(path.read_text())
    assert world.get(token).status_code == 200 and token not in result.stderr
    assert f"written to {path}" in result.err and "delete both copies" in result.err
    assert world.events()[-1] == {**world.events()[-1], "event": "delivered", "how": "file"}

    # An existing file is refused before anything is created on the box.
    again = invoke("share", "42", "--name", "desktop", "--output", str(path), code=2)
    assert "already exists" in again.err and len(world.on_box()) == 1
    assert creds(path.read_text())[0] == token


def test_to_installs_over_ssh_and_a_failed_install_withdraws_the_share(world, monkeypatch):
    sent = {}

    def install(host, text):
        sent.update(host=host, token=creds(text)[0])
        return sent.get("code", 0), f"tunnel up\nAPI key {sent['token']} leaked by a broken remote\n"

    monkeypatch.setattr(share, "install_to", install)
    result = invoke("share", "42", "--name", "laptop", "--to", "me@laptop", "--cline")
    assert sent["host"] == "me@laptop" and result.stdout == ""
    assert sent["token"] not in result.output and "***" in result.err     # even if the remote echoes it
    assert "installed on me@laptop" in result.err and "Nothing was printed or written here" in result.err
    assert world.get(sent["token"]).status_code == 200
    assert world.events()[-1]["how"] == "ssh"

    sent["code"] = 255
    failed = invoke("share", "42", "--name", "desktop", "--to", "me@desktop", code=1)
    assert "installing on me@desktop failed" in failed.err and "The share was withdrawn" in failed.err
    assert world.get(sent["token"]).status_code == 401            # nobody got it, so it does not live on
    assert world.record()["status"] == "revoked" and len(world.share_keys()) == 1


# ------------------------------------------------------------ refusing, undoing


@pytest.mark.parametrize("args,message", [
    (["--ttl", "soon"], "cannot read"), (["--ttl", "10s"], "at least a minute"),
    (["--ttl", "8h", "--no-expiry"], "cannot be combined"), (["--name", "a b"], "cannot be a share name"),
    (["--base64", "--to", "h"], "pick one"), (["--base64", "--output", "x.sh"], "pick one"),
    (["--base64", "--script"], "pick one"), (["--status", "--base64"], "takes no other options"),
    (["--to", "-oProxyCommand=x"], "not an ssh host"), (["--to", "h", "--script"], "pick one"),
    (["--output", "x.sh", "--to", "h"], "pick one"), (["--json"], "--json goes with"),
    (["--public", "--cline"], "do not apply"), (["--list", "--revoke-all"], "cannot be combined"),
    (["--list", "--name", "x"], "takes no other options"), (["--revoke", "x", "--ttl", "8h"], "takes no other"),
    (["--status", "--list"], "cannot be combined"), (["--status", "--name", "x"], "takes no other options"),
])
def test_bad_arguments_are_refused_before_anything_is_touched(world, args, message):
    result = invoke("share", "42", *args, code=2)
    assert message in result.err
    assert world.untouched() and not (Path(world.home) / "gate.py").exists()
    assert share.NOTE not in state.find(42).notes


def test_a_share_that_cannot_be_finished_is_undone(world, monkeypatch):
    real = share.build_script

    def broken(*a, **k):
        raise share.ShareError("could not build the script")

    monkeypatch.setattr(share, "build_script", broken)
    result = invoke("share", "42", "--name", "laptop", code=1)
    assert "could not build the script" in result.err and result.stdout == ""
    assert share.NOTE not in state.find(42).notes                 # no half-made record
    # The gateway heard of it, and holds it revoked: nothing can use what was not handed out.
    assert [bool(r["revoked_at"]) for r in world.on_box().values()] == [True]
    assert world.share_keys() == [] and not world.sshd_running()
    assert world.events()[-1]["event"] == "create_rolled_back" and world.events()[-1]["clean"] is True

    monkeypatch.setattr(share, "build_script", real)
    token, _ = creds(invoke("share", "42", "--name", "laptop").stdout)   # and the name is free
    assert world.get(token).status_code == 200


def test_an_interrupted_share_leaves_nothing_live(world, monkeypatch):
    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(share, "build_script", interrupted)
    result = CliRunner().invoke(cli.app, ["share", "42", "--name", "laptop"])
    assert result.exit_code != 0
    assert share.NOTE not in state.find(42).notes and world.share_keys() == []
    assert [bool(r["revoked_at"]) for r in world.on_box().values()] == [True]


def test_a_box_whose_share_sshd_will_not_start_gets_no_tunnel_share(world):
    world.env["FAKE_SSHD_REJECT"] = "1"              # sshd refuses the configuration written for it
    result = invoke("share", "42", "--name", "laptop", code=1)
    assert "the box cannot take tunnel shares" in result.err and "Bad configuration option" in result.err
    assert share.NOTE not in state.find(42).notes and world.on_box() == {}
    assert json.loads(invoke("share", "42", "--list", "--json").stdout)["shares"] == []
    assert world.untouched()                         # and the owner's own way in is as it was

    del world.env["FAKE_SSHD_REJECT"]
    # The running gateway still has the old environment; a fresh one sees the new.
    subprocess.run([sys.executable, gate.__file__, "stop"], env=world.env, capture_output=True)
    assert world.get(creds(invoke("share", "42", "--name", "laptop").stdout)[0]).status_code == 200


def test_a_box_that_is_not_serving_is_not_shared(world, monkeypatch):
    monkeypatch.setattr(track, "probe", lambda *a, **kw: health.Probe(False, False, [], "connection refused"))
    assert "not serving yet" in invoke("share", "42", code=1).err
    assert share.NOTE not in state.find(42).notes and not (Path(world.home) / "gate.py").exists()


# ----------------------------------------------------------------- concurrency


def test_shares_made_at_the_same_moment_are_all_recorded(world):
    dep, client = state.find(42), share.GateClient(lambda c, d: tunnel.run(42, "h", 1, c, d))

    def make(n):
        return share.create(dep, client, name=f"m{n}", ttl=3600, block=block(key=OWNER_KEY),
                            model_id="served", ssh_at=SHARE_AT).token

    with ThreadPoolExecutor(6) as pool:
        tokens = list(pool.map(make, range(6)))
    rows = state.find(42).notes[share.NOTE]
    assert sorted(r["name"] for r in rows) == [f"m{n}" for n in range(6)]
    assert len({r["id"] for r in rows}) == len({r["key_fp"] for r in rows}) == 6
    assert sorted(line.split()[-1] for line in world.share_keys()) == sorted(r["id"] for r in rows)
    assert all(world.get(t).status_code == 200 for t in tokens)
    assert json.loads(state.STATE_FILE.read_text())                 # the state file is still whole


def test_a_command_that_loaded_the_deployment_earlier_does_not_erase_a_share(world):
    """`watch` and `status` save what they loaded minutes ago; a share made since must survive."""
    stale = state.find(42)                           # what a long-running command holds
    token, _ = creds(invoke("share", "42", "--name", "laptop").stdout)
    stale.progress_marker, stale.served_at = "serving", 1234.5
    stale.notes["seen_by_watch"] = 1
    state.save(stale)
    kept = state.find(42)
    assert (kept.progress_marker, kept.served_at, kept.notes["seen_by_watch"]) == ("serving", 1234.5, 1)
    assert kept.notes[share.NOTE][0]["name"] == "laptop" and kept.notes[share.NOTE][0]["status"] == "active"
    assert "laptop" in invoke("share", "42", "--list").stdout
    invoke("share", "42", "--revoke", "laptop")
    assert world.get(token).status_code == 401


def test_limits_reach_the_gateway(world):
    token, _ = creds(invoke("share", "42", "--max-requests", "2", "--rpm", "10",
                            "--max-concurrent", "1").stdout)
    assert [world.get(token).status_code for _ in range(3)] == [200, 200, 429]
    assert world.record()["limits"] == {"concurrent": 1, "rpm": 10, "requests": 2}


# ------------------------------------------------------------------- --status


def snapshot_of(world):
    """Everything `--status` could have changed, were it not read-only."""
    box = {p.name: p.stat().st_mtime_ns for p in Path(world.home).iterdir() if p.name != "usage.json"}
    return box, state.STATE_FILE.read_text(), len(world.events()), world.untouched()


def test_status_on_a_box_never_shared_installs_nothing(world):
    result = invoke("share", "42", "--status", "--json")
    report = json.loads(result.stdout)
    assert report["gateway"]["reachable"] is False and report["gateway"]["installed"] is False
    assert report["problems"] == [] and report["sync"] == {"in_sync": None}
    assert report["compatibility"]["share_port_published"] is True
    assert not (Path(world.home) / "gate.py").exists() and world.untouched()
    assert "not installed" in invoke("share", "42", "--status").stdout


def test_status_reports_health_and_changes_nothing(world):
    token, _ = creds(invoke("share", "42", "--name", "laptop").stdout)
    gone, _ = creds(invoke("share", "42", "--name", "desktop").stdout)
    invoke("share", "42", "--revoke", "desktop")
    world.get(token)
    before = snapshot_of(world)

    result = invoke("share", "42", "--status", "--json")
    report = json.loads(result.stdout)
    gateway = report["gateway"]
    assert gateway["reachable"] and gateway["installed"] and gateway["running"]
    assert gateway["version"] == gate.VERSION and gateway["source"] == gate.SOURCE
    assert gateway["matches_this_gpuctl"] and gateway["daemon_runs_installed_copy"]
    assert gateway["share_sshd_running"] and gateway["share_table"] == "ok"
    assert report["box"] == {"active": 1, "expired": 0, "revoked": 1}
    assert report["records"] == {"active": 1, "expired": 0, "revoked": 1, "pending_revocations": []}
    assert report["sync"]["in_sync"] is True and report["problems"] == []
    assert report["legacy"] == {"rental_publishes_model_port": False, "shares_with_owner_key": 0,
                                "shares_key_removed": 0}
    assert report["compatibility"]["model_bound_to_loopback"] and report["compatibility"]["share_port_published"]
    # Nothing in it opens anything.
    for secret in (token, gone, share.token_digest(token), world.share_keys()[0].split()[-2], "PRIVATE"):
        assert secret not in result.output
    assert result.stderr == ""

    table = invoke("share", "42", "--status")
    assert "running" in table.stdout and "nothing needs attention" in table.err
    assert snapshot_of(world) == before              # asked twice, changed nothing


def test_status_says_what_needs_attention_and_exits_nonzero(world):
    token, _ = creds(invoke("share", "42", "--name", "laptop").stdout)
    invoke("share", "42", "--name", "desktop")
    lost = world.record(1)["id"]
    state.update(42, lambda dep: dep.notes[share.NOTE].pop())           # this machine forgot one
    report = json.loads(invoke("share", "42", "--status", "--json", code=1).stdout)
    assert report["sync"]["in_sync"] is False and report["sync"]["on_box_only"] == [lost]
    assert any("--revoke-all" in p for p in report["problems"])

    invoke("share", "42", "--revoke-all")
    assert json.loads(invoke("share", "42", "--status", "--json").stdout)["problems"] == []

    token, _ = creds(invoke("share", "42", "--name", "again").stdout)
    subprocess.run([sys.executable, gate.__file__, "stop"], env=world.env, capture_output=True)
    down = invoke("share", "42", "--status", code=1)
    assert "not running" in down.stdout and "installed but not running" in down.err
    assert not gate.daemon_alive(gate.Store(world.home))                # asking did not start it

    world.reachable = False
    away = json.loads(invoke("share", "42", "--status", "--json", code=1).stdout)
    assert away["gateway"]["reachable"] is False and "Connection timed out" in away["gateway"]["detail"]
    assert any("could not be asked" in p for p in away["problems"])


def test_status_reports_pending_revocations_and_old_rentals(world):
    invoke("share", "42", "--name", "laptop")
    world.reachable = False
    invoke("share", "42", "--revoke", "laptop", code=1)
    world.reachable = True
    report = json.loads(invoke("share", "42", "--status", "--json", code=1).stdout)
    assert report["records"]["pending_revocations"] == [world.record()["id"]]
    assert any("revocations are pending" in p for p in report["problems"])
    invoke("share", "42", "--revoke", "laptop")

    old_share(world)                                  # and a rental from before all of this
    state.update(42, lambda dep: (dep.notes.pop(tunnel.BIND), dep.notes.pop(share.SHARE_PORT)))
    report = json.loads(invoke("share", "42", "--status", "--json", code=1).stdout)
    assert report["legacy"]["rental_publishes_model_port"] and report["legacy"]["shares_with_owner_key"] == 1
    assert report["compatibility"]["share_port_requested"] is False
    assert any("plain HTTP" in p for p in report["problems"])
    assert any("still hold your serving key" in p for p in report["problems"])


# --------------------------------------------------- public mode (experimental)


def test_a_public_share_is_tls_with_its_own_certificate_and_token(world):
    if not shutil.which("openssl"):
        pytest.skip("no openssl")
    refused = invoke("share", "42", "--public", code=1)
    assert "has no public port" in refused.err and "up … --public" in refused.err
    dep = state.find(42)
    dep.notes["public_port"] = world.public_port       # what `up --public` records
    state.save(dep)

    result = invoke("share", "42", "--public", "--name", "ci", "--script")
    token, text = creds(result.stdout)
    assert f"BASE_URL=https://{SHARE_AT[0]}:40123/v1" in text and "PRIVATE KEY" not in text
    assert world.share_keys() == [] and not world.sshd_running()      # no SSH at all for this kind
    cert = re.search(r"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", text, re.S).group()
    assert "It contains a credential" in result.err

    pinned = ssl.create_default_context(cadata=cert)
    pinned.check_hostname = False                      # the certificate names the instance's IP
    url = f"https://127.0.0.1:{world.public_port}/v1/models"
    ask = lambda t, **kw: httpx.get(url, headers={"Authorization": f"Bearer {t}"}, timeout=10, **kw)
    assert ask(token, verify=pinned).status_code == 200
    with pytest.raises(httpx.ConnectError):
        ask(token)                                     # not trusted by anyone who was not given it
    tunnel_token, _ = creds(invoke("share", "42").stdout)
    assert ask(tunnel_token, verify=pinned).status_code == 403    # a tunnel share is not a public one
    # The certificate's key went to the box and is kept nowhere on this machine.
    assert "PRIVATE KEY" not in state.STATE_FILE.read_text()
    assert state.find(42).notes[share.GATE]["tls_cert"].strip() == cert

    invoke("share", "42", "--revoke", "ci")
    assert ask(token, verify=pinned).status_code == 401
    assert world.record(0)["status"] == "revoked"
