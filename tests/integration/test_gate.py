"""The share gateway, run for real: its own process, a stand-in model server behind it.

Nothing here leaves loopback. The "box" is a short temporary directory with its
own authorized_keys; the "model server" is a thread that answers like vLLM and
insists on the upstream key, so a request that reaches it proves the gateway
let it through and swapped the credential.
"""
import hashlib
import json
import os
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from gpuctl import gate

GATE = gate.__file__
UPSTREAM_KEY = "owner-serving-key-never-shared"
OWNER_KEY = "ecdsa-sha2-nistp256 AAAAE2owner owner@laptop"


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def blob(n):
    return "AAAAC3NzaC1lZDI1NTE5AAAAI" + f"{n:040d}"


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _go(self):
        box = self.server
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        box.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if self.headers.get("Authorization") != f"Bearer {UPSTREAM_KEY}":
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/v1/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for n in range(400):
                    data = f"data: {n}\n\n".encode()
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    self.wfile.flush()
                    time.sleep(0.02)
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                box.hung_up.set()
            return
        if self.path == "/v1/slow":
            box.gate_open.wait(10)
        payload = json.dumps({"data": [{"id": "served"}], "echo": body.decode()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = _go


@pytest.fixture
def upstream():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    server.daemon_threads = True
    server.seen, server.hung_up, server.gate_open = [], threading.Event(), threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.gate_open.set()
    server.shutdown()
    server.server_close()


class Box:
    """One GPU box: a gateway home, an authorized_keys file, and `ctl`."""

    def __init__(self, upstream_port, **env):
        self.home = tempfile.mkdtemp(prefix="gate")
        self.keys = Path(self.home) / "authorized_keys"      # stands in for root's own file
        self.share_keys = Path(self.home) / "share_keys"     # the share sshd's, kept by the gateway
        self.port, self.ssh_port = free_port(), free_port()
        self.upstream_port = upstream_port
        self.env = dict(os.environ, GPUCTL_GATE_DIR=self.home,
                        GPUCTL_GATE_AUTHORIZED_KEYS=str(self.keys), **env)
        self.url = f"http://127.0.0.1:{self.port}"

    def run(self, *args, data=b""):
        return subprocess.run([sys.executable, GATE, *args], input=data, env=self.env,
                              capture_output=True, timeout=60)

    def ctl(self, *ops, ok=True):
        done = self.run("ctl", data=json.dumps({"ops": list(ops)}).encode())
        results = json.loads(done.stdout.decode().strip().splitlines()[-1])["results"]
        assert (done.returncode == 0) is ok, (results, done.stderr.decode())
        return results[-1]

    def configure(self, ssh=True, **more):
        return self.ctl({"op": "configure", "listen_port": self.port,
                         "upstream_port": self.upstream_port, "upstream_key": UPSTREAM_KEY,
                         **({"ssh_port": self.ssh_port} if ssh else {}), **more})

    def sshd_running(self):
        return gate.sshd_pid(gate.Store(self.home)) is not None

    def session(self, token):
        """A connection through the (stand-in) share sshd, using this token. Returns its pid."""
        with open(Path(self.home) / "fake_sessions", "a") as handle:
            handle.write(f"{self.port} {token}\n")
        pidfile = Path(self.home) / f"fake_session.{token}.pid"
        assert wait_for(pidfile.exists)
        assert wait_for(lambda: pidfile.read_text().strip().isdigit())
        return int(pidfile.read_text())

    def add(self, sid, token, *, name="", ttl=None, key=None, ok=True, **more):
        share = {"id": sid, "name": name, "token_sha256": hashlib.sha256(token.encode()).hexdigest(),
                 "expires_at": None if ttl is None else time.time() + ttl,
                 "pubkey": f"ssh-ed25519 {key}" if key else "", **more}
        return self.ctl({"op": "add", "share": share}, ok=ok)

    def get(self, token, path="/v1/models", **kw):
        return httpx.get(self.url + path, headers={"Authorization": f"Bearer {token}"},
                         timeout=10, **kw)

    def events(self):
        path = Path(self.home) / "audit.log"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def close(self):
        self.run("stop")
        shutil.rmtree(self.home, ignore_errors=True)


@pytest.fixture
def box(upstream):
    made = Box(upstream.server_address[1])
    made.configure()
    yield made
    made.close()


def wait_for(check, seconds=5.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return False


# ------------------------------------------------------------- authentication


def test_a_request_without_a_live_share_never_reaches_the_model(box, upstream):
    box.add("s0000001", "token-one")
    for headers in ({}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic token-one"},
                    {"Authorization": f"Bearer {UPSTREAM_KEY}"}):
        reply = httpx.get(box.url + "/v1/models", headers=headers, timeout=10)
        assert reply.status_code == 401 and reply.json()["error"]["code"] == "invalid_api_key"
    assert upstream.seen == []


def test_a_share_is_passed_on_with_the_owner_key_it_never_sees(box, upstream):
    box.add("s0000001", "token-one", name="laptop")
    reply = httpx.post(box.url + "/v1/chat/completions", json={"prompt": "the request body"},
                       headers={"Authorization": "Bearer token-one"}, timeout=10)
    assert reply.status_code == 200 and "the request body" in reply.json()["echo"]
    assert upstream.seen[-1]["auth"] == f"Bearer {UPSTREAM_KEY}"
    assert UPSTREAM_KEY not in reply.text and "token-one" not in str(upstream.seen)


def test_a_share_reaches_the_openai_api_and_nothing_else(box, upstream):
    box.add("s0000001", "token-one")
    for path in ("/metrics", "/", "/tokenize", "/v1"):
        assert box.get("token-one", path).status_code == 404
    assert upstream.seen == []


def test_a_stream_is_relayed_as_it_arrives(box):
    box.add("s0000001", "token-one")
    with httpx.stream("GET", box.url + "/v1/stream", timeout=10,
                      headers={"Authorization": "Bearer token-one"}) as reply:
        first = next(reply.iter_lines())
        assert reply.status_code == 200 and first == "data: 0"


# ---------------------------------------------------------------- revocation


def test_shares_are_independent_and_one_can_be_revoked_alone(box):
    box.keys.write_text(OWNER_KEY)
    box.add("s0000001", "token-one", name="laptop", key=blob(1))
    box.add("s0000002", "token-two", name="desktop", key=blob(2))
    assert box.get("token-one").status_code == box.get("token-two").status_code == 200
    options = f'restrict,port-forwarding,permitopen="127.0.0.1:{box.port}",command="/bin/false"'
    assert box.share_keys.read_text() == (f"{options} ssh-ed25519 {blob(1)} s0000001\n"
                                          f"{options} ssh-ed25519 {blob(2)} s0000002\n")

    result = box.ctl({"op": "revoke", "ids": ["s0000001"]})
    assert result["shares"]["s0000001"] == {
        "status": "revoked", "was": "active", "key": "absent", "sessions_closed": 0, "name": "laptop"}
    assert result["daemon"] == "ok" and result["sshd"] == "running"
    assert box.get("token-one").status_code == 401
    assert box.get("token-two").status_code == 200
    assert box.share_keys.read_text() == f"{options} ssh-ed25519 {blob(2)} s0000002\n"
    # The box's own authorized_keys is not the gateway's to touch.
    assert box.keys.read_text() == OWNER_KEY


def test_revoking_is_safe_to_repeat_and_reports_what_it_did_not_know(box):
    box.add("s0000001", "token-one")
    first = box.ctl({"op": "revoke", "ids": ["s0000001", "s0000009"]})
    again = box.ctl({"op": "revoke", "ids": ["s0000001", "s0000009"]})
    assert first["ok"] and again["ok"]
    assert again["shares"]["s0000001"]["was"] == "revoked"
    assert again["shares"]["s0000009"]["status"] == "unknown"
    assert [e["event"] for e in box.events()].count("share.revoked") == 1


def test_revoke_all_ends_every_share(box):
    box.add("s0000001", "token-one")
    box.add("s0000002", "token-two")
    result = box.ctl({"op": "revoke", "all": True})
    assert set(result["shares"]) == {"s0000001", "s0000002"}
    assert box.get("token-one").status_code == box.get("token-two").status_code == 401


def test_revoking_cuts_a_reply_that_is_still_streaming(box, upstream):
    box.add("s0000001", "token-one")
    box.add("s0000002", "token-two")
    lines, done = {"s0000001": 0, "s0000002": 0}, {}

    def read(sid, token):
        try:
            with httpx.stream("GET", box.url + "/v1/stream", timeout=20,
                              headers={"Authorization": f"Bearer {token}"}) as reply:
                for _ in reply.iter_lines():
                    lines[sid] += 1
            done[sid] = "finished"
        except httpx.HTTPError:
            done[sid] = "cut"

    readers = [threading.Thread(target=read, args=pair, daemon=True)
               for pair in (("s0000001", "token-one"), ("s0000002", "token-two"))]
    for reader in readers:
        reader.start()
    assert wait_for(lambda: min(lines.values()) > 4)
    result = box.ctl({"op": "revoke", "ids": ["s0000001"]})
    assert result["shares"]["s0000001"]["sessions_closed"] == 1
    readers[0].join(3)
    assert done.get("s0000001") == "cut" and lines["s0000001"] < 800
    assert upstream.hung_up.wait(3)          # and the model stops generating for it
    readers[1].join(15)
    assert done.get("s0000002") == "finished"   # the other share's stream ran to its end


def test_a_legacy_key_can_be_stripped_by_its_blob_alone(box):
    box.keys.write_text(f"{OWNER_KEY}\nrestrict ssh-ed25519 {blob(7)}\n")
    result = box.ctl({"op": "revoke", "ids": [], "blobs": [blob(7)]})
    assert result["ok"] and result["blobs_present"] == []
    assert box.keys.read_text() == f"{OWNER_KEY}\n"


def test_a_legacy_key_that_cannot_be_removed_is_not_reported_as_removed(upstream, tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    made = Box(upstream.server_address[1])
    made.keys = tmp_path / "ssh" / "authorized_keys"
    made.keys.parent.mkdir()
    made.env["GPUCTL_GATE_AUTHORIZED_KEYS"] = str(made.keys)
    made.keys.write_text(f"restrict ssh-ed25519 {blob(1)}\n")
    made.configure()
    try:
        made.keys.parent.chmod(0o500)        # the file cannot be replaced
        result = made.ctl({"op": "revoke", "ids": [], "blobs": [blob(1)]}, ok=False)
        assert not result["ok"] and result["blobs_present"] == [blob(1)] and result["error"]
    finally:
        made.keys.parent.chmod(0o700)
        made.close()


def test_a_share_key_that_cannot_be_taken_out_is_not_reported_as_revoked(box):
    box.add("s0000001", "token-one", key=blob(1))
    listed = box.share_keys.read_text()
    box.share_keys.unlink()
    box.share_keys.mkdir()                   # nothing can be written over it now
    (box.share_keys / "was").write_text(listed)
    try:
        result = box.ctl({"op": "revoke", "ids": ["s0000001"]}, ok=False)
        assert not result["ok"] and result["shares"]["s0000001"]["key"] == "present"
        assert "key file" in result["error"]
        assert box.get("token-one").status_code == 401       # the token is dead all the same
        time.sleep(2.5)                                       # the daemon keeps failing quietly
        assert [e["event"] for e in box.events()].count("sshd.sync_failed") == 1
    finally:
        shutil.rmtree(box.share_keys)
    assert box.ctl({"op": "revoke", "ids": ["s0000001"]})["shares"]["s0000001"]["key"] == "absent"


def test_the_ssh_connection_that_carried_a_revoked_share_is_ended(box, upstream):
    """Each connection is a child of the share sshd; revoking ends the one that used the share."""
    box.add("s0000001", "token-one", key=blob(1))
    box.add("s0000002", "token-two", key=blob(2))
    one, two = box.session("token-one"), box.session("token-two")
    assert wait_for(lambda: sum(r["in_flight"] for r in box.ctl({"op": "list"})["shares"]) == 2)
    status = box.ctl({"op": "status"})
    assert status["sshd"] == {"running": True, "wanted": True, "connections": 2} and status["in_flight"] == 2

    result = box.ctl({"op": "revoke", "ids": ["s0000001"]})
    assert result["killed"] == [one]
    assert wait_for(lambda: not os.path.exists(f"/proc/{one}"))
    assert os.path.exists(f"/proc/{two}")             # the other share's connection is left alone
    assert result["sshd"] == "running"

    # With the last tunnel share gone there is nothing for the share sshd to do.
    result = box.ctl({"op": "revoke", "ids": ["s0000002"]})
    assert wait_for(lambda: not os.path.exists(f"/proc/{two}"))
    assert wait_for(lambda: not box.sshd_running())
    assert result["sshd"].startswith("stopped")


# ------------------------------------------------------------------ expiry


def test_expiry_is_enforced_on_the_box_and_cuts_what_is_running(box, upstream):
    box.add("s0000001", "token-one", ttl=1.5, key=blob(1))
    box.add("s0000002", "token-two", ttl=3600, key=blob(2))
    assert blob(1) in box.share_keys.read_text()
    state = {}

    def read():
        try:
            with httpx.stream("GET", box.url + "/v1/stream", timeout=20,
                              headers={"Authorization": "Bearer token-one"}) as reply:
                for _ in reply.iter_lines():
                    pass
            state["end"] = "finished"
        except httpx.HTTPError:
            state["end"] = "cut"

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    assert box.get("token-one").status_code == 200
    # Nothing is asked of the gateway from here on: the box acts by its own clock.
    assert wait_for(lambda: state.get("end") == "cut", 6)
    assert box.get("token-one").status_code == 401
    assert box.get("token-two").status_code == 200
    assert wait_for(lambda: blob(1) not in box.share_keys.read_text())
    assert blob(2) in box.share_keys.read_text()
    assert wait_for(lambda: [e for e in box.events() if e["event"] == "share.expired"])
    assert [r["status"] for r in box.ctl({"op": "list"})["shares"]] == ["expired", "active"]


def test_expiry_and_revocation_hold_across_a_restart(box):
    box.add("s0000001", "token-old", ttl=0.5)
    box.add("s0000002", "token-live", ttl=3600)
    box.add("s0000003", "token-gone")
    box.ctl({"op": "revoke", "ids": ["s0000003"]})
    time.sleep(0.6)
    box.run("stop")
    with pytest.raises(httpx.ConnectError):
        box.get("token-live")                # no gateway, no access: a share fails closed
    assert box.run("start").returncode == 0
    assert box.get("token-old").status_code == 401
    assert box.get("token-gone").status_code == 401
    assert box.get("token-live").status_code == 200
    assert box.ctl({"op": "list"})["shares"][1]["requests"] == 1


# ------------------------------------------------------------------- limits


def test_limits_are_per_share(box, upstream):
    box.add("s0000001", "token-one", limits={"requests": 2})
    box.add("s0000002", "token-two", limits={"rpm": 2})
    box.add("s0000003", "token-three", limits={"concurrent": 1})
    assert [box.get("token-one").status_code for _ in range(3)] == [200, 200, 429]
    codes = [box.get("token-two") for _ in range(3)]
    assert [c.status_code for c in codes] == [200, 200, 429] and int(codes[2].headers["Retry-After"]) >= 1

    with ThreadPoolExecutor(2) as pool:
        slow = pool.submit(box.get, "token-three", "/v1/slow")
        assert wait_for(lambda: box.ctl({"op": "list"})["shares"][2]["in_flight"] == 1)
        assert box.get("token-three").status_code == 429
        upstream.gate_open.set()
        assert slow.result().status_code == 200
    assert box.get("token-three").status_code == 200


# ------------------------------------------------------- what is kept, and how


def test_nothing_secret_is_stored_and_everything_is_private(box):
    box.add("s0000001", "token-one", name="laptop")
    httpx.post(box.url + "/v1/chat/completions", content=b'{"prompt": "private words"}',
               headers={"Authorization": "Bearer token-one", "Content-Type": "application/json"})
    httpx.get(box.url + "/v1/models", headers={"Authorization": "Bearer a-wrong-token"})
    box.ctl({"op": "revoke", "ids": ["s0000001"]})
    box.run("stop")                          # flushes usage
    home = Path(box.home)
    assert stat.S_IMODE(home.stat().st_mode) == 0o700
    for path in home.iterdir():
        if path.name == "authorized_keys" or path.is_socket():
            continue
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name
        text = path.read_text()
        assert "token-one" not in text and "a-wrong-token" not in text, path.name
        assert "private words" not in text, path.name
        if path.name != "config.json":       # the box already holds that key in its environment
            assert UPSTREAM_KEY not in text, path.name
    events = [e["event"] for e in box.events()]
    assert events[:2] == ["gate.start", "share.added"]
    assert "share.first_use" in events and "share.revoked" in events


@pytest.mark.parametrize("bad", [
    {"id": "../etc"}, {"id": "s0000001", "token_sha256": "short"},
    {"id": "s0000001", "name": "has space"}, {"id": "s0000001", "expires_at": -5},
    {"id": "s0000001", "expires_at": True}, {"id": "s0000001", "limits": {"rpm": 0}},
    {"id": "s0000001", "limits": {"tokens": 5}},
    {"id": "s0000001", "pubkey": 'command="x" ssh-ed25519 AAAA'},
])
def test_a_malformed_share_is_refused(box, bad):
    share = {"id": "s0000001", "token_sha256": "0" * 64, "expires_at": None, **bad}
    result = box.ctl({"op": "add", "share": share}, ok=False)
    assert not result["ok"] and "bad" in result["error"]
    assert box.ctl({"op": "list"})["shares"] == []


def test_ids_and_active_names_are_unique(box):
    box.add("s0000001", "token-one", name="laptop")
    assert "already exists" in box.add("s0000001", "token-x", ok=False)["error"]
    assert "already named" in box.add("s0000002", "token-two", name="laptop", ok=False)["error"]
    box.ctl({"op": "revoke", "ids": ["s0000001"]})
    box.add("s0000002", "token-two", name="laptop")      # the name is free again
    assert box.get("token-two").status_code == 200


def test_shares_created_at_the_same_moment_all_land(box):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: box.add(f"s000001{n}", f"token-{n}"), range(8)))
    assert len(box.ctl({"op": "list"})["shares"]) == 8
    assert all(box.get(f"token-{n}").status_code == 200 for n in range(8))


def test_listing_shows_use_and_no_credential(box):
    box.add("s0000001", "token-one", name="laptop", ttl=3600)
    box.get("token-one")
    row = box.ctl({"op": "list"})["shares"][0]
    assert row["requests"] == 1 and row["last_used"] == pytest.approx(time.time(), abs=30)
    assert row["status"] == "active" and row["name"] == "laptop"
    assert "token" not in json.dumps(row) and hashlib.sha256(b"token-one").hexdigest() not in json.dumps(row)


def test_a_changed_setting_restarts_the_daemon_and_an_unchanged_one_does_not(box):
    assert box.configure()["changed"] is False
    box.add("s0000001", "token-one")
    box.port = free_port()
    box.url = f"http://127.0.0.1:{box.port}"
    assert box.configure()["changed"] is True
    assert box.get("token-one").status_code == 200


# ---------------------------------------------------------------- the pieces


def test_strip_keys_keeps_every_other_byte(tmp_path):
    path = tmp_path / "authorized_keys"
    path.write_text(f"# note\n{OWNER_KEY}\n\nrestrict,permitopen=\"x\" ssh-ed25519 {blob(1)}\nlast-without-newline")
    path.chmod(0o600)
    assert gate.strip_keys(str(path), [blob(1), "", blob(9)]) == 1
    assert path.read_text() == f"# note\n{OWNER_KEY}\n\nlast-without-newline"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert gate.strip_keys(str(path), [blob(1)]) == 0
    assert gate.strip_keys(str(tmp_path / "absent"), [blob(1)]) == 0
    assert list(tmp_path.iterdir()) == [path]            # no temp file left behind


def test_a_key_blob_only_matches_as_a_whole_field(tmp_path):
    path = tmp_path / "authorized_keys"
    path.write_text(f"ssh-ed25519 {blob(1)}extra comment\n")
    assert gate.strip_keys(str(path), [blob(1)]) == 0
    assert gate.keys_present(str(path), [blob(1)]) == set()


def test_the_process_behind_a_loopback_connection_is_found():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        with socket.create_connection(listener.getsockname()) as client:
            accepted, peer = listener.accept()
            with accepted:
                assert os.getpid() in gate.peer_pids(peer[1], listener.getsockname()[1], comms=None)
                assert gate.peer_pids(peer[1], listener.getsockname()[1], comms=("sshd",)) == []
                assert client.getsockname()[1] == peer[1]


def test_only_a_connection_of_the_share_sshd_is_ever_signalled(monkeypatch):
    """Not the box's own sshd, not its sessions, not a pid that was reused."""
    listener = subprocess.Popen(["sh", "-c", "sleep 30 & sleep 31 & wait"])
    stranger = subprocess.Popen(["sleep", "30"])
    try:
        monkeypatch.setattr(gate, "SESSION_COMMS", ("sleep",))
        assert wait_for(lambda: len(gate.sshd_sessions(listener.pid)) == 2)
        ours = gate.sshd_sessions(listener.pid)[0]
        started = gate._started(ours)
        assert not gate.kill_session(ours, started, None)                   # no share sshd running
        assert not gate.kill_session(ours, "another-start-time", listener.pid)       # a recycled pid
        assert not gate.kill_session(stranger.pid, gate._started(stranger.pid), listener.pid)
        assert not gate.kill_session(listener.pid, gate._started(listener.pid), listener.pid)
        assert not gate.kill_session(1, gate._started(1), listener.pid)
        assert stranger.poll() is None and os.path.exists(f"/proc/{ours}")
        assert gate.kill_session(ours, started, listener.pid)
        assert wait_for(lambda: len(gate.sshd_sessions(listener.pid)) == 1)
    finally:
        subprocess.run(["pkill", "-P", str(listener.pid)])
        listener.kill()
        stranger.kill()


# ------------------------------------------------------- the public endpoint


@pytest.fixture
def certificate(tmp_path):
    if not shutil.which("openssl"):
        pytest.skip("no openssl")
    key, cert = tmp_path / "tls.key", tmp_path / "tls.crt"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                    "-nodes", "-keyout", str(key), "-out", str(cert), "-days", "2",
                    "-subj", "/CN=gpuctl-test", "-addext", "subjectAltName=IP:127.0.0.1"],
                   check=True, capture_output=True)
    return cert, key


def test_public_access_is_tls_with_a_token_and_only_for_shares_made_public(box, certificate):
    cert, key = certificate
    public = free_port()
    box.configure(tls={"port": public, "cert": cert.read_text(), "key": key.read_text()})
    box.add("s0000001", "token-tunnel")
    box.add("s0000002", "token-public", public=True)
    pinned = ssl.create_default_context(cafile=str(cert))
    url = f"https://127.0.0.1:{public}/v1/models"

    def ask(token, **kw):
        return httpx.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=10, **kw)

    assert ask("token-public", verify=pinned).status_code == 200
    assert ask("token-tunnel", verify=pinned).status_code == 403
    assert ask("nope", verify=pinned).status_code == 401
    with pytest.raises(httpx.ConnectError):
        ask("token-public")                  # a client that was not given the certificate refuses
    with pytest.raises(httpx.HTTPError):
        httpx.get(url.replace("https", "http"), timeout=5)   # no plain HTTP on that port
    assert box.get("token-tunnel").status_code == 200        # the tunnel side is unchanged
    assert stat.S_IMODE((Path(box.home) / "tls.key").stat().st_mode) == 0o600


# ------------------------------------------------- found in review, kept fixed


@pytest.mark.parametrize("path", ["/v1/../metrics", "/v1/%2e%2e/metrics", "/v1/%2E%2E/metrics",
                                  "/v1//metrics", "/v1/a/./b", "/v1/a%2f..%2fb", "/v1/..", "/v1/a%5cb"])
def test_a_path_that_could_climb_out_of_v1_is_refused(box, upstream, path):
    box.add("s0000001", "tok-a")
    with socket.create_connection(("127.0.0.1", box.port), timeout=5) as conn:   # raw: clients tidy paths
        conn.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer tok-a\r\n\r\n".encode())
        assert conn.recv(4096).startswith(b"HTTP/1.1 404")
    assert upstream.seen == []


def test_a_client_that_trickles_its_headers_is_dropped(upstream):
    box = Box(upstream.server_address[1], GPUCTL_GATE_HEAD_TIMEOUT="1")
    try:
        box.configure()
        box.add("s0000001", "tok-a")
        with socket.create_connection(("127.0.0.1", box.port), timeout=10) as slow:
            slow.sendall(b"GET /v1/models HTTP/1.1\r\nHost: x\r\n")
            started, closed = time.time(), False
            while time.time() - started < 8 and not closed:
                time.sleep(0.4)
                try:
                    slow.sendall(b"X-Slow: 1\r\n")      # each byte would reset a per-read timeout
                    slow.settimeout(0.05)
                    closed = slow.recv(1) == b""
                except TimeoutError:
                    pass
                except OSError:
                    closed = True
            assert closed and time.time() - started < 6
        assert box.get("tok-a").status_code == 200      # and nobody else noticed
    finally:
        box.close()


def test_a_request_body_is_passed_on_whole_and_a_short_one_gets_no_reply(box, upstream):
    """The body is relayed as it arrives, not held in memory first."""
    box.add("s0000001", "tok-a")
    body = os.urandom(3 * 1024 * 1024).hex().encode()
    reply = httpx.post(box.url + "/v1/chat/completions", content=body, timeout=30,
                       headers={"Authorization": "Bearer tok-a"})
    assert reply.status_code == 200 and upstream.seen[-1]["body"] == body
    with socket.create_connection(("127.0.0.1", box.port), timeout=5) as conn:
        conn.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer tok-a\r\n"
                     b"Content-Length: 1000\r\n\r\nonly this much")
        conn.shutdown(socket.SHUT_WR)
        conn.settimeout(5)
        assert conn.recv(100) == b""     # the model server saw a request cut short, as it was
    assert box.get("tok-a").status_code == 200


def test_a_stale_pid_file_never_gets_another_process_killed(box):
    """After a crash the number in gate.pid may belong to anything."""
    box.add("s0000001", "tok-a", key=blob(1))
    daemon = int((Path(box.home) / "gate.pid").read_text())
    os.kill(daemon, signal.SIGKILL)
    assert wait_for(lambda: not gate.daemon_alive(gate.Store(box.home)))
    bystander = subprocess.Popen(["sleep", "30"])
    try:
        (Path(box.home) / "gate.pid").write_text(str(bystander.pid))
        report = box.ctl({"op": "revoke", "ids": ["s0000001"]})
        assert report["daemon"] == "down" and report["shares"]["s0000001"]["key"] == "absent"
        box.run("stop")
        assert bystander.poll() is None
    finally:
        bystander.kill()


def test_an_unreadable_share_table_lets_nobody_in_and_is_never_written_over_blind(box):
    box.add("s0000001", "tok-a", key=blob(1))
    table = Path(box.home) / "shares.json"
    table.write_text("{ not json")
    assert wait_for(lambda: box.get("tok-a").status_code == 401)
    # The key file follows the table, so the key went with it, and so did the sshd.
    assert wait_for(lambda: box.share_keys.read_text() == "")
    assert wait_for(lambda: not box.sshd_running())
    assert "unreadable" in box.add("s0000002", "tok-b", ok=False)["error"]
    assert table.read_text() == "{ not json"
    assert box.ctl({"op": "status"})["table"] == "unreadable"

    reset = box.ctl({"op": "revoke", "ids": ["s0000001"]})
    assert reset["shares"]["s0000001"] == {"status": "unknown", "key": "absent", "sessions_closed": 0}
    assert reset["table"] == "reset"
    assert list(Path(box.home).glob("shares.json.unreadable-*"))
    assert any(e["event"] == "shares.unreadable_reset" for e in box.events())
    box.add("s0000003", "tok-c")
    assert box.get("tok-c").status_code == 200 and box.get("tok-a").status_code == 401


def test_strip_keys_edits_the_file_a_link_points_to_and_leaves_no_scraps(tmp_path):
    real, link = tmp_path / "real_keys", tmp_path / "authorized_keys"
    real.write_text(f"{OWNER_KEY}\nssh-ed25519 {blob(1)}\n")
    link.symlink_to(real)
    assert gate.strip_keys(str(link), [blob(1)]) == 1
    assert link.is_symlink() and real.read_text() == f"{OWNER_KEY}\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["authorized_keys", "real_keys"]


def test_a_share_without_a_limit_still_cannot_take_every_slot(box, upstream, monkeypatch):
    monkeypatch.setattr(gate, "DEFAULT_CONCURRENT", 2)
    live = gate.Gate(gate.Store(box.home))
    share = {"id": "s0000001", "limits": {}}
    first, second = (live.enter(share, socket.socket())[0] for _ in range(2))
    assert first and second
    session, refused = live.enter(share, socket.socket())
    assert session is None and refused[0] == 429
    live.leave(first)
    assert live.enter(share, socket.socket())[0]


# -------------------------------------------------------------- the share sshd


def test_the_share_sshd_runs_only_while_a_tunnel_share_is_live(box):
    ready = box.configure()["ssh"]
    assert ready["state"] == "ready" and ready["port"] == box.ssh_port
    assert ready["host_key"].startswith("ssh-ed25519 AAAA") and ready["user"]
    assert not box.sshd_running()                       # configured, not started
    box.add("s0000001", "token-only")                   # a share with no SSH key needs none
    assert not box.sshd_running()
    box.add("s0000002", "tok-b", key=blob(2), ttl=2)
    assert box.sshd_running()
    assert wait_for(lambda: not box.sshd_running(), 8)  # it expired, by the box's own clock
    box.add("s0000003", "tok-c", key=blob(3))
    assert box.sshd_running()
    box.run("stop")
    assert not box.sshd_running() and not gate.daemon_alive(gate.Store(box.home))


def test_the_share_sshd_comes_back_with_the_daemon(box):
    """After a container restart nothing is running; `gate.py start` is all onstart calls."""
    box.add("s0000001", "tok-a", key=blob(1))
    host_key = (Path(box.home) / "ssh_host_ed25519_key.pub").read_text()
    box.run("stop")
    assert not box.sshd_running()
    assert box.run("start").returncode == 0
    assert wait_for(box.sshd_running) and box.get("tok-a").status_code == 200
    assert (Path(box.home) / "ssh_host_ed25519_key.pub").read_text() == host_key   # same identity


def test_a_box_with_no_share_port_takes_token_shares_but_no_tunnel_shares(upstream):
    made = Box(upstream.server_address[1])
    try:
        assert made.configure(ssh=False)["ssh"] == {
            "state": "unavailable", "note": "this rental has no port for share connections"}
        made.add("s0000001", "tok-a")
        assert made.get("tok-a").status_code == 200
        assert "cannot take tunnel shares" in made.add("s0000002", "tok-b", key=blob(2), ok=False)["error"]
        assert made.get("tok-b").status_code == 401
        assert not made.share_keys.exists() or made.share_keys.read_text() == ""
    finally:
        made.close()


def test_a_configuration_sshd_rejects_means_no_tunnel_shares_and_says_why(upstream):
    made = Box(upstream.server_address[1], FAKE_SSHD_REJECT="1")
    try:
        ssh = made.configure()["ssh"]
        assert ssh["state"] == "unavailable" and "Bad configuration option" in ssh["note"]
        assert "cannot take tunnel shares" in made.add("s0000001", "tok-a", key=blob(1), ok=False)["error"]
        assert not made.sshd_running()
    finally:
        made.close()


def test_nothing_of_the_boxs_own_sshd_is_read_or_written(box):
    """Owner access cannot be affected by something that never touches it."""
    box.keys.write_text(OWNER_KEY)
    before = box.keys.stat().st_mtime_ns
    box.add("s0000001", "tok-a", key=blob(1), ttl=1.2)
    box.add("s0000002", "tok-b", key=blob(2))
    assert wait_for(lambda: blob(1) not in box.share_keys.read_text(), 6)
    box.ctl({"op": "revoke", "all": True})
    assert box.keys.read_text() == OWNER_KEY and box.keys.stat().st_mtime_ns == before
    config = (Path(box.home) / "sshd_config").read_text()
    assert "/etc/ssh" not in config and str(box.keys) not in config
    assert stat.S_IMODE((Path(box.home) / "ssh_host_ed25519_key").stat().st_mode) == 0o600


def test_revoke_all_answers_for_named_shares_the_table_no_longer_holds(box):
    """Found on a rented box: after a damaged table was reset, `--revoke-all` could never finish."""
    box.add("s0000001", "tok-a", key=blob(1))
    box.add("s0000002", "tok-b")
    (Path(box.home) / "shares.json").write_text("{ not json")
    first = box.ctl({"op": "revoke", "all": True, "ids": ["s0000001", "s0000002"]})
    assert first["table"] == "reset"
    assert {sid: (row["status"], row["key"]) for sid, row in first["shares"].items()} == {
        "s0000001": ("unknown", "absent"), "s0000002": ("unknown", "absent")}
    assert box.share_keys.read_text() == "" and not box.sshd_running()
    again = box.ctl({"op": "revoke", "all": True, "ids": ["s0000001", "s0000009"]})    # and on a retry
    assert again["ok"] and again["table"] == "ok" and set(again["shares"]) == {"s0000001", "s0000009"}


def test_a_share_sshd_that_dies_or_loses_its_configuration_is_brought_back(box):
    box.add("s0000001", "tok-a", key=blob(1))
    store = gate.Store(box.home)
    first = gate.sshd_pid(store)
    os.kill(first, signal.SIGTERM)                   # the listener dies
    assert wait_for(lambda: gate.sshd_pid(store) not in (None, first))
    second = gate.sshd_pid(store)
    os.unlink(store.sshd_config_path)                # and then its configuration is lost as well
    os.kill(second, signal.SIGTERM)
    assert wait_for(lambda: gate.sshd_pid(store) not in (None, second))
    assert os.path.exists(store.sshd_config_path)
    assert box.ctl({"op": "status"})["sshd"] == {"running": True, "wanted": True, "connections": 0}


def test_status_says_when_the_share_sshd_is_needed_and_not_running(box):
    box.add("s0000001", "tok-a", key=blob(1))
    box.add("s0000002", "tok-b")
    assert box.ctl({"op": "status"})["sshd"]["wanted"] is True
    box.run("stop")                                  # nothing is there to bring it back now
    assert box.ctl({"op": "status"})["sshd"] == {"running": False, "wanted": True, "connections": 0}
    box.ctl({"op": "revoke", "ids": ["s0000001"]})   # only a token share is left
    assert box.ctl({"op": "status"})["sshd"]["wanted"] is False


def test_stopping_the_gateway_stops_the_share_sshd_after_the_daemon(box, monkeypatch):
    """Stopped first, it was started again by the daemon's next tick and left running."""
    box.add("s0000001", "tok-a", key=blob(1))
    store, real, seen = gate.Store(box.home), gate.stop_sshd, []

    def stop_sshd(store):
        seen.append(gate.daemon_alive(store))
        return real(store)

    monkeypatch.setattr(gate, "stop_sshd", stop_sshd)
    assert box.sshd_running() and gate.stop(store) is True
    assert seen == [False]                           # the daemon was already gone
    time.sleep(1.5)                                  # and nothing brings the sshd back
    assert not box.sshd_running() and not gate.daemon_alive(store)


def test_status_reports_health_and_writes_nothing(box):
    box.add("s0000001", "tok-a", key=blob(1), name="laptop")
    box.add("s0000002", "tok-b", ttl=0.5)
    box.add("s0000003", "tok-c")
    box.ctl({"op": "revoke", "ids": ["s0000003"]})
    assert wait_for(lambda: box.ctl({"op": "status"})["shares"]["expired"] == 1)
    assert wait_for(lambda: any(e["event"] == "share.expired" for e in box.events()))   # the daemon is done writing
    files = {p.name: p.stat().st_mtime_ns for p in Path(box.home).iterdir() if p.name != "usage.json"}
    report = box.ctl({"op": "status"})
    assert report["shares"] == {"active": 1, "expired": 1, "revoked": 1}
    assert report["daemon"]["running"] and report["daemon"]["current"] and report["table"] == "ok"
    assert report["version"] == gate.VERSION and report["source"] == gate.SOURCE
    assert report["sshd"]["running"] and report["stray_keys"] == []
    assert report["ids"] == {"s0000001": "active", "s0000002": "expired", "s0000003": "revoked"}
    text = json.dumps(report)
    for secret in (UPSTREAM_KEY, "tok-a", hashlib.sha256(b"tok-a").hexdigest(), blob(1)):
        assert secret not in text
    assert {p.name: p.stat().st_mtime_ns for p in Path(box.home).iterdir()
            if p.name != "usage.json"} == files

    box.run("stop")
    down = box.ctl({"op": "status"})
    assert down["daemon"] == {"running": False, "version": None, "source": None,
                              "started_at": None, "current": False}
    assert not gate.daemon_alive(gate.Store(box.home))          # asking did not start it


def test_a_newer_copy_of_the_gateway_replaces_the_running_one(box):
    """The daemon is restarted when the file it was started from is no longer the file on disk."""
    box.add("s0000001", "tok-a")
    old = int((Path(box.home) / "gate.pid").read_text())
    copy = Path(box.home) / "gate.py"
    copy.write_text(Path(GATE).read_text() + "\n# a later build\n")
    done = subprocess.run([sys.executable, str(copy), "ctl"], env=box.env, capture_output=True,
                          input=json.dumps({"ops": [{"op": "configure", "listen_port": box.port,
                                                     "upstream_port": box.upstream_port}]}).encode())
    assert done.returncode == 0, done.stderr
    assert wait_for(lambda: int((Path(box.home) / "gate.pid").read_text()) != old)
    assert box.get("tok-a").status_code == 200           # the share table carried over
    status = json.loads(subprocess.run([sys.executable, str(copy), "ctl"], env=box.env, capture_output=True,
                                       input=b'{"op": "status"}').stdout)["results"][0]
    assert status["daemon"]["current"] and status["source"] != gate.SOURCE
