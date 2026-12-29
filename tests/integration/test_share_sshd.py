"""The share sshd for real: OpenSSH's sshd and ssh, the gateway and the share script, on loopback.

Everything else in this directory uses a stand-in for sshd, which proves the
gateway's bookkeeping. What a share's key can and cannot do is decided by
OpenSSH, so these tests ask OpenSSH. They need `sshd`, `ssh` and `ssh-keygen`
installed, run without root, open loopback ports only, and skip where sshd is
missing or will not start for an ordinary user.

A second sshd plays the owner's own: started by the test, with its own
authorized_keys. Nothing here may change it, and nothing may end its sessions.
"""
import contextlib
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from gpuctl import gate, opencode, share

SSHD = shutil.which("sshd") or next((p for p in ("/usr/sbin/sshd", "/usr/local/sbin/sshd")
                                     if os.access(p, os.X_OK)), None)
pytestmark = pytest.mark.skipif(
    not (SSHD and shutil.which("ssh") and shutil.which("ssh-keygen")),
    reason="needs sshd, ssh and ssh-keygen")

OWNER_KEY = "owner-serving-key"
OTHER_HOST_KEY = "AAAAC3NzaC1lZDI1NTE5AAAAIGJveC1ob3N0LWtleS1mb3ItdGhlLXRlc3RzLTAwMDAw"


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def listening(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
        return True
    except OSError:
        return False


def wait_for(check, seconds=8.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return False


class Model(BaseHTTPRequestHandler):
    """Stands in for vLLM: answers only the owner's serving key."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        ok = self.headers.get("Authorization") == f"Bearer {OWNER_KEY}"
        if self.path == "/v1/slow" and ok:
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            with contextlib.suppress(OSError):
                for _ in range(3000):
                    data = b"data: x\n\n"
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    time.sleep(0.02)
            return
        body = b'{"data":[{"id":"served"}]}' if ok else b"{}"
        self.send_response(200 if ok else 401)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Rig:
    """A box: a model, the gateway with its share sshd, and the owner's own sshd."""

    def __init__(self, root: Path):
        self.root, self.procs, self.homes = root, [], []
        self.model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
        self.model.daemon_threads = True
        threading.Thread(target=self.model.serve_forever, daemon=True).start()
        self.model_port, self.gate_port, self.share_port, self.owner_port = (
            self.model.server_address[1], free_port(), free_port(), free_port())
        self.env = {k: v for k, v in os.environ.items() if k != "SSH_AUTH_SOCK"}

        # The owner's sshd and key, as Vast would have set them up.
        for name in ("owner_host", "owner"):
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", str(root / name)],
                           check=True)
        self.owner_keys = root / "authorized_keys"
        self.owner_keys.write_text(" ".join((root / "owner.pub").read_text().split()[:2]))
        self.owner_keys.chmod(0o600)
        (root / "owner_sshd_config").write_text(
            f"Port {self.owner_port}\nListenAddress 127.0.0.1\nHostKey {root}/owner_host\n"
            f"PidFile {root}/owner_sshd.pid\nAuthorizedKeysFile {self.owner_keys}\n"
            f"StrictModes no\nUsePAM no\nPasswordAuthentication no\n")
        self.owner_sshd = subprocess.Popen(
            [SSHD, "-D", "-e", "-f", str(root / "owner_sshd_config")],
            stdin=subprocess.DEVNULL, stderr=open(root / "owner_sshd.log", "w"))
        self.procs.append(self.owner_sshd)
        if not wait_for(lambda: listening(self.owner_port) or self.owner_sshd.poll() is not None) \
                or self.owner_sshd.poll() is not None:
            pytest.skip("sshd will not start for this user here: "
                        + (root / "owner_sshd.log").read_text().strip()[-200:])
        self.owner_before = (self.owner_keys.read_bytes(), self.owner_keys.stat().st_mtime_ns,
                             (root / "owner_sshd_config").read_bytes())
        owner_host = (root / "owner_host.pub").read_text().split()
        (root / "owner_known").write_text(f"[127.0.0.1]:{self.owner_port} {owner_host[0]} {owner_host[1]}\n")

        # The gateway, installed and driven the way gpuctl does it over ssh.
        self.home = root / "gate"
        self.gate_env = dict(self.env, GPUCTL_GATE_DIR=str(self.home), GPUCTL_GATE_SSHD=SSHD,
                             GPUCTL_GATE_SSHD_STRICT="no", GPUCTL_GATE_SSH_LISTEN="127.0.0.1",
                             GPUCTL_GATE_AUTHORIZED_KEYS=str(self.owner_keys))

        def run(command, data):
            done = subprocess.run(["bash", "-c", command], input=data, env=self.gate_env, capture_output=True)
            return done.returncode, done.stdout.decode(), done.stderr.decode()

        self.client = share.GateClient(run)
        configured = self.client.call_ok({
            "op": "configure", "listen_port": self.gate_port, "upstream_port": self.model_port,
            "upstream_key": OWNER_KEY, "ssh_port": self.share_port})[0]
        self.ssh = configured["ssh"]
        assert self.ssh["state"] == "ready", self.ssh
        self.known = f"[127.0.0.1]:{self.share_port} {self.ssh['host_key']}"
        self.count = 0

    # -- shares

    def add(self, name, ttl=3600.0):
        self.count += 1
        sid = "s%07d" % self.count
        token = share.new_token()
        private, public = share.new_keypair()
        self.client.call_ok({"op": "add", "share": {
            "id": sid, "name": name, "token_sha256": share.token_digest(token),
            "expires_at": None if ttl is None else time.time() + ttl, "pubkey": public}})
        key = self.root / f"{sid}.key"
        key.write_text(private)
        key.chmod(0o600)
        (self.root / "share_known").write_text(self.known + "\n")
        return {"id": sid, "token": token, "private": private, "public": public, "key": key}

    def script(self, made, local_port, known=None):
        block = opencode.provider_block(display_name="t", endpoint="http://127.0.0.1:1",
                                        serve_key=made["token"], model_id="served",
                                        context_len=1000, max_output=100)
        return share.build_script(
            instance_id=42, share_id=made["id"], label="local", ssh_host="127.0.0.1",
            ssh_port=self.share_port, ssh_user=self.ssh["user"], remote_port=self.gate_port,
            local_port=local_port, private_key=made["private"], known_hosts=[known or self.known],
            block=block, model_id="served", with_cline=False, expires="soon")

    def run_script(self, text, home_name):
        home = self.root / home_name
        home.mkdir()
        self.homes.append(home)
        return home, subprocess.run(["bash", "-c", share.one_liner(text)], env=dict(self.env, HOME=str(home)),
                                    capture_output=True, text=True, timeout=120)

    # -- ssh, as the other machine would run it

    def ssh_argv(self, key, *extra, port=None, known="share_known"):
        return ["ssh", "-F", "/dev/null", "-i", str(key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={self.root / known}",
                "-o", "GlobalKnownHostsFile=/dev/null", "-o", "ConnectTimeout=5", *extra,
                "-p", str(port or self.share_port), f"{self.ssh['user']}@127.0.0.1"]

    def forward(self, key, target_port, target_host="127.0.0.1", **kw):
        """Open `ssh -N -L` and return (process, local port) once ssh is listening or has given up."""
        local = free_port()
        proc = subprocess.Popen(
            self.ssh_argv(key, "-N", "-L", f"127.0.0.1:{local}:{target_host}:{target_port}", **kw),
            env=self.env, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.procs.append(proc)
        wait_for(lambda: listening(local) or proc.poll() is not None)
        return proc, local

    def get(self, port, token, path="/v1/models"):
        try:
            return httpx.get(f"http://127.0.0.1:{port}{path}",
                             headers={"Authorization": f"Bearer {token}"}, timeout=10).status_code
        except httpx.HTTPError:
            return None

    def sshd_running(self):
        return gate.sshd_pid(gate.Store(str(self.home))) is not None

    def gate_cli(self, verb):
        return subprocess.run([sys.executable, str(self.home / "gate.py"), verb], env=self.gate_env,
                              capture_output=True, text=True, timeout=60)

    def owner_untouched(self):
        return self.owner_sshd.poll() is None and self.owner_before == (
            self.owner_keys.read_bytes(), self.owner_keys.stat().st_mtime_ns,
            (self.root / "owner_sshd_config").read_bytes())

    def close(self):
        for home in self.homes:
            control = home / ".gpuctl-share" / "42" / "share"
            if control.exists():
                subprocess.run([str(control), "down"], env=dict(self.env, HOME=str(home)), capture_output=True)
        subprocess.run([sys.executable, gate.__file__, "stop"], env=self.gate_env, capture_output=True)
        for proc in self.procs:
            with contextlib.suppress(OSError):
                proc.kill()
            proc.wait(timeout=10)
            if proc.stderr:
                proc.stderr.close()
        self.model.shutdown()
        self.model.server_close()


@pytest.fixture
def rig(tmp_path):
    made = Rig(tmp_path)
    try:
        yield made
    finally:
        made.close()


def test_the_share_script_tunnels_through_the_share_sshd_and_only_with_its_own_token(rig):
    made = rig.add("laptop")
    local = free_port()
    home, done = rig.run_script(rig.script(made, local), "home")
    assert done.returncode == 0, done.stdout + done.stderr
    assert rig.get(local, made["token"]) == 200
    assert rig.get(local, OWNER_KEY) == 401              # the owner's key opens nothing here
    assert rig.sshd_running() and listening(rig.share_port)
    # The other machine pinned the share sshd's key, which is not the owner sshd's.
    pinned = (home / ".gpuctl-share" / "42" / "known_hosts").read_text()
    assert rig.ssh["host_key"] in pinned
    assert (rig.root / "owner_host.pub").read_text().split()[1] not in pinned
    assert rig.owner_untouched()


def test_a_share_key_can_forward_the_gateway_port_and_do_nothing_else(rig):
    made = rig.add("laptop")
    key = made["key"]

    proc, local = rig.forward(key, rig.gate_port)
    assert proc.poll() is None and rig.get(local, made["token"]) == 200     # the one thing it is for

    ran = subprocess.run(rig.ssh_argv(key, "id"), env=rig.env, capture_output=True, text=True, timeout=30)
    assert ran.returncode != 0 and "uid=" not in ran.stdout                 # no command
    tty = subprocess.run(rig.ssh_argv(key, "-tt"), env=rig.env, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=30)
    assert tty.returncode != 0 and "uid=" not in tty.stdout                 # no shell

    # No forward to anything else on the box: not the model, not the owner's sshd.
    for target in (rig.model_port, rig.owner_port):
        _, port = rig.forward(key, target)
        assert rig.get(port, OWNER_KEY) is None
    _, port = rig.forward(key, rig.gate_port, target_host="localhost")      # the rule is literal
    assert rig.get(port, made["token"]) is None

    # It cannot make the box listen: neither a TCP port nor a Unix socket.
    remote = free_port()
    back = subprocess.run(rig.ssh_argv(key, "-N", "-o", "ExitOnForwardFailure=yes",
                                       "-R", f"127.0.0.1:{remote}:127.0.0.1:{rig.gate_port}"),
                          env=rig.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    assert back.returncode != 0 and not listening(remote)
    sock = rig.root / "made.sock"
    back = subprocess.run(rig.ssh_argv(key, "-N", "-o", "ExitOnForwardFailure=yes",
                                       "-R", f"{sock}:127.0.0.1:{rig.gate_port}"),
                          env=rig.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    assert back.returncode != 0 and not sock.exists()

    # The key is for the share sshd alone: the owner's sshd does not know it,
    # and the owner's key does not open the share sshd.
    for argv in (rig.ssh_argv(key, "-N", port=rig.owner_port, known="owner_known"),
                 rig.ssh_argv(rig.root / "owner", "-N")):
        refused = subprocess.run(argv, env=rig.env, stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, timeout=30)
        assert refused.returncode != 0 and "Permission denied" in refused.stderr
    assert rig.owner_untouched()


def test_revoking_ends_the_connection_and_spares_the_owner_and_the_other_share(rig):
    one, two = rig.add("laptop"), rig.add("desktop")
    local = free_port()
    home, done = rig.run_script(rig.script(one, local), "home")
    assert done.returncode == 0, done.stdout + done.stderr
    other, other_port = rig.forward(two["key"], rig.gate_port)
    owner, owner_port = rig.forward(rig.root / "owner", rig.model_port, port=rig.owner_port, known="owner_known")
    assert rig.get(other_port, two["token"]) == 200 and rig.get(owner_port, OWNER_KEY) == 200

    # A response is streaming over the first share when it is revoked.
    seen = {"lines": 0}

    def read():
        try:
            with httpx.stream("GET", f"http://127.0.0.1:{local}/v1/slow", timeout=30,
                              headers={"Authorization": f"Bearer {one['token']}"}) as response:
                for _ in response.iter_lines():
                    seen["lines"] += 1
            seen["end"] = "finished"
        except httpx.HTTPError:
            seen["end"] = "cut"

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    assert wait_for(lambda: seen["lines"] > 3)
    control = home / ".gpuctl-share" / "42"
    check = ["ssh", "-o", "ControlPath=ctl", "-O", "check", "gpuctl-share"]
    env = dict(rig.env, HOME=str(home))
    assert subprocess.run(check, cwd=control, env=env, capture_output=True).returncode == 0

    result = rig.client.call({"op": "revoke", "ids": [one["id"]]})[-1]
    row = result["shares"][one["id"]]
    assert result["ok"] and row["status"] == "revoked" and row["key"] == "absent"
    assert row["sessions_closed"] == 1 and len(result["killed"]) == 1      # one request, one ssh session
    reader.join(8)
    assert seen.get("end") == "cut"
    assert wait_for(lambda: subprocess.run(check, cwd=control, env=env, capture_output=True).returncode != 0)
    again = subprocess.run(rig.ssh_argv(one["key"], "-N"), env=rig.env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=30)
    assert again.returncode != 0 and "Permission denied" in again.stderr   # and it cannot come back

    # The other share and the owner never noticed.
    assert other.poll() is None and owner.poll() is None
    assert rig.get(other_port, two["token"]) == 200 and rig.get(owner_port, OWNER_KEY) == 200
    assert rig.owner_untouched()

    # With the last share gone the share sshd stops; the owner's does not.
    last = rig.client.call({"op": "revoke", "all": True})[-1]
    assert last["ok"] and wait_for(lambda: not rig.sshd_running() and not listening(rig.share_port))
    assert wait_for(lambda: other.poll() is not None)
    assert owner.poll() is None and rig.get(owner_port, OWNER_KEY) == 200 and rig.owner_untouched()


def test_a_connection_ends_with_the_share_whose_key_opened_it(rig):
    """Seen on a rented box: a tunnel that had sent no request yet outlived its share's revocation."""
    idle, busy, other = rig.add("idle"), rig.add("busy"), rig.add("other")
    silent, _ = rig.forward(idle["key"], rig.gate_port)                 # opened, never used
    borrowed, borrowed_port = rig.forward(busy["key"], rig.gate_port)   # carries another share's token
    kept, kept_port = rig.forward(other["key"], rig.gate_port)          # opened, never used, still live
    assert rig.get(borrowed_port, other["token"]) == 200
    assert all(proc.poll() is None for proc in (silent, borrowed, kept))

    result = rig.client.call({"op": "revoke", "ids": [idle["id"], busy["id"]]})[-1]
    assert result["ok"]
    assert wait_for(lambda: silent.poll() is not None and borrowed.poll() is not None)
    # The share that is still live keeps its connection, used or not.
    time.sleep(1.5)
    assert kept.poll() is None and rig.get(kept_port, other["token"]) == 200
    assert rig.owner_untouched()


def test_expiry_shuts_the_share_out_with_nobody_asking(rig):
    made = rig.add("brief", ttl=2.5)
    proc, local = rig.forward(made["key"], rig.gate_port)
    assert rig.get(local, made["token"]) == 200
    # No command runs from here on: the gateway does this at the deadline.
    assert wait_for(lambda: proc.poll() is not None, 10)                   # its connection is ended
    assert wait_for(lambda: not rig.sshd_running() and not listening(rig.share_port))
    assert (rig.home / "share_keys").read_text() == ""
    again = subprocess.run(rig.ssh_argv(made["key"], "-N"), env=rig.env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=30)
    assert again.returncode != 0
    assert rig.owner_untouched()


def test_a_restarted_gateway_brings_the_share_sshd_back_with_the_same_host_key(rig):
    """What a container restart does: onstart runs `gate.py start` again."""
    made = rig.add("laptop")
    proc, local = rig.forward(made["key"], rig.gate_port)
    assert rig.get(local, made["token"]) == 200

    assert rig.gate_cli("stop").returncode == 0
    assert wait_for(lambda: not rig.sshd_running() and not listening(rig.gate_port))
    assert wait_for(lambda: proc.poll() is not None)                       # nothing is served while it is down

    assert rig.gate_cli("start").returncode == 0
    assert wait_for(lambda: rig.sshd_running() and listening(rig.share_port))
    proc, local = rig.forward(made["key"], rig.gate_port)                  # same key, same pinned host key
    assert proc.poll() is None and rig.get(local, made["token"]) == 200
    assert rig.owner_untouched()


def test_a_different_host_key_stops_the_other_machine_and_leaves_nothing_behind(rig):
    made = rig.add("laptop")
    kind = rig.ssh["host_key"].split()[0]
    wrong = rig.script(made, free_port(), known=f"[127.0.0.1]:{rig.share_port} {kind} {OTHER_HOST_KEY}")
    home, done = rig.run_script(wrong, "elsewhere")
    assert done.returncode != 0
    assert "not the one this share was made" in " ".join(done.stderr.split())
    assert not (home / ".gpuctl-share" / "42").exists()
