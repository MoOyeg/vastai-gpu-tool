#!/usr/bin/env python3
"""The share gateway: what runs on the GPU box so that a share can be taken back.

vLLM takes one API key, fixed when it starts. Handing that key to another
machine means it can never be withdrawn. So shares do not get it. They get a
token of their own, and this program, listening on the box's loopback next to
vLLM, decides on every request whether that token is still good before passing
the request on with the real key.

It is one file with no dependencies beyond the standard library, because it is
copied to the box over ssh and run with whatever `python3` is there. It is
never reachable from the network unless a TLS listener was asked for: a share's
SSH key may forward this port and nothing else.

    gate.py ctl     one JSON request on stdin, one JSON reply on stdout
    gate.py start   start the daemon unless it is running
    gate.py serve   the daemon itself, in the foreground
    gate.py stop

Files, all private to root, in $GPUCTL_GATE_DIR (default /opt/gpuctl):

    config.json   ports and the upstream key        written by `ctl`
    shares.json   the share table                   written by `ctl`
    usage.json    request counts, last use          written by the daemon
    audit.log     one JSON event per line, no secrets and no request content
    sshd_config, ssh_host_ed25519_key, share_keys, sshd.pid, sshd.log
                  the share sshd: its policy, identity, who may connect, and its output

A share is stored as the SHA-256 of its token, never the token. Expiry is a
UTC timestamp in that table, compared with the clock on every request, so it
holds across restarts and does not depend on the owner's machine being up.
If the daemon is not running nothing is served: a share fails closed.
"""
from __future__ import annotations

import base64
import collections
import contextlib
import fcntl
import hashlib
import hmac
import http.client
import json
import os
import pwd
import re
import shutil
import signal
import socket
import socketserver
import ssl
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler

VERSION = 1        # the control protocol and the on-disk formats; see docs/GATEWAY.md


def _source() -> str:
    try:
        with open(os.path.abspath(__file__), "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()[:16]
    except OSError:
        return ""


SOURCE = _source()  # which copy of this file a process is running
DEFAULT_HOME = "/opt/gpuctl"
# Processes that carry a forwarded port. Only these are ever signalled.
SESSION_COMMS = tuple(os.environ.get("GPUCTL_GATE_SESSION_COMMS", "sshd,sshd-session").split(","))
MAX_BODY = 256 * 1024 * 1024
MAX_CONNECTIONS = 256
DEFAULT_CONCURRENT = 32      # requests one share may have in flight when it was given no limit
HEAD_TIMEOUT = float(os.environ.get("GPUCTL_GATE_HEAD_TIMEOUT") or 20.0)   # for a request's headers,
                                                                         # however they trickle in
CLIENT_TIMEOUT = 120.0       # reading a request, writing a reply
UPSTREAM_TIMEOUT = 3600.0    # a long generation is not a hang
TICK = 1.0
ID_RE = re.compile(r"^[a-z0-9]{4,32}$")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
KEY_RE = re.compile(r"^(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)) (AAAA[0-9A-Za-z+/]+=*)$")
BLOB_RE = re.compile(r"^AAAA[0-9A-Za-z+/]+=*$")
LIMITS = ("concurrent", "rpm", "requests")
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection",
       "te", "trailer", "transfer-encoding", "upgrade", "host", "authorization", "content-length"}


class GateError(RuntimeError):
    """A control request that could not be carried out. The text is safe to show."""


def home_dir() -> str:
    return os.environ.get("GPUCTL_GATE_DIR") or DEFAULT_HOME


def authorized_keys_path() -> str:
    return (os.environ.get("GPUCTL_GATE_AUTHORIZED_KEYS")
            or os.path.join(os.path.expanduser("~"), ".ssh", "authorized_keys"))


# ----------------------------------------------------------------------- files


def write_private(path: str, data: bytes, mode: int = 0o600) -> None:
    """Replace `path` in one step with a file that was never readable by others."""
    tmp = "%s.%d.tmp" % (path, os.getpid())
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def read_json(path: str, default):
    try:
        with open(path, "rb") as handle:
            return json.loads(handle.read().decode("utf-8"))
    except (OSError, ValueError):
        return default


class Store:
    """The files, and the lock that keeps two `ctl` runs from interleaving."""

    def __init__(self, home: str | None = None) -> None:
        self.home = home or home_dir()
        self.config_path = os.path.join(self.home, "config.json")
        self.shares_path = os.path.join(self.home, "shares.json")
        self.usage_path = os.path.join(self.home, "usage.json")
        self.audit_path = os.path.join(self.home, "audit.log")
        self.lock_path = os.path.join(self.home, "gate.lock")
        self.pid_path = os.path.join(self.home, "gate.pid")
        self.sock_path = os.path.join(self.home, "gate.sock")
        self.log_path = os.path.join(self.home, "gate.log")
        self.cert_path = os.path.join(self.home, "tls.crt")
        self.key_path = os.path.join(self.home, "tls.key")
        self.sshd_config_path = os.path.join(self.home, "sshd_config")
        self.host_key_path = os.path.join(self.home, "ssh_host_ed25519_key")
        self.keys_path = os.path.join(self.home, "share_keys")
        self.sshd_pid_path = os.path.join(self.home, "sshd.pid")
        self.sshd_log_path = os.path.join(self.home, "sshd.log")
        self._guard, self._depth, self._fd = threading.RLock(), 0, -1

    def ensure(self) -> None:
        os.makedirs(self.home, mode=0o700, exist_ok=True)
        os.chmod(self.home, 0o700)

    @contextlib.contextmanager
    def locked(self):
        """One writer at a time, across processes. Re-entrant within a thread."""
        with self._guard:
            if self._depth == 0:
                self.ensure()
                self._fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    fcntl.flock(self._fd, fcntl.LOCK_EX)
                except BaseException:
                    os.close(self._fd)
                    raise
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0:
                    os.close(self._fd)      # closing the descriptor releases the lock

    def config(self) -> dict:
        return read_json(self.config_path, {}) or {}

    def shares(self, strict: bool = False) -> dict:
        """The share table. Unreadable means empty, which lets nobody in.

        `strict` raises instead, for callers about to write the table back:
        they must not quietly replace one they could not read.
        """
        try:
            with open(self.shares_path, "rb") as handle:
                data = json.loads(handle.read().decode("utf-8"))
            shares = data.get("shares") if isinstance(data, dict) else None
            if not isinstance(shares, dict) or not all(isinstance(s, dict) for s in shares.values()):
                raise ValueError("not a share table")
            return shares
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            if strict:
                raise GateError("the share table on the box is unreadable (%s)" % type(exc).__name__)
            return {}

    def save_shares(self, shares: dict) -> None:
        write_private(self.shares_path, json.dumps({"version": 1, "shares": shares}, indent=1).encode())

    def audit(self, event: str, **fields) -> None:
        """Append one event. Callers pass ids, names and counts, never credentials."""
        line = json.dumps({"at": round(time.time(), 3), "event": event, **fields},
                          sort_keys=True) + "\n"
        try:
            fd = os.open(self.audit_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line.encode())
            finally:
                os.close(fd)
        except OSError:
            pass


def status(share: dict, now: float | None = None) -> str:
    now = time.time() if now is None else now
    if share.get("revoked_at"):
        return "revoked"
    expires = share.get("expires_at")
    if expires is not None and now >= float(expires):
        return "expired"
    return "active"


def key_blob(pubkey: str) -> str:
    parts = (pubkey or "").split()
    return parts[1] if len(parts) >= 2 else ""


# ------------------------------------------------------------- authorized_keys


def keys_present(path: str, blobs) -> set:
    """Which of `blobs` still appear as a key in the file."""
    wanted = {b for b in blobs if b}
    if not wanted:
        return set()
    try:
        with open(path, "rb") as handle:
            data = handle.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return set()
    found = set()
    for line in data.splitlines():
        found |= wanted & set(line.split())
    return found


def strip_keys(path: str, blobs) -> int:
    """Remove every line carrying one of `blobs`; every other byte is kept.

    Vast rewrites this file from its own list whenever a key is attached or
    detached, so the file is checked again just before it is replaced: a
    rewrite that landed in between is read afresh instead of being undone.
    """
    wanted = {b for b in blobs if b}
    if not wanted:
        return 0
    path = os.path.realpath(path)       # replace the file itself, not a link that points to it
    for _ in range(5):
        try:
            before = os.stat(path)
            with open(path, "rb") as handle:
                data = handle.read()
        except FileNotFoundError:
            return 0
        lines = data.splitlines(keepends=True)
        keep = [line for line in lines
                if not (wanted & set(line.decode("utf-8", "replace").split()))]
        if len(keep) == len(lines):
            return 0
        tmp = "%s.gpuctl.%d.%d.tmp" % (path, os.getpid(), threading.get_ident())
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IMODE(before.st_mode))
            try:
                view = memoryview(b"".join(keep))
                while view:
                    view = view[os.write(fd, view):]
                try:
                    os.fchown(fd, before.st_uid, before.st_gid)
                except OSError:
                    pass
                os.fsync(fd)
            finally:
                os.close(fd)
            now = os.stat(path)
            if (now.st_mtime_ns, now.st_size, now.st_ino) != (before.st_mtime_ns, before.st_size, before.st_ino):
                continue
            os.replace(tmp, path)
            return len(lines) - len(keep)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp)          # gone already when it was moved into place
    raise OSError("%s kept changing while it was being edited" % path)


# ------------------------------------------------------------- the share sshd
#
# Shares do not log in to the box's own sshd. The gateway runs a second sshd
# from its own directory: its own port, host key, key file and configuration.
# Everything a share's key may do is said once, in that configuration, for
# every key: forward to the gateway's port and nothing else. The box's sshd,
# its configuration and root's authorized_keys are never touched.


def sshd_binary() -> str | None:
    for candidate in (os.environ.get("GPUCTL_GATE_SSHD"), shutil.which("sshd"),
                      "/usr/sbin/sshd", "/usr/local/sbin/sshd"):
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    return None


def login_user() -> str:
    try:
        return pwd.getpwuid(os.geteuid()).pw_name
    except KeyError:
        return "root"


def sshd_config_text(store: Store, config: dict) -> str:
    """The whole policy for a share's SSH session."""
    return "\n".join([
        "# Written by gpuctl's share gateway. Do not edit: it is rewritten.",
        "Port %d" % int(config["ssh_port"]),
        "ListenAddress %s" % (os.environ.get("GPUCTL_GATE_SSH_LISTEN") or "0.0.0.0"),
        "HostKey %s" % store.host_key_path,
        "PidFile %s" % store.sshd_pid_path,
        "AuthorizedKeysFile %s" % store.keys_path,
        "AllowUsers %s" % login_user(),
        "PermitRootLogin prohibit-password",
        "PubkeyAuthentication yes",
        "PasswordAuthentication no",
        "ChallengeResponseAuthentication no",
        "AuthenticationMethods publickey",
        "UsePAM no",
        "StrictModes %s" % ("no" if os.environ.get("GPUCTL_GATE_SSHD_STRICT") == "no" else "yes"),
        # One thing is allowed: a forward to the gateway's port.
        "AllowTcpForwarding local",
        "PermitOpen 127.0.0.1:%d" % int(config["listen_port"]),
        "AllowStreamLocalForwarding no",
        "AllowAgentForwarding no",
        "GatewayPorts no",
        "X11Forwarding no",
        "PermitTunnel no",
        "PermitTTY no",
        "PermitUserRC no",
        "PermitUserEnvironment no",
        "ForceCommand /bin/false",
        "LoginGraceTime 20",
        "MaxAuthTries 3",
        "MaxStartups 10:30:60",
        "ClientAliveInterval 30",
        "ClientAliveCountMax 3",
        "LogLevel INFO",
        "",
    ])


def key_line(share: dict, listen_port: int) -> str:
    """One share's line in the key file. The options repeat the server's policy:
    either alone would do."""
    return ('restrict,port-forwarding,permitopen="127.0.0.1:%d",command="/bin/false" %s %s'
            % (listen_port, share["pubkey"], share["id"]))


def sync_keys(store: Store) -> bool:
    """Make the key file say exactly who may connect now. Returns whether it changed.

    The file is derived from the share table and from nothing else, under the
    table's lock, so it cannot disagree with it for longer than this takes.
    """
    with store.locked():
        config, now = store.config(), time.time()
        lines = [key_line(share, int(config.get("listen_port") or 0))
                 for _, share in sorted(store.shares().items())
                 if share.get("pubkey") and status(share, now) == "active"]
        wanted = ("\n".join(lines) + "\n" if lines else "").encode()
        try:
            with open(store.keys_path, "rb") as handle:
                if handle.read() == wanted:
                    return False
        except OSError:
            pass
        write_private(store.keys_path, wanted)
        return True


def sshd_pid(store: Store) -> int | None:
    """The share sshd's listener, if it is running. A pid file alone proves nothing."""
    try:
        with open(store.sshd_pid_path) as handle:
            pid = int(handle.read().strip() or 0)
        with open("/proc/%d/cmdline" % pid, "rb") as handle:
            line = handle.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except (OSError, ValueError):
        return None
    return pid if pid > 1 and _comm(pid) == "sshd" and store.sshd_config_path in line else None


def _parent(pid: int) -> int:
    try:
        with open("/proc/%d/stat" % pid) as handle:
            return int(handle.read().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return 0


def sshd_sessions(listener: int) -> list:
    """Every process of the share sshd's connections: its descendants."""
    parents = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            parents[int(name)] = _parent(int(name))
    found, frontier = [], {listener}
    while frontier:
        frontier = {pid for pid, parent in parents.items() if parent in frontier and pid not in found}
        found.extend(sorted(frontier))
    return found


def prepare_sshd(store: Store, config: dict) -> dict:
    """Write the share sshd's files and have sshd check them. Starts nothing."""
    def unavailable(why: str) -> dict:
        return {"state": "unavailable", "note": why[:300]}

    if not config.get("ssh_port"):
        return unavailable("this rental has no port for share connections")
    sshd, keygen = sshd_binary(), shutil.which("ssh-keygen")
    if not sshd or not keygen:
        return unavailable("no %s on the box" % ("sshd" if not sshd else "ssh-keygen"))
    try:
        if not os.path.exists(store.host_key_path):
            made = subprocess.run([keygen, "-q", "-t", "ed25519", "-N", "", "-C", "gpuctl-share",
                                   "-f", store.host_key_path], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=30)
            if made.returncode != 0:
                return unavailable("ssh-keygen failed: " + made.stderr.strip()[-200:])
        os.chmod(store.host_key_path + ".pub", 0o600)      # nothing in here is anyone else's to read
        with open(store.host_key_path + ".pub") as handle:
            host_key = " ".join(handle.read().split()[:2])
        if not os.path.exists(store.keys_path):
            write_private(store.keys_path, b"")
        text = sshd_config_text(store, config).encode()
        changed = True
        try:
            with open(store.sshd_config_path, "rb") as handle:
                changed = handle.read() != text
        except OSError:
            pass
        if changed:
            write_private(store.sshd_config_path, text)
        checked = subprocess.run([sshd, "-t", "-f", store.sshd_config_path], stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return unavailable("%s: %s" % (type(exc).__name__, getattr(exc, "strerror", "") or ""))
    if checked.returncode != 0:
        return unavailable("sshd rejected the share configuration: "
                           + (checked.stderr.strip().splitlines() or ["no detail"])[-1][:200])
    if changed and sshd_pid(store):
        stop_sshd(store)        # the next start reads the new file
    return {"state": "ready", "port": int(config["ssh_port"]), "user": login_user(),
            "host_key": host_key}


@contextlib.contextmanager
def _sshd_turn(store: Store):
    """One at a time starts or stops the share sshd: the daemon's own tick, a
    request it is answering and a `ctl` run can all decide to at once."""
    fd = os.open(os.path.join(store.home, "sshd.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def start_sshd(store: Store) -> bool:
    with _sshd_turn(store):
        if sshd_pid(store):
            return True
        sshd = sshd_binary()
        if not sshd or not os.path.exists(store.sshd_config_path):
            return False
        with open(store.sshd_log_path, "ab") as log:
            os.chmod(store.sshd_log_path, 0o600)
            proc = subprocess.Popen([sshd, "-D", "-e", "-f", store.sshd_config_path],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd="/",
                                    start_new_session=True)
        for _ in range(50):
            if sshd_pid(store):
                return True
            if proc.poll() is not None:
                return False        # it gave up; waiting longer only holds up the caller's next look
            time.sleep(0.1)
        return False


def stop_sshd(store: Store) -> int:
    """Stop the share sshd and every connection it carries. Returns how many were cut."""
    with _sshd_turn(store):
        listener = sshd_pid(store)
        if not listener:
            return 0
        sessions = [pid for pid in sshd_sessions(listener) if _comm(pid) in SESSION_COMMS]
        for pid in [listener] + sessions:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
        for _ in range(50):
            if not sshd_pid(store):
                break
            time.sleep(0.1)
        return len(sessions)


def sshd_wanted(config: dict, shares: dict, now: float | None = None) -> bool:
    """Is there a live share that connects over SSH?"""
    now = time.time() if now is None else now
    return bool(config.get("ssh_port")) and any(
        share.get("pubkey") and status(share, now) == "active" for share in shares.values())


def supervise_sshd(store: Store, config: dict) -> str:
    """Run the share sshd while a share can use it, and only then."""
    if not sshd_wanted(config, store.shares()):
        return "stopped, %d connection(s) cut" % stop_sshd(store) if sshd_pid(store) else "stopped"
    if not sshd_pid(store) and not os.path.exists(store.sshd_config_path):
        prepare_sshd(store, config)     # its configuration went missing: write it again
    return "running" if start_sshd(store) else "down"


# --------------------------------------------------------- who is on a socket


def _comm(pid: int) -> str:
    try:
        with open("/proc/%d/comm" % pid) as handle:
            return handle.read().strip()
    except OSError:
        return ""


def _started(pid: int) -> str:
    """The process's start time, so a recycled pid is never mistaken for it."""
    try:
        with open("/proc/%d/stat" % pid) as handle:
            return handle.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


def peer_pids(peer_port: int, listen_port: int, comms=SESSION_COMMS) -> list:
    """The local processes holding the other end of a loopback connection.

    A share reaches the gateway through sshd's port forwarding, so the peer of
    an accepted connection is the sshd process of that one SSH session. TCP has
    no SO_PEERCRED; /proc/net/tcp gives the socket's inode and /proc/<pid>/fd
    says who holds it.
    """
    inode = ""
    try:
        with open("/proc/net/tcp") as handle:
            next(handle, None)
            for line in handle:
                part = line.split()
                if len(part) < 10:
                    continue
                local, remote = part[1].rsplit(":", 1), part[2].rsplit(":", 1)
                if (int(local[1], 16) == peer_port and int(remote[1], 16) == listen_port
                        and local[0] in ("0100007F", "7F000001")):
                    inode = part[9]
                    break
    except (OSError, ValueError):
        return []
    if not inode or inode == "0":
        return []
    want = "socket:[%s]" % inode
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if comms is not None and _comm(pid) not in comms:
            continue
        try:
            for fd in os.listdir("/proc/%s/fd" % name):
                if os.readlink("/proc/%s/fd/%s" % (name, fd)) == want:
                    found.append(pid)
                    break
        except OSError:
            continue
    return found


ACCEPTED_RE = re.compile(r"Accepted publickey for \S+ from (\S+) port (\d+) ssh2: \S+ (SHA256:[A-Za-z0-9+/]+)")
LOG_TAIL = 1 << 20      # how much of the share sshd's log is read to find who logged in


def key_fingerprint(pubkey: str) -> str:
    """The `SHA256:…` form sshd logs for a key."""
    try:
        raw = base64.b64decode(key_blob(pubkey), validate=True)
    except ValueError:
        return ""
    return "SHA256:" + base64.b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=") if raw else ""


def _ssh_peers(ssh_port: int) -> dict:
    """Socket inode -> (address, port) of the far end, for connections to the share sshd."""
    peers = {}
    try:
        with open("/proc/net/tcp") as handle:
            next(handle, None)
            for line in handle:
                part = line.split()
                if len(part) < 10:
                    continue
                local, remote = part[1].rsplit(":", 1), part[2].rsplit(":", 1)
                if int(local[1], 16) != ssh_port or part[9] == "0":
                    continue
                address = socket.inet_ntoa(int(remote[0], 16).to_bytes(4, sys.byteorder))
                peers[part[9]] = (address, int(remote[1], 16))
    except (OSError, ValueError, OverflowError):
        return {}
    return peers


def sessions_by_key(store: Store, listener: int, ssh_port: int) -> dict:
    """Key fingerprint -> the connections of the share sshd that logged in with it.

    sshd says which key each connection used, in its own log, with the
    client's address and port; the same address and port on a socket say
    which process that connection is. Nothing found means nothing is ended.
    """
    try:
        with open(store.sshd_log_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - LOG_TAIL))
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return {}
    logged = {}
    for address, port, fingerprint in ACCEPTED_RE.findall(text):
        logged[(address, int(port))] = fingerprint      # a port used again: the later login is the live one
    peers = _ssh_peers(ssh_port)
    found: dict = {}
    for pid in sshd_sessions(listener):
        if _comm(pid) not in SESSION_COMMS:
            continue
        try:
            links = [os.readlink("/proc/%d/fd/%s" % (pid, fd)) for fd in os.listdir("/proc/%d/fd" % pid)]
        except OSError:
            continue
        for link in links:
            fingerprint = logged.get(peers.get(link[8:-1])) if link.startswith("socket:[") else None
            if fingerprint:
                found.setdefault(fingerprint, set()).add(pid)
    return found


def kill_session(pid: int, started: str, listener: int | None) -> bool:
    """End one connection of the share sshd. Nothing else is ever signalled:
    not the box's own sshd or its sessions, not a recycled pid."""
    if not listener or pid <= 1 or pid == listener or _comm(pid) not in SESSION_COMMS:
        return False
    if not started or _started(pid) != started or pid not in sshd_sessions(listener):
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return False
    return True


# ------------------------------------------------------------------ the daemon


class Session:
    """One request in flight: the two sockets to cut when its share ends."""

    def __init__(self, share_id: str, client: socket.socket) -> None:
        self.share_id = share_id
        self.client = client
        self.upstream: http.client.HTTPConnection | None = None
        self.dead = False

    def kill(self) -> None:
        self.dead = True
        targets = [self.client]
        if self.upstream is not None and self.upstream.sock is not None:
            targets.append(self.upstream.sock)   # closing it stops the generation too
        for sock in targets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Gate:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.lock = threading.RLock()
        self.config = store.config()
        self.shares: dict = {}
        self.by_hash: dict = {}
        self.stamp: tuple | None = None
        saved = read_json(store.usage_path, {}) or {}
        self.usage: dict = saved.get("shares") if isinstance(saved.get("shares"), dict) else {}
        self.ended = set(saved.get("ended") or [])
        self.dirty = False
        self.sessions: dict = {}     # share id -> set of Session
        self.carriers: dict = {}     # sshd pid -> (start time, set of share ids)
        self.windows: dict = {}      # share id -> deque of request times
        self.denied = 0
        self.started_at = time.time()
        self.sync_error = ""
        self.reload(force=True)

    # -- the table

    def reload(self, force: bool = False) -> None:
        try:
            st = os.stat(self.store.shares_path)
            stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            stamp = None
        with self.lock:
            if not force and stamp == self.stamp:
                return
            self.shares = self.store.shares()
            self.by_hash = {s.get("token_sha256"): s for s in self.shares.values()
                            if s.get("token_sha256")}
            self.stamp = stamp

    def authenticate(self, token: str, public: bool):
        """(share, None) or (None, (status, code, message))."""
        self.reload()
        refuse = (401, "invalid_api_key", "invalid, expired or revoked share credential")
        if not token:
            return None, refuse
        digest = hashlib.sha256(token.encode("utf-8", "replace")).hexdigest()
        with self.lock:
            share = None
            for known, candidate in self.by_hash.items():
                if hmac.compare_digest(known, digest):
                    share = candidate
            if share is None or status(share) != "active":
                return None, refuse
            if public and not share.get("public"):
                return None, (403, "tunnel_only", "this share is not allowed on the public endpoint")
            return share, None

    def enter(self, share: dict, client: socket.socket):
        """Count the request against the share's limits. (session, None) or (None, refusal)."""
        limits = share.get("limits") or {}
        sid = share["id"]
        now = time.time()
        with self.lock:
            used = self.usage.setdefault(sid, {"requests": 0})
            if limits.get("requests") and used.get("requests", 0) >= limits["requests"]:
                return None, (429, "quota_exceeded", "this share has used its request quota", None)
            live = self.sessions.setdefault(sid, set())
            if len(live) >= (limits.get("concurrent") or DEFAULT_CONCURRENT):
                return None, (429, "too_many_requests", "too many requests in flight for this share", 1)
            if limits.get("rpm"):
                window = self.windows.setdefault(sid, collections.deque())
                while window and window[0] <= now - 60.0:
                    window.popleft()
                if len(window) >= limits["rpm"]:
                    wait = max(1, int(window[0] + 60.0 - now) + 1)
                    return None, (429, "rate_limit_exceeded", "request rate limit reached for this share", wait)
                window.append(now)
            first = "first_used" not in used
            used["requests"] = used.get("requests", 0) + 1
            used["last_used"] = now
            if first:
                used["first_used"] = now
            self.dirty = True
            session = Session(sid, client)
            live.add(session)
        if first:
            self.store.audit("share.first_use", id=sid, name=share.get("name") or "")
        return session, None

    def carried_by(self, sid: str, pids) -> None:
        with self.lock:
            for pid in pids:
                started = _started(pid)
                known = self.carriers.get(pid)
                if known is None or known[0] != started:
                    known = self.carriers[pid] = (started, set())
                known[1].add(sid)

    def leave(self, session: Session) -> None:
        with self.lock:
            self.sessions.get(session.share_id, set()).discard(session)

    # -- taking access away

    def enforce(self) -> dict:
        """Cut everything that belongs to a share which is no longer active."""
        now = time.time()
        closed: dict = {}
        killed: list = []
        with self.lock:
            gone = {sid for sid, share in self.shares.items() if status(share, now) != "active"}
            fresh = sorted(gone - self.ended)
            ended_keys = {key_fingerprint((self.shares.get(sid) or {}).get("pubkey") or "") for sid in fresh}
            ended_keys.discard("")
            listener = sshd_pid(self.store) if self.carriers or ended_keys else None
            if ended_keys and listener:
                # A connection belongs to the share whose key opened it, whatever
                # it has or has not sent since: it ends with that share.
                opened = sessions_by_key(self.store, listener, int(self.config.get("ssh_port") or 0))
                for fingerprint in ended_keys:
                    for pid in sorted(opened.get(fingerprint) or ()):
                        if kill_session(pid, _started(pid), listener):
                            killed.append(pid)
                            self.carriers.pop(pid, None)
            for sid in list(self.sessions):
                if sid in gone or sid not in self.shares:
                    for session in list(self.sessions[sid]):
                        session.kill()
                        closed[sid] = closed.get(sid, 0) + 1
            for pid, (started, sids) in list(self.carriers.items()):
                if not os.path.exists("/proc/%d" % pid):
                    del self.carriers[pid]
                # An SSH session is ended only when every share it carried has
                # ended: two shares may ride one connection.
                elif all(sid in gone or sid not in self.shares for sid in sids):
                    if kill_session(pid, started, listener):
                        killed.append(pid)
                    del self.carriers[pid]
        # The key file and the share sshd follow the table: an ended share's
        # key is gone from the file, and with no share left there is no sshd.
        sshd = "unknown"
        try:
            sync_keys(self.store)
            sshd = supervise_sshd(self.store, self.config)
            self.sync_error = ""
        except OSError as exc:
            if str(exc) != self.sync_error:         # once per fault, not once per second
                self.sync_error = str(exc)
                self.store.audit("sshd.sync_failed", error=str(exc)[:200])
        for sid in fresh:
            share = self.shares.get(sid) or {}
            if status(share, now) == "expired":
                self.store.audit("share.expired", id=sid, name=share.get("name") or "",
                                 sessions_closed=closed.get(sid, 0))
        if fresh:
            with self.lock:
                self.ended.update(fresh)
                self.dirty = True
        return {"closed": closed, "killed": killed, "sshd": sshd}

    def persist(self) -> None:
        with self.lock:
            if not self.dirty:
                return
            payload = {"shares": self.usage, "ended": sorted(self.ended)}
            self.dirty = False
        try:
            write_private(self.store.usage_path, json.dumps(payload).encode())
        except OSError:
            pass

    def info(self) -> dict:
        with self.lock:
            return {"ok": True, "version": VERSION, "source": SOURCE, "pid": os.getpid(),
                    "started_at": self.started_at,
                    "usage": json.loads(json.dumps(self.usage)),
                    "active": {sid: len(live) for sid, live in self.sessions.items() if live}}


def _shared_path(target: str) -> bool:
    """Is this request target inside /v1/, read the way any server could read it?

    Dot segments and encoded separators are refused outright: the gateway
    forwards the target as it came, and must not depend on the model server
    declining to normalise it.
    """
    path = target.split("?", 1)[0].split("#", 1)[0]
    if not path.startswith("/v1/") or "\\" in path or any(ord(c) < 0x21 or ord(c) > 0x7e for c in target):
        return False
    low = path.lower()
    if "%2f" in low or "%5c" in low or "%2e" in low or "%00" in low:
        return False
    return not any(segment in (".", "..") for segment in path.split("/")) and "//" not in path


class _Body:
    """The request body, handed to the model server as it arrives."""

    def __init__(self, source, length: int) -> None:
        self.source, self.left, self.short = source, length, False

    def read(self, size: int = -1) -> bytes:
        if self.left <= 0:
            return b""
        data = self.source.read(min(self.left, size if size and size > 0 else 65536))
        if not data:
            self.short = True
            raise OSError("the request body ended early")
        self.left -= len(data)
        return data


def _refusal(handler, code: int, kind: str, message: str, retry: int | None = None) -> None:
    body = json.dumps({"error": {"message": message, "type": "invalid_request_error",
                                 "code": kind}}).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Connection", "close")
    if code == 401:
        handler.send_header("WWW-Authenticate", "Bearer")
    if retry:
        handler.send_header("Retry-After", str(retry))
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "gpuctl-gate"
    sys_version = ""
    timeout = CLIENT_TIMEOUT

    def setup(self) -> None:
        # From here the client has HEAD_TIMEOUT in all to finish its headers;
        # the janitor closes the socket otherwise. A per-read timeout alone
        # lets one byte at a time hold a slot for as long as it likes.
        self.server.waiting(self.request, time.time() + HEAD_TIMEOUT)
        if self.server.tls:
            self.request.settimeout(15.0)
            self.request.do_handshake()     # here, not in accept: one slow client must not block the rest
        super().setup()

    def parse_request(self) -> bool:
        try:
            return super().parse_request()
        finally:
            self.server.waiting(self.request, None)

    def finish(self) -> None:
        self.server.waiting(self.request, None)
        super().finish()

    def log_message(self, *args) -> None:      # request lines are not logged
        pass

    def _serve(self) -> None:
        gate: Gate = self.server.gate
        self.close_connection = True
        scheme, _, token = (self.headers.get("Authorization") or "").strip().partition(" ")
        share, refused = gate.authenticate(token.strip() if scheme.lower() == "bearer" else "",
                                           self.server.public)
        if share is None:
            with gate.lock:
                gate.denied += 1
            return _refusal(self, *refused)
        # Shares get the OpenAI API and nothing else the server happens to expose.
        if not _shared_path(self.path):
            return _refusal(self, 404, "not_shared", "only /v1/ paths are available to a share")
        if self.headers.get("Transfer-Encoding"):
            return _refusal(self, 411, "length_required", "send a Content-Length")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return _refusal(self, 400, "bad_request", "bad Content-Length")
        if length < 0 or length > MAX_BODY:
            return _refusal(self, 413, "too_large", "request body too large")
        session, refused = gate.enter(share, self.connection)
        if session is None:
            return _refusal(self, *refused)
        try:
            if not self.server.public:
                gate.carried_by(share["id"], peer_pids(self.client_address[1], self.server.server_address[1]))
            self._proxy(gate, session, length)
        finally:
            gate.leave(session)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _serve

    def _proxy(self, gate: Gate, session: Session, length: int) -> None:
        body = _Body(self.rfile, length) if length else None
        host, port = "127.0.0.1", int(gate.config["upstream_port"])
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        headers.update({"Authorization": "Bearer " + str(gate.config.get("upstream_key") or ""),
                        "Host": "%s:%d" % (host, port), "Connection": "close"})
        if body or self.command in ("POST", "PUT", "PATCH"):
            headers["Content-Length"] = str(length)
        conn = http.client.HTTPConnection(host, port, timeout=UPSTREAM_TIMEOUT)
        session.upstream = conn
        try:
            try:
                conn.request(self.command, self.path, body=body, headers=headers)
                reply = conn.getresponse()
            except (OSError, http.client.HTTPException):
                if body is not None and body.short:
                    return          # the client stopped sending; there is nobody to tell
                if not session.dead:
                    _refusal(self, 502, "upstream_unavailable", "the model server is not answering")
                return
            self.send_response(reply.status, reply.reason)
            known = reply.getheader("Content-Length")
            for name, value in reply.getheaders():
                if name.lower() not in HOP and name.lower() not in ("server", "date"):
                    self.send_header(name, value)
            self.send_header("Connection", "close")
            bodiless = self.command == "HEAD" or reply.status in (204, 304) or reply.status < 200
            if known is not None:
                self.send_header("Content-Length", known)
            elif not bodiless:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            if bodiless:
                return
            while not session.dead:
                chunk = reply.read1(65536)      # whatever has arrived: a stream is passed on as it comes
                if not chunk:
                    break
                self.wfile.write(chunk if known is not None else b"%x\r\n%s\r\n" % (len(chunk), chunk))
            if known is None and not session.dead:
                self.wfile.write(b"0\r\n\r\n")
        except (OSError, http.client.HTTPException):
            pass        # one side went away, or the share ended mid-reply
        finally:
            conn.close()


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, address, gate: Gate, context: ssl.SSLContext | None = None) -> None:
        self.gate = gate
        self.context = context
        self.tls = context is not None
        self.public = context is not None
        self.open = 0
        self.count = threading.Lock()
        self.heads: dict = {}        # socket -> when its request headers are due
        super().__init__(address, Handler)

    def waiting(self, request, deadline: float | None) -> None:
        with self.count:
            if deadline is None:
                self.heads.pop(request, None)
            else:
                self.heads[request] = deadline

    def drop_slow(self, now: float) -> int:
        with self.count:
            late = [request for request, deadline in self.heads.items() if now >= deadline]
            for request in late:
                del self.heads[request]
        for request in late:
            with contextlib.suppress(OSError):
                request.shutdown(socket.SHUT_RDWR)
        return len(late)

    def get_request(self):
        sock, addr = self.socket.accept()
        if self.context is not None:
            sock = self.context.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        return sock, addr

    def process_request(self, request, client_address) -> None:
        with self.count:
            if self.open >= MAX_CONNECTIONS:
                self.shutdown_request(request)
                return
            self.open += 1
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self.count:
                self.open -= 1

    def handle_error(self, request, client_address) -> None:
        pass        # a broken connection is not worth a traceback in the log


def _control_loop(gate: Gate, listener: socket.socket) -> None:
    while True:
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        with conn:
            try:
                conn.settimeout(10.0)
                request = json.loads(conn.makefile("rb").readline().decode() or "{}")
                if request.get("op") == "reload":
                    gate.reload(force=True)
                    reply = dict(gate.enforce(), ok=True)
                else:
                    reply = gate.info()
                conn.sendall(json.dumps(reply).encode() + b"\n")
            except (OSError, ValueError):
                pass


def _janitor(gate: Gate, servers=()) -> None:
    last_saved = last_denied = time.time()
    while True:
        time.sleep(TICK)
        try:
            gate.reload()
            gate.enforce()
            now = time.time()
            for server in servers:
                server.drop_slow(now)
            if now - last_saved >= 5.0:
                gate.persist()
                last_saved = now
            if now - last_denied >= 60.0:
                with gate.lock:
                    count, gate.denied = gate.denied, 0
                if count:
                    gate.store.audit("auth.denied", count=count)
                last_denied = now
        except Exception as exc:      # the janitor must outlive any one bad tick
            print("%s janitor: %s" % (time.strftime("%FT%TZ", time.gmtime()), type(exc).__name__),
                  flush=True)


def serve(store: Store | None = None) -> int:
    store = store or Store()
    store.ensure()
    os.chdir(store.home)       # the control socket is bound by a short relative name
    os.umask(0o077)
    config = store.config()
    if not config.get("listen_port") or not config.get("upstream_port"):
        print("gate: not configured", flush=True)
        return 1
    held = os.open(store.pid_path, os.O_RDWR | os.O_CREAT, 0o600)
    for attempt in range(20):
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            time.sleep(0.05)        # a `ctl` may be looking at the lock this instant
    else:
        print("gate: already running", flush=True)
        return 0
    gate = Gate(store)
    servers = [Server(("127.0.0.1", int(config["listen_port"])), gate)]
    tls = config.get("tls") or {}
    if tls.get("port"):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(store.cert_path, store.key_path)
        servers.append(Server(("0.0.0.0", int(tls["port"])), gate, context))
    with contextlib.suppress(OSError):
        os.unlink("gate.sock")
    control = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    control.bind("gate.sock")
    control.listen(8)
    os.ftruncate(held, 0)
    os.write(held, str(os.getpid()).encode())

    def leave(*_: object) -> None:
        gate.persist()
        with contextlib.suppress(OSError):
            os.unlink("gate.sock")
        os._exit(0)

    signal.signal(signal.SIGTERM, leave)
    signal.signal(signal.SIGINT, leave)
    for target, args in [(_control_loop, (gate, control)), (_janitor, (gate, servers)),
                         *[(server.serve_forever, ()) for server in servers]]:
        threading.Thread(target=target, args=args, daemon=True).start()
    store.audit("gate.start", version=VERSION, listen_port=int(config["listen_port"]),
                tls_port=int(tls["port"]) if tls.get("port") else None)
    print("%s serving on 127.0.0.1:%s" % (time.strftime("%FT%TZ", time.gmtime()),
                                           config["listen_port"]), flush=True)
    while True:
        signal.pause()


# ------------------------------------------------------- talking to the daemon


def daemon_alive(store: Store) -> bool:
    """Does a daemon hold the lock on gate.pid? A pid in a file proves nothing."""
    try:
        fd = os.open(store.pid_path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError:
        return True
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def ask(store: Store, request: dict, timeout: float = 10.0) -> dict | None:
    """One request to the running daemon, or None when there is none."""
    if not daemon_alive(store):
        return None         # whatever answers on the socket then is not the gateway
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(timeout)
    folder = -1
    try:
        # Named through the directory's descriptor: a Unix socket path is
        # limited to about a hundred characters, whatever the directory is.
        folder = os.open(store.home, os.O_RDONLY)
        conn.connect("/proc/self/fd/%d/gate.sock" % folder)
        conn.sendall(json.dumps(request).encode() + b"\n")
        line = conn.makefile("rb").readline()
        return json.loads(line.decode()) if line else None
    except (OSError, ValueError):
        return None
    finally:
        conn.close()
        if folder >= 0:
            os.close(folder)


def _daemon_pid(store: Store) -> int | None:
    try:
        with open(store.pid_path) as handle:
            pid = int(handle.read().strip() or 0)
    except (OSError, ValueError):
        return None
    # The number is the daemon's only while the daemon holds the file's lock:
    # after a crash or a container restart it may be anybody's.
    return pid if pid > 1 and daemon_alive(store) else None


def stop(store: Store, sshd: bool = True) -> bool:
    """Stop the daemon and, unless it is about to be started again, the share sshd."""
    running = ask(store, {"op": "info"}, timeout=3.0)
    pid = (running or {}).get("pid") or _daemon_pid(store)
    stopped = False
    if pid:
        with contextlib.suppress(OSError):
            os.kill(int(pid), signal.SIGTERM)
    if running or pid:
        for _ in range(50):
            if not daemon_alive(store):
                stopped = True
                break
            time.sleep(0.1)
    if sshd:
        # After the daemon, never before: while it runs it starts the share
        # sshd again for any share that is still live.
        stop_sshd(store)
    return stopped


def start(store: Store) -> dict:
    """Make sure a daemon of this version is serving. Returns its `info`."""
    running = ask(store, {"op": "info"}, timeout=3.0)
    if running and running.get("version") == VERSION and running.get("source") == SOURCE:
        return running
    if running:
        stop(store, sshd=False)     # a newer copy of this file was installed: run that one
    store.ensure()
    with open(store.log_path, "ab") as log:
        os.chmod(store.log_path, 0o600)
        proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "serve"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=store.home,
            env=dict(os.environ, GPUCTL_GATE_DIR=store.home), start_new_session=True)
    for _ in range(100):
        running = ask(store, {"op": "info"}, timeout=1.0)
        if running:
            return running
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    try:
        with open(store.log_path, "rb") as handle:
            tail = handle.read()[-300:].decode("utf-8", "replace").strip().splitlines()[-1:]
    except OSError:
        tail = []
    raise GateError("the gateway did not start" + (": " + tail[0] if tail else ""))


# -------------------------------------------------------------------- control


def _clean_share(raw) -> dict:
    """Accept a share only if every field is what it claims to be."""
    if not isinstance(raw, dict):
        raise GateError("share must be an object")
    sid, name = raw.get("id"), raw.get("name") or ""
    if not isinstance(sid, str) or not ID_RE.match(sid):
        raise GateError("bad share id")
    if name and (not isinstance(name, str) or not NAME_RE.match(name)):
        raise GateError("bad share name")
    digest = raw.get("token_sha256")
    if not isinstance(digest, str) or not re.match(r"^[0-9a-f]{64}$", digest):
        raise GateError("bad token digest")
    expires = raw.get("expires_at")
    if expires is not None and (isinstance(expires, bool) or not isinstance(expires, (int, float))
                                or expires <= 0):
        raise GateError("bad expiry")
    pubkey = raw.get("pubkey") or ""
    if pubkey and (not isinstance(pubkey, str) or not KEY_RE.match(pubkey)):
        raise GateError("bad public key")
    limits = {}
    for key, value in (raw.get("limits") or {}).items():
        if key not in LIMITS or isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise GateError("bad limit %s" % str(key)[:20])
        limits[key] = value
    return {"id": sid, "name": name, "token_sha256": digest, "expires_at": expires,
            "pubkey": pubkey, "public": bool(raw.get("public")), "limits": limits,
            "created_at": float(raw.get("created_at") or time.time()), "revoked_at": None}


def _configure(store: Store, req: dict) -> dict:
    with store.locked():
        old = store.config()
        new = dict(old)
        for key in ("listen_port", "upstream_port", "ssh_port"):
            if req.get(key) is not None:
                port = req[key]
                if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
                    raise GateError("bad %s" % key)
                new[key] = port
        if req.get("upstream_key") is not None:
            new["upstream_key"] = str(req["upstream_key"])
        tls = req.get("tls")
        if tls:
            port = tls.get("port")
            if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
                raise GateError("bad tls port")
            store.ensure()
            write_private(store.cert_path, str(tls["cert"]).encode())
            write_private(store.key_path, str(tls["key"]).encode())
            new["tls"] = {"port": port,
                          "cert_sha256": hashlib.sha256(str(tls["cert"]).encode()).hexdigest()}
        if not new.get("listen_port") or not new.get("upstream_port"):
            raise GateError("listen_port and upstream_port are required")
        changed = new != old
        if changed:
            store.ensure()
            write_private(store.config_path, json.dumps(new).encode())
        ssh = prepare_sshd(store, new)
    if changed and ask(store, {"op": "info"}, timeout=3.0):
        stop(store, sshd=False)
    start(store)
    return {"ok": True, "changed": changed, "ssh": ssh}


def _info(store: Store) -> dict:
    running = ask(store, {"op": "info"}, timeout=3.0)
    config = store.config()
    return {"ok": True, "version": VERSION, "running": bool(running),
            "listen_port": config.get("listen_port"),
            "tls_port": (config.get("tls") or {}).get("port"), "now": time.time()}


def _status(store: Store) -> dict:
    """Everything worth knowing about the gateway, and nothing that grants access.

    Reads only: no file is written, nothing is started.
    """
    running = ask(store, {"op": "info"}, timeout=3.0) or {}
    config, now = store.config(), time.time()
    try:
        shares, table = store.shares(strict=True), "ok"
    except GateError:
        shares, table = {}, "unreadable"
    counts = {"active": 0, "expired": 0, "revoked": 0}
    for share in shares.values():
        counts[status(share, now)] += 1
    listed = keys_present(store.keys_path, [key_blob(s.get("pubkey") or "") for s in shares.values()])
    return {
        "ok": True, "version": VERSION, "source": SOURCE, "now": now,
        "configured": bool(config.get("listen_port")),
        "daemon": {"running": bool(running), "version": running.get("version"),
                   "source": running.get("source"), "started_at": running.get("started_at"),
                   "current": bool(running) and running.get("source") == SOURCE},
        "listen_port": config.get("listen_port"), "ssh_port": config.get("ssh_port"),
        "tls_port": (config.get("tls") or {}).get("port"),
        "sshd": {"running": sshd_pid(store) is not None, "wanted": sshd_wanted(config, shares, now),
                 "connections": len([p for p in sshd_sessions(sshd_pid(store) or 0)
                                     if _comm(p) in SESSION_COMMS]) if sshd_pid(store) else 0},
        "table": table, "shares": counts,
        "ids": {sid: status(share, now) for sid, share in shares.items()},
        # A key in the file whose share is over would be a fault; none is expected.
        "stray_keys": sorted(sid for sid, s in shares.items()
                             if status(s, now) != "active" and key_blob(s.get("pubkey") or "") in listed),
        "in_flight": sum((running.get("active") or {}).values()),
    }


def _add(store: Store, req: dict) -> dict:
    share = _clean_share(req.get("share"))
    with store.locked():
        shares = store.shares(strict=True)      # never write over a table that could not be read
        if share["id"] in shares:
            raise GateError("share %s already exists" % share["id"])
        if share["name"] and any(s.get("name") == share["name"] and status(s) == "active"
                                 for s in shares.values()):
            raise GateError("an active share is already named %s" % share["name"])
        if share["pubkey"]:
            ssh = prepare_sshd(store, store.config())
            if ssh["state"] != "ready":
                raise GateError("this box cannot take tunnel shares: %s" % ssh["note"])
        shares[share["id"]] = share
        store.save_shares(shares)
        sync_keys(store)
    try:
        start(store)
        taken = ask(store, {"op": "reload"}) or {}
        if not taken.get("ok"):
            raise GateError("the gateway did not take the new share")
        if share["pubkey"] and taken.get("sshd") != "running":
            raise GateError("the share sshd did not start (see %s)" % store.sshd_log_path)
    except GateError:
        with store.locked():        # never leave a token that nothing is checking
            shares = store.shares()
            shares.pop(share["id"], None)
            store.save_shares(shares)
            sync_keys(store)
        raise
    store.audit("share.added", id=share["id"], name=share["name"], expires_at=share["expires_at"],
                public=share["public"], limits=share["limits"])
    return {"ok": True, "id": share["id"]}


def _key_listed(store: Store, sid: str) -> bool:
    """Is a line for this share in the key file? Looked up, not assumed."""
    try:
        with open(store.keys_path, "rb") as handle:
            return any(line.split()[-1:] == [sid.encode()] for line in handle.read().splitlines())
    except FileNotFoundError:
        return False
    except OSError:
        return True         # it could not be looked at, so it is not called gone


def _revoke(store: Store, req: dict) -> dict:
    """Mark shares revoked, take their keys out, cut their sessions.

    Safe to repeat: an id that is unknown or already revoked is reported, not
    refused, and the key and session steps run again every time. `blobs` are
    keys of shares made before the gateway existed, which sit in the box's own
    authorized_keys: those lines are removed there, and nothing else is.
    """
    now = time.time()
    table, error = "ok", None
    with store.locked():
        try:
            shares = store.shares(strict=True)
        except GateError:
            # Nobody gets in on an unreadable table. Keep it for a look and
            # start again empty; the key file is rebuilt from that, so it empties too.
            with contextlib.suppress(OSError):
                os.replace(store.shares_path, "%s.unreadable-%d" % (store.shares_path, int(now)))
            shares, table = {}, "reset"
            store.audit("shares.unreadable_reset")
        # Every id that was named gets an answer, `all` or not: a share the
        # table no longer holds is reported `unknown`, which is as gone as it gets.
        ids = sorted({str(i) for i in (req.get("ids") or [])} | (set(shares) if req.get("all") else set()))
        report: dict = {}
        for sid in ids:
            share = shares.get(sid)
            if share is None:
                report[sid] = {"status": "unknown"}
                continue
            was = status(share, now)
            if not share.get("revoked_at"):
                share["revoked_at"] = now
            report[sid] = {"status": "revoked", "was": was, "name": share.get("name") or ""}
        store.save_shares(shares)
        try:
            sync_keys(store)
        except OSError as exc:
            error = "key file: %s" % (exc.strerror or type(exc).__name__)
    legacy = [b for b in (req.get("blobs") or []) if isinstance(b, str) and BLOB_RE.match(b)]
    left: set = set()
    if legacy:
        path = authorized_keys_path()
        try:
            strip_keys(path, legacy)
            left = keys_present(path, legacy)
        except OSError as exc:
            error, left = "%s: %s" % (path, exc.strerror or type(exc).__name__), set(legacy)
    answer = ask(store, {"op": "reload"})
    daemon = "ok" if answer is not None else "down"
    stale = None if answer is not None else _daemon_pid(store)
    if stale:
        # It is running but did not confirm the new table. Nothing may keep
        # serving from the old one, so it goes; a fresh one reads the file.
        with contextlib.suppress(OSError):
            os.kill(stale, signal.SIGKILL)
        for _ in range(50):
            if not daemon_alive(store):
                break
            time.sleep(0.1)
        daemon = "restarted"
        try:
            start(store)
            answer = ask(store, {"op": "reload"})
        except GateError:
            daemon = "down"
    # With no daemon nothing is served, but the share sshd is not left running
    # for shares that are over.
    sshd = (answer or {}).get("sshd") or supervise_sshd(store, store.config())
    closed = (answer or {}).get("closed") or {}
    for sid in ids:
        report[sid]["key"] = "present" if _key_listed(store, sid) else "absent"
        report[sid]["sessions_closed"] = int(closed.get(sid, 0))
        if report[sid].get("was") == "active":
            store.audit("share.revoked", id=sid, name=(shares.get(sid) or {}).get("name") or "",
                        sessions_closed=report[sid]["sessions_closed"], key=report[sid]["key"])
    stuck = [sid for sid in ids if report[sid]["key"] == "present"]
    return {"ok": not left and not stuck, "shares": report, "daemon": daemon, "table": table,
            "sshd": sshd, "killed": (answer or {}).get("killed") or [],
            "blobs_present": sorted(left), "error": error}


def _list(store: Store) -> dict:
    running = ask(store, {"op": "info"}, timeout=3.0)
    usage = (running or {}).get("usage") or (read_json(store.usage_path, {}) or {}).get("shares") or {}
    active = (running or {}).get("active") or {}
    now = time.time()
    rows = []
    for sid, share in sorted(store.shares().items(), key=lambda kv: kv[1].get("created_at") or 0):
        used = usage.get(sid) or {}
        rows.append({"id": sid, "name": share.get("name") or "",
                     "created_at": share.get("created_at"), "expires_at": share.get("expires_at"),
                     "revoked_at": share.get("revoked_at"), "status": status(share, now),
                     "public": bool(share.get("public")), "limits": share.get("limits") or {},
                     "tunnel": bool(share.get("pubkey")),
                     "requests": int(used.get("requests") or 0),
                     "first_used": used.get("first_used"), "last_used": used.get("last_used"),
                     "in_flight": int(active.get(sid) or 0)})
    return {"ok": True, "running": bool(running), "shares": rows}


def control(store: Store, req: dict) -> dict:
    op = req.get("op")
    if op == "configure":
        return _configure(store, req)
    if op == "info":
        return _info(store)
    if op == "add":
        return _add(store, req)
    if op == "revoke":
        return _revoke(store, req)
    if op == "list":
        return _list(store)
    if op == "status":
        return _status(store)
    if op == "stop":
        return {"ok": True, "stopped": stop(store)}
    raise GateError("unknown op")


def ctl(store: Store | None = None) -> int:
    """Run the requests on stdin in order, stopping at the first that fails."""
    store = store or Store()
    try:
        request = json.loads(sys.stdin.buffer.read().decode("utf-8") or "{}")
    except ValueError:
        print(json.dumps({"results": [{"ok": False, "error": "request was not JSON"}]}))
        return 2
    results = []
    for req in request.get("ops") or [request]:
        try:
            results.append(control(store, req if isinstance(req, dict) else {}))
        except GateError as exc:
            results.append({"ok": False, "error": str(exc)})
        except OSError as exc:
            results.append({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc.strerror or "")})
        if not results[-1].get("ok"):
            break
    print(json.dumps({"version": VERSION, "results": results}))
    return 0 if results and all(r.get("ok") for r in results) else 1


def main(argv: list) -> int:
    command = argv[1] if len(argv) > 1 else ""
    store = Store()
    if command == "ctl":
        return ctl(store)
    if command == "serve":
        return serve(store)
    if command == "start":
        try:
            start(store)
        except GateError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0
    if command == "stop":
        stop(store)
        return 0
    print("usage: gate.py ctl|start|serve|stop", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
