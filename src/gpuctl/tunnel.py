"""SSH tunnel to a deployment, so clients talk to vLLM on localhost.

Vast publishes the vLLM port as plain HTTP on a public IP: the serving key,
every prompt and every reply cross the internet unencrypted, and nothing
proves a reply came from the box. With a tunnel the clients are pointed at
`http://127.0.0.1:<port>` instead and the traffic rides SSH.

The tunnel outlives the command that opened it. A small supervisor
(`python -m gpuctl.tunnel …`) runs detached, reconnects when ssh drops, and
exits once the deployment is no longer tracked or another supervisor has
replaced it. Everything needed to find and stop it lives in
`dep.notes["tunnel"]`.

The box's host key is pinned per deployment. Where the box printed its host
keys into the instance log, the pin comes from that log, fetched over Vast's
authenticated API, and ssh is strict from the first connection. Otherwise the
key is trusted on first use and that is said out loud. Either way a key that
later differs stops the connection: nothing here resets a pin.
"""
from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from . import config, state
from .state import Deployment

NOTE = "tunnel"
ACCESS = "ssh"             # where a deployment without a tunnel keeps its key record
BIND = "bind"              # notes["bind"] == "loopback": vLLM is not published at all
LOOPBACK = "loopback"
VERIFIED = "vast-log"      # host key matched what the box printed into its Vast log
FIRST_USE = "first-use"    # host key accepted unseen the first time
HOSTKEY_MARK = "[gpuctl] hostkey"
HOSTKEY_TAIL = 4000        # log lines asked for; a log this long is not trusted for host keys
RUN_TIMEOUT = 90.0
_KEY_RE = re.compile(r"\b(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521))\s+(AAAA[0-9A-Za-z+/]+=*)")
RETRY_SECONDS = 5.0
UP_TIMEOUT = 30.0          # ssh connecting and binding the local port
KEY_SETTLE_TIMEOUT = 90.0  # Vast takes a few seconds to install an attached key
PREFLIGHT_TIMEOUT = 40.0
PUBLIC_KEYS = ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub")


class TunnelError(RuntimeError):
    """`fatal` means retrying will not help: something has to change first."""

    def __init__(self, message: str, *, fatal: bool = False) -> None:
        super().__init__(message)
        self.fatal = fatal


# ------------------------------------------------------------------ the record


def loopback(dep: Deployment) -> bool:
    """Is vLLM bound to the box's loopback, with no published port to fall back on?"""
    return dep.notes.get(BIND) == LOOPBACK


def wanted(dep: Deployment) -> bool:
    """Should this deployment's clients and probes go through a tunnel?"""
    return dep.notes.get(NOTE) is not None or loopback(dep)


def want(dep: Deployment) -> None:
    """Record the intent. The tunnel itself opens once the box has sshd."""
    dep.notes.setdefault(NOTE, {})


def local_url(dep: Deployment) -> str | None:
    """`http://127.0.0.1:<port>` if our supervisor is up and the port answers."""
    note = dep.notes.get(NOTE) or {}
    pid, port = note.get("pid"), note.get("local_port")
    if not pid or not port or not _is_supervisor(pid) or not _listening(port):
        return None
    return f"http://127.0.0.1:{port}"


def log_path(instance_id: int) -> Path:
    return config.STATE_DIR / f"tunnel-{instance_id}.log"


def known_hosts_path(instance_id: int) -> Path:
    return config.STATE_DIR / f"tunnel-{instance_id}.known_hosts"


# ------------------------------------------------------------------------ ssh


# ------------------------------------------------------------------ host keys


def parse_host_keys(log: object, *, tail: int | None = None) -> list[tuple[str, str]]:
    """Host keys the box printed into its own log: (type, blob) pairs.

    Only the lines the onstart script marked count, and only the first run of
    them: those are written before the model server exists, so nothing a
    request makes the server log can add a key later. That holds only for a
    log seen from its beginning. `tail` is how many lines were asked for: a
    log that fills it may have lost its start, and yields no keys.
    """
    if not isinstance(log, str):
        return []
    if tail is not None and len(log.splitlines()) >= tail:
        return []
    keys: list[tuple[str, str]] = []
    seen = False
    for line in log.splitlines():
        if HOSTKEY_MARK not in line:
            if seen and keys:
                break
            continue
        seen = True
        found = _KEY_RE.search(line.split(HOSTKEY_MARK, 1)[1])
        if found and found.groups() not in keys and _whole_key(*found.groups()):
            keys.append((found.group(1), found.group(2)))
    return keys


def _whole_key(kind: str, blob: str) -> bool:
    """Is this the complete key it claims to be? Vast's log cuts long lines, and
    a key cut short matches nothing: it is not worth pinning."""
    try:
        raw = base64.b64decode(blob, validate=True)
    except ValueError:
        return False
    name = kind.encode()
    return raw[:4] == len(name).to_bytes(4, "big") and raw[4:4 + len(name)] == name


def host_field(host: str, port: int) -> str:
    return host if port == 22 else f"[{host}]:{port}"


def pinned(instance_id: int) -> list[tuple[str, str]]:
    """The host keys this deployment is pinned to, if any."""
    try:
        text = known_hosts_path(instance_id).read_text(encoding="utf-8")
    except OSError:
        return []
    keys = []
    for line in text.splitlines():
        found = None if line.lstrip().startswith("#") else _KEY_RE.search(line)
        if found and found.groups() not in keys:
            keys.append((found.group(1), found.group(2)))
    return keys


def trust(instance_id: int) -> str:
    """How the pin was established: VERIFIED, FIRST_USE, or "" when there is none."""
    if not pinned(instance_id):
        return ""
    try:
        first = known_hosts_path(instance_id).read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return FIRST_USE
    return VERIFIED if first.strip() == f"# gpuctl: {VERIFIED}" else FIRST_USE


def pin(instance_id: int, host: str, port: int, keys: list[tuple[str, str]], how: str) -> None:
    """Write the pin for one address. `keys` is everything the box may present."""
    config.ensure_dirs()
    path = known_hosts_path(instance_id)
    lines = [f"# gpuctl: {how}"] + [f"{host_field(host, port)} {kind} {blob}" for kind, blob in keys]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.chmod(0o600)
    tmp.replace(path)


def fingerprint(blob: str) -> str:
    """The `SHA256:…` form ssh prints, for comparing by eye or by phone."""
    try:
        digest = hashlib.sha256(base64.b64decode(blob)).digest()
    except ValueError:
        return "SHA256:?"
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def fingerprints(instance_id: int) -> list[str]:
    return [f"{kind} {fingerprint(blob)}" for kind, blob in pinned(instance_id)]


def _ssh_options(instance_id: int) -> list[str]:
    # The host key is pinned per deployment, not in ~/.ssh/known_hosts: Vast
    # reuses proxy host:port pairs across instances, so a shared file would
    # either collide with a stale entry or need its checks turned off.
    # Once there is a pin nothing new is ever accepted.
    opts = [
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=20",
        "-o", f"StrictHostKeyChecking={'yes' if pinned(instance_id) else 'accept-new'}",
        "-o", f"UserKnownHostsFile={known_hosts_path(instance_id)}",
    ]
    key = os.environ.get("GPUCTL_SSH_KEY", "").strip()
    if key:
        opts += ["-i", str(Path(key).expanduser()), "-o", "IdentitiesOnly=yes"]
    return opts


def ssh_command(instance_id: int, host: str, port: int, local_port: int, remote_port: int) -> list[str]:
    return [
        "ssh", "-N", *_ssh_options(instance_id),
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        # Bound to loopback explicitly: the point is to keep this off the network.
        # The far end is named by address too: vLLM listens on 127.0.0.1 only.
        "-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        "-p", str(port), f"root@{host}",
    ]


def public_key() -> tuple[Path, str] | None:
    """A local public key to authorise on the box, without its comment.

    The comment is usually `user@host` or an email address, which Vast has no
    need to see.
    """
    override = os.environ.get("GPUCTL_SSH_KEY", "").strip()
    if override:
        candidates = [Path(override + ".pub").expanduser()]
    else:
        candidates = [Path.home() / ".ssh" / name for name in PUBLIC_KEYS]
    for path in candidates:
        try:
            parts = path.read_text(encoding="utf-8").split()
        except OSError:
            continue
        if len(parts) >= 2:
            return path, f"{parts[0]} {parts[1]}"
    return None


def _preflight(instance_id: int, host: str, port: int) -> tuple[bool, str]:
    """Can we log in at all? Returns (ok, last line of ssh's complaint)."""
    cmd = ["ssh", *_ssh_options(instance_id), "-p", str(port), f"root@{host}", "true"]
    try:
        done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=PREFLIGHT_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, "ssh timed out"
    except OSError as exc:
        return False, str(exc)
    lines = [line for line in done.stderr.strip().splitlines() if line.strip()]
    return done.returncode == 0, lines[-1].strip() if lines else ""


def run(instance_id: int, host: str, port: int, command: str, data: bytes = b"",
        timeout: float = RUN_TIMEOUT) -> tuple[int, str, str]:
    """Run one command on the box as the owner. `data` is its stdin.

    Anything secret goes in `data`, never in `command`: a command line is
    visible to every process on both machines.
    """
    cmd = ["ssh", *_ssh_options(instance_id), "-p", str(port), f"root@{host}", command]
    try:
        done = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 255, "", "ssh timed out"
    except OSError as exc:
        return 255, "", str(exc)
    return (done.returncode, done.stdout.decode("utf-8", "replace"),
            done.stderr.decode("utf-8", "replace"))


def _spawn(instance_id: int, host: str, port: int, local_port: int, remote_port: int) -> int:
    config.ensure_dirs()
    with log_path(instance_id).open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "gpuctl.tunnel", str(instance_id), host, str(port),
             str(local_port), str(remote_port)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            start_new_session=True,   # survives this command; own process group
        )
    return proc.pid


def _listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def _is_supervisor(pid: int) -> bool:
    """Is `pid` one of our supervisors? Guards against a recycled pid."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        try:
            cmdline = subprocess.run(["ps", "-o", "args=", "-p", str(pid)],
                                     capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            return False
    return "gpuctl.tunnel" in cmdline


def _free_port(preferred: list[int]) -> int:
    for port in preferred:
        if port and not _listening(port):
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError:
                    continue
                return port
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _kill(pid: int) -> None:
    if not _is_supervisor(pid):
        return
    try:
        os.killpg(pid, signal.SIGTERM)   # the supervisor and its ssh child
    except OSError:
        pass


# ------------------------------------------------------------------ lifecycle


def _mismatch(why: str) -> bool:
    low = why.lower()
    return "host key verification failed" in low or "host identification has changed" in low


def access(
    dep: Deployment,
    host: str,
    port: int,
    *,
    attach: Callable[[str], None] | None = None,
    host_keys: Callable[[], list[tuple[str, str]]] | None = None,
) -> None:
    """Make sure this machine can log in to the box, with its host key pinned.

    `attach` authorises a public key on the instance. It is called at most
    once per deployment, and only after ssh has refused every key this machine
    offered: keys registered on the Vast account are installed at rent time,
    but that account key is often on a different machine than this one.

    `host_keys` returns the keys the box published through Vast. It is asked
    once, before the first connection; with an answer, ssh is strict from the
    start. Set GPUCTL_HOST_KEY=first-use to skip it.
    """
    if not shutil.which("ssh"):
        raise TunnelError("no `ssh` on PATH", fatal=True)
    note = dep.notes[NOTE] if dep.notes.get(NOTE) is not None else dep.notes.setdefault(ACCESS, {})
    config.ensure_dirs()
    have = pinned(dep.instance_id)
    if not have:
        published = []
        if host_keys is not None and os.environ.get("GPUCTL_HOST_KEY", "").strip() != FIRST_USE:
            published = host_keys()
        if published:
            pin(dep.instance_id, host, port, published, VERIFIED)
        else:
            # ssh appends the key it accepts below this line.
            path = known_hosts_path(dep.instance_id)
            path.write_text(f"# gpuctl: {FIRST_USE}\n", encoding="utf-8")
            path.chmod(0o600)
    elif not any(line.startswith(host_field(host, port) + " ")
                 for line in known_hosts_path(dep.instance_id).read_text(encoding="utf-8").splitlines()):
        # Same box at a new address (Vast moved it between proxy and direct):
        # the keys are the box's own, so the pin follows it.
        pin(dep.instance_id, host, port, have, trust(dep.instance_id))

    ok, why = _preflight(dep.instance_id, host, port)
    if not ok and _mismatch(why):
        how = ("the one the box published in its Vast log" if trust(dep.instance_id) == VERIFIED
               else "the one pinned on first use")
        raise TunnelError(
            f"the SSH host key offered at {host}:{port} is not {how}. Not connecting: "
            f"someone may be between this machine and the box. Pinned: "
            f"{', '.join(fingerprints(dep.instance_id)) or 'none'} "
            f"({known_hosts_path(dep.instance_id)}).", fatal=True)
    attached = any((dep.notes.get(key) or {}).get("key_attached") for key in (NOTE, ACCESS))
    if not ok and "permission denied" in why.lower():
        if not attached:
            found = public_key()
            if attach is None or found is None:
                raise TunnelError(
                    "the box refused this machine's SSH keys and there is no public key "
                    "to attach. Add one at https://cloud.vast.ai/manage-keys/ or point "
                    "GPUCTL_SSH_KEY at a private key with a .pub beside it.", fatal=True)
            path, key = found
            attach(key)
            note.update(key_attached=True, key_path=str(path))
            state.save(dep)
        deadline = time.time() + KEY_SETTLE_TIMEOUT
        while not ok and "permission denied" in why.lower() and time.time() < deadline:
            time.sleep(RETRY_SECONDS)
            ok, why = _preflight(dep.instance_id, host, port)
        if not ok and "permission denied" in why.lower():
            raise TunnelError(
                f"the box still refuses {note.get('key_path') or 'this machine’s key'} "
                f"after it was attached to the instance.", fatal=True)
    if not ok:
        raise TunnelError(f"ssh to {host}:{port} failed: {why or 'no detail'}")


def ensure(
    dep: Deployment,
    host: str,
    port: int,
    *,
    attach: Callable[[str], None] | None = None,
    host_keys: Callable[[], list[tuple[str, str]]] | None = None,
) -> str:
    """Open the tunnel if it is not already up. Returns the local URL."""
    if not shutil.which("ssh"):
        raise TunnelError("no `ssh` on PATH", fatal=True)
    note = dep.notes.setdefault(NOTE, {})
    url = local_url(dep)
    if url and (note.get("ssh_host"), note.get("ssh_port")) == (host, port):
        return url
    if note.get("pid"):
        _kill(note["pid"])
        # Let the old listener go, so the clients' port can be reused.
        for _ in range(20):
            if not note.get("local_port") or not _listening(note["local_port"]):
                break
            time.sleep(0.25)

    access(dep, host, port, attach=attach, host_keys=host_keys)

    local_port = _free_port([note.get("local_port") or 0, dep.port])
    pid = _spawn(dep.instance_id, host, port, local_port, dep.port)
    note.update(pid=pid, local_port=local_port, ssh_host=host, ssh_port=port)
    state.save(dep)

    deadline = time.time() + UP_TIMEOUT
    while time.time() < deadline:
        url = local_url(dep)
        if url:
            return url
        time.sleep(0.5)
    _kill(pid)
    raise TunnelError(f"the tunnel did not come up; see {log_path(dep.instance_id)}")


def stop(dep: Deployment, *, forget: bool = False) -> bool:
    """Close the tunnel. Returns True if there was one.

    The host key pin outlives the tunnel while the box does: shares hand it to
    other machines, and reopening must not mean trusting a key afresh. `forget`
    drops it, for a box that is gone.
    """
    note = dep.notes.pop(NOTE, None)
    if note is not None and note.get("key_attached"):
        # The key is still on the box; do not try to attach it a second time.
        dep.notes[ACCESS] = {"key_attached": True, "key_path": note.get("key_path")}
    if note is not None and note.get("pid"):
        _kill(note["pid"])
    log_path(dep.instance_id).unlink(missing_ok=True)
    if forget:
        dep.notes.pop(ACCESS, None)
        known_hosts_path(dep.instance_id).unlink(missing_ok=True)
    if note is not None or forget:
        state.save(dep)
    return note is not None


# ----------------------------------------------------------------- supervisor


def supervise(instance_id: int, host: str, port: int, local_port: int, remote_port: int) -> None:
    """Keep ssh connected until the deployment goes away or we are replaced."""
    child: subprocess.Popen | None = None

    def leave(*_: object) -> None:
        if child is not None and child.poll() is None:
            child.terminate()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, leave)
    first = True
    while True:
        if not first:
            # Not checked before the first connection: `ensure` records our pid
            # just after starting us, and we may get here before it has.
            dep = state.find(instance_id)
            if dep is None or (dep.notes.get(NOTE) or {}).get("pid") != os.getpid():
                print(f"{time.strftime('%T')} no longer wanted; exiting", flush=True)
                return
        first = False
        print(f"{time.strftime('%T')} connecting 127.0.0.1:{local_port} -> "
              f"{instance_id}:{remote_port} via {host}:{port}", flush=True)
        child = subprocess.Popen(ssh_command(instance_id, host, port, local_port, remote_port),
                                 stdin=subprocess.DEVNULL)
        code = child.wait()
        print(f"{time.strftime('%T')} ssh exited {code}; retrying in {RETRY_SECONDS:g}s", flush=True)
        time.sleep(RETRY_SECONDS)


if __name__ == "__main__":
    supervise(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
