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
"""
from __future__ import annotations

import os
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


def wanted(dep: Deployment) -> bool:
    """Should this deployment's clients and probes go through a tunnel?"""
    return dep.notes.get(NOTE) is not None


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


def _ssh_options(instance_id: int) -> list[str]:
    # The host key is pinned per deployment, not in ~/.ssh/known_hosts: Vast
    # reuses proxy host:port pairs across instances, so a shared file would
    # either collide with a stale entry or need its checks turned off.
    opts = [
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=20",
        "-o", "StrictHostKeyChecking=accept-new",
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
        "-L", f"127.0.0.1:{local_port}:localhost:{remote_port}",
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


def ensure(
    dep: Deployment,
    host: str,
    port: int,
    *,
    attach: Callable[[str], None] | None = None,
) -> str:
    """Open the tunnel if it is not already up. Returns the local URL.

    `attach` authorises a public key on the instance. It is called at most
    once per deployment, and only after ssh has refused every key this machine
    offered: keys registered on the Vast account are installed at rent time,
    but that account key is often on a different machine than this one.
    """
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
    config.ensure_dirs()

    ok, why = _preflight(dep.instance_id, host, port)
    if not ok and "permission denied" in why.lower():
        if not note.get("key_attached"):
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


def stop(dep: Deployment) -> bool:
    """Close the tunnel and forget it. Returns True if there was one."""
    note = dep.notes.pop(NOTE, None)
    if note is None:
        return False
    if note.get("pid"):
        _kill(note["pid"])
    for path in (log_path(dep.instance_id), known_hosts_path(dep.instance_id)):
        path.unlink(missing_ok=True)
    state.save(dep)
    return True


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
