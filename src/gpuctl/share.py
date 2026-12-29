"""Hand a serving deployment to another machine, and take it back.

`gpuctl share` gives another machine its own way in to a deployment: a fresh
SSH key and a token of its own for the model. Neither is the owner's. The key
is not for the box's sshd but for a second one that the gateway on the box
(`gate.py`) runs for shares alone, and all that one allows is a forward to the
gateway's port. The gateway checks the token on every request, so a share can
expire, be listed, be limited and be revoked while the owner's key, the
owner's tunnel and every other share carry on.

This module is the owner's side: what to ask of the gateway, what to record,
what to hand over. It does not talk ssh or HTTP itself. `GateClient` is given
a function that runs a command on the box (`tunnel.run`), and the Vast client
is only needed for shares made before the gateway existed.

What this machine keeps about a share is its id, name, dates and the
fingerprint of its key. The private key and the token exist in the command
that is handed over and nowhere else; the box keeps the token's SHA-256 and
the public key. Records live in `dep.notes["shares"]`, events in
`share-audit.log`.

Shares made before the gateway existed carried the owner's serving key. They
are still listed and their SSH key can still be detached, but that serving key
cannot be withdrawn short of destroying the instance, and the tool says so.
"""
from __future__ import annotations

import base64
import contextlib
import gzip
import hashlib
import ipaddress
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import cline as cline_mod
from . import config, state, tunnel
from . import gate as gate_mod
from .state import Deployment
from .vast import VastError

NOTE = "shares"
GATE = "gate"                 # dep.notes["gate"]: the gateway's ports and public certificate
DEFAULT_TTL = "8h"
SHARE_PORT = "share_port"     # dep.notes["share_port"]: the container port of the share sshd
NOT_INSTALLED = "not installed"
MIN_TTL = 60.0
MAX_TTL = 365 * 86400.0
SKEW_WARNING = 120.0
INSTALL_TIMEOUT = 300.0
_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}
_HOST_RE = re.compile(r"^[A-Za-z0-9_.@:\[\]%+-]+$")

CREATING, ACTIVE, EXPIRED = "creating", "active", "expired"
REVOKED, REVOKING, DESTROYED = "revoked", "revoking", "destroyed"
LEGACY, LEGACY_KEY_ONLY = "legacy", "legacy, ssh key removed"
OVER = (EXPIRED, REVOKED, DESTROYED)


class ShareError(RuntimeError):
    """A share could not be made, delivered or revoked. The text holds no secret."""


class GateError(ShareError):
    """The gateway on the box refused, or could not be reached."""


# ------------------------------------------------------------- time and names


def parse_duration(text: str) -> float:
    """`30m`, `8h`, `7d` (also s and w) as seconds."""
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhdw])\s*", str(text).lower())
    if not found:
        raise ShareError(f"cannot read {text!r} as a duration: use a number and a unit, "
                         f"like 30m, 8h or 7d")
    seconds = float(found.group(1)) * _UNITS[found.group(2)]
    if seconds < MIN_TTL:
        raise ShareError(f"{text} is too short: a share lasts at least a minute")
    if seconds > MAX_TTL:
        raise ShareError(f"{text} is too long: the most is 365d. Use --no-expiry for a "
                         f"share that lasts as long as the instance")
    return seconds


def iso(ts: float | None) -> str | None:
    """A UTC timestamp, to the second."""
    if ts is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(ts)))


def check_name(name: str) -> str:
    if not gate_mod.NAME_RE.match(name):
        raise ShareError(f"{name!r} cannot be a share name: use up to 32 letters, digits, "
                         f"dots, dashes or underscores, starting with a letter or digit")
    return name


def redact(text: str, *secrets_: str | None) -> str:
    """`text` with every given secret blanked, for anything that is shown or logged."""
    for secret in secrets_:
        if secret:
            text = text.replace(secret, "***")
    return text


# ----------------------------------------------------------------- credentials


def new_share_id(taken: set[str] | None = None) -> str:
    """`s` and seven hex digits: never all digits, so never mistaken for an instance."""
    while True:
        sid = "s" + secrets.token_hex(4)[:7]
        if sid not in (taken or set()):
            return sid


def new_token() -> str:
    return "gps-" + secrets.token_urlsafe(32)


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_keypair() -> tuple[str, str]:
    """A fresh ed25519 pair: (private key text, `type blob` without a comment)."""
    if not shutil.which("ssh-keygen"):
        raise ShareError("no `ssh-keygen` on PATH")
    with tempfile.TemporaryDirectory() as tmp:        # 0700, and gone on any exit
        path = Path(tmp) / "key"
        try:
            subprocess.run(
                ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", str(path)],
                stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ShareError(f"ssh-keygen failed: {type(exc).__name__}") from None
        private = path.read_text(encoding="utf-8")
        parts = path.with_name("key.pub").read_text(encoding="utf-8").split()
    return private, f"{parts[0]} {parts[1]}"


def new_tls_cert(ip: str, instance_id: int, days: int = 90) -> tuple[str, str]:
    """A self-signed certificate for the public endpoint: (certificate, private key).

    Self-signed is the point. The recipient is handed this exact certificate
    and trusts nothing else, so no authority has to vouch for a rented IP.
    """
    try:
        address = str(ipaddress.ip_address(ip.strip()))
    except ValueError:
        raise ShareError(f"the instance's public address {ip!r} is not an IP address") from None
    if not shutil.which("openssl"):
        raise ShareError("a public share needs `openssl` on PATH to make its certificate")
    with tempfile.TemporaryDirectory() as tmp:
        key, cert = Path(tmp) / "key", Path(tmp) / "cert"
        try:
            subprocess.run(
                ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                 "-nodes", "-keyout", str(key), "-out", str(cert), "-days", str(int(days)),
                 "-subj", f"/CN=gpuctl-{int(instance_id)}", "-addext", f"subjectAltName=IP:{address}"],
                stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ShareError(f"openssl could not make a certificate: {type(exc).__name__}") from None
        return cert.read_text(encoding="utf-8"), key.read_text(encoding="utf-8")


# ----------------------------------------------------------- the box's gateway

# Run on the box as `python3 -c BOOTSTRAP` with the request on stdin. It is the
# same text every time and holds nothing secret, so it is safe as an argument.
# It writes the gateway beside its state if the copy there differs, then hands
# the request to it.
BOOTSTRAP = """\
import json, os, subprocess, sys
req = json.load(sys.stdin)
home = os.environ.get("GPUCTL_GATE_DIR") or "/opt/gpuctl"
path = os.path.join(home, "gate.py")
os.makedirs(home, mode=0o700, exist_ok=True)
source = req.pop("source").encode()
try:
    with open(path, "rb") as handle:
        current = handle.read()
except OSError:
    current = b""
if current != source:
    # A name of its own: two commands installing at once must not write the same file.
    new = "%s.%d.new" % (path, os.getpid())
    try:
        with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700), "wb") as handle:
            handle.write(source)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(new, path)
    finally:
        if os.path.exists(new):
            os.unlink(new)
done = subprocess.run([sys.executable, path, "ctl"], input=json.dumps(req).encode())
sys.exit(done.returncode)
"""

# Reading must change nothing on the box, so it does not go through the
# bootstrap: it runs the copy that is already there, or reports that none is.
READ_ONLY = ('f="${GPUCTL_GATE_DIR:-/opt/gpuctl}/gate.py"; '
             '[ -f "$f" ] || { echo gpuctl-gate-not-installed; exit 3; }; exec python3 "$f" ctl')

Runner = Callable[[str, bytes], "tuple[int, str, str]"]


def remote_command() -> str:
    return shlex.join(["python3", "-c", BOOTSTRAP])


class GateClient:
    """Requests to the gateway's control program, over the owner's ssh."""

    def __init__(self, run: Runner) -> None:
        self._run = run

    def call(self, *ops: dict[str, Any]) -> list[dict[str, Any]]:
        """Run `ops` in order on the box. Stops at the first that fails."""
        payload = json.dumps({"source": Path(gate_mod.__file__).read_text(encoding="utf-8"),
                              "ops": list(ops)}).encode("utf-8")
        code, out, err = self._run(remote_command(), payload)
        reply = None
        for line in reversed(out.splitlines()):
            try:
                reply = json.loads(line)
                break
            except ValueError:
                continue
        if not isinstance(reply, dict) or not isinstance(reply.get("results"), list):
            tail = [line.strip() for line in err.splitlines() if line.strip()][-1:]
            why = tail[0][:200] if tail else f"exit status {code}"
            raise GateError(f"could not run the share gateway on the box: {why}")
        return reply["results"]

    def read(self, op: str) -> dict[str, Any]:
        """One read-only request to the gateway as it is installed now. Installs nothing."""
        code, out, err = self._run(READ_ONLY, json.dumps({"ops": [{"op": op}]}).encode("utf-8"))
        if "gpuctl-gate-not-installed" in out:
            raise GateError(NOT_INSTALLED)
        for line in reversed(out.splitlines()):
            try:
                results = json.loads(line).get("results") or []
            except (ValueError, AttributeError):
                continue
            if results and results[-1].get("ok"):
                return results[-1]
            raise GateError(str((results[-1] if results else {}).get("error") or "refused")[:300])
        tail = [line.strip() for line in err.splitlines() if line.strip()][-1:]
        raise GateError(tail[0][:200] if tail else f"exit status {code}")

    def call_ok(self, *ops: dict[str, Any]) -> list[dict[str, Any]]:
        results = self.call(*ops)
        if len(results) < len(ops) or not all(r.get("ok") for r in results):
            failed = next((r for r in results if not r.get("ok")), {})
            raise GateError(str(failed.get("error") or "the share gateway refused the request")[:300])
        return results


def gate_port(dep: Deployment) -> int:
    return int((dep.notes.get(GATE) or {}).get("port") or dep.port + 1)


def _configure_op(dep: Deployment, tls: dict[str, Any] | None = None) -> dict[str, Any]:
    op: dict[str, Any] = {"op": "configure", "listen_port": gate_port(dep),
                          "upstream_port": dep.port, "upstream_key": dep.serve_key}
    if dep.notes.get(SHARE_PORT):
        op["ssh_port"] = int(dep.notes[SHARE_PORT])
    if tls:
        op["tls"] = tls
    return op


# --------------------------------------------------------------------- records
#
# Share records live in the deployment's notes and are written only through
# `state.update`, which reads, changes and writes the state file as one step
# under the state lock. Other gpuctl processes save the same deployment for
# their own reasons; they neither lose a share nor bring one back.


def audit(event: str, instance_id: int, **fields: Any) -> None:
    """Append one event to the owner's log. Ids, names and dates only."""
    config.ensure_dirs()
    line = json.dumps({"at": iso(time.time()), "event": event, "instance": instance_id, **fields},
                      sort_keys=True) + "\n"
    try:
        fd = os.open(config.STATE_DIR / "share-audit.log",
                     os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        pass


def records(dep: Deployment) -> list[dict[str, Any]]:
    return [r for r in (dep.notes.get(NOTE) or []) if isinstance(r, dict)]


def is_legacy(record: dict[str, Any]) -> bool:
    return "id" not in record


def record_id(record: dict[str, Any]) -> str:
    return record["id"] if not is_legacy(record) else f"legacy-{record.get('key_id')}"


def status_of(record: dict[str, Any], now: float | None = None) -> str:
    if is_legacy(record):
        return record.get("status") or LEGACY
    current = record.get("status") or ACTIVE
    expires = record.get("expires_at")
    if current == ACTIVE and expires is not None and (now or time.time()) >= float(expires):
        return EXPIRED
    return current


def live(dep: Deployment) -> list[dict[str, Any]]:
    """Shares that may still hold something: everything not confirmed over."""
    return [r for r in records(dep) if status_of(r) not in (*OVER, LEGACY_KEY_ONLY)]


def find(dep: Deployment, ref: str) -> list[dict[str, Any]]:
    """Records matching an id, else a name. A name can match several past shares."""
    exact = [r for r in records(dep) if record_id(r) == ref]
    if exact:
        return exact
    named = [r for r in records(dep) if not is_legacy(r) and r.get("name") == ref]
    current = [r for r in named if status_of(r) not in OVER]
    return current or named


def _put(instance_id: int, record: dict[str, Any] | None = None, *, drop: str | None = None,
         gate_note: dict[str, Any] | None = None) -> Deployment | None:
    """Write one record (or remove one) into the copy of the deployment on disk now."""
    def change(dep: Deployment) -> None:
        rows = records(dep)
        if record is not None:
            for i, row in enumerate(rows):
                if record_id(row) == record_id(record):
                    rows[i] = record
                    break
            else:
                rows.append(record)
        if drop is not None:
            rows = [r for r in rows if record_id(r) != drop]
        if rows:
            dep.notes[NOTE] = rows
        else:
            dep.notes.pop(NOTE, None)
        if gate_note is not None:
            dep.notes[GATE] = gate_note

    return state.update(instance_id, change)


# ---------------------------------------------------------------------- create


@dataclass
class Created:
    record: dict[str, Any]
    script: str
    token: str
    host_key: str = ""
    warnings: list[str] = field(default_factory=list)


def _undo(gate: GateClient, dep: Deployment, record: dict[str, Any]) -> None:
    """Take back a share that was not finished. What cannot be undone stays listed."""
    try:
        gate.call_ok({"op": "revoke", "ids": [record["id"]]})
        clean = True
    except ShareError:
        clean = False
    if clean:
        _put(dep.instance_id, drop=record["id"])
    else:
        _put(dep.instance_id, dict(record, status=REVOKING, pending=["box"]))
    audit("create_rolled_back", dep.instance_id, id=record["id"], name=record.get("name") or "",
          clean=clean)


def no_share_port(instance_id: int) -> str:
    return (f"instance {instance_id} has no port for share connections: it was rented before "
            f"shares had one, and a port cannot be added to a running instance. Rent a new "
            f"instance to share it.")


def create(
    dep: Deployment,
    gate: GateClient,
    *,
    name: str = "",
    ttl: float | None,
    block: dict[str, Any],
    model_id: str,
    ssh_at: tuple[str, int] | None = None,
    with_cline: bool = False,
    local_port: int | None = None,
    limits: dict[str, int] | None = None,
    public: tuple[str, int] | None = None,
) -> Created:
    """Mint a share and return the script that carries it.

    `ssh_at` is where the share sshd on the box is reached from outside:
    (address, port). `public` is the same for the TLS endpoint, for a share
    that uses that instead of a tunnel. Any failure, or an interrupt, undoes
    what was done before it is reported.
    """
    if public is None and ssh_at is None:
        raise ShareError(no_share_port(dep.instance_id))
    if name and any(r.get("name") == name and status_of(r) not in OVER
                    for r in records(dep) if not is_legacy(r)):
        raise ShareError(f"a share named {name} is already live. Revoke it first, "
                         f"or use --rotate {name}.")

    note = dict(dep.notes.get(GATE) or {})
    note.setdefault("port", gate_port(dep))
    tls = None
    if public is not None:
        if not dep.notes.get("public_port"):
            raise ShareError(
                f"instance {dep.instance_id} was not rented with --public, so it has no port "
                f"for a public endpoint. Share it over the tunnel instead.")
        if not note.get("tls_cert"):
            cert, key = new_tls_cert(public[0], dep.instance_id)
            tls = {"port": int(dep.notes["public_port"]), "cert": cert, "key": key}
            note["tls_cert"] = cert

    warnings: list[str] = []
    configured, info = gate.call_ok(_configure_op(dep, tls), {"op": "info"})
    tls = None      # the private key has been delivered; this machine keeps no copy
    ssh = configured.get("ssh") or {}
    if public is None and ssh.get("state") != "ready":
        raise ShareError(f"the box cannot take tunnel shares: "
                         f"{ssh.get('note') or 'the gateway did not say why'}")
    skew = float(info.get("now") or time.time()) - time.time()
    if abs(skew) > SKEW_WARNING:
        warnings.append(f"the box's clock is {abs(skew):.0f}s {'ahead of' if skew > 0 else 'behind'} "
                        f"this machine's; expiry follows the box's clock")

    now = time.time()
    token = new_token()
    record: dict[str, Any] = {
        "id": new_share_id({record_id(r) for r in records(dep)}), "name": name,
        "kind": "public" if public else "tunnel", "status": CREATING, "created_at": now,
        "expires_at": None if ttl is None else now + ttl, "cline": with_cline,
        "limits": dict(limits or {}),
    }
    _put(dep.instance_id, record, gate_note=note)
    try:
        private = pubkey = ""
        if public is None:
            private, pubkey = new_keypair()
            record["key_fp"] = tunnel.fingerprint(gate_mod.key_blob(pubkey))
        # From here the box itself keeps this share out once it ends: the
        # gateway holds the token's digest and writes the share sshd's key file.
        gate.call_ok({"op": "add", "share": {
            "id": record["id"], "name": name, "token_sha256": token_digest(token),
            "created_at": now, "expires_at": record["expires_at"], "pubkey": pubkey,
            "public": public is not None, "limits": record["limits"]}})
        if public is None:
            assert ssh_at is not None
            shared = json.loads(json.dumps(block))
            shared["options"]["apiKey"] = token      # never the owner's serving key
            host_field = tunnel.host_field(ssh_at[0], int(ssh_at[1]))
            script = build_script(
                instance_id=dep.instance_id, share_id=record["id"],
                label=dep.gpu_label or dep.recipe, ssh_host=ssh_at[0], ssh_port=int(ssh_at[1]),
                ssh_user=str(ssh.get("user") or "root"),
                remote_port=int(note["port"]), local_port=local_port or dep.port,
                private_key=private, known_hosts=[f"{host_field} {ssh['host_key']}"],
                block=shared, model_id=model_id,
                with_cline=with_cline, expires=iso(record["expires_at"]) or "never")
        else:
            script = public_script(
                instance_id=dep.instance_id, share_id=record["id"],
                label=dep.gpu_label or dep.recipe,
                url=f"https://{public[0]}:{int(public[1])}/v1", token=token, model_id=model_id,
                cert=note["tls_cert"], expires=iso(record["expires_at"]) or "never")
        record["status"] = ACTIVE
        _put(dep.instance_id, record)
    except BaseException:
        _undo(gate, dep, record)
        raise
    audit("created", dep.instance_id, id=record["id"], name=name, kind=record["kind"],
          expires_at=iso(record["expires_at"]), cline=with_cline, limits=record["limits"])
    return Created(record=record, script=script, token=token,
                   host_key=str(ssh.get("host_key") or ""), warnings=warnings)


# ---------------------------------------------------------------------- revoke


@dataclass
class Outcome:
    id: str
    name: str
    complete: bool
    detail: str
    steps: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "complete": self.complete,
                "detail": self.detail, "steps": self.steps}


@dataclass
class Revocation:
    outcomes: list[Outcome]
    ssh_sessions_ended: int = 0

    @property
    def complete(self) -> bool:
        return all(o.complete for o in self.outcomes)


def _detach_legacy(client: Any, dep: Deployment, legacy: list[dict[str, Any]]) -> tuple[dict, dict]:
    """Shares from before the gateway hold a key in Vast's list for the instance.

    Returns ({record id: key blob}, {record id: what Vast's list says now}).
    Vast rewrites the box's authorized_keys from that list, so a key that is
    only removed on the box comes back.
    """
    blobs: dict[str, str] = {}
    said: dict[str, str] = {}
    if not legacy:
        return blobs, said
    try:
        listed = client.instance_ssh_keys(dep.instance_id)
    except VastError as exc:
        return blobs, {record_id(r): f"unconfirmed: {str(exc)[:200]}" for r in legacy}
    for record in legacy:
        rid = record_id(record)
        for key in listed:
            if key.get("id") == record.get("key_id"):
                found = tunnel._KEY_RE.search(str(key.get("public_key") or ""))
                blobs[rid] = found.group(2) if found else ""
                try:
                    client.detach_ssh_key(dep.instance_id, key["id"])
                except VastError as exc:
                    said[rid] = f"still attached: {str(exc)[:200]}"
    try:
        after = {key.get("id") for key in client.instance_ssh_keys(dep.instance_id)}
    except VastError as exc:
        return blobs, {record_id(r): f"unconfirmed: {str(exc)[:200]}" for r in legacy}
    for record in legacy:
        rid = record_id(record)
        if record.get("key_id") in after:
            said.setdefault(rid, "still attached: Vast kept the key")
        else:
            said[rid] = "detached"
    return blobs, said


def revoke(
    client: Any,
    dep: Deployment,
    open_gate: Callable[[], GateClient],
    targets: list[dict[str, Any]],
    *,
    everything: bool = False,
) -> Revocation:
    """Take access back, and say for each share whether all of it is gone.

    A share's access is its token and its SSH key, and both are held by the
    gateway on the box: revoking is one request there, which also cuts what
    the share has open. It counts as done only when the box has answered that
    the token is revoked and the key is out of the share sshd's key file.
    Anything short of that is recorded as `revoking`, and running this again
    picks up where it stopped.

    `everything` also ends shares the box knows and this machine does not.
    """
    if not targets and not everything:
        return Revocation([])
    if client.get_instance(dep.instance_id) is None:
        # No instance, no gateway, no sshd: nothing is left to hold access.
        outcomes = []
        for record in targets:
            _put(dep.instance_id, dict(
                record, status=LEGACY_KEY_ONLY if is_legacy(record) else REVOKED,
                revoked_at=time.time()))
            outcomes.append(Outcome(record_id(record), record.get("name") or "", True,
                                    "the instance no longer exists", {"instance": "gone"}))
        return Revocation(outcomes)

    targets = list(targets)
    legacy = [r for r in targets if is_legacy(r)]
    blobs, vast_said = _detach_legacy(client, dep, legacy)

    box: dict[str, Any] | None = None
    box_error = ""
    request: dict[str, Any] = {"op": "revoke", "ids": [r["id"] for r in targets if not is_legacy(r)],
                               "blobs": [blob for blob in blobs.values() if blob]}
    if everything:
        request["all"] = True
    try:
        results = open_gate().call(request)
        box = results[-1] if results else None
        if box is not None and "shares" not in box:
            box_error, box = str(box.get("error") or "the gateway refused")[:200], None
    except (ShareError, tunnel.TunnelError) as exc:
        box_error = str(exc)[:300]
    fresh = state.find(dep.instance_id, include_destroyed=True) or dep
    known = {record_id(r) for r in targets} | {record_id(r) for r in records(fresh)}
    for sid, row in ((box or {}).get("shares") or {}).items():
        # The box had a live share this machine had lost track of.
        if sid not in known and row.get("was") == "active":
            targets.append({"id": sid, "name": row.get("name") or "", "kind": "tunnel",
                            "status": REVOKING, "untracked": True})

    outcomes = []
    for record in targets:
        rid = record_id(record)
        steps: dict[str, str] = {}
        if is_legacy(record):
            steps["vast"] = vast_said.get(rid, "no key")
            if box is None:
                steps["box"] = f"not reached: {box_error}"
            elif not blobs.get(rid):
                steps["box"] = "not checked: the key was already gone from Vast's list"
            elif blobs[rid] in (box.get("blobs_present") or []):
                steps["box"] = f"key still in authorized_keys ({box.get('error') or 'reason unknown'})"
            else:
                steps["box"] = "key removed"
            key_ok = (steps["vast"] in ("detached", "no key")
                      and steps["box"].startswith(("key removed", "not checked")))
            if key_ok:
                _put(dep.instance_id, dict(record, status=LEGACY_KEY_ONLY, revoked_at=time.time()))
            # The command that was handed out holds the owner's serving key,
            # and that key still opens the instance's published port.
            exposed = not tunnel.loopback(dep)
            steps["serving key"] = "still valid" if exposed else "not reachable"
            detail = "SSH key removed. " if key_ok else (
                f"SSH key NOT confirmed removed (vast: {steps['vast']}; box: {steps['box']}). ")
            if exposed:
                detail += ("The serving key in that command cannot be withdrawn: it opens the "
                           "instance's public port until the instance is destroyed "
                           f"(`gpuctl down {dep.instance_id}`).")
            outcome = Outcome(rid, "", key_ok and not exposed, detail.strip(), steps)
        else:
            row = ((box or {}).get("shares") or {}).get(rid) or {}
            done = box is not None and row.get("status") in ("revoked", "unknown") \
                and row.get("key") == "absent"
            if box is None:
                steps["box"] = f"not reached: {box_error}"
            elif row.get("key") == "present":
                steps["box"] = ("token revoked, key still in the share key file "
                                f"({box.get('error') or 'reason unknown'})")
            elif done:
                steps["box"] = "token revoked" if row["status"] == "revoked" else "not on the box"
                steps["box"] += ", key removed"
                if row.get("sessions_closed"):
                    steps["box"] += f", {row['sessions_closed']} request(s) cut"
                if box.get("table") == "reset":
                    steps["box"] += ", unreadable share table replaced (every share on it has stopped)"
            else:
                steps["box"] = "no answer for this share"
            changed = {k: v for k, v in record.items() if k != "pending"}
            changed["status"] = REVOKED if done else REVOKING
            if done:
                changed["revoked_at"] = time.time()
            else:
                changed["pending"] = ["box"]
            _put(dep.instance_id, changed)
            detail = "revoked" if done else f"NOT revoked: box: {steps['box']}"
            outcome = Outcome(rid, record.get("name") or "", done, detail, steps)
        audit("revoked" if outcome.complete else "revoke_incomplete", dep.instance_id,
              id=outcome.id, name=outcome.name, steps=steps)
        outcomes.append(outcome)
    return Revocation(outcomes, len((box or {}).get("killed") or []))


# -------------------------------------------------- list, status, expire, end


def listing(dep: Deployment, box_rows: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Every share of a deployment, with nothing in it that grants access.

    The box's view wins where it has one: it is what actually decides.
    """
    by_id = {row.get("id"): row for row in box_rows or []}
    rows = []
    for record in records(dep):
        rid, current = record_id(record), status_of(record)
        seen = by_id.pop(rid, None) or {}
        if seen and current == ACTIVE and seen.get("status") in (EXPIRED, REVOKED):
            current = seen["status"]
        rows.append({
            "id": rid, "name": record.get("name") or "",
            "kind": "legacy" if is_legacy(record) else record.get("kind") or "tunnel",
            "created_at": iso(record.get("created_at")), "expires_at": iso(record.get("expires_at")),
            "status": current, "last_used": iso(seen.get("last_used")),
            "requests": seen.get("requests"), "in_flight": seen.get("in_flight"),
            "cline": bool(record.get("cline")), "limits": record.get("limits") or {},
        })
    for rid, seen in by_id.items():
        # On the box but not in this machine's records: still shown, still revocable.
        rows.append({"id": rid, "name": seen.get("name") or "",
                     "kind": "public" if seen.get("public") else "tunnel",
                     "created_at": iso(seen.get("created_at")), "expires_at": iso(seen.get("expires_at")),
                     "status": seen.get("status"), "last_used": iso(seen.get("last_used")),
                     "requests": seen.get("requests"), "in_flight": seen.get("in_flight"),
                     "cline": False, "limits": seen.get("limits") or {}, "untracked": True})
    return rows


def diagnose(dep: Deployment, box: dict[str, Any] | None, why: str = "",
             share_port_published: bool | None = None) -> dict[str, Any]:
    """What `gpuctl share --status` reports. Built from reads only; holds no credential.

    `box` is the gateway's own `status` answer, or None with `why` it is missing.
    """
    mine = records(dep)
    modern = [r for r in mine if not is_legacy(r)]
    by_status: dict[str, int] = {}
    for record in modern:
        by_status[status_of(record)] = by_status.get(status_of(record), 0) + 1
    legacy = [r for r in mine if is_legacy(r)]
    report: dict[str, Any] = {
        "instance_id": dep.instance_id,
        "gateway": {"reachable": box is not None, "detail": why},
        "records": {"active": by_status.get(ACTIVE, 0), "expired": by_status.get(EXPIRED, 0),
                    "revoked": by_status.get(REVOKED, 0),
                    "pending_revocations": sorted(record_id(r) for r in modern
                                                  if status_of(r) in (REVOKING, CREATING))},
        "legacy": {"rental_publishes_model_port": not tunnel.loopback(dep),
                   "shares_with_owner_key": sum(1 for r in legacy if status_of(r) == LEGACY),
                   "shares_key_removed": sum(1 for r in legacy if status_of(r) == LEGACY_KEY_ONLY)},
        "compatibility": {
            "model_bound_to_loopback": tunnel.loopback(dep),
            "share_port_requested": bool(dep.notes.get(SHARE_PORT)),
            "share_port_published": share_port_published,
            "public_port_requested": bool(dep.notes.get("public_port")),
            "local_gateway_version": gate_mod.VERSION, "local_gateway_source": gate_mod.SOURCE,
        },
    }
    problems: list[str] = []
    if box is not None:
        daemon = box.get("daemon") or {}
        report["gateway"].update({
            "installed": True, "running": bool(daemon.get("running")),
            "version": box.get("version"), "source": box.get("source"),
            "daemon_runs_installed_copy": bool(daemon.get("current")),
            "matches_this_gpuctl": box.get("source") == gate_mod.SOURCE,
            "started_at": iso(daemon.get("started_at")), "share_table": box.get("table"),
            "share_sshd_running": bool((box.get("sshd") or {}).get("running")),
            "share_sshd_needed": bool((box.get("sshd") or {}).get("wanted")),
            "ssh_connections": (box.get("sshd") or {}).get("connections"),
            "requests_in_flight": box.get("in_flight"),
            "clock_skew_seconds": round(float(box.get("now") or time.time()) - time.time(), 1),
            "public_endpoint": bool(box.get("tls_port")),
        })
        report["box"] = dict(box.get("shares") or {})
        ids = box.get("ids") or {}
        local = {r["id"]: status_of(r) for r in modern}
        untracked = sorted(sid for sid, state_ in ids.items() if sid not in local and state_ == "active")
        missing = sorted(sid for sid, state_ in local.items() if state_ == ACTIVE and sid not in ids)
        disagree = sorted(sid for sid, state_ in local.items()
                          if state_ == ACTIVE and ids.get(sid) in ("revoked", "expired"))
        report["sync"] = {"in_sync": not (untracked or missing or disagree),
                          "on_box_only": untracked, "here_only": missing,
                          "ended_on_box_only": disagree, "stray_keys": box.get("stray_keys") or []}
        if not daemon.get("running") and (box.get("shares") or {}).get("active"):
            problems.append("the gateway is installed but not running: every share is refused "
                            "until a `share` command or a container restart starts it")
        if box.get("table") != "ok":
            problems.append("the share table on the box is unreadable: nobody is let in. "
                            "`--revoke-all` resets it")
        if daemon.get("running") and report["gateway"]["share_sshd_needed"] \
                and not report["gateway"]["share_sshd_running"]:
            problems.append("tunnel shares are live but the share sshd is not running, so they "
                            "cannot connect. The gateway starts it again within a second when it "
                            "can; /opt/gpuctl/sshd.log on the box says why it could not")
        if untracked:
            problems.append(f"the box has live shares this machine does not know: "
                            f"{', '.join(untracked)}. `--revoke-all` ends them")
        if missing:
            problems.append(f"this machine lists shares the box does not have: {', '.join(missing)}. "
                            f"They cannot be used; `--revoke` clears the record")
        if box.get("stray_keys"):
            problems.append(f"keys of ended shares are still in the share key file: "
                            f"{', '.join(box['stray_keys'])}. `--revoke` them again")
        if box.get("source") != gate_mod.SOURCE:
            problems.append("the gateway on the box is a different build from this gpuctl; the "
                            "next command that changes a share installs this one")
        if abs(report["gateway"]["clock_skew_seconds"]) > SKEW_WARNING:
            problems.append("the box's clock differs from this machine's; expiry follows the box")
    else:
        report["gateway"]["installed"] = False if why == NOT_INSTALLED else None
        report["sync"] = {"in_sync": None}
        if why != NOT_INSTALLED and by_status.get(ACTIVE):
            problems.append(f"the box could not be asked ({why}): what it honours is unknown")
    if report["records"]["pending_revocations"]:
        problems.append("revocations are pending: run `--revoke` again for "
                        + ", ".join(report["records"]["pending_revocations"]))
    if not tunnel.loopback(dep):
        problems.append("this rental publishes the model server over plain HTTP; only a new "
                        "rental closes that port")
    elif not dep.notes.get(SHARE_PORT):
        problems.append("this rental has no port for share connections; tunnel shares need a new rental")
    elif share_port_published is False:
        problems.append("the share port was requested but Vast does not list a mapping for it")
    if report["legacy"]["shares_with_owner_key"]:
        problems.append("shares from before the gateway still hold your serving key; "
                        "`--revoke` removes their SSH key")
    report["problems"] = problems
    return report


def sweep(dep: Deployment) -> int:
    """Mark shares whose time ran out. Returns how many.

    Nothing has to be done on the box: it stopped honouring them at the
    deadline and took their keys out by itself. This is this machine's record.
    """
    cleared = 0
    for record in records(dep):
        if is_legacy(record) or (record.get("status") or ACTIVE) != ACTIVE or status_of(record) != EXPIRED:
            continue
        _put(dep.instance_id, dict(record, status=EXPIRED))
        audit("expired", dep.instance_id, id=record["id"], name=record.get("name") or "")
        cleared += 1
    return cleared


def close_all(dep: Deployment, reason: str) -> int:
    """The instance is gone: mark what it took with it. Changes `dep` in place."""
    ended = 0
    rows = []
    for record in records(dep):
        if status_of(record) not in (*OVER, LEGACY_KEY_ONLY):
            record = dict(record, status=DESTROYED if not is_legacy(record) else LEGACY_KEY_ONLY,
                          ended_at=time.time())
            record.pop("pending", None)
            audit("destroyed", dep.instance_id, id=record_id(record), name=record.get("name") or "",
                  reason=reason)
            ended += 1
        rows.append(record)
    if rows:
        dep.notes[NOTE] = rows
    dep.notes.pop(GATE, None)
    return ended


# -------------------------------------------------------------------- delivery


def write_private(path: Path, text: str) -> None:
    """Write a credential file: 0600 from the first byte, complete or absent.

    An existing file is never replaced. It may hold another share's
    credentials, and overwriting it would hide that they are still live.
    """
    path = Path(path).expanduser()
    if path.exists() or path.is_symlink():
        raise ShareError(f"{path} already exists; choose another path or remove it first")
    if not path.parent.is_dir():
        raise ShareError(f"{path.parent} is not a directory")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            data = memoryview(text.encode("utf-8"))
            while data:
                data = data[os.write(fd, data):]
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)          # fails, atomically, if the name was taken meanwhile
        except FileExistsError:
            raise ShareError(f"{path} already exists; choose another path or remove it first") from None
        except OSError:
            os.replace(tmp, path)       # a filesystem without hard links
    except OSError as exc:
        raise ShareError(f"could not write {path}: {exc.strerror or type(exc).__name__}") from None
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def check_host(host: str) -> str:
    """An ssh destination, never an option: it is passed to ssh as an argument."""
    if not host or host.startswith("-") or not _HOST_RE.match(host):
        raise ShareError(f"{host!r} is not an ssh host: use a name from your ssh config, "
                         f"or user@host")
    return host


def install_to(host: str, script: str) -> tuple[int, str]:
    """Run the script on `host` over this user's own ssh. Returns (status, its output).

    The script goes down ssh's stdin: it is never an argument, never a file
    here, and never in a shell history on either side. ssh checks that host
    with the user's own known_hosts, as for any other connection they make.
    """
    if not shutil.which("ssh"):
        raise ShareError("--to needs `ssh` on PATH")
    try:
        done = subprocess.run(["ssh", "-o", "ConnectTimeout=20", "--", check_host(host), "bash -s"],
                              input=script.encode("utf-8"), capture_output=True, timeout=INSTALL_TIMEOUT)
    except subprocess.TimeoutExpired:
        return 255, "ssh timed out"
    except OSError as exc:
        return 255, exc.strerror or type(exc).__name__
    return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")


# The control script installed on the other machine. Every ssh call reads
# stdin from /dev/null: the installer may itself be arriving on stdin.
_CONTROL = r"""#!/usr/bin/env bash
# Written by `gpuctl share`.  up: open the tunnel.  down: close it and clean up.
set -eu
DIR="$(cd "$(dirname "$0")" && pwd)"
. "$DIR/env"
# The control socket is named relative to here: a Unix socket path is limited
# to about a hundred characters, which a long home directory would exceed.
cd "$DIR"
URL="http://127.0.0.1:$LOCAL_PORT/v1"
case "${1:-up}" in
up)
  if ! ssh -o ControlPath=ctl -O check gpuctl-share >/dev/null 2>&1 </dev/null; then
    if ! ssh -f -N -i "$DIR/key" -o IdentitiesOnly=yes -o BatchMode=yes \
        -o ConnectTimeout=20 -o StrictHostKeyChecking=yes \
        -o UserKnownHostsFile="$DIR/known_hosts" -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
        -o ControlMaster=yes -o ControlPath=ctl \
        -L "127.0.0.1:$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" \
        -p "$SSH_PORT" "$SSH_USER@$SSH_HOST" 2>"$DIR/ssh.err" </dev/null; then
      cat "$DIR/ssh.err" >&2
      if grep -qi "host key" "$DIR/ssh.err"; then
        echo "gpuctl share: the box's SSH host key is not the one this share was made" \
             "for. Not connecting. Ask the owner for a new share." >&2
      elif grep -qi "permission denied" "$DIR/ssh.err"; then
        echo "gpuctl share: the key was refused: this share has expired ($EXPIRES) or" \
             "been revoked. Ask the owner for a new one." >&2
      elif grep -qi "connection refused" "$DIR/ssh.err"; then
        echo "gpuctl share: nothing on the instance is accepting shares. This share has" \
             "ended, or the instance was restarted or destroyed. Ask the owner." >&2
      else
        echo "gpuctl share: could not open the tunnel. If port $LOCAL_PORT is taken," \
             "run the command again with GPUCTL_LOCAL_PORT set to a free port." >&2
      fi
      exit 1
    fi
  fi
  echo "tunnel up: $URL -> Vast instance $ID ($MODEL), share $SHARE, expires $EXPIRES"
  if [ -f "$DIR/cline.py" ]; then
    python3 "$DIR/cline.py" unlink "$ID" >/dev/null </dev/null
    python3 "$DIR/cline.py" link "$ID" --opencode "$DIR/provider.json" </dev/null
  fi
  ;;
down)
  ssh -o ControlPath=ctl -O exit gpuctl-share >/dev/null 2>&1 </dev/null || true
  if [ -f "$DIR/cline.py" ]; then
    python3 "$DIR/cline.py" unlink "$ID" </dev/null \
      || echo "gpuctl share: could not restore Cline; its settings were left as they are" >&2
  fi
  cd /
  rm -rf "$DIR"
  echo "closed the tunnel to Vast instance $ID and removed $DIR"
  ;;
*)
  echo "usage: $0 [up|down]" >&2
  exit 2
  ;;
esac
"""

_HEADER = r"""#!/usr/bin/env bash
# gpuctl share @SHARE@: Vast instance @ID@ (@LABEL@), model @MODEL@.
#
# THIS CONTAINS CREDENTIALS: an SSH key that can do one thing, forward one
# port of that instance, and a token for the model that belongs to this share
# alone. Whoever has it can use the GPU until it expires (@EXPIRES@) or the
# owner runs `gpuctl share @ID@ --revoke @SHARE@`. Delete this text once it
# has run.
#
# Run it on the machine that should use the GPU. It opens an SSH tunnel at
# http://127.0.0.1:@LOCAL_PORT@/v1@CLINE_NOTE@.
#   GPUCTL_LOCAL_PORT=8001 ...            use another local port
#   ~/.gpuctl-share/@ID@/share up     reopen the tunnel after it drops
#   ~/.gpuctl-share/@ID@/share down   close it@CLINE_DOWN@ and remove the files
set -eu
umask 077
for tool in @TOOLS@; do
  command -v "$tool" >/dev/null || { echo "gpuctl share: no $tool on PATH" >&2; exit 1; }
done
PORT="${GPUCTL_LOCAL_PORT:-@LOCAL_PORT@}"
case "$PORT" in
  ''|*[!0-9]*) echo "gpuctl share: GPUCTL_LOCAL_PORT must be a port number" >&2; exit 1 ;;
esac
DIR="$HOME/.gpuctl-share/@ID@"
# Running the command a second time starts clean, whatever port it used before.
if [ -x "$DIR/share" ]; then "$DIR/share" down >/dev/null 2>&1 </dev/null || true; fi
mkdir -p "$DIR"
chmod 700 "$DIR"
cat > "$DIR/key" <<'GPUCTL_KEY'
@PRIVATE_KEY@
GPUCTL_KEY
chmod 600 "$DIR/key"
cat > "$DIR/known_hosts" <<'GPUCTL_HOSTS'
@KNOWN_HOSTS@
GPUCTL_HOSTS
cat > "$DIR/env" <<'GPUCTL_ENV'
ID=@ID@
SHARE=@SHARE@
EXPIRES=@EXPIRES@
SSH_HOST=@SSH_HOST@
SSH_PORT=@SSH_PORT@
SSH_USER=@SSH_USER@
REMOTE_PORT=@REMOTE_PORT@
MODEL=@MODEL_QUOTED@
API_KEY=@API_KEY_QUOTED@
GPUCTL_ENV
printf 'LOCAL_PORT=%s\n' "$PORT" >> "$DIR/env"
cat > "$DIR/share" <<'GPUCTL_CONTROL'
@CONTROL@GPUCTL_CONTROL
chmod 700 "$DIR/share"
"""

_CLINE = r"""cat > "$DIR/cline.py" <<'GPUCTL_CLINE_PY'
@CLINE_SOURCE@
GPUCTL_CLINE_PY
python3 - "$DIR/provider.json" "$PORT" <<'GPUCTL_PROVIDER'
import base64, json, sys
block = json.loads(base64.b64decode("@BLOCK_B64@"))
block["options"]["baseURL"] = "http://127.0.0.1:%s/v1" % sys.argv[2]
with open(sys.argv[1], "w", encoding="utf-8") as out:
    json.dump({"provider": {"vast-@ID@": block}}, out)
GPUCTL_PROVIDER
"""

# A first run that fails leaves nothing behind: no key, no token, no Cline link.
_FOOTER = r"""if ! "$DIR/share" up </dev/null; then
  "$DIR/share" down >/dev/null 2>&1 </dev/null || rm -rf "$DIR"
  exit 1
fi
echo "OpenAI-compatible clients: base URL http://127.0.0.1:$PORT/v1, model @MODEL@,"
echo "API key in $DIR/env (API_KEY). Close it with: $DIR/share down"
"""

_PUBLIC = r"""#!/usr/bin/env bash
# gpuctl share @SHARE@: Vast instance @ID@ (@LABEL@), model @MODEL@, public endpoint.
#
# THIS CONTAINS A CREDENTIAL: a token for the model that belongs to this share
# alone. Whoever has it can use the GPU until it expires (@EXPIRES@) or the
# owner runs `gpuctl share @ID@ --revoke @SHARE@`. Delete this text once it
# has run.
#
# Run it on the machine that should use the GPU. It writes the endpoint, the
# token and the endpoint's certificate to ~/.gpuctl-share/@ID@/. The
# certificate is self-signed: clients must be told to trust that file, and
# should trust nothing else for this address.
#   ~/.gpuctl-share/@ID@/share down   remove the files
set -eu
umask 077
DIR="$HOME/.gpuctl-share/@ID@"
if [ -x "$DIR/share" ]; then "$DIR/share" down >/dev/null 2>&1 </dev/null || true; fi
mkdir -p "$DIR"
chmod 700 "$DIR"
cat > "$DIR/ca.pem" <<'GPUCTL_CA'
@CERT@
GPUCTL_CA
cat > "$DIR/env" <<'GPUCTL_ENV'
ID=@ID@
SHARE=@SHARE@
EXPIRES=@EXPIRES@
BASE_URL=@URL_QUOTED@
MODEL=@MODEL_QUOTED@
API_KEY=@API_KEY_QUOTED@
GPUCTL_ENV
printf 'CA_CERT=%q\n' "$DIR/ca.pem" >> "$DIR/env"
cat > "$DIR/share" <<'GPUCTL_CONTROL'
#!/usr/bin/env bash
# Written by `gpuctl share`.  up: show the endpoint.  down: remove the files.
set -eu
DIR="$(cd "$(dirname "$0")" && pwd)"
. "$DIR/env"
case "${1:-up}" in
up)
  echo "endpoint: $BASE_URL (model $MODEL), share $SHARE, expires $EXPIRES"
  ;;
down)
  cd /
  rm -rf "$DIR"
  echo "removed $DIR"
  ;;
*)
  echo "usage: $0 [up|down]" >&2
  exit 2
  ;;
esac
GPUCTL_CONTROL
chmod 700 "$DIR/share"
"$DIR/share" up </dev/null
echo "API key in $DIR/env (API_KEY), certificate in $DIR/ca.pem. For example:"
echo "  . $DIR/env; curl --cacert \"\$CA_CERT\" -H \"Authorization: Bearer \$API_KEY\" \"\$BASE_URL/models\""
echo "Node clients read the certificate from NODE_EXTRA_CA_CERTS, Python ones from SSL_CERT_FILE."
"""

_DELIMITERS = ("GPUCTL_KEY", "GPUCTL_HOSTS", "GPUCTL_ENV", "GPUCTL_CONTROL",
               "GPUCTL_CLINE_PY", "GPUCTL_PROVIDER", "GPUCTL_CA")


def _comment_safe(text: str) -> str:
    """One printable line, for values that land in a `#` comment or an echo."""
    return "".join(ch if ch.isalnum() or ch in " ._-/:()+," else "_" for ch in text)


def _fill(template: str, values: dict[str, str]) -> str:
    # A value that contained a heredoc delimiter on its own line would end the
    # heredoc early and run the rest of the value as shell.
    for name, value in values.items():
        if name == "@CONTROL@":
            continue
        if any(line.strip() in _DELIMITERS for line in value.splitlines()):
            raise ShareError(f"{name.strip('@').lower()} contains a reserved marker")
    # One pass, so a value is never searched for placeholders itself.
    parts, rest = [], template
    while True:
        hits = [(rest.find(name), name) for name in values if name in rest]
        if not hits:
            parts.append(rest)
            break
        at, name = min(hits)
        parts += [rest[:at], values[name]]
        rest = rest[at + len(name):]
    return "".join(parts)


def build_script(
    *,
    instance_id: int,
    share_id: str,
    label: str,
    ssh_host: str,
    ssh_port: int,
    ssh_user: str = "root",
    remote_port: int,
    local_port: int,
    private_key: str,
    known_hosts: list[str],
    block: dict[str, Any],
    model_id: str,
    with_cline: bool,
    expires: str = "never",
) -> str:
    """The bash script the other machine runs. `block` is the OpenCode provider."""
    if not ssh_host or any(ch.isspace() or ch in "'\"\\$`;&|<>" for ch in ssh_host):
        raise ShareError(f"unexpected ssh host {ssh_host!r}")
    if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", ssh_user):
        raise ShareError(f"unexpected ssh user {ssh_user!r}")
    if not known_hosts or not all(tunnel._KEY_RE.search(line) for line in known_hosts):
        # The other machine checks the box's host key strictly or not at all.
        raise ShareError("no host key to give the other machine")
    values = {
        "@ID@": str(int(instance_id)),
        "@SHARE@": _comment_safe(share_id),
        "@EXPIRES@": _comment_safe(expires),
        "@LABEL@": _comment_safe(label),
        "@MODEL@": _comment_safe(model_id),
        "@LOCAL_PORT@": str(int(local_port)),
        "@REMOTE_PORT@": str(int(remote_port)),
        "@SSH_HOST@": ssh_host,
        "@SSH_PORT@": str(int(ssh_port)),
        "@SSH_USER@": ssh_user,
        "@MODEL_QUOTED@": shlex.quote(model_id),
        "@API_KEY_QUOTED@": shlex.quote(block["options"]["apiKey"]),
        "@PRIVATE_KEY@": private_key.strip("\n"),
        "@KNOWN_HOSTS@": "\n".join(known_hosts),
        "@CONTROL@": _CONTROL,
        "@TOOLS@": "ssh python3" if with_cline else "ssh",
        "@CLINE_NOTE@": " and points Cline Plan and Act at it" if with_cline else "",
        "@CLINE_DOWN@": ", restore Cline" if with_cline else "",
    }
    template = _HEADER + (_CLINE if with_cline else "") + _FOOTER
    if with_cline:
        values["@CLINE_SOURCE@"] = Path(cline_mod.__file__).read_text(encoding="utf-8").rstrip("\n")
        values["@BLOCK_B64@"] = base64.b64encode(json.dumps(block).encode()).decode()
    return _fill(template, values)


def public_script(*, instance_id: int, share_id: str, label: str, url: str, token: str,
                  model_id: str, cert: str, expires: str = "never") -> str:
    """The script for a share reached over TLS: an endpoint, a token, a certificate."""
    return _fill(_PUBLIC, {
        "@ID@": str(int(instance_id)),
        "@SHARE@": _comment_safe(share_id),
        "@EXPIRES@": _comment_safe(expires),
        "@LABEL@": _comment_safe(label),
        "@MODEL@": _comment_safe(model_id),
        "@URL_QUOTED@": shlex.quote(url),
        "@MODEL_QUOTED@": shlex.quote(model_id),
        "@API_KEY_QUOTED@": shlex.quote(token),
        "@CERT@": cert.strip("\n"),
    })


def one_liner(script: str) -> str:
    """The script as a single command line, safe to paste into any POSIX shell."""
    blob = base64.b64encode(gzip.compress(script.encode("utf-8"), mtime=0)).decode("ascii")
    return f"echo {blob} | base64 --decode | gunzip | bash"
