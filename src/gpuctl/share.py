"""Hand a serving deployment to another machine as one pasteable command.

`gpuctl share` mints a fresh SSH key, attaches it to the instance with options
that allow nothing but forwarding the model port, and prints a command that
carries the key, the box's host key and the serving key. Run on another
machine, it opens that machine's own tunnel to `http://127.0.0.1:<port>/v1`
and, with `--cline`, mirrors the provider into Cline there using the same code
as `gpuctl-cline`.

Nothing of this machine's leaves it: the key in the command is new, is known
to one instance only, and stops working when that instance is destroyed or
`gpuctl share --revoke` detaches it.
"""
from __future__ import annotations

import base64
import gzip
import json
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import cline as cline_mod

NOTE = "shares"
KEYSCAN_TIMEOUT = 15


class ShareError(RuntimeError):
    """The command could not be built."""


def key_options(remote_port: int) -> str:
    """authorized_keys options: forward the model port, and nothing else.

    `restrict` alone still lets the key run commands, so a forced command that
    does nothing is part of it. Checked against a live box: the tunnel works,
    a remote command, a shell and a forward to any other port are refused.
    """
    return (f'restrict,port-forwarding,permitopen="localhost:{remote_port}",'
            f'command="/bin/false"')


def authorized_key(public_key: str, remote_port: int) -> str:
    return f"{key_options(remote_port)} {public_key}"


def new_keypair() -> tuple[str, str]:
    """A fresh ed25519 pair: (private key text, `type blob` without a comment)."""
    if not shutil.which("ssh-keygen"):
        raise ShareError("no `ssh-keygen` on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "key"
        try:
            subprocess.run(
                ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", str(path)],
                stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ShareError(f"ssh-keygen failed: {exc}") from None
        private = path.read_text(encoding="utf-8")
        parts = path.with_name("key.pub").read_text(encoding="utf-8").split()
    return private, f"{parts[0]} {parts[1]}"


def host_keys(known_hosts: Path, host: str, port: int) -> list[str]:
    """The box's host key as known_hosts lines, so the other machine can check it.

    The file our own tunnel pinned is preferred: it is the key this machine has
    actually been talking to. Without one, ask the box now. An empty list means
    the other machine trusts the key on first use instead.
    """
    try:
        lines = known_hosts.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    lines = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    if lines or not shutil.which("ssh-keyscan"):
        return lines
    try:
        done = subprocess.run(
            ["ssh-keyscan", "-T", "10", "-p", str(port), host],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=KEYSCAN_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in done.stdout.splitlines()
            if line.strip() and not line.startswith("#")]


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
    tries=0
    until ssh -f -N -i "$DIR/key" -o IdentitiesOnly=yes -o BatchMode=yes \
        -o ConnectTimeout=20 -o StrictHostKeyChecking="$HOST_KEY_CHECK" \
        -o UserKnownHostsFile="$DIR/known_hosts" -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
        -o ControlMaster=yes -o ControlPath=ctl \
        -L "127.0.0.1:$LOCAL_PORT:localhost:$REMOTE_PORT" \
        -p "$SSH_PORT" "root@$SSH_HOST" 2>"$DIR/ssh.err" </dev/null; do
      tries=$((tries + 1))
      # Vast takes a few seconds to install a freshly attached key.
      if [ "$tries" -ge 12 ] || ! grep -qi "permission denied" "$DIR/ssh.err"; then
        cat "$DIR/ssh.err" >&2
        echo "gpuctl share: could not open the tunnel. If port $LOCAL_PORT is taken," \
             "run the command again with GPUCTL_LOCAL_PORT set to a free port." >&2
        exit 1
      fi
      sleep 5
    done
  fi
  echo "tunnel up: $URL -> Vast instance $ID ($MODEL)"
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
# gpuctl share: Vast instance @ID@ (@LABEL@), model @MODEL@.
#
# THIS CONTAINS CREDENTIALS: an SSH key that can do one thing, forward the
# model port of that instance, and the serving key for the model. Whoever has
# it can use the GPU until the instance is destroyed or its owner runs
# `gpuctl share @ID@ --revoke`.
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
SSH_HOST=@SSH_HOST@
SSH_PORT=@SSH_PORT@
REMOTE_PORT=@REMOTE_PORT@
HOST_KEY_CHECK=@HOST_KEY_CHECK@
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

_FOOTER = r""""$DIR/share" up </dev/null
echo "OpenAI-compatible clients: base URL http://127.0.0.1:$PORT/v1, model @MODEL@,"
echo "API key in $DIR/env (API_KEY). Close it with: $DIR/share down"
"""

_DELIMITERS = ("GPUCTL_KEY", "GPUCTL_HOSTS", "GPUCTL_ENV", "GPUCTL_CONTROL",
               "GPUCTL_CLINE_PY", "GPUCTL_PROVIDER")


def _comment_safe(text: str) -> str:
    """One printable line, for values that land in a `#` comment or an echo."""
    return "".join(ch if ch.isalnum() or ch in " ._-/:()+," else "_" for ch in text)


def build_script(
    *,
    instance_id: int,
    label: str,
    ssh_host: str,
    ssh_port: int,
    remote_port: int,
    local_port: int,
    private_key: str,
    known_hosts: list[str],
    block: dict[str, Any],
    model_id: str,
    with_cline: bool,
) -> str:
    """The bash script the other machine runs. `block` is the OpenCode provider."""
    if not ssh_host or any(ch.isspace() or ch in "'\"\\$`;&|<>" for ch in ssh_host):
        raise ShareError(f"unexpected ssh host {ssh_host!r}")
    values = {
        "@ID@": str(int(instance_id)),
        "@LABEL@": _comment_safe(label),
        "@MODEL@": _comment_safe(model_id),
        "@LOCAL_PORT@": str(int(local_port)),
        "@REMOTE_PORT@": str(int(remote_port)),
        "@SSH_HOST@": ssh_host,
        "@SSH_PORT@": str(int(ssh_port)),
        "@HOST_KEY_CHECK@": "yes" if known_hosts else "accept-new",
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


def one_liner(script: str) -> str:
    """The script as a single command line, safe to paste into any POSIX shell."""
    blob = base64.b64encode(gzip.compress(script.encode("utf-8"), mtime=0)).decode("ascii")
    return f"echo {blob} | base64 --decode | gunzip | bash"
