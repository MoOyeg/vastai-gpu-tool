# The share gateway

How `gpuctl share` is built: what runs where, what each part is responsible
for, the protocol between this machine and the box, and what has to stay
compatible between versions. The user-facing description is in the
[README](../README.md#share-with-another-machine); the test layout is in
[tests/README.md](../tests/README.md); what still has to be checked on a rented
instance is in [LIVE_VALIDATION.md](LIVE_VALIDATION.md).

**Status.** Everything here is exercised by the local test suite, including a
real OpenSSH server and client on loopback, and the live plan has passed on
rented instances (results at the end of
[LIVE_VALIDATION.md](LIVE_VALIDATION.md)). That is two rentals of one recipe
and image; `--public` was not part of it.

## Architecture

```mermaid
flowchart LR
  subgraph owner["Owner's machine"]
    cli["cli.py<br/>arguments, output"]
    share["share.py<br/>records, script, revoke"]
    state[("deployments.json<br/>deployments.lock")]
    tunnel["tunnel.py<br/>owner's ssh, pinned host key"]
  end
  subgraph vast["Vast.ai API"]
    api["instances, port map, logs<br/>(key list: legacy shares only)"]
  end
  subgraph box["Rented container"]
    osshd["Vast's sshd :22<br/>owner only, never modified"]
    gate["gate.py daemon<br/>127.0.0.1:P+1"]
    ssshd["share sshd :P+3<br/>may forward to P+1, nothing else"]
    vllm["vLLM<br/>127.0.0.1:P"]
    files[("/opt/gpuctl<br/>shares.json, share_keys, audit.log")]
  end
  subgraph other["Recipient's machine"]
    script["share script<br/>ssh -N -L"]
    client["OpenCode, Cline, curl"]
  end
  cli --> share --> state
  cli --> api
  share -- "control requests on ssh stdin" --> tunnel --> osshd --> gate
  gate --> files
  gate -- "starts, stops" --> ssshd
  gate -- "owner's serving key" --> vllm
  client --> script -- "share's SSH key" --> ssshd -- "forward" --> gate
```

`P` is the vLLM port (8000 by default). The ports are fixed offsets from it:
`P+1` the gateway on loopback, `P+2` the optional TLS listener, `P+3` the
share sshd. `P+3` is requested from Vast at rent time for every rental (`P+2`
only with `--public`); Vast maps it to a random external port, which gpuctl
reads from the instance's `ports` field.

### Who is responsible for what

| module | responsibility | must not |
|---|---|---|
| `cli.py` | Parse arguments, decide the mode (`create`, `--list`, `--status`, `--revoke`, `--rotate`), print. Looks up where Vast publishes the share port. | Hold share logic, or write state directly. |
| `share.py` | Owner-side share records, tokens and keys, the script handed over, revocation outcomes, `--status` report. Talks to the box only through `GateClient`. | Call the Vast API for a share made now. Keep a token or private key after handing it over. |
| `state.py` | The one writer of `deployments.json`: lock, merge, atomic replace. | Be bypassed: nothing else writes that file. |
| `tunnel.py` | The owner's own ssh to the box: key attach, host key pinning, the tunnel supervisor, `run()` for control requests. | Know anything about shares. |
| `provision.py` | What is requested at rent time: ports, the onstart script that prints host keys and restarts the gateway. | Start or configure the gateway. |
| `vast.py` | REST client. For shares: `get_instance` (port map), `logs` (host keys). Key attach and detach are used for the owner's key and for legacy shares only. | — |
| `gate.py` | Everything on the box: the share table, token check, expiry, limits, the share sshd and its key file, session cut-off, audit log. Standard library only; it is copied to the box as one file. | Import anything from gpuctl, or touch `/etc/ssh` or root's `authorized_keys` (one exception: removing a legacy share's key, below). |

### On the box: `/opt/gpuctl`

Directory `0700`, every file `0600`, owned by the container's user (root on Vast).

| file | what it is |
|---|---|
| `gate.py` | The gateway, as last installed. |
| `config.json` | Ports and the owner's serving key for vLLM. |
| `shares.json` | The share table: id, name, SHA-256 of the token, public key, expiry (UTC epoch seconds), limits, `revoked_at`. No token. |
| `usage.json` | Request counts and first and last use per share. |
| `share_keys` | The share sshd's `AuthorizedKeysFile`. Derived from `shares.json`, never edited. |
| `sshd_config`, `ssh_host_ed25519_key(.pub)`, `sshd.pid`, `sshd.log`, `sshd.lock` | The share sshd's own configuration, host key and bookkeeping. |
| `gate.pid`, `gate.sock`, `gate.lock`, `gate.log` | The daemon's lock and pid, its control socket, the table lock, its log. |
| `tls.crt`, `tls.key` | Only after a `--public` share. |
| `audit.log` | One JSON object per line: `gate.start`, `share.added`, `share.first_use`, `share.expired`, `share.revoked`, `auth.denied` (a count), `sshd.sync_failed`, `shares.unreadable_reset`. Ids, names and counts only. |

## Decision: a dedicated sshd for shares

The first hardening pass put one line (`AllowStreamLocalForwarding no`) into
the container's own `sshd_config` and sent sshd a SIGHUP, because no
`authorized_keys` option can stop a key from creating Unix sockets through
`ssh -R`. That edit was on the owner's only way into the box. The second pass
replaced it.

| | edit the box's `sshd_config` | **a second sshd for shares (chosen)** | leave sshd alone |
|---|---|---|---|
| Owner's access at risk | Yes: a bad edit or a failed reload locks the owner out, and recovery needs Vast's console. | No: the owner's sshd, its configuration and root's `authorized_keys` are never read or written. | No. |
| Unix-socket and remote forwards by a share key | Closed, for every key on the box, the owner's included. | Closed, for share keys only (`AllowStreamLocalForwarding no`, `AllowTcpForwarding local`). | Open: a share key can create socket files as root. |
| Policy lives in | Key options, plus one global line. | One file gpuctl owns, plus the same key options again. | Key options only. |
| Share keys live in | Vast's key list and root's `authorized_keys`. | `/opt/gpuctl/share_keys` only. | Vast's key list and root's `authorized_keys`. |
| Revocation needs | The box and the Vast API (detach, or Vast writes the key back). | The box. | The box and the Vast API. |
| Cost | Transactional edit, backup, rollback, restore-on-last-share, per-distribution reload logic. | One more published port, decided at rent time; one more process while a tunnel share is live. | None. |
| Existing rentals | Work. | Cannot issue tunnel shares: a port cannot be added to a running instance. | Work. |

The second sshd is the same binary Vast already put in the container, run
with `-f /opt/gpuctl/sshd_config`. Its whole policy is in `sshd_config_text()`
in `gate.py`: public-key authentication only, the one login user,
`PermitOpen 127.0.0.1:<P+1>`, `AllowTcpForwarding local`,
`AllowStreamLocalForwarding no`, `ForceCommand /bin/false`, no TTY, agent,
X11 or tunnel devices. Each line in `share_keys` repeats the restriction
(`restrict,port-forwarding,permitopen="127.0.0.1:<P+1>",command="/bin/false"`),
so either layer alone would hold.

Consequences worth knowing:

- **It runs only while it is needed.** The gateway starts it when the first
  tunnel share is added and stops it, with every connection it carries, when
  the last one expires or is revoked. With no tunnel share, nothing listens
  on `P+3`.
- **Starting and stopping is serialised** by a lock file (`sshd.lock`): the
  daemon's one-second tick, a control request and a `ctl` run can all decide
  to act at the same moment.
- **The daemon is stopped before the sshd**, never after: a running daemon
  starts the sshd again for any live share.
- **Sessions are identified by descent.** A connection to end is a process
  whose ancestor is the share sshd's listener. The owner's sshd and its
  sessions are not candidates.
- **A connection belongs to the key that opened it.** sshd logs each login
  with the client's address, port and key fingerprint
  (`Accepted publickey for … from A port N ssh2: … SHA256:…`); the socket with
  that far end, read from `/proc/net/tcp`, says which process it is. When a
  share ends, the connections its key opened are ended, whether or not they
  ever carried a request. The gateway also remembers which connection each
  authenticated request arrived on, and ends a connection once every share
  it carried has ended; that covers a box where the log line cannot be read.
  If neither finds a connection, nothing is signalled.
- **Its host key is its own**, generated on the box the first time, and
  reported to the owner over the owner's ssh session. That is the key the
  recipient's `known_hosts` gets; how far it can be trusted is how far the
  owner's own connection can (pinned from the Vast log, or first use).
- **StrictModes is on** on a box. The test suite turns it off because a
  temporary directory sits under a world-writable one.

The trade accepted: rentals made before this build have no share port and
cannot issue tunnel shares. `gpuctl share` says so before touching the box.

### Shares from before the gateway

A share record without an `id` is a legacy share: its key is in Vast's key
list and in root's `authorized_keys`, and its script carries the owner's
serving key. This is the only case in which gpuctl calls the Vast API for a
share (`detach_ssh_key`) or writes root's `authorized_keys` (`strip_keys`
removes exactly the lines holding that key and leaves the rest byte for byte).
Its revocation is reported incomplete while the rental still publishes the
model port, because the serving key cannot be withdrawn.

## The control protocol

The owner's machine never opens a port on the box for control. Every request
travels on the stdin of one ssh command, over the owner's connection, and the
reply comes back on its stdout.

**Transport.** Two commands, both fixed strings with nothing secret in them:

- *Changing:* `python3 -c <BOOTSTRAP>`, with `{"ops": [...], "source": "<gate.py text>"}`
  on stdin. The bootstrap installs `gate.py` if the copy on the box differs
  (to a temporary name of its own, then an atomic rename) and runs
  `gate.py ctl` with the rest.
- *Reading:* `python3 /opt/gpuctl/gate.py ctl` if the file exists, else the
  marker `gpuctl-gate-not-installed` and exit status 3. Used by `--status`
  and `--list`, which must install and start nothing.

**Envelope.** Request: `{"ops": [op, ...]}`. Reply: `{"version": 1, "results":
[result, ...]}`, one result per op that ran. Each result has `"ok"`. Ops run
in order and stop at the first that is not ok; that result carries `"error"`.
Exit status 0 when every op was ok, 1 otherwise, 2 when stdin was not JSON.

| op | request fields | reply fields (besides `ok`) | changes |
|---|---|---|---|
| `configure` | `listen_port`, `upstream_port`, `upstream_key`, optional `ssh_port`, optional `tls: {port, cert, key}` | `changed`, `ssh: {state: "ready", port, user, host_key}` or `{state: "unavailable", note}` | Writes `config.json` and the share sshd's files, has sshd check them (`sshd -t`), starts the daemon (restarts it if the configuration changed). |
| `info` | — | `version`, `running`, `listen_port`, `tls_port`, `now` | Nothing. |
| `add` | `share: {id, name, token_sha256, created_at, expires_at, pubkey, public, limits}` | `id` | Adds the share, rewrites `share_keys`, has the daemon reload. Fails, and removes the share again, unless the daemon confirms it and (for a share with a key) reports the share sshd running. |
| `revoke` | `ids: [...]` and/or `all: true` (every id named gets an answer, `unknown` if the table does not hold it); `blobs: [...]` for legacy keys | `shares: {id: {status, was, name, key: "absent" or "present", sessions_closed}}`, `daemon`, `table`, `sshd`, `killed`, `blobs_present`, `error` | Marks shares revoked, rewrites `share_keys`, cuts open requests and SSH sessions, stops the share sshd when none is left. `ok` is false while any key is still listed. Safe to repeat. |
| `list` | — | `running`, `shares: [{id, name, created_at, expires_at, revoked_at, status, public, tunnel, limits, requests, first_used, last_used, in_flight}]` | Nothing. |
| `status` | — | `version`, `source`, `now`, `configured`, `daemon: {running, version, source, started_at, current}`, `listen_port`, `ssh_port`, `tls_port`, `sshd: {running, wanted, connections}`, `table`, `shares: {active, expired, revoked}`, `ids`, `stray_keys`, `in_flight` | Nothing: no file is written, nothing is started. |
| `stop` | — | `stopped` | Stops the daemon, then the share sshd. |

No reply contains a token, a token hash, a key or the serving key. `ctl` and
the daemon talk over `gate.sock`, a Unix socket in the `0700` directory, with
two messages: `info` and `reload`.

**HTTP.** The daemon listens on `127.0.0.1:<P+1>` (and `0.0.0.0:<P+2>` with
TLS after a public share). A request needs `Authorization: Bearer <token>`.

| status | `error.code` | when |
|---|---|---|
| 401 | `invalid_api_key` | No token, or one that is unknown, expired or revoked. |
| 403 | `tunnel_only` | A tunnel share's token on the TLS listener. |
| 404 | `not_shared` | Any path outside `/v1/`, or one that is not plainly spelled. |
| 411 / 400 / 413 | `length_required` / `bad_request` / `too_large` | A body without a usable `Content-Length`, or over 256 MiB. |
| 429 | `quota_exceeded` / `too_many_requests` | The share's request quota, rate or concurrency limit. |
| 502 | `upstream_unavailable` | vLLM did not answer. |

Everything else is vLLM's own reply, streamed through.

## Lifecycle

- **Tick.** Once a second the daemon reloads the table if it changed, ends
  what has expired (token refused, requests cut, key out of `share_keys`,
  session ended) and starts or stops the share sshd to match. A share sshd
  that died is started again on the next tick, and its configuration is
  written again if it went missing.
- **Expiry** therefore needs nothing from the owner's machine or from Vast.
  It follows the box's clock; `share` warns when that differs from the
  owner's by more than two minutes.
- **Revocation** is one `revoke` op. The owner's record becomes `revoked`
  only when the reply says the share is revoked and its key is `absent`;
  otherwise it stays `revoking` and the same command finishes it.
- **Restart.** The onstart script runs `gate.py start` if the file exists, so
  a restarted container gets the daemon back, and the daemon brings the share
  sshd back with the same host key if a tunnel share is still live.
  `/opt/gpuctl` is on the container's own disk: it survives a restart and
  not a new rental.
- **Destroying the instance** ends every share with it. `down` and `reap`
  mark the owner's records `destroyed` and drop the gateway note.

## Versions and compatibility

Two identifiers, both in `gate.py`:

- **`VERSION`** (an integer, now `1`) names the control protocol and the
  on-disk formats in `/opt/gpuctl`. It appears in every `ctl` reply and in
  `shares.json`.
- **`SOURCE`** is the first 16 hex digits of the SHA-256 of the `gate.py` file
  a process was started from. It identifies a build exactly.

The first three rules describe what the code does today; the rest are what a
change has to keep true.

1. **The gateway on the box is replaced by whichever gpuctl last ran a
   changing command** (`share`, `--revoke`, `--rotate`). The
   bootstrap compares bytes; if they differ it installs its own copy, and
   `start()` restarts a daemon whose `VERSION` or `SOURCE` is not the
   installed file's. The share sshd is left running across that restart.
2. **`--status` and `--list` never replace it.** They run the copy that is
   installed. `--status` reports `matches_this_gpuctl: false` and says the
   next changing command will install this build.
3. **Two machines managing one instance should run the same gpuctl.** If they
   do not, each changing command reinstalls its own gateway. Nothing breaks
   while both speak `VERSION` 1; it is wasteful and will bite at the first
   format change.
4. **Bump `VERSION` when** an op is removed or changes meaning, a reply field
   is removed or changes type, or a file in `/opt/gpuctl` stops being readable
   by the previous code. **Do not bump it for** a new op, a new optional
   request field or a new reply field: clients ignore fields they do not know,
   and `_clean_share` drops unknown share fields.
5. **A gateway must read the table of the version before it**, or refuse to
   start and say so. Shares are credentials people are using; an upgrade that
   silently empties the table revokes them without telling anyone.
6. **The share script is a third party.** Scripts already handed out keep
   running against whatever gateway is on the box. What they depend on must
   not change within a rental: the gateway port, the share sshd's port and
   host key, the login user, and the HTTP behaviour above.
7. **Owner-side records only gain fields.** `state.py` keeps fields and rows
   it does not know, so an older gpuctl saving a deployment does not erase
   what a newer one stored.

## Owner-side state

`deployments.json` is written by `state.py` alone. Three share-related keys
live in a deployment's `notes`:

| key | holds |
|---|---|
| `shares` | The share records: `id`, `name`, `kind`, `status`, `created_at`, `expires_at`, `cline`, `limits`, `key_fp` (the public key's fingerprint), and `pending` while a revocation is unfinished. No token, no key. |
| `gate` | The gateway's loopback port, and the public certificate after a `--public` share. |
| `share_port` | The container port requested for the share sshd. Absent on a rental from before this build. |

Several gpuctl commands hold a deployment in memory for minutes (`watch`,
`up`) and save it later. Every save therefore takes one lock
(`deployments.lock`), re-reads the file, and merges: a field, or a key in
`notes`, that this command did not change is taken from disk. `state.update()`
is the read-modify-write form used for share records. The file is replaced
atomically from a private temporary file, so an interrupted write leaves the
old file. The remaining limit is two commands changing the *same* field: the
later one wins.

## Public HTTPS mode: scope

`up --public` plus `share --public` serve the gateway over TLS on a published
port, for a client that cannot run ssh. It is implemented and has a local
integration test. **Recommendation: keep it out of what this release
supports, labelled experimental, and decide on it separately.** Tunnel shares
are the default and need none of the following.

| | |
|---|---|
| Extra dependencies | `openssl` on the owner's machine (certificate generation); Python's `ssl` on the box; one more published port, chosen at rent time. |
| Operational requirements | Every client must be configured to trust one self-signed certificate file (`curl --cacert`, `NODE_EXTRA_CA_CERTS`, `SSL_CERT_FILE`). The endpoint is open to the internet: the token is the only barrier. |
| Certificate lifecycle | One certificate per instance, made at the first public share, valid 90 days, bound to the instance's IP. The private key is sent to the box once and not kept on the owner's machine. There is no renewal or rotation command: after 90 days, or if the IP changes, the fix is a new rental. |
| Maintenance burden | An internet-facing HTTP and TLS server built on `http.server`, which is not designed for hostile networks. It has a connection cap (256) and a header deadline (20 s), and no per-address rate limiting, no protection against a flood of handshakes, and no fuzzing behind it. |
| Validation | Local only. It cannot be validated without a rented instance, and is not in the first live plan's required steps. |

Keeping it costs little while nobody uses it: the code is separate (a TLS
listener and a `public` flag in `gate.py`, `new_tls_cert` and `public_script`
in `share.py`, two CLI flags) and off unless asked for twice. Removing it
would shrink the box's attack surface to loopback and one restricted sshd,
and would take away the only route for clients without ssh. It has been left
in place, with the help text and the command's output saying "experimental".
Removing it is a deliberate follow-up, not something done silently here.

## Test hooks

Read by `gate.py` from its environment; none is set in production.

| variable | effect |
|---|---|
| `GPUCTL_GATE_DIR` | Use this directory instead of `/opt/gpuctl`. |
| `GPUCTL_GATE_SSHD` | The sshd binary to run. |
| `GPUCTL_GATE_SSHD_STRICT=no` | `StrictModes no` in the share sshd's configuration. |
| `GPUCTL_GATE_SSH_LISTEN` | Listen address of the share sshd (default `0.0.0.0`). |
| `GPUCTL_GATE_AUTHORIZED_KEYS` | The file legacy keys are removed from (default root's `authorized_keys`). |
| `GPUCTL_GATE_SESSION_COMMS` | Process names that count as an SSH session (default `sshd,sshd-session`). |
| `GPUCTL_GATE_HEAD_TIMEOUT` | Seconds a client has to finish its request headers. |
