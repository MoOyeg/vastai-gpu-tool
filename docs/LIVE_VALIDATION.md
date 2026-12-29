# Live validation plan for `gpuctl share`

The local suite proves the logic and, against a real OpenSSH server on
loopback, what a share's key can do. It cannot prove anything about Vast.ai:
whether a second sshd can run in a rented container, whether its port is
reachable from outside, whether the files survive a restart. This plan does.

**It has been run**, on 2026-12-29: once in full by hand and once more through
`tests/live`; the results are at the end.
Running it rents a GPU instance and costs money. Nobody, and no tool acting
for them, should start it without the account owner's explicit go-ahead for
that run.

| | |
|---|---|
| Instance | The `smoke` recipe: one RTX 3090, Qwen2.5-7B-AWQ, price ceiling $0.30/hr. Any recipe that serves a chat model works; nothing here depends on the model. |
| Estimated runtime | 60 to 90 minutes by hand. The first run took 48 minutes in all: 12 for the instance to serve, the rest for the steps, including two reruns after fixes. |
| Estimated cost | Under $0.50 at the ceiling above; the first run cost $0.13 at $0.17/hr. `--ttl 3` and `--max-dph 0.30` bound it whatever happens. |
| Needs | `VAST_API_KEY`; this checkout installed (`uv pip install -e .`); `ssh`, `curl` and `python3` locally; a second machine with `ssh` for L4 (a second `HOME` on the same machine is an acceptable stand-in, noted below). |
| Automated part | `tests/live/` runs L1 to L9, L11 and L12 by itself: see [tests/README.md](../tests/README.md). L10 needs Vast's console or its reboot API. The manual steps below are the reference; the automated run is a convenience. |

Record for every step: pass or fail, the command's output with credentials
removed, and the time. A failed step does not stop the plan unless it says so;
**cleanup (L12) always runs.**

Conventions: `ID` is the instance id, `P` the vLLM port (8000), `R` a shell
on the recipient machine. `jq` is used for readability only.

## L1. Fresh provisioning

```bash
gpuctl up smoke --ttl 3 --max-dph 0.30 --yes
gpuctl ps
ID=<the instance id printed above>
```

Expected:

- `up` ends with the model linked; `gpuctl ps` shows the instance serving.
- A line `ssh host key pinned from the instance's own log, read through
  Vast's API: …`. If it says `trusted on first use` instead, record that and
  continue: the plan still runs, with weaker assurance for the owner's
  connection. Note how many lines the log had (`gpuctl logs ID -n 4000 | wc -l`).
- `gpuctl share $ID --status --json | jq .compatibility` shows
  `model_bound_to_loopback: true`, `share_port_requested: true`,
  `share_port_published: true`.
- In the Vast console, the instance's port list has one mapping for `8003/tcp`
  and none for `8000/tcp` or `8001/tcp`.

**Stop here if `share_port_published` is false**: tunnel shares cannot work,
and that is the first finding. Go to L12.

## L2. Owner connectivity

```bash
gpuctl ssh $ID                      # prints the ssh command; run it, then `exit`
gpuctl share $ID --status
```

Expected: the shell opens as root. `--status` prints `gateway  not installed
(no share has been made on this box)` and `nothing needs attention`, exit
status 0. On the box, `/opt/gpuctl` does not exist yet: `--status` installed
nothing.

Record on the box, for later comparison:

```bash
sha256sum /etc/ssh/sshd_config /root/.ssh/authorized_keys; pgrep -a sshd
```

## L3. Model availability

```bash
gpuctl bench $ID --max-tokens 32
```

Expected: a tokens-per-second figure, exit status 0. The request went through
the owner's tunnel with the owner's serving key.

## L4. Share creation and delivery

```bash
gpuctl share $ID --name live-a --ttl 30m --local-port 8100 --output ./live-a.sh
```

Expected: exit status 0, nothing on stdout, `./live-a.sh` with mode `0600`.
stderr names the share, says the script contains a new SSH key and a token of
its own and that the serving key is not in it, and prints the share sshd's
host key fingerprint.

On the box (owner's shell):

```bash
ls -l /opt/gpuctl                         # every file -rw-------, directory drwx------
pgrep -af 'sshd.*-f /opt/gpuctl/sshd_config'   # the share sshd's listener
ss -ltnp | grep -E ':800[013]\b'          # 8000 and 8001 on 127.0.0.1, 8003 on 0.0.0.0 (or netstat -ltnp)
ssh-keygen -lf /opt/gpuctl/ssh_host_ed25519_key.pub   # equals the fingerprint `share` printed
sha256sum /etc/ssh/sshd_config /root/.ssh/authorized_keys   # equal to L2
```

Copy `live-a.sh` to the recipient over a private channel and run it there
(`R$ bash live-a.sh`). Stand-in for a second machine:
`HOME=$(mktemp -d) bash live-a.sh`.

Expected on the recipient: it reports the tunnel up and prints the model id;
`~/.gpuctl-share/$ID/` is `0700` with `0600` files.

**If the script cannot connect**, the published port is not reachable or the
share sshd is not accepting: record `~/.gpuctl-share/$ID/ssh.err` from the
recipient and `/opt/gpuctl/sshd.log` from the box. This is the step most
likely to expose a Vast-specific problem.

## L5. Independent recipient access

On the recipient (`T` is `API_KEY` from `~/.gpuctl-share/$ID/env`):

```bash
curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer $T" http://127.0.0.1:8100/v1/models
curl -s -H "Authorization: Bearer $T" -H 'Content-Type: application/json' \
  -d '{"model":"<model id>","messages":[{"role":"user","content":"Say hi."}],"max_tokens":8}' \
  http://127.0.0.1:8100/v1/chat/completions
```

Expected: `200`, then a completion.

The share's credentials do nothing else. With `K=~/.gpuctl-share/$ID/key`,
`H=~/.gpuctl-share/$ID/known_hosts` and the `SSH_HOST`, `SSH_PORT`, `SSH_USER`
values from that `env` file:

```bash
S="ssh -F /dev/null -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$H -p $SSH_PORT $SSH_USER@$SSH_HOST"
$S id                                           # refused: no command
$S -N -L 8101:127.0.0.1:8000 & sleep 3; curl -s -m 5 http://127.0.0.1:8101/v1/models; kill %1   # no reply: only 8001 may be forwarded
$S -N -o ExitOnForwardFailure=yes -R 9000:127.0.0.1:8001          # fails: no remote forwards
$S -N -o ExitOnForwardFailure=yes -R /tmp/x.sock:127.0.0.1:8001   # fails: no Unix sockets
ssh -F /dev/null -i $K -o IdentitiesOnly=yes -o BatchMode=yes -p <owner ssh port> root@<owner ssh host> true   # Permission denied: the key is unknown to the owner's sshd
curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer wrong" http://127.0.0.1:8100/v1/models   # 401
```

And the script holds nothing of the owner's: on the owner's machine,
`grep -c "$(python3 -c 'from gpuctl import state; print(state.find('$ID').serve_key)')" live-a.sh`
prints `0`. (That command puts the serving key in a process argument for an
instant; run it only on your own machine.)

Create a second share, `live-b`, on local port 8200 the same way, and run it
on a different machine or under a different `HOME`: one home directory holds
one share per instance, and running a second script there replaces the first.
Expected: both work at once, with different tokens and keys;
`gpuctl share $ID --list` shows both `active` with request counts above zero,
and no token or key anywhere in its output.

## L6. Credential rotation

```bash
gpuctl share $ID --rotate live-b --local-port 8200 --output ./live-b2.sh
```

Expected: `revoked live-b; issuing its replacement`. On live-b's recipient the
tunnel is gone and `share up` fails at once with `the key was refused`; the
old token sent through live-a's tunnel gets `401`. After `bash live-b2.sh`
there, the new token gets `200`. `--list` shows the old share `revoked` and a new `active` one
with the same name and the same expiry.

## L7. Expiration

```bash
gpuctl share $ID --name live-brief --ttl 1m --local-port 8300 --output ./live-brief.sh
```

Run it on the recipient, confirm `200`, then **run no gpuctl command** for 90
seconds.

Expected after the wait: the same curl gets no connection (the tunnel was
closed from the box) and `~/.gpuctl-share/$ID/share up` fails at once with
`the key was refused`. Then `gpuctl share $ID --list` shows `live-brief` as `expired`, and
`/opt/gpuctl/audit.log` on the box has a `share.expired` line whose time is
within about a second of the deadline. live-a still answers.

## L8. Revocation

Start a long generation through live-a (a completion with `"stream": true`
and `"max_tokens": 2000`), and while it streams:

```bash
gpuctl share $ID --revoke live-a
```

Expect `revoked … box token revoked, key removed, 1 request(s) cut` followed
by a separate line reporting `1 SSH session(s) ended on instance ID`.
The command exits 0 and the stream stops within a second or two.
On the recipient, `share up` fails with `the key was refused`. The remaining share
still answers; `gpuctl bench $ID --max-tokens 16` still works (the owner's
tunnel was not touched). On the box, `/opt/gpuctl/share_keys` has one line
per remaining tunnel share and the `sha256sum` of L2 is unchanged.

Also: `gpuctl share $ID --revoke live-a` a second time is harmless, and
`--revoke nobody` exits 1 naming the shares that exist.

## L9. Gateway restart

In the owner's shell on the box:

```bash
python3 /opt/gpuctl/gate.py stop;  pgrep -af 'gate.py serve|/opt/gpuctl/sshd_config'   # nothing
```

Expected while it is down: the recipient's requests fail (connection closed,
not served), and `gpuctl share $ID --status` exits 1 with `the gateway is
installed but not running`.

```bash
python3 /opt/gpuctl/gate.py start; sleep 2; pgrep -af 'gate.py serve|/opt/gpuctl/sshd_config'   # both back
```

Expected: on the recipient, `share up` reconnects **without a host key
warning** (same host key) and the same token gets `200`. `--status` exits 0.
Then kill the daemon outright (`pkill -f 'gate.py serve'`) and confirm that
the next `gpuctl share $ID --name live-c …` starts it again and that earlier
shares still work.

## L10. Instance restart

gpuctl has no restart command. In the Vast console, restart the instance
(reboot, or stop and start); the first run used Vast's API instead
(`PUT /instances/reboot/<id>/`). Before doing so, note the external port mapped
to `8003/tcp` and the instance's IP.

Expected once it is serving again (`gpuctl watch $ID` reopens the owner's
tunnel):

- `gpuctl share $ID --status` shows the gateway running, the share sshd
  running, the same active shares, and no problems. This shows `/opt/gpuctl`
  survived and the onstart script restarted the gateway.
- `ssh-keygen -lf /opt/gpuctl/ssh_host_ed25519_key.pub` is unchanged.
- **Record whether the IP or the external port for `8003/tcp` changed.** If
  neither did, the recipient's `share up` reconnects. If either did, existing
  scripts point at the old address and cannot reconnect: that is a known
  limitation (see the README), and `--rotate` issues a script with the new
  one. Confirm whichever case applies.
- If the owner's connection is refused for a changed host key, record it:
  the pin is never replaced automatically.

## L11. Configuration recovery

Each of these is on the box, followed by the check.

1. **Damaged share table.** `echo '{ not json' > /opt/gpuctl/shares.json`.
   Expected: within a second every share's token gets `401`;
   `gpuctl share $ID --status` exits 1 with `the share table on the box is
   unreadable`; `gpuctl share $ID --revoke-all` reports `unreadable share
   table replaced` and exits 0; a new share then works.
2. **Missing share sshd configuration.** With one tunnel share live:
   `rm /opt/gpuctl/sshd_config; pkill -f /opt/gpuctl/sshd_config`. Expected:
   the next `gpuctl share $ID --name live-d …` rewrites the file, and both
   shares work after `share up`.
3. **Lost owner-side record.** On the owner's machine, with a share live,
   remove that share's entry from `notes.shares` in
   `~/.local/state/gpuctl/deployments.json`. Expected: `--status` exits 1
   naming the share as live on the box only; `--list` shows it `untracked`;
   `--revoke-all` ends it.
4. **Owner's sshd untouched throughout.** `sha256sum /etc/ssh/sshd_config
   /root/.ssh/authorized_keys` equals L2 (the `authorized_keys` hash changes
   only if gpuctl attached the owner's key in L1, which it reports).

## L12. Cleanup and destruction

Always, whatever happened above:

```bash
gpuctl share $ID --revoke-all       # expected: every share revoked, exit 0
gpuctl share $ID --status           # expected: 0 active, share sshd stopped
# a recipient's `share up` now fails with "nothing on the instance is accepting shares"
gpuctl down $ID --yes
gpuctl ps --all | grep $ID          # expected: destroyed, with its final cost
```

On every recipient: `~/.gpuctl-share/$ID/share down` (removes the directory),
and delete `live-*.sh` everywhere they were copied.

Then confirm in the Vast console that the instance is gone and the account
shows no running instances that this plan started. If `gpuctl down` fails,
destroy the instance from the console before doing anything else: the meter
runs until it is gone. `gpuctl ledger` shows what the run cost.

## What a pass means

All of L1 to L12 passing on one instance shows that the design works on that
host, image and OpenSSH version. It does not show that every Vast host
behaves the same (hosts differ in networking and in whether SSH goes through
Vast's proxy), and it says nothing about `--public`, which this plan does not
cover. Record the host id, the image tag, `sshd -V` on the box and whether
the owner's connection was direct or proxied alongside the results.

## Results of the first run (2026-12-29)

| | |
|---|---|
| Instance | 68647778, `smoke` recipe, one RTX 3090, Vietnam, $0.167/hr. Destroyed at the end; the account listed no instances afterwards. |
| Image and SSH | `vllm/vllm-openai:latest`; OpenSSH 9.6p1 and Python 3.14 in the container; `/run/sshd` present. |
| Owner's connection | Through Vast's SSH proxy (no direct port), host keys pinned from the Vast log. |
| Share port | `8003/tcp` published at a random external port on the host's public IP; no mapping for 8000 or 8001. |
| Recipient | A separate `HOME` on the owner's machine, connecting over the internet to the published port. Not a second machine. |
| Runtime and cost | 48 minutes rented, 12 of them until serving; $0.13. |
| Gateway build at the end | `a6e10dbe9de3b171`, which includes the fixes below. |

| step | result | note |
|---|---|---|
| L1 provisioning | pass | Share port published; model on loopback; host keys pinned from the log. |
| L2 owner connectivity | pass | `--status` installed nothing; `/opt/gpuctl` did not exist before the first share. |
| L3 model availability | pass | |
| L4 creation and delivery | pass | The second sshd started in the container; StrictModes accepted `/opt/gpuctl`; the tunnel came up on the first attempt; the container's `sshd_config` and root's `authorized_keys` were byte-identical before, during and after. |
| L5 independent access | pass | 200 and a completion with the share's token; 401 for a wrong token, no token and the owner's key; 404 outside `/v1/`. No command, no TTY, no forward to vLLM or to sshd, `localhost:8001` refused, no remote TCP or Unix-socket listener, share key refused by the owner's sshd. |
| L6 rotation | pass | |
| L7 expiry | pass | Ended by the box 0.3 s after the deadline with no command run; the connection was closed and a reconnect refused. |
| L8 revocation | pass | A stream in flight was cut; the session ended; the other share and the owner's tunnel were unaffected. |
| L9 gateway restart | pass | Nothing served while down; same host key after; a killed daemon was restarted by the next `share`. |
| L10 instance restart | pass | Reboot through Vast's API. `/opt/gpuctl` survived, onstart restarted the gateway within a second, the share sshd came back with the same host key, and the IP and external port did not change, so the recipient's `share up` reconnected. |
| L11 configuration recovery | pass after fixes | See below. |
| L12 cleanup | pass | Every share revoked, share sshd stopped, instance destroyed. |
| `tests/live` | 9 of 9 | Against the same instance (`GPUCTL_LIVE_INSTANCE`). Its own rent-and-destroy path was not exercised. |

Found by the run and fixed during it, each with a local regression test and
a re-check on the box:

1. `--revoke-all` after a damaged share table reset the table and then could
   never report the shares revoked. The gateway now answers for every id it
   is asked about.
2. `--status` did not say when the share sshd was down while tunnel shares
   were live, and the gateway did not rewrite a deleted sshd configuration.
   Both now happen.
3. A tunnel that had not yet carried a request outlived its share's
   revocation (it could reach only a gateway that refused it). Connections
   are now attributed to the key that opened them and end with the share.
4. Vast's log cut the box's RSA host key line short, and the stub was pinned
   beside the two complete keys. Incomplete keys are no longer pinned. (Unit
   test only; not re-checked on the box.)
5. A share sshd that exited immediately made the gateway wait five seconds
   before looking again. It now notices at once.

Not covered by this run:

- A recipient on a different machine and network, `--to`, and `--cline`.
- `--public`.
- A host with a direct SSH port, any other image, a stop and start (as
  opposed to a reboot), and a restart that changes the IP or port.
- Shares from before the gateway, on a live box.

## Second run (2026-12-29): `tests/live` renting its own instance

| | |
|---|---|
| Command | `GPUCTL_LIVE=1 pytest tests/live -x`, with no `GPUCTL_LIVE_INSTANCE`: the module rented, tested and destroyed the instance itself. |
| Instance | 68656830, `smoke` recipe, one RTX 3090, $0.216/hr. Destroyed by the run; the account listed no instances afterwards and nothing was left tracked. |
| Result | 9 of 9 passed (L1 to L9, L11 and L12) in 13 min 38 s, of which 9 min 25 s was the instance coming up. |
| Cost | $0.05. |
| Build | The one above, unchanged: no defect was found. |

This run started from a box with no gateway on it, so it also checked what
the first run's automated pass could not: that `--status` installs nothing
on a fresh rental. L10 (restart) is not automated and was not repeated. The
list of what is not covered stands, apart from the module's own renting and
destroying, which this run exercised.
