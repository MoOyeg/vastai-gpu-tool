# Tests

Three kinds, in three directories. The first two are the default suite and
need no cloud account, cost nothing, and change nothing outside temporary
directories. The third rents a GPU and is never run unless asked for by name.

| | directory | what runs | needs | time |
|---|---|---|---|---|
| Unit | `tests/unit/` | Functions and the CLI in-process. Vast, ssh and the network are faked. | Python only. | 336 tests, about 20 s |
| Local integration | `tests/integration/` | The real gateway as its own process, driven by the real `gpuctl share` command, on loopback. One module uses the real OpenSSH `sshd` and `ssh`. | `bash`; `openssl` for one test; `sshd`, `ssh` and `ssh-keygen` for one module. Each is skipped where its tool is missing. | 126 tests, about 4 min |
| Live | `tests/live/` | The real command against a rented Vast.ai instance. **Costs money.** | `VAST_API_KEY`, `GPUCTL_LIVE=1`, and the account owner's decision to run it. | 60 to 90 min |

```bash
uv run --group dev pytest                       # unit + local integration (the default)
uv run --group dev pytest tests/unit            # unit only
uv run --group dev pytest tests/integration     # local integration only
uv run --group dev pytest -m "not integration"  # same as unit only, by marker
uv run --group dev pytest tests/integration/test_share_sshd.py   # the real-sshd tests
```

Without `uv`: `python -m pytest …` in an environment with the `dev` group
installed.

## What the default suite does and does not touch

- **No network beyond loopback.** `tests/conftest.py` replaces the readiness
  probe for every test and points gpuctl's configuration, state and recipe
  directories at a temporary directory.
- **No Vast account.** The Vast client is a fake object in every test.
- **No privileged operation.** Nothing runs as root, nothing under `/etc` or
  `/opt` is read or written, and no system service is started or signalled.
  The gateway's home is a temporary directory (`GPUCTL_GATE_DIR`).
- **Processes it starts are its own**, and each test stops them: gateway
  daemons, a stand-in model server, and (below) sshd.

## Local integration: two sshds

The gateway supervises an sshd for shares. Most integration tests give it
`tests/integration/bin/sshd`, a stand-in that accepts the same arguments,
writes the pid file and listens nowhere. That is enough to test the gateway's
bookkeeping (when the sshd runs, what is in its key file, which processes are
ended) quickly and on any machine. `tests/integration/conftest.py` selects it
for every test in the directory.

`test_share_sshd.py` uses the real thing instead: it starts OpenSSH's `sshd`
as the current user on a loopback port, runs the share script against it with
the real `ssh`, and asks OpenSSH what a share's key can do (forward the
gateway port) and cannot (run a command, forward anything else, listen on the
box, log in to the owner's sshd). A second sshd in that module plays the
owner's own, to show it is never touched. The module skips if `sshd`, `ssh` or
`ssh-keygen` is missing, or if `sshd` will not start for an unprivileged user.

| module | covers |
|---|---|
| `test_gate.py` | The gateway alone: authentication, expiry, limits, revocation, the key file, session cut-off, restart, `status`, damaged files. |
| `test_share_cli.py` | `gpuctl share` end to end against that gateway: create, deliver, list, `--status`, revoke, rotate, expiry, legacy shares, concurrency, `--public`. |
| `test_share_sshd.py` | The same gateway with real OpenSSH. |

Concurrency regressions are deterministic rather than timing-dependent where
that was possible: `tests/unit/test_state.py` interleaves two writers by hand
at the point where one used to overwrite the other, and
`test_shares_made_at_the_same_moment_are_all_recorded` runs six `share`
commands at once against one gateway.

## Live tests

`tests/live/test_live_share.py` automates most of
[docs/LIVE_VALIDATION.md](../docs/LIVE_VALIDATION.md). It is not in
`testpaths`, so `pytest` alone never collects it, and every test in it skips
unless `GPUCTL_LIVE=1`.

```bash
GPUCTL_LIVE=1 uv run --group dev pytest tests/live -x -s
```

| variable | meaning |
|---|---|
| `GPUCTL_LIVE=1` | Required. Without it the tests skip. |
| `GPUCTL_LIVE_RECIPE` | Recipe to rent. Default `smoke` (one RTX 3090). |
| `GPUCTL_LIVE_MAX_DPH` | Price ceiling, $/hr. Default `0.30`. |
| `GPUCTL_LIVE_INSTANCE` | Use an instance you already rented with this build. It is then neither rented nor destroyed by the run. |

It uses your real gpuctl configuration and state on purpose: if the run is
interrupted, `gpuctl ps` shows the instance and `gpuctl down ID --yes`
destroys it. The run destroys what it rented at the end and fails with a
message in capitals if it could not. Check the Vast console afterwards anyway.

They passed, 9 of 9, twice on 2026-12-29: against a rented instance using
`GPUCTL_LIVE_INSTANCE`, and renting and destroying an instance of their own
(about 14 minutes and $0.05).
