# gpuctl

Provision GPU boxes on [Vast.ai](https://vast.ai), track them from "rented" to
"actually serving tokens", and wire them into [opencode](https://opencode.ai)
the moment they are ready.

Built for a specific question: **before buying GPUs to run a large model
locally, rent the candidate configurations for an hour and measure them.** A few
dollars of rental replaces a pile of estimates.

The sizing and speed arithmetic is written up in [docs/METHOD.md](docs/METHOD.md).

## Quick start

Rent the cheapest box that fits Qwen4 35B, have OpenCode and Cline pointed at
it, then give a second machine its own way in.

```bash
uv venv --python 3.11 && uv pip install -e .
export VAST_API_KEY=...        # https://cloud.vast.ai/manage-keys/

# 1. Rent the cheapest matching offer and wait until the model answers.
uv run gpuctl up qwen4-35b-a3b --cline --tunnel --ttl 3
```

```
rented instance 1234567 (1x RTX PRO 6000 WS) at $1.37/hr
auto-destroy deadline: 14:31:03
opencode configured → provider vast-1234567 in ~/.config/opencode/opencode.json
context 1,048,576 tokens (max output 65,536) — reported by the server
Cline Plan and Act configured in ~/.cline/data. Reload Cline.
```

OpenCode is always configured. `--cline` adds Cline's Plan and Act with the
same endpoint, serving key and token limits. `--tunnel` gives both
`http://127.0.0.1:8000/v1` over SSH, so the key and your prompts stay off the
plain-HTTP public port. Five runs in December 2026 took 14 to 34 minutes from
rent to serving, mostly the image pull and the 57 GB weight download, at
$1.17 to $1.38 an hour.

```bash
# 2. Print a base64 one-liner that opens an SSH tunnel from another machine.
uv run gpuctl share 1234567 --cline
```

```
echo H4sIAAAAAAAC…(about 8 KB of base64)…AAA= | base64 --decode | gunzip | bash
```

Paste that line into a shell on the other machine, with Cline closed. It
needs only `ssh` there (and `python3` for `--cline`), opens the same
`http://127.0.0.1:8000/v1`, and configures that machine's Cline. The line is a
credential: it holds the serving key and a new SSH key that can only forward
the model port. See [Share with another machine](#share-with-another-machine).

```bash
# 3. When you are done.
uv run gpuctl share 1234567 --revoke   # take the shared key back
uv run gpuctl down 1234567             # stop the meter, restore OpenCode and Cline
```

`up` stops watching once the model is linked. After that the `--ttl` deadline
is only enforced while something runs `gpuctl reap --yes`, for example from
cron every minute.

## Why it exists

Renting is a metered activity, and the failure mode is not "it didn't work",
it's "it worked and then billed for nine hours". So the design leans on three
things:

- **Every launch has a deadline.** `--ttl` is written into local state at rent
  time, `gpuctl watch` enforces it, and `gpuctl reap` is cron-safe.
- **Readiness means *serving*, not *running*.** A Vast container reports
  `running` for many minutes while vLLM is still pulling 39 GB of weights.
  `gpuctl` polls `/v1/models` and only calls it ready when a model answers.
- **Teardown is symmetric.** `gpuctl down` destroys the instance *and* removes
  the provider block it added to opencode, so you never point opencode at a
  dead IP.
- **A hang is detected, not waited out.** The expensive failure is a box that
  wedges while nobody is watching — it bills at full rate and looks exactly
  like one that is merely slow. See below.

## Speculative decoding

Draft several tokens cheaply, have the target model verify them in one forward
pass. Because decode is memory-bandwidth-bound ([METHOD §1](docs/METHOD.md)),
verifying K drafts costs about what generating one token costs — so this can
lift tok/s past the ceiling a one-token-at-a-time weight read implies. It only
helps to the extent drafts are *accepted*, which is why `bench` reports the
acceptance rate next to the throughput.

Per recipe:

```toml
[speculative]
method = "ngram"               # needs no draft model at all
num_speculative_tokens = 5
prompt_lookup_max = 4
```

Or ad hoc, on `up` and `launch`:

```bash
gpuctl up build-a --spec ngram --spec-tokens 4
gpuctl up build-a --spec draft_model --spec-model Qwen/Qwen2.5-0.5B-Instruct
gpuctl launch llama70b --spec auto     # the model's own MTP head, else ngram
gpuctl up minimax-m3 --no-spec         # turn a recipe's setting off
```

`--spec auto` uses a multi-token-prediction head when the checkpoint ships one
and falls back to `ngram`, which never needs a draft model.

Methods, required fields and defaults come from `vllm/config/speculative.py` at
v0.30.0 — the flag is a single JSON blob (`--speculative-config`), and a typo in
it is otherwise silently ignored by vLLM, so recipes are validated on load:
unknown methods, a missing `num_speculative_tokens`, a draft-model method with no
`model`, or an MTP method *with* one all fail with the filename.

**MTP is only claimed where the checkpoint declares it.** `minimax-m3` and
`deepseek-v4.1-flash-max` ship next-token heads (`num_nextn_predict_layers` of 1
and 3 respectively) and have `[speculative]` set accordingly. Qwen3.8, Kimi K3
and MiMo declare none, despite vLLM having method names that look applicable, so
they get nothing — use `ngram` or a draft model there.

`bench` reports acceptance by diffing vLLM's `vllm:spec_decode_num_*` counters
either side of the run, since they are cumulative and would otherwise fold in
every earlier request. Below ~30% acceptance it says so — and that warning is not
theoretical. Measured on one box, `ngram ×4` against no speculation at all:

| workload | acceptance | decode | vs baseline |
|---|---|---|---|
| echo-heavy (repeat a function) | 76% | 268 tok/s | **1.85× faster** |
| *none* | — | *145 tok/s* | *baseline* |
| open-ended (write an essay) | 12–19% | 79 tok/s | **1.84× slower** |

Same hardware, same server, same flag — only the prompt differs. `ngram` drafts
by matching repeated n-grams from the context, so it wins when the output echoes
the input (code, templates, RAG) and loses badly when there is nothing to match.
Measure before enabling it. Full numbers in [METHOD §7](docs/METHOD.md).

## Accounting

`gpuctl ledger` keeps a running account of every box rented — whether it ever
served, how long it billed, and what that cost.

```
$ gpuctl ledger
│ 50546033 │ llama70b    │ 2x RTX 5090        │ 57m35s │ served       │ 0.993 │ $0.95 │
│ 52523991 │ qwen3.8-27b │ 2x RTX 5090        │ 1h16m  │ never served │ 0.985 │ $1.25 │
…
 instances                6 rented — 2 served, 4 never did  (33% success)
 total spend              $3.67
   on boxes that served   $1.57
   on boxes that did not  $2.10  (57% of spend)
 cost per working box     $1.84

Vast credit remaining $20.79 of $25.00 added → $4.21 actually spent
```

`--json` for scripting, `--limit N` for the most recent few.

**"Cost per working box" is the number that matters.** It divides *all* spend by
the boxes that actually served, so failed rentals are priced in — a marketplace
of independent hosts produces plenty of them.

Cost is an estimate: billable hours × the rate agreed at launch. Vast exposes no
per-instance charge rows (its invoice feed carries payments and aggregated
billing), so there is nothing authoritative to read back per contract. Instead
the *total* is reconciled against the account balance, which Vast will confirm —
in the run above the estimate came in $0.54 under, because Vast bills storage
separately and keeps charging for disk on stopped instances.

Two things the accounting needed fixing for:

- **The cost clock never stopped.** `accrued_cost()` was `now - created_at` with
  no upper bound, so a box that ran 34 minutes reported **$353** of spend two
  weeks later. It now clamps at teardown and freezes the final figure.
- **Teardown erased the evidence of success.** `unlink_opencode` clears
  `linked_at`, since that means *currently* linked — which left no record that a
  box had ever served. `served_at` is now recorded on the first successful probe
  and never cleared, with `notes["linked_model_id"]` as the witness for records
  written before it existed.

## Catching a hang

A vLLM process can load its weights and then wedge: container `running`, Vast
reporting `status_msg: "success"`, GPU idle, nothing bound to the port. Left
alone it bills until the TTL. `gpuctl` calls this the **`stalled`** phase.

```
$ gpuctl ps
│ 52523991 │ qwen3.8-27b │ 2x RTX 5090 │ stalled │ 1h15m │ $1.25 │ … │ no progress for 12m;
│          │             │             │         │       │       │   │ container log not growing either

1 deployment(s) billing with no prospect of serving (52523991) — burning $0.99/hr.
`gpuctl logs <id>` to see why · `gpuctl down <id>` to stop it · `gpuctl reap --stalled` for all of them
```

Detection needs two points in time, so the progress marker is **persisted on
the deployment** — consecutive runs of *any* command supply those points, which
matters because the failure happens when no `watch` is running. `watch` stops on
a stall rather than waiting forever (`--on-stall destroy` to tear down
unattended), and `reap --stalled` is the cron-safe sweep.

Two traps, both found against a genuinely hung instance rather than reasoned
about:

- **`gpu_util` / `cpu_util` / `mem_usage` are not progress.** Vast caches that
  telemetry and refreshes it on its own schedule. On the hung box they sat
  frozen for a minute and then jumped — counting that as progress resets the
  stall clock forever. They are excluded from the marker. (Vast also reported
  `gpu_util` 49% while `nvidia-smi` on the box said 0%.)
- **`status_msg` is progress only while `loading`.** It streams real docker
  layer progress during an image pull, but once running it is a static banner
  that Vast occasionally rewrites (observed dropping a `/ssh` suffix). So it
  counts during `loading` and is ignored afterwards.

**Provisioning trouble shortens the clock, it does not condemn.** Vast surfaces
its own setup failures through `status_msg` — a real example being
`curl: (6) Could not resolve host: cloud.vast.ai`, meaning the machine's
container DNS failed, so it could not reach HuggingFace either. An earlier
version of this treated such signatures as terminal; testing against a live host
that emitted exactly that showed it **recovered on its own and went on to pull
the image**, so condemning it would have destroyed a working box. A match now
just lowers the stall threshold from 30 minutes to 8, which costs nothing when
the blip resolves and catches a genuinely stuck host quickly. Matching stays
narrow — `curl`'s wording is `Could not resolve host: <h>` while `apt`'s is
`Could not resolve '<h>'`, and only the former is treated as a signal.

What is left — `actual_status`, `disk_usage`, and the **container log** — is
honest. The log is the deciding signal once the container is up, since a working
vLLM always writes to it. It is fetched only once a stall is already suspected
(past half the threshold) and no more than every `LOG_CHECK_INTERVAL`, so a
tight watch loop does not pay for it on every poll. A first log measurement is
treated as a baseline, never as evidence.

## Install

```bash
uv venv --python 3.11
uv pip install -e .
export VAST_API_KEY=...        # or: uv run gpuctl set-key <key>
uv run gpuctl doctor
```

Add your SSH public key at <https://cloud.vast.ai/manage-keys/> before renting —
keys only attach to *new* instances.

## Use

```bash
uv run gpuctl models                  # what can I serve, and what VRAM does it need
uv run gpuctl plan                    # cheapest offer that fits each model
uv run gpuctl plan llama70b -n 10     # alternatives for one model
uv run gpuctl launch llama70b         # rent the cheapest fit, boot, wire into opencode
uv run gpuctl ps                      # phase + spend so far
uv run gpuctl bench                   # measured tok/s vs the doc's estimate
uv run gpuctl down                    # stop the meter, unlink from opencode
```

`launch` picks hardware from the model: parallelism from the offer's GPU count
(respecting vLLM's TP divisibility rule), context from what the VRAM allows,
disk from the weight size. `up <recipe>` still runs the fixed presets.

### Choosing the host

By default `up` and `launch` take the cheapest offer. `--choose` lists the
cheapest few instead and lets you pick, with a warning column for the traps that
have actually cost money here:

```
$ gpuctl up build-a --choose
┃ # ┃ offer    ┃ gpu         ┃  $/hr ┃  $3h ┃  rel. ┃ net ↓ ┃ disk ┃ location   ┃ notes
│ 1 │ 48372898 │ 2x RTX 3090 │ 0.324 │ 0.97 │ 99.3% │   731 │ 612G │ Hebei, CN  │ CN: HuggingFace often throttled
│ 2 │ 11997120 │ 2x RTX 3090 │ 0.423 │ 1.27 │ 99.8% │   162 │ 533G │ Quebec, CA │ slow net 162Mbps (~33m pull); CUDA 12.2, no forward compat → error 804 risk
│ 3 │ 44579222 │ 2x RTX 3090 │ 0.501 │ 1.50 │ 98.5% │   754 │ 294G │ California │
```

`--choices N` sets how many to list (default 5, max 10). The flags are:

| flag | why it matters |
|---|---|
| `CN: HuggingFace often throttled` | the box must pull tens of GB from HF |
| `slow net … (~Nm pull)` | download time estimated from the model's real weight size |
| `reliability …%` | below 97% |
| `CUDA …, no forward compat → error 804 risk` | a CUDA 13 image on an older driver, on a GPU that cannot use forward compatibility |

That last one keys on the **product line, not `compute_cap`** — forward
compatibility works on datacenter GPUs and not on GeForce or workstation parts,
and `compute_cap` cannot express that (a GeForce 3090 reports 860 while a
datacenter A100 reports 800).

Cheapest is always `#1`, so the flag costs nothing if you just want the cheapest.
In a script or CI without a terminal, `--choose` falls back to the cheapest
rather than hanging on stdin.

Useful guards: `--min-tokps 25` skips offers that fit but are too slow to use,
`--exclude-geo ", CN"` avoids hosts that cannot reach HuggingFace, and `--ttl`
sets the auto-destroy deadline.

`gpuctl up` prints a spend plan and waits for confirmation before renting
anything. Then it watches the instance through its phases and, on
`serving`, writes the provider into `~/.config/opencode/opencode.json`:

```
pending → loading → running → serving → linked
```

## Recipes

Recipes are **data, not code** — one TOML file each, read at runtime:

```
src/gpuctl/recipes.d/        shipped with the package
~/.config/gpuctl/recipes/    yours; same filename replaces a builtin
$GPUCTL_RECIPES_DIR          one or more extra dirs (os.pathsep-separated)
```

Later directories win, so dropping `build-a.toml` in your own directory
overrides the shipped one, and `my-rig.toml` adds `gpuctl up my-rig`.
`gpuctl recipes --paths` prints the live search path; `--show <key>` prints one
file verbatim.

```toml
# ~/.config/gpuctl/recipes/dual-5090.toml
title      = "2x RTX 5090 — measured 60 tok/s on 70B"
gpu_name   = "RTX 5090"          # must match Vast's catalogue; see `gpuctl gpus`
num_gpus   = 2
model_key  = "llama70b"          # inherits the HF id AND the tool-call parser
disk_gb    = 110
max_dph    = 1.30
est_tokps  = "~60 (measured)"
vllm_args  = ["--tensor-parallel-size", "2", "--max-model-len", "32768"]
```

Frontier-model recipes take their flags from the **official vLLM recipes**
(`recipes.vllm.ai/<org>/<model>`) rather than from guesswork — including the
mandatory ones that are easy to miss, like MiniMax-M3's `--block-size 128` and
DeepSeek V4.1's `--tokenizer-mode deepseek_v41`.

Reasoning effort (`xhigh`, max) is **not a serve flag** — it is a per-request
`chat_template_kwargs` value, pinned server-wide here via
`--default-chat-template-kwargs`. Two models need a non-default container:
Kimi K3 ships as `vllm/vllm-openai:kimi-k3`, and DeepSeek V4.1 Flash needs
vLLM ≥ 0.30 (`DeepseekV41ForCausalLM` is not registered in 0.29), so it pins
`:nightly`. `gpuctl up` highlights a non-default image in the spend plan.

`model_key` points at the model catalogue (`gpuctl models`) so a recipe inherits
the HuggingFace id and — importantly — the right `--tool-call-parser`. Set
`model` and `tool_parser` directly instead for anything not in the catalogue.
Files are validated on load: unknown fields, wrong types and unknown model keys
fail with the filename and the offending field rather than surfacing later as a
malformed Vast query.

Each recipe is one configuration worth measuring before buying it
([docs/METHOD.md §8](docs/METHOD.md)). `est tok/s` is the *prediction*;
`gpuctl bench` produces the measurement to check it against.

| key | hardware | model | doc |
|---|---|---|---|
| `smoke` | 1× RTX 3090 | Qwen2.5-7B-AWQ | pipeline test, pennies |
| `qwen3.8-27b` | 2× RTX 5090 | Qwen3.8-27B-FP8 | ~$1.0/hr — frontier reasoning, cheap |
| `qwen4-35b-a3b` | 1× RTX PRO 6000 96 GB | Qwen4-35B-A3B-FP8 | ~$1.3/hr, 1M-token context, needs the `:qwen4` image — [Quick start](#quick-start) |
| `mimo-v2.6-pro` | 8× H200 | MiMo-V2.6-Pro-RL | ~$48/hr |
| `minimax-m3` | 8× H200 | MiniMax-M3 | ~$49/hr |
| `deepseek-v4.1-flash-max` | 8× H200 | DeepSeek-V4.1-Flash | ~$48/hr, needs a nightly image |
| `kimi-k3-max` | 8× B300 | Kimi-K3 | ~$86/hr |
| `build-a` | 2× RTX 3090, TP=2 | Llama-3.3-70B-AWQ | METHOD §8 |
| `build-b` | 2× RTX 4090, TP=2 | Llama-3.3-70B-AWQ | METHOD §8 |
| `build-f` | 4× RTX 3090, TP=4 | Llama-3.3-70B-AWQ | METHOD §8 |
| `a6000` | 1× RTX A6000 48 GB | Llama-3.3-70B-AWQ | METHOD §3 |
| `pro6000` | 1× RTX PRO 6000 96 GB | gpt-oss-120b | METHOD §6 |
| `qwen-image-edit` | 1× A100 80 GB | Qwen-Image-Edit-2511 | [Image editing](#image-editing) |

Override anything: `gpuctl up build-a --model <hf-id> --ttl 1 --max-dph 0.55`.

## Image editing

`qwen-image-edit` serves an image model, not a chat model. It runs
[vLLM-Omni](https://docs.vllm.ai/projects/vllm-omni/) (`vllm serve … --omni`)
from the `vllm/vllm-omni:v0.34.0` image, and the model answers on
`/v1/images/edits`.

```bash
gpuctl up qwen-image-edit --ttl 2
gpuctl edit photo.png "replace the sky with a sunset"            # → photo.edited.png
gpuctl edit room.png "put this lamp on the desk" --with lamp.png --seed 7
```

A recipe declares this with `kind = "image-edit"`. The kind changes four things:

- The onstart script adds `--omni`. vLLM-Omni takes over `vllm serve` only
  when that flag is on the command line.
- The box is never linked into opencode, Conductor or `bench`. Those all need
  a chat model.
- `tool_parser` and `[speculative]` are rejected when the recipe loads. Both
  are LLM-only flags that would fail at boot, after the image pull is paid for.
- `watch` stops at `serving`. TTL enforcement then depends on `gpuctl reap`
  running somewhere, for example from cron.

Readiness and auth need no special case. vLLM-Omni builds on upstream vLLM's
`build_app`, so `VLLM_API_KEY` guards every `/v1/*` route. Its own `/v1/models`
lists the diffusion model as soon as it can take requests. Both were checked in
the v0.34.0 source (`vllm_omni/entrypoints/openai/api_server.py`).

**Sizing.** The weights are 57.7 GB: a 40.9 GB transformer, a 16.6 GB
Qwen2.5-VL text encoder and the VAE. The vLLM-Omni recipe measured about
60 GiB peak at 1024×1024. That rules out 48 GB cards, so the recipe asks for
one card with at least 79,000 MiB. `Qwen/Qwen-Image-2.1` also edits, and peaks
at about 37 GB, so it would fit a 48 GB card. It is under the non-commercial
Qwen Research licence, so it is not the default. Try it with
`--model Qwen/Qwen-Image-2.1`.

**Measured on 2026-12-03** on 1× A100 PCIE 80 GB in Luxembourg, $1.25/hr:

| metric | value |
|---|---|
| rented → serving | 5m51s (8 Gbps host; image pull, then 57.7 GB of weights) |
| one 1024×1024 edit, 40 steps, CFG 4.0 | 76 s, warm and cold alike |
| peak VRAM | 54.9 GiB (as reported by the server) |
| cost per edit | ~$0.026 |

`gpuctl edit` defaults to the model card's settings: 40 steps, true CFG 4.0
and a blank negative prompt. vLLM-Omni's Qwen pipelines apply CFG only when a
negative prompt is present. The endpoint takes multipart form data only; a
JSON body resets the connection. Output is never overwritten: a second run
writes `photo.edited-2.png`.

## Use a Vast model in Cline

Add `--cline` to configure Cline alongside OpenCode on the machine running
the extension. This supports the Cline 4.1.30 file layout on Linux and macOS.
Choose the command that matches where you are in the deployment process.

```bash
gpuctl up qwen3.8-27b --cline       # rent using a recipe
gpuctl launch llama70b --cline      # rent using the model planner
gpuctl watch 1234567 --cline        # wait for an existing rental
gpuctl link 1234567 --cline         # configure an already serving deployment
```

Once the chat server answers, gpuctl uses the same endpoint, serving key,
model ID and token limits for OpenCode and for Cline’s OpenAI Compatible
provider in both Plan and Act. No background watcher is required. With
`--no-watch`, run `gpuctl watch ID --cline` later to finish linking.

`gpuctl unlink ID` restores Cline and removes the OpenCode provider while
leaving the rental running. `gpuctl down ID` also destroys the rental.
`gpuctl reap` performs the same cleanup when it destroys an expired instance.
Set `GPUCTL_CLINE_DIR` to override `~/.cline/data`. The deployment remembers
the directory for cleanup. Only one instance can own the Cline link at a time.

Close Cline before switching providers to avoid concurrent settings writes.
Reopen it or run **Developer: Reload Window** in VS Code after linking or
unlinking. Check the selected model before sending repository content.
The companion reads OpenCode locally and makes no network requests.

### Standalone Cline commands

For a separate Cline installation with access to the OpenCode JSON file,
`gpuctl-cline watch ID` follows the provider until it changes, disappears,
or you press Ctrl+C. Alternatively, use `gpuctl-cline link ID` and
`gpuctl-cline unlink ID` manually. The latter also recovers an interrupted
restore. These commands accept `--opencode PATH` and `--data-dir PATH`.
Use either the native flag or a standalone watcher for a given deployment.

The integration updates `globalState.json`, `secrets.json`,
`settings/providers.json` and `settings/models.json`. It keeps replaced fields
and serving credentials in a private (0600) `.gpuctl-cline.json` in the data
directory until unlink. Keep this file private. If you manually change the
endpoint during a session, re-enter credentials for the new host.

## SSH tunnel

Vast publishes the vLLM port as plain HTTP on a public IP. The serving key,
your prompts and the replies cross the internet unencrypted, and nothing
proves a reply came from your box, which matters for an agent that runs the
tool calls it is sent. `--tunnel` sends that traffic over SSH instead.

```bash
gpuctl up qwen3.8-27b --tunnel --cline   # tunnel from the start
gpuctl launch llama70b --tunnel          # same, using the model planner
gpuctl watch 1234567 --tunnel            # an existing rental, serving or not
gpuctl link 1234567 --tunnel             # move a serving deployment onto one
```

OpenCode gets `http://127.0.0.1:8000/v1` as its `baseURL`. So does Cline, if
`--cline` is given or Cline is already linked to that deployment. The local
port is the container port when it is free, otherwise any free port.

- **The key stays off the public port.** `up --tunnel` and `launch --tunnel`
  record the choice at rent time and the tunnel opens as soon as the container
  has sshd, so the first readiness probe already goes through it. From then on
  `ps`, `watch`, `bench` and `link` all use the tunnel. `watch --tunnel` or
  `link --tunnel` on a deployment that was already probed publicly cannot take
  that back.
- **It outlives the command.** A detached supervisor (`python -m
  gpuctl.tunnel`) holds the connection and reconnects when it drops. Killing
  the ssh process on a live box, it was forwarding again in 7 seconds. It
  exits once the deployment is no longer tracked.
- **No fallback.** If the tunnel is down, nothing is probed: `ps` shows
  `ssh tunnel is down` and `gpuctl link ID` reopens it and rewrites both
  clients. A box that has already served is not called stalled meanwhile.
- **`unlink`, `down` and `reap` close it.** After `unlink`, a plain
  `gpuctl link` goes back to the public address.

Once chosen, the tunnel sticks: a later `watch` or `link` uses it without the
flag, so `up --tunnel --no-watch` works. `watch --tunnel` on a deployment that
is already linked at its public address links it again at the local one.

**SSH keys.** Vast installs your account's keys at rent time, but that key is
often on another machine. When the box refuses every key this machine offers,
gpuctl attaches a local public key (`id_ed25519`, `id_ecdsa` or `id_rsa`, in
that order) to that one instance, not to the account, and sends it without its
comment. Set `GPUCTL_SSH_KEY` to a private key to choose which one.

**What it does not fix.** The public port stays open on Vast's side, guarded
only by the serving key. The host key is trusted on first use and pinned per
deployment in gpuctl's state directory; nothing verifies it the first time.
On hosts without a direct SSH port the connection runs through Vast's SSH
proxy. And the machine's operator can read everything on the box either way.

## Share with another machine

`gpuctl share` prints one command that gives another machine its own tunnel
to a serving deployment. That machine needs `ssh` and nothing else: no
gpuctl, no Vast account, no key of its own.

```bash
gpuctl share 1234567                   # one line to paste on the other machine
gpuctl share 1234567 --cline           # ...which also configures Cline there
gpuctl share 1234567 --cline --script | ssh laptop bash    # or run it there directly
gpuctl share 1234567 --revoke          # take every shared key back
```

Run there, the command opens `http://127.0.0.1:8000/v1` and prints the model
id. With `--cline` it also points Cline's Plan and Act at it, using the same
code as `gpuctl-cline` (so it needs `python3`, and Cline should be closed while
it runs). Everything lands in `~/.gpuctl-share/<id>/` on that machine:

```bash
GPUCTL_LOCAL_PORT=8001 <the command>   # port 8000 is taken there
~/.gpuctl-share/1234567/share up       # reopen the tunnel after it drops
~/.gpuctl-share/1234567/share down     # close it, restore Cline, remove the files
```

`--local-port` sets the default port at the time the command is generated.
`--script` prints the readable script instead of the gzip+base64 one-liner.

- **The command is a credential.** It carries a new SSH private key and the
  serving key. Send it over a private channel. It goes to stdout alone, the
  notes go to stderr, so it can be piped or redirected to a `0600` file.
- **The key can only forward the model port.** Each `share` mints a fresh
  ed25519 key and attaches it to that one instance with
  `restrict,port-forwarding,permitopen="localhost:8000",command="/bin/false"`.
  Checked on a live box: the tunnel works, while a remote command, a shell and
  a forward to any other port are refused. This machine's own key never leaves.
- **The host key travels with it.** The other machine gets the host key this
  machine's tunnel pinned (or one fetched with `ssh-keyscan` when there is no
  tunnel) and connects with `StrictHostKeyChecking=yes`.
- **It ends with the instance.** `down` and `reap` destroy the box and the key
  with it. `--revoke` detaches the shared keys sooner: Vast rewrites the box's
  `authorized_keys` within a minute, and a tunnel that is already open stays up
  until it drops.
- **`--revoke` does not change the serving key.** That key still opens the
  instance's public port (see [SSH tunnel](#ssh-tunnel)), so someone who was given the command can
  keep using the model over plain HTTP until the instance is destroyed.
- **No supervisor on the other side.** The tunnel is a single backgrounded
  `ssh`; if it drops, `share up` reopens it.

## How the opencode wiring works

opencode's provider schema takes an `npm` adapter plus a `baseURL`, which is
the same shape as the local MLX/llama.cpp providers already in your config. A
linked instance shows up as:

```json
"provider": {
  "vast-1234567": {
    "npm": "@ai-sdk/openai-compatible",
    "name": "Vast 2x RTX 3090 (1234567)",
    "options": {
      "baseURL": "http://1.2.3.4:40021/v1",
      "apiKey": "sk-vast-…",
      "headerTimeout": 900000,
      "chunkTimeout": 300000
    },
    "models": { "llama-3.3-70b-instruct-awq": { "tool_call": true, "limit": { … } } }
  }
}
```

The model id **and the context window** are read back from the instance's own
`/v1/models` rather than assumed. vLLM puts the length it actually booted with on
each model card, which is the only figure that accounts for what fit on the GPU
after the KV cache was allocated — it will happily start with less than the
recipe requested. `gpuctl link` says where the number came from:

```
linked vast-123 → ~/.config/opencode/opencode.json
context 131,072 tokens (max output 65,536) — reported by the server
```

When the server does not say, it is derived rather than defaulted, in this order:

1. **the server's own `max_model_len`** — what actually fit
2. **the smaller of** the recipe's `--max-model-len` and **what this GPU can hold
   for this model**: `(VRAM × 0.92 − weights − activations) ÷ KV-bytes-per-token`,
   halving KV per token when the recipe passes `--kv-cache-dtype fp8`
3. a conservative 32,768, *labelled as such* so it is not mistaken for a measurement

and the result is capped at the model's architectural maximum. `--max-model-len
auto` (which `mimo-v2.6-pro` uses) is correctly treated as "no number given"
rather than silently becoming the default.

The **output** budget is derived too. A reasoning model can spend its entire
allowance thinking — Qwen3.8 used 100% of a 400-token budget before answering —
so those get half the context (capped at 64k) against a quarter (capped at 32k)
for everything else.

This caught a real bug the moment it ran: the `a6000` recipe asked for 28,672
tokens on a card that holds 48 GiB. After 37.1 GiB of weights there is ~5 GiB of
KV left, which is ~16.6k tokens at fp16 — so vLLM would have refused to start.
The recipe now passes `--kv-cache-dtype fp8`, doubling capacity to ~33k. The config file is backed up (`opencode.<epoch>.bak`) before every
edit, and only providers prefixed `vast-` are ever touched. A config that
isn't plain JSON is refused rather than rewritten.

## Layout

| file | role |
|---|---|
| `vast.py` | Vast REST client (`/bundles/`, `/asks/{id}/`, `/instances/`) |
| `models.py` | model catalogue + VRAM/KV/TP arithmetic |
| `planner.py` | fits models to live offers, cheapest first |
| `recipes.py` | TOML recipe loader, merge order and validation |
| `recipes.d/*.toml` | the shipped recipes themselves |
| `provision.py` | offer search, port/env mapping, vLLM onstart script |
| `track.py` | phase state machine, cost accounting, link/unlink |
| `health.py` | `/v1/models` readiness probe |
| `images.py` | `/v1/images/edits` client for image-edit recipes |
| `opencode.py` | safe merge into opencode's config |
| `cline.py` | Cline provider and model settings, backup and restoration |
| `share.py` | The command `gpuctl share` prints: restricted key, tunnel and Cline setup for another machine |
| `tunnel.py` | SSH tunnel to the box: supervisor, key attach, localhost endpoint |
| `conductor.py` | comment-preserving edits to Conductor's settings.toml |
| `state.py` | local record of intent: TTL, serving key, what we edited |

## Measured results (2026-09-10)

**Llama 3.3 70B AWQ, 2x RTX 5090 (TP=2, 32k ctx), $0.99/hr, Taiwan:**

| metric | value |
|---|---|
| decode | **60.6 tok/s** (verified over 128/256/512-token runs, server-reported token counts) |
| TTFT | ~500 ms |
| ITL / TPOT | 17 ms |
| doc §2 model predicted | ~29 tok/s |

Two things this settles:

- **`awq_marlin` engages** on current hardware. The log says
  `Using MarlinLinearKernel for AutoAWQMarlinLinearMethod`, on Blackwell (sm_120).
- **The conventional 40% TP=2 efficiency figure is far too harsh.** Back-solving from 60.6 tok/s
  gives 67-84% depending on whether you use spec or Vast-measured bandwidth.
  Whether Ampere reaches the same is a separate measurement — `gpuctl launch
  llama70b --offer <a 3090 box>` answers it.

## Serving gotchas (found the hard way, verified live 2026-09-10)

These cost real debugging time, so they are written down:

- **A vLLM server is not agent-ready just because `/v1/models` answers.**
  Function calling requires BOTH `--enable-auto-tool-choice` and a matching
  `--tool-call-parser`; without them opencode fails on its first request with
  `"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser
  to be set`. Every model and recipe now carries its parser, and
  `health.tool_call_smoke()` asserts a real `tool_calls` response before we call
  anything ready. Parser names move between releases — get them from
  `vllm serve --help=all` (in 0.29 plain `--help` is an 80-line summary that
  omits the flag entirely).
- **`vllm/vllm-openai:latest` is CUDA 13.** Its NVIDIA forward-compatibility
  libraries only work on *datacenter* GPUs, so a GeForce host on an older driver
  dies with `CUDA error 804: forward compatibility was attempted on non
  supported HW` — while Vast happily reports the instance as `running` with
  `status_msg: "success"`. Recipes now require `cuda_max_good >= 13.0`.
- **Cheap hardware that "fits" often cannot run the kernels.** AWQ Marlin and
  bf16 need sm_80+, MXFP4 needs sm_90+. Without a compute-capability filter the
  planner happily recommends a Tesla P40.

- **`gpu_name` must contain spaces, not underscores.** `{"eq": "RTX_3090"}`
  returns *zero offers with HTTP 200* — no error, just silence. The underscore
  form is a CLI shell-quoting convention; Vast's own API docs example
  (`["RTX_4090","RTX_3090"]`) is misleading. `gpuctl` now resolves every name
  against `/gpu_names/unique/` and raises with suggestions rather than
  returning an empty list.
- **`GET /api/v0/instances/` is retired** — HTTP 410 `deprecated_endpoint`.
  Listing moved to `/api/v1/instances/`. Single-instance `GET`, `PUT /asks/{id}/`
  (create), `DELETE /instances/{id}/` and `request_logs` are all still v0.
- **The API rate-limits bursts** (HTTP 429, ~5 requests/window) and returns a
  `retry_after`. The client honours it with exponential-backoff fallback;
  without this, a multi-config search or a tight `watch` trips it.
- **GPU names are more specific than you expect.** There is no `RTX PRO 6000` —
  it is `RTX PRO 6000 WS` / `S` / `Max-Q`. Check with `gpuctl gpus -f 6000`.

## Conductor

[Conductor](https://conductor.build) runs OpenCode as a harness and *"asks
OpenCode for the models available to your provider configuration"* — so a
deployment gpuctl has linked into `opencode.json` already shows up in
Conductor's model picker. What remains is telling Conductor to use it:

```bash
uv run gpuctl launch llama70b --conductor   # set it once the box is serving
uv run gpuctl conductor                    # show current settings + liveness
uv run gpuctl conductor set 50546033        # point it at a linked deployment
uv run gpuctl conductor set --review        # also set the code-review model
uv run gpuctl conductor revert              # put back what was there before
```

`--conductor` sets **both** defaults: opencode's own `model` and Conductor's
`models.default`. Conductor delegates model choice to opencode, so setting only
the latter leaves opencode still configured for whatever it was on before.

It also works on `up`, `watch` and `link`. `gpuctl down` reverts automatically —
restoring *your* original model, not an earlier one of ours — so Conductor is
never left pointing at a destroyed instance, and `gpuctl conductor` flags it
loudly if something else left it that way.

`--conductor` sets three things, because two of them are traps:

| setting | why |
|---|---|
| `models.default` | the model new chats use |
| `models.visible_provider_models` | what the **model switcher lists** — without it the model is configured but unlistable |
| `opencode_executable_path` | which opencode binary Conductor drives |

**The executable path is the one that produces a baffling error.** Conductor
ships its own opencode, which runs with its own data directory and therefore
never reads `~/.config/opencode/opencode.json`. Selecting a gpuctl model then
fails with:

```
Error: OpenCode did not load the model "vast-…/…" within 15s. The provider's
model catalog may still be loading, or its credentials may be missing …
```

The message points at authentication, but nothing is unauthenticated — Conductor
is asking a *different* opencode about a provider it has never heard of. Its own
discovery cache shows it plainly: keyed by opencode binary, the bundled one
reports 9 models with no `vast-` or `omlx` entries, while `/opt/homebrew/bin/opencode`
reports 10 including both. gpuctl now sets `opencode_executable_path` to whatever
`which opencode` finds, and **does not revert it on teardown** — it is a global
"use my opencode" choice, correct regardless of what is running. If you have
already set it to something else, gpuctl says so rather than overwriting.

`visible_provider_models` is typed in Conductor's schema as a bare string with no
description. The format below was read off a real value Conductor itself wrote,
not guessed — a JSON-encoded map of harness to `"<harness>:<provider>/<model>"`:

```json
{"claude":[],"codex":[],"cursor":[],"opencode":["opencode:vast-1/Qwen3.8-27B-FP8"],"pi":[]}
```

gpuctl merges into it and leaves the other harnesses untouched.

The written value is the provider-qualified id Conductor expects, which is the
same one opencode uses:

```toml
[models]
default = "vast-50546033/llama-3.3-70b-instruct-awq"
```

**On editing someone else's config file.** `tomllib` is read-only, and
re-serialising with a TOML writer would discard the comments, key order and
quoting style of a file you maintain by hand. So gpuctl makes a surgical
single-line edit to the text, preserving standalone *and* inline comments, then
verifies the result by re-parsing it and diffing against the expected document —
if anything but the requested key moved, the write is abandoned. Only
`models.default` and `models.review` are ever touched, a `.bak` is written
first, and a key that did not exist before is *removed* on revert rather than
blanked. Pass `--settings .conductor/settings.toml` to target a project's
committed defaults instead of your personal ones.

## Tests

```bash
uv run --group dev pytest        # 64 tests, no network, ~0.15s
```

The suite stubs out the readiness probe globally, so nothing reaches the network
and no test touches your real opencode config, state or recipe directories.

## Notes

- Vast injects sshd into any image, so `vllm/vllm-openai:latest` works with
  `runtype: ssh` — you get both the server and a shell.
- Container ports are requested through the env map (`"-p 8000:8000": "1"`)
  and land on a *random* external port; `gpuctl` reads the real mapping out of
  the instance's `ports` field.
- The serving key is passed as `$VLLM_API_KEY` and referenced by name in the
  onstart script, so the secret is not stored in Vast's onstart text.
- Gated models need `--hf-token` (or `HF_TOKEN`).
- GPU names differ by host. If a search comes back empty, check the exact
  string with `gpuctl gpus -f 6000`.
