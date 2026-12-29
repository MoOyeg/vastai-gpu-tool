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
uv run gpuctl up qwen4-35b-a3b --cline --ttl 3
```

```
rented instance 1234567 (1x RTX PRO 6000 WS) at $1.37/hr
auto-destroy deadline: 14:31:03
opencode configured → provider vast-1234567 in ~/.config/opencode/opencode.json
context 1,048,576 tokens (max output 65,536) — reported by the server
Cline Plan and Act configured in ~/.cline/data. Reload Cline.
```

OpenCode is always configured. `--cline` adds Cline's Plan and Act with the
same endpoint, serving key and token limits. Both get
`http://127.0.0.1:8000/v1`: the model server listens only on the box's
loopback and is reached through an SSH tunnel, so no model port is published.
Five runs in December 2026 took 14 to 34 minutes from rent to serving, mostly
the image pull and the 57 GB weight download, at $1.17 to $1.38 an hour.

```bash
# 2. Give a second machine its own access for eight hours.
uv run gpuctl share 1234567 --name laptop --base64 --cline
```

`--base64` prints one line, `echo … | base64 --decode | gunzip | bash`. Send
it to the other machine over a private channel and paste it into a terminal
there, with Cline closed. It opens the same `http://127.0.0.1:8000/v1` and
configures that machine's Cline. The other machine needs `bash`, `base64`,
`gunzip` and `ssh` (and `python3` for `--cline`), and neither gpuctl nor a
Vast account.

The line carries the share's credentials and Base64 hides nothing, so treat it
like a password. They are an SSH key and a model token of the share's own,
neither of them yours, and both stop working when the share expires or is
revoked. If the other machine is an ssh host of yours, `--to HOST` in place of
`--base64` runs the setup there directly and prints nothing. See
[Share with another machine](#share-with-another-machine) for the other ways
to deliver a share and for what has been tested.

```bash
# 3. When you are done.
uv run gpuctl share 1234567 --revoke laptop   # end that share now
uv run gpuctl down 1234567                    # stop the meter, restore OpenCode and Cline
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

vLLM speaks plain HTTP, so gpuctl does not put it on the internet. The server
binds `127.0.0.1` inside the container, no port is requested for it, and this
machine reaches it through an SSH tunnel. `up` and `launch` do this for every
rental; `--tunnel` is still accepted and changes nothing.

```bash
gpuctl up qwen3.8-27b --cline     # the tunnel opens as soon as the container has sshd
gpuctl watch 1234567              # reopens a tunnel that is down, then follows the deployment
gpuctl link 1234567               # same, and rewrites OpenCode (and Cline, if it is linked)
```

OpenCode gets `http://127.0.0.1:8000/v1` as its `baseURL`. So does Cline, if
`--cline` is given or Cline is already linked to that deployment. The local
port is the container port when it is free, otherwise any free port.

- **Nothing is probed over the network.** The first readiness probe, `ps`,
  `watch`, `bench` and `link` all go through the tunnel.
- **It outlives the command.** A detached supervisor (`python -m
  gpuctl.tunnel`) holds the connection and reconnects when it drops. Killing
  the ssh process on a live box, it was forwarding again in 7 seconds. It
  exits once the deployment is no longer tracked.
- **No fallback.** If the tunnel is down, nothing is probed: `ps` shows
  `ssh tunnel is down`, and `gpuctl watch ID` or `gpuctl link ID` reopens it.
  A box that has already served is not called stalled meanwhile.
- **`unlink`, `down` and `reap` close it.** `unlink` keeps the pinned host
  key, so a later `link` reaches the same box or nothing. `down` and `reap`
  drop the pin with the instance.

**SSH keys.** Vast installs your account's keys at rent time, but that key is
often on another machine. When the box refuses every key this machine offers,
gpuctl attaches a local public key (`id_ed25519`, `id_ecdsa` or `id_rsa`, in
that order) to that one instance, not to the account, and sends it without its
comment. Set `GPUCTL_SSH_KEY` to a private key to choose which one.

**Host key.** The onstart script prints the box's SSH host keys into the
container log, on lines marked `[gpuctl] hostkey`. Before the first connection
gpuctl reads that log through Vast's API and pins those keys in a
per-deployment `known_hosts` in its state directory, so ssh runs with
`StrictHostKeyChecking=yes` from the first packet:

```
ssh host key pinned from the instance's own log, read through Vast's API: ssh-ed25519 SHA256:…
```

Only the first such lines of a log seen from its beginning count, fetched
over HTTPS: they are written before the model server exists, so nothing a
request gets logged can add a key. If the log has no such lines yet, or has
grown past the 4,000 lines gpuctl asks for, it falls back to trust on first
use and says so in yellow, with the fingerprint; `GPUCTL_HOST_KEY=first-use` chooses
that outright. Either way the key is pinned from then on, `ssh-keyscan` is
never used, and a different key later stops the connection and prints the
pinned fingerprints. gpuctl never replaces a pin by itself.

**What it does not fix.** The log check trusts Vast's API and log storage. It
guards against someone on the network path, not against Vast or the machine's
operator, who can read everything on the box either way. On hosts without a
direct SSH port the connection runs through Vast's SSH proxy.

## Share with another machine

`gpuctl share` gives another machine its own way to a serving deployment.
That machine needs `ssh` and nothing else: no gpuctl, no Vast account, no key
of its own.

> **Status.** This design passes the local test suite and has passed its live
> acceptance plan on rented instances (2026-12-29: the full plan by hand on
> one RTX 3090 host, then the automated part on a second rental). Two
> rentals of one recipe are not every host:
> [docs/LIVE_VALIDATION.md](docs/LIVE_VALIDATION.md) lists what that run
> covered, what it found, and what it did not exercise.

```bash
gpuctl share 1234567 --name laptop --ttl 8h --base64  # one line to paste on the other machine
gpuctl share 1234567 --name laptop --to laptop --cline   # or install it there over ssh
gpuctl share 1234567 --name desktop --ttl 7d --output ./share.sh   # or a 0600 file
gpuctl share 1234567 --list                          # id, name, created, expires, status, last used
gpuctl share 1234567 --list --json
gpuctl share 1234567 --status                        # health of sharing on this box; changes nothing
gpuctl share 1234567 --revoke laptop                 # by name or id
gpuctl share 1234567 --revoke-all                    # plain --revoke still means this
gpuctl share 1234567 --rotate laptop                 # revoke it and issue a replacement
```

**Sharing by copy and paste.** If the two machines cannot SSH to each other,
run the `--base64` example above on the owner machine. This is also the default
when you omit delivery options. Add `--cline` if the recipient uses Cline.
Send only the complete line from `echo` through `| bash` over a private channel.
Base64 is reversible and the line contains credentials. The recipient should
only run commands from a trusted sender.

Paste the line into a terminal on the recipient machine. It needs `base64`,
`gunzip`, `bash`, `ssh` and network access to the instance's share port.
Neither `gpuctl` nor a Vast account is needed there.

Run on the other machine, the command opens `http://127.0.0.1:8000/v1` and
prints the model id. With `--cline` it also points Cline's Plan and Act at it,
using the same code as `gpuctl-cline` (so it needs `python3`, and Cline should
be closed while it runs). Everything lands in `~/.gpuctl-share/<id>/` there,
directory `0700`, files `0600`. One home directory holds one share per
instance: running a second script for the same instance replaces the first.

```bash
GPUCTL_LOCAL_PORT=8001 <the command>   # port 8000 is taken there
~/.gpuctl-share/1234567/share up       # reopen the tunnel after it drops
~/.gpuctl-share/1234567/share down     # close it, restore Cline, remove the files
```

`--local-port` sets the default port when the command is generated. A share
lasts 8 hours unless `--ttl` says otherwise (`30m`, `8h`, `7d`; one minute to
a year); `--no-expiry` makes it last until revoked. `--max-concurrent`,
`--rpm` and `--max-requests` limit what one share may ask of the model; with
no `--max-concurrent`, a share may have 32 requests in flight.

### Security model

Each share is two credentials made for it alone, and neither is yours:

- **An ed25519 SSH key** that is accepted by one sshd, which gpuctl runs on
  the box for shares only. It can open one forward, to the gateway's port. It
  cannot run a command, forward to anything else, or make the box listen on a
  port or a Unix socket.
- **A random token** (`gps-…`, 256 bits). The box stores only its SHA-256.
  This machine stores neither the token nor the private key after handing
  them over.

Three things run on the box, all unpublished except the last:

| | listens on | reachable from outside |
|---|---|---|
| vLLM | `127.0.0.1:8000` | no |
| the gateway, `gate.py` | `127.0.0.1:8001` | no |
| the share sshd | `0.0.0.0:8003`, only while a tunnel share is live | yes, at the port Vast maps to it |

The gateway is one standard-library Python file that `share` copies to
`/opt/gpuctl` the first time. It accepts only `/v1/` paths, checks the token,
the expiry and the limits on every request, and forwards to vLLM with your
serving key, which never leaves the box.

**Your own access is not involved.** The share sshd is a second process with
its own configuration, host key and key file, all in `/opt/gpuctl`. gpuctl
does not read or write the container's `sshd_config` or root's
`authorized_keys` for a share, does not signal the sshd you connect to, and
does not attach a share's key at Vast. A share's key is not accepted by your
sshd, and your key is not accepted by the share sshd. Why this was chosen over
editing the container's sshd is in
[docs/GATEWAY.md](docs/GATEWAY.md#decision-a-dedicated-sshd-for-shares).

The share's script carries the share sshd's host key, and the other machine
connects with `StrictHostKeyChecking=yes` against that and nothing else.
This machine learns that key from the box over its own ssh session, so it is
as trustworthy as that session: `share` prints the fingerprint and says
whether your connection was checked against the Vast log or only trusted on
first use.

Checked against a local OpenSSH 8.7 server, not on a rented box: the tunnel
works; a remote command, a TTY, a forward to the model port or to any other
port, `localhost:8001` in place of `127.0.0.1:8001`, a listening TCP port and
a Unix socket on the box are all refused; and revoking a share ends its
connection while leaving another share's and the owner's running. The same
checks passed against OpenSSH 9.6 on a rented instance.

### Handing the command over

The command is a credential until it expires. In order of preference:

- **`--to HOST`** runs it on an ssh host of yours over ssh's stdin. Nothing is
  printed, written here, or put in an argument list or a shell history.
- **`--output FILE`** writes the script to a new `0600` file, atomically, and
  refuses to overwrite. Copy it over a private channel, run `bash FILE`, then
  delete both copies.
- **Printing** (`--base64` for the default one-liner, or `--script` for the readable form)
  puts it in your terminal scrollback, and pasting it puts it in that shell's
  history. gpuctl says so. The command goes to stdout alone and every note to
  stderr, so it can be piped.

If delivery fails or is interrupted, the share is revoked before the error is
reported. Tokens and keys are kept out of error messages and tracebacks.

### Expiry and revocation

Both happen on the box and need nothing from Vast.

**Expiry** is enforced with the box's clock, whether or not this machine is
on. The deadline is stored in UTC beside the token hash, so a restarted
gateway or container still knows it. Within about a second of it the gateway
refuses the token, cuts the share's open requests, takes its key out of the
share sshd's key file and ends its SSH connection. The next `gpuctl share`
command or `gpuctl reap` marks it expired in this machine's records.

**`--revoke`** is one request to the gateway. It reports a share revoked only
after the box has answered that the token is revoked and the key is out of
the key file; open requests and the share's SSH connection are cut in the
same step. Other shares and your own tunnel are not touched. If the box
cannot be reached or cannot finish, the command says which, exits 1 and
leaves the share listed as `revoking`; running it again finishes the job, and
revoking twice is harmless. When the last tunnel share ends, the share sshd
stops and nothing listens on its port. `down` and `reap` end every share with
the instance.

The revocation report shows interrupted requests per share and the total
SSH sessions ended on the instance once. With `--json`, the total is in
the top-level `ssh_sessions_ended` field.

`--list` asks the box, so it shows what the gateway will actually honour,
including a share this machine has lost track of. It never shows a token,
key or hash. Events (created, delivered, first use, expired, revoked) go to
`share-audit.log` in gpuctl's state directory and to `/opt/gpuctl/audit.log`
on the box, both `0600`, with ids, names and counts only.

### Checking on it

`gpuctl share ID --status` reads and reports; it attaches no key, installs
nothing, starts nothing and writes nothing, here or on the box.

```
$ gpuctl share 1234567 --status
┌───────────────────────┬─────────────────────────────────────────────────────────────────┐
│ gateway               │ running, protocol 1, build 97605a184461a38d                     │
│ share sshd            │ running                                                         │
│ in use now            │ 1 ssh connection(s), 0 request(s) in flight                     │
│ shares on the box     │ 2 active, 1 expired, 3 revoked                                  │
│ shares recorded here  │ 2 active, 1 expired, 3 revoked                                  │
│ pending revocations   │ none                                                            │
│ records match the box │ yes                                                             │
│ rental                │ model on loopback: yes; share port: yes; public port: no        │
│ legacy                │ 0 share(s) holding your serving key, 0 with the SSH key removed │
└───────────────────────┴─────────────────────────────────────────────────────────────────┘
nothing needs attention.
```

It exits 1 and lists what needs attention when something does: the gateway
installed but not running, an unreadable share table, a live share on the box
that this machine has no record of (or the reverse), a revocation still
pending, a gateway build that differs from this gpuctl, clock skew, a rental
that cannot take tunnel shares, or shares from before the gateway. `--json`
gives the same as data. It never prints a token, a hash, a key or your
serving key.

### A public endpoint (experimental)

For a client that cannot run ssh, rent with one extra port and share that:

```bash
gpuctl up qwen3.8-27b --public                # also publishes a port for the gateway's TLS listener
gpuctl share 1234567 --public --name ci --ttl 2h
```

The gateway serves HTTPS there with a self-signed certificate made for the
instance's address, and takes share tokens only; vLLM stays on loopback. The
share's script writes the URL, the token and the certificate to
`~/.gpuctl-share/<id>/` and shows how to pass the certificate to curl, Node
(`NODE_EXTRA_CA_CERTS`) and Python (`SSL_CERT_FILE`). `--cline` does not apply.

This mode is outside what this release supports. It needs `openssl` on this
machine; every client has to be told to trust that one certificate file; the
certificate lasts 90 days and there is no command to renew it; and the port
is open to the internet with a token as the only barrier, served by a small
HTTP server that was not built for hostile networks. It is tested on loopback
only. Prefer the tunnel. The reasoning, and what removing it would cost, is
in [docs/GATEWAY.md](docs/GATEWAY.md#public-https-mode-scope).

### Moving from the earlier version

- **New rentals need nothing.** `--tunnel` can be dropped from commands. Each
  rental now asks Vast for one port, for the share sshd.
- **A rental made before this version cannot issue new shares.** It has no
  port for the share sshd, and a port cannot be added to a running instance.
  `share` says so before touching the box; `--list`, `--status` and
  `--revoke` still work on it. Rent again to share.
- **A rental from before the model was bound to loopback** also keeps vLLM
  on a public plain-HTTP port until it is destroyed. `--status` says so.
- **A share made before the gateway** carries your serving key. It is listed
  as `legacy`. `--revoke` removes its SSH key (at Vast and in root's
  `authorized_keys`: the one case where gpuctl touches either for a share)
  and then reports the revocation incomplete while that serving key still
  opens a public port: `gpuctl down ID` is the only way to end it.
- **Scripts that parsed `share` output** still get the command alone on
  stdout. `share --revoke` with no value and `share --revoke ID` keep their
  old meaning: every share.
- **Two machines managing one instance** should run the same gpuctl: each
  installs its own copy of the gateway when it changes a share. See
  [docs/GATEWAY.md](docs/GATEWAY.md#versions-and-compatibility).

### When something goes wrong

Start with `gpuctl share ID --status`.

| what you see | what to do |
|---|---|
| `the SSH host key offered at … is not the one …` | Do not connect. If you know the box was rebuilt, `gpuctl down ID` and rent again; the pin is never replaced in place. |
| `ssh host key trusted on first use` | The Vast log had no host keys when gpuctl looked. Before sharing, compare the printed fingerprint with the box's own: `gpuctl logs ID -n 4000 \| grep hostkey` lists its public keys, and `ssh-keygen -lf FILE` turns one into a fingerprint. |
| `has no port for share connections` | The rental predates share ports. Rent a new instance to share it. |
| `asked for a share port, but Vast lists no mapping for it yet` | The instance is still starting. Try again in a moment. |
| `the box cannot take tunnel shares: …` | The share sshd's configuration was refused, or there is no `sshd` or `ssh-keygen` on the box; the reason follows the colon. Nothing was created. |
| `the share sshd did not start (see /opt/gpuctl/sshd.log)` | Read that log over `gpuctl ssh ID`. The share was withdrawn. |
| `not revoked … box: not reached` | The box did not answer, so nothing changed there. Run the same command again, or `gpuctl down ID`. |
| a share stuck in `revoking` | `gpuctl share ID --revoke NAME` again; it names what is still pending. |
| `--status`: `installed but not running` | Shares fail closed while the gateway is down. Any `share` command that changes something starts it; the onstart script does after a container restart. |
| `unreadable share table replaced` | The gateway's table on the box was damaged, so every share on it had already stopped. Issue new shares. |
| the other machine: `the key was refused` | The share expired or was revoked. Issue a new one, or `--rotate NAME`. |
| the other machine: `nothing on the instance is accepting shares` | Every tunnel share has ended, or the instance was restarted or destroyed. `--status` tells which. |
| the other machine cannot connect after the instance was restarted | Vast may have given it a new address or port. `--rotate NAME` issues a script with the current one. |

### What it does not do

- The machine's operator, and Vast, can read the model's traffic and the
  box's files. A share does not change that.
- A recipient can use the model up to the share's limits and can pass the
  command on. Limits count requests, not tokens.
- **The share port is on the internet** while a tunnel share is live. What
  answers there is OpenSSH, accepting only keys of live shares. Anyone can
  open connections to it; sshd's own `MaxStartups` and `LoginGraceTime` bound
  that and do not prevent it.
- **A share's address is fixed when it is made.** If Vast gives the instance
  a new IP or remaps the port after a restart, scripts already handed out
  cannot reconnect, and `--rotate` is the way back.
- Ending a share's SSH connection relies on three things on the box: `/proc`,
  sshd running one process per connection, and the line sshd writes to its
  log when a key logs in (`Accepted publickey … SHA256:…`), which is how the
  gateway knows whose connection is whose. Where one of them does not hold,
  the token and key are still revoked and the connection can reach only a
  gateway that refuses it, but it stays open until it drops or the last
  tunnel share ends.
- Anyone who can reach the gateway can occupy its connections: a share's
  open SSH session on loopback, anyone at all on a `--public` port. Unfinished
  requests are dropped after 20 seconds and each listener takes 256
  connections, which bounds the harm and does not prevent it.
- Expiry follows the box's clock. `share` warns when it differs from this
  machine's by more than two minutes.
- The first host key check is only as good as Vast's API, or as trust on
  first use when the log is empty.
- No supervisor runs on the other machine: if its tunnel drops, `share up`
  reopens it.
- Two gpuctl commands that change the *same* field of a deployment at the
  same moment: the later one wins that field. Share records, and everything
  either command did not change, are kept.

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
      "baseURL": "http://127.0.0.1:8000/v1",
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
| `share.py` | `gpuctl share` on this machine: share records, the script handed over, revocation, `--status` |
| `gate.py` | The gateway `share` runs on the box: token check, expiry, limits, the share sshd, session cut-off |
| `tunnel.py` | The owner's SSH to the box: tunnel supervisor, key attach, host key pinning, localhost endpoint |
| `conductor.py` | comment-preserving edits to Conductor's settings.toml |
| `state.py` | local record of intent: TTL, serving key, what we edited; the one locked, merging writer of `deployments.json` |

How the sharing parts fit together, with a diagram, the protocol between this
machine and the box and what must stay compatible:
[docs/GATEWAY.md](docs/GATEWAY.md).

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
uv run --group dev pytest              # unit + local integration: 462 tests, about 4 minutes
uv run --group dev pytest tests/unit   # unit only: 336 tests, seconds
```

Three kinds, described in [tests/README.md](tests/README.md):

- **Unit** (`tests/unit/`): in-process, everything external faked.
- **Local integration** (`tests/integration/`): the real gateway as a process
  on loopback, driven by the real `gpuctl share` command, and one module that
  uses the real OpenSSH `sshd` and `ssh` (skipped where they are missing).
- **Live** (`tests/live/`): rents a Vast.ai instance and costs money. Never
  collected by default and skipped without `GPUCTL_LIVE=1`. Passed on
  2026-12-29, both against an existing instance and renting its own.

The default suite needs no cloud credentials, reaches nothing beyond
loopback, runs nothing as root and touches none of your real opencode
config, state or recipe directories.

## Notes

- Vast injects sshd into any image, so `vllm/vllm-openai:latest` works with
  `runtype: ssh` — you get both the server and a shell.
- Container ports are requested through the env map (`"-p 8003:8003": "1"`)
  and land on a *random* external port. gpuctl requests one for every rental,
  for the share sshd (vLLM's port + 3), and with `--public` one more for the
  share gateway's TLS listener (+ 2). The model's own port is never
  requested. gpuctl reads the real mapping out of the instance's `ports` field.
- The serving key is passed as `$VLLM_API_KEY` and referenced by name in the
  onstart script, so the secret is not stored in Vast's onstart text.
- Gated models need `--hf-token` (or `HF_TOKEN`).
- GPU names differ by host. If a search comes back empty, check the exact
  string with `gpuctl gpus -f 6000`.
