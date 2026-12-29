"""Track a rented instance from 'paid for' to 'usable by opencode'."""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from . import cline, opencode, tunnel
from .health import Probe, probe
from .state import Deployment, save
from .vast import VastClient, endpoint_for


class Phase(str, Enum):
    PENDING = "pending"       # rented, not yet visible in the instance list
    LOADING = "loading"       # Vast is pulling the image / starting the container
    RUNNING = "running"       # container up, vLLM still loading weights
    SERVING = "serving"       # /v1/models answers - the real readiness signal
    STALLED = "stalled"       # container up but showing no sign of progress
    LINKED = "linked"         # written into opencode's config
    STOPPED = "stopped"
    ERROR = "error"
    GONE = "gone"             # destroyed, or no longer on the account

    @property
    def terminal(self) -> bool:
        return self in (Phase.LINKED, Phase.STOPPED, Phase.ERROR, Phase.GONE)

    @property
    def wasting_money(self) -> bool:
        """Billing, but will not become useful without intervention."""
        return self in (Phase.STALLED, Phase.ERROR)


PHASE_STYLE = {
    Phase.PENDING: "dim",
    Phase.LOADING: "yellow",
    Phase.RUNNING: "cyan",
    Phase.SERVING: "green",
    Phase.STALLED: "bold red",
    Phase.LINKED: "bold green",
    Phase.STOPPED: "dim red",
    Phase.ERROR: "bold red",
    Phase.GONE: "dim",
}


# How long a phase may show no observable progress before we call it stalled.
# Image pulls are quiet for a while but Vast streams layer progress through
# status_msg, so LOADING still moves; once the container is up, a healthy vLLM
# is always doing something visible (downloading, loading, or capturing graphs).
# Provisioning trouble worth reacting to, keyed on an unambiguous phrase Vast
# surfaces through status_msg. Each is specific enough that it cannot match
# benign setup output -- note the deliberate contrast with the earlier bug where
# a bare "error" substring matched the apt package name "liberror-perl".
#
# These are NOT treated as terminal. Vast retries its provisioning steps, and a
# host observed emitting "curl: (6) Could not resolve host: cloud.vast.ai"
# recovered on its own and went on to pull the image — condemning it would have
# destroyed a working box. Instead a match shortens the stall threshold, so a
# blip that resolves costs nothing while one that does not is caught in minutes
# rather than half an hour.
#
# curl's wording is "Could not resolve host: <h>"; apt's is "Could not resolve
# '<h>'", so requiring the literal word "host" keeps this to Vast's own step.
SUSPICIOUS_STATUS_PATTERNS: tuple[tuple[str, str], ...] = (
    ("could not resolve host",
     "container DNS failed to resolve; if it persists the box cannot reach HuggingFace either"),
    ("no space left on device", "the machine ran out of disk"),
    ("manifest unknown", "that image tag does not exist"),
    ("pull access denied", "the image is private, or the tag is wrong"),
    ("repository does not exist", "the image name is wrong"),
    ("toomanyrequests", "the registry rate-limited the image pull"),
)


def _stuck_pull(snap: "Snapshot") -> tuple[str, str] | None:
    """A LOADING instance that has not written a single byte to disk.

    Vast reports disk_usage -1 before anything lands. A healthy image pull moves
    that within a minute or two; a host that cannot reach the registry sits at
    -1 with its status_msg frozen on one layer. Observed on a host that also
    could not reach Docker Hub, which otherwise would have burned the full
    30-minute LOADING budget.
    """
    if snap.phase is not Phase.LOADING:
        return None
    try:
        disk = float((snap.instance or {}).get("disk_usage"))
    except (TypeError, ValueError):
        return None
    if disk > 0:
        return None
    return ("disk_usage<=0", "nothing written to disk yet — the host may not "
                             "be able to reach the image registry")


def suspicious_status(status_msg: str | None) -> tuple[str, str] | None:
    """Recognise provisioning trouble. Returns (phrase, why) or None.

    Matching is narrow on purpose: status_msg also carries Vast's streamed
    image-build log, which is full of innocent words.
    """
    text = (status_msg or "").lower()
    for phrase, why in SUSPICIOUS_STATUS_PATTERNS:
        if phrase in text:
            return phrase, why
    return None


# Threshold used instead of the phase default once status_msg shows trouble.
SUSPICIOUS_STALL_AFTER = 480.0   # 8 min

# Minimum gap between log fetches while a stall is suspected.
LOG_CHECK_INTERVAL = 120.0

STALL_AFTER = {
    Phase.LOADING: 1800.0,   # 30 min
    Phase.RUNNING: 600.0,    # 10 min
    Phase.PENDING: 900.0,    # 15 min
}


def progress_marker(instance: dict[str, Any], phase: "Phase | None" = None) -> str:
    """Fingerprint of the signals that reflect the *workload* progressing.

    Deliberately excludes gpu_util, cpu_util and mem_usage. Vast caches that
    telemetry and refreshes it on its own schedule, so those values change
    merely because the host is alive — on a box observed genuinely hung, they
    sat frozen for a minute and then jumped, which would read as progress and
    reset the stall clock forever.

    What is left is honest: actual_status and status_msg move while Vast is
    pulling the image, and disk_usage grows while weights download. Once the
    container is up and the model is cached, neither moves — so the container
    log becomes the deciding signal (see _log_grew).
    """
    def num(key: str, places: int = 1) -> str:
        try:
            return f"{round(float(instance.get(key) or 0), places):.{places}f}"
        except (TypeError, ValueError):
            return "?"

    parts = [str(instance.get("actual_status") or ""), num("disk_usage")]
    # status_msg legitimately streams docker layer progress while the image is
    # being pulled, so it is real progress during LOADING. Once the container is
    # up it is a static banner that Vast nonetheless rewrites occasionally
    # (observed flapping between ".../ssh" and "..."), which would reset the
    # stall clock forever. Past LOADING, the log is the signal instead.
    if phase in (None, Phase.PENDING, Phase.LOADING):
        parts.append((str(instance.get("status_msg") or ""))[:200])
    return "|".join(parts)


@dataclass
class Snapshot:
    dep: Deployment
    phase: Phase
    instance: dict[str, Any] | None
    endpoint: str | None
    probe: Probe | None
    detail: str
    cost: float
    stalled_for: float = 0.0   # seconds without observable progress
    tunnel_down: bool = False  # tunnelled deployment whose tunnel is not up

    @property
    def actual_status(self) -> str:
        return (self.instance or {}).get("actual_status") or "-"

    @property
    def status_msg(self) -> str:
        return ((self.instance or {}).get("status_msg") or "").strip()


def snapshot(
    client: VastClient,
    dep: Deployment,
    *,
    deep: bool = True,
    detect_stall: bool = True,
    confirm_with_logs: bool = True,
) -> Snapshot:
    """Where a deployment is, with a stall check layered on top.

    The raw observation cannot tell a slow box from a wedged one — that needs
    two points in time. The progress marker is persisted on the deployment, so
    consecutive runs of any command supply those points even when nothing is
    actively watching.
    """
    snap = _observe(client, dep, deep=deep)
    if not detect_stall:
        return snap
    if snap.tunnel_down and dep.served_at:
        # We cannot see the server, but that is our tunnel's fault: a box that
        # has served is not called stalled because we stopped looking at it.
        return snap

    limit = STALL_AFTER.get(snap.phase)
    if limit is None or snap.instance is None:
        return snap

    # Provisioning trouble does not condemn a box -- Vast retries and hosts do
    # recover -- but it does mean we should stop waiting sooner.
    trouble = suspicious_status(snap.instance.get("status_msg"))
    if trouble is None:
        trouble = _stuck_pull(snap)
    if trouble:
        limit = min(limit, SUSPICIOUS_STALL_AFTER)

    marker = progress_marker(snap.instance, snap.phase)
    now = time.time()
    if marker != dep.progress_marker or not dep.progress_at:
        # Something moved (or this is the first look): reset the clock.
        dep.progress_marker = marker
        dep.progress_at = now
        save(dep)
        return snap

    stalled_for = now - dep.progress_at
    snap.stalled_for = stalled_for

    # Past the halfway mark, start checking the container log — the one signal a
    # working vLLM always produces. Rate-limited so a tight `watch` loop does not
    # pay for a log fetch on every poll.
    if confirm_with_logs and stalled_for >= limit / 2:
        if now - dep.log_checked_at >= LOG_CHECK_INTERVAL:
            grew, size = _log_grew(client, dep)
            dep.log_checked_at = now
            if size:
                dep.log_size = size
            if grew:
                dep.progress_at = now
                snap.stalled_for = 0.0
                save(dep)
                return snap
            save(dep)

    if stalled_for < limit:
        return snap

    snap.phase = Phase.STALLED
    mins = stalled_for / 60
    detail = f"no progress for {mins:.0f}m"
    if trouble:
        detail += f"; {trouble[1]}"
    elif confirm_with_logs and dep.log_size:
        detail += "; container log not growing either"
    snap.detail = f"{detail} (was: {snap.detail})" if snap.detail else detail
    return snap


def _log_grew(client: VastClient, dep: Deployment) -> tuple[bool, int]:
    """Has the container log grown since we last looked? (grew, current_size)."""
    try:
        text = client.logs(dep.instance_id, tail=2000)
    except Exception:
        # A log fetch failure is not evidence of progress.
        return False, 0
    size = len(text or "")
    if not size:
        return False, 0
    if not dep.log_size:
        # First measurement is a baseline, not evidence either way. Report no
        # growth but let the caller store the size; the stall threshold has not
        # necessarily elapsed yet, so this does not by itself condemn the box.
        return False, size
    return size > dep.log_size, size


def _observe(client: VastClient, dep: Deployment, *, deep: bool = True) -> Snapshot:
    """One raw observation of where a deployment actually is."""
    cost = dep.accrued_cost()

    if dep.destroyed_at:
        return Snapshot(dep, Phase.GONE, None, None, None, "destroyed", cost)

    try:
        inst = client.get_instance(dep.instance_id)
    except Exception as exc:  # network hiccup - report, don't crash the watch
        return Snapshot(dep, Phase.PENDING, None, None, None, f"lookup failed: {exc}", cost)

    if inst is None:
        # Right after renting it can take a few seconds to appear; after a
        # destroy it never comes back. The caller's clock disambiguates.
        phase = Phase.PENDING if dep.age_hours() * 3600 < 120 else Phase.GONE
        return Snapshot(dep, phase, None, None, None, "not visible on the account yet", cost)

    # Vast bills from its own start_date; prefer it over our launch clock.
    start = inst.get("start_date")
    dph = float(inst.get("dph_total") or dep.dph_at_launch or 0.0)
    if isinstance(start, (int, float)) and start > 0:
        cost = max(0.0, (time.time() - float(start)) / 3600.0) * dph

    status = (inst.get("actual_status") or "").lower()
    status_msg = (inst.get("status_msg") or "").strip()

    if status in ("exited", "stopped"):
        return Snapshot(dep, Phase.STOPPED, inst, None, None, status_msg or status, cost)
    if status in ("error", "failed"):
        return Snapshot(dep, Phase.ERROR, inst, None, None, status_msg or status, cost)

    # NB: never infer failure from status_msg. During provisioning Vast streams
    # the image build log through that field, and apt package names such as
    # "liberror-perl" contain the substring "error". actual_status is the only
    # trustworthy signal; a container that really dies reports "exited".
    if status != "running":
        # created / loading / scheduling - image is coming down the wire.
        return Snapshot(dep, Phase.LOADING, inst, None, None, status_msg or status or "starting", cost)

    # A deployment bound to loopback has no public address to wait for, and
    # none to fall back on: the tunnel is the only way in.
    endpoint = None if tunnel.loopback(dep) else endpoint_for(inst, dep.port)
    if not endpoint and not tunnel.loopback(dep):
        return Snapshot(dep, Phase.RUNNING, inst, None, None, "waiting for port mapping", cost)

    if tunnel.wanted(dep):
        # Everything that carries the serving key goes through the tunnel, so
        # with the tunnel down there is no probe at all rather than a fallback
        # to the public port. `snap.endpoint` is what callers should talk to.
        endpoint = tunnel.local_url(dep)
        if not endpoint:
            return Snapshot(dep, Phase.RUNNING, inst, None, None,
                            "ssh tunnel is down — `gpuctl watch` reopens it", cost,
                            tunnel_down=True)

    if not deep:
        return Snapshot(dep, Phase.RUNNING, inst, endpoint, None, "container up", cost)

    p = probe(endpoint, dep.serve_key)
    if p.serving:
        if dep.served_at is None:
            # First confirmed serve: the success marker for the ledger.
            dep.served_at = time.time()
            save(dep)
        phase = Phase.LINKED if dep.linked_at else Phase.SERVING
        return Snapshot(dep, phase, inst, endpoint, p, ", ".join(p.model_ids), cost)

    detail = "vLLM loading weights" if not p.reachable else p.detail
    return Snapshot(dep, Phase.RUNNING, inst, endpoint, p, detail, cost)


def _serving_provider(
    snap: Snapshot, context_len: int | None = None,
) -> tuple[dict[str, Any], str, ContextChoice]:
    """Build the same provider from a live probe for both coding clients."""
    dep = snap.dep
    if not snap.endpoint:
        raise RuntimeError("cannot link: the ssh tunnel is down" if snap.tunnel_down
                           else "cannot link: no public endpoint yet")

    model_id = (snap.probe.best_model if snap.probe else None) or dep.served_name
    if context_len:
        choice = ContextChoice(context_len, min(max(context_len // 4, 4096), 32768),
                               "given on the command line")
    else:
        choice = resolve_context(dep, snap)

    block = opencode.provider_block(
        display_name=f"Vast {dep.gpu_label or dep.recipe} ({dep.instance_id})",
        endpoint=snap.endpoint,
        serve_key=dep.serve_key,
        model_id=model_id,
        context_len=choice.tokens,
        max_output=choice.output,
    )
    return block, model_id, choice


def serving_provider(snap: Snapshot) -> tuple[dict[str, Any], str]:
    """The provider block both clients are given, and its model id."""
    block, model_id, _ = _serving_provider(snap)
    return block, model_id


def link_cline(snap: Snapshot) -> Path:
    dep = snap.dep
    if dep.kind != "chat" or snap.phase not in (Phase.SERVING, Phase.LINKED):
        raise ValueError("Cline requires a serving chat deployment")
    block, _, _ = _serving_provider(snap)
    root = Path(dep.notes["cline_target"]) if dep.notes.get("cline_target") else cline.data_dir()
    cline.link(root, dep.provider_id, block, refresh=bool(dep.notes.get("cline_target")))
    dep.notes["cline_target"] = str(root)
    save(dep)
    return root


def unlink_cline(dep: Deployment) -> bool:
    target = dep.notes.get("cline_target")
    if not target:
        return False
    restored = cline.unlink(Path(target), dep.provider_id)
    del dep.notes["cline_target"]
    save(dep)
    return restored


def link_opencode(
    snap: Snapshot,
    *,
    config_path,
    set_default: bool,
    context_len: int | None = None,
) -> opencode.LinkResult:
    """Write the serving instance into opencode's provider map."""
    dep = snap.dep
    block, model_id, choice = _serving_provider(snap, context_len)
    result = opencode.link(
        path=config_path,
        provider_id=dep.provider_id,
        block=block,
        model_id=model_id,
        set_default=set_default,
    )

    dep.opencode_provider = result.provider_id
    dep.opencode_target = str(result.path)
    dep.endpoint = snap.endpoint
    dep.linked_at = time.time()
    dep.notes["linked_model_id"] = model_id
    dep.notes["context_len"] = choice.tokens
    dep.notes["max_output"] = choice.output
    dep.notes["context_source"] = choice.source
    if result.previous_default and set_default:
        dep.notes["previous_default_model"] = result.previous_default
    save(dep)
    return result


def set_opencode_default(dep: Deployment) -> tuple[str, str | None]:
    """Make this deployment opencode's default model. Returns (ref, previous)."""
    from pathlib import Path as _Path

    from . import opencode

    if not (dep.linked_at and dep.opencode_provider and dep.opencode_target):
        raise RuntimeError(
            f"instance {dep.instance_id} is not linked into opencode yet; "
            f"run `gpuctl link {dep.instance_id}` first."
        )
    model_id = dep.notes.get("linked_model_id") or dep.served_name
    ref = f"{dep.opencode_provider}/{model_id}"
    previous, _ = opencode.set_default_model(path=_Path(dep.opencode_target), model_ref=ref)
    # Keep the first-seen previous value so teardown restores the user's own
    # choice rather than one of ours.
    if previous and not previous.startswith(f"{dep.opencode_provider}/"):
        dep.notes.setdefault("previous_default_model", previous)
    save(dep)
    return ref, previous


def link_conductor(
    dep: Deployment,
    *,
    path=None,
    also_review: bool = False,
):
    """Point Conductor's default model at this deployment.

    Conductor discovers OpenCode models from opencode's own provider config, so
    this only makes sense once the deployment is linked there.
    """
    from . import conductor

    if not (dep.linked_at and dep.opencode_provider):
        raise RuntimeError(
            f"instance {dep.instance_id} is not linked into opencode yet; "
            f"run `gpuctl link {dep.instance_id}` first."
        )
    model_id = dep.notes.get("linked_model_id") or dep.served_name
    ref = conductor.model_ref(dep.opencode_provider, model_id)
    updates = {"default": ref}
    if also_review:
        updates["review"] = ref
    # Setting models.default alone does not put the model in Conductor's picker;
    # visible_provider_models is what the model switcher lists.
    visible = conductor.add_visible_model(ref, path=path)
    if visible:
        updates[conductor.VISIBLE_KEY] = visible

    edit = conductor.set_models(updates, path=path)
    dep.conductor_target = str(edit.path)
    # Keep the first-seen previous values: re-pointing twice must not record
    # our own value as the thing to restore.
    for key, was in edit.previous.items():
        dep.conductor_prev.setdefault(key, was)
    save(dep)
    return edit


def unlink_conductor(dep: Deployment) -> list[str]:
    """Restore whatever Conductor's [models] keys were before we changed them."""
    from pathlib import Path as _Path

    from . import conductor

    if not dep.conductor_target or not dep.conductor_prev:
        return []
    restored = conductor.revert(dict(dep.conductor_prev), path=_Path(dep.conductor_target))
    dep.conductor_target = ""
    dep.conductor_prev = {}
    save(dep)
    return restored


@dataclass
class ContextChoice:
    tokens: int
    output: int
    source: str


def _recipe_context(dep: Deployment) -> int | None:
    """The `--max-model-len` the recipe asked for, if it is a plain number.

    Recipes may legitimately pass `auto` (mimo-v2.6-pro does), which is not a
    number and must not silently become a default.
    """
    from .recipes import all_recipes

    recipe = all_recipes().get(dep.recipe)
    if not recipe or "--max-model-len" not in recipe.vllm_args:
        return None
    args = recipe.vllm_args
    try:
        return int(args[args.index("--max-model-len") + 1])
    except (IndexError, ValueError):
        return None


def _uses_fp8_kv(dep: Deployment) -> bool:
    from .recipes import all_recipes

    recipe = all_recipes().get(dep.recipe)
    if not recipe:
        return False
    args = recipe.vllm_args
    return "--kv-cache-dtype" in args and "fp8" in args[args.index("--kv-cache-dtype") + 1:
                                                        args.index("--kv-cache-dtype") + 2]


def _is_reasoning(dep: Deployment) -> bool:
    from .recipes import all_recipes

    recipe = all_recipes().get(dep.recipe)
    return bool(recipe and "--reasoning-parser" in recipe.vllm_args)


def _vram_context(dep: Deployment, instance: dict[str, Any] | None) -> int | None:
    """Largest context this GPU could hold for this model, from first principles.

    Weights plus activations come off the card first; whatever is left is KV
    cache, and KV per token is fixed by the architecture (docs/METHOD.md §3).
    Only usable when the model is in the catalogue, since that is where the
    weight size and KV geometry live.
    """
    from .models import GIB, MODELS
    from .planner import GPU_MEM_UTIL

    model = next((m for m in MODELS.values() if m.hf_id == dep.model), None)
    if model is None or not instance:
        return None
    per_gpu_mib = float(instance.get("gpu_ram") or 0)
    gpus = int(instance.get("num_gpus") or 1)
    vram_gib = per_gpu_mib * gpus / 1024.0
    if vram_gib <= 0:
        return None
    spare = vram_gib * GPU_MEM_UTIL - model.weights_gib - (2.0 + 0.6 * (gpus - 1))
    if spare <= 0:
        return None
    per_token = model.kv_bytes_per_token / (2 if _uses_fp8_kv(dep) else 1)
    return int(spare * GIB / per_token) or None


def _architectural_max(dep: Deployment) -> int | None:
    from .models import MODELS

    model = next((m for m in MODELS.values() if m.hf_id == dep.model), None)
    return model.max_context if model else None


def resolve_context(dep: Deployment, snap: "Snapshot") -> ContextChoice:
    """Pick the context window to advertise to opencode, and say where it came from.

    Order matters. The server's own figure wins because it is the only one that
    accounts for what actually fit on the GPU after the KV cache was allocated —
    vLLM will happily boot with less than the recipe requested. Everything below
    it is a fallback for when the server does not say.
    """
    tokens: int | None = snap.probe.best_context if snap.probe else None
    source = "reported by the server"

    if tokens is None:
        asked = _recipe_context(dep)
        capacity = _vram_context(dep, snap.instance)
        if asked and capacity:
            # vLLM clamps to whichever is smaller, so advertise that.
            tokens = min(asked, capacity)
            source = ("the recipe's --max-model-len" if asked <= capacity
                      else "what this GPU can hold for this model")
        elif asked:
            tokens, source = asked, "the recipe's --max-model-len"
        elif capacity:
            tokens, source = capacity, "what this GPU can hold for this model"

    if tokens is None:
        tokens, source = 32768, "a conservative default (nothing better available)"

    ceiling = _architectural_max(dep)
    if ceiling and tokens > ceiling:
        tokens, source = ceiling, "the model's architectural maximum"

    # Output budget. A reasoning model can spend its whole allowance thinking —
    # Qwen3.8 used 100% of a 400-token budget before answering — so give those
    # models a far larger share.
    if _is_reasoning(dep):
        output = min(max(tokens // 2, 8192), 65536)
    else:
        output = min(max(tokens // 4, 4096), 32768)
    output = min(output, tokens)
    return ContextChoice(tokens=tokens, output=output, source=source)


def _context_from_args(dep: Deployment) -> int | None:
    from .recipes import all_recipes

    recipe = all_recipes().get(dep.recipe)
    if not recipe:
        return None
    args = recipe.vllm_args
    if "--max-model-len" in args:
        try:
            return int(args[args.index("--max-model-len") + 1])
        except (IndexError, ValueError):
            return None
    return None


def unlink_opencode(dep: Deployment) -> bool:
    from pathlib import Path

    if not dep.opencode_target:
        return False
    removed = opencode.unlink(
        path=Path(dep.opencode_target),
        provider_id=dep.provider_id,
        restore_model=dep.notes.get("previous_default_model"),
    )
    if removed:
        dep.linked_at = None
        save(dep)
    return removed
