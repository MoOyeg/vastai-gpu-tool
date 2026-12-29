"""gpuctl command line."""
from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import typer
from typer.core import TyperCommand
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import cline as cline_mod
from . import conductor as conductor_mod
from . import images as images_mod
from . import speculative as spec_mod
from . import share as share_mod
from . import tunnel as tunnel_mod
from . import ledger as ledger_mod
from . import models as model_mod, opencode, planner, provision, recipes as recipe_mod, state
from .config import (
    DEFAULT_DISK_GB,
    DEFAULT_MAX_DPH,
    DEFAULT_PORT,
    DEFAULT_TTL_HOURS,
    ConfigError,
    api_key,
    save_api_key,
)
from .health import completion_smoke
from .state import Deployment
from .track import (
    PHASE_STYLE, Phase, Snapshot, link_cline, link_conductor, link_opencode, serving_provider,
    set_opencode_default, snapshot, unlink_cline, unlink_conductor, unlink_opencode,
)
from .recipes import BUILTIN_DIRNAME as BUILTIN_DIR
from .vast import VastClient, VastError, endpoint_for, normalize_gpu_name, ssh_target

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Provision, track and auto-wire Vast.ai GPU instances into opencode.",
    # An unexpected error must not print the local variables around it: they
    # include serving keys and share tokens.
    pretty_exceptions_show_locals=False,
)
console = Console()
err = Console(stderr=True)


# --------------------------------------------------------------------- helpers


def _client() -> VastClient:
    try:
        return VastClient()
    except ConfigError as exc:
        err.print(f"[bold red]{exc}[/]")
        raise typer.Exit(2) from None


def _fail(msg: str, code: int = 1) -> None:
    err.print(f"[bold red]error:[/] {msg}")
    raise typer.Exit(code)


def _need(ref: Optional[str]) -> Deployment:
    dep = state.resolve(ref)
    if dep is None:
        live = state.load_all()
        if not live:
            _fail("no tracked deployments. Launch one with `gpuctl up <recipe>`.")
        listing = ", ".join(f"{d.instance_id} ({d.recipe})" for d in live)
        _fail(f"ambiguous or unknown deployment. Pick one of: {listing}")
    return dep  # type: ignore[return-value]


def _money(v: float) -> str:
    return f"${v:,.2f}"


def _dur(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


# ---------------------------------------------------------------------- doctor


@app.command()
def doctor() -> None:
    """Check that everything gpuctl depends on is present and wired up."""
    rows: list[tuple[str, bool, str]] = []

    key = api_key(required=False)
    rows.append(("Vast API key", bool(key), f"…{key[-6:]}" if key else "set VAST_API_KEY"))

    if key:
        try:
            with VastClient() as c:
                insts = c.list_instances()
            rows.append(("Vast API reachable", True, f"{len(insts)} instance(s) on the account"))
        except VastError as exc:
            rows.append(("Vast API reachable", False, str(exc)[:80]))

    oc = opencode.target_path()
    rows.append(("opencode config", oc.exists(), str(oc)))
    if oc.exists():
        linked = opencode.linked_providers(oc)
        rows.append(("gpuctl providers in opencode", True, ", ".join(linked) or "none"))
    sibling = oc.with_suffix(".jsonc")
    if sibling.exists():
        rows.append((
            "note: sibling .jsonc present", True,
            f"{sibling.name} also exists; gpuctl only edits {oc.name}",
        ))

    ssh_pub = Path.home() / ".ssh" / "id_ed25519.pub"
    rows.append((
        "SSH public key", ssh_pub.exists(),
        f"{ssh_pub} (add it at cloud.vast.ai/manage-keys/)" if ssh_pub.exists() else "none found",
    ))

    ssh_bin = shutil.which("ssh")
    rows.append(("ssh client", bool(ssh_bin), ssh_bin or "needed: the model is reached over an SSH tunnel"))

    deps = state.load_all()
    rows.append(("tracked deployments", True, str(len(deps))))

    table = Table(box=None, pad_edge=False)
    table.add_column("")
    table.add_column("check")
    table.add_column("detail", style="dim")
    for name, ok, detail in rows:
        table.add_row("[green]✓[/]" if ok else "[red]✗[/]", name, detail)
    console.print(table)


@app.command("set-key")
def set_key(key: str = typer.Argument(..., help="Vast.ai API key")) -> None:
    """Store a Vast.ai API key at ~/.config/gpuctl/api_key (mode 0600)."""
    path = save_api_key(key)
    console.print(f"[green]saved[/] {path}")


@app.command()
def gpus(filter: str = typer.Option("", "--filter", "-f", help="substring match")) -> None:
    """List the canonical GPU names Vast accepts in a search."""
    with _client() as c:
        names = c.gpu_names()
    if filter:
        needle = filter.lower().replace("_", " ")
        names = [n for n in names if needle in n.lower().replace("_", " ")]
    if not names:
        console.print("[yellow]no matching GPU names[/]")
        return
    for n in names:
        console.print(f"  {n}  [dim]({normalize_gpu_name(n)})[/]")


# ------------------------------------------------------- speculative decoding


def _resolve_spec(
    *,
    current: "spec_mod.Speculative | None",
    method: Optional[str],
    draft_model: Optional[str],
    tokens: Optional[int],
    disable: bool,
    mtp_method: str | None = None,
    mtp_tokens: int | None = None,
) -> "spec_mod.Speculative | None":
    """Work out the speculative config from a recipe plus any CLI overrides.

    `--spec auto` picks the model's own multi-token-prediction head when the
    checkpoint ships one, and otherwise falls back to `ngram`, which needs no
    draft model at all.
    """
    if disable:
        return None
    if method is None and tokens is None and draft_model is None:
        return current

    chosen = method or (current.method if current else None)
    if chosen == "auto":
        chosen = mtp_method or "ngram"
    if chosen is None:
        chosen = "ngram"

    n = tokens
    if n is None:
        if current and (method is None or method == current.method):
            n = current.num_speculative_tokens
        elif chosen == mtp_method and mtp_tokens:
            n = mtp_tokens
        else:
            # vLLM's own ngram default window is 5; four drafts is a common
            # starting point and cheap to tune with `gpuctl bench`.
            n = 4

    body: dict[str, Any] = {"method": chosen, "num_speculative_tokens": n}
    if current and chosen == current.method:
        body.update(current.options)
    model = draft_model or (current.model if current and chosen == current.method else None)
    if model:
        body["model"] = model
    try:
        return spec_mod.from_mapping(body, "speculative (from flags)")
    except spec_mod.SpeculativeError as exc:
        _fail(str(exc))


_TUNNEL_HELP = ("accepted for compatibility: the model is always reached through an SSH "
                "tunnel, and opencode and Cline get a localhost address")
_PUBLIC_HELP = ("experimental: also publish one port for an authenticated TLS endpoint, used by "
                "`gpuctl share --public`. The model itself stays unpublished")
_SPEC_HELP = ("speculative decoding method, or 'auto' for the model's own MTP head "
              f"(falls back to ngram). Known: {', '.join(sorted(spec_mod.METHODS))[:120]}…")


# --------------------------------------------------------------------- recipes


@app.command("recipes")
def list_recipes(
    paths: bool = typer.Option(False, "--paths", help="show the directories recipes are read from"),
    show: Optional[str] = typer.Option(None, "--show", help="print one recipe's TOML verbatim"),
) -> None:
    """Show the launch recipes loaded from disk."""
    if paths:
        console.print("[bold]recipe search path[/] [dim](later overrides earlier)[/]")
        for d in recipe_mod.search_dirs():
            n = len(list(d.glob("*.toml"))) if d.is_dir() else 0
            mark = "[green]✓[/]" if d.is_dir() else "[dim]·[/]"
            console.print(f"  {mark} {d}  [dim]({n} recipe(s))[/]")
        console.print(f"\n[dim]Drop a .toml in {recipe_mod.USER_RECIPES_DIR} to add or override one.[/]")
        console.print(f"[dim]Or point ${recipe_mod.ENV_VAR} at one or more directories.[/]")
        return

    if show:
        try:
            r = recipe_mod.get(show)
        except KeyError as exc:
            _fail(str(exc))
        console.print(f"[dim]{r.source}[/]")
        console.print(Path(r.source).read_text().rstrip())
        return

    try:
        loaded = recipe_mod.all_recipes()
    except recipe_mod.RecipeError as exc:
        _fail(str(exc))
    table = Table(title="gpuctl recipes", header_style="bold")
    table.add_column("key", style="bold cyan")
    table.add_column("hardware")
    table.add_column("model", style="dim")
    table.add_column("max $/hr", justify="right")
    table.add_column("est tok/s", justify="right")
    table.add_column("doc")
    table.add_column("from", style="dim")
    for r in loaded.values():
        table.add_row(
            r.key,
            f"{r.num_gpus}x {r.gpu_name}",
            r.model,
            f"{r.max_dph:.2f}",
            r.est_tokps,
            r.doc_ref,
            "builtin" if BUILTIN_DIR in r.source else "custom",
        )
    console.print(table)
    console.print("[dim]est tok/s are modelled (docs/METHOD.md §2) — `gpuctl bench` measures the truth.[/]")
    console.print("[dim]`gpuctl recipes --paths` shows where these load from; `--show <key>` prints one.[/]")


def _offer_table(offers: list[dict[str, Any]], title: str) -> Table:
    table = Table(title=title, header_style="bold")
    table.add_column("offer", style="bold")
    table.add_column("gpu")
    table.add_column("$/hr", justify="right")
    table.add_column("$/3h", justify="right", style="dim")
    table.add_column("rel.", justify="right")
    table.add_column("net ↓", justify="right")
    table.add_column("disk", justify="right")
    table.add_column("location", style="dim")
    for o in offers:
        s = provision.offer_summary(o)
        table.add_row(
            str(s["id"]),
            s["gpu"],
            f"{s['dph']:.3f}",
            f"{s['dph'] * 3:.2f}",
            f"{s['reliability'] * 100:.1f}%",
            f"{s['inet_down']:.0f}",
            f"{s['disk']:.0f}G",
            str(s["geo"])[:28],
        )
    return table


@app.command()
def search(
    recipe: str = typer.Argument(..., help="recipe key (see `gpuctl recipes`)"),
    max_dph: Optional[float] = typer.Option(None, "--max-dph", help="price ceiling, $/hr"),
    limit: int = typer.Option(15, "--limit", "-n"),
) -> None:
    """Search Vast for offers matching a recipe."""
    try:
        r = recipe_mod.get(recipe)
    except (KeyError, recipe_mod.RecipeError) as exc:
        _fail(str(exc))
    with _client() as c:
        try:
            offers = provision.search(c, r, max_dph=max_dph, limit=limit)
        except VastError as exc:
            _fail(str(exc))
    if not offers:
        console.print(
            f"[yellow]no offers[/] for {r.num_gpus}x {r.gpu_name} under "
            f"${max_dph or r.max_dph:.2f}/hr with ≥{r.disk_gb}G disk.\n"
            "[dim]Try --max-dph higher, or check `gpuctl gpus -f <name>` for the exact GPU string.[/]"
        )
        raise typer.Exit(1)
    console.print(_offer_table(offers, f"{r.title}"))


def _recipe_for(m, fit, *, context: int, fp8_kv: bool) -> "recipe_mod.Recipe":
    """Synthesise a launch recipe from a model and the offer chosen for it.

    Recipes are presets; this is the general case - parallelism comes from the
    offer's GPU count and the context from what the VRAM actually allows.
    """
    args = ["--max-model-len", str(context), "--gpu-memory-utilization", str(planner.GPU_MEM_UTIL)]
    if fit.num_gpus > 1:
        flag = "--tensor-parallel-size" if fit.parallel.startswith("TP") else "--pipeline-parallel-size"
        args += [flag, str(fit.num_gpus)]
    if fp8_kv:
        args += ["--kv-cache-dtype", "fp8"]
    # Room for the shards plus HF's staging copy, and never below 60 GB.
    disk = max(60, int(m.weights_gb * 2 + 30))
    return recipe_mod.Recipe(
        key=m.key, title=f"{m.label} on {fit.num_gpus}x {fit.gpu_name}",
        gpu_name=fit.gpu_name, num_gpus=fit.num_gpus, model=m.hf_id,
        vllm_args=args, disk_gb=disk, max_dph=fit.dph * 1.05,
        tool_parser=m.tool_parser,   # agent clients need these flags
        est_tokps=f"~{fit.est_tokps:.0f}" if fit.est_tokps else "?",
        doc_ref="planner", notes=m.notes,
    )


@app.command()
def launch(
    model: str = typer.Argument(..., help="model key (see `gpuctl models`)"),
    offer: Optional[int] = typer.Option(None, "--offer", help="specific offer id; default = cheapest fit"),
    choose: bool = typer.Option(False, "--choose", help="pick from the cheapest few instead of taking #1"),
    choices: int = typer.Option(5, "--choices", help="how many offers --choose lists (1-10)"),
    context: int = typer.Option(32768, "--context", "-c"),
    fp8_kv: bool = typer.Option(False, "--fp8-kv"),
    max_dph: Optional[float] = typer.Option(None, "--max-dph"),
    min_tokps: Optional[float] = typer.Option(None, "--min-tokps", help="skip offers slower than this"),
    exclude_geo: str = typer.Option("", "--exclude-geo", help="comma-separated substrings to avoid, e.g. 'CN'"),
    ttl: float = typer.Option(DEFAULT_TTL_HOURS, "--ttl"),
    port: int = typer.Option(DEFAULT_PORT, "--port"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", envvar="HF_TOKEN"),
    yes: bool = typer.Option(False, "--yes", "-y"),
    watch_after: bool = typer.Option(True, "--watch/--no-watch"),
    set_default: bool = typer.Option(False, "--set-default"),
    cline: bool = typer.Option(False, "--cline", help="also configure Cline Plan and Act once serving"),
    conductor: bool = typer.Option(False, "--conductor", help="also set Conductor's default model once serving"),
    on_stall: str = typer.Option("warn", "--on-stall", help="what to do if it hangs: warn | destroy"),
    spec: Optional[str] = typer.Option(None, "--spec", help=_SPEC_HELP),
    spec_model: Optional[str] = typer.Option(None, "--spec-model", help="draft checkpoint for --spec"),
    tunnel: bool = typer.Option(True, "--tunnel", help=_TUNNEL_HELP),
    public: bool = typer.Option(False, "--public", help=_PUBLIC_HELP),
    spec_tokens: Optional[int] = typer.Option(None, "--spec-tokens", help="tokens to draft per step"),
) -> None:
    """Launch any catalogue model on the cheapest hardware that fits it."""
    _check_tunnel()
    if cline:
        _check_cline()
    try:
        m = model_mod.get(model)
    except KeyError as exc:
        _fail(str(exc))

    with _client() as c:
        with console.status("fetching the market…"):
            offers = planner.fetch_market(c)
        fits = planner.fit_model(m, offers, context=context, fp8_kv=fp8_kv, max_dph=max_dph)
        if min_tokps:
            fits = [f for f in fits if f.est_tokps and f.est_tokps >= min_tokps]
        for bad in [g.strip() for g in exclude_geo.split(",") if g.strip()]:
            fits = [f for f in fits if bad.lower() not in str(f.offer.get("geolocation", "")).lower()]
        if not fits:
            _fail(f"no offer fits {m.label} at {context:,} ctx under those constraints.")

        if offer is not None:
            chosen = next((f for f in fits if int(f.offer["id"]) == offer), None)
            if chosen is None:
                _fail(f"offer {offer} is not among the {len(fits)} that fit; re-run `gpuctl plan {model}`.")
        elif choose:
            picked = _choose_offer([f.offer for f in fits], title=m.label, limit=choices,
                                   ttl_hours=ttl, weights_gb=m.weights_gb)
            if picked is None:
                console.print("[dim]aborted — nothing rented.[/]")
                raise typer.Exit(1)
            chosen = next(f for f in fits if f.offer["id"] == picked["id"])
        else:
            chosen = fits[0]

        r = _recipe_for(m, chosen, context=context, fp8_kv=fp8_kv)
        r = dataclasses.replace(r, speculative=_resolve_spec(
            current=None, method=spec, draft_model=spec_model, tokens=spec_tokens,
            disable=False, mtp_method=m.mtp_method, mtp_tokens=m.mtp_tokens))
        s = provision.offer_summary(chosen.offer)
        plan_t = Table(box=None, pad_edge=False)
        plan_t.add_column(style="dim"); plan_t.add_column()
        plan_t.add_row("model", f"{m.label}  [dim]{m.hf_id}[/]")
        plan_t.add_row("weights", f"{m.weights_gib:.1f} GiB  ({m.quant})")
        plan_t.add_row("hardware", f"{chosen.num_gpus}x {chosen.gpu_name} — {chosen.vram_gib:.0f} GiB  ({s['geo']})")
        plan_t.add_row("parallel", chosen.parallel)
        plan_t.add_row("context", f"{context:,}{' (fp8 KV)' if fp8_kv else ''}  [dim]max {chosen.max_context:,}[/]")
        plan_t.add_row("est decode", f"{chosen.est_tokps:.0f} tok/s  [dim](modelled, ±25%)[/]" if chosen.est_tokps else "?")
        plan_t.add_row("disk / net", f"{r.disk_gb} GB  /  ↓{s['inet_down']:.0f} Mbps")
        if r.speculative:
            plan_t.add_row("speculative", r.speculative.describe())
        plan_t.add_row("price", f"[bold]{_money(chosen.dph)}/hr[/]")
        plan_t.add_row("auto-destroy", f"after {ttl:g}h  →  ~{_money(chosen.dph * ttl)} max" if ttl > 0
                       else "[bold red]NONE — bills until destroyed[/]")
        console.print(Panel(plan_t, title="about to spend money", border_style="yellow"))

        if not yes and not typer.confirm("Rent this?", default=False):
            console.print("[dim]aborted — nothing rented.[/]")
            raise typer.Exit(1)
        try:
            dep = provision.launch(c, r, chosen.offer, port=port, disk_gb=r.disk_gb,
                                   ttl_hours=ttl, hf_token=hf_token, public=public)
        except VastError as exc:
            _fail(str(exc))

    tunnel_mod.want(dep)   # before the first probe; see `up`
    state.save(dep)
    console.print(f"[green]rented[/] instance [bold]{dep.instance_id}[/] at {_money(dep.dph_at_launch)}/hr")
    if watch_after:
        _watch_loop(dep, interval=10.0, set_default=set_default, reap=True,
                    conductor=conductor, cline=cline, on_stall=on_stall)
    else:
        console.print(f"[dim]track it with:[/] gpuctl watch {dep.instance_id}{' --cline' if cline else ''}")


# ------------------------------------------------------------ offer picker

# Thresholds behind the picker's warning flags. Each one cost real money to learn.
SLOW_NET_MBPS = 500.0        # a 30-60 GB pull dominates cold start
SHAKY_RELIABILITY = 0.97

# NVIDIA's CUDA forward-compatibility package works on datacenter GPUs and not on
# GeForce/workstation parts, so a CUDA 13 image on an older driver dies with
# "CUDA error 804: forward compatibility was attempted on non supported HW".
# compute_cap cannot express that distinction — a GeForce 3090 is 860 while a
# datacenter A100 is 800 — so this keys on the product line instead.
_DATACENTER_GPUS = ("a100", "h100", "h200", "h20", "b200", "b300", "gb",
                    "v100", "p100", "p40", "a40", "a10", "l4", "l40", "tesla", "mi3")


def _has_cuda_forward_compat(gpu_name: str) -> bool:
    return any(h in (gpu_name or "").lower() for h in _DATACENTER_GPUS)


def _offer_flags(offer: dict[str, Any], weights_gb: float | None = None) -> list[str]:
    """Short warnings that changed an outcome at some point in this tool's life."""
    flags: list[str] = []
    geo = str(offer.get("geolocation") or "")
    inet = float(offer.get("inet_down") or 0)
    rel = float(offer.get("reliability2") or offer.get("reliability") or 0)
    cuda = float(offer.get("cuda_max_good") or 0)

    if geo.strip().lstrip(",").strip() in ("CN",) or geo.endswith(", CN"):
        flags.append("CN: HuggingFace often throttled")
    if inet and inet < SLOW_NET_MBPS:
        mins = (weights_gb * 8 * 1000 / inet / 60) if weights_gb else None
        flags.append(f"slow net {inet:.0f}Mbps"
                     + (f" (~{mins:.0f}m pull)" if mins and mins >= 5 else ""))
    if rel and rel < SHAKY_RELIABILITY:
        flags.append(f"reliability {rel * 100:.1f}%")
    if cuda and cuda < 13.0 and not _has_cuda_forward_compat(str(offer.get("gpu_name") or "")):
        flags.append(f"CUDA {cuda:g}, no forward compat → error 804 risk")
    return flags


def _choose_offer(
    offers: list[dict[str, Any]],
    *,
    title: str,
    limit: int,
    ttl_hours: float,
    weights_gb: float | None = None,
) -> dict[str, Any] | None:
    """Let the user pick from the cheapest few. Returns None if they abort."""
    shortlist = offers[:max(1, min(limit, 10))]
    if len(shortlist) == 1:
        return shortlist[0]
    if not sys.stdin.isatty():
        console.print("[dim]--choose needs a terminal; taking the cheapest offer.[/]")
        return shortlist[0]

    table = Table(title=f"{title} — cheapest {len(shortlist)}", header_style="bold")
    table.add_column("#", style="bold cyan", justify="right")
    table.add_column("offer", style="dim")
    table.add_column("gpu")
    table.add_column("$/hr", justify="right", style="bold")
    table.add_column(f"${'' }{ttl_hours:g}h" if ttl_hours else "total", justify="right", style="dim")
    table.add_column("rel.", justify="right")
    table.add_column("net ↓", justify="right")
    table.add_column("disk", justify="right")
    table.add_column("location", style="dim")
    table.add_column("notes", style="yellow")
    for i, o in enumerate(shortlist, start=1):
        sm = provision.offer_summary(o)
        flags = _offer_flags(o, weights_gb)
        table.add_row(
            str(i), str(sm["id"]), sm["gpu"], f"{sm['dph']:.3f}",
            f"{sm['dph'] * ttl_hours:.2f}" if ttl_hours else "—",
            f"{sm['reliability'] * 100:.1f}%", f"{sm['inet_down']:.0f}",
            f"{sm['disk']:.0f}G", str(sm["geo"])[:24],
            "; ".join(flags),
        )
    console.print(table)
    console.print("[dim]cheapest is #1. Anything in 'notes' has bitten this tool before.[/]")

    while True:
        raw = typer.prompt(f"Which offer? [1-{len(shortlist)}, or 'q' to abort]", default="1")
        choice = raw.strip().lower()
        if choice in ("q", "quit", "abort", "n", "no"):
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(shortlist):
            return shortlist[int(choice) - 1]
        console.print(f"[yellow]Enter a number from 1 to {len(shortlist)}, or 'q'.[/]")


# ------------------------------------------------------------ models / plan


@app.command("models")
def list_models(
    context: int = typer.Option(32768, "--context", "-c", help="context window to size for"),
    fp8_kv: bool = typer.Option(False, "--fp8-kv", help="halve KV cache with fp8"),
) -> None:
    """Show servable models and how much VRAM each needs."""
    table = Table(title=f"models sized for {context:,}-token context"
                        f"{' (fp8 KV)' if fp8_kv else ''}", header_style="bold")
    table.add_column("key", style="bold cyan")
    table.add_column("model")
    table.add_column("quant")
    table.add_column("weights", justify="right")
    table.add_column("KV/tok", justify="right")
    table.add_column("VRAM need", justify="right", style="bold")
    table.add_column("active", justify="right", style="dim")
    for m in sorted(model_mod.MODELS.values(), key=lambda x: x.vram_gib(context, fp8_kv=fp8_kv)):
        need = m.vram_gib(context, fp8_kv=fp8_kv)
        table.add_row(
            m.key, m.label, m.quant,
            f"{m.weights_gib:.1f}G",
            f"{m.kv_bytes_per_token / 1024:.0f}K",
            f"{need:.1f}G",
            f"{m.active_b:.1f}B" if m.active_b else "dense",
        )
    console.print(table)
    console.print(f"[dim]{model_mod.KV_NOTE}[/]")


@app.command()
def plan(
    model: Optional[str] = typer.Argument(None, help="model key; default = price the whole catalogue"),
    context: int = typer.Option(32768, "--context", "-c"),
    fp8_kv: bool = typer.Option(False, "--fp8-kv"),
    limit: int = typer.Option(5, "--limit", "-n", help="offers to show for a single model"),
    max_dph: Optional[float] = typer.Option(None, "--max-dph"),
    min_cuda: float = typer.Option(planner.MIN_CUDA_FOR_LATEST, "--min-cuda",
                                   help="lower only if you pin an older vLLM image"),
) -> None:
    """Find the cheapest GPU offer that can actually host a model."""
    with _client() as c:
        with console.status("fetching the market…"):
            offers = planner.fetch_market(c, min_cuda=min_cuda)
    if not offers:
        _fail("no offers matched the baseline filters; try --min-cuda 12.1")
    console.print(f"[dim]{len(offers)} rentable offers (cuda ≥ {min_cuda}, verified, disk ≥ 120G)[/]\n")

    if model:
        try:
            m = model_mod.get(model)
        except KeyError as exc:
            _fail(str(exc))
        fits = planner.fit_model(m, offers, context=context, fp8_kv=fp8_kv, max_dph=max_dph)
        if not fits:
            _fail(f"nothing on the market can host {m.label} at {context:,} context "
                  f"({m.vram_gib(context, fp8_kv=fp8_kv):.0f} GiB needed).")
        table = Table(title=f"{m.label} @ {context:,} ctx — needs "
                            f"{m.vram_gib(context, fp8_kv=fp8_kv):.0f} GiB", header_style="bold")
        for col, kw in [("offer", {"style": "bold"}), ("gpu", {}), ("VRAM", {"justify": "right"}),
                        ("par", {}), ("$/hr", {"justify": "right"}), ("$/3h", {"justify": "right", "style": "dim"}),
                        ("est tok/s", {"justify": "right"}), ("max ctx", {"justify": "right"}),
                        ("location", {"style": "dim"})]:
            table.add_column(col, **kw)
        for f in fits[:limit]:
            table.add_row(
                str(f.offer.get("id")), f"{f.num_gpus}x {f.gpu_name}", f"{f.vram_gib:.0f}G",
                f.parallel, f"{f.dph:.3f}", f"{f.dph * 3:.2f}",
                f"{f.est_tokps:.0f}" if f.est_tokps else "—",
                f"{f.max_context // 1024}k", str(f.offer.get("geolocation"))[:22],
            )
        console.print(table)
        console.print("[dim]est tok/s = bandwidth model (docs/METHOD.md §2), ±25%. "
                      "`gpuctl bench` measures the truth.[/]")
        return

    table = Table(title=f"cheapest host for each model @ {context:,} ctx"
                        f"{' (fp8 KV)' if fp8_kv else ''}", header_style="bold")
    table.add_column("model", style="bold cyan")
    table.add_column("needs", justify="right")
    table.add_column("cheapest fit")
    table.add_column("VRAM", justify="right")
    table.add_column("$/hr", justify="right", style="bold")
    table.add_column("$/3h", justify="right", style="dim")
    table.add_column("est tok/s", justify="right")
    for m in sorted(model_mod.MODELS.values(), key=lambda x: x.vram_gib(context, fp8_kv=fp8_kv)):
        f = planner.cheapest(m, offers, context=context, fp8_kv=fp8_kv)
        need = f"{m.vram_gib(context, fp8_kv=fp8_kv):.0f}G"
        if not f:
            table.add_row(m.key, need, "[dim]— nothing available —[/]", "", "", "", "")
            continue
        table.add_row(m.key, need, f"{f.num_gpus}x {f.gpu_name} ({f.parallel})",
                      f"{f.vram_gib:.0f}G", f"{f.dph:.3f}", f"{f.dph * 3:.2f}",
                      f"{f.est_tokps:.0f}" if f.est_tokps else "—")
    console.print(table)
    console.print("[dim]`gpuctl plan <key>` for alternatives · `gpuctl up <recipe>` to launch[/]")


# -------------------------------------------------------------------------- up


@app.command()
def up(
    recipe: str = typer.Argument(..., help="recipe key (see `gpuctl recipes`)"),
    offer: Optional[int] = typer.Option(None, "--offer", help="specific offer id; default = cheapest"),
    choose: bool = typer.Option(False, "--choose", help="pick from the cheapest few instead of taking #1"),
    choices: int = typer.Option(5, "--choices", help="how many offers --choose lists (1-10)"),
    exclude_geo: str = typer.Option("", "--exclude-geo", help="comma-separated substrings to avoid, e.g. ', CN'"),
    max_dph: Optional[float] = typer.Option(None, "--max-dph", help="hard price ceiling, $/hr"),
    ttl: float = typer.Option(DEFAULT_TTL_HOURS, "--ttl", help="auto-destroy deadline in hours (0 = none)"),
    disk: Optional[int] = typer.Option(None, "--disk", help="disk GB (default: per recipe)"),
    port: int = typer.Option(DEFAULT_PORT, "--port", help="container port for vLLM"),
    model: Optional[str] = typer.Option(None, "--model", help="override the HuggingFace model id"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", envvar="HF_TOKEN", help="for gated models"),
    yes: bool = typer.Option(False, "--yes", "-y", help="skip the spend confirmation"),
    watch_after: bool = typer.Option(True, "--watch/--no-watch", help="track until it is serving"),
    set_default: bool = typer.Option(False, "--set-default", help="make this opencode's default model"),
    cline: bool = typer.Option(False, "--cline", help="also configure Cline Plan and Act once serving"),
    conductor: bool = typer.Option(False, "--conductor", help="also set Conductor's default model once serving"),
    tunnel: bool = typer.Option(True, "--tunnel", help=_TUNNEL_HELP),
    public: bool = typer.Option(False, "--public", help=_PUBLIC_HELP),
    on_stall: str = typer.Option("warn", "--on-stall", help="what to do if it hangs: warn | destroy"),
    spec: Optional[str] = typer.Option(None, "--spec", help=_SPEC_HELP),
    spec_model: Optional[str] = typer.Option(None, "--spec-model", help="draft checkpoint for --spec"),
    spec_tokens: Optional[int] = typer.Option(None, "--spec-tokens", help="tokens to draft per step"),
    no_spec: bool = typer.Option(False, "--no-spec", help="disable the recipe's speculative decoding"),
) -> None:
    """Rent a GPU box and start vLLM on it."""
    try:
        r = recipe_mod.get(recipe)
    except (KeyError, recipe_mod.RecipeError) as exc:
        _fail(str(exc))
    _check_tunnel()
    if cline:
        if r.kind != "chat":
            _fail("--cline requires a chat model")
        _check_cline()
    if model:
        r = dataclasses.replace(r, model=model)
    r = dataclasses.replace(r, speculative=_resolve_spec(
        current=r.speculative, method=spec, draft_model=spec_model,
        tokens=spec_tokens, disable=no_spec))

    ceiling = max_dph if max_dph is not None else min(r.max_dph, DEFAULT_MAX_DPH)
    disk_gb = disk or r.disk_gb or DEFAULT_DISK_GB

    with _client() as c:
        try:
            offers = provision.search(c, r, max_dph=ceiling, limit=25)
        except VastError as exc:
            _fail(str(exc))
        for bad in [g.strip() for g in exclude_geo.split(",") if g.strip()]:
            offers = [o for o in offers
                      if bad.lower() not in str(o.get("geolocation", "")).lower()]
        if not offers:
            _fail(f"no offers for {r.num_gpus}x {r.gpu_name} under ${ceiling:.2f}/hr"
                  + (f" outside {exclude_geo!r}" if exclude_geo else "") + ".")

        chosen = None
        if offer is not None:
            chosen = next((o for o in offers if int(o.get("id", -1)) == offer), None)
            if chosen is None:
                _fail(f"offer {offer} is not in the current result set; re-run `gpuctl search {r.key}`.")
        elif choose:
            chosen = _choose_offer(offers, title=r.title, limit=choices, ttl_hours=ttl)
            if chosen is None:
                console.print("[dim]aborted — nothing rented.[/]")
                raise typer.Exit(1)
        else:
            chosen = offers[0]

        s = provision.offer_summary(chosen)
        if s["dph"] > ceiling:
            _fail(f"offer {s['id']} is {_money(s['dph'])}/hr, above the ${ceiling:.2f} ceiling.")

        projected = s["dph"] * ttl if ttl > 0 else 0.0
        plan = Table(box=None, pad_edge=False)
        plan.add_column(style="dim")
        plan.add_column()
        plan.add_row("recipe", f"{r.key} — {r.title}")
        plan.add_row("hardware", f"{s['gpu']}  ({s['geo']})")
        plan.add_row("offer", f"{s['id']}  rel {s['reliability'] * 100:.1f}%  net ↓{s['inet_down']:.0f} Mbps")
        plan.add_row("model", r.model)
        if not r.is_chat:
            plan.add_row("kind", f"[cyan]{r.kind}[/]  [dim](vLLM-Omni; not linked into opencode)[/]")
        if r.image != recipe_mod.Recipe.image:
            plan.add_row("image", f"[yellow]{r.image}[/]  [dim](not the default)[/]")
        if r.extra_env:
            plan.add_row("env", " ".join(f"{k}={v}" for k, v in r.extra_env.items()))
        plan.add_row("disk", f"{disk_gb} GB")
        if r.speculative:
            plan.add_row("speculative", r.speculative.describe()
                         + "  [dim](bench reports the acceptance rate)[/]")
        plan.add_row("price", f"[bold]{_money(s['dph'])}/hr[/]")
        plan.add_row(
            "auto-destroy",
            f"after {ttl:g}h  →  ~{_money(projected)} max" if ttl > 0 else "[bold red]NONE — bills until you destroy it[/]",
        )
        console.print(Panel(plan, title="about to spend money", border_style="yellow"))

        if not yes and not typer.confirm("Rent this?", default=False):
            console.print("[dim]aborted — nothing rented.[/]")
            raise typer.Exit(1)

        try:
            dep = provision.launch(
                c, r, chosen,
                port=port, disk_gb=disk_gb, ttl_hours=ttl, hf_token=hf_token, public=public,
            )
        except VastError as exc:
            _fail(str(exc))

    # Recorded before the first probe: the model port is not published, so the
    # tunnel is the only way to it and a later `watch` opens it without being told.
    tunnel_mod.want(dep)
    state.save(dep)
    console.print(
        f"[green]rented[/] instance [bold]{dep.instance_id}[/] "
        f"({dep.gpu_label}) at {_money(dep.dph_at_launch)}/hr"
    )
    if ttl > 0:
        console.print(f"[dim]auto-destroy deadline: {time.strftime('%H:%M:%S', time.localtime(dep.deadline))}[/]")

    if watch_after:
        _watch_loop(dep, interval=10.0, set_default=set_default, reap=True,
                    conductor=conductor, cline=cline, on_stall=on_stall)
    else:
        console.print(f"[dim]track it with:[/] gpuctl watch {dep.instance_id}{' --cline' if cline else ''}")


# ------------------------------------------------------------------ ps / watch


def _status_table(snaps: list[Any]) -> Table:
    table = Table(header_style="bold", expand=False)
    table.add_column("instance", style="bold")
    table.add_column("recipe")
    table.add_column("gpu")
    table.add_column("phase")
    table.add_column("age", justify="right")
    table.add_column("spent", justify="right")
    table.add_column("$/hr", justify="right", style="dim")
    table.add_column("ttl left", justify="right")
    table.add_column("detail", style="dim", max_width=46, overflow="ellipsis")
    for snap in snaps:
        dep = snap.dep
        left = "—"
        if dep.ttl_hours > 0:
            remaining = dep.deadline - time.time()
            left = _dur(remaining) if remaining > 0 else "[red]expired[/]"
        table.add_row(
            str(dep.instance_id),
            dep.recipe,
            dep.gpu_label or "?",
            Text(snap.phase.value, style=PHASE_STYLE[snap.phase]),
            _dur(dep.age_hours() * 3600),
            _money(snap.cost),
            f"{dep.dph_at_launch:.3f}",
            left,
            snap.detail or snap.status_msg,
        )
    return table


@app.command()
def ps(
    all_: bool = typer.Option(False, "--all", "-a", help="include destroyed deployments"),
    deep: bool = typer.Option(True, "--deep/--shallow", help="probe the vLLM endpoint too"),
) -> None:
    """List tracked deployments, their phase and what they have cost so far."""
    deps = state.load_all(include_destroyed=all_)
    if not deps:
        console.print("[dim]nothing tracked. `gpuctl up smoke` to start.[/]")
        return
    with _client() as c:
        snaps = [snapshot(c, d, deep=deep) for d in deps]
    console.print(_status_table(snaps))
    total = sum(s.cost for s in snaps if not s.dep.destroyed_at)
    console.print(f"[dim]live spend so far: [/][bold]{_money(total)}[/]")

    wasted = [s for s in snaps if s.phase.wasting_money and not s.dep.destroyed_at]
    if wasted:
        burn = sum(s.dep.dph_at_launch for s in wasted)
        ids = ", ".join(str(s.dep.instance_id) for s in wasted)
        console.print(
            f"\n[bold red]{len(wasted)} deployment(s) billing with no prospect of serving[/] "
            f"({ids}) — burning [bold]{_money(burn)}/hr[/]."
        )
        console.print("[dim]`gpuctl logs <id>` to see why · `gpuctl down <id>` to stop it · "
                      "`gpuctl reap --stalled` for all of them[/]")


def _watch_loop(dep: Deployment, *, interval: float, set_default: bool, reap: bool,
                conductor: bool = False, cline: bool = False, tunnel: bool = False,
                on_stall: str = "warn") -> None:
    """Poll until the box is serving, then wire it into opencode."""
    if cline and dep.kind != "chat":
        _fail("--cline requires a chat model")
    if tunnel and not tunnel_mod.wanted(dep):
        _check_tunnel()
        tunnel_mod.want(dep)
        state.save(dep)
    config_path = opencode.target_path()
    linked = False
    ready_image = False
    tunnel_failed = ""
    with _client() as c, Live(console=console, refresh_per_second=4) as live:
        while True:
            fresh = state.find(dep.instance_id) or dep
            snap = snapshot(c, fresh)

            tunnel_wait = ""
            if snap.tunnel_down:
                # The container is up, so sshd should be. Until the tunnel is,
                # nothing probes the server.
                try:
                    _open_tunnel(c, fresh, snap.instance)
                    snap = snapshot(c, fresh)
                except tunnel_mod.TunnelError as exc:
                    if exc.fatal:
                        tunnel_failed = str(exc)
                        break
                    tunnel_wait = str(exc)

            body = _status_table([snap])
            hint = ""
            if snap.phase is Phase.LOADING:
                hint = "Vast is pulling the image — first boot on a cold host is the slow part."
            elif tunnel_wait:
                hint = f"waiting for the ssh tunnel: {tunnel_wait}"
            elif snap.phase is Phase.RUNNING:
                hint = f"container up; vLLM is downloading/loading {fresh.model}."
            elif snap.phase in (Phase.SERVING, Phase.LINKED):
                hint = f"endpoint: {snap.endpoint}"
            live.update(Panel(body, title=f"watching {dep.instance_id}", subtitle=hint, border_style="cyan"))

            # Linked, but at an address the clients no longer have: a tunnel was
            # asked for after linking, or came back on another local port.
            moved = (snap.phase is Phase.LINKED and bool(snap.endpoint)
                     and fresh.endpoint != snap.endpoint)

            if snap.phase is Phase.LINKED and not moved:
                if cline:
                    _apply_cline(snap)
                break

            if snap.phase is Phase.SERVING and fresh.kind != "chat":
                ready_image = True
                break

            if (snap.phase is Phase.SERVING or moved) and not linked:
                target = Path(fresh.opencode_target) if moved and fresh.opencode_target else config_path
                result = link_opencode(snap, config_path=target, set_default=set_default)
                linked = True
                live.update(Panel(_status_table([snapshot(c, state.find(dep.instance_id) or fresh)]),
                                  title=f"watching {dep.instance_id}", border_style="green"))
                console.print(
                    f"[bold green]opencode configured[/] → provider [bold]{result.provider_id}[/] "
                    f"in {result.path}"
                )
                _report_context(dep.instance_id)
                if result.backup:
                    console.print(f"[dim]backup: {result.backup}[/]")
                if set_default:
                    console.print("[dim]set as opencode's default model.[/]")
                if cline or fresh.notes.get("cline_target"):
                    _apply_cline(snap)
                if conductor:
                    _apply_conductor(state.find(dep.instance_id) or fresh)
                break

            if snap.phase is Phase.STALLED:
                console.print(
                    f"[bold red]stalled[/] — instance {dep.instance_id} has shown no sign of "
                    f"progress for {snap.stalled_for / 60:.0f} minutes while billing "
                    f"{_money(fresh.dph_at_launch)}/hr."
                )
                console.print(f"[dim]spent so far: {_money(snap.cost)} · "
                              f"inspect with `gpuctl logs {dep.instance_id}`[/]")
                if on_stall == "destroy":
                    console.print("[yellow]--on-stall destroy:[/] destroying it now.")
                    _destroy(c, fresh, reason="stalled")
                else:
                    console.print(f"[dim]`gpuctl down {dep.instance_id}` to stop the meter, "
                                  f"or re-run watch to keep waiting.[/]")
                break

            if snap.phase in (Phase.ERROR, Phase.STOPPED, Phase.GONE):
                console.print(f"[bold red]{snap.phase.value}[/]: {snap.detail or snap.status_msg}")
                console.print(f"[dim]logs:[/] gpuctl logs {dep.instance_id}")
                break

            if reap and fresh.expired():
                console.print(f"[bold red]TTL reached[/] — destroying {dep.instance_id} to stop the meter.")
                _destroy(c, fresh, reason="ttl")
                break

            time.sleep(interval)

    if tunnel_failed:
        err.print(f"[bold red]ssh tunnel failed:[/] {tunnel_failed}")
        err.print(f"[yellow]Instance {dep.instance_id} is still running and billing.[/] "
                  f"Fix the key and run `gpuctl watch {dep.instance_id}`, or stop it with "
                  f"`gpuctl down {dep.instance_id}`.")
        raise typer.Exit(1)

    if ready_image:
        deadline = ""
        if dep.ttl_hours > 0:
            deadline = (f"\nAuto-destroy is due at "
                        f"{time.strftime('%H:%M', time.localtime(dep.deadline))}, but only "
                        f"while something runs [bold]gpuctl reap[/] — watch has exited.")
        console.print(
            Panel(
                f"Edit an image:\n\n"
                f"  [bold]gpuctl edit photo.png \"make the sky a sunset\" --on {dep.instance_id}[/]\n\n"
                f"Not linked into opencode: this is an {dep.kind} model.\n"
                f"When you are done: [bold]gpuctl down {dep.instance_id}[/]{deadline}",
                title="ready", border_style="green",
            )
        )

    if linked:
        d = state.find(dep.instance_id)
        model_id = (d.notes.get("linked_model_id") if d else None) or dep.served_name
        console.print(
            Panel(
                f"Use it in opencode:\n\n"
                f"  [bold]opencode --model {dep.provider_id}/{model_id}[/]\n\n"
                f"or pick “{dep.provider_id}” from the model switcher.\n"
                f"When you are done: [bold]gpuctl down {dep.instance_id}[/]",
                title="ready", border_style="green",
            )
        )


@app.command()
def watch(
    ref: Optional[str] = typer.Argument(None, help="instance id or recipe key"),
    interval: float = typer.Option(10.0, "--interval", "-i", help="poll seconds"),
    set_default: bool = typer.Option(False, "--set-default"),
    reap: bool = typer.Option(True, "--reap/--no-reap", help="auto-destroy at the TTL deadline"),
    cline: bool = typer.Option(False, "--cline", help="also configure Cline Plan and Act once serving"),
    conductor: bool = typer.Option(False, "--conductor", help="also set Conductor's default model once serving"),
    tunnel: bool = typer.Option(False, "--tunnel", help="reach vLLM through an SSH tunnel; opencode and Cline get a localhost address"),
    on_stall: str = typer.Option("warn", "--on-stall", help="what to do if it hangs: warn | destroy"),
) -> None:
    """Track a deployment until it serves, then configure opencode."""
    _watch_loop(_need(ref), interval=interval, set_default=set_default, reap=reap,
                conductor=conductor, cline=cline, tunnel=tunnel, on_stall=on_stall)


def _check_tunnel() -> None:
    """Fail before any money is spent if this machine cannot open a tunnel."""
    if not shutil.which("ssh"):
        _fail("gpuctl reaches the model through an SSH tunnel and needs `ssh` on PATH")


def _attacher(client: VastClient, dep: Deployment):
    def attach(public_key: str) -> None:
        try:
            client.attach_ssh_key(dep.instance_id, public_key)
        except VastError as exc:
            raise tunnel_mod.TunnelError(str(exc), fatal=True) from None
        found = tunnel_mod.public_key()
        err.print(f"[dim]the box refused this machine's SSH keys; attached "
                  f"{found[0] if found else 'a local public key'} to instance "
                  f"{dep.instance_id} (this instance only).[/]")
    return attach


def _published_host_keys(client: VastClient, dep: Deployment):
    """The host keys the box printed into its log, read back through Vast's API."""
    def fetch() -> list[tuple[str, str]]:
        try:
            log = client.logs(dep.instance_id, tail=tunnel_mod.HOSTKEY_TAIL, https_only=True)
            return tunnel_mod.parse_host_keys(log, tail=tunnel_mod.HOSTKEY_TAIL)
        except VastError:
            return []
    return fetch


def _say_trust(dep: Deployment, before: str) -> None:
    """Say, once, how the box's SSH host key came to be trusted."""
    now = tunnel_mod.trust(dep.instance_id)
    if not now or now == before:
        return
    prints = ", ".join(tunnel_mod.fingerprints(dep.instance_id))
    if now == tunnel_mod.VERIFIED:
        err.print(f"[dim]ssh host key pinned from the instance's own log, read through Vast's "
                  f"API: {prints}[/]")
    else:
        err.print(f"[yellow]ssh host key trusted on first use:[/] {prints}. Nothing verified it; "
                  f"it is pinned from now on, and a different key later stops the connection.")


def _ssh_access(client: VastClient, dep: Deployment, inst: Optional[dict[str, Any]] = None) -> tuple[str, int]:
    """Make sure this machine can ssh to the box with a pinned host key. Returns (host, port)."""
    inst = inst or client.get_instance(dep.instance_id)
    target = ssh_target(inst) if inst else None
    if not target:
        raise tunnel_mod.TunnelError("no ssh endpoint yet — the instance is probably still loading")
    before = tunnel_mod.trust(dep.instance_id)
    try:
        tunnel_mod.access(dep, target[0], target[1], attach=_attacher(client, dep),
                          host_keys=_published_host_keys(client, dep))
    finally:
        _say_trust(dep, before)
    return target


def _open_tunnel(client: VastClient, dep: Deployment, inst: Optional[dict[str, Any]] = None) -> str:
    """Open the deployment's ssh tunnel, or confirm it is up. Returns the local URL."""
    inst = inst or client.get_instance(dep.instance_id)
    target = ssh_target(inst) if inst else None
    if not target:
        raise tunnel_mod.TunnelError("no ssh endpoint yet — the instance is probably still loading")
    before = tunnel_mod.trust(dep.instance_id)
    try:
        return tunnel_mod.ensure(dep, target[0], target[1], attach=_attacher(client, dep),
                                 host_keys=_published_host_keys(client, dep))
    finally:
        _say_trust(dep, before)


def _check_cline() -> None:
    """Catch incompatible files and conflicting links before renting."""
    root = cline_mod.data_dir()
    if (root / cline_mod.BACKUP).exists():
        _fail("Cline already has a gpuctl link. Unlink it before renting with --cline.")
    try:
        cline_mod.documents(root)
    except (ValueError, OSError) as exc:
        _fail(f"Cannot configure Cline: {exc}")


def _apply_cline(snap: Snapshot) -> None:
    try:
        root = link_cline(snap)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        _fail(f"Could not configure Cline: {exc}. Instance {snap.dep.instance_id} is still "
              f"running. Stop it with gpuctl down {snap.dep.instance_id}.")
    console.print(f"[green]Cline Plan and Act configured[/] in {root}. Reload Cline.")


def _restore_cline(dep: Deployment) -> None:
    try:
        if unlink_cline(dep):
            console.print("[green]Restored Cline settings.[/] Reload Cline.")
    except (ValueError, OSError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        err.print(f"[yellow]Could not restore Cline:[/] {exc}. Retry with "
                  f"gpuctl-cline unlink {dep.instance_id} --data-dir {dep.notes.get('cline_target')}")


# ------------------------------------------------------------- conductor

conductor_app = typer.Typer(
    no_args_is_help=False,
    help="Point Conductor's default model at a gpuctl deployment.",
)
app.add_typer(conductor_app, name="conductor")


@conductor_app.callback(invoke_without_command=True)
def conductor_default(
    ctx: typer.Context,
    settings: Optional[str] = typer.Option(
        None, "--settings",
        help="settings.toml to read (default: ~/.conductor/settings.toml; "
             "pass .conductor/settings.toml for a project's committed defaults)",
    ),
) -> None:
    """Show Conductor's current model settings."""
    if ctx.invoked_subcommand is not None:
        return
    try:
        view = conductor_mod.read(Path(settings).expanduser() if settings else None)
    except conductor_mod.ConductorError as exc:
        _fail(str(exc))
    if not view.exists:
        console.print(f"[yellow]no Conductor settings at[/] {view.path}")
        console.print("[dim]`gpuctl conductor set --create` will write a new file.[/]")
        return

    table = Table(box=None, pad_edge=False)
    table.add_column(style="dim")
    table.add_column()
    table.add_row("settings", str(view.path))
    for key in ("default", "review"):
        table.add_row(f"models.{key}", view.get(key) or "[dim]unset[/]")
    try:
        visible = conductor_mod.visible_models(path=view.path)
    except conductor_mod.ConductorError:
        visible = []
    table.add_row("visible in picker",
                  "\n".join(v.split(":", 1)[-1] for v in visible) if visible
                  else "[yellow]none for opencode — the model switcher will not list it[/]")
    binary = shutil.which("opencode")
    if view.opencode_executable:
        row = view.opencode_executable
        if binary and view.opencode_executable != binary:
            row += f"  [yellow](yours is {binary})[/]"
        table.add_row("opencode path", row)
    else:
        table.add_row("opencode path",
                      "[yellow]unset — Conductor uses its bundled opencode, which cannot "
                      "see gpuctl providers[/]")

    # Say whether the configured model is actually reachable right now.
    live = {d.provider_id: d for d in state.load_all() if d.linked_at}
    current = view.get("default") or ""
    provider = current.split("/")[0]
    if provider in live:
        table.add_row("status", f"[green]points at live deployment {live[provider].instance_id}[/]")
    elif provider.startswith("vast-"):
        table.add_row("status", "[bold red]points at a gpuctl provider that is no longer live[/]")
    console.print(Panel(table, title="conductor", border_style="cyan"))
    if provider.startswith("vast-") and provider not in live:
        console.print("[dim]`gpuctl conductor revert` restores the previous model.[/]")


@conductor_app.command("set")
def conductor_set(
    ref: Optional[str] = typer.Argument(None, help="instance id or recipe key"),
    review: bool = typer.Option(False, "--review", help="also set the code-review model"),
    create: bool = typer.Option(False, "--create", help="write a settings file if none exists"),
    settings: Optional[str] = typer.Option(
        None, "--settings",
        help="settings.toml to edit (default: ~/.conductor/settings.toml)",
    ),
) -> None:
    """Set Conductor's default model to a linked deployment."""
    dep = _need(ref)
    target = Path(settings).expanduser() if settings else conductor_mod.SETTINGS_PATH
    _ensure_conductor_uses_our_opencode(target)
    try:
        ref, previous = set_opencode_default(dep)
        console.print(f"[green]set[/] opencode model = [bold]{ref}[/]"
                      f"[dim]{f'  (was {previous})' if previous else ''}[/]")
    except (opencode.OpencodeError, RuntimeError) as exc:
        _fail(str(exc))
    try:
        if create:
            target.parent.mkdir(parents=True, exist_ok=True)
        edit = link_conductor(dep, also_review=review, path=target)
    except (conductor_mod.ConductorError, RuntimeError) as exc:
        _fail(str(exc))
    for key, value in edit.changed.items():
        was = edit.previous.get(key)
        console.print(f"[green]set[/] models.{key} = [bold]{value}[/]"
                      f"[dim]{f'  (was {was})' if was else '  (was unset)'}[/]")
    console.print(f"[dim]{edit.path}[/]")
    if edit.backup:
        console.print(f"[dim]backup: {edit.backup}[/]")


@conductor_app.command("revert")
def conductor_revert(ref: Optional[str] = typer.Argument(None)) -> None:
    """Restore the Conductor model settings gpuctl changed."""
    dep = state.resolve(ref) if ref else None
    if dep is None:
        candidates = [d for d in state.load_all(include_destroyed=True) if d.conductor_prev]
        if not candidates:
            console.print("[dim]gpuctl has not changed Conductor's settings.[/]")
            return
        dep = candidates[-1]
    try:
        restored = unlink_conductor(dep)
    except conductor_mod.ConductorError as exc:
        _fail(str(exc))
    if restored:
        console.print(f"[green]reverted[/] models.{', models.'.join(sorted(set(restored)))}")
    else:
        console.print("[dim]nothing to revert.[/]")


# -------------------------------------------------------------- link / logs


@app.command()
def link(
    ref: Optional[str] = typer.Argument(None),
    set_default: bool = typer.Option(False, "--set-default"),
    config: Optional[str] = typer.Option(None, "--config", help="opencode config to edit"),
    project: bool = typer.Option(False, "--project", help="write ./opencode.json instead of the global config"),
    cline: bool = typer.Option(False, "--cline", help="also configure Cline Plan and Act once serving"),
    conductor: bool = typer.Option(False, "--conductor", help="also set Conductor's default model"),
    tunnel: bool = typer.Option(False, "--tunnel", help="reach vLLM through an SSH tunnel; opencode and Cline get a localhost address"),
) -> None:
    """Write a serving deployment into opencode's config now."""
    dep = _need(ref)
    if dep.kind != "chat":
        _fail(f"instance {dep.instance_id} serves an {dep.kind} model; opencode needs a chat "
              f"model. Use `gpuctl edit` instead.")
    with _client() as c:
        # A deployment that already has a tunnel keeps it: a plain `link` must
        # not quietly write the public address back into the clients.
        if tunnel or tunnel_mod.wanted(dep):
            try:
                url = _open_tunnel(c, dep)
            except tunnel_mod.TunnelError as exc:
                _fail(f"ssh tunnel: {exc}")
            console.print(f"[green]ssh tunnel[/] {url} → instance {dep.instance_id}")
        snap = snapshot(c, dep)
    if snap.phase not in (Phase.SERVING, Phase.LINKED):
        _fail(f"instance {dep.instance_id} is '{snap.phase.value}', not serving yet ({snap.detail}).")
    result = link_opencode(
        snap, config_path=opencode.target_path(config, project), set_default=set_default
    )
    console.print(f"[green]linked[/] {result.provider_id} → {result.path}")
    _report_context(dep.instance_id)
    if result.backup:
        console.print(f"[dim]backup: {result.backup}[/]")
    # Cline that is already linked to this deployment follows the address too,
    # so the two clients never disagree about where the server is.
    if cline or dep.notes.get("cline_target"):
        _apply_cline(snap)
    if conductor:
        _apply_conductor(state.find(dep.instance_id) or dep)


@app.command()
def unlink(ref: Optional[str] = typer.Argument(None)) -> None:
    """Remove the OpenCode provider, restore linked Cline settings, close any tunnel."""
    dep = _need(ref)
    _restore_cline(dep)
    if unlink_opencode(dep):
        console.print(f"[green]unlinked[/] {dep.provider_id} from {dep.opencode_target}")
    else:
        console.print("[dim]nothing to unlink.[/]")
    if tunnel_mod.stop(dep):
        console.print("[dim]closed the ssh tunnel.[/]")


class _ShareCommand(TyperCommand):
    """`--revoke` with nothing after it still means every share, as it always did."""

    def parse_args(self, ctx, args):
        args = list(args)
        for i, arg in enumerate(args):
            if arg == "--revoke" and (i + 1 == len(args) or args[i + 1].startswith("-")):
                args[i] = "--revoke-all"
        return super().parse_args(ctx, args)


def _share_gate(client: VastClient, dep: Deployment, inst: Optional[dict[str, Any]] = None) -> share_mod.GateClient:
    """The gateway on the box, reached over this machine's own ssh access."""
    try:
        host, port = _ssh_access(client, dep, inst)
    except tunnel_mod.TunnelError as exc:
        raise share_mod.GateError(str(exc)) from None
    return share_mod.GateClient(
        lambda command, data: tunnel_mod.run(dep.instance_id, host, port, command, data))


def _share_rows(client: VastClient, dep: Deployment) -> tuple[list[dict[str, Any]], str]:
    """Every share, and how the box's side of it was learned."""
    if not dep.notes.get(share_mod.GATE):
        return share_mod.listing(dep, None), "not installed"
    try:
        box = _share_gate(client, dep).read("list")      # a listing installs and starts nothing
    except share_mod.ShareError as exc:
        if str(exc) == share_mod.NOT_INSTALLED:
            return share_mod.listing(dep, None), "not installed"
        err.print(f"[yellow]could not ask the box:[/] {exc}. Showing this machine's records only.")
        return share_mod.listing(dep, None), "unreachable"
    return share_mod.listing(dep, box.get("shares") or []), "ok" if box.get("running") else "down"


def _published(inst: dict[str, Any], container_port: Any) -> Optional[tuple[str, int]]:
    """Where a container port is reached from outside: (address, port), if Vast mapped it."""
    url = endpoint_for(inst, int(container_port)) if container_port else None
    if not url:
        return None
    address, _, external = url.removeprefix("http://").rpartition(":")
    return address, int(external)


def _share_status(client: VastClient, dep: Deployment) -> dict[str, Any]:
    """Ask, and only ask. No key is attached, nothing is installed, no record is written."""
    try:
        inst = client.get_instance(dep.instance_id)
    except VastError as exc:
        return share_mod.diagnose(dep, None, f"Vast could not be asked: {exc}")
    if not inst:
        return share_mod.diagnose(dep, None, "the instance is not on the account any more")
    published = bool(_published(inst, dep.notes.get(share_mod.SHARE_PORT))) \
        if dep.notes.get(share_mod.SHARE_PORT) else None
    target = ssh_target(inst)
    if not target:
        return share_mod.diagnose(dep, None, "the instance has no ssh endpoint yet", published)
    if not tunnel_mod.pinned(dep.instance_id):
        return share_mod.diagnose(dep, None, "this machine has not connected to the box yet "
                                  f"(`gpuctl link {dep.instance_id}` does)", published)
    gate = share_mod.GateClient(
        lambda command, data: tunnel_mod.run(dep.instance_id, target[0], target[1], command, data))
    try:
        return share_mod.diagnose(dep, gate.read("status"), "", published)
    except share_mod.ShareError as exc:
        return share_mod.diagnose(dep, None, str(exc), published)


def _print_share_status(report: dict[str, Any]) -> None:
    def yn(value: Any) -> str:
        return "unknown" if value is None else "yes" if value else "no"

    gateway, sync, compat, legacy = (report["gateway"], report.get("sync") or {},
                                     report["compatibility"], report["legacy"])
    table = Table(show_header=False, expand=False)
    table.add_column(style="bold")
    table.add_column(overflow="fold")
    if not gateway["reachable"]:
        table.add_row("gateway", gateway["detail"] if gateway.get("installed") is not False
                      else "not installed (no share has been made on this box)")
    else:
        table.add_row("gateway", ("running" if gateway["running"] else "[bold red]not running[/]")
                      + f", protocol {gateway['version']}, build {gateway['source']}"
                      + ("" if gateway["matches_this_gpuctl"] else " [yellow](differs from this gpuctl)[/]"))
        table.add_row("share sshd", "running" if gateway["share_sshd_running"]
                      else "[bold red]not running[/], though tunnel shares are live"
                      if gateway.get("share_sshd_needed") and gateway["running"]
                      else "stopped (it runs only while a tunnel share is live)")
        table.add_row("in use now", f"{gateway['ssh_connections']} ssh connection(s), "
                      f"{gateway['requests_in_flight']} request(s) in flight")
        box = report.get("box") or {}
        table.add_row("shares on the box", f"{box.get('active', 0)} active, {box.get('expired', 0)} "
                      f"expired, {box.get('revoked', 0)} revoked")
    mine = report["records"]
    table.add_row("shares recorded here", f"{mine['active']} active, {mine['expired']} expired, "
                  f"{mine['revoked']} revoked")
    table.add_row("pending revocations", ", ".join(mine["pending_revocations"]) or "none")
    table.add_row("records match the box", yn(sync.get("in_sync")))
    table.add_row("rental", f"model on loopback: {yn(compat['model_bound_to_loopback'])}; "
                  f"share port: {yn(compat['share_port_published'] if compat['share_port_requested'] else False)}; "
                  f"public port: {yn(compat['public_port_requested'])}")
    table.add_row("legacy", f"{legacy['shares_with_owner_key']} share(s) holding your serving key, "
                  f"{legacy['shares_key_removed']} with the SSH key removed")
    console.print(table)
    for problem in report["problems"]:
        err.print(f"[yellow]•[/] {problem}")
    if not report["problems"]:
        err.print("[green]nothing needs attention.[/]")


def _share_table(rows: list[dict[str, Any]]) -> Table:
    """Narrow terminals fold the dates onto two lines; nothing is ever cut short."""
    table = Table(header_style="bold", expand=False)
    table.add_column("id", no_wrap=True)
    table.add_column("name", overflow="fold")
    table.add_column("kind", no_wrap=True)
    for column in ("created (UTC)", "expires (UTC)"):
        table.add_column(column, overflow="fold")
    table.add_column("status", no_wrap=True)
    table.add_column("last used (UTC)", overflow="fold")
    table.add_column("requests", justify="right")

    def when(stamp: Optional[str], absent: str = "—") -> str:
        return stamp.replace("T", " ") if stamp else absent

    for row in rows:
        style = {"active": "green", "revoking": "bold red", "legacy": "yellow"}.get(row["status"], "dim")
        table.add_row(row["id"], row["name"] or "—", row["kind"], when(row["created_at"]),
                      when(row["expires_at"], "never"), Text(str(row["status"]), style=style),
                      when(row["last_used"]),
                      "—" if row["requests"] is None else str(row["requests"]))
    return table


def _report_revocation(dep: Deployment, result: share_mod.Revocation, as_json: bool) -> None:
    outcomes = result.outcomes
    if as_json:
        typer.echo(json.dumps({"instance_id": dep.instance_id,
                               "complete": result.complete,
                               "ssh_sessions_ended": result.ssh_sessions_ended,
                               "shares": [o.as_dict() for o in outcomes]}, indent=2))
    for outcome in outcomes:
        label = f"{outcome.id}" + (f" ({outcome.name})" if outcome.name else "")
        if outcome.complete:
            err.print(f"[green]revoked[/] {label}: " + "; ".join(
                f"{step} {what}" for step, what in outcome.steps.items()))
        else:
            err.print(f"[bold red]not revoked[/] {label}: {outcome.detail}")
    if result.ssh_sessions_ended:
        err.print(f"{result.ssh_sessions_ended} SSH session(s) ended on instance {dep.instance_id}.")
    if not outcomes:
        err.print(f"[dim]nothing to revoke on instance {dep.instance_id}.[/]")
    if not result.complete:
        err.print(f"[yellow]Revocation is incomplete.[/] Run the same command again to retry; "
                  f"`gpuctl down {dep.instance_id}` ends every share with the instance.")
        raise typer.Exit(1)


@app.command(cls=_ShareCommand)
def share(
    ref: Optional[str] = typer.Argument(None),
    name: Optional[str] = typer.Option(None, "--name", help="a name for this share, to list and revoke it by"),
    ttl: Optional[str] = typer.Option(None, "--ttl", help=f"how long the share lasts: 30m, 8h, 7d (default {share_mod.DEFAULT_TTL})"),
    no_expiry: bool = typer.Option(False, "--no-expiry", help="the share lasts until it is revoked or the instance is destroyed"),
    cline: bool = typer.Option(False, "--cline", help="the command also configures Cline Plan and Act on the other machine"),
    local_port: Optional[int] = typer.Option(None, "--local-port", min=1, max=65535, help="port on the other machine (default: the vLLM port)"),
    as_base64: bool = typer.Option(False, "--base64", help="print one Base64 command to paste on the recipient machine (default)"),
    script: bool = typer.Option(False, "--script", help="print the readable script instead of the one-line command"),
    to: Optional[str] = typer.Option(None, "--to", help="install on this ssh host directly; nothing is printed"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="write the script to this new file (mode 0600) instead of printing it"),
    list_: bool = typer.Option(False, "--list", help="list this deployment's shares"),
    status_: bool = typer.Option(False, "--status", help="report the health of sharing on this deployment; changes nothing"),
    json_: bool = typer.Option(False, "--json", help="with --list, --status or --revoke: machine-readable output on stdout"),
    revoke: Optional[str] = typer.Option(None, "--revoke", help="revoke one share by name or id; with no value, every share"),
    revoke_all: bool = typer.Option(False, "--revoke-all", help="revoke every share of this deployment"),
    rotate: Optional[str] = typer.Option(None, "--rotate", help="revoke this share and issue a new one in its place"),
    public: bool = typer.Option(False, "--public", help="experimental: share the TLS endpoint instead of an SSH tunnel (needs `up --public`)"),
    max_concurrent: Optional[int] = typer.Option(None, "--max-concurrent", min=1, help="requests this share may have in flight at once"),
    rpm: Optional[int] = typer.Option(None, "--rpm", min=1, help="requests per minute for this share"),
    max_requests: Optional[int] = typer.Option(None, "--max-requests", min=1, help="total requests this share may make"),
) -> None:
    """Give another machine its own, revocable access to this deployment."""
    # `gpuctl share --revoke 1234567` used to mean "every share of 1234567".
    if revoke and ref is None and revoke.isdigit() and state.find(int(revoke)) is not None:
        ref, revoke, revoke_all = revoke, None, True
    dep = _need(ref)

    # Everything that can be wrong with the arguments is said before anything is touched.
    modes = [m for m, on in (("--list", list_), ("--status", status_), ("--revoke", bool(revoke)),
                             ("--revoke-all", revoke_all), ("--rotate", bool(rotate))) if on]
    if len(modes) > 1:
        _fail(f"{' and '.join(modes)} cannot be combined", 2)
    creating = not modes or bool(rotate)
    if json_ and creating:
        _fail("--json goes with --list, --status, --revoke or --revoke-all", 2)
    if not creating and any((name, ttl, no_expiry, cline, local_port, as_base64, script, to, output, public,
                             max_concurrent, rpm, max_requests)):
        _fail(f"{modes[0]} takes no other options besides --json", 2)
    seconds: Optional[float] = None
    try:
        if ttl and no_expiry:
            raise share_mod.ShareError("--ttl and --no-expiry cannot be combined")
        if name:
            share_mod.check_name(name)
        if creating and not no_expiry:
            seconds = share_mod.parse_duration(ttl or share_mod.DEFAULT_TTL)
        if to:
            share_mod.check_host(to)
        if sum(map(bool, (as_base64, script, to, output))) > 1:
            raise share_mod.ShareError("pick one delivery method: --base64, --script, --to or --output")
        if public and (cline or local_port):
            raise share_mod.ShareError("--public gives an HTTPS endpoint, not a tunnel: "
                                       "--cline and --local-port do not apply")
        if output is not None and (output.expanduser().exists() or output.expanduser().is_symlink()):
            raise share_mod.ShareError(f"{output} already exists; choose another path or remove it first")
    except share_mod.ShareError as exc:
        _fail(str(exc), 2)

    if status_:
        with _client() as c:
            report = _share_status(c, dep)
        if json_:
            typer.echo(json.dumps(report, indent=2))
        else:
            _print_share_status(report)
        raise typer.Exit(1 if report["problems"] else 0)

    if list_:
        with _client() as c:
            share_mod.sweep(dep)
            dep = state.find(dep.instance_id) or dep
            rows, gateway = _share_rows(c, dep)
        if json_:
            typer.echo(json.dumps({"instance_id": dep.instance_id, "gateway": gateway,
                                   "shares": rows}, indent=2))
        elif rows:
            console.print(_share_table(rows))
            if gateway != "ok":
                err.print(f"[dim]gateway: {gateway}[/]")
        else:
            console.print(f"[dim]no shares on instance {dep.instance_id}.[/]")
        return

    if revoke or revoke_all:
        targets = share_mod.live(dep) if revoke_all else share_mod.find(dep, revoke or "")
        if revoke and not targets:
            known = ", ".join(share_mod.record_id(r) + (f" ({r['name']})" if r.get("name") else "")
                              for r in share_mod.records(dep)) or "none"
            _fail(f"instance {dep.instance_id} has no share called {revoke!r}. Shares: {known}")
        with _client() as c:
            try:
                result = share_mod.revoke(c, dep, lambda: _share_gate(c, dep), targets,
                                          everything=revoke_all and bool(dep.notes.get(share_mod.GATE)))
            except VastError as exc:
                _fail(f"could not reach Vast, so nothing is confirmed revoked: {exc}")
        _report_revocation(dep, result, json_)
        return

    if dep.kind != "chat":
        _fail(f"instance {dep.instance_id} serves an {dep.kind} model; `share` hands out a chat endpoint.")
    limits = {key: value for key, value in (("concurrent", max_concurrent), ("rpm", rpm),
                                            ("requests", max_requests)) if value}
    with _client() as c:
        inst = c.get_instance(dep.instance_id)
        if not inst:
            _fail(f"instance {dep.instance_id} is not on the account any more.")
        if not ssh_target(inst):
            _fail("no ssh endpoint yet — the instance is probably still loading.")
        snap = snapshot(c, dep)
        if snap.phase not in (Phase.SERVING, Phase.LINKED):
            _fail(f"instance {dep.instance_id} is '{snap.phase.value}', not serving yet ({snap.detail}).")
        endpoint = ssh_at = None
        if public:
            endpoint = _published(inst, dep.notes.get("public_port"))
            if not endpoint:
                _fail(f"instance {dep.instance_id} has no public port. Rent with `gpuctl up … --public` "
                      f"to be able to share an HTTPS endpoint; otherwise share the tunnel.")
        else:
            if not dep.notes.get(share_mod.SHARE_PORT):
                _fail(share_mod.no_share_port(dep.instance_id))       # said before the box is touched
            ssh_at = _published(inst, dep.notes.get(share_mod.SHARE_PORT))
            if not ssh_at:
                _fail(f"instance {dep.instance_id} asked for a share port, but Vast lists no "
                      f"mapping for it yet. Try again in a moment.")
        try:
            share_mod.sweep(dep)
            gate = _share_gate(c, dep, inst)
            dep = state.find(dep.instance_id) or dep
            if rotate:
                old = [r for r in share_mod.find(dep, rotate) if r in share_mod.live(dep)]
                if not old:
                    _fail(f"instance {dep.instance_id} has no live share called {rotate!r}.")
                if not share_mod.revoke(c, dep, lambda: gate, old).complete:
                    _fail(f"could not fully revoke {rotate}, so no replacement was issued. "
                          f"Run `gpuctl share {dep.instance_id} --revoke {rotate}` to see why.")
                err.print(f"[green]revoked[/] {rotate}; issuing its replacement.")
                first = old[0]
                name = name or first.get("name") or None
                limits = limits or dict(first.get("limits") or {})
                cline = cline or bool(first.get("cline"))
                if not ttl and not no_expiry:
                    left = None if first.get("expires_at") is None else first["expires_at"] - time.time()
                    seconds = left if left is None or left > share_mod.MIN_TTL else share_mod.MIN_TTL
                dep = state.find(dep.instance_id) or dep
            block, model_id = serving_provider(snap)
            made = share_mod.create(
                dep, gate, name=name or "", ttl=seconds, block=block, model_id=model_id,
                ssh_at=ssh_at, with_cline=cline, local_port=local_port, limits=limits,
                public=endpoint)
        except typer.Exit:
            raise
        except (share_mod.ShareError, VastError, RuntimeError) as exc:
            _fail(share_mod.redact(str(exc), dep.serve_key))

        record, delivered = made.record, "printed"
        try:
            if to:
                code, said = share_mod.install_to(to, made.script)
                said = share_mod.redact(said, made.token, dep.serve_key).strip()
                if said:
                    err.print(said, markup=False, highlight=False)
                if code != 0:
                    raise share_mod.ShareError(f"installing on {to} failed (ssh exit status {code})")
                delivered = f"installed on {to}"
            elif output is not None:
                share_mod.write_private(output, made.script)
                delivered = f"written to {output}"
            else:
                # The command goes to stdout alone, so it can be piped: the rest is stderr.
                typer.echo(made.script if script else share_mod.one_liner(made.script))
        except (share_mod.ShareError, OSError, KeyboardInterrupt) as exc:
            # A share nobody received is not left live.
            undone = share_mod.revoke(c, dep, lambda: gate, [record])
            left = "The share was withdrawn." if undone.complete else (
                f"The share could not be fully withdrawn; run `gpuctl share {dep.instance_id} "
                f"--revoke {record['id']}`.")
            why = "interrupted" if isinstance(exc, KeyboardInterrupt) else str(exc)
            _fail(f"{why}. {left}")

    share_mod.audit("delivered", dep.instance_id, id=record["id"], name=record.get("name") or "",
                    how="ssh" if to else "file" if output is not None else "stdout")
    label = record["id"] + (f" ({record['name']})" if record.get("name") else "")
    until = share_mod.iso(record["expires_at"]) or "the instance is destroyed (no expiry)"
    err.print(f"[green]shared[/] instance {dep.instance_id} ({model_id}) as [bold]{label}[/], "
              f"{delivered}. Good until {until}.")
    for warning in made.warnings:
        err.print(f"[yellow]note:[/] {warning}")
    if public:
        err.print("[yellow]It contains a credential:[/] a token of its own for the model, used "
                  "over TLS with the certificate that travels with it.")
        err.print("[yellow]--public is experimental:[/] the endpoint is open to the internet, its "
                  "certificate lasts 90 days and is not renewed, and it has not been validated on "
                  "a rented instance. See docs/GATEWAY.md.")
    else:
        how = ("itself checked against the instance's Vast log"
               if tunnel_mod.trust(dep.instance_id) == tunnel_mod.VERIFIED
               else "itself trusted on first use, not verified")
        err.print(f"[yellow]It contains credentials:[/] a new SSH key that can only forward port "
                  f"{share_mod.gate_port(dep)} of this instance, and a token of its own for the "
                  f"model. Your serving key is not in it.")
        kind, _, blob = made.host_key.partition(" ")
        err.print(f"[dim]The other machine connects to a separate sshd on the box, for shares only, "
                  f"and will accept only its host key: {kind} {tunnel_mod.fingerprint(blob)}. This "
                  f"machine read that key from the box over its own ssh session ({how}).[/]")
    if to:
        err.print(f"[dim]Nothing was printed or written here. On {to}: "
                  f"~/.gpuctl-share/{dep.instance_id}/share up|down.[/]")
    elif output is not None:
        err.print(f"[dim]Copy {output} to the other machine over a private channel, run "
                  f"`bash {output.name}` there, then delete both copies.[/]")
    else:
        if sys.stdout.isatty():
            err.print("[yellow]It is now in this terminal's scrollback[/], and pasting it into a "
                      "shell puts it in that shell's history. `--to HOST` and `--output FILE` avoid both.")
        if not public:
            err.print(f"[dim]Run it on the other machine{', with Cline closed' if cline else ''}.[/]")
    err.print(f"[dim]Take it back with `gpuctl share {dep.instance_id} --revoke {record['id']}`; "
              f"see all with `gpuctl share {dep.instance_id} --list`.[/]")


@app.command()
def logs(
    ref: Optional[str] = typer.Argument(None),
    tail: int = typer.Option(200, "--tail", "-n"),
) -> None:
    """Fetch container logs (including vLLM's startup output)."""
    dep = _need(ref)
    with _client() as c:
        try:
            console.print(c.logs(dep.instance_id, tail=tail))
        except VastError as exc:
            _fail(str(exc))


@app.command()
def ssh(
    ref: Optional[str] = typer.Argument(None),
    exec_: bool = typer.Option(False, "--exec", help="run ssh instead of printing the command"),
    tunnel: bool = typer.Option(False, "--tunnel", help="forward the vLLM port to localhost"),
) -> None:
    """Print (or run) the ssh command for a deployment."""
    dep = _need(ref)
    with _client() as c:
        inst = c.get_instance(dep.instance_id)
    if not inst:
        _fail(f"instance {dep.instance_id} is not on the account any more.")
    target = ssh_target(inst)
    if not target:
        _fail("no ssh endpoint yet — the instance is probably still loading.")
    host, port = target
    cmd = ["ssh", "-p", str(port), f"root@{host}"]
    if tunnel:
        cmd[1:1] = ["-L", f"{dep.port}:localhost:{dep.port}"]
    if exec_:
        raise typer.Exit(subprocess.call(cmd))
    console.print(" ".join(cmd))


# ----------------------------------------------------------------- ledger


@app.command()
def ledger(
    limit: int = typer.Option(0, "--limit", "-n", help="show only the most recent N (0 = all)"),
    as_json: bool = typer.Option(False, "--json", help="machine-readable output"),
    reconcile: bool = typer.Option(True, "--reconcile/--no-reconcile",
                                   help="cross-check the total against your Vast balance"),
) -> None:
    """Running account: every instance rented, whether it served, and what it cost."""
    deps = state.load_all(include_destroyed=True)
    if not deps:
        console.print("[dim]nothing rented yet.[/]")
        return
    deps.sort(key=lambda d: d.created_at)
    shown = deps[-limit:] if limit else deps
    summary = ledger_mod.summarise(deps)

    check = None
    if reconcile:
        try:
            with _client() as client:
                check = ledger_mod.reconcile(client)
        except (ConfigError, VastError):
            check = None

    if as_json:
        import json as _json

        console.print(_json.dumps({
            "instances": [{
                "instance_id": d.instance_id, "recipe": d.recipe, "model": d.model,
                "gpu": d.gpu_label, "created_at": d.created_at,
                "destroyed_at": d.destroyed_at, "ran_hours": round(d.age_hours(), 4),
                "served": d.succeeded,
                "time_to_serve_s": round(d.time_to_serve) if d.time_to_serve else None,
                "outcome": d.outcome, "dph": d.dph_at_launch,
                "cost": round(d.accrued_cost(), 4),
            } for d in shown],
            "summary": {
                "launched": summary.launched, "served": summary.served,
                "failed": summary.failed, "success_rate": summary.success_rate,
                "total_cost": round(summary.total_cost, 4),
                "cost_served": round(summary.cost_served, 4),
                "cost_wasted": round(summary.cost_wasted, 4),
                "runtime_hours": round(summary.runtime_hours, 4),
                "live": summary.live, "live_dph": summary.live_dph,
                "median_time_to_serve_s": (round(summary.median_time_to_serve)
                                           if summary.median_time_to_serve else None),
                "cost_per_working_box": (round(summary.mean_cost_per_success, 4)
                                         if summary.mean_cost_per_success else None),
            },
            "vast_account": (None if not check else {
                "credit_remaining": round(check.credit_remaining, 4),
                "credits_added": check.credits_added,
                "actual_spend": (round(check.actual_spend, 4)
                                 if check.actual_spend is not None else None),
            }),
        }, indent=2))
        return

    table = Table(title="gpuctl ledger", header_style="bold")
    table.add_column("instance", style="bold")
    table.add_column("recipe")
    table.add_column("gpu")
    table.add_column("started", style="dim")
    table.add_column("ran", justify="right")
    table.add_column("to serve", justify="right")
    table.add_column("outcome")
    table.add_column("$/hr", justify="right", style="dim")
    table.add_column("cost", justify="right", style="bold")
    for d in shown:
        tts = d.time_to_serve
        table.add_row(
            str(d.instance_id), d.recipe, d.gpu_label or "?",
            time.strftime("%m-%d %H:%M", time.localtime(d.created_at)),
            _dur(d.ran_seconds()),
            _dur(tts) if tts else "—",
            Text(d.outcome, style="green" if d.succeeded else "red"),
            f"{d.dph_at_launch:.3f}",
            _money(d.accrued_cost()),
        )
    console.print(table)

    body = Table(box=None, pad_edge=False)
    body.add_column(style="dim")
    body.add_column()
    rate = summary.success_rate
    body.add_row("instances", f"{summary.launched} rented — "
                              f"[green]{summary.served} served[/], [red]{summary.failed} never did[/]"
                              + (f"  ({rate:.0%} success)" if rate is not None else ""))
    body.add_row("runtime", f"{summary.runtime_hours:.2f} GPU-hours billed")
    body.add_row("total spend", f"[bold]{_money(summary.total_cost)}[/]")
    if summary.launched != summary.served:
        frac = summary.wasted_fraction
        body.add_row("  on boxes that served", _money(summary.cost_served))
        body.add_row("  on boxes that did not", f"[red]{_money(summary.cost_wasted)}[/]"
                     + (f"  ({frac:.0%} of spend)" if frac is not None else ""))
    if summary.mean_cost_per_success:
        body.add_row("cost per working box", _money(summary.mean_cost_per_success)
                     + "  [dim](total spend ÷ boxes that served)[/]")
    if summary.median_time_to_serve:
        body.add_row("median time to serve", _dur(summary.median_time_to_serve))
    if summary.live:
        body.add_row("live now", f"[yellow]{summary.live} instance(s) billing "
                                 f"{_money(summary.live_dph)}/hr[/]")
    console.print(Panel(body, title="summary", border_style="cyan"))

    if check:
        line = f"Vast credit remaining [bold]{_money(check.credit_remaining)}[/]"
        actual = check.actual_spend
        if actual is not None:
            drift = actual - summary.total_cost
            line += (f" of {_money(check.credits_added)} added → "
                     f"[bold]{_money(actual)}[/] actually spent")
            line += (f"\n[dim]our estimate is {_money(abs(drift))} "
                     f"{'under' if drift > 0 else 'over'}; Vast bills storage separately "
                     f"and keeps charging for disk on stopped instances.[/]")
        console.print(line)
    console.print("[dim]cost = billable hours × the rate agreed at launch; Vast exposes no "
                  "per-instance charge rows to read back.[/]")


# ------------------------------------------------------------ down / reap


def _ensure_conductor_uses_our_opencode(path: Path | None = None) -> None:
    """Make sure Conductor drives the opencode that has our provider.

    Conductor ships its own opencode binary which runs with its own data
    directory, so it never sees ~/.config/opencode/opencode.json. Selecting a
    gpuctl provider then fails with "OpenCode did not load the model … within
    15s", because Conductor is asking a different opencode about a provider it
    has never heard of. This is deliberately not reverted on teardown — it is a
    global "use my opencode" choice, correct regardless of what is running.
    """
    binary = shutil.which("opencode")
    if not binary:
        return
    try:
        view = conductor_mod.read(path)
    except conductor_mod.ConductorError:
        return
    if not view.exists:
        return
    current = view.opencode_executable
    if current == binary:
        return
    if current:
        err.print(f"[yellow]note:[/] Conductor is set to use {current}, not {binary}. "
                  f"If a gpuctl model fails to load, that is the likely reason.")
        return
    try:
        edit = conductor_mod.set_opencode_executable(binary, path=path)
    except conductor_mod.ConductorError as exc:
        err.print(f"[yellow]could not set Conductor's opencode path:[/] {exc}")
        return
    if edit.changed:
        console.print(f"[green]Conductor opencode path[/] → [bold]{binary}[/]"
                      f"[dim]  (was unset, so Conductor used its bundled opencode, "
                      f"which cannot see gpuctl providers)[/]")


def _report_context(instance_id: int) -> None:
    """Say what context window was advertised to opencode, and why."""
    dep = state.find(instance_id)
    if not dep or not dep.notes.get("context_len"):
        return
    console.print(
        f"[dim]context[/] [bold]{int(dep.notes['context_len']):,}[/] tokens "
        f"(max output {int(dep.notes.get('max_output', 0)):,}) "
        f"[dim]— {dep.notes.get('context_source', '')}[/]"
    )


def _apply_conductor(dep: Deployment) -> None:
    """Point both opencode and Conductor at this deployment.

    Conductor delegates model choice to opencode, so setting only Conductor's
    `models.default` leaves opencode itself still configured for whatever it was
    on before. Both are set together.
    """
    _ensure_conductor_uses_our_opencode()
    try:
        ref, previous = set_opencode_default(dep)
    except (opencode.OpencodeError, RuntimeError) as exc:
        err.print(f"[yellow]opencode default not set:[/] {exc}")
    else:
        console.print(f"[green]opencode default model[/] → [bold]{ref}[/]"
                      f"[dim]  (was {previous or 'unset'})[/]")
    try:
        edit = link_conductor(dep)
    except (conductor_mod.ConductorError, RuntimeError) as exc:
        err.print(f"[yellow]Conductor not updated:[/] {exc}")
        return
    console.print(f"[green]Conductor default model[/] → [bold]{edit.changed['default']}[/]"
                  f"[dim]  (was {edit.previous.get('default') or 'unset'})[/]")


def _destroy(client: VastClient, dep: Deployment, reason: str = "manual") -> None:
    try:
        client.destroy_instance(dep.instance_id)
    except VastError as exc:
        err.print(f"[yellow]destroy call failed:[/] {exc}")
    _restore_cline(dep)
    unlink_opencode(dep)
    tunnel_mod.stop(dep, forget=True)
    # Never leave Conductor pointing at a destroyed instance.
    try:
        if unlink_conductor(dep):
            console.print("[dim]reverted Conductor's model setting.[/]")
    except conductor_mod.ConductorError as exc:
        err.print(f"[yellow]could not revert Conductor:[/] {exc}")
    # Every share's key, token and gateway lived on the box and went with it.
    ended = share_mod.close_all(dep, reason)
    if ended:
        console.print(f"[dim]ended {ended} share(s) with the instance.[/]")
    dep.close(reason)
    state.save(dep)


@app.command()
def down(
    ref: Optional[str] = typer.Argument(None),
    all_: bool = typer.Option(False, "--all", help="destroy every tracked deployment"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Destroy an instance and restore linked client settings."""
    targets = state.load_all() if all_ else [_need(ref)]
    if not targets:
        console.print("[dim]nothing to destroy.[/]")
        return
    for dep in targets:
        if not yes:
            spent = _money(dep.accrued_cost())
            if not typer.confirm(f"Destroy {dep.instance_id} ({dep.gpu_label}, ~{spent} spent)?", default=True):
                continue
        with _client() as c:
            _destroy(c, dep)
        console.print(f"[green]destroyed[/] {dep.instance_id} — meter stopped (~{_money(dep.accrued_cost())} spent)")


@app.command()
def reap(
    yes: bool = typer.Option(False, "--yes", "-y", help="destroy expired deployments without asking"),
    stalled: bool = typer.Option(False, "--stalled", help="also destroy deployments that have hung"),
) -> None:
    """Destroy any tracked deployment past its TTL. Safe to run from cron."""
    # Shares that ran out of time. The box stopped serving them at the deadline
    # by itself; this only brings this machine's record up to date.
    for dep in state.load_all():
        cleared = share_mod.sweep(dep) if not dep.expired() else 0
        if cleared:
            console.print(f"[dim]{cleared} share(s) on {dep.instance_id} have expired.[/]")
    targets: list[tuple[Deployment, str]] = [
        (d, f"{_dur(time.time() - d.deadline)} past its TTL") for d in state.load_all() if d.expired()
    ]
    if stalled:
        seen = {d.instance_id for d, _ in targets}
        with _client() as c:
            for dep in state.load_all():
                if dep.instance_id in seen:
                    continue
                snap = snapshot(c, dep)
                if snap.phase is Phase.STALLED:
                    targets.append((dep, f"stalled for {snap.stalled_for / 60:.0f}m"))
    if not targets:
        console.print("[dim]nothing expired" + (" or stalled" if stalled else "") + ".[/]")
        return
    for dep, why in targets:
        if not yes and not typer.confirm(f"{dep.instance_id} is {why}. Destroy?", default=True):
            continue
        with _client() as c:
            _destroy(c, dep, reason="stalled" if "stalled" in why else "ttl")
        console.print(f"[green]reaped[/] {dep.instance_id} — {why} (~{_money(dep.accrued_cost())} spent)")


# ------------------------------------------------------------------- bench


def _spec_counters(endpoint: str, serve_key: str) -> "spec_mod.Acceptance | None":
    """Read vLLM's speculative counters, or None if the server is not drafting."""
    import httpx

    try:
        r = httpx.get(endpoint.rstrip("/") + "/metrics", timeout=10,
                      headers={"Authorization": f"Bearer {serve_key}"})
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    return spec_mod.parse_metrics(r.text)


def _spec_delta(
    before: "spec_mod.Acceptance | None", after: "spec_mod.Acceptance | None"
) -> "spec_mod.Acceptance | None":
    if after is None:
        return None
    if before is None:
        return after
    delta = spec_mod.Acceptance(
        accepted=after.accepted - before.accepted,
        drafted=after.drafted - before.drafted,
        drafts=after.drafts - before.drafts,
    )
    # Nothing drafted during the run: fall back to the lifetime figures rather
    # than reporting a meaningless zero.
    return delta if delta.drafted > 0 else after

# A reasoning model streams its thinking in `delta.reasoning` (or
# `reasoning_content`, depending on the vLLM parser) and may emit no `content` at
# all inside the token budget. Those are still generated tokens costing the same
# decode time, so all of them count. Keying on `content` alone made bench report
# "no tokens were streamed back" against Qwen3.8, which spent 30 of 34 tokens
# thinking and whose only `content` chunk was an empty string.
TOKEN_DELTA_FIELDS = ("content", "reasoning", "reasoning_content")
REASONING_DELTA_FIELDS = ("reasoning", "reasoning_content")


def _delta_token(delta: dict[str, Any]) -> tuple[str, bool] | None:
    """Extract (text, is_reasoning) from a streamed delta, or None if it has no token."""
    for field in TOKEN_DELTA_FIELDS:
        value = delta.get(field)
        if isinstance(value, str) and value:
            return value, field in REASONING_DELTA_FIELDS
    return None


@app.command()
def edit(
    image: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True,
                                 help="the image to edit"),
    prompt: str = typer.Argument(..., help="the change to make, in plain words"),
    ref: Optional[str] = typer.Option(None, "--on", help="instance id or recipe key (default: the only one)"),
    out: Optional[Path] = typer.Option(None, "--out", "-o",
                                       help="output file (default: <image>.edited.png, never overwritten)"),
    also: list[Path] = typer.Option([], "--with", exists=True, dir_okay=False,
                                    help="extra reference image; repeat for more (the server takes up to 4 in all)"),
    steps: int = typer.Option(images_mod.DEFAULT_STEPS, "--steps", help="denoising steps; fewer is faster and rougher"),
    cfg: float = typer.Option(images_mod.DEFAULT_TRUE_CFG, "--cfg", help="true CFG scale; 1 turns CFG off"),
    negative: str = typer.Option(images_mod.DEFAULT_NEGATIVE, "--negative", help="what to steer away from"),
    seed: Optional[int] = typer.Option(None, "--seed", help="fix for a repeatable result"),
    size: str = typer.Option("auto", "--size", help="WIDTHxHEIGHT, or auto to follow the input"),
) -> None:
    """Edit an image on a serving image-edit deployment."""
    dep = _need(ref)
    if dep.kind == "chat":
        _fail(f"instance {dep.instance_id} serves a chat model ({dep.model}). "
              f"Start an image model first, e.g. `gpuctl up qwen-image-edit`.")
    with _client() as c:
        snap = snapshot(c, dep)
    if snap.phase is not Phase.SERVING or not snap.endpoint:
        _fail(f"instance {dep.instance_id} is '{snap.phase.value}', not serving "
              f"({snap.detail or snap.status_msg}).")

    inputs = [image, *also]
    target = images_mod.output_path(image, out)
    console.print(f"[dim]editing {', '.join(str(p) for p in inputs)} on {dep.instance_id} "
                  f"({dep.gpu_label}) — {steps} steps…[/]")
    try:
        result = images_mod.edit(
            snap.endpoint, dep.serve_key, inputs, prompt,
            steps=steps, true_cfg=cfg, negative=negative, seed=seed, size=size,
        )
    except images_mod.ImageEditError as exc:
        _fail(f"edit failed: {exc}")
    target.write_bytes(result.image)
    peak = result.peak_memory_mb
    extra = f", peak {peak / 1024:.1f} GiB VRAM" if peak else ""
    console.print(f"[green]wrote[/] {target}  [dim]({result.seconds:.1f}s{extra})[/]")


@app.command()
def bench(
    ref: Optional[str] = typer.Argument(None),
    prompt: str = typer.Option(
        "Write a detailed technical explanation of how paged attention works in vLLM.",
        "--prompt", "-p",
    ),
    max_tokens: int = typer.Option(256, "--max-tokens"),
) -> None:
    """Measure real decode tok/s — the number every estimate above is missing."""
    import json

    import httpx

    dep = _need(ref)
    if dep.kind != "chat":
        _fail(f"instance {dep.instance_id} serves an {dep.kind} model, which has no tok/s. "
              f"`gpuctl edit` reports seconds per image instead.")
    with _client() as c:
        snap = snapshot(c, dep)
    if snap.phase not in (Phase.SERVING, Phase.LINKED) or not snap.endpoint:
        _fail(f"instance {dep.instance_id} is '{snap.phase.value}', not serving.")

    model_id = (snap.probe.best_model if snap.probe else None) or dep.served_name
    ok, msg = completion_smoke(snap.endpoint, dep.serve_key, model_id)
    if not ok:
        _fail(f"smoke test failed: {msg}")

    # Speculative counters are cumulative over the server's life, so snapshot
    # them either side of the run and diff — otherwise the smoke test and every
    # earlier request are mixed into the acceptance rate.
    before = _spec_counters(snap.endpoint, dep.serve_key)

    url = snap.endpoint.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        # Count tokens the way the server counts them. One SSE chunk usually
        # carries one token, but that is a convention, not a guarantee.
        "stream_options": {"include_usage": True},
    }
    # A reasoning model streams its thinking in `delta.reasoning` (or
    # `reasoning_content`, depending on the parser) and may emit no `content` at
    # all within the token budget. Those are still generated tokens costing the
    # same decode time, so all of them count — keying on `content` alone made
    # bench report "no tokens were streamed back" against Qwen3.8, which spent
    # 30 of 34 tokens thinking.
    started = time.perf_counter()
    first_token_at: float | None = None
    tokens = 0
    reasoning_chunks = 0
    reported: int | None = None
    reported_reasoning: int | None = None
    with httpx.stream(
        "POST", url, json=body, timeout=600.0,
        headers={"Authorization": f"Bearer {dep.serve_key}"},
    ) as r:
        if r.status_code != 200:
            _fail(f"HTTP {r.status_code}: {r.read()[:200]!r}")
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except ValueError:
                continue
            if event.get("usage"):
                usage = event["usage"]
                reported = usage.get("completion_tokens")
                details = usage.get("completion_tokens_details") or {}
                reported_reasoning = details.get("reasoning_tokens")
            choices = event.get("choices") or []
            delta = (choices[0].get("delta") or {}) if choices else {}
            found = _delta_token(delta)
            if found is None:
                continue
            if found[1]:
                reasoning_chunks += 1
            if first_token_at is None:
                first_token_at = time.perf_counter()
            tokens += 1
    finished = time.perf_counter()

    if not tokens or first_token_at is None:
        _fail("no tokens were streamed back — the server accepted the request but "
              "produced nothing. Check `gpuctl logs` for the model's own errors.")
    ttft = first_token_at - started
    decode_s = max(finished - first_token_at, 1e-6)
    counted = reported or tokens
    tokps = (counted - 1) / decode_s if counted > 1 else 0.0

    est = dep.notes.get("est_tokps", "?")
    table = Table(box=None, pad_edge=False)
    table.add_column(style="dim")
    table.add_column()
    table.add_row("hardware", f"{dep.gpu_label}  ({_money(dep.dph_at_launch)}/hr)")
    table.add_row("model", model_id)
    table.add_row("TTFT", f"{ttft * 1000:.0f} ms")
    after = _spec_counters(snap.endpoint, dep.serve_key)
    acceptance = _spec_delta(before, after)

    source = "server-reported" if reported else "chunk count"
    table.add_row("decode", f"[bold]{tokps:.1f} tok/s[/]  ({counted} tokens, {source}, in {decode_s:.1f}s)")
    thinking = reported_reasoning if reported_reasoning is not None else reasoning_chunks
    if thinking:
        table.add_row("of which reasoning", f"{thinking} tokens "
                      f"({thinking / counted:.0%} of the budget spent thinking)")
    table.add_row("ITL / TPOT", f"{1000 / tokps:.0f} ms" if tokps else "—")
    if acceptance:
        rate = acceptance.rate
        per = acceptance.tokens_per_draft
        table.add_row("speculative", (
            f"{rate:.0%} of drafts accepted" if rate is not None else "no drafts")
            + (f", {per:.2f} tokens per draft round" if per else ""))
        if rate is not None and rate < 0.3:
            table.add_row("", "[yellow]low acceptance — speculation may be costing "
                              "more than it saves here[/]")
    table.add_row("doc estimate", f"{est}   [dim]({dep.notes.get('doc_ref', '')})[/]")
    table.add_row("cost of this run", _money(dep.dph_at_launch * (finished - started) / 3600))
    console.print(Panel(table, title="measured", border_style="green"))


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:
        err.print("\n[dim]interrupted — instances are still running; `gpuctl ps` to check.[/]")
        sys.exit(130)


if __name__ == "__main__":
    main()
