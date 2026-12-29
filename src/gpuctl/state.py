"""Local record of what we have rented.

Vast is the source of truth for instance *state*; this file is the source of
truth for our *intent* — which model we asked for, the serving key we minted,
the auto-destroy deadline, and which opencode config we edited so we can undo
it cleanly on teardown.
"""
from __future__ import annotations

import contextlib
import copy
import fcntl
import json
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import STATE_FILE, ensure_dirs


@dataclass
class Deployment:
    instance_id: int
    recipe: str
    model: str
    served_name: str
    offer_id: int
    port: int
    serve_key: str
    created_at: float
    ttl_hours: float
    dph_at_launch: float
    gpu_label: str = ""
    label: str = ""
    opencode_provider: str = ""
    opencode_target: str = ""
    # Last observed sign of forward progress, and when we saw it. Persisted so
    # any command (ps, watch, reap) can spot a stall — the failure mode that
    # matters most is a box that hangs while nobody is watching.
    progress_marker: str = ""
    progress_at: float = 0.0
    log_size: int = 0          # last observed container-log length
    log_checked_at: float = 0.0  # when we last paid for a log fetch
    conductor_target: str = ""
    # [models] keys we overwrote, and their prior values (None = key was absent).
    conductor_prev: dict[str, Any] = field(default_factory=dict)
    endpoint: str = ""
    linked_at: float | None = None
    served_at: float | None = None   # first time /v1/models answered — the success marker
    destroyed_at: float | None = None
    final_cost: float | None = None  # spend frozen at teardown
    end_reason: str = ""             # manual | ttl | stalled | error
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        """recipes.KINDS; records written before the field existed were all chat."""
        return str(self.notes.get("kind") or "chat")

    @property
    def provider_id(self) -> str:
        return self.opencode_provider or f"vast-{self.instance_id}"

    @property
    def deadline(self) -> float:
        return self.created_at + self.ttl_hours * 3600.0

    def expired(self, now: float | None = None) -> bool:
        if self.ttl_hours <= 0:
            return False
        return (now or time.time()) >= self.deadline

    def ran_seconds(self, now: float | None = None) -> float:
        """Billable lifetime: creation until teardown, or until now if still up.

        The clamp matters. Without it a destroyed instance keeps accruing
        forever — a box that ran 34 minutes was reporting $353 of spend two
        weeks later.
        """
        end = self.destroyed_at or (now or time.time())
        return max(0.0, end - self.created_at)

    def age_hours(self, now: float | None = None) -> float:
        return self.ran_seconds(now) / 3600.0

    def accrued_cost(self, now: float | None = None) -> float:
        """Spend estimate: billable hours x the rate agreed at launch.

        Vast bills from creation, including the image download, so provisioning
        time counts. Once torn down the figure is frozen in `final_cost` so the
        ledger stays stable.
        """
        if self.final_cost is not None:
            return self.final_cost
        return self.age_hours(now) * self.dph_at_launch

    @property
    def first_served_at(self) -> float | None:
        """When the model first answered.

        `linked_at` is a sound fallback for records written before `served_at`
        existed: a deployment is only ever linked into opencode *after* its
        /v1/models probe succeeded, so a link timestamp proves it served.
        """
        return self.served_at or self.linked_at

    @property
    def succeeded(self) -> bool:
        """Did this instance ever actually serve a model?

        `notes["linked_model_id"]` is the durable witness. It is written only by
        link_opencode, which runs only after a /v1/models probe succeeded — and
        unlike `linked_at`, teardown does not clear it. (Teardown *does* clear
        linked_at, since that means "currently linked", which is why it cannot
        be the sole record.)
        """
        return (self.first_served_at is not None
                or bool(self.notes.get("linked_model_id")))

    @property
    def time_to_serve(self) -> float | None:
        """Seconds from renting to the model answering — provisioning latency."""
        served = self.first_served_at
        if served is None:
            return None
        return max(0.0, served - self.created_at)

    @property
    def outcome(self) -> str:
        if not self.destroyed_at:
            return "serving" if self.succeeded else "starting"
        if self.succeeded:
            return "served"
        return f"never served ({self.end_reason})" if self.end_reason else "never served"

    def close(self, reason: str, now: float | None = None) -> None:
        """Freeze the record at teardown."""
        now = now or time.time()
        self.destroyed_at = now
        self.final_cost = self.ran_seconds(now) / 3600.0 * self.dph_at_launch
        self.end_reason = reason


def new_serve_key() -> str:
    return "sk-vast-" + secrets.token_urlsafe(24)


# ------------------------------------------------------------------ the file
#
# Several gpuctl processes write this file: a `watch` loop, the tunnel
# supervisor, `reap` from cron, `share` on demand. Three rules keep them from
# undoing each other:
#
#   1. Every write happens under one lock (`deployments.lock`), and re-reads
#      the file inside it.
#   2. A writer only overwrites what it changed. Each Deployment remembers the
#      values it was loaded with; on save, a field (or a `notes` key) that still
#      has its loaded value is taken from the file instead, where another
#      process may have changed it since.
#   3. The file is replaced in one step, from a private temporary that was
#      written out in full first. An interrupted write leaves the old file.

_guard = threading.RLock()
_held: dict[str, Any] = {"fd": -1, "depth": 0}


@contextlib.contextmanager
def locked() -> Iterator[None]:
    """Hold the state lock. Re-entrant in a thread; exclusive across processes."""
    with _guard:
        if _held["depth"] == 0:
            ensure_dirs()
            fd = os.open(str(STATE_FILE.with_name("deployments.lock")), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
            except BaseException:
                os.close(fd)
                raise
            _held["fd"] = fd
        _held["depth"] += 1
        try:
            yield
        finally:
            _held["depth"] -= 1
            if _held["depth"] == 0:
                os.close(_held["fd"])       # closing the descriptor releases the lock
                _held["fd"] = -1


def _read_raw() -> dict[str, Any]:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"deployments": []}
    if not isinstance(data, dict) or not isinstance(data.get("deployments"), list):
        return {"deployments": []}
    return data


def _from_row(row: Any) -> Deployment | None:
    if not isinstance(row, dict):
        return None
    known = Deployment.__dataclass_fields__
    try:
        dep = Deployment(**{k: v for k, v in row.items() if k in known})
    except TypeError:
        return None
    if not isinstance(dep.notes, dict):
        dep.notes = {}
    _remember(dep)
    return dep


def _remember(dep: Deployment) -> None:
    """Record what the file held for this deployment, to tell later what the caller changed."""
    dep.__dict__["_base"] = copy.deepcopy(asdict(dep))


def load_all(include_destroyed: bool = False) -> list[Deployment]:
    out: list[Deployment] = []
    for row in _read_raw().get("deployments", []):
        dep = _from_row(row)
        if dep is None or (dep.destroyed_at and not include_destroyed):
            continue
        out.append(dep)
    return sorted(out, key=lambda d: d.created_at)


def _write_raw(data: dict[str, Any]) -> None:
    """Replace the state file in one step. Call with the lock held."""
    ensure_dirs()
    data["version"] = 1
    tmp = f"{STATE_FILE}.{os.getpid()}.{threading.get_ident()}.tmp"
    # Private from the first byte: the file holds serving keys.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        try:
            view = memoryview((json.dumps(data, indent=2) + "\n").encode("utf-8"))
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, STATE_FILE)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)      # still there only if the write did not finish


def _merge(mine: dict[str, Any], base: dict[str, Any] | None, theirs: dict[str, Any]) -> dict[str, Any]:
    """What to write: the file's row, with only the caller's own changes laid over it."""
    if base is None:
        return {**theirs, **mine}       # a record nobody loaded: the caller's, whole
    out = dict(theirs)                  # keeps fields this version does not know
    for key, value in mine.items():
        if key == "notes":
            continue
        if value != base.get(key):
            out[key] = value
    notes = dict(theirs.get("notes") or {}) if isinstance(theirs.get("notes"), dict) else {}
    was = base.get("notes") or {}
    now = mine.get("notes") or {}
    for key in set(was) | set(now):
        if key not in now:
            if key in was:
                notes.pop(key, None)    # the caller removed it
        elif key not in was or now[key] != was[key]:
            notes[key] = now[key]       # the caller set or changed it
    out["notes"] = notes
    return out


def _absorb(dep: Deployment, base: dict[str, Any] | None, theirs: dict[str, Any]) -> None:
    """Bring into `dep` what others wrote, leaving every object the caller changed as it is.

    Callers hold references into `dep.notes`; those must stay the live ones.
    """
    if base is None:
        return
    for name in Deployment.__dataclass_fields__:
        if name != "notes" and name in theirs and getattr(dep, name) == base.get(name):
            setattr(dep, name, copy.deepcopy(theirs[name]))
    was = base.get("notes") or {}
    theirs_notes = theirs.get("notes") if isinstance(theirs.get("notes"), dict) else {}
    for key in set(was) | set(theirs_notes):
        if key in dep.notes and (key not in was or dep.notes[key] != was[key]):
            continue                        # the caller's own change
        if key not in dep.notes and key in was:
            continue                        # the caller's own removal
        if key in theirs_notes:
            if key not in dep.notes or dep.notes[key] != theirs_notes[key]:
                dep.notes[key] = copy.deepcopy(theirs_notes[key])
        else:
            dep.notes.pop(key, None)


def save(dep: Deployment) -> None:
    """Write this deployment's changes, keeping what other processes wrote meanwhile.

    Afterwards `dep` also holds what those other processes wrote.
    """
    with locked():
        data = _read_raw()
        rows = data["deployments"]
        mine = copy.deepcopy(asdict(dep))
        base = dep.__dict__.get("_base")
        for i, row in enumerate(rows):
            if isinstance(row, dict) and row.get("instance_id") == dep.instance_id:
                rows[i] = _merge(mine, base, row)
                _absorb(dep, base, row)
                break
        else:
            rows.append(mine)
        _write_raw(data)
    _remember(dep)


def update(instance_id: int, change: Callable[[Deployment], Any]) -> Deployment | None:
    """Read, change and write one deployment as a single step.

    `change` gets the copy that is on disk now, destroyed or not, and edits it
    in place. For anything that must not be built on a stale read: a list that
    two commands append to, a counter. Returns the saved deployment, or None
    if there is no such record.
    """
    with locked():
        dep = find(instance_id, include_destroyed=True)
        if dep is None:
            return None
        change(dep)
        save(dep)
        return dep


def find(instance_id: int, include_destroyed: bool = False) -> Deployment | None:
    for dep in load_all(include_destroyed=include_destroyed):
        if dep.instance_id == instance_id:
            return dep
    return None


def resolve(ref: str | None) -> Deployment | None:
    """Resolve a user-supplied reference: an instance id, or a recipe name.

    With no reference at all, return the only live deployment if there is
    exactly one — the common case when you rent one box at a time.
    """
    live = load_all()
    if ref is None:
        return live[-1] if len(live) == 1 else None
    ref = ref.strip()
    if ref.isdigit():
        return find(int(ref))
    matches = [d for d in live if d.recipe == ref]
    return matches[-1] if len(matches) == 1 else None
