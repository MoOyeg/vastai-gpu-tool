"""The deployment state file, written by several gpuctl processes at once.

Every interleaving here is forced, not raced: one writer is stopped at a known
point while another runs, so a failure is a failure every time.
"""
import json
import os
import stat
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from gpuctl import share, state


def dep(instance_id=42, **notes):
    made = state.Deployment(instance_id, "build-a", "org/checkpoint", "fallback", 3, 8000,
                            "sk-vast-test", time.time(), 1, 0.50)
    made.notes.update(notes)
    return made


def on_disk(instance_id=42):
    rows = json.loads(state.STATE_FILE.read_text())["deployments"]
    return next(row for row in rows if row["instance_id"] == instance_id)


def add_share(sid):
    def change(d):
        d.notes.setdefault(share.NOTE, []).append({"id": sid, "status": share.ACTIVE})
    return change


# ------------------------------------------------------------ the lost update


def test_a_stale_writer_does_not_undo_what_another_process_wrote():
    """`watch` loads a deployment, `share` adds a record, `watch` saves its progress."""
    state.save(dep())
    watcher = state.find(42)                      # loaded before the share existed
    state.update(42, add_share("s0000001"))       # another process
    watcher.progress_marker = "downloading"
    state.save(watcher)
    row = on_disk()
    assert row["progress_marker"] == "downloading"
    assert [r["id"] for r in row["notes"][share.NOTE]] == ["s0000001"]
    # ...and the watcher now sees the share, so its next save cannot lose it either.
    assert [r["id"] for r in watcher.notes[share.NOTE]] == ["s0000001"]


def test_a_stale_writer_does_not_bring_back_what_another_process_removed():
    state.save(dep(shares=[{"id": "s0000001", "status": share.ACTIVE}], tunnel={"pid": 7}))
    watcher = state.find(42)
    state.update(42, lambda d: d.notes.pop(share.NOTE))
    watcher.notes["tunnel"]["pid"] = 8
    state.save(watcher)
    assert on_disk()["notes"] == {"tunnel": {"pid": 8}}
    assert share.NOTE not in watcher.notes


def test_two_writers_changing_different_things_both_land():
    state.save(dep(a=1, b=1))
    first, second = state.find(42), state.find(42)
    first.notes["a"], first.endpoint = 2, "http://127.0.0.1:8000"
    second.notes["b"], second.log_size = 2, 99
    state.save(first)
    state.save(second)
    row = on_disk()
    assert row["notes"] == {"a": 2, "b": 2}
    assert (row["endpoint"], row["log_size"]) == ("http://127.0.0.1:8000", 99)


def test_when_two_writers_change_the_same_thing_the_later_one_wins_that_thing_only():
    state.save(dep(a=1, b=1))
    first, second = state.find(42), state.find(42)
    first.notes.update(a="first", b="first")
    second.notes["a"] = "second"
    state.save(first)
    state.save(second)
    assert on_disk()["notes"] == {"a": "second", "b": "first"}


def test_a_removal_by_the_caller_is_a_change_like_any_other():
    state.save(dep(a=1, b=1))
    mine = state.find(42)
    del mine.notes["a"]
    state.update(42, lambda d: d.notes.update(b=2, c=3))
    state.save(mine)
    assert on_disk()["notes"] == {"b": 2, "c": 3}


def test_a_destroyed_record_is_not_revived_by_a_writer_that_loaded_it_alive():
    state.save(dep())
    watcher = state.find(42)
    state.update(42, lambda d: d.close("manual"))
    watcher.progress_marker = "still watching"
    state.save(watcher)
    assert on_disk()["destroyed_at"] and on_disk()["end_reason"] == "manual"
    assert state.find(42) is None


def test_objects_the_caller_holds_stay_the_live_ones_after_a_save():
    """Code keeps `note = dep.notes[...]` across a save and goes on writing to it."""
    mine = dep(tunnel={})
    state.save(mine)
    note = mine.notes["tunnel"]
    note["pid"] = 1
    state.save(mine)
    note["local_port"] = 8000
    state.save(mine)
    assert on_disk()["notes"]["tunnel"] == {"pid": 1, "local_port": 8000}
    assert mine.notes["tunnel"] is note


# -------------------------------------------------- what is not ours is kept


def test_other_deployments_and_fields_this_version_does_not_know_are_preserved():
    state.save(dep(42))
    state.save(dep(43))
    data = json.loads(state.STATE_FILE.read_text())
    data["deployments"][0]["from_a_newer_gpuctl"] = {"keep": "me"}
    data["deployments"].append({"instance_id": 44, "not": "a deployment this version can read"})
    data["something_else"] = [1, 2, 3]
    state.STATE_FILE.write_text(json.dumps(data))

    mine = state.find(43)
    mine.label = "changed"
    state.save(mine)
    state.update(42, add_share("s0000001"))
    after = json.loads(state.STATE_FILE.read_text())
    assert after["something_else"] == [1, 2, 3]
    assert on_disk(42)["from_a_newer_gpuctl"] == {"keep": "me"}
    assert on_disk(44) == {"instance_id": 44, "not": "a deployment this version can read"}
    assert on_disk(43)["label"] == "changed"


def test_update_returns_none_for_a_deployment_that_is_not_there():
    assert state.update(999, add_share("s0000001")) is None
    assert not state.STATE_FILE.exists()


# ----------------------------------------------------------- interrupted writes


def test_an_interrupted_write_leaves_the_old_file_whole_and_no_scraps(monkeypatch):
    state.save(dep(a=1))
    before = state.STATE_FILE.read_bytes()
    mine = state.find(42)
    mine.notes["a"] = 2

    def crash(*_):
        raise OSError("disk went away")

    monkeypatch.setattr(state.os, "replace", crash)
    with pytest.raises(OSError):
        state.save(mine)
    monkeypatch.undo()
    assert state.STATE_FILE.read_bytes() == before
    assert sorted(p.name for p in state.STATE_FILE.parent.iterdir()) == ["deployments.json", "deployments.lock"]
    state.save(mine)                               # and the lock was let go
    assert on_disk()["notes"] == {"a": 2}


def test_the_file_is_private_from_its_first_byte(monkeypatch):
    seen = []
    real = os.replace
    monkeypatch.setattr(state.os, "replace",
                        lambda src, dst: (seen.append(stat.S_IMODE(os.stat(src).st_mode)), real(src, dst)))
    state.save(dep())
    assert seen == [0o600] and stat.S_IMODE(state.STATE_FILE.stat().st_mode) == 0o600


def test_a_damaged_file_reads_as_empty_and_is_replaced_whole():
    state.STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    state.STATE_FILE.write_text('{"deployments": [{"instance_id": 4')
    assert state.load_all() == []
    state.save(dep())
    assert on_disk()["instance_id"] == 42


# ------------------------------------------------------------- across processes

HOLD = textwrap.dedent("""
    import sys
    from gpuctl import state
    with state.locked():
        print("held", flush=True)
        sys.stdin.readline()
        def change(d):
            d.notes["by_the_other_process"] = True
        state.update(42, change)
""")


def test_a_writer_waits_for_another_process_that_holds_the_lock():
    state.save(dep())
    env = dict(os.environ, GPUCTL_STATE_DIR=str(state.STATE_FILE.parent))
    other = subprocess.Popen([sys.executable, "-c", HOLD], env=env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert other.stdout.readline().strip() == "held"
        mine = state.find(42)
        mine.notes["by_this_process"] = True
        done = threading.Event()
        writer = threading.Thread(target=lambda: (state.save(mine), done.set()))
        writer.start()
        assert not done.wait(0.5)                  # blocked: the other process is mid-change
        other.stdin.write("\n")
        other.stdin.flush()
        assert done.wait(10) and other.wait(10) == 0
    finally:
        other.kill()
    assert on_disk()["notes"] == {"by_the_other_process": True, "by_this_process": True}


APPEND = textwrap.dedent("""
    import sys
    from gpuctl import share, state
    sys.stdin.readline()                           # everyone starts together
    def change(d):
        d.notes.setdefault(share.NOTE, []).append({"id": sys.argv[1], "status": share.ACTIVE})
    for _ in range(5):
        state.update(42, change)
""")


def test_many_processes_appending_at_once_lose_nothing():
    state.save(dep())
    env = dict(os.environ, GPUCTL_STATE_DIR=str(state.STATE_FILE.parent))
    workers = [subprocess.Popen([sys.executable, "-c", APPEND, f"s000000{n}"], env=env, text=True,
                                stdin=subprocess.PIPE) for n in range(6)]
    for worker in workers:
        worker.stdin.write("\n")
        worker.stdin.flush()
    assert [worker.wait(60) for worker in workers] == [0] * 6
    ids = [r["id"] for r in on_disk()["notes"][share.NOTE]]
    assert sorted(set(ids)) == [f"s000000{n}" for n in range(6)] and len(ids) == 30


def test_the_lock_can_be_taken_again_by_the_code_that_holds_it():
    state.save(dep())
    with state.locked():
        with state.locked():
            state.update(42, add_share("s0000001"))
    assert [r["id"] for r in on_disk()["notes"][share.NOTE]] == ["s0000001"]
