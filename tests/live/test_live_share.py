"""Live acceptance run of `gpuctl share` on a rented Vast.ai instance. THIS COSTS MONEY.

It is the automated form of docs/LIVE_VALIDATION.md, steps L1 to L9, L11 and
L12 (L10, restarting the instance, needs Vast's console). It is never part of
the default suite: `tests/live` is not in `testpaths`, and every test here
skips unless GPUCTL_LIVE=1.

    GPUCTL_LIVE=1 uv run --group dev pytest tests/live -x -s

    GPUCTL_LIVE_RECIPE     recipe to rent (default: smoke, one RTX 3090)
    GPUCTL_LIVE_MAX_DPH    price ceiling in $/hr (default: 0.30)
    GPUCTL_LIVE_INSTANCE   use this already-rented instance instead; it is
                           then neither rented nor destroyed here

It drives the real `gpuctl` command in a subprocess with your real
configuration and state, so an interrupted run leaves an instance that
`gpuctl ps` shows and `gpuctl down` destroys. The "other machine" is a
temporary HOME on this one. Whatever happens, the instance this run rented is
destroyed at the end, and the run fails loudly if it could not be.

Status: passed on 2026-12-29, both with GPUCTL_LIVE_INSTANCE set and renting
and destroying an instance of its own.
"""
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

LIVE = os.environ.get("GPUCTL_LIVE") == "1"
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not LIVE, reason="rents a Vast.ai instance and costs money: set GPUCTL_LIVE=1 to run"),
]

RUN = secrets.token_hex(2)      # in every share name, so runs against one instance do not collide

# Taken at import, before the suite's fixtures point gpuctl at temporary
# directories: the commands below must see the real configuration and state.
ENV = dict(os.environ)

# Runs one command on the box over the owner's own pinned ssh access.
ON_BOX = """
import sys
from gpuctl import cli, state, tunnel
from gpuctl.vast import ssh_target
dep = state.find(int(sys.argv[1]))
with cli._client() as client:
    host, port = ssh_target(client.get_instance(dep.instance_id))
code, out, err = tunnel.run(dep.instance_id, host, port, sys.argv[2])
sys.stdout.write(out)
sys.stderr.write(err)
sys.exit(code)
"""
TRACKED = "import json; from gpuctl import state; print(json.dumps([d.instance_id for d in state.load_all()]))"
# Prints only yes or no: the serving key itself never leaves that process.
HOLDS_OWNER_KEY = """
import sys
from gpuctl import state
key = state.find(int(sys.argv[1])).serve_key
print("yes" if key and key in open(sys.argv[2]).read() else "no")
"""


def python(code, *args, timeout=120):
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], env=ENV,
                          capture_output=True, text=True, timeout=timeout)


def gpuctl(*args, ok=True, timeout=600):
    done = subprocess.run([sys.executable, "-m", "gpuctl", *map(str, args)], env=ENV,
                          capture_output=True, text=True, timeout=timeout)
    if ok:      # stderr of these commands never holds a credential; stdout can, so it is not shown
        assert done.returncode == 0, f"gpuctl {' '.join(map(str, args))}: {done.stderr[-1500:]}"
    return done


def tracked():
    return set(json.loads(python(TRACKED).stdout))


def on_box(instance, command):
    return python(ON_BOX, instance, command)


def status(instance):
    done = gpuctl("share", instance, "--status", "--json", ok=False)
    return done.returncode, json.loads(done.stdout)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Recipient:
    """Another machine, as far as the share script can tell: a HOME of its own."""

    def __init__(self, home: Path, instance: int):
        home.mkdir(parents=True)
        self.env = {**{k: v for k, v in ENV.items() if k != "SSH_AUTH_SOCK"}, "HOME": str(home)}
        self.dir = home / ".gpuctl-share" / str(instance)

    def run(self, script: Path):
        return subprocess.run(["bash", str(script)], env=self.env, capture_output=True, text=True, timeout=180)

    def control(self, verb):
        return subprocess.run([str(self.dir / "share"), verb], env=self.env, capture_output=True,
                              text=True, timeout=180)

    def settings(self):
        pairs = (line.split("=", 1) for line in (self.dir / "env").read_text().splitlines() if "=" in line)
        return {key: value.strip("'\"") for key, value in pairs}

    def get(self, token=None, path="/v1/models"):
        settings = self.settings()
        try:
            return httpx.get(f"http://127.0.0.1:{settings['LOCAL_PORT']}{path}", timeout=30, headers={
                "Authorization": f"Bearer {token or settings['API_KEY']}"}).status_code
        except httpx.HTTPError:
            return None

    def ssh(self, *extra, timeout=60):
        s = self.settings()
        return subprocess.run(
            ["ssh", "-F", "/dev/null", "-i", str(self.dir / "key"), "-o", "IdentitiesOnly=yes",
             "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20",
             "-o", f"UserKnownHostsFile={self.dir / 'known_hosts'}", "-o", "GlobalKnownHostsFile=/dev/null",
             *extra, "-p", s["SSH_PORT"], f"{s['SSH_USER']}@{s['SSH_HOST']}"],
            env=self.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)

    def close(self):
        if (self.dir / "share").exists():
            self.control("down")


@pytest.fixture(scope="module")
def instance():
    """L1 and L12: rent, and always destroy what was rented."""
    given = os.environ.get("GPUCTL_LIVE_INSTANCE")
    if given:
        yield int(given)
        return
    before = tracked()
    try:
        up = gpuctl("up", os.environ.get("GPUCTL_LIVE_RECIPE", "smoke"), "--yes", "--ttl", "3",
                    "--max-dph", os.environ.get("GPUCTL_LIVE_MAX_DPH", "0.30"), ok=False, timeout=5400)
        new = sorted(tracked() - before)
        assert up.returncode == 0 and len(new) == 1, f"renting failed: {up.stderr[-1500:]}"
        yield new[0]
    finally:
        for leftover in sorted(tracked() - before):
            gpuctl("share", leftover, "--revoke-all", ok=False)
            gpuctl("down", leftover, "--yes", ok=False)
        still = sorted(tracked() - before)
        if still:
            raise RuntimeError(f"INSTANCES STILL RUNNING AND BILLING: {still}. Destroy them now with "
                               f"`gpuctl down ID --yes` or in the Vast console.")


@pytest.fixture(scope="module")
def shares(instance, tmp_path_factory):
    """Hands out shares, each to a recipient of its own, and closes their tunnels afterwards."""
    root, made = tmp_path_factory.mktemp("live"), []

    def make(name, *options, rotate=False):
        name = f"{name}-{RUN}"
        script = root / f"{name}-{len(made)}.sh"
        gpuctl("share", instance, "--rotate" if rotate else "--name", name,
               "--local-port", free_port(), "--output", script, *options)
        recipient = Recipient(root / f"home-{len(made)}", instance)
        recipient.script = script
        made.append(recipient)
        return recipient

    yield make
    for recipient in made:
        recipient.close()


def test_l1_l2_the_rental_can_be_shared_and_status_installs_nothing(instance):
    code, report = status(instance)
    assert report["compatibility"]["model_bound_to_loopback"] is True
    assert report["compatibility"]["share_port_published"] is True, "Vast did not publish the share port"
    if not os.environ.get("GPUCTL_LIVE_INSTANCE"):
        assert code == 0 and report["gateway"]["installed"] is False and report["problems"] == []
        assert on_box(instance, "test ! -e /opt/gpuctl").returncode == 0


def test_l3_the_owner_reaches_the_model(instance):
    gpuctl("bench", instance, "--max-tokens", "16")


def test_l4_l5_a_share_works_with_its_own_credentials_and_nothing_else(instance, shares):
    before = on_box(instance, "sha256sum /etc/ssh/sshd_config /root/.ssh/authorized_keys").stdout
    laptop = shares("live-a", "--ttl", "30m")
    assert oct(laptop.script.stat().st_mode & 0o777) == "0o600"
    assert python(HOLDS_OWNER_KEY, instance, laptop.script).stdout.strip() == "no"
    ran = laptop.run(laptop.script)
    assert ran.returncode == 0, ran.stderr[-1500:]
    assert laptop.get() == 200 and laptop.get(token="gps-not-a-token") == 401

    # The box: a private directory, a second sshd, and the owner's sshd as it was.
    assert on_box(instance, "sha256sum /etc/ssh/sshd_config /root/.ssh/authorized_keys").stdout == before
    assert on_box(instance, "pgrep -f 'sshd.*-f /opt/gpuctl/sshd_config' >/dev/null").returncode == 0
    modes = on_box(instance, "stat -c '%a %n' /opt/gpuctl /opt/gpuctl/*").stdout.split("\n")
    assert all(line.split()[0] in ("700", "600") for line in modes if line.strip()), modes

    # The share's key: no command, no other port, no listening on the box.
    assert laptop.ssh("id").returncode != 0
    settings = laptop.settings()
    model_port = int(settings["REMOTE_PORT"]) - 1
    probe = free_port()
    forward = subprocess.Popen(
        ["ssh", "-F", "/dev/null", "-N", "-i", str(laptop.dir / "key"), "-o", "IdentitiesOnly=yes",
         "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
         "-o", f"UserKnownHostsFile={laptop.dir / 'known_hosts'}",
         "-L", f"127.0.0.1:{probe}:127.0.0.1:{model_port}",
         "-p", settings["SSH_PORT"], f"{settings['SSH_USER']}@{settings['SSH_HOST']}"],
        env=laptop.env, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(5)
        with pytest.raises(httpx.HTTPError):
            httpx.get(f"http://127.0.0.1:{probe}/v1/models", timeout=10)
    finally:
        forward.kill()
        forward.wait()
    for spec in (f"127.0.0.1:{free_port()}:127.0.0.1:{settings['REMOTE_PORT']}",
                 f"/tmp/gpuctl-live.sock:127.0.0.1:{settings['REMOTE_PORT']}"):
        assert laptop.ssh("-N", "-o", "ExitOnForwardFailure=yes", "-R", spec).returncode != 0
    assert on_box(instance, "test ! -e /tmp/gpuctl-live.sock").returncode == 0

    listing = gpuctl("share", instance, "--list", "--json").stdout
    assert settings["API_KEY"] not in listing and "PRIVATE KEY" not in listing


def test_l6_rotation_replaces_the_credentials(instance, shares):
    first = shares("live-b", "--ttl", "30m")
    assert first.run(first.script).returncode == 0 and first.get() == 200
    old = first.settings()["API_KEY"]
    replaced = shares("live-b", rotate=True)                 # handed to a recipient of its own
    assert first.control("up").returncode != 0               # the old key is refused
    assert replaced.run(replaced.script).returncode == 0
    assert replaced.get() == 200 and replaced.get(token=old) == 401


def test_l7_a_share_expires_with_no_command_run(instance, shares):
    brief = shares("live-brief", "--ttl", "1m")
    assert brief.run(brief.script).returncode == 0 and brief.get() == 200
    time.sleep(80)                                           # nothing runs on this machine meanwhile
    assert brief.get() in (None, 401)
    assert brief.control("up").returncode != 0
    rows = json.loads(gpuctl("share", instance, "--list", "--json").stdout)["shares"]
    assert [r["status"] for r in rows if r["name"] == f"live-brief-{RUN}"] == ["expired"]


def test_l8_revocation_is_immediate_and_spares_the_rest(instance, shares):
    one, two = shares("live-c", "--ttl", "30m"), shares("live-d", "--ttl", "30m")
    assert one.run(one.script).returncode == 0 and two.run(two.script).returncode == 0
    # Neither tunnel has carried a request: the first must still end with its share,
    # and the second must still be there afterwards.
    token = one.settings()["API_KEY"]
    done = gpuctl("share", instance, "--revoke", f"live-c-{RUN}")
    assert "token revoked, key removed" in " ".join(done.stderr.split())
    assert one.get() is None                                 # its connection is gone, not merely refused
    assert one.control("up").returncode != 0
    assert two.get(token=token) == 401 and two.get() == 200
    gpuctl("bench", instance, "--max-tokens", "16")          # the owner's own tunnel is untouched
    gpuctl("share", instance, "--revoke", f"live-c-{RUN}")   # harmless to repeat


def test_l9_the_gateway_comes_back_with_the_same_host_key(instance, shares):
    kept = shares("live-e", "--ttl", "30m")
    assert kept.run(kept.script).returncode == 0 and kept.get() == 200
    assert on_box(instance, "python3 /opt/gpuctl/gate.py stop").returncode == 0
    assert kept.get() is None
    code, report = status(instance)
    assert code == 1 and report["gateway"]["running"] is False
    assert on_box(instance, "python3 /opt/gpuctl/gate.py start").returncode == 0
    time.sleep(3)
    assert kept.control("up").returncode == 0                # no host key complaint: it is the same key
    assert kept.get() == 200
    code, report = status(instance)
    assert report["gateway"]["running"] and report["gateway"]["share_sshd_running"]


def test_l11_an_unreadable_share_table_fails_closed_and_is_recoverable(instance, shares):
    victim = shares("live-f", "--ttl", "30m")
    assert victim.run(victim.script).returncode == 0 and victim.get() == 200
    assert on_box(instance, "echo '{ not json' > /opt/gpuctl/shares.json").returncode == 0
    time.sleep(3)
    assert victim.get() in (None, 401)
    code, report = status(instance)
    assert code == 1 and report["gateway"]["share_table"] == "unreadable"
    done = gpuctl("share", instance, "--revoke-all")
    assert "unreadable share table replaced" in " ".join(done.stderr.split())
    again = shares("live-g", "--ttl", "30m")
    assert again.run(again.script).returncode == 0 and again.get() == 200


def test_l12_everything_is_revoked_before_the_instance_goes(instance):
    gpuctl("share", instance, "--revoke-all")
    code, report = status(instance)
    assert report["box"]["active"] == 0 and report["gateway"]["share_sshd_running"] is False
    assert report["records"]["pending_revocations"] == []
