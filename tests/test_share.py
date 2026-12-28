"""`gpuctl share`: the command it prints, run for real against a stand-in ssh."""
import base64
import gzip
import json
import os
import stat
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from gpuctl import cli, cline, health, opencode, share, state, track, tunnel

PRIVATE = "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAAfake\n-----END OPENSSH PRIVATE KEY-----\n"
HOST_KEY = "[ssh9.vast.example]:15404 ssh-ed25519 AAAAhostkey"

# Stands in for ssh on the other machine: records every call, holds a "control
# master" as a marker file, and refuses the first connection the way a box
# does while Vast is still installing the key.
FAKE_SSH = r"""#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FAKE_LOG"
case " $* " in
  *" -O check "*) [ -f "$FAKE_STATE/master" ]; exit $? ;;
  *" -O exit "*) rm -f "$FAKE_STATE/master"; exit 0 ;;
esac
if [ ! -f "$FAKE_STATE/refused" ]; then
  touch "$FAKE_STATE/refused"
  echo "root@box: Permission denied (publickey)." >&2
  exit 255
fi
[ -f "$FAKE_STATE/port-taken" ] && { echo "bind: Address already in use" >&2; exit 255; }
touch "$FAKE_STATE/master"
"""


def block(model="served", key="test-serving-key"):
    return opencode.provider_block(
        display_name="Vast test (42)", endpoint="http://127.0.0.1:8000",
        serve_key=key, model_id=model, context_len=16384, max_output=4096)


def script(with_cline=False, **over):
    args = dict(instance_id=42, label="2x RTX 3090", ssh_host="ssh9.vast.example",
                ssh_port=15404, remote_port=8000, local_port=8000, private_key=PRIVATE,
                known_hosts=[HOST_KEY], block=block(), model_id="served",
                with_cline=with_cline)
    args.update(over)
    return share.build_script(**args)


@pytest.fixture
def other(tmp_path):
    """Another machine: its own HOME, Cline data dir and ssh."""
    home, bin_, fake = tmp_path / "home", tmp_path / "bin", tmp_path / "fake"
    for d in (home, bin_, fake):
        d.mkdir()
    for name, body in (("ssh", FAKE_SSH), ("sleep", "#!/bin/sh\nexit 0\n")):
        (bin_ / name).write_text(body)
        (bin_ / name).chmod(0o755)
    env = dict(os.environ, HOME=str(home), PATH=f"{bin_}{os.pathsep}{os.environ['PATH']}",
               FAKE_LOG=str(fake / "log"), FAKE_STATE=str(fake),
               GPUCTL_CLINE_DIR=str(home / "cline"))
    env.pop("GPUCTL_LOCAL_PORT", None)

    def run(command, code=0, **extra):
        done = subprocess.run(["bash", "-c", command], env={**env, **extra},
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == code, (done.stdout, done.stderr)
        return done.stdout + done.stderr

    run.home, run.fake, run.dir = home, fake, home / ".gpuctl-share" / "42"
    run.calls = lambda: (fake / "log").read_text().splitlines()
    return run


# ------------------------------------------------------------------ the module


def test_the_shared_key_can_only_forward_the_model_port():
    line = share.authorized_key("ssh-ed25519 AAAA", 8000)
    assert line == ('restrict,port-forwarding,permitopen="localhost:8000",'
                    'command="/bin/false" ssh-ed25519 AAAA')


def test_new_keypair_is_fresh_and_has_no_comment():
    private, public = share.new_keypair()
    assert "PRIVATE KEY" in private and public.startswith("ssh-ed25519 ")
    assert len(public.split()) == 2
    assert share.new_keypair()[1] != public


def test_host_keys_prefers_the_file_the_tunnel_pinned(tmp_path, monkeypatch):
    monkeypatch.setattr(share.subprocess, "run", Mock(side_effect=AssertionError("keyscan ran")))
    pinned = tmp_path / "known_hosts"
    pinned.write_text(f"# comment\n{HOST_KEY}\n\n")
    assert share.host_keys(pinned, "ssh9.vast.example", 15404) == [HOST_KEY]


def test_host_keys_asks_the_box_when_nothing_is_pinned(tmp_path, monkeypatch):
    scan = Mock(return_value=Mock(stdout=f"# banner\n{HOST_KEY}\n"))
    monkeypatch.setattr(share.subprocess, "run", scan)
    monkeypatch.setattr(share.shutil, "which", lambda name: "/usr/bin/" + name)
    assert share.host_keys(tmp_path / "absent", "ssh9.vast.example", 15404) == [HOST_KEY]
    assert scan.call_args.args[0][-3:] == ["-p", "15404", "ssh9.vast.example"]


@pytest.mark.parametrize("with_cline", [False, True])
def test_script_is_valid_bash_and_the_one_liner_decodes_to_it(with_cline):
    text = script(with_cline)
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    line = share.one_liner(text)
    assert "\n" not in line and line.endswith("| base64 --decode | gunzip | bash")
    assert gzip.decompress(base64.b64decode(line.split()[1])).decode() == text
    assert "test-serving-key" not in line and "PRIVATE KEY" not in line
    assert ("GPUCTL_CLINE_PY" in text) is with_cline


def test_a_value_cannot_end_a_heredoc_early():
    with pytest.raises(share.ShareError, match="reserved marker"):
        script(private_key="x\nGPUCTL_KEY\ntouch /tmp/owned\n")
    with pytest.raises(share.ShareError, match="ssh host"):
        script(ssh_host="box; touch /tmp/owned")


# ----------------------------------------------------- run on the other machine


def test_the_command_opens_a_tunnel_and_checks_the_pinned_host_key(other):
    out = other(share.one_liner(script()))
    assert "tunnel up: http://127.0.0.1:8000/v1 -> Vast instance 42 (served)" in out
    assert "test-serving-key" not in out
    connect = [c for c in other.calls() if " -N " in f" {c} "]
    # The first attempt is refused while Vast installs the key; the second lands.
    assert len(connect) == 2
    assert "-L 127.0.0.1:8000:localhost:8000" in connect[-1]
    assert "StrictHostKeyChecking=yes" in connect[-1] and "IdentitiesOnly=yes" in connect[-1]
    assert connect[-1].endswith("-p 15404 root@ssh9.vast.example")
    # Relative, so a long home directory cannot exceed the Unix socket path limit.
    assert "ControlPath=ctl " in connect[-1]
    key = other.dir / "key"
    assert key.read_text() == PRIVATE and stat.S_IMODE(key.stat().st_mode) == 0o600
    assert stat.S_IMODE(other.dir.stat().st_mode) == 0o700
    assert (other.dir / "known_hosts").read_text().strip() == HOST_KEY
    assert not (other.dir / "cline.py").exists()


def test_without_a_pinned_host_key_the_other_machine_trusts_on_first_use(other):
    other(script(known_hosts=[]))
    assert "StrictHostKeyChecking=accept-new" in other.calls()[-1]


def test_cline_is_linked_at_the_local_port_and_restored_by_down(other):
    root = other.home / "cline"
    cline.write(root / cline.STATE, {"actModeApiProvider": "other"})
    out = other(share.one_liner(script(with_cline=True)))
    assert "Linked vast-42 to Cline Plan and Act" in out
    data = cline.read(root / cline.STATE)
    assert data["openAiBaseUrl"] == "http://127.0.0.1:8000/v1"
    assert data["actModeOpenAiModelId"] == data["planModeOpenAiModelId"] == "served"
    assert data["planModeOpenAiModelInfo"]["contextWindow"] == 16384
    assert cline.read(root / cline.SECRETS)["openAiApiKey"] == "test-serving-key"

    # Run again on another port: the old tunnel is closed and Cline follows.
    other(share.one_liner(script(with_cline=True)), GPUCTL_LOCAL_PORT="8011")
    assert cline.read(root / cline.STATE)["openAiBaseUrl"] == "http://127.0.0.1:8011/v1"
    assert any("-L 127.0.0.1:8011:localhost:8000" in c for c in other.calls())

    # `up` with the tunnel already open reconnects nothing and keeps the link.
    before = len([c for c in other.calls() if " -N " in f" {c} "])
    other(f"{other.dir}/share up")
    assert len([c for c in other.calls() if " -N " in f" {c} "]) == before
    assert cline.read(root / cline.STATE)["openAiBaseUrl"] == "http://127.0.0.1:8011/v1"

    out = other(f"{other.dir}/share down")
    assert "closed the tunnel" in out
    assert cline.read(root / cline.STATE) == {"actModeApiProvider": "other"}
    assert not other.dir.exists() and not (other.fake / "master").exists()


def test_a_taken_port_fails_with_the_way_out_and_leaves_cline_alone(other):
    (other.fake / "refused").touch()
    (other.fake / "port-taken").touch()
    out = other(script(with_cline=True), code=1)
    assert "Address already in use" in out and "GPUCTL_LOCAL_PORT" in out
    assert not (other.home / "cline" / cline.STATE).exists()


def test_a_bad_port_override_is_refused_before_anything_is_written(other):
    out = other(script(), code=1, GPUCTL_LOCAL_PORT="80; touch owned")
    assert "must be a port number" in out and not other.dir.exists()


def test_awkward_model_ids_and_keys_survive_as_data(other):
    model, key = "org/it's $(touch owned) `x`", "k'e\"y $HOME"
    other(script(with_cline=True, block=block(model, key), model_id=model))
    shown = other(f'. {other.dir}/env; printf "%s|%s" "$MODEL" "$API_KEY"')
    assert shown == f"{model}|{key}"
    root = other.home / "cline"
    assert cline.read(root / cline.STATE)["actModeOpenAiModelId"] == model
    assert cline.read(root / cline.SECRETS)["openAiApiKey"] == key
    assert not list(other.home.rglob("owned"))


# ------------------------------------------------------------------- the CLI


@pytest.fixture
def box(monkeypatch, tmp_path):
    dep = state.Deployment(42, "build-a", "org/checkpoint", "fallback", 3, 8000,
                           "test-serving-key", time.time(), 1, 0.50)
    state.save(dep)
    client = Mock()
    client.get_instance.return_value = {
        "id": 42, "actual_status": "running", "public_ipaddr": "192.0.2.4",
        "ports": {"8000/tcp": [{"HostPort": "34100"}]},
        "ssh_host": "ssh9.vast.example", "ssh_port": 15404,
    }
    client.instance_ssh_keys.side_effect = lambda _id: [
        {"id": 7, "public_key": "ssh-ed25519 account"},
        *({"id": 900 + n, "public_key": call.args[1]}
          for n, call in enumerate(client.attach_ssh_key.call_args_list)),
    ]
    monkeypatch.setattr(cli, "_client", lambda: nullcontext(client))
    monkeypatch.setattr(track, "probe", lambda *a, **kw: health.Probe(
        True, True, ["served"], "ok", {"served": 16384}))
    tunnel.known_hosts_path(42).parent.mkdir(parents=True, exist_ok=True)
    tunnel.known_hosts_path(42).write_text(HOST_KEY + "\n")
    return client


def invoke(*args, code=0):
    result = CliRunner().invoke(cli.app, list(args))
    assert result.exit_code == code, (result.output, result.exception)
    return result


def test_share_attaches_a_restricted_key_and_prints_only_the_command(box):
    result = invoke("share", "42", "--cline", "--script")
    attached = box.attach_ssh_key.call_args.args
    assert attached[0] == 42
    assert attached[1].startswith(share.key_options(8000) + " ssh-ed25519 ")
    text = result.stdout
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    assert text.startswith("#!/usr/bin/env bash") and HOST_KEY in text
    assert "PRIVATE KEY" in text and "API_KEY=test-serving-key" in text
    assert "-p \"$SSH_PORT\" \"root@$SSH_HOST\"" in text and "SSH_HOST=ssh9.vast.example" in text
    # The key in the command is the one that was attached, and no other.
    public = attached[1].split()[-1]
    assert public not in text
    assert "credentials" in result.stderr and "test-serving-key" not in result.stderr
    assert state.find(42).notes[share.NOTE] == [
        {"key_id": 900, "created_at": pytest.approx(time.time(), abs=60), "cline": True}]


def test_share_defaults_to_one_line_on_the_vllm_port(box):
    line = invoke("share", "42").stdout.strip()
    assert "\n" not in line
    text = gzip.decompress(base64.b64decode(line.split()[1])).decode()
    assert 'PORT="${GPUCTL_LOCAL_PORT:-8000}"' in text and "GPUCTL_CLINE_PY" not in text
    assert 'PORT="${GPUCTL_LOCAL_PORT:-8011}"' in invoke(
        "share", "42", "--local-port", "8011", "--script").stdout


def test_share_refuses_a_box_that_is_not_serving(box, monkeypatch):
    monkeypatch.setattr(track, "probe", lambda *a, **kw: health.Probe(
        False, False, [], "connection refused"))
    result = invoke("share", "42", code=1)
    assert "not serving yet" in result.output
    box.attach_ssh_key.assert_not_called()
    assert share.NOTE not in state.find(42).notes


def test_revoke_detaches_every_shared_key_and_nothing_else(box):
    invoke("share", "42")
    invoke("share", "42", "--cline")
    result = invoke("share", "42", "--revoke")
    assert [c.args for c in box.detach_ssh_key.call_args_list] == [(42, 900), (42, 901)]
    assert "revoked 2 shared key(s)" in result.output.replace("\n", " ")
    assert share.NOTE not in state.find(42).notes


def test_revoke_keeps_a_key_it_could_not_detach(box):
    invoke("share", "42")
    box.detach_ssh_key.side_effect = cli.VastError("HTTP 500")
    result = invoke("share", "42", "--revoke", code=1)
    assert "still attached" in result.output.replace("\n", " ")
    assert len(state.find(42).notes[share.NOTE]) == 1
