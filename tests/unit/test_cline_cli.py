"""Drive the real CLI with an isolated config and a simulated serving Vast host."""
import time
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from gpuctl import cli, cline, health, opencode, state, track


@pytest.fixture
def serving(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUCTL_CLINE_DIR", str(tmp_path / "cline"))
    dep = state.Deployment(42, "build-a", "org/checkpoint", "fallback", 3, 8000,
                           "test-serving-key", time.time(), 1, 0.50)
    state.save(dep)
    client = Mock()
    client.get_instance.return_value = {
        "id": 42, "actual_status": "running", "public_ipaddr": "192.0.2.4",
        "ports": {"8000/tcp": [{"HostPort": "34100"}]},
        "ssh_host": "ssh9.vast.example", "ssh_port": 15404,
    }
    monkeypatch.setattr(cli, "_client", lambda: nullcontext(client))
    monkeypatch.setattr(opencode, "OPENCODE_GLOBAL_CONFIG", tmp_path / "opencode.json")
    monkeypatch.setattr(track, "probe", lambda *a, **kw: health.Probe(
        True, True, ["served"], "ok", {"served": 16384}))
    return client


def invoke(*args):
    result = CliRunner().invoke(cli.app, list(args))
    assert result.exit_code == 0, (result.output, result.exception)
    assert "test-serving-key" not in result.output


@pytest.mark.parametrize("command", ["link", "watch"])
@pytest.mark.parametrize("cleanup", ["unlink", "down", "reap"])
def test_lifecycle(serving, monkeypatch, tmp_path, command, cleanup):
    root = cline.data_dir()
    cline.write(root / cline.STATE, {"actModeApiProvider": "other"})
    invoke(command, "42", "--cline")
    data = cline.read(root / cline.STATE)
    assert data["openAiBaseUrl"] == "http://192.0.2.4:34100/v1"
    assert data["actModeOpenAiModelId"] == "served"
    assert cline.read(root / cline.SECRETS)["openAiApiKey"] == "test-serving-key"
    provider = cline.read(opencode.target_path())["provider"]["vast-42"]
    limits = provider["models"]["served"]["limit"]
    assert data["planModeOpenAiModelInfo"]["contextWindow"] == limits["context"] == 16384
    assert data["planModeOpenAiModelInfo"]["maxTokens"] == limits["output"]
    monkeypatch.setenv("GPUCTL_CLINE_DIR", str(tmp_path / "different"))
    if cleanup == "reap":
        dep = state.find(42)
        dep.created_at -= 7200
        state.save(dep)
        invoke("reap", "--yes")
    elif cleanup == "down":
        invoke("down", "42", "--yes")
    else:
        invoke("unlink", "42")
    assert cline.read(root / cline.STATE) == {"actModeApiProvider": "other"}
    assert not (root / cline.BACKUP).exists()
    assert "cline_target" not in state.find(42, include_destroyed=True).notes
    if cleanup != "unlink":
        serving.destroy_instance.assert_called_once_with(42)


def test_opt_in_and_late_watch(serving):
    invoke("link", "42")
    assert not cline.data_dir().exists()
    invoke("watch", "42", "--cline")
    assert (cline.data_dir() / cline.BACKUP).exists()


@pytest.mark.parametrize("command,model", [("up", "build-a"), ("launch", "llama70b")])
def test_invalid_settings_before_rent(serving, command, model):
    cline.write(cline.data_dir() / cline.PROVIDERS, {"version": 9})
    result = CliRunner().invoke(cli.app, [command, model, "--cline"])
    assert result.exit_code == 1
    assert "Unsupported Cline schema" in result.output
    assert not serving.mock_calls


def test_image_rejected_before_rent(serving):
    result = CliRunner().invoke(cli.app, ["up", "qwen-image-edit", "--cline"])
    assert result.exit_code == 1
    assert "requires a chat model" in result.output
    assert not serving.mock_calls


def test_refresh_preserves_original_settings(serving, monkeypatch):
    root = cline.data_dir()
    cline.write(root / cline.SECRETS, {"openAiApiKey": "original"})
    invoke("link", "42", "--cline")
    monkeypatch.setattr(track, "probe", lambda *a, **kw: health.Probe(
        True, True, ["new-model"], "ok", {"new-model": 8192}))
    invoke("link", "42", "--cline")
    assert cline.read(root / cline.STATE)["actModeOpenAiModelId"] == "new-model"
    invoke("unlink", "42")
    assert cline.read(root / cline.SECRETS) == {"openAiApiKey": "original"}


def test_interrupted_restore_can_retry_after_down(serving, monkeypatch):
    root = cline.data_dir()
    cline.write(root / cline.SECRETS, {"openAiApiKey": "original"})
    cline.write(root / cline.STATE, {"openAiBaseUrl": "https://example.org/v1"})
    invoke("link", "42", "--cline")
    write = cline.write

    def fail(path, value):
        if path == root / cline.STATE:
            raise OSError("read only")
        write(path, value)

    with monkeypatch.context() as m:
        m.setattr(cline, "write", fail)
        invoke("down", "42", "--yes")
    serving.destroy_instance.assert_called_once_with(42)
    assert "openAiApiKey" not in cline.read(root / cline.SECRETS)
    assert cline.unlink(root, "vast-42")
    assert cline.read(root / cline.SECRETS) == {"openAiApiKey": "original"}


@pytest.mark.parametrize("command,model", [("up", "build-a"), ("launch", "llama70b")])
def test_rental_to_cline(serving, ssh, monkeypatch, command, model):
    offer = {"id": 3, "gpu_name": "A100", "num_gpus": 2, "gpu_ram": 81920,
             "compute_cap": 800, "dph_total": 0.25}
    monkeypatch.setattr(cli.planner, "fetch_market", lambda c: [offer])
    monkeypatch.setattr(cli.provision, "search", lambda *a, **kw: [offer])
    monkeypatch.setattr(cli.provision, "launch", lambda *a, **kw: state.find(42))
    invoke(command, model, "--cline", "--yes")
    data = cline.read(cline.data_dir() / cline.STATE)
    assert data["actModeOpenAiModelId"] == "served"
    # A rental is reached through its tunnel without being asked: there is no public port.
    assert data["openAiBaseUrl"] == "http://127.0.0.1:8000/v1"
