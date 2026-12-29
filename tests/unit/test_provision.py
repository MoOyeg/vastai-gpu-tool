"""Launch payloads: port requests, secret handling, endpoint resolution."""
from unittest.mock import Mock

from gpuctl import provision, recipes, tunnel
from gpuctl.vast import endpoint_for, normalize_gpu_name


def test_the_only_port_published_by_default_is_the_one_for_the_share_sshd():
    """Vast's env map doubles as docker run options: a '-p' key opens a port.

    The model port and the gateway's loopback port are never among them. The
    share port has to be asked for now: a container's ports cannot be added later.
    """
    env = provision.build_env(port=8000, serve_key="sk-vast-SECRET")
    assert [key for key in env if key.startswith("-p")] == ["-p 8003:8003"]
    assert env["VLLM_API_KEY"] == "sk-vast-SECRET"


def test_public_adds_the_tls_gateway_port_and_never_the_model_port():
    env = provision.build_env(port=8000, serve_key="k", public=True)
    assert sorted(key for key in env if key.startswith("-p")) == ["-p 8002:8002", "-p 8003:8003"]


def test_the_model_server_listens_on_loopback_only():
    for key, r in recipes.all_recipes().items():
        onstart = provision.build_onstart(r, port=8000)
        assert "--host 127.0.0.1" in onstart and "0.0.0.0" not in onstart, key


def test_onstart_publishes_host_keys_and_brings_the_gateway_back_after_a_restart():
    onstart = provision.build_onstart(recipes.get("build-a"), port=8000)
    lines = onstart.splitlines()
    marked = next(i for i, line in enumerate(lines) if tunnel.HOSTKEY_MARK in line)
    assert "/etc/ssh/ssh_host_" in lines[marked]
    # Before the model starts: nothing a request makes the server log can precede it.
    assert marked < next(i for i, line in enumerate(lines) if line.startswith("vllm serve"))
    assert "python3 /opt/gpuctl/gate.py start" in onstart


def test_a_rental_is_recorded_as_loopback_only(monkeypatch):
    client = Mock()
    client.create_instance.return_value = 77
    offer = {"id": 3, "dph_total": 0.5, "num_gpus": 2, "gpu_name": "RTX 3090"}
    dep = provision.launch(client, recipes.get("build-a"), offer, port=8000, disk_gb=50)
    assert tunnel.loopback(dep) and tunnel.wanted(dep) and "public_port" not in dep.notes
    assert dep.notes["share_port"] == 8003
    assert [k for k in client.create_instance.call_args.kwargs["env"] if k.startswith("-p")] == ["-p 8003:8003"]
    public = provision.launch(client, recipes.get("build-a"), offer, port=8000, disk_gb=50, public=True)
    assert public.notes["public_port"] == 8002


def test_serving_key_is_not_written_into_the_onstart_text():
    """Vast stores onstart; reference the key by env var instead of inlining it."""
    onstart = provision.build_onstart(recipes.get("build-a"), port=8000)
    assert "SECRET" not in onstart
    assert '--api-key "$VLLM_API_KEY"' in onstart


def test_onstart_stays_within_vast_limit():
    for key, r in recipes.all_recipes().items():
        assert len(provision.build_onstart(r, port=8000)) <= provision.ONSTART_LIMIT, key


def test_endpoint_resolves_from_docker_style_port_map():
    inst = {"public_ipaddr": " 65.130.162.74 ", "ports": {
        "22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "20000"}],
        "8000/tcp": [{"HostIp": "0.0.0.0", "HostPort": "33526"}]}}
    assert endpoint_for(inst, 8000) == "http://65.130.162.74:33526"
    assert endpoint_for(inst, 9999) is None
    assert endpoint_for({"public_ipaddr": "1.2.3.4", "ports": {}}, 8000) is None


def test_gpu_name_normalises_to_spaces():
    """Underscored names match zero offers, with HTTP 200 and no error."""
    assert normalize_gpu_name("RTX_3090") == "RTX 3090"
    assert normalize_gpu_name("  RTX   PRO_6000  WS ") == "RTX PRO 6000 WS"
