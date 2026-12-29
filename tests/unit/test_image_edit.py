"""Image-edit recipes: served by vLLM-Omni, never linked into opencode."""
import base64
import json

import httpx
import pytest

from gpuctl import images, provision, recipes
from gpuctl.state import Deployment

IMAGE_RECIPE = '''
title = "Edit box"
kind = "image-edit"
gpu_name = "A100 PCIE"
num_gpus = 1
model = "Qwen/Qwen-Image-Edit-2511"
image = "vllm/vllm-omni:v0.34.0"
'''


def write(d, name, body):
    (d / name).write_text(body)
    recipes.all_recipes.cache_clear()


def test_builtin_image_recipe_serves_through_omni():
    r = recipes.get("qwen-image-edit")
    assert r.kind == "image-edit" and not r.is_chat
    onstart = provision.build_onstart(r, port=8000)
    # vllm-omni hijacks `vllm serve` only when --omni is on the command line.
    assert f"vllm serve {r.model} --omni " in onstart
    assert "--tool-call-parser" not in onstart
    assert "--speculative-config" not in onstart
    # Auth still comes from the env var: omni reuses vLLM's build_app middleware.
    assert '--api-key "$VLLM_API_KEY"' in onstart
    assert r.image.startswith("vllm/vllm-omni:")


def test_chat_recipes_do_not_get_omni():
    onstart = provision.build_onstart(recipes.get("build-a"), port=8000)
    assert "--omni" not in onstart


def test_kind_is_validated(recipe_dir):
    write(recipe_dir, "bad.toml", IMAGE_RECIPE.replace("image-edit", "video"))
    with pytest.raises(recipes.RecipeError, match="kind must be one of"):
        recipes.all_recipes()


@pytest.mark.parametrize("extra, fragment", [
    ('tool_parser = "hermes"\n', "cannot set tool_parser"),
    ('[speculative]\nmethod = "ngram"\nnum_speculative_tokens = 4\n', "cannot set [speculative]"),
])
def test_image_recipes_reject_llm_only_settings(recipe_dir, extra, fragment):
    write(recipe_dir, "bad.toml", IMAGE_RECIPE + extra)
    with pytest.raises(recipes.RecipeError) as exc:
        recipes.all_recipes()
    assert fragment in str(exc.value)


def test_kind_is_recorded_and_old_records_default_to_chat():
    base = dict(instance_id=1, recipe="x", model="m", served_name="m", offer_id=2,
                port=8000, serve_key="k", created_at=0.0, ttl_hours=1.0, dph_at_launch=1.0)
    assert Deployment(**base).kind == "chat"
    assert Deployment(**base, notes={"kind": "image-edit"}).kind == "image-edit"


def test_launch_records_the_kind():
    class FakeClient:
        def create_instance(self, offer_id, **kw):
            self.kw = kw
            return 42

    c = FakeClient()
    dep = provision.launch(c, recipes.get("qwen-image-edit"), {"id": 7, "dph_total": 1.0},
                           port=8000, disk_gb=150)
    assert dep.kind == "image-edit"
    assert c.kw["image"] == "vllm/vllm-omni:v0.34.0"


def test_form_fields_leave_unset_values_to_the_server():
    f = images.form_fields("make it red", steps=None, true_cfg=None, negative=None)
    assert f == {"prompt": "make it red", "size": "auto", "output_format": "png",
                 "response_format": "b64_json"}
    f = images.form_fields("make it red", seed=7)
    assert f["num_inference_steps"] == "40" and f["true_cfg_scale"] == "4.0"
    assert f["negative_prompt"] == " " and f["seed"] == "7"


def test_edit_sends_multipart_with_auth_and_decodes(tmp_path):
    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG fake input")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["ctype"] = request.headers["content-type"]
        seen["body"] = request.content
        seen["path"] = request.url.path
        out = base64.b64encode(b"edited-bytes").decode()
        return httpx.Response(200, json={"data": [{"b64_json": out}],
                                         "metrics": {"peak_memory_mb": 61091.0}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = images.edit("http://h:1", "sk-test", [src], "add a hat", client=client)

    assert seen["path"] == "/v1/images/edits"
    assert seen["auth"] == "Bearer sk-test"
    # A JSON body resets the connection on this endpoint; it must be multipart.
    assert seen["ctype"].startswith("multipart/form-data")
    assert b'name="image"; filename="in.png"' in seen["body"]
    assert b"add a hat" in seen["body"]
    assert result.image == b"edited-bytes"
    assert result.peak_memory_mb == 61091.0


def test_edit_surfaces_server_errors(tmp_path):
    src = tmp_path / "in.png"
    src.write_bytes(b"x")

    def handler(request):
        return httpx.Response(400, text=json.dumps({"detail": "Invalid size format"}))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(images.ImageEditError, match="HTTP 400.*Invalid size"):
            images.edit("http://h:1", "k", [src], "p", client=client)


def test_output_path_never_clobbers(tmp_path):
    src = tmp_path / "cat.jpg"
    src.write_bytes(b"x")
    first = images.output_path(src, None)
    assert first.name == "cat.edited.png"
    first.write_bytes(b"y")
    assert images.output_path(src, None).name == "cat.edited-2.png"
    explicit = tmp_path / "mine.png"
    assert images.output_path(src, explicit) == explicit
