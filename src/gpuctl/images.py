"""Client for vLLM-Omni's OpenAI-style image edit endpoint.

`POST /v1/images/edits` takes multipart form data only — the vLLM-Omni recipe
notes that a JSON body resets the connection. Field names are from
`vllm_omni/entrypoints/openai/api_server.py:edit_images` at v0.34.0. The
server answers with `data[0].b64_json` and nothing else (`response_format`
other than b64_json is rejected).
"""
from __future__ import annotations

import base64
import mimetypes
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

# Qwen-Image-Edit-2511's model card settings. vLLM-Omni's Qwen pipelines only
# apply true CFG when a negative prompt is present, so the blank one matters.
DEFAULT_STEPS = 40
DEFAULT_TRUE_CFG = 4.0
DEFAULT_NEGATIVE = " "


class ImageEditError(RuntimeError):
    pass


@dataclass
class EditResult:
    image: bytes
    seconds: float
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def peak_memory_mb(self) -> float | None:
        v = self.metrics.get("peak_memory_mb")
        return float(v) if isinstance(v, (int, float)) else None


def form_fields(
    prompt: str,
    *,
    steps: int | None = DEFAULT_STEPS,
    true_cfg: float | None = DEFAULT_TRUE_CFG,
    negative: str | None = DEFAULT_NEGATIVE,
    seed: int | None = None,
    size: str = "auto",
    output_format: str = "png",
) -> dict[str, str]:
    """The non-file form fields. None means "let the server decide"."""
    fields: dict[str, str] = {"prompt": prompt, "size": size,
                              "output_format": output_format,
                              "response_format": "b64_json"}
    optional = {"num_inference_steps": steps, "true_cfg_scale": true_cfg,
                "negative_prompt": negative, "seed": seed}
    fields.update({k: str(v) for k, v in optional.items() if v is not None})
    return fields


def edit(
    endpoint: str,
    serve_key: str,
    images: list[Path],
    prompt: str,
    *,
    timeout: float = 900.0,
    client: httpx.Client | None = None,
    **params: Any,
) -> EditResult:
    """Send one edit request and return the decoded image bytes."""
    if not images:
        raise ImageEditError("at least one input image is required")
    files = [
        ("image", (p.name, p.read_bytes(),
                   mimetypes.guess_type(p.name)[0] or "application/octet-stream"))
        for p in images
    ]
    url = endpoint.rstrip("/") + "/v1/images/edits"
    headers = {"Authorization": f"Bearer {serve_key}"}
    own = client is None
    http = client or httpx.Client(timeout=timeout)
    started = time.monotonic()
    try:
        r = http.post(url, data=form_fields(prompt, **params), files=files,
                      headers=headers, timeout=timeout)
    except httpx.HTTPError as exc:
        raise ImageEditError(f"{type(exc).__name__}: {exc}") from None
    finally:
        if own:
            http.close()
    seconds = time.monotonic() - started

    if r.status_code != 200:
        raise ImageEditError(f"HTTP {r.status_code}: {r.text[:400]}")
    try:
        payload = r.json()
        b64 = payload["data"][0]["b64_json"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ImageEditError(f"unexpected response shape: {exc}") from None
    if not b64:
        raise ImageEditError("server returned an empty image")
    try:
        data = base64.b64decode(b64, validate=True)
    except ValueError as exc:
        raise ImageEditError(f"image is not valid base64: {exc}") from None
    return EditResult(data, seconds, payload.get("metrics") or {})


def output_path(source: Path, out: Path | None, fmt: str = "png") -> Path:
    """Where to write the result without clobbering anything already there."""
    if out is not None:
        return out
    base = source.with_name(f"{source.stem}.edited.{fmt}")
    candidate, n = base, 2
    while candidate.exists():
        candidate = source.with_name(f"{source.stem}.edited-{n}.{fmt}")
        n += 1
    return candidate
