"""Mirror one gpuctl OpenCode provider into Cline 4.x on disk."""
import argparse
from copy import deepcopy
import json
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

PROVIDER = "openai-compatible"
BACKUP = ".gpuctl-cline.json"
STATE = "globalState.json"
SECRETS = "secrets.json"
PROVIDERS = "settings/providers.json"
MODELS = "settings/models.json"


def data_dir() -> Path:
    return Path(os.environ.get("GPUCTL_CLINE_DIR", "~/.cline/data")).expanduser().resolve()


def read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                                     encoding="utf-8") as tmp:
        try:
            json.dump(data, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def provider_settings(block):
    options = block["options"]
    url, key = options["baseURL"].rstrip("/"), options["apiKey"]
    parsed = urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.query or parsed.fragment
            or not parsed.path.endswith("/v1")):
        raise ValueError("Expected an OpenAI-compatible HTTP(S) endpoint ending in /v1")
    if not isinstance(key, str) or not key.strip() or key.startswith("{"):
        raise ValueError("Expected a literal serving key in the Vast provider")
    models = block["models"]
    if not isinstance(models, dict) or len(models) != 1:
        raise ValueError("Expected one served model in the Vast provider")
    model, spec = next(iter(models.items()))
    context, output = spec["limit"]["context"], spec["limit"]["output"]
    if (not model.strip() or type(context) is not int or type(output) is not int
            or not 0 < output <= context):
        raise ValueError("Invalid model ID or token limits")

    info = dict(contextWindow=context, maxTokens=output, supportsImages=False,
                supportsPromptCache=False, inputPrice=0, outputPrice=0)
    state = dict(openAiBaseUrl=url, openAiHeaders={}, azureIdentity=False,
                 azureApiVersion="")
    for mode in ("planMode", "actMode"):
        state[mode + "ApiProvider"] = "openai"
        state[mode + "OpenAiModelId"] = model
        state[mode + "OpenAiModelInfo"] = info

    settings = dict(provider=PROVIDER, apiKey=key, model=model, baseUrl=url, headers={})
    entry = dict(settings=settings, tokenSource="manual",
                 updatedAt=datetime.now(timezone.utc).isoformat())
    capabilities = ["streaming"]
    if spec.get("tool_call"):
        capabilities.append("tools")
    card = dict(id=model, name=model, contextWindow=context, maxInputTokens=context,
                maxTokens=output, capabilities=capabilities)
    catalog = dict(provider=dict(name="OpenAI Compatible", baseUrl=url, defaultModelId=model),
                   models={model: card})
    return {SECRETS: {"openAiApiKey": key}, STATE: state,
            PROVIDERS: {"lastUsedProvider": PROVIDER, "providers": {PROVIDER: entry}},
            MODELS: {"providers": {PROVIDER: catalog}}}


@contextmanager
def locked(root):
    import fcntl

    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / ".gpuctl-cline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def documents(root):
    result = {}
    for name in (SECRETS, STATE, PROVIDERS, MODELS):
        path = root / name
        if path.is_symlink():
            raise ValueError(f"Refusing to replace symlink {path}")
        data = read(path) if path.exists() else {}
        if name in (PROVIDERS, MODELS):
            if data.get("version", 1) != 1 or not isinstance(data.get("providers", {}), dict):
                raise ValueError(f"Unsupported Cline schema in {path}")
        result[name] = data
    return result


def apply(doc, values, *, restore=None):
    """Return replaced fields. On restore leave subsequent edits intact."""
    previous = {}
    for key, value in values.items():
        if key == "providers":
            previous[key] = apply(doc.setdefault(key, {}), value,
                                  restore=None if restore is None else restore.get(key, {}))
            continue
        if key in doc:
            previous[key] = doc[key]
        if restore is None:
            doc[key] = value
        elif doc.get(key) == value:
            if key in restore:
                doc[key] = restore[key]
            else:
                doc.pop(key, None)
    return previous


def restore_files(root, record):
    docs = documents(root)
    linked = record["linked"]
    previous = record["previous"]
    url = docs[STATE].get("openAiBaseUrl")
    # Clear the serving key before changing endpoints. Restore old credentials
    # only after the old endpoint has been written successfully.
    if docs[SECRETS].get("openAiApiKey") == linked[SECRETS]["openAiApiKey"]:
        record["restoring_key"] = True
        write(root / BACKUP, record)
        safe = docs[SECRETS].copy()
        del safe["openAiApiKey"]
        write(root / SECRETS, safe)
    elif record.get("restoring_key") and "openAiApiKey" not in docs[SECRETS]:
        # A previous restore stopped between clearing the key and finishing.
        docs[SECRETS].update(linked[SECRETS])
    if url not in (linked[STATE]["openAiBaseUrl"], previous[STATE].get("openAiBaseUrl")):
        previous[SECRETS].pop("openAiApiKey", None)
        previous[STATE].pop("openAiHeaders", None)
    for name in (STATE, PROVIDERS, MODELS, SECRETS):
        values = linked[name]
        doc = docs[name]
        original = deepcopy(doc)
        if name in (PROVIDERS, MODELS):
            current = doc.get("providers", {}).get(PROVIDER)
            expected = values["providers"][PROVIDER]
            # Cline can refresh timestamps and model metadata during a session.
            if isinstance(current, dict):
                slot = "settings" if name == PROVIDERS else "provider"
                if current.get(slot) == expected[slot]:
                    values["providers"][PROVIDER] = current
        apply(doc, values, restore=record["previous"][name])
        if name in (PROVIDERS, MODELS):
            if name in record["added_version"] and not doc["providers"]:
                doc.pop("version", None)
            if name in record["added_providers"] and not doc["providers"]:
                del doc["providers"]
        path = root / name
        if not doc and name in record["created"]:
            path.unlink(missing_ok=True)
        elif doc != original or name == SECRETS:
            write(path, doc)
    (root / BACKUP).unlink()


def link(root, provider_id, block, *, refresh=False):
    changes = provider_settings(block)
    with locked(root):
        backup = root / BACKUP
        if backup.exists():
            active = read(backup)
            if not refresh or active["id"] != provider_id:
                raise ValueError(f"Cline already has a link. Run unlink for {active['id']} first.")
            # Re-resolve the model and limits without stacking backups.
            restore_files(root, active)
        docs = documents(root)
        originals = deepcopy(docs)
        record = dict(id=provider_id, linked=changes, previous={}, created=[],
                      added_version=[], added_providers=[])
        for name, doc in docs.items():
            if not (root / name).exists():
                record["created"].append(name)
            if name in (PROVIDERS, MODELS):
                if "version" not in doc:
                    record["added_version"].append(name)
                    doc["version"] = 1
                if "providers" not in doc:
                    record["added_providers"].append(name)
            record["previous"][name] = apply(doc, changes[name])
        write(backup, record)
        completed = []
        try:
            for name, doc in docs.items():
                write(root / name, doc)
                completed.append(name)
        except BaseException:
            for name in reversed(completed):
                if name in record["created"]:
                    (root / name).unlink(missing_ok=True)
                else:
                    write(root / name, originals[name])
            backup.unlink()
            raise


def unlink(root, provider_id):
    with locked(root):
        if not (root / BACKUP).exists():
            return False
        record = read(root / BACKUP)
        if record["id"] != provider_id:
            raise ValueError("A different Vast instance is linked to Cline")
        restore_files(root, record)
        return True


def run(args):
    provider_id = f"vast-{args.instance}"
    if args.action == "unlink":
        if unlink(args.data_dir, provider_id):
            print(f"Unlinked {provider_id} from Cline")
        return

    def lookup():
        if not args.opencode.exists():
            return None
        providers = read(args.opencode).get("provider", {})
        if not isinstance(providers, dict):
            raise ValueError("Invalid OpenCode provider map")
        return providers.get(provider_id)

    block = lookup()
    if block is None and args.action == "watch":
        print(f"Waiting for {provider_id} in OpenCode...", flush=True)
        while block is None:
            time.sleep(3)
            block = lookup()
    if block is None:
        raise ValueError(f"{provider_id} is missing. Run gpuctl link first.")
    link(args.data_dir, provider_id, block)
    print(f"Linked {provider_id} to Cline Plan and Act. Reload Cline.", flush=True)
    if args.action == "watch":
        try:
            while True:
                time.sleep(3)
                if lookup() != block:
                    break
        finally:
            unlink(args.data_dir, provider_id)
            print(f"Unlinked {provider_id}. Reload Cline.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("link", "watch", "unlink"))
    parser.add_argument("instance", type=int, help="Vast instance number")
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument("--opencode", type=Path,
                        default=Path.home() / ".config/opencode/opencode.json")
    args = parser.parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        return 130
    except (KeyError, AttributeError, TypeError):
        parser.error("Invalid provider or Cline configuration")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
