"""Cline settings, rollback, and watcher tests."""
import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpuctl import cline


class ClineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "cline"
        self.block = {
            "options": {"baseURL": "http://localhost:40021/v1/", "apiKey": "test-key"},
            "models": {"org/model": {"limit": {"context": 8192, "output": 2048},
                                     "tool_call": True}},
        }
        self.old = {
            cline.STATE: {"actModeApiProvider": "openrouter", "openAiHeaders": {"X": "old"},
                          "openAiBaseUrl": "https://example.org/v1", "other": 123},
            cline.SECRETS: {"openAiApiKey": "old", "other": "secret"},
            cline.PROVIDERS: {"version": 1, "lastUsedProvider": "other",
                              "providers": {"other": {}, cline.PROVIDER: {"settings": {}}}},
            cline.MODELS: {"version": 1, "providers": {"other": {}}},
        }
        for name, value in self.old.items():
            cline.write(self.root / name, value)

    def load(self, name):
        return cline.read(self.root / name)

    def link(self):
        cline.link(self.root, "vast-42", self.block)

    def check_restored(self):
        for name, value in self.old.items():
            self.assertEqual(self.load(name), value)
        self.assertFalse((self.root / cline.BACKUP).exists())

    def test_round_trip(self):
        self.link()
        state = self.load(cline.STATE)
        for mode in ("planMode", "actMode"):
            self.assertEqual(state[mode + "ApiProvider"], "openai")
            self.assertEqual(state[mode + "OpenAiModelId"], "org/model")
            self.assertEqual(state[mode + "OpenAiModelInfo"]["contextWindow"], 8192)
        self.assertEqual(state["openAiHeaders"], {})
        self.assertEqual(state["openAiBaseUrl"], "http://localhost:40021/v1")
        self.assertNotIn("test-key", json.dumps(state))
        self.assertEqual(self.load(cline.SECRETS)["openAiApiKey"], "test-key")
        providers = self.load(cline.PROVIDERS)
        self.assertEqual(providers["lastUsedProvider"], cline.PROVIDER)
        self.assertEqual(providers["providers"][cline.PROVIDER]["settings"]["apiKey"], "test-key")
        card = self.load(cline.MODELS)["providers"][cline.PROVIDER]["models"]["org/model"]
        self.assertEqual(card["maxTokens"], 2048)
        self.assertIn("tools", card["capabilities"])
        for name in (cline.SECRETS, cline.BACKUP, cline.PROVIDERS):
            self.assertEqual((self.root / name).stat().st_mode & 0o777, 0o600)
        self.assertTrue(cline.unlink(self.root, "vast-42"))
        self.check_restored()
        self.assertFalse(cline.unlink(self.root, "vast-42"))

    def test_new_install_and_ownership(self):
        self.root = self.root / "empty"
        self.link()
        with self.assertRaises(ValueError):
            self.link()
        with self.assertRaises(ValueError):
            cline.unlink(self.root, "vast-123")
        cline.unlink(self.root, "vast-42")
        self.assertFalse(list(self.root.rglob("*.json")))

    def test_user_changes_and_timestamp_refresh(self):
        self.link()
        state = self.load(cline.STATE)
        state.update(actModeApiProvider="anthropic", other=456)
        cline.write(self.root / cline.STATE, state)
        self.old[cline.STATE].update(actModeApiProvider="anthropic", other=456)
        providers = self.load(cline.PROVIDERS)
        providers["providers"][cline.PROVIDER]["updatedAt"] = "later"
        cline.write(self.root / cline.PROVIDERS, providers)
        cline.unlink(self.root, "vast-42")
        self.check_restored()

    def test_invalid_config_untouched(self):
        path = self.root / cline.MODELS
        path.write_text("invalid")
        with self.assertRaises(ValueError):
            self.link()
        self.assertEqual(path.read_text(), "invalid")
        self.assertEqual(self.load(cline.SECRETS), self.old[cline.SECRETS])
        self.assertFalse((self.root / cline.BACKUP).exists())

    def test_failed_write_rolls_back(self):
        write = cline.write

        def fail(path, value):
            if path == self.root / cline.PROVIDERS:
                raise OSError("disk full")
            write(path, value)

        with patch.object(cline, "write", fail), self.assertRaises(OSError):
            self.link()
        self.check_restored()

    def test_watch_teardown(self):
        path = self.root / "opencode.json"
        cline.write(path, {"provider": {"vast-42": self.block}})
        args = argparse.Namespace(instance=42, opencode=path, data_dir=self.root, action="watch")

        def down(_):
            self.assertEqual(self.load(cline.SECRETS)["openAiApiKey"], "test-key")
            cline.write(path, {"provider": {}})

        with patch.object(cline.time, "sleep", down), contextlib.redirect_stdout(io.StringIO()) as out:
            cline.run(args)
        self.assertNotIn("test-key", out.getvalue())
        self.check_restored()

    def test_changed_endpoint_does_not_inherit_credentials(self):
        self.link()
        state = self.load(cline.STATE)
        state["openAiBaseUrl"] = "https://new.example.org/v1"
        cline.write(self.root / cline.STATE, state)
        cline.unlink(self.root, "vast-42")
        self.assertNotIn("openAiApiKey", self.load(cline.SECRETS))
        self.assertFalse(self.load(cline.STATE).get("openAiHeaders"))
        self.assertEqual(self.load(cline.STATE)["openAiBaseUrl"], state["openAiBaseUrl"])

    def test_watch_waits_for_link_and_restores_on_interrupt(self):
        path = self.root / "opencode.json"
        args = argparse.Namespace(instance=42, opencode=path, data_dir=self.root, action="watch")

        def tick(_):
            if path.exists():
                self.assertEqual(self.load(cline.SECRETS)["openAiApiKey"], "test-key")
                raise KeyboardInterrupt
            cline.write(path, {"provider": {"vast-42": self.block}})

        with patch.object(cline.time, "sleep", tick), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                cline.run(args)
        self.check_restored()
