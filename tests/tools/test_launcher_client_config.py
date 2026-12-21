"""The launcher's merge into a Zed or OpenCode settings file.

It rewrites a file the user owns, so what matters is what it leaves alone: the
text inside strings, every other setting, a link, and a file that is already set
up or that it cannot read. The shell functions are taken out of the launcher and
run on their own; nothing is started.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import stat
import subprocess
import tempfile
import tomllib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
LAUNCHER = (ROOT / "tools/server_launcher.sh").read_text()


def function(name: str) -> str:
    return re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", LAUNCHER, re.S | re.M).group(0)


class OwnHomeConfigTests(unittest.TestCase):
    """Codex and Qwen Code get a home of their own, and still keep settings in it."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(prefix="client-home-")
        self.addCleanup(folder.cleanup)
        self.home = folder.name

    def configure(self, client: str, model: str, port: int = 8081) -> pathlib.Path:
        script = (function("backup_once") + function("merge_client_config") + function(f"configure_{client}")
                  + f"BASE_URL=http://127.0.0.1:{port}/v1\nlaunch_model={model}\nconfigure_{client}\n")
        env = dict(os.environ, HOME=self.home)
        env.pop("CODEX_HOME_TinyTitan", None)
        env.pop("QWEN_HOME_TinyTitan", None)
        result = subprocess.run(["/bin/bash", "-c", script], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        name = {"codex": ".codex-tinytitan/config.toml", "qwen": ".qwen-tinytitan/settings.json"}[client]
        return pathlib.Path(self.home) / name

    def test_codex_keeps_what_it_wrote_itself(self) -> None:
        file = self.configure("codex", "one")
        self.assertEqual(tomllib.loads(file.read_text())["model"], "one")
        file.write_text('approval_policy = "never"\n' + file.read_text()
                        + '\n[projects."/a b"]\ntrust_level = "trusted"\n\n[model_providers.mine]\nname = "Mine"\n')
        for model, port in (("two", 9000), ("three", 9001)):
            self.configure("codex", model, port)
        data = tomllib.loads(file.read_text())
        self.assertEqual((data["model"], data["model_provider"], data["approval_policy"]),
                         ("three", "tinytitan", "never"))
        self.assertEqual(data["projects"], {"/a b": {"trust_level": "trusted"}})
        self.assertEqual(data["model_providers"]["mine"], {"name": "Mine"})
        self.assertEqual(data["model_providers"]["tinytitan"]["base_url"], "http://127.0.0.1:9001/v1")

    def test_qwen_keeps_what_it_wrote_itself(self) -> None:
        file = self.configure("qwen", "one")
        data = json.loads(file.read_text())
        self.assertEqual(data["modelProviders"]["openai"][0]["id"], "one")
        self.assertEqual(data["security"]["auth"]["selectedType"], "openai")
        self.assertIs(data["memory"]["enableAutoSkill"], False)
        data["ui"] = {"theme": "dark"}
        data["memory"]["enableAutoSkill"] = True
        data["modelProviders"]["openai"].append({"id": "x", "name": "Mine"})
        file.write_text(json.dumps(data))
        data = json.loads(self.configure("qwen", "two").read_text())
        self.assertEqual([entry["id"] for entry in data["modelProviders"]["openai"]], ["two", "x"])
        self.assertEqual((data["model"]["name"], data["ui"]), ("two", {"theme": "dark"}))
        self.assertIs(data["memory"]["enableAutoSkill"], True)


class MergeClientConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(prefix="client-config-")
        self.addCleanup(folder.cleanup)
        self.file = pathlib.Path(folder.name) / "settings.json"

    def merge(self, schema: str = "zed", model: str = "m") -> subprocess.CompletedProcess:
        script = function("backup_once") + function("merge_client_config") + \
            f'BASE_URL=http://127.0.0.1:8081/v1\nmerge_client_config "$1" {schema} tinytitan {model} 4096\n'
        result = subprocess.run(["/bin/bash", "-c", script, "merge", str(self.file)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_text_inside_strings_is_untouched(self) -> None:
        strings = {"glob": "**/{a,b,}/**", "regex": "foo[a-z,]+", "spaced": "x, ] , }",
                   "url": "https://example.com/*not a comment*/", "quote": 'a \\" , ] // b',
                   "accent": "é — 日本"}
        self.file.write_text(json.dumps(strings, ensure_ascii=False))
        for schema in ("zed", "opencode"):
            with self.subTest(schema=schema):
                self.merge(schema)
                merged = json.loads(self.file.read_text())
                self.assertEqual({key: merged[key] for key in strings}, strings)
                self.assertIn("é — 日本", self.file.read_text())

    def test_comments_and_trailing_commas_are_read(self) -> None:
        self.file.write_text('{\n  // a note, ]\n  "list": [1, 2, /* three, */ ],\n'
                             '  "nested": {"a": [[],], }, // end\n  "last": "x,]", \n}\n')
        self.merge()
        merged = json.loads(self.file.read_text())
        self.assertEqual((merged["list"], merged["nested"], merged["last"]), ([1, 2], {"a": [[]]}, "x,]"))

    def test_other_providers_stay(self) -> None:
        self.file.write_text('{"provider": {"mine": {"name": "Mine"}}, "theme": "dark"}')
        self.merge("opencode")
        merged = json.loads(self.file.read_text())
        self.assertEqual(merged["provider"]["mine"], {"name": "Mine"})
        self.assertEqual(merged["theme"], "dark")
        self.assertIn("m", merged["provider"]["tinytitan"]["models"])

    def test_a_file_already_set_up_is_not_rewritten(self) -> None:
        self.merge()
        commented = "// my note\n" + self.file.read_text()
        self.file.write_text(commented)
        self.merge()
        self.assertEqual(self.file.read_text(), commented)
        self.merge(model="other")
        self.assertIn("other", self.file.read_text())

    def test_the_backup_is_the_file_before_the_first_merge(self) -> None:
        original = '{"a": 1} // mine\n'
        self.file.write_text(original)
        self.merge()
        self.merge(model="other")
        self.assertEqual(pathlib.Path(f"{self.file}.tinytitan-backup").read_text(), original)

    def test_a_file_it_cannot_read_is_left_alone(self) -> None:
        for text in ('{"a": ', '{"a": 1,, }', "[1]"):
            with self.subTest(text=text):
                self.file.write_text(text)
                self.assertIn("left untouched", self.merge().stderr)
                self.assertEqual(self.file.read_text(), text)

    def test_a_link_and_its_permissions_survive(self) -> None:
        real = self.file.with_name("dotfiles.json")
        real.write_text("{}")
        real.chmod(0o600)
        self.file.symlink_to(real)
        self.merge()
        self.assertTrue(self.file.is_symlink())
        self.assertIn("tinytitan", real.read_text())
        self.assertEqual(stat.S_IMODE(os.stat(real).st_mode), 0o600)
        self.assertEqual([p.name for p in self.file.parent.glob(".tinytitan-*")], [])

    def test_a_missing_file_is_made(self) -> None:
        self.merge("opencode")
        self.assertIn("tinytitan", json.loads(self.file.read_text())["provider"])


class AdvertisedModelTests(unittest.TestCase):
    """The id read from /v1/models when the launcher has no catalog."""

    def model(self, reply: str) -> str:
        script = "set -euo pipefail\n" + function("advertised_model_id") + \
            'MODEL="$(advertised_model_id "$1")"\nprintf "%s" "$MODEL"\n'
        result = subprocess.run(["/bin/bash", "-c", script, "model", reply],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_the_first_id_is_read_and_fast_aliases_are_skipped(self) -> None:
        reply = json.dumps({"object": "list", "data": [
            {"id": "qwen4-35b-a3b-fast", "object": "model"},
            {"id": "qwen4-35b-a3b-ud-q4_k_m", "object": "model"}, {"id": "other"}]})
        self.assertEqual(self.model(reply), "qwen4-35b-a3b-ud-q4_k_m")
        self.assertEqual(self.model(reply.replace('": "', '":"')), "qwen4-35b-a3b-ud-q4_k_m")

    def test_a_reply_without_an_id_is_empty_rather_than_fatal(self) -> None:
        self.assertEqual(self.model('{"data": []}'), "")

    def test_the_launcher_holds_no_control_characters(self) -> None:
        self.assertEqual(re.findall(r"[\x00-\x08\x0b-\x1f]", LAUNCHER), [])


if __name__ == "__main__":
    unittest.main()
