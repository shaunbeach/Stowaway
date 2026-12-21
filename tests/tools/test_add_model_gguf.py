"""tools/add_model.sh's GGUF route, under the system bash, against a local
stand-in for Hugging Face.

A small HTTP server answers the three things the route asks Hugging Face for:
a repository's file list, its model card, and file downloads (GGUF parts and
the original model's tokenizer and config). The GGUF header check and
TinyTitanRepack are replaced with fakes, so no network, model or Python
package is needed. What is pinned is what a person and an app rely on: the
file list (split sets as one line, projectors left out, unreadable formats
marked), the install name a file suggests, the stable error codes, resuming a
download, and the switch from a repository with no checkpoint to its GGUFs.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "add_model.sh"
ALIAS = ROOT / "tools" / "add_gguf.sh"
BASH = "/bin/bash"

REPO = "unsloth/Inkling-2-Mini-GGUF"
BASE = "example/Inkling-2-Mini"
COMMIT = "0123456789abcdef0123456789abcdef01234567"   # what `main` is on
BASE_COMMIT = "89abcdef0123456789abcdef0123456789abcdef"

# file name -> bytes served; sizes in the listing come from these.
FILES = {
    "Inkling-2-Mini-UD-TQ1_0.gguf": b"g" * 100,
    "Inkling-2-Mini-UD-Q4_K_XL.gguf": b"g" * 400,
    "Qwen_Qwen3.6-35B-A3B-Q3_K_M.gguf": b"g" * 300,
    "Q8_0/Inkling-2-Mini-Q8_0-00001-of-00002.gguf": b"a" * 500,
    "Q8_0/Inkling-2-Mini-Q8_0-00002-of-00002.gguf": b"b" * 500,
    "mmproj-F16.gguf": b"m" * 50,
    "MTP/dflash-Inkling-2-Mini-Q8_0.gguf": b"d" * 40,  # a drafter, not a model
}

# What the fake header check says, by file name: status and key=value lines.
HEADER_OK = (0, f"architecture=inkling2_loop\nbase_model=https://huggingface.co/{BASE}\n"
                "layers=24\nexpert_types=NVFP4,Q8_0\nsupported=yes\n")
FAKE_GGUF_CHECK = """import json, os, sys
table = json.loads(os.environ.get("FAKE_GGUF", "{}"))
name = sys.argv[1].rsplit("/", 1)[-1]
status, out = table.get(name, table.get("*"))
sys.stdout.write(out)
sys.exit(status)
"""

FAKE_REPACK = """#!/bin/sh
# Stand-in for TinyTitanRepack --input-gguf: records its arguments, writes an install.
echo "$@" >> "$FAKE_REPACK_LOG"
[ -n "$FAKE_REPACK_FAIL" ] && { echo "gguf: tensor blk.3.ffn_down_exps is truncated"; exit 1; }
while [ $# -gt 0 ]; do
  case "$1" in --output) out="$2"; shift 2 ;; --config-dir) cfg="$2"; shift 2 ;; *) shift ;; esac
done
[ -f "$cfg/tokenizer.json" ] || { echo "no tokenizer in $cfg"; exit 1; }
mkdir -p "$out" && echo '{}' > "$out/manifest.json" && echo '{}' > "$out/verified-install.json"
echo "installed $out"
"""


class FakeHub(http.server.BaseHTTPRequestHandler):
    card: dict = {"cardData": {"base_model": BASE}}
    files: dict = FILES
    commit: str | None = COMMIT
    checksums = True
    damaged: set = set()      # names served with the right size and wrong bytes
    requested: list = []
    tokens: set = set()
    base_files = {"config.json": b"{}", "tokenizer.json": b"{}", "tokenizer_config.json": b"{}"}

    def log_message(self, *args) -> None:  # quiet
        pass

    def body(self) -> bytes | None:
        path = urllib.parse.urlparse(self.path).path
        self.requested.append(path)
        self.tokens.add(self.headers.get("Authorization"))
        if path in (f"/api/models/{REPO}/tree/main", "/api/models/example/Ckpt/tree/main",
                    f"/api/models/{REPO}/tree/{COMMIT}", f"/api/models/example/Ckpt/tree/{COMMIT}"):
            listing = [{"type": "file", "path": p, "size": len(b)} for p, b in self.files.items()]
            for entry in listing if self.checksums else ():
                digest = hashlib.sha256(self.files[entry["path"]]).hexdigest()
                entry["lfs"] = {"oid": digest, "size": entry["size"]}
            listing.append({"type": "file", "path": "README.md", "size": 10})
            return json.dumps(listing).encode()
        if path == f"/api/models/{REPO}":
            return json.dumps({"sha": self.commit, **self.card}).encode()
        if path == "/api/models/example/Ckpt":
            return json.dumps({"sha": self.commit}).encode()
        # Only the pinned commit: a file asked for at `main` is not found.
        prefix = f"/{REPO}/resolve/{COMMIT}/"
        if path.startswith(prefix):
            data = self.files.get(path[len(prefix):])
            return data and (b"?" * len(data) if path[len(prefix):] in self.damaged else data)
        if path == f"/api/models/{BASE}":
            return json.dumps({"sha": BASE_COMMIT}).encode()
        prefix = f"/{BASE}/resolve/{BASE_COMMIT}/"
        if path.startswith(prefix):
            return self.base_files.get(path[len(prefix):])
        return None

    def answer(self, send_body: bool) -> None:
        data = self.body()
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        start = 0
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0] or 0)
            if start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        if send_body:
            self.wfile.write(data[start:])

    def do_GET(self) -> None:
        self.answer(True)

    def do_HEAD(self) -> None:
        self.answer(False)


class AddModelGGUFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.hub = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()

    def setUp(self) -> None:
        FakeHub.card = {"cardData": {"base_model": BASE}}
        FakeHub.commit, FakeHub.checksums, FakeHub.damaged = COMMIT, True, set()
        FakeHub.requested, FakeHub.tokens = [], set()
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="add-gguf-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.internal = self.tmp / "internal" / "models"
        self.external = self.tmp / "ext" / "models"
        self.internal.mkdir(parents=True)
        self.external.mkdir(parents=True)
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "TinyTitanRepack").write_text(FAKE_REPACK)
        (bin_dir / "TinyTitanRepack").chmod(0o755)
        (self.tmp / "gguf_check.py").write_text(FAKE_GGUF_CHECK)
        (self.tmp / "check.py").write_text(
            "import os, sys\nsys.stdout.write(os.environ.get('FAKE_CHECK_OUT', ''))\n")
        self.repack_log = self.tmp / "repack.log"
        self.env = dict(
            os.environ,
            HOME=str(self.tmp / "home"),
            TINYTITAN_BIN_DIR=str(bin_dir),
            TINYTITAN_MODEL_LOCATIONS=f"internal={self.internal}|stowaway;external={self.external}|stowaway-external",
            TINYTITAN_FREE_KB_OVERRIDE="internal=900000000;external=900000000",
            TINYTITAN_HF_BASE=self.hub,
            TINYTITAN_GGUF_CHECK=str(self.tmp / "gguf_check.py"),
            TINYTITAN_MODEL_CHECK=str(self.tmp / "check.py"),
            FAKE_GGUF=json.dumps({"*": HEADER_OK}),
            FAKE_REPACK_LOG=str(self.repack_log),
            TINYTITAN_MODEL_LOG=str(self.tmp / "model-log.jsonl"),
            TINYTITAN_LOG_VIA="test",
        )
        self.history = self.tmp / "model-log.jsonl"
        self.env.pop("HF_TOKEN", None)

    def run_tool(self, *args: str, extra: dict | None = None, ok: bool = True,
                 script: pathlib.Path = SCRIPT) -> subprocess.CompletedProcess:
        env = dict(self.env)
        env.update(extra or {})
        result = subprocess.run([BASH, str(script), *args], env=env, text=True,
                                capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def events(self, result: subprocess.CompletedProcess) -> list[dict]:
        return [json.loads(line) for line in result.stdout.splitlines()]

    def json_run(self, *args: str, **kw) -> list[dict]:
        return self.events(self.run_tool(REPO, "--progress", "json", *args, **kw))

    def assert_code(self, result: subprocess.CompletedProcess, code: str) -> None:
        errors = [e for e in self.events(result) if e["event"] == "error"]
        self.assertEqual(len(errors), 1, result.stdout)
        self.assertEqual(errors[0]["code"], code, errors[0])

    # --- a hostile repository -----------------------------------------------

    def hostile(self, *names: str) -> pathlib.Path:
        """Serve files whose names carry shell syntax; returns the file such a
        name would create if any of it ever ran."""
        proof = self.tmp / "proof"
        files = {n.replace("CMD", f"touch${{IFS}}{proof}"): b"g" * 200 for n in names}
        files["Inkling-2-Mini-UD-Q4_K_XL.gguf"] = b"g" * 400
        FakeHub.files = files
        self.addCleanup(setattr, FakeHub, "files", FILES)
        return proof

    def test_a_file_name_cannot_run_a_command_while_listing(self) -> None:
        # A tab shifts the row's fields, so bash's arithmetic would evaluate
        # the text after it as a number, `$(...)` in a subscript included.
        proof = self.hostile("a\tn[$(CMD)]\t1\tQ4_0\t-\tx.gguf")
        result = self.run_tool(REPO, "--check-only")
        self.assertFalse(proof.exists(), "a file name ran a command")
        self.assertIn("UD-Q4_K_XL", result.stdout)
        self.assertIn("skipped 1 file", result.stderr)

    def test_a_file_name_cannot_run_a_command_while_downloading(self) -> None:
        # `;` separates a split file's parts and `=` a part's size.
        proof = self.hostile("n[$(CMD)];/Qwen3.6-35B-A3B-Q4_K_M.gguf")
        self.run_tool(REPO, "--yes", "--to", "external", "--gguf-file",
                      "Qwen3.6-35B-A3B-Q4_K_M.gguf", ok=False)
        self.assertFalse(proof.exists(), "a file name ran a command")

    def test_names_that_leave_the_folder_or_glob_are_not_offered(self) -> None:
        self.hostile("../../evil-Q4_0.gguf", "/etc/evil-Q4_0.gguf", "*-Q4_0.gguf",
                     "-o-Q4_0.gguf", "line\nbreak-Q4_0.gguf")
        result = self.run_tool(REPO, "--check-only")
        self.assertIn("skipped 5 files", result.stderr)
        self.assertNotIn("evil", result.stdout)

    # --- a whole run --------------------------------------------------------

    def test_a_token_reaches_the_hub_with_every_request(self) -> None:
        self.run_tool(REPO, "--yes", "--gguf-file", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--to", "external",
                      extra={"HF_TOKEN": "hf_secret"})
        self.assertEqual(FakeHub.tokens, {"Bearer hf_secret"})

    def test_a_base_model_that_is_not_a_repository_name_is_refused(self) -> None:
        result = self.run_tool(REPO, "--yes", "--gguf-file", "Inkling-2-Mini-UD-Q4_K_XL.gguf",
                               "--to", "external", "--gguf-base", "a/b;touch x", ok=False)
        self.assertIn("ADD-GGUF-BASE", result.stdout + result.stderr)

    def test_unattended_install_keeps_unsloth_name_and_cleans_up(self) -> None:
        events = self.json_run("--yes", "--gguf-file", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--to", "external")
        kinds = [e["event"] for e in events]
        self.assertLess(kinds.index("check"), kinds.index("plan"))
        plan = next(e for e in events if e["event"] == "plan")
        self.assertEqual(plan["route"], "gguf")
        self.assertEqual(plan["base"], BASE)
        done = events[-1]
        self.assertEqual(done["event"], "done", events)
        dest = self.external / "inkling-2-mini-ud-q4_k_xl"   # not "k_xl"
        self.assertEqual(done["installs"][0]["path"], str(dest))
        self.assertEqual(done["start"], "stowaway-external --model inkling-2-mini-ud-q4_k_xl")
        self.assertTrue((dest / "verified-install.json").exists())
        # An app's progress bar: download events, the last one complete.
        downloads = [e for e in events if e["event"] == "download"]
        self.assertTrue(downloads)
        self.assertEqual(downloads[-1]["done_bytes"], 400)
        self.assertEqual(downloads[-1]["total_bytes"], 400)
        self.assertEqual(downloads[-1]["file"], "Inkling-2-Mini-UD-Q4_K_XL.gguf")
        args = self.repack_log.read_text()
        self.assertIn("--input-gguf", args)
        self.assertIn("--model-id inkling-2-mini-ud-q4_k_xl", args)
        # Staging sits beside the models folder and is gone afterwards.
        self.assertFalse((self.tmp / "ext" / "add-model-staging").exists())
        self.assertFalse((self.external / "add-model-staging").exists())

    def test_split_set_is_one_file_and_both_parts_download(self) -> None:
        events = self.json_run("--yes", "--gguf-file", "Inkling-2-Mini-Q8_0-00001-of-00002.gguf",
                               "--to", "internal", "--keep-staging")
        check = next(e for e in events if e["event"] == "check")
        q8 = [f for f in check["files"] if f["quant"] == "Q8_0"]
        self.assertEqual(len(q8), 1)
        self.assertEqual(q8[0]["parts"], 2)
        staging = self.tmp / "internal" / "add-model-staging" / "inkling-2-mini-q8_0"
        for n in (1, 2):
            part = staging / f"Inkling-2-Mini-Q8_0-0000{n}-of-00002.gguf"
            self.assertEqual(part.stat().st_size, 500)
        self.assertEqual(events[-1]["event"], "done")

    def test_check_only_lists_files_and_marks_unreadable_ones(self) -> None:
        events = self.json_run("--check-only")
        check = next(e for e in events if e["event"] == "check")
        files = {f["quant"]: f for f in check["files"]}
        self.assertEqual(set(files), {"UD-TQ1_0", "UD-Q4_K_XL", "Q3_K_M", "Q8_0"})  # no mmproj
        self.assertEqual(len(check["files"]), 4)
        self.assertFalse([f for f in check["files"] if "dflash" in f["file"]])  # a drafter
        self.assertFalse(files["UD-TQ1_0"]["supported"])
        self.assertEqual(files["UD-TQ1_0"]["reason"], "ternary experts (TQ)")
        self.assertTrue(files["UD-Q4_K_XL"]["supported"])
        self.assertEqual(check["architecture"], "inkling2_loop")
        self.assertEqual([e["event"] for e in events if e["event"] not in ("message",)], ["check"])
        # What an app needs to offer a file: its install name and disk need.
        self.assertEqual(files["UD-Q4_K_XL"]["name"], "inkling-2-mini-ud-q4_k_xl")
        self.assertEqual(files["Q3_K_M"]["name"], "qwen3.6-35b-a3b-q3_k_m")
        self.assertEqual(files["UD-Q4_K_XL"]["need_gb"], 1 * 3 + 2)
        self.assertEqual(check["checked_file"], "")

    def test_check_only_with_a_file_reports_its_experts(self) -> None:
        events = self.json_run("--check-only", "--gguf-file", "Inkling-2-Mini-UD-Q4_K_XL.gguf")
        check = next(e for e in events if e["event"] == "check")
        self.assertEqual(check["checked_file"], "Inkling-2-Mini-UD-Q4_K_XL.gguf")
        self.assertEqual(check["experts"], "NVFP4,Q8_0")

    def test_text_check_only_prints_a_table(self) -> None:
        out = self.run_tool(REPO, "--check-only").stdout
        self.assertIn("Inkling 2 Mini (inkling2_loop)", out)
        self.assertIn("not supported: ternary experts (TQ)", out)
        self.assertIn("2 parts", out)

    def test_bartowski_name_drops_the_organisation(self) -> None:
        events = self.json_run("--yes", "--gguf-file", "Qwen_Qwen3.6-35B-A3B-Q3_K_M.gguf",
                               "--to", "external", "--dry-run")
        plan = next(e for e in events if e["event"] == "plan")
        self.assertEqual(plan["name"], "qwen3.6-35b-a3b-q3_k_m")
        self.assertEqual(events[-1]["event"], "dry_run")
        self.assertEqual(list(self.external.iterdir()), [])

    def test_a_link_to_one_file_picks_it(self) -> None:
        link = f"https://huggingface.co/{REPO}/blob/main/Inkling-2-Mini-UD-Q4_K_XL.gguf"
        events = self.events(self.run_tool(link, "--progress", "json", "--yes", "--to", "external", "--dry-run"))
        plan = next(e for e in events if e["event"] == "plan")
        self.assertEqual(plan["file"], "Inkling-2-Mini-UD-Q4_K_XL.gguf")

    def test_rerun_skips_a_finished_download(self) -> None:
        staging = self.tmp / "ext" / "add-model-staging" / "inkling-2-mini-ud-q4_k_xl"
        staging.mkdir(parents=True)
        (staging / "Inkling-2-Mini-UD-Q4_K_XL.gguf").write_bytes(b"g" * 400)
        out = self.run_tool(REPO, "--yes", "--gguf-file", "Inkling-2-Mini-UD-Q4_K_XL.gguf",
                            "--to", "external").stdout
        self.assertIn("Already downloaded: Inkling-2-Mini-UD-Q4_K_XL.gguf", out)
        self.assertIn("Done: inkling-2-mini-ud-q4_k_xl", out)

    def test_alias_maps_its_flags(self) -> None:
        events = self.events(self.run_tool(REPO, "--file", "Inkling-2-Mini-UD-Q4_K_XL.gguf",
                                           "--base", BASE, "--to", "external", "--yes", "--dry-run",
                                           "--progress", "json", script=ALIAS))
        self.assertEqual(events[-1]["event"], "dry_run")

    def test_a_repository_without_a_checkpoint_switches_to_its_gguf_files(self) -> None:
        blocked = "verdict=blocked\nrepo=example/Ckpt\nreason=no model.safetensors.index.json\n"
        events = self.events(self.run_tool("example/Ckpt", "--check-only", "--progress", "json",
                                           extra={"FAKE_CHECK_OUT": blocked}))
        # example/Ckpt lists the same files; its card is not served, the header names the base.
        check = next(e for e in events if e["event"] == "check")
        self.assertEqual(check.get("route"), "gguf", events)

    # --- every failure is one code ------------------------------------------

    def test_unreadable_file_is_refused_before_download(self) -> None:
        self.assert_code(self.run_tool(REPO, "--progress", "json", "--yes", "--gguf-file",
                                       "Inkling-2-Mini-UD-TQ1_0.gguf", "--to", "external", ok=False),
                         "ADD-GGUF-FILE")
        self.assertFalse((self.tmp / "ext" / "add-model-staging").exists())

    def test_missing_file(self) -> None:
        self.assert_code(self.run_tool(REPO, "--progress", "json", "--yes", "--gguf-file",
                                       "nope.gguf", "--to", "external", ok=False), "ADD-GGUF-FILE")

    def test_qwen4_split_set_installs(self) -> None:
        # Unsloth's Qwen4 quants are two parts: the model, then the n-gram table.
        qwen4 = (0, "architecture=qwen4exp\nbase_model=\nlayers=40\n"
                    "expert_types=IQ4_XS,Q4_K,Q5_K,Q6_K\nsupported=yes\n")
        events = self.json_run("--yes", "--gguf-file", "Inkling-2-Mini-Q8_0-00001-of-00002.gguf",
                               "--to", "external", extra={"FAKE_GGUF": json.dumps({"*": qwen4})})
        check = next(e for e in events if e["event"] == "check")
        self.assertEqual(check["architecture"], "qwen4exp")
        self.assertEqual(check["base"], BASE)  # from the model card: the header names none
        self.assertEqual(events[-1]["event"], "done", events[-1])
        out = self.run_tool(REPO, "--check-only", extra={"FAKE_GGUF": json.dumps({"*": qwen4})}).stdout
        self.assertIn("Qwen4 35B-A3B (qwen4exp)", out)

    def test_tokenizer_from_tokenizer_compat(self) -> None:
        # Qwen/Qwen4-35B-A3B: tiktoken at the top level (its own
        # tokenizer_config.json, no tokenizer.json), the Hugging Face set
        # under tokenizer-compat/. Every tokenizer file comes from there.
        compat = {"config.json": b'{"top": 1}', "tokenizer_config.json": b'{"tiktoken": 1}',
                  "generation_config.json": b'{"gen": 1}',
                  "tokenizer-compat/tokenizer.json": b'{"hf": 1}',
                  "tokenizer-compat/tokenizer_config.json": b'{"compat": 1}',
                  "tokenizer-compat/chat_template.jinja": b"{{ compat }}"}
        saved = FakeHub.base_files
        FakeHub.base_files = compat
        self.addCleanup(setattr, FakeHub, "base_files", saved)
        events = self.json_run("--yes", "--gguf-file", "Inkling-2-Mini-UD-Q4_K_XL.gguf",
                               "--to", "external", "--keep-staging")
        self.assertEqual(events[-1]["event"], "done", events[-1])
        cfg = self.tmp / "ext" / "add-model-staging" / "inkling-2-mini-ud-q4_k_xl" / "config"
        self.assertEqual((cfg / "config.json").read_bytes(), b'{"top": 1}')
        self.assertEqual((cfg / "generation_config.json").read_bytes(), b'{"gen": 1}')
        self.assertEqual((cfg / "tokenizer.json").read_bytes(), b'{"hf": 1}')
        self.assertEqual((cfg / "tokenizer_config.json").read_bytes(), b'{"compat": 1}')
        self.assertEqual((cfg / "chat_template.jinja").read_bytes(), b"{{ compat }}")

    def test_unsupported_architecture(self) -> None:
        llama = (1, "architecture=llama\nexpert_types=\nsupported=no\n"
                    "reason=architecture llama is not one Stowaway installs from a GGUF\n")
        self.assert_code(self.run_tool(REPO, "--progress", "json", "--check-only", ok=False,
                                       extra={"FAKE_GGUF": json.dumps({"*": llama})}),
                         "ADD-UNSUPPORTED")

    def test_unknown_original_model(self) -> None:
        FakeHub.card = {"cardData": {}}
        no_base = (0, "architecture=inkling2_loop\nbase_model=\nexpert_types=NVFP4\nsupported=yes\n")
        self.assert_code(self.run_tool(REPO, "--progress", "json", "--yes", "--gguf-file",
                                       "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--to", "external", ok=False,
                                       extra={"FAKE_GGUF": json.dumps({"*": no_base})}),
                         "ADD-GGUF-BASE")

    def test_original_without_tokenizer(self) -> None:
        self.assert_code(self.run_tool(REPO, "--progress", "json", "--yes", "--gguf-file",
                                       "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--gguf-base", "example/Missing",
                                       "--to", "external", ok=False), "ADD-GGUF-BASE")

    def test_yes_needs_a_file(self) -> None:
        self.assert_code(self.run_tool(REPO, "--progress", "json", "--yes", "--to", "external", ok=False),
                         "ADD-USAGE")

    def test_repack_failure_keeps_the_download(self) -> None:
        self.assert_code(self.run_tool(REPO, "--progress", "json", "--yes", "--gguf-file",
                                       "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--to", "external", ok=False,
                                       extra={"FAKE_REPACK_FAIL": "1"}), "ADD-INSTALL")
        kept = self.tmp / "ext" / "add-model-staging" / "inkling-2-mini-ud-q4_k_xl"
        self.assertTrue((kept / "Inkling-2-Mini-UD-Q4_K_XL.gguf").exists())
        start, end = self.entries()
        self.assertEqual((end["op"], end["result"]), (start["op"], "failed"))
        self.assertTrue(end["reason"].startswith("ADD-INSTALL: "), end)

    # --- one commit, and the right bytes --------------------------------------

    UNSLOTH = "Inkling-2-Mini-UD-Q4_K_XL.gguf"

    def staged(self, name: str = UNSLOTH) -> pathlib.Path:
        folder = self.tmp / "ext" / "add-model-staging" / "inkling-2-mini-ud-q4_k_xl"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / name

    def test_everything_is_read_at_one_commit(self) -> None:
        events = self.json_run("--yes", "--gguf-file", "Inkling-2-Mini-Q8_0-00001-of-00002.gguf", "--to", "external")
        for kind in ("check", "plan"):
            self.assertEqual(next(e for e in events if e["event"] == kind)["revision"], COMMIT)
        self.assertEqual(self.entries()[0]["revision"], COMMIT)
        fetched = [p for p in FakeHub.requested if REPO in p and p != f"/api/models/{REPO}"]
        self.assertGreaterEqual(len(fetched), 3)
        self.assertEqual([p for p in fetched if COMMIT not in p], [])

    def test_no_commit_is_an_error(self) -> None:
        FakeHub.commit = None
        self.assert_code(self.run_tool(REPO, "--progress", "json", "--check-only", ok=False),
                         "ADD-CHECK-FAILED")

    def test_wrong_bytes_of_the_right_size_are_refused_and_fetched_again(self) -> None:
        FakeHub.damaged = {self.UNSLOTH}
        arguments = ("--yes", "--gguf-file", self.UNSLOTH, "--to", "external")
        result = self.run_tool(REPO, "--progress", "json", *arguments, ok=False)
        self.assert_code(result, "ADD-CHECKSUM")
        self.assertTrue(next(e for e in self.events(result) if e["event"] == "error")["resumable"])
        self.assertFalse(self.repack_log.exists(), "a damaged download was installed")
        self.assertFalse(self.staged().exists())
        FakeHub.damaged = set()
        self.assertEqual(self.json_run(*arguments)[-1]["event"], "done")

    def test_a_finished_file_from_an_earlier_run_is_checked_too(self) -> None:
        self.staged().write_bytes(b"x" * 400)
        self.assert_code(self.run_tool(REPO, "--progress", "json", "--yes", "--gguf-file", self.UNSLOTH,
                                       "--to", "external", ok=False), "ADD-CHECKSUM")

    def test_a_partial_of_the_same_file_resumes(self) -> None:
        self.staged().write_bytes(b"g" * 150)
        self.staged(self.UNSLOTH + ".sha256").write_text(
            hashlib.sha256(FILES[self.UNSLOTH]).hexdigest() + "\n")
        out = self.run_tool(REPO, "--yes", "--gguf-file", self.UNSLOTH, "--to", "external", "--keep-staging").stdout
        self.assertNotIn("has changed", out)
        self.assertEqual(self.staged().read_bytes(), FILES[self.UNSLOTH])

    def test_a_partial_of_a_replaced_file_starts_again(self) -> None:
        # Resumed, it would be half of one upload and half of another.
        self.staged().write_bytes(b"x" * 150)
        self.staged(self.UNSLOTH + ".sha256").write_text("0" * 64 + "\n")
        out = self.run_tool(REPO, "--yes", "--gguf-file", self.UNSLOTH, "--to", "external", "--keep-staging").stdout
        self.assertIn("has changed on Hugging Face", out)
        self.assertEqual(self.staged().read_bytes(), FILES[self.UNSLOTH])

    def test_a_longer_leftover_starts_again(self) -> None:
        self.staged().write_bytes(b"x" * 900)
        self.run_tool(REPO, "--yes", "--gguf-file", self.UNSLOTH, "--to", "external", "--keep-staging")
        self.assertEqual(self.staged().read_bytes(), FILES[self.UNSLOTH])

    def test_a_file_without_a_checksum_still_installs(self) -> None:
        FakeHub.checksums = False
        out = self.run_tool(REPO, "--yes", "--gguf-file", self.UNSLOTH, "--to", "external").stdout
        self.assertIn("lists no checksum", out)

    # --- the model history ----------------------------------------------------

    def entries(self) -> list[dict]:
        if not self.history.exists():
            return []
        return [json.loads(line) for line in self.history.read_text().splitlines()]

    def test_a_gguf_install_is_recorded_with_its_file(self) -> None:
        self.json_run("--yes", "--gguf-file", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--to", "external")
        lines = self.entries()
        self.assertEqual([(e["action"], e["result"]) for e in lines],
                         [("add", "started"), ("install", "ok"), ("staging", "deleted"), ("add", "ok")])
        add, install = lines[0], lines[1]
        self.assertEqual((add["route"], add["repo"], add["gguf_file"], add["base"]),
                         ("gguf", REPO, "Inkling-2-Mini-UD-Q4_K_XL.gguf", BASE))
        self.assertEqual(install["path"], str(self.external / "inkling-2-mini-ud-q4_k_xl"))
        self.assertEqual(install["source"], f"{REPO}/Inkling-2-Mini-UD-Q4_K_XL.gguf")
        self.assertIn("manifest_sha256", install)
        self.assertNotIn("replaced", install)
        # The table names what the closing line made.
        shown = subprocess.run([sys.executable, str(ROOT / "tools" / "model_log.py"), "show",
                                str(self.history)], text=True, capture_output=True).stdout
        last = shown.strip().splitlines()[-1]
        self.assertRegex(last, r"add\s+ok\s+inkling-2-mini-ud-q4_k_xl /")

    def test_a_check_records_nothing(self) -> None:
        self.json_run("--check-only")
        self.assertEqual(self.entries(), [])


if __name__ == "__main__":
    unittest.main()
