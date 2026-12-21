"""tools/model_check.py and the converter's --repo path, offline.

The checker decides whether tools/add_model.sh may start a ~70 GB download, so
its verdicts are pinned here against synthetic metadata: the exact 35B-A3B
geometry is `ready`, one field off is `unsupported` with that field named, and
a served architecture with a broken repo is `blocked` rather than `unsupported`.
No network: `classify` takes already-fetched metadata.

The converter half needs numpy, ml_dtypes and safetensors and is skipped
without them, like test_prepare_qwen38.
"""
from __future__ import annotations

import copy
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import model_check as mc  # noqa: E402
import shard_names  # noqa: E402

try:
    import prepare_agentworld as converter
    IMPORT_ERROR = ""
except SystemExit as exc:  # the module exits when a dependency is missing
    converter = None
    IMPORT_ERROR = str(exc)

SHA = "bcc2dbe2f21b213625df2dc1a5a690212373af07"
TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.content }}<|im_end|>{% endfor %}"


def text_config() -> dict:
    tc = dict(mc.EXPECTED_TEXT_CONFIG)
    tc.update(hidden_act="silu", attn_output_gate=True, tie_word_embeddings=False,
              layer_types=list(mc.EXPECTED_LAYER_TYPES),
              rope_parameters={"rope_theta": 10_000_000, "partial_rotary_factor": 0.25})
    return tc


def config() -> dict:
    return {"model_type": "qwen3_5_moe", "text_config": text_config()}


def api(**extra) -> dict:
    record = {"sha": SHA, "gated": False, "private": False, "siblings": [
        {"rfilename": "config.json", "size": 3000},
        {"rfilename": "tokenizer.json", "size": 20_000_000},
        {"rfilename": "tokenizer_config.json", "size": 1000},
        {"rfilename": "model-00001-of-00002.safetensors", "size": 40_000_000_000},
        {"rfilename": "model-00002-of-00002.safetensors", "size": 30_000_000_000},
        {"rfilename": "model-mtp.safetensors", "size": 1_700_000_000},
    ]}
    record.update(extra)
    return record


def index() -> dict:
    return {"weight_map": {
        "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00002-of-00002.safetensors",
        "model.visual.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
        "mtp.fc.weight": "model-mtp.safetensors",
        "lm_head.weight": "model-00002-of-00002.safetensors",
    }}


def classify(**overrides) -> mc.Report:
    args = dict(repo="empero-ai/Qwen3.8-35B-A3B-Distill", api=api(), config=config(),
                index=index(), template=TEMPLATE, tokenizer_config=None,
                reference_template=TEMPLATE)
    args.update(overrides)
    return mc.classify(**args)


class ParseSourceTests(unittest.TestCase):
    def test_forms_a_person_copies(self) -> None:
        cases = {
            "https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill": ("empero-ai/Qwen3.8-35B-A3B-Distill", ""),
            "huggingface.co/org/name/": ("org/name", ""),
            "https://www.huggingface.co/org/name": ("org/name", ""),
            "https://hf.co/org/name": ("org/name", ""),
            "org/name": ("org/name", ""),
            f"https://huggingface.co/org/name/tree/{SHA}": ("org/name", SHA),
            "https://huggingface.co/org/name/blob/main/config.json": ("org/name", "main"),
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual(mc.parse_source(text), want)

    def test_refuses_what_is_not_a_model(self) -> None:
        for text in ("https://github.com/org/name", "https://huggingface.co/datasets/a/b",
                     "https://huggingface.co/spaces/a/b", "justaname", "org/na me"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                mc.parse_source(text)

    def test_model_id_is_path_safe_and_never_a_shipped_id(self) -> None:
        self.assertEqual(mc.suggest_model_id("empero-ai/Qwen3.8-35B-A3B-Distill"),
                         "qwen3.8-35b-a3b-distill")
        self.assertEqual(mc.suggest_model_id("someone/Model_Name-8bit"), "model-name")
        # A fine-tune republished under a shipped name must not shadow the install.
        self.assertEqual(mc.suggest_model_id("mirror/Qwen3.6-35B-A3B"), "mirror-qwen3.6-35b-a3b")


# Names a repository could list to reach outside the converter's work folder.
HOSTILE_SHARDS = ("../../victim.txt", "../model.safetensors", "/tmp/model.safetensors",
                  "sub/model.safetensors", "..", "", ".hidden.safetensors",
                  "-o.safetensors", "model.safetensors\n", "model.bin", None, 7, ["a"])


class ShardNameTests(unittest.TestCase):
    def test_published_names_pass(self) -> None:
        for name in ("model.safetensors", "model-00001-of-00131.safetensors",
                     "model-mtp.safetensors", "outside.safetensors",
                     "model.safetensors-00001-of-00014.safetensors"):
            with self.subTest(name=name):
                good = {"weight_map": {"a": name}}
                self.assertIs(shard_names.checked_index(good), good)

    def test_anything_but_a_plain_file_name_is_refused(self) -> None:
        for name in HOSTILE_SHARDS:
            with self.subTest(name=name), self.assertRaises(SystemExit) as caught:
                shard_names.checked_index({"weight_map": {"ok": "model.safetensors", "a": name}})
            self.assertIn(repr(name), str(caught.exception))

    def test_the_checker_blocks_such_a_repo(self) -> None:
        for name in HOSTILE_SHARDS:
            with self.subTest(name=name):
                hostile = index()
                hostile["weight_map"]["lm_head.weight"] = name
                report = classify(index=hostile)
                self.assertEqual(report.verdict, "blocked")
                self.assertIn("not plain .safetensors", report.reasons[0])

    @staticmethod
    def converters() -> list[str]:
        return ["agentworld", "qwen35", "qwen38", "gemma", "maxwell"]

    def test_no_converter_reads_an_index_unchecked(self) -> None:
        for name in self.converters():
            with self.subTest(name=name):
                source = (ROOT / "tools" / f"prepare_{name}.py").read_text()
                self.assertIn("checked_index(", source.split("import checked_index", 1)[1])


class ClassifyTests(unittest.TestCase):
    def test_exact_geometry_is_ready(self) -> None:
        report = classify()
        self.assertEqual(report.verdict, "ready", report.reasons)
        self.assertEqual(report.revision, SHA)
        self.assertEqual(report.template, "identical")
        # Vision and MTP shards are skipped by the converter, so not counted.
        self.assertEqual(report.download_bytes, 70_000_000_000)

    def test_groot_128_experts_is_ready(self) -> None:
        cfg = config()
        cfg["text_config"]["num_experts"] = 128
        report = classify(config=cfg)
        self.assertEqual(report.verdict, "ready", report.reasons)

    def test_qwen4_exp_geometry_is_supported(self) -> None:
        cfg = {
            "model_type": "qwen4_exp",
            "text_config": {
                **mc.EXPECTED_QWEN4_EXP_CONFIG,
                "num_experts": 256,
                "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
                "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)],
            }
        }
        report = classify(config=cfg)
        self.assertEqual(report.verdict, "ready", report.reasons)

    def test_rope_theta_at_the_root_is_read(self) -> None:
        cfg = config()
        tc = cfg["text_config"]
        tc["rope_theta"] = tc["rope_parameters"].pop("rope_theta")
        self.assertEqual(classify(config=cfg).verdict, "ready")

    def test_each_geometry_field_is_enforced(self) -> None:
        for key, value in mc.EXPECTED_TEXT_CONFIG.items():
            cfg = config()
            cfg["text_config"][key] = value * 2
            with self.subTest(key=key):
                report = classify(config=cfg)
                self.assertEqual(report.verdict, "unsupported")
                self.assertTrue(any(key in r for r in report.reasons), report.reasons)

    def test_conventions_are_enforced(self) -> None:
        mutations = {
            "attn_output_gate": lambda tc: tc.pop("attn_output_gate"),
            "tie_word_embeddings": lambda tc: tc.update(tie_word_embeddings=True),
            "hidden_act": lambda tc: tc.update(hidden_act="gelu"),
            "layer_types": lambda tc: tc["layer_types"].reverse(),
            "partial_rotary_factor": lambda tc: tc["rope_parameters"].update(partial_rotary_factor=0.5),
        }
        for name, mutate in mutations.items():
            cfg = copy.deepcopy(config())
            mutate(cfg["text_config"])
            with self.subTest(name=name):
                self.assertEqual(classify(config=cfg).verdict, "unsupported")

    def test_other_architectures_are_unsupported(self) -> None:
        for model_type in ("qwen3_moe", "llama", "qwen3_5_moe_text", "qwen3_5", ""):
            with self.subTest(model_type=model_type):
                report = classify(config={"model_type": model_type})
                self.assertEqual(report.verdict, "unsupported")

    def test_qwen4_checkpoint_points_to_its_gguf(self) -> None:
        # Qwen/Qwen4-35B-A3B's own checkpoint is not converted; its GGUFs are.
        report = classify(config={"model_type": "qwen4_moe"})
        self.assertEqual(report.verdict, "unsupported")
        self.assertIn("unsloth/Qwen4-35B-A3B-GGUF", " ".join(report.reasons))

    def test_repo_problems_block_a_served_architecture(self) -> None:
        wm = index()["weight_map"]
        flat = {k.replace("model.language_model.", "model."): v for k, v in wm.items()}
        headless = {k: v for k, v in wm.items() if k != "lm_head.weight"}
        no_tokenizer = api(siblings=[s for s in api()["siblings"]
                                     if s["rfilename"] != "tokenizer.json"])
        cases = {
            "gated": dict(api=api(gated="manual")),
            "private": dict(api=api(private=True)),
            "no index": dict(index=None),
            "unknown namespace": dict(index={"weight_map": flat}),
            "no head": dict(index={"weight_map": headless}),
            "no tokenizer": dict(api=no_tokenizer),
            "no template": dict(template=None, tokenizer_config={}),
        }
        for name, override in cases.items():
            with self.subTest(name=name):
                report = classify(**override)
                self.assertEqual(report.verdict, "blocked", report.reasons)
                self.assertTrue(report.reasons)

    def test_template_sources(self) -> None:
        self.assertEqual(classify(template="other").template, "differs")
        self.assertEqual(classify(template="other").verdict, "ready")
        report = classify(template=None, tokenizer_config={"chat_template": TEMPLATE})
        self.assertEqual((report.verdict, report.template), ("ready", "tokenizer_config"))

    def test_kv_output_cannot_inject_lines(self) -> None:
        report = classify(config={"model_type": "evil\nverdict=ready"})
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            mc.print_kv(report)
        verdicts = [line for line in out.getvalue().splitlines() if line.startswith("verdict=")]
        self.assertEqual(verdicts, ["verdict=unsupported"])

    def test_kv_errors_say_what_kind(self) -> None:
        # tools/add_model.sh turns these into ADD-BAD-URL, ADD-ACCESS and
        # ADD-NETWORK, whose fixes differ.
        import contextlib
        import io
        import json as json_module

        def kind_for(exc: Exception | None, source: str = "org/name") -> str:
            def fake_check(repo: str, revision: str = "") -> mc.Report:
                raise exc
            saved = mc.check
            mc.check = fake_check
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    self.assertEqual(mc.main([source, "--kv"]), 2)
            finally:
                mc.check = saved
            lines = out.getvalue().splitlines()
            self.assertEqual(lines[0], "verdict=error")
            return lines[1]

        self.assertEqual(kind_for(None, "datasets/org/name"), "error_kind=input")
        self.assertEqual(kind_for(mc.AccessError("HTTP 401")), "error_kind=access")
        self.assertEqual(kind_for(RuntimeError("HTTP 500")), "error_kind=network")
        self.assertEqual(kind_for(TimeoutError("timed out")), "error_kind=network")
        self.assertEqual(kind_for(json_module.JSONDecodeError("x", "", 0)), "error_kind=network")


@unittest.skipIf(converter is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class HostileIndexTests(unittest.TestCase):
    def test_a_shard_outside_the_work_folder_is_left_alone(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            victim = root / "victim.txt"
            victim.write_bytes(b"x" * 5000)
            hostile = index()
            hostile["weight_map"]["lm_head.weight"] = "../../victim.txt"
            fetched = {"config.json": config(), "model.safetensors.index.json": hostile}
            argv = ["prepare_agentworld.py", "--output", str(root / "out"),
                    "--work", str(root / "a" / "work")]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(converter, "fetch_json", side_effect=fetched.__getitem__), \
                 mock.patch.object(converter, "download") as download, \
                 self.assertRaises(SystemExit) as caught:
                converter.main()
            self.assertIn("../../victim.txt", str(caught.exception))
            download.assert_not_called()
            self.assertEqual(victim.read_bytes(), b"x" * 5000)


@unittest.skipIf(converter is None, f"prepare_agentworld unavailable: {IMPORT_ERROR}")
class ConverterSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        saved = (converter.REPO, converter.COMMIT, converter.BASE)
        self.addCleanup(lambda: setattr(converter, "REPO", saved[0]))
        self.addCleanup(lambda: setattr(converter, "COMMIT", saved[1]))
        self.addCleanup(lambda: setattr(converter, "BASE", saved[2]))

    def test_repo_and_full_sha_select_the_source(self) -> None:
        converter.select_source("empero-ai/Qwen3.8-35B-A3B-Distill", SHA)
        self.assertEqual(converter.BASE,
                         f"https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill/resolve/{SHA}")

    def test_a_branch_or_malformed_repo_is_refused(self) -> None:
        for repo, revision in (("org/name", "main"), ("org/name", SHA[:12]),
                               ("org", SHA), ("org/name/extra", SHA), ("../x", SHA)):
            with self.subTest(repo=repo, revision=revision), self.assertRaises(SystemExit):
                converter.select_source(repo, revision)

    def test_pinned_models_still_resolve(self) -> None:
        converter.select_model("qwen36")
        self.assertEqual((converter.REPO, converter.COMMIT), converter.MODELS["qwen36"])

    def test_template_is_written_from_tokenizer_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            (out / "tokenizer_config.json").write_text(json.dumps({"chat_template": TEMPLATE}))
            converter.write_template_from_tokenizer_config(out)
            self.assertEqual((out / "chat_template.jinja").read_text(), TEMPLATE)

    def test_a_shipped_template_is_never_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            (out / "chat_template.jinja").write_text("original")
            (out / "tokenizer_config.json").write_text(json.dumps({"chat_template": TEMPLATE}))
            converter.write_template_from_tokenizer_config(out)
            self.assertEqual((out / "chat_template.jinja").read_text(), "original")

    def test_named_template_variants_are_not_guessed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            variants = [{"name": "default", "template": TEMPLATE}]
            (out / "tokenizer_config.json").write_text(json.dumps({"chat_template": variants}))
            converter.write_template_from_tokenizer_config(out)
            self.assertFalse((out / "chat_template.jinja").exists())


if __name__ == "__main__":
    unittest.main()
