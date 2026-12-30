"""The documentation against the code: record fields, flags, settings, and the
`stowaway-stats` examples, whose queries are run."""
import contextlib
import glob
import io
import json
import os
import re
import shlex
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import stowaway_stats as stats

RECORDS = "docs/reference/telemetry-records.md"
# Studies say what was true on their date; the migration plan catalogs legacy/candidate names.
LIVING = [p for p in glob.glob(ROOT + "/docs/**/*.md", recursive=True)
          if not re.search(r"/docs/(studies|personal)/", p)
          and os.path.basename(p) != "stowaway-identity-rename-plan.md"]
LIVING += [os.path.join(ROOT, name) for name in ("README.md", "QUICKSTART.md", "AGENTS.md")]


def read(*names):
    texts = []
    for name in names:
        with open(os.path.join(ROOT, name), encoding="utf-8") as handle:
            texts.append(handle.read())
    return "\n".join(texts)


def code():
    kinds = (".swift", ".py", ".sh", ".ts", ".tsx")
    for folder in ("sources", "tools", "tests", "benchmark"):
        for place, _, names in os.walk(os.path.join(ROOT, folder)):
            for name in names:
                if name.endswith(kinds) and name != os.path.basename(__file__):
                    yield read(os.path.join(place, name))
    yield read("ui/vite.config.ts")


def commands(program, *texts):
    """The documented command lines of one program, comments taken off."""
    for block in re.findall(r"```(?:bash|sh)\n(.*?)```", "\n".join(texts), re.S):
        for line in re.sub(r'"[^"]*"', lambda m: m.group().replace("\n", " "), block).split("\n"):
            if re.match(r"(?:[A-Z_]+=\S+ )*%s(?: |$)" % re.escape(program), line):
                yield line


class DocsMatchCode(unittest.TestCase):
    def fields(self):
        server = "sources/StowawayServer/Core/Telemetry/Records/"
        written = set(re.findall(r'"([a-z][a-z0-9_]+)":', read(
            server + "RunRecord.swift", server + "RequestRecord.swift")))
        written |= set(re.findall(r'fields\["([a-z0-9_]+)"\] =', read(
            server + "TelemetryRecorder.swift", server + "RequestRecord.swift")))
        written |= set(re.findall(r'object\["([a-z_]+)"\] =', read(server + "TelemetryRecorder.swift")))
        for name in ("ServerReading", "MacReading"):
            keys = re.search(r"enum CodingKeys.*?\n    }", read("sources/StowawayApp/Core/%s.swift" % name), re.S).group()
            written |= set(re.findall(r'= "([a-z_]+)"', keys)) | {
                word for line in re.findall(r"case ([a-z, ]+)$", keys, re.M) for word in line.split(", ")}
        return written

    def test_every_recorded_field_is_described_and_every_described_one_recorded(self):
        written, page = self.fields(), read(RECORDS)
        self.assertGreater(len(written), 110)
        self.assertEqual(sorted(written - set(re.findall(r"`([a-z0-9_]+)`", page))), [])
        # The first column of every table from "The format" on.
        table = page[page.index("## The format"):page.index("## What the figures")]
        described = {name for row in re.findall(r"^\|([^|]+)\|", table, re.M)
                     for name in re.findall(r"`([a-z0-9_]+)`", row)}
        self.assertEqual(sorted(described - written), [])

    def test_every_setting_named_is_read_somewhere(self):
        everything = "\n".join(code())
        for path in LIVING:
            for name in set(re.findall(r"\b(?:TINYTITAN|STOWAWAY)_[A-Z0-9_]*[A-Z0-9]\b", read(path))):
                self.assertTrue(name in everything, "%s in %s" % (name, os.path.relpath(path, ROOT)))

    def test_the_flags_of_documented_commands_exist(self):
        launcher = set(re.findall(r"(--[a-z][a-z0-9-]+)[|)]", read("tools/server_launcher.sh")))
        server = set(re.findall(r'"(--[a-z][a-z0-9-]+)"', read("sources/StowawayServer/Core/ServerArguments.swift")))
        texts = [read(path) for path in LIVING]
        found = 0
        for program, known in (("stowaway", launcher), ("tools/server_launcher.sh", launcher),
                               ("~/.stowaway/bin/StowawayServer", server)):
            for line in commands(program, *texts):
                if " add-model" in line:
                    continue
                for flag in re.findall(r"(?<=\s)--[a-z][a-z0-9-]+", line.split("#")[0]):
                    found += 1
                    self.assertIn(flag, known, line)
        self.assertGreater(found, 10)

    def test_the_stats_examples_work(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "server.jsonl"), "w") as handle:
                handle.write(json.dumps({"record": "run", "run_id": "r", "ts_ms": 1, "model_id": "qwen4"}) + "\n")
                handle.write(json.dumps({"record": "request", "request_id": "q", "run_id": "r", "ts_ms": 1,
                                         "model_id": "qwen4", "status": "completed"}) + "\n")
            queries = 0
            for line in commands("stowaway-stats", *map(read, LIVING)):
                arguments = shlex.split(line, comments=True)[1:]
                options = stats.parse(["--dir", folder] + arguments)
                if options.command == "sql" and options.query != "SELECT ...":
                    queries += 1
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                        self.assertEqual(stats.main(["--dir", folder] + arguments), 0, line + out.getvalue())
            self.assertGreaterEqual(queries, 4)


if __name__ == "__main__":
    unittest.main()
