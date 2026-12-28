import Foundation
import StowawayPage
import Testing

@testable import StowawayAppCore

@Suite("Stowaway app")
struct PageSchemeHandlerTests {
    /// An app's folder of resources, with a history program that repeats what
    /// it was asked, as JSON.
    private static func makeResources() throws -> URL {
        let files = FileManager.default
        let folder = files.temporaryDirectory.appendingPathComponent("stowaway-app-\(UUID().uuidString)")
        for name in ["page/assets", "tools"] {
            try files.createDirectory(at: folder.appendingPathComponent(name), withIntermediateDirectories: true)
        }
        try Data("<p>page</p>".utf8).write(to: folder.appendingPathComponent("page/index.html"))
        try Data("let a".utf8).write(to: folder.appendingPathComponent("page/assets/index-abc.js"))
        try Data("""
            import json, sys
            if sys.argv[1] == "request":
                print(json.dumps({"error": "none"})); sys.exit(1)
            print(json.dumps(sys.argv[1:]))
            """.utf8).write(to: folder.appendingPathComponent("tools/stowaway_history.py"))
        try Data("""
            import json, sys
            if "fail-me" in sys.argv:
                print(json.dumps({"error": "layout error"})); sys.exit(1)
            print(json.dumps({"argv": sys.argv[1:]}))
            """.utf8).write(to: folder.appendingPathComponent("tools/slot_layout_tool.py"))
        return folder
    }

    private static func url(_ text: String) throws -> URL {
        try #require(URL(string: "stowaway://app" + text))
    }

    @Test func aQuestionBecomesArguments() throws {
        let ask = { (text: String) in HistoryTool.arguments(for: try Self.url(text)) }
        #expect(try ask("/history/requests") == ["requests"])
        #expect(try ask("/history/requests?limit=100&model=a%20b&before=17.5~id")
            == ["requests", "--limit=100", "--model=a b", "--before=17.5~id"])
        #expect(try ask("/history/compare?a=set~m~1~0.04~88&b=build~m~1a2b&prompt=long")
            == ["compare", "--a=set~m~1~0.04~88", "--b=build~m~1a2b", "--prompt=long"])
        #expect(try ask("/history/requests?limit=100&setup=set~m~0~-~88") == ["requests", "--limit=100", "--setup=set~m~0~-~88"])
        #expect(try ask("/history/explore?model=m&prompt=long") == ["explore", "--model=m", "--prompt=long"])
        #expect(try ask("/history/layout_fit?model=m&prompt=short&day=2026-12-27&run_id=r1")
            == ["layout_fit", "--model=m", "--prompt=short", "--day=2026-12-27", "--run_id=r1"])
        #expect(try ask("/history/run_replay?run_id=r1&limit=50")
            == ["run_replay", "--run_id=r1", "--limit=50"])
        #expect(try ask("/history/requests?from_ts=10&to_ts=20&run_id=r1&server_id=s1&hotrod_budget=off&cache_tier=ram&git_sha=ab12&workspace=ws&q=err&sort_by=ttft_ms&sort_dir=asc")
            == ["requests", "--from_ts=10", "--to_ts=20", "--run_id=r1", "--server_id=s1",
                "--hotrod_budget=off", "--cache_tier=ram", "--git_sha=ab12", "--workspace=ws",
                "--q=err", "--sort_by=ttft_ms", "--sort_dir=asc"])
        // A value cannot become an option of its own.
        #expect(try ask("/history/request?id=--dir%3D%2Fetc") == ["request", "--id=--dir=/etc"])
    }

    @Test func nothingElseCanBeAsked() throws {
        for text in ["/history/", "/history/sql?query=x", "/history/requests/x", "/history/requests?dir=/etc",
                     "/history/request?limit=1", "/history/requests?limit", "/history/request?id=a%00b", "/other"] {
            #expect(HistoryTool.arguments(for: try Self.url(text)) == nil, "\(text)")
        }
    }

    @Test @MainActor func answersWithThePageAndTheHistory() async throws {
        let folder = try Self.makeResources()
        defer { try? FileManager.default.removeItem(at: folder) }
        let resources = try #require(AppResources(bundled: folder, executable: nil))
        let handler = PageSchemeHandler(
            resources: resources, watch: MacWatch(recording: false, folder: nil, macmon: nil))
        let home = await handler.response(to: try #require(PageSchemeHandler.home))
        #expect(home == .init(status: 200, contentType: "text/html; charset=utf-8", body: Data("<p>page</p>".utf8)))
        #expect(await handler.response(to: try Self.url("/assets/index-abc.js")).status == 200)
        #expect(await handler.response(to: try Self.url("/../tools/stowaway_history.py")).status == 404)

        let list = await handler.response(to: try Self.url("/history/requests?limit=2"))
        #expect(list.status == 200)
        #expect(try JSONDecoder().decode([String].self, from: list.body) == ["requests", "--limit=2"])
        // The program's own words about a failure reach the page.
        let missing = await handler.response(to: try Self.url("/history/request?id=x"))
        #expect(missing.status == 500)
        #expect(try JSONDecoder().decode([String: String].self, from: missing.body) == ["error": "none"])
        #expect(await handler.response(to: try Self.url("/history/sql")).status == 400)

        let mac = await handler.response(to: try Self.url("/mac?port=8081"))
        let fields = try #require(try JSONSerialization.jsonObject(with: mac.body) as? [String: Any])
        #expect(fields["recording"] as? String == "off")
        #expect((fields["ram_bytes"] as? Int ?? 0) > 0)

        let preview = await handler.response(
            to: try Self.url("/layouts/preview?model=qwen4&day=2026-12-27&max_shift=24&objective=balanced"))
        #expect(preview.status == 200)
        let previewBody = try JSONDecoder().decode([String: [String]].self, from: preview.body)
        #expect(previewBody["argv"] == [
            "fit", "--model=qwen4", "--from-telemetry", "--json",
            "--day=2026-12-27", "--max-shift=24", "--objective=balanced",
        ])

        let saved = await handler.response(
            to: try Self.url("/layouts/save?model=qwen4&name=cpp-code&notes=C%2B%2B%20day&run_id=r1&force=1"))
        #expect(saved.status == 200)
        let savedBody = try JSONDecoder().decode([String: [String]].self, from: saved.body)
        #expect(savedBody["argv"] == [
            "fit", "--model=qwen4", "--from-telemetry", "--json",
            "--save=cpp-code", "--notes=C++ day", "--force", "--run-id=r1",
        ])

        let failed = await handler.response(to: try Self.url("/layouts/delete?name=fail-me"))
        #expect(failed.status == 400)
        #expect(try JSONDecoder().decode([String: String].self, from: failed.body) == ["error": "layout error"])
        #expect(await handler.response(to: try Self.url("/layouts/unknown")).status == 400)
    }

    @Test func layoutActionsBecomeSafeArguments() throws {
        let ask = { (text: String) in LayoutTool.arguments(for: try Self.url(text)) }
        #expect(try ask("/layouts/list") == ["list", "--json"])
        #expect(try ask("/layouts/show?name=cpp-code") == ["show", "cpp-code", "--json"])
        #expect(try ask("/layouts/delete?name=cpp-code") == ["delete", "cpp-code", "--json"])
        #expect(try ask("/layouts/preview?model=m&all_replies=1")
            == ["fit", "--model=m", "--from-telemetry", "--json", "--all-replies"])
        for bad in [
            "/layouts/", "/layouts/fit?model=m", "/layouts/show",
            "/layouts/show?name=../etc", "/layouts/delete?name=--force",
            "/layouts/delete?name=has%20space", "/layouts/preview",
            "/layouts/save?model=m", "/layouts/save?model=m&name=a/b",
            "/layouts/list?extra=1",
        ] {
            #expect(try ask(bad) == nil, "\(bad)")
        }
    }

    @Test func aMissingPythonIsSaid() async {
        let nowhere = URL(fileURLWithPath: "/nowhere/python3")
        let answer = await HistoryTool(script: nowhere, python: nowhere).answer(["requests"])
        #expect(!answer.succeeded)
        #expect(String(decoding: answer.json, as: UTF8.self).contains("Python could not be started"))
    }

    @Test func cancellingHistoryTaskTerminatesSubprocess() async throws {
        let script = FileManager.default.temporaryDirectory
            .appendingPathComponent("sleep-history-\(UUID().uuidString).py")
        try Data("import time\ntime.sleep(30)\n".utf8).write(to: script)
        defer { try? FileManager.default.removeItem(at: script) }

        let tool = HistoryTool(script: script)
        let started = ContinuousClock.now
        let task = Task { await tool.answer(["requests"]) }
        try await Task.sleep(for: .milliseconds(150))
        task.cancel()
        let answer = await task.value
        let elapsed = started.duration(to: .now)
        #expect(!answer.succeeded)
        #expect(elapsed < .seconds(5))
    }

    @Test func oversizedHistoryOutputIsCapped() async throws {
        let script = FileManager.default.temporaryDirectory
            .appendingPathComponent("big-history-\(UUID().uuidString).py")
        try Data("import sys\nsys.stdout.write('x' * 200000)\n".utf8).write(to: script)
        defer { try? FileManager.default.removeItem(at: script) }

        let answer = await HistoryTool(script: script, maxOutputBytes: 4096).answer(["requests"])
        #expect(!answer.succeeded)
        #expect(String(decoding: answer.json, as: UTF8.self).contains("size limit"))
    }

    @Test func anInstalledAppUsesItsOwnFilesAndACheckoutItsOwn() throws {
        let folder = try Self.makeResources()
        defer { try? FileManager.default.removeItem(at: folder) }
        let resources = try #require(AppResources(bundled: folder, executable: nil))
        #expect(resources.historyScript.path == folder.appendingPathComponent("tools/stowaway_history.py").path)
        // The same files, laid out as in a checkout and found from a program built in it.
        let files = FileManager.default
        try files.createDirectory(at: folder.appendingPathComponent("ui"), withIntermediateDirectories: true)
        try files.moveItem(at: folder.appendingPathComponent("page"), to: folder.appendingPathComponent("ui/dist"))
        try Data().write(to: folder.appendingPathComponent("Package.swift"))
        let program = folder.appendingPathComponent(".build/release/StowawayApp")
        #expect(AppResources(bundled: folder, executable: program)?.page.file(at: "/") != nil)
        #expect(AppResources(bundled: nil, executable: URL(fileURLWithPath: "/usr/bin/true")) == nil)
    }
}
