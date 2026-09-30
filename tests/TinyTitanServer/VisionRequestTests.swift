import Foundation
import Testing

@testable import TinyTitan
import TinyTitanMemory
@testable import TinyTitanServerCore

/// Images on the request side: decoding, where they may appear, what they
/// leave in the prompt, and the flags that turn them on.
@Suite("Vision requests")
struct VisionRequestTests {
    private static let pngBase64 = "iVBORw0KGgo="

    private func validate(_ json: String) throws -> ValidatedChatRequest {
        let request = try JSONDecoder().decode(OpenAIChatRequest.self, from: Data(json.utf8))
        return try OpenAIRequestValidator.validate(request, modelID: "m")
    }

    @Test func dataURLsDecodeAndRemoteURLsAreRefused() throws {
        let image = try RequestImage(url: "data:image/png;base64,\(Self.pngBase64)", param: "p")
        #expect(image.data == Data(base64Encoded: Self.pngBase64))
        for bad in ["https://example.com/a.png", "file:///etc/passwd", "data:image/png,rawbytes",
                    "data:image/png;base64", "data:image/png;base64,%%%"] {
            #expect(throws: ServerRequestError.self, "\(bad)") {
                _ = try RequestImage(url: bad, param: "p")
            }
        }
    }

    /// Each image leaves the vision placeholder where it stood, and the images
    /// are collected in prompt order across messages -- tool results included.
    @Test func imagesBecomePlaceholdersInOrder() throws {
        let second = "data:image/jpeg;base64,/9j/4AAQ"
        let validated = try validate("""
        {"model":"m","messages":[
          {"role":"user","content":[{"type":"text","text":"a "},
             {"type":"image_url","image_url":{"url":"data:image/png;base64,\(Self.pngBase64)"}},
             {"type":"text","text":" b"}]},
          {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function",
             "function":{"name":"shot","arguments":"{}"}}]},
          {"role":"tool","tool_call_id":"c1","content":[{"type":"image_url","image_url":"\(second)"}]}
        ]}
        """)
        #expect(validated.messages[0].content == "a \(RequestImage.placeholder) b")
        #expect(validated.messages[2].content == RequestImage.placeholder)
        #expect(validated.images.map(\.data) == [Data(base64Encoded: Self.pngBase64),
                                                  Data(base64Encoded: "/9j/4AAQ")])
    }

    @Test func textOnlyRequestsCarryNoImages() throws {
        let validated = try validate(#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#)
        #expect(validated.images.isEmpty)
        #expect(validated.messages[0].content == "hi")
    }

    @Test func imagesOutsideUserAndToolTurnsAreRefused() {
        #expect(throws: ServerRequestError.self) {
            _ = try validate("""
            {"model":"m","messages":[{"role":"system","content":[
              {"type":"image_url","image_url":{"url":"data:image/png;base64,\(Self.pngBase64)"}}]},
              {"role":"user","content":"hi"}]}
            """)
        }
    }

    @Test func anthropicToolResultImagesReachTheValidator() throws {
        let body = """
        {"model":"m","max_tokens":8,"messages":[
          {"role":"user","content":"look"},
          {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"shot","input":{}}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[
             {"type":"text","text":"captured"},
             {"type":"image","source":{"type":"base64","media_type":"image/png","data":"\(Self.pngBase64)"}}]}]}]}
        """
        let request = try JSONDecoder().decode(AnthropicMessagesRequest.self, from: Data(body.utf8))
        let chat = try AnthropicMapper.chatRequest(request)
        let validated = try OpenAIRequestValidator.validate(chat, modelID: "m")
        #expect(validated.images.count == 1)
        #expect(validated.messages.last?.content == "captured" + RequestImage.placeholder)
    }

    /// The memory consolidation runs without images, so it must not render
    /// vision tokens for a turn that had one.
    @Test func consolidationSpellsImagesOut() {
        let request = ServerMemory.consolidationRequest(
            turns: [JournalTurn(session: "s", workspace: "w", index: 0,
                                prompt: "what is \(RequestImage.placeholder) this", reply: "a cat")],
            existing: [], workspace: "w")
        #expect(request.images.isEmpty)
        #expect(request.messages.contains { $0.content?.contains("what is [image] this") == true })
        #expect(!request.messages.contains { $0.content?.contains("<|image_pad|>") == true })
    }

    // MARK: - Arguments

    @Test func visionFlagsParse() throws {
        let arguments = try ServerArguments.parse(
            ["--model", "/m", "--mmproj", "/p/mmproj.gguf", "--image-max-tokens", "2048",
             "--image-min-tokens", "256"], environment: [:])
        #expect(arguments.mmprojPath == "/p/mmproj.gguf")
        #expect(arguments.imageMaxTokens == 2048)
        #expect(arguments.imageMinTokens == 256)
        let defaults = try ServerArguments.parse(["--model", "/m"], environment: [:])
        #expect(defaults.mmprojPath == nil)
        #expect(defaults.imageMaxTokens == 1024 && defaults.imageMinTokens == 1024)
        // A floor above the ceiling is the ceiling.
        let capped = try ServerArguments.parse(
            ["--model", "/m", "--image-max-tokens", "512"], environment: [:])
        #expect(capped.imageMinTokens == 512)
    }

    /// Without --mmproj each model looks for its own file; --no-mmproj and
    /// the CPU engine turn the lookup off.
    @Test func visionSourceDefaultsToDiscovery() throws {
        let env = ["TINYTITAN_MMPROJ_DIR": "/v"]
        #expect(try ServerArguments.parse(["--model", "/m"], environment: env).visionSource
                == .discover(URL(fileURLWithPath: "/v", isDirectory: true)))
        #expect(try ServerArguments.parse(["--model", "/m", "--mmproj", "/p/x.gguf"], environment: env)
                .visionSource == .file(URL(fileURLWithPath: "/p/x.gguf")))
        #expect(try ServerArguments.parse(["--model", "/m", "--no-mmproj"], environment: env).visionSource == nil)
        #expect(try ServerArguments.parse(["--model", "/m", "--cpu"], environment: env).visionSource == nil)
        // The catalog mode discovers per model; only an explicit file is refused there.
        #expect(try ServerArguments.parse(["--model", "m", "--models-dir", "/d"], environment: env)
                .visionSource == .discover(URL(fileURLWithPath: "/v", isDirectory: true)))
        #expect(throws: ServerArgumentError.self) {
            try ServerArguments.parse(["--model", "/m", "--mmproj", "/p", "--no-mmproj"], environment: env)
        }
    }

    @Test func discoveryTriesTheModelIDThenTheWidthlessName() {
        let dir = URL(fileURLWithPath: "/v", isDirectory: true)
        #expect(ServerVision.discoveryCandidates(modelID: "ornith-1.5-35b-a3b-4bit", in: dir).map(\.path)
                == ["/v/ornith-1.5-35b-a3b-4bit.gguf", "/v/ornith-1.5-35b-a3b.gguf",
                    "/v/ornith-1.5-35b-a3b-4bit.vision.gturbo", "/v/ornith-1.5-35b-a3b.vision.gturbo"])
        #expect(ServerVision.discoveryCandidates(modelID: "custom", in: dir).map(\.path)
                == ["/v/custom.gguf", "/v/custom.vision.gturbo"])
    }

    /// A Gemma 4 vision pack sits beside its install first; a hub ID's
    /// organization is not part of the file name.
    @Test func discoveryLooksBesideTheInstallFirst() {
        let dir = URL(fileURLWithPath: "/v", isDirectory: true)
        let install = URL(fileURLWithPath: "/m/gemma4.gturbo", isDirectory: true)
        let paths = ServerVision.discoveryCandidates(modelID: "mlx-community/gemma-4-26b-a4b-it-4bit",
                                                     in: dir, install: install).map(\.path)
        #expect(paths.first == "/m/gemma4.vision.gturbo")
        #expect(paths.contains("/v/gemma-4-26b-a4b-it.vision.gturbo"))
        #expect(!paths.contains { $0.contains("mlx-community") })
    }

    @Test func visionFlagsAreRefusedWhereTheyCannotApply() {
        let cases: [[String]] = [
            ["--model", "/m", "--models-dir", "/d", "--mmproj", "/p"],
            ["--model", "/m", "--cpu", "--mmproj", "/p"],
            ["--model", "/m", "--mmproj", ""],
            ["--model", "/m", "--image-max-tokens", "10"],
            ["--model", "/m", "--image-min-tokens", "99999"],
        ]
        for flags in cases {
            #expect(throws: ServerArgumentError.self, "\(flags)") {
                try ServerArguments.parse(flags, environment: [:])
            }
        }
    }

    // MARK: - Install config

    @Test func installConfigReadsQwenMultimodalWiring() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("vision-config-\(UUID()).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("""
        {"image_token_id": 248056, "vision_start_token_id": 248053, "vision_end_token_id": 248054,
         "text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10]}}}
        """.utf8).write(to: url)
        let config = try ServerVision.readInstallConfig(url)
        #expect(config.image == 248056 && config.visionStart == 248053 && config.visionEnd == 248054)
        #expect(config.sections == SIMD2(11, 10))

        try Data(#"{"text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}}}"#.utf8).write(to: url)
        #expect(throws: ServerVisionError.self) { _ = try ServerVision.readInstallConfig(url) }
    }
}
