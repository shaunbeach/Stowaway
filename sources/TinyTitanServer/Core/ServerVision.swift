import CryptoKit
import Foundation
import ImageIO
import Metal
import TinyTitan

/// Where a session's vision tower comes from, and the image limits.
public struct ServerVisionOptions: Sendable, Equatable {
    public enum Source: Sendable, Equatable {
        /// `--mmproj <file>`: required; a file that does not fit the model
        /// stops the launch.
        case file(URL)
        /// No `--mmproj`: look in this directory for a file named after the
        /// install (`ServerVision.discoveryCandidates`). None is text-only; one
        /// that does not fit is a warning and text-only, never a failed launch.
        case discover(URL)
    }

    public let source: Source
    /// Most language-model tokens one image may take. The image is scaled
    /// down to fit; 1024 tokens is about a megapixel.
    public let maxImageTokens: Int
    /// Fewest tokens an image is given; smaller images are scaled up. Qwen's
    /// towers read fine detail badly below about 1024 tokens -- measured here:
    /// 64 px bold text in a 640x480 image (300 tokens) came back as "HIRE"
    /// and "hiQ", and read exactly once the image was given 1024. llama.cpp
    /// warns about the same threshold.
    public let minImageTokens: Int

    /// Whether `maxImageTokens` was the operator's choice rather than the
    /// default; a Gemma 4 tower keeps its own default otherwise.
    public let maxImageTokensWasSet: Bool

    public static let defaultMaxImageTokens = 1024
    public static let defaultMinImageTokens = 1024

    /// Where discovery looks unless `TINYTITAN_MMPROJ_DIR` says otherwise.
    public static func defaultDiscoveryDirectory(environment: [String: String]) -> URL {
        if let dir = environment["TINYTITAN_MMPROJ_DIR"], !dir.isEmpty {
            return URL(fileURLWithPath: dir, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinytitan/mmproj", isDirectory: true)
    }

    public init(source: Source,
                maxImageTokens: Int = ServerVisionOptions.defaultMaxImageTokens,
                minImageTokens: Int = ServerVisionOptions.defaultMinImageTokens,
                maxImageTokensWasSet: Bool = true) {
        self.source = source
        self.maxImageTokens = maxImageTokens
        self.minImageTokens = min(minImageTokens, maxImageTokens)
        self.maxImageTokensWasSet = maxImageTokensWasSet
    }
}

public enum ServerVisionError: Error, Equatable, CustomStringConvertible {
    case incompatible(String)

    public var description: String {
        switch self {
        case .incompatible(let why): "--mmproj: \(why)"
        }
    }
}

/// A session's vision tower and what it needs to put images into prompts: the
/// install's image token ids, the mRoPE sections (Qwen) or the image markers
/// (Gemma 4), and the image size limits.
///
/// unchecked-invariant: every field is set in `load` and never mutated; the
/// encoders are themselves safe to call from any task.
final class ServerVision: @unchecked Sendable {
    enum Tower {
        /// A Qwen3-VL merger mmproj: rows per 2x2 patch block, mRoPE positions.
        case qwen(VisionEncoder, VisionImagePreprocessor.Limits, sections: SIMD2<UInt32>)
        /// A Gemma 4 vision pack: rows per 3x3 patch block, each image wrapped
        /// in begin/end markers, ordinary positions.
        case gemma(GemmaVisionEncoder, softTokens: Int, begin: Int32, end: Int32)
    }

    let tower: Tower
    let imageTokenID: Int32
    let hiddenSize: Int

    private init(tower: Tower, imageTokenID: Int32, hiddenSize: Int) {
        self.tower = tower
        self.imageTokenID = imageTokenID
        self.hiddenSize = hiddenSize
    }

    /// A Gemma 4 template marks an image with this one token, where the
    /// request validator writes Qwen's `RequestImage.placeholder`.
    static let gemmaPlaceholder = "<|image|>"

    /// Files discovery tries for an install, most specific first: the
    /// manifest's model ID (`ornith-1.5-35b-a3b-4bit.gguf`), then the same
    /// without its width (`ornith-1.5-35b-a3b.gguf`), which serves every
    /// width of the model -- the tower is the same for all of them. A Gemma 4
    /// vision pack is a directory, `<name>.vision.gturbo`: first beside the
    /// install, then under the same names in `directory`.
    static func discoveryCandidates(modelID: String, in directory: URL,
                                    install: URL? = nil) -> [URL] {
        // A hub ID names its organization (`mlx-community/...`); the file
        // takes only the model's own name.
        let name = modelID.split(separator: "/").last.map(String.init) ?? modelID
        var names = [name]
        for suffix in ["-4bit", "-6bit", "-8bit"] where name.hasSuffix(suffix) {
            names.append(String(name.dropLast(suffix.count)))
        }
        var urls: [URL] = []
        if let install {
            let stem = install.deletingPathExtension().lastPathComponent
            urls.append(install.deletingLastPathComponent()
                .appendingPathComponent("\(stem).vision.gturbo", isDirectory: true))
        }
        urls += names.map { directory.appendingPathComponent("\($0).gguf") }
        urls += names.map { directory.appendingPathComponent("\($0).vision.gturbo", isDirectory: true) }
        return urls
    }

    /// A Gemma 4 vision pack is a directory holding a `GTURBO-VISION`
    /// manifest; anything else is taken for an mmproj file.
    static func isGemmaPack(_ url: URL) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory)
            && isDirectory.boolValue
            && FileManager.default.fileExists(atPath: url.appendingPathComponent("manifest.json").path)
    }

    /// Resolve `options` for one session: load a named file (errors
    /// propagate), or discover one (errors become a warning). Nil is text-only.
    static func resolve(options: ServerVisionOptions?,
                        modelID: String,
                        tokenizerFolder: URL,
                        tokenizer: GFTokenizer,
                        runner: RealForwardRunner,
                        hiddenSize: Int,
                        context: MetalContext) throws -> ServerVision? {
        guard let options else { return nil }
        switch options.source {
        case .file(let url):
            return try load(url: url, options: options, tokenizerFolder: tokenizerFolder,
                            tokenizer: tokenizer, runner: runner, hiddenSize: hiddenSize,
                            context: context)
        case .discover(let directory):
            // A model that cannot take images is not an error to discover for.
            let install = tokenizerFolder.deletingLastPathComponent()
            guard runner.visionUnsupportedReason == nil,
                  let url = discoveryCandidates(modelID: modelID, in: directory, install: install)
                    .first(where: { FileManager.default.isReadableFile(atPath: $0.path) }) else {
                return nil
            }
            do {
                let vision = try load(url: url, options: options, tokenizerFolder: tokenizerFolder,
                                      tokenizer: tokenizer, runner: runner, hiddenSize: hiddenSize,
                                      context: context)
                FileHandle.standardError.write(Data(
                    "vision: \(url.path) (found for \(modelID); \(vision.limitsDescription(options)))\n".utf8))
                return vision
            } catch {
                FileHandle.standardError.write(Data(
                    "vision: ignoring \(url.path): \(error); serving \(modelID) text-only\n".utf8))
                return nil
            }
        }
    }

    /// Load the mmproj and check that it, the install and the runner fit
    /// together, so a mismatch fails at launch rather than on the first image.
    static func load(url: URL,
                     options: ServerVisionOptions,
                     tokenizerFolder: URL,
                     tokenizer: GFTokenizer,
                     runner: RealForwardRunner,
                     hiddenSize: Int,
                     context: MetalContext) throws -> ServerVision {
        if let reason = runner.visionUnsupportedReason {
            throw ServerVisionError.incompatible("this model cannot take images: \(reason)")
        }
        if runner.visionUsesBidirectionalBlocks || isGemmaPack(url) {
            return try loadGemma(url: url, options: options, tokenizerFolder: tokenizerFolder,
                                 tokenizer: tokenizer, runner: runner, hiddenSize: hiddenSize,
                                 context: context)
        }
        let config = try readInstallConfig(tokenizerFolder.appendingPathComponent("config.json"))
        let projector = try VisionProjector(url: url, device: context.device)
        guard projector.config.projectionDim == hiddenSize else {
            throw ServerVisionError.incompatible(
                "the projector writes \(projector.config.projectionDim)-wide rows and this model's "
                    + "hidden size is \(hiddenSize); it belongs to another model")
        }
        // The placeholder the request validator writes must tokenize to the
        // install's own vision tokens, or expansion would find nothing.
        let ids = tokenizer.encode(RequestImage.placeholder, addBOS: false)
        guard ids == [config.visionStart, config.image, config.visionEnd] else {
            throw ServerVisionError.incompatible(
                "the tokenizer encodes the image placeholder as \(ids), expected "
                    + "\([config.visionStart, config.image, config.visionEnd])")
        }
        let encoder = try VisionEncoder(projector: projector, context: context)
        let limits = VisionImagePreprocessor.Limits(config: projector.config,
                                                    minTokens: options.minImageTokens,
                                                    maxTokens: options.maxImageTokens)
        return ServerVision(tower: .qwen(encoder, limits, sections: config.sections),
                            imageTokenID: config.image, hiddenSize: hiddenSize)
    }

    /// Load a Gemma 4 vision pack and check it against the install: built for
    /// this install's manifest, projecting to its hidden size, and with the
    /// install's image tokens.
    static func loadGemma(url: URL,
                          options: ServerVisionOptions,
                          tokenizerFolder: URL,
                          tokenizer: GFTokenizer,
                          runner: RealForwardRunner,
                          hiddenSize: Int,
                          context: MetalContext) throws -> ServerVision {
        guard runner.visionUsesBidirectionalBlocks, tokenizer.dialect == .gemma else {
            throw ServerVisionError.incompatible(
                "\(url.lastPathComponent) is a Gemma 4 vision pack and this model is not Gemma 4")
        }
        guard isGemmaPack(url) else {
            throw ServerVisionError.incompatible(
                "Gemma 4 takes a vision pack directory (<model>.vision.gturbo), not \(url.lastPathComponent)")
        }
        let pack = try GemmaVisionPack(url: url, device: context.device)
        guard pack.config.textHiddenSize == hiddenSize else {
            throw ServerVisionError.incompatible(
                "the pack projects to \(pack.config.textHiddenSize)-wide rows and this model's "
                    + "hidden size is \(hiddenSize); it belongs to another model")
        }
        if let expected = pack.compatibleTextManifestSha256 {
            let manifest = tokenizerFolder.deletingLastPathComponent().appendingPathComponent("manifest.json")
            if let data = try? Data(contentsOf: manifest), SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() != expected {
                throw ServerVisionError.incompatible(
                    "\(url.lastPathComponent) was built for another install (manifest SHA-256 \(expected.prefix(12))...)")
            }
        }
        let root = (try? Data(contentsOf: tokenizerFolder.appendingPathComponent("config.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        func id(_ key: String, _ fallback: Int) -> Int32 {
            Int32(exactly: root[key] as? Int ?? fallback) ?? Int32(fallback)
        }
        let image = id("image_token_id", 258_880)
        let begin = id("boi_token_id", 255_999)
        let end = id("eoi_token_id", 258_882)
        let ids = tokenizer.encode(gemmaPlaceholder, addBOS: false)
        guard ids == [image] else {
            throw ServerVisionError.incompatible(
                "the tokenizer encodes \(gemmaPlaceholder) as \(ids), expected [\(image)]")
        }
        let softTokens = options.maxImageTokensWasSet
            ? min(max(options.maxImageTokens, GemmaVisionLimits.minimum), GemmaVisionLimits.maximum)
            : GemmaVisionLimits.defaultTokens
        let encoder = try GemmaVisionEncoder(pack: pack, context: context)
        return ServerVision(tower: .gemma(encoder, softTokens: softTokens, begin: begin, end: end),
                            imageTokenID: image, hiddenSize: hiddenSize)
    }

    /// What discovery reports about the image budget.
    func limitsDescription(_ options: ServerVisionOptions) -> String {
        switch tower {
        case .qwen:
            return "images \(options.minImageTokens)...\(options.maxImageTokens) tokens"
        case .gemma(_, let softTokens, _, _):
            return "images \(softTokens) tokens"
        }
    }

    struct InstallConfig {
        let image: Int32
        let visionStart: Int32
        let visionEnd: Int32
        let sections: SIMD2<UInt32>
    }

    /// The install's multimodal wiring, from the `config.json` it ships
    /// beside its tokenizer (a Qwen 3.5/3.6 `...ForConditionalGeneration`).
    static func readInstallConfig(_ url: URL) throws -> InstallConfig {
        guard let data = try? Data(contentsOf: url),
              let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ServerVisionError.incompatible("the install has no readable \(url.lastPathComponent)")
        }
        func id(_ key: String) throws -> Int32 {
            guard let value = root[key] as? Int, let id = Int32(exactly: value) else {
                throw ServerVisionError.incompatible("the install's config has no \(key); is it a vision-language model?")
            }
            return id
        }
        let text = root["text_config"] as? [String: Any] ?? root
        let rope = text["rope_parameters"] as? [String: Any] ?? text["rope_scaling"] as? [String: Any] ?? [:]
        guard let section = rope["mrope_section"] as? [Int], section.count == 3 else {
            throw ServerVisionError.incompatible("the install's config has no rope mrope_section")
        }
        guard rope["mrope_interleaved"] as? Bool == true else {
            throw ServerVisionError.incompatible("only interleaved mRoPE (Qwen3-VL, Qwen 3.5/3.6) is supported")
        }
        return InstallConfig(image: try id("image_token_id"),
                             visionStart: try id("vision_start_token_id"),
                             visionEnd: try id("vision_end_token_id"),
                             sections: SIMD2(UInt32(section[1]), UInt32(section[2])))
    }

    /// How many prompt tokens `image`'s placeholder token becomes, from its
    /// dimensions alone.
    func tokenCount(for image: RequestImage) -> Int? {
        guard let source = CGImageSourceCreateWithData(image.data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              var width = properties[kCGImagePropertyPixelWidth] as? Int,
              var height = properties[kCGImagePropertyPixelHeight] as? Int else { return nil }
        // Orientations 5-8 are the rotated ones; the tower sees the image upright.
        if let orientation = properties[kCGImagePropertyOrientation] as? Int, orientation >= 5 {
            swap(&width, &height)
        }
        switch tower {
        case .qwen(let encoder, let limits, _):
            let config = encoder.config
            guard let size = try? VisionImagePreprocessor.smartResize(
                height: height, width: width, factor: config.sideFactor, limits: limits) else { return nil }
            return (size.height / config.sideFactor) * (size.width / config.sideFactor)
        case .gemma(let encoder, let softTokens, _, _):
            let config = encoder.config
            guard let size = try? GemmaImagePreprocessor.targetSize(
                height: height, width: width, config: config, softTokens: softTokens) else { return nil }
            // The one placeholder token becomes the markers and the rows.
            return (size.height / config.sideFactor) * (size.width / config.sideFactor) + 2
        }
    }

    struct Prepared {
        let promptIDs: [Int32]
        let input: VisionPrefillInput
        let imageTokens: Int
        let encodeSeconds: Double
    }

    /// Encode `images` and expand each placeholder in `promptIDs` into the
    /// image's run of tokens. The placeholders are matched to the images in
    /// order; a prompt whose placeholder count differs from its image count
    /// (the user typed the marker as text) is refused rather than guessed at.
    func prepare(promptIDs: [Int32], images: [RequestImage]) throws -> Prepared {
        let slots = promptIDs.indices.filter { promptIDs[$0] == imageTokenID }
        guard slots.count == images.count else {
            throw ServerRequestError.invalid(
                message: "the prompt holds \(slots.count) image placeholder(s) for \(images.count) image(s); "
                    + "remove any literal image-token text such as <|image_pad|> or <|image|>",
                param: "messages", code: "invalid_value")
        }
        let start = Date()
        var expanded: [Int32] = []
        var spans: [VisionPrefillInput.Image] = []
        var cursor = 0
        var imageTokens = 0
        for (index, (slot, image)) in zip(slots, images).enumerated() {
            expanded += promptIDs[cursor..<slot]
            let row: VisionPrefillInput.Image
            do {
                row = try encode(image, tokenStart: &expanded)
            } catch let error as VisionImagePreprocessor.PreprocessError {
                throw ServerRequestError.invalid(message: "image \(index + 1): \(error)",
                                                 param: "messages", code: "invalid_image")
            }
            spans.append(row)
            imageTokens += row.span.tokenCount
            cursor = slot + 1
        }
        expanded += promptIDs[cursor...]
        let sections: SIMD2<UInt32>
        if case .qwen(_, _, let qwenSections) = tower { sections = qwenSections } else { sections = .zero }
        return Prepared(promptIDs: expanded,
                        input: VisionPrefillInput(images: spans, sections: sections),
                        imageTokens: imageTokens,
                        encodeSeconds: Date().timeIntervalSince(start))
    }

    /// Encode one image and append its tokens to `expanded`: Qwen's run of
    /// image tokens (its markers are already in the prompt), or Gemma's
    /// begin marker, run and end marker.
    private func encode(_ image: RequestImage,
                        tokenStart expanded: inout [Int32]) throws -> VisionPrefillInput.Image {
        switch tower {
        case .qwen(let encoder, let limits, _):
            let config = encoder.config
            let pre = try VisionImagePreprocessor.preprocess(data: image.data, config: config, limits: limits)
            let embeddings = try encoder.encode(pre)
            let span = VisionImageSpan(tokenStart: expanded.count,
                                       gridHeight: pre.gridHeight / config.spatialMergeSize,
                                       gridWidth: pre.gridWidth / config.spatialMergeSize)
            expanded += Array(repeating: imageTokenID, count: span.tokenCount)
            return VisionPrefillInput.Image(span: span, embeddings: embeddings)
        case .gemma(let encoder, let softTokens, let begin, let end):
            let config = encoder.config
            let pre = try GemmaImagePreprocessor.preprocess(data: image.data, config: config,
                                                            softTokens: softTokens)
            let embeddings = try encoder.encode(pre)
            expanded.append(begin)
            let span = VisionImageSpan(tokenStart: expanded.count,
                                       gridHeight: pre.gridHeight / config.poolingKernel,
                                       gridWidth: pre.gridWidth / config.poolingKernel)
            expanded += Array(repeating: imageTokenID, count: span.tokenCount)
            expanded.append(end)
            return VisionPrefillInput.Image(span: span, embeddings: embeddings)
        }
    }
}

/// Gemma 4's image budgets: 70, 140, 280, 560 or 1120 soft tokens per image
/// in Google's documentation, 280 by default. The server takes any count in
/// that range from `--image-max-tokens`.
enum GemmaVisionLimits {
    static let minimum = 70
    static let maximum = 1120
    static let defaultTokens = 280
}
