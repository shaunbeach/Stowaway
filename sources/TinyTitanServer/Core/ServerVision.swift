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
        /// A MiniCPM-V 4.7 mmproj: rows per 4x4 patch block, each image
        /// wrapped in `<image>`/`</image>` (written into the prompt text with
        /// it), canvas positions. `markers` are the tokens transformers counts
        /// into an image's frame when they follow its `</image>`.
        case minicpm(MiniCPMVisionEncoder, sections: SIMD2<UInt32>, imageEnd: Int32, markers: Set<Int32>)
        /// An Inkling 2 mmproj: rows per 40x40 pixels, each image a message
        /// part of its own, ordinary positions.
        case inkling(InklingVisionEncoder, maxTokens: Int)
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

    /// What MiniCPM-V 4.7's processor writes for the `index`th image of a
    /// conversation (counted from 0): its id, then the image between its
    /// markers. The one `<|image_pad|>` becomes the image's run of tokens.
    static func miniCPMPlaceholder(index: Int) -> String {
        "<image_id>\(index)</image_id><image><|image_pad|></image>"
    }

    var isMiniCPM: Bool {
        if case .minicpm = tower { return true }
        return false
    }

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

    /// Bytes the vision weights `options` would load take, read from the files
    /// before anything is loaded: the encoder is loaded at launch and copied
    /// into memory, so a `--ram-budget` target has to set it aside. Zero when
    /// there is no vision source, or discovery would find nothing.
    static func plannedResidentBytes(options: ServerVisionOptions?, modelID: String,
                                     install: URL) -> Int {
        guard let options else { return 0 }
        let url: URL
        switch options.source {
        case .file(let file):
            url = file
        case .discover(let directory):
            guard let found = discoveryCandidates(modelID: modelID, in: directory, install: install)
                .first(where: { FileManager.default.isReadableFile(atPath: $0.path) }) else { return 0 }
            url = found
        }
        let resolved = url.resolvingSymlinksInPath()
        let fileManager = FileManager.default
        if isGemmaPack(resolved) {
            let files = fileManager.enumerator(at: resolved, includingPropertiesForKeys: [.fileSizeKey])
            var total = 0
            while let file = files?.nextObject() as? URL {
                total += (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            }
            return total
        }
        return ((try? fileManager.attributesOfItem(atPath: resolved.path)[.size]) as? NSNumber)?
            .intValue ?? 0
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
                StandardError.write(Data(
                    "vision: \(url.path) (found for \(modelID); \(vision.limitsDescription(options)))\n".utf8))
                return vision
            } catch {
                StandardError.write(Data(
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
        if MiniCPMVisionProjector.isMiniCPMV(url) {
            return try loadMiniCPM(url: url, tokenizerFolder: tokenizerFolder, tokenizer: tokenizer,
                                   hiddenSize: hiddenSize, context: context)
        }
        if InklingVisionProjector.isInkling(url) || tokenizer.dialect == .inkling {
            return try loadInkling(url: url, options: options, tokenizer: tokenizer,
                                   hiddenSize: hiddenSize, context: context)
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

    /// Load a MiniCPM-V 4.7 mmproj and check it against the install: the
    /// projector's width, the image markers in the tokenizer, and the
    /// interleaved mRoPE sections in the text config.
    static func loadMiniCPM(url: URL,
                            tokenizerFolder: URL,
                            tokenizer: GFTokenizer,
                            hiddenSize: Int,
                            context: MetalContext) throws -> ServerVision {
        guard tokenizer.dialect == .chatml else {
            throw ServerVisionError.incompatible("\(url.lastPathComponent) is a MiniCPM-V mmproj and this model is not")
        }
        let projector = try MiniCPMVisionProjector(url: url, device: context.device)
        guard projector.config.projectionDim == hiddenSize else {
            throw ServerVisionError.incompatible(
                "the projector writes \(projector.config.projectionDim)-wide rows and this model's "
                    + "hidden size is \(hiddenSize); it belongs to another model")
        }
        func id(_ token: String) throws -> Int32 {
            let ids = tokenizer.encode(token, addBOS: false)
            guard ids.count == 1 else {
                throw ServerVisionError.incompatible("the tokenizer has no single token for \(token)")
            }
            return ids[0]
        }
        let pad = try id("<|image_pad|>")
        let start = try id("<image>")
        let end = try id("</image>")
        let markers: Set<Int32> = [start, end, try id("<slice>"), try id("</slice>"), try id("\n")]
        // The placeholder must tokenize with the markers around one pad, or
        // expansion would put the image somewhere the positions do not expect.
        let placeholder = tokenizer.encode(miniCPMPlaceholder(index: 0), addBOS: false)
        guard placeholder.suffix(3) == [start, pad, end] else {
            throw ServerVisionError.incompatible(
                "the tokenizer encodes the MiniCPM image placeholder as \(placeholder)")
        }
        let sections = try readMRoPESections(tokenizerFolder.appendingPathComponent("config.json"))
        let encoder = try MiniCPMVisionEncoder(projector: projector, context: context)
        return ServerVision(tower: .minicpm(encoder, sections: sections, imageEnd: end, markers: markers),
                            imageTokenID: pad, hiddenSize: hiddenSize)
    }

    /// Load an Inkling 2 mmproj and check it against the install: the
    /// projector's width and the image tokens in the tokenizer.
    static func loadInkling(url: URL,
                            options: ServerVisionOptions,
                            tokenizer: GFTokenizer,
                            hiddenSize: Int,
                            context: MetalContext) throws -> ServerVision {
        guard tokenizer.dialect == .inkling else {
            throw ServerVisionError.incompatible("\(url.lastPathComponent) is an Inkling 2 mmproj and this model is not")
        }
        let projector = try InklingVisionProjector(url: url, device: context.device)
        guard projector.config.projectionDim == hiddenSize else {
            throw ServerVisionError.incompatible(
                "the projector writes \(projector.config.projectionDim)-wide rows and this model's "
                    + "hidden size is \(hiddenSize); it belongs to another model")
        }
        let token = tokenizer.encode(GFTokenizer.inklingImageToken, addBOS: false)
        let marker = tokenizer.encode(GFTokenizer.inklingImageMarker, addBOS: false)
        guard token.count == 1, marker.count == 3, marker[1] == token[0] else {
            throw ServerVisionError.incompatible(
                "the tokenizer encodes the Inkling image marker as \(marker)")
        }
        let encoder = try InklingVisionEncoder(projector: projector, context: context)
        return ServerVision(tower: .inkling(encoder, maxTokens: options.maxImageTokensWasSet
                                                ? options.maxImageTokens : inklingDefaultMaxTokens),
                            imageTokenID: token[0], hiddenSize: hiddenSize)
    }

    /// Most tokens an Inkling image takes unless `--image-max-tokens` says
    /// otherwise: a 1920x1080 screenshot (1,296) is read at full size. The
    /// reference never resizes, so a smaller image is never scaled up.
    static let inklingDefaultMaxTokens = 1296

    /// The interleaved mRoPE sections of a Qwen 3.5-family text config.
    static func readMRoPESections(_ url: URL) throws -> SIMD2<UInt32> {
        guard let data = try? Data(contentsOf: url),
              let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ServerVisionError.incompatible("the install has no readable \(url.lastPathComponent)")
        }
        let text = root["text_config"] as? [String: Any] ?? root
        let rope = text["rope_parameters"] as? [String: Any] ?? text["rope_scaling"] as? [String: Any] ?? [:]
        guard let section = rope["mrope_section"] as? [Int], section.count == 3 else {
            throw ServerVisionError.incompatible("the install's config has no rope mrope_section")
        }
        guard rope["mrope_interleaved"] as? Bool == true else {
            throw ServerVisionError.incompatible("only interleaved mRoPE (Qwen3-VL, Qwen 3.5/3.6) is supported")
        }
        return SIMD2(UInt32(section[1]), UInt32(section[2]))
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
            if let data = try? Data(contentsOf: manifest), SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() != expected {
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
        case .minicpm(let encoder, _, _, _):
            let side = encoder.config.imageSize / encoder.config.sideFactor
            return "images at overview resolution, about \(side * side) tokens"
        case .inkling(_, let maxTokens):
            return "images up to \(maxTokens) tokens"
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

    /// The language-model grid `image` will take -- rows by columns of
    /// image tokens -- from its dimensions alone, exactly as encoding it will
    /// size it. Nil when the header cannot be read.
    func plannedGrid(for image: RequestImage) -> (height: Int, width: Int)? {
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
            let factor = encoder.config.sideFactor
            guard let size = try? VisionImagePreprocessor.smartResize(
                height: height, width: width, factor: factor, limits: limits) else { return nil }
            return (size.height / factor, size.width / factor)
        case .gemma(let encoder, let softTokens, _, _):
            let config = encoder.config
            guard let size = try? GemmaImagePreprocessor.targetSize(
                height: height, width: width, config: config, softTokens: softTokens) else { return nil }
            return (size.height / config.sideFactor, size.width / config.sideFactor)
        case .minicpm(let encoder, _, _, _):
            let config = encoder.config
            guard let size = try? MiniCPMImagePreprocessor.targetSize(
                width: width, height: height, config: config) else { return nil }
            return (size.height / config.sideFactor, size.width / config.sideFactor)
        case .inkling(let encoder, let maxTokens):
            guard let plan = try? InklingImagePreprocessor.plan(
                width: width, height: height, config: encoder.config, maxTokens: maxTokens) else { return nil }
            return (plan.rows, plan.columns)
        }
    }

    /// How many prompt tokens `image`'s placeholder token becomes, from its
    /// dimensions alone.
    func tokenCount(for image: RequestImage) -> Int? {
        guard let grid = plannedGrid(for: image) else { return nil }
        // Gemma's one placeholder token becomes the markers and the rows.
        if case .gemma = tower { return grid.height * grid.width + 2 }
        return grid.height * grid.width
    }

    /// The entries of `found` that are images, or `found` itself when that needs
    /// no telling apart or `markers` does not fit it. A tail of the conversation
    /// (`whole` false) is matched to the end of `markers`.
    static func imageSlots(_ found: [Int], count: Int, markers: [Bool], whole: Bool) -> [Int] {
        guard found.count != count, whole ? markers.count == found.count
                                          : markers.count >= found.count else { return found }
        let images = zip(found, markers.suffix(found.count)).filter(\.1).map(\.0)
        return images.count == count ? images : found
    }

    /// The text that encodes to this model's image marker.
    var markerText: String {
        switch tower {
        case .gemma: Self.gemmaPlaceholder
        case .inkling: GFTokenizer.inklingImageMarker
        default: "<|image_pad|>"
        }
    }

    /// Hex SHA-256 of each image's bytes: what tells two images apart in the
    /// prompt cache, whose tokens cannot (every image's placeholders are the
    /// same token).
    static func digests(_ images: [RequestImage]) -> [String] {
        images.map { SHA256.hash(data: $0.data).map { String(format: "%02x", $0) }.joined() }
    }

    /// Expand each image placeholder at or after `start` into the image's run
    /// of tokens -- Qwen's run (its markers are already in the prompt), or
    /// Gemma's begin marker, run and end marker -- sized from the images'
    /// dimensions, without encoding them. The placeholders are matched to
    /// `images` in order. Text that spells the marker makes more of them than
    /// images; `markers` (`ImagePlaceholders.slots`, for the whole conversation)
    /// then says which are images, and the others stay the text's own token. A
    /// count it does not explain is refused rather than guessed at. Returns the
    /// spans in the expanded tokens' positions.
    func expand(_ ids: [Int32], from start: Int = 0,
                images: ArraySlice<RequestImage>,
                markers: [Bool] = []) throws -> (ids: [Int32], spans: [VisionImageSpan]) {
        let slots = Self.imageSlots(ids.indices.filter { $0 >= start && ids[$0] == imageTokenID },
                                    count: images.count, markers: markers, whole: start == 0)
        guard slots.count == images.count else {
            throw ServerRequestError.invalid(
                message: "the prompt holds \(slots.count) image placeholder(s) for \(images.count) image(s); "
                    + "remove any literal image-token text such as <|image_pad|> or <|image|>",
                param: "messages", code: "invalid_value")
        }
        var expanded: [Int32] = []
        var spans: [VisionImageSpan] = []
        var cursor = 0
        for (index, (slot, image)) in zip(slots, images).enumerated() {
            guard let grid = plannedGrid(for: image) else {
                throw ServerRequestError.invalid(
                    message: "image \(images.startIndex + index + 1): "
                        + "\(VisionImagePreprocessor.PreprocessError.undecodable)",
                    param: "messages", code: "invalid_image")
            }
            expanded += ids[cursor..<slot]
            if case .gemma(_, _, let begin, _) = tower { expanded.append(begin) }
            let span = VisionImageSpan(tokenStart: expanded.count,
                                       gridHeight: grid.height, gridWidth: grid.width)
            expanded += Array(repeating: imageTokenID, count: span.tokenCount)
            if case .gemma(_, _, _, let end) = tower { expanded.append(end) }
            spans.append(span)
            cursor = slot + 1
        }
        expanded += ids[cursor...]
        if case .minicpm(_, _, let imageEnd, let markers) = tower {
            // The frame runs from `<image>` through `</image>` and any marker
            // or newline right after it; the canvas positions need its length.
            spans = try spans.enumerated().map { index, span in
                var tail = 0
                while span.tokenEnd + tail < expanded.count,
                      markers.contains(expanded[span.tokenEnd + tail]) { tail += 1 }
                guard tail >= 1, expanded[span.tokenEnd] == imageEnd else {
                    throw ServerRequestError.invalid(
                        message: "image \(images.startIndex + index + 1) is not followed by </image>",
                        param: "messages", code: "invalid_value")
                }
                return VisionImageSpan(tokenStart: span.tokenStart, gridHeight: span.gridHeight,
                                       gridWidth: span.gridWidth, frameTail: tail)
            }
        }
        return (expanded, spans)
    }

    /// Encode `images` into the rows for `spans` (from `expand`, in order).
    func encode(_ images: ArraySlice<RequestImage>, spans: [VisionImageSpan]) throws -> VisionPrefillInput {
        precondition(images.count == spans.count, "one span per image")
        var rows: [VisionPrefillInput.Image] = []
        for (index, (image, span)) in zip(images, spans).enumerated() {
            let embeddings: MTLBuffer
            let grid: (height: Int, width: Int)
            do {
                switch tower {
                case .qwen(let encoder, let limits, _):
                    let config = encoder.config
                    let pre = try VisionImagePreprocessor.preprocess(data: image.data, config: config,
                                                                     limits: limits)
                    embeddings = try encoder.encode(pre)
                    grid = (pre.gridHeight / config.spatialMergeSize, pre.gridWidth / config.spatialMergeSize)
                case .gemma(let encoder, let softTokens, _, _):
                    let config = encoder.config
                    let pre = try GemmaImagePreprocessor.preprocess(data: image.data, config: config,
                                                                    softTokens: softTokens)
                    embeddings = try encoder.encode(pre)
                    grid = (pre.gridHeight / config.poolingKernel, pre.gridWidth / config.poolingKernel)
                case .minicpm(let encoder, _, _, _):
                    let pre = try MiniCPMImagePreprocessor.preprocess(data: image.data, config: encoder.config)
                    embeddings = try encoder.encode(pre)
                    grid = (pre.gridHeight / 4, pre.gridWidth / 4)
                case .inkling(let encoder, let maxTokens):
                    let pre = try InklingImagePreprocessor.preprocess(data: image.data, config: encoder.config,
                                                                      maxTokens: maxTokens)
                    embeddings = try encoder.encode(pre)
                    grid = (pre.gridHeight / 2, pre.gridWidth / 2)
                }
            } catch let error as VisionImagePreprocessor.PreprocessError {
                throw ServerRequestError.invalid(message: "image \(images.startIndex + index + 1): \(error)",
                                                 param: "messages", code: "invalid_image")
            }
            // The plan sized the prompt from the header; the decoded image
            // must agree, or the rows would not fill their placeholders.
            guard grid.height == span.gridHeight, grid.width == span.gridWidth else {
                throw ServerRequestError.invalid(
                    message: "image \(images.startIndex + index + 1) decoded to a \(grid.height)x\(grid.width) "
                        + "grid; its header promised \(span.gridHeight)x\(span.gridWidth)",
                    param: "messages", code: "invalid_image")
            }
            rows.append(VisionPrefillInput.Image(span: span, embeddings: embeddings))
        }
        switch tower {
        case .qwen(_, _, let sections):
            return VisionPrefillInput(images: rows, sections: sections)
        case .minicpm(_, let sections, _, _):
            return VisionPrefillInput(images: rows, sections: sections, style: .canvas)
        case .gemma, .inkling:
            return VisionPrefillInput(images: rows, sections: .zero)
        }
    }

    /// Number of images whose tokens lie in `ids`: runs of the image token,
    /// which the markers between two images always separate.
    func imageRuns(in ids: ArraySlice<Int32>) -> Int {
        var runs = 0
        var previous: Int32?
        for id in ids {
            if id == imageTokenID && previous != imageTokenID { runs += 1 }
            previous = id
        }
        return runs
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
