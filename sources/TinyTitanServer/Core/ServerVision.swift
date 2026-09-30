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
                minImageTokens: Int = ServerVisionOptions.defaultMinImageTokens) {
        self.source = source
        self.maxImageTokens = maxImageTokens
        self.minImageTokens = min(minImageTokens, maxImageTokens)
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
/// install's image token ids and mRoPE sections, and the pixel limits.
///
/// unchecked-invariant: every field is set in `load` and never mutated; the
/// encoder is itself safe to call from any task.
final class ServerVision: @unchecked Sendable {
    let encoder: VisionEncoder
    let limits: VisionImagePreprocessor.Limits
    let imageTokenID: Int32
    let sections: SIMD2<UInt32>
    let hiddenSize: Int

    private init(encoder: VisionEncoder, limits: VisionImagePreprocessor.Limits,
                 imageTokenID: Int32, sections: SIMD2<UInt32>, hiddenSize: Int) {
        self.encoder = encoder
        self.limits = limits
        self.imageTokenID = imageTokenID
        self.sections = sections
        self.hiddenSize = hiddenSize
    }

    /// File names discovery tries for an install, most specific first: the
    /// manifest's model ID (`ornith-1.5-35b-a3b-4bit.gguf`), then the same
    /// without its width (`ornith-1.5-35b-a3b.gguf`), which serves every
    /// width of the model -- the tower is the same for all of them.
    static func discoveryCandidates(modelID: String, in directory: URL) -> [URL] {
        var names = [modelID]
        for suffix in ["-4bit", "-6bit", "-8bit"] where modelID.hasSuffix(suffix) {
            names.append(String(modelID.dropLast(suffix.count)))
        }
        return names.map { directory.appendingPathComponent("\($0).gguf") }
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
            guard runner.visionUnsupportedReason == nil,
                  let url = discoveryCandidates(modelID: modelID, in: directory)
                    .first(where: { FileManager.default.isReadableFile(atPath: $0.path) }) else {
                return nil
            }
            do {
                let vision = try load(url: url, options: options, tokenizerFolder: tokenizerFolder,
                                      tokenizer: tokenizer, runner: runner, hiddenSize: hiddenSize,
                                      context: context)
                FileHandle.standardError.write(Data(
                    "vision: \(url.path) (found for \(modelID); images \(options.minImageTokens)...\(options.maxImageTokens) tokens)\n".utf8))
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
        return ServerVision(
            encoder: encoder,
            limits: VisionImagePreprocessor.Limits(config: projector.config,
                                                   minTokens: options.minImageTokens,
                                                   maxTokens: options.maxImageTokens),
            imageTokenID: config.image,
            sections: config.sections,
            hiddenSize: hiddenSize)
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

    /// How many prompt tokens `image` will take, from its dimensions alone.
    func tokenCount(for image: RequestImage) -> Int? {
        guard let source = CGImageSourceCreateWithData(image.data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              var width = properties[kCGImagePropertyPixelWidth] as? Int,
              var height = properties[kCGImagePropertyPixelHeight] as? Int else { return nil }
        // Orientations 5-8 are the rotated ones; the tower sees the image upright.
        if let orientation = properties[kCGImagePropertyOrientation] as? Int, orientation >= 5 {
            swap(&width, &height)
        }
        let config = encoder.config
        guard let size = try? VisionImagePreprocessor.smartResize(
            height: height, width: width, factor: config.sideFactor, limits: limits) else { return nil }
        return (size.height / config.sideFactor) * (size.width / config.sideFactor)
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
                    + "remove the literal <|image_pad|> text",
                param: "messages", code: "invalid_value")
        }
        let start = Date()
        var expanded: [Int32] = []
        var spans: [VisionPrefillInput.Image] = []
        var cursor = 0
        var imageTokens = 0
        let config = encoder.config
        for (index, (slot, image)) in zip(slots, images).enumerated() {
            let pre: PreprocessedImage
            do {
                pre = try VisionImagePreprocessor.preprocess(data: image.data, config: config, limits: limits)
            } catch {
                throw ServerRequestError.invalid(message: "image \(index + 1): \(error)",
                                                 param: "messages", code: "invalid_image")
            }
            let embeddings = try encoder.encode(pre)
            let gridHeight = pre.gridHeight / config.spatialMergeSize
            let gridWidth = pre.gridWidth / config.spatialMergeSize
            expanded += promptIDs[cursor..<slot]
            let span = VisionImageSpan(tokenStart: expanded.count,
                                       gridHeight: gridHeight, gridWidth: gridWidth)
            expanded += Array(repeating: imageTokenID, count: span.tokenCount)
            spans.append(VisionPrefillInput.Image(span: span, embeddings: embeddings))
            imageTokens += span.tokenCount
            cursor = slot + 1
        }
        expanded += promptIDs[cursor...]
        return Prepared(promptIDs: expanded,
                        input: VisionPrefillInput(images: spans, sections: sections),
                        imageTokens: imageTokens,
                        encodeSeconds: Date().timeIntervalSince(start))
    }
}
