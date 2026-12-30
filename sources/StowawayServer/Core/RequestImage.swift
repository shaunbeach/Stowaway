import Foundation

/// An image a request carries, decoded from its `data:` URL (or an Anthropic
/// base64 block) into the file bytes: PNG, JPEG, GIF, WebP, HEIC or TIFF.
///
/// Only inline images are accepted. The server is loopback-only and fetches
/// nothing on a request's behalf, so an `http(s)://` URL is refused with a
/// message saying to send the image inline -- which is what the clients this
/// server serves (Zed, Codex, Claude Code, `curl`) do.
public struct RequestImage: Sendable, Equatable {
    /// What an image leaves in the prompt text: Qwen's vision markers around
    /// one image placeholder. The session expands the placeholder to one token
    /// per image row once the image's size is known.
    public static let placeholder = "<|vision_start|><|image_pad|><|vision_end|>"

    /// Ceiling on one decoded image. A 12 MP JPEG is a few megabytes; this
    /// leaves room for PNG screenshots without inviting a decompression bomb.
    public static let maximumBytes = 20 * 1_048_576

    public let data: Data

    /// Which `placeholder` of the conversation's message texts is this image,
    /// counting from 0. A message can also spell the placeholder as text (a chat
    /// template a tool read does), and only the validator can tell the two apart.
    var placeholderIndex = 0

    public init(data: Data) {
        self.data = data
    }

    public init(url: String, param: String) throws {
        let trimmed = url.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.lowercased().hasPrefix("data:") else {
            throw ServerRequestError.invalid(
                message: "only inline images (data: URLs) are supported; "
                    + "this loopback server does not fetch remote URLs",
                param: param, code: "unsupported_content")
        }
        guard let comma = trimmed.firstIndex(of: ",") else {
            throw ServerRequestError.invalid(
                message: "malformed data: URL", param: param, code: "invalid_value")
        }
        let header = trimmed[trimmed.index(trimmed.startIndex, offsetBy: 5)..<comma].lowercased()
        guard header.split(separator: ";").contains("base64") else {
            throw ServerRequestError.invalid(
                message: "image data: URLs must be base64-encoded",
                param: param, code: "invalid_value")
        }
        try self.init(base64: String(trimmed[trimmed.index(after: comma)...]), param: param)
    }

    public init(base64: String, param: String) throws {
        // Upper bound before decoding: 4 base64 characters carry 3 bytes.
        guard base64.utf8.count / 4 * 3 <= Self.maximumBytes + 3 else {
            throw ServerRequestError.invalid(
                message: "image exceeds \(Self.maximumBytes / 1_048_576) MiB",
                param: param, code: "request_too_large")
        }
        guard let data = Data(base64Encoded: base64, options: .ignoreUnknownCharacters),
              !data.isEmpty else {
            throw ServerRequestError.invalid(
                message: "image data is not valid base64", param: param, code: "invalid_value")
        }
        self.init(data: data)
    }
}
