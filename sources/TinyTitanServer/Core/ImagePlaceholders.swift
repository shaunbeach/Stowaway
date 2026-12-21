import Foundation
import TinyTitan

/// Tells a conversation's images from text that spells an image marker.
///
/// A prompt marks an image with a token, and a message that contains the marker's
/// spelling (source code, a chat template) encodes to the same token. The counts
/// then disagree, and because the message stays in the history, every later turn of
/// that chat used to be refused.
enum ImagePlaceholders {
    static func count(of needle: String, in text: String) -> Int {
        text.isEmpty ? 0 : text.components(separatedBy: needle).count - 1
    }

    /// One entry for each image token of the rendered conversation, in order: true
    /// where it is an image. `literal` is the spelling that encodes to the served
    /// model's image token. `messages` are the validated ones, before
    /// `imagePlaceholders` writes the model's own marker.
    static func slots(messages: [GFTokenizer.Message],
                      tools: [GFTokenizer.FunctionDefinition],
                      images: [RequestImage],
                      literal: String) -> [Bool] {
        let real = Set(images.map(\.placeholderIndex))
        var slots: [Bool] = []
        func text(_ text: String) {
            slots += Array(repeating: false, count: count(of: literal, in: text))
        }
        func json(_ value: JSONValue) {
            switch value {
            case .string(let string): text(string)
            case .array(let values): values.forEach(json)
            case .object(let members): members.forEach { text($0.key); json($0.value) }
            default: break
            }
        }
        // Tools and system text come first in every template, and hold no image.
        for tool in tools {
            text(tool.description)
            json(tool.parameters)
        }
        var ordinal = 0
        for message in messages {
            let pieces = (message.content ?? "").components(separatedBy: RequestImage.placeholder)
            for (index, piece) in pieces.enumerated() {
                text(piece)
                if index < pieces.count - 1 {
                    slots.append(real.contains(ordinal))
                    ordinal += 1
                }
            }
            message.toolCalls.forEach { json($0.arguments) }
        }
        return slots
    }
}
