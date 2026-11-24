import Foundation
import Testing
import TinyTitan
@testable import TinyTitanServerCore

/// The request validator writes Qwen's image placeholder; the session swaps
/// in the model's own form before rendering.
@Suite struct ImagePlaceholderTests {
    private func message(_ role: GFTokenizer.Role, _ content: String?) -> GFTokenizer.Message {
        GFTokenizer.Message(role: role, content: content)
    }

    /// MiniCPM-V numbers images across the whole conversation, from 0, the way
    /// its processor's `_prepend_local_ids` does.
    @Test func miniCPMNumbersImagesAcrossTheConversation() {
        let p = RequestImage.placeholder
        let messages = [message(.user, "\(p)\nwhat is this? \(p)"),
                        message(.assistant, "a cat"),
                        message(.user, "and \(p)")]
        let out = ServerModelSession.imagePlaceholders(messages, dialect: .chatml, miniCPM: true)
        #expect(out[0].content == "<image_id>0</image_id><image><|image_pad|></image>\nwhat is this? "
                    + "<image_id>1</image_id><image><|image_pad|></image>")
        #expect(out[1].content == "a cat")
        #expect(out[2].content == "and <image_id>2</image_id><image><|image_pad|></image>")
    }

    @Test func qwenKeepsItsPlaceholder() {
        let messages = [message(.user, "\(RequestImage.placeholder) hi")]
        let out = ServerModelSession.imagePlaceholders(messages, dialect: .chatml, miniCPM: false)
        #expect(out[0].content == messages[0].content)
    }

    /// Inkling 2's marker, in a tool result too; applying it twice (the cache
    /// request and the render) changes nothing more.
    @Test func inklingWritesItsMarkerOnce() {
        let messages = [message(.user, "look"), message(.tool, "done\(RequestImage.placeholder)")]
        let once = ServerModelSession.imagePlaceholders(messages, dialect: .inkling, miniCPM: false)
        #expect(once[0].content == "look")
        #expect(once[1].content == "done" + GFTokenizer.inklingImageMarker)
        let twice = ServerModelSession.imagePlaceholders(once, dialect: .inkling, miniCPM: false)
        #expect(twice[1].content == once[1].content)
    }
}
