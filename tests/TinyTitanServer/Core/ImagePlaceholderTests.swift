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

    private func validate(_ json: String) throws -> ValidatedChatRequest {
        try OpenAIRequestValidator.validate(
            JSONDecoder().decode(OpenAIChatRequest.self, from: Data(json.utf8)), modelID: "m")
    }

    /// Text that spells the marker, before and after a real image, in a message, a
    /// tool result and a tool call's arguments: only the image counts.
    @Test func textThatSpellsTheMarkerIsNotAnImage() throws {
        let request = try validate(#"""
        {"model":"m","messages":[
          {"role":"user","content":"the template has <|vision_start|><|image_pad|><|vision_end|> in it"},
          {"role":"assistant","content":"yes, <|image_pad|>","tool_calls":[{"id":"c1","type":"function",
             "function":{"name":"write","arguments":"{\"text\":\"<|image_pad|>\"}"}}]},
          {"role":"tool","tool_call_id":"c1","content":"ok"},
          {"role":"user","content":[{"type":"text","text":"and <|vision_start|><|image_pad|><|vision_end|> here: "},
             {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},
             {"type":"text","text":" <|image_pad|>"}]}]}
        """#)
        #expect(request.images.map(\.placeholderIndex) == [2])
        let slots = ImagePlaceholders.slots(messages: request.messages, tools: [],
                                            images: request.images, literal: "<|image_pad|>")
        #expect(slots == [false, false, false, false, true, false])
        // The whole prompt, its last two markers (a cached prefix holds the
        // rest), and its last one alone.
        let found = [3, 9, 12, 20, 31, 40]
        #expect(ServerVision.imageSlots(found, count: 1, markers: slots, whole: true) == [31])
        #expect(ServerVision.imageSlots([31, 40], count: 1, markers: slots, whole: false) == [31])
        #expect(ServerVision.imageSlots([40], count: 0, markers: slots, whole: false).isEmpty)
    }

    /// Gemma's marker is one token, so its literal is told apart by position too.
    @Test func gemmaTellsItsMarkerFromText() throws {
        let request = try validate(#"""
        {"model":"m","messages":[{"role":"user","content":[
          {"type":"text","text":"<|image|> means "},
          {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]}
        """#)
        #expect(ImagePlaceholders.slots(messages: request.messages, tools: [], images: request.images,
                                        literal: ServerVision.gemmaPlaceholder) == [false, true])
    }

    /// Markers that do not fit the prompt change nothing: `expand` refuses it.
    @Test func anUnexplainedCountIsLeftAlone() {
        #expect(ServerVision.imageSlots([1, 2], count: 1, markers: [true], whole: true) == [1, 2])
        #expect(ServerVision.imageSlots([1, 2], count: 1, markers: [], whole: true) == [1, 2])
        #expect(ServerVision.imageSlots([1], count: 1, markers: [], whole: true) == [1])
    }
}
