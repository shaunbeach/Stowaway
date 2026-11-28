import Foundation
import Testing
@testable import TinyTitan

/// The sampler's width: ids the detokenizer can decode, never past the
/// tokenizer's highest token (upstream AUD-0101), and a hole lower in the
/// vocabulary does not shrink it.
@Suite struct DecodableVocabularyTests {
    @Test func decodableWidthEndsAtTheHighestToken() async throws {
        let folder = try #require(Bundle.module.url(
            forResource: "OrnithChatMLTokenizer", withExtension: nil, subdirectory: "Fixtures"))
        let tok = try await GFTokenizer.load(from: folder)
        // The fixture's highest special token is a ChatML control id near the
        // top of Qwen's range; the padded head is wider.
        #expect(tok.decodableVocabSize <= tok.vocabSize)
        #expect(tok.decodableVocabSize > Int(tok.endOfTurnID))
        #expect(tok.decodableVocabSize > 248_000)
    }
}
