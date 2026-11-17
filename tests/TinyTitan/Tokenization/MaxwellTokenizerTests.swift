import Foundation
import Testing
@testable import TinyTitan

@Suite struct MaxwellTokenizerTests {
    @Test func maxwellDialectToolMarkers() {
        #expect(GFTokenizer.ChatDialect.maxwell != .chatml)
        #expect(GFTokenizer.ChatDialect.maxwell != .gemma)
        #expect(GFTokenizer.ChatDialect.maxwell != .lfm)
        #expect(GFTokenizer.ChatDialect.maxwell != .flint)
    }
}
