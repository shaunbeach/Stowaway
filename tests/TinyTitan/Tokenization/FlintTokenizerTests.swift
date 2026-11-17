import Foundation
import Testing
@testable import TinyTitan

@Suite struct FlintTokenizerTests {
    @Test func flintDialectToolMarkers() {
        // Dialect tool markers for flint should use ChatML style XML markers
        #expect(GFTokenizer.ChatDialect.flint != .chatml)
        #expect(GFTokenizer.ChatDialect.flint != .gemma)
        #expect(GFTokenizer.ChatDialect.flint != .lfm)
    }

    @Test func developerRoleNormalization() {
        // Standard templateRole maps developer -> system
        #expect(GFTokenizer.Role.developer.templateRole == "system")
        #expect(GFTokenizer.Role.system.templateRole == "system")
        #expect(GFTokenizer.Role.user.templateRole == "user")
        #expect(GFTokenizer.Role.assistant.templateRole == "assistant")
        #expect(GFTokenizer.Role.tool.templateRole == "tool")
    }
}
