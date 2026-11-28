import NIOHTTP1
import Testing

@testable import TinyTitanServerCore

/// Only loopback hosts are served (upstream AUD-0019, Host half).
@Suite struct LoopbackHostPolicyTests {
    private func head(_ hosts: [String], version: HTTPVersion = .http1_1) -> HTTPRequestHead {
        var headers = HTTPHeaders()
        for host in hosts { headers.add(name: "host", value: host) }
        return HTTPRequestHead(version: version, method: .POST, uri: "/v1/chat/completions",
                               headers: headers)
    }

    @Test func loopbackHostsAreServed() {
        for host in ["127.0.0.1", "127.0.0.1:8081", "localhost", "LOCALHOST:8082",
                     "[::1]", "[::1]:8081"] {
            #expect(LoopbackHostPolicy.refusal(for: head([host])) == nil, "\(host)")
        }
    }

    /// A DNS-rebinding page carries its own name.
    @Test func otherHostsAreRefused() {
        for host in ["evil.example", "evil.example:8081", "192.168.1.5:8081", "127.0.0.2"] {
            #expect(LoopbackHostPolicy.refusal(for: head([host]))?.code == "untrusted_host",
                    "\(host)")
        }
    }

    @Test func malformedMissingAndDuplicateHostsAreRefused() {
        #expect(LoopbackHostPolicy.refusal(for: head([]))?.code == "missing_host")
        #expect(LoopbackHostPolicy.refusal(for: head([], version: .http1_0)) == nil)
        #expect(LoopbackHostPolicy.refusal(for: head(["localhost", "localhost"]))?.code
                == "duplicate_host")
        for bad in ["localhost:0", "localhost:99999", "localhost:", "::1", "[::1", ""] {
            #expect(LoopbackHostPolicy.refusal(for: head([bad]))?.code == "invalid_host",
                    "\(bad)")
        }
    }
}
