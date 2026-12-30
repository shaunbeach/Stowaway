import Foundation
import NIOHTTP1

/// The `Host` half of upstream TinyTitan's loopback trust boundary (AUD-0019),
/// ported on its own.
///
/// The server binds `127.0.0.1` with no authentication. Other processes on the
/// Mac can reach it and are trusted, as before. A web page is not: DNS
/// rebinding points the page's own hostname at `127.0.0.1`, the browser then
/// treats this server as same-origin, and a JSON `fetch` needs no preflight --
/// but the `Host` header still carries the page's name, so refusing any host
/// that is not loopback closes that path. Cross-site pages that are *not*
/// rebinding are already kept out by the JSON content-type gate (which the one
/// POST route that takes no body applies to browsers, `routeUnload`) and the
/// absence of CORS, so upstream's Origin/Referer checks are not taken: they would add
/// little here and could refuse an app-based client that sends an Origin.
enum LoopbackHostPolicy {
    private static let loopbackHosts: Set<String> = [
        "127.0.0.1", "localhost", "::1", "0:0:0:0:0:0:0:1",
    ]

    /// Why the request is refused, or nil to serve it. HTTP/1.0 may omit
    /// `Host`; HTTP/1.1 must send exactly one.
    static func refusal(for head: HTTPRequestHead)
        -> (status: HTTPResponseStatus, code: String, message: String)? {
        let hosts = head.headers["host"]
        if hosts.isEmpty {
            guard head.version == .http1_1 else { return nil }
            return (.badRequest, "missing_host", "missing Host header")
        }
        guard hosts.count == 1 else {
            return (.badRequest, "duplicate_host", "more than one Host header is ambiguous")
        }
        guard let host = hostName(fromAuthority: hosts[0]) else {
            return (.badRequest, "invalid_host", "invalid Host header")
        }
        guard loopbackHosts.contains(host) else {
            return (.forbidden, "untrusted_host", "Host must name the loopback interface")
        }
        return nil
    }

    /// The host from an RFC 7230 authority, `host[:port]` or `[IPv6][:port]`;
    /// nil for a malformed one, an unbracketed IPv6 address or a bad port.
    static func hostName(fromAuthority raw: String) -> String? {
        let authority = raw.trimmingCharacters(in: .whitespaces)
        guard !authority.isEmpty else { return nil }
        if authority.hasPrefix("[") {
            guard let close = authority.firstIndex(of: "]") else { return nil }
            let host = String(authority[authority.index(after: authority.startIndex)..<close])
            let rest = authority[authority.index(after: close)...]
            if !rest.isEmpty {
                guard rest.hasPrefix(":"), validPort(rest.dropFirst()) else { return nil }
            }
            return host.lowercased()
        }
        guard let colon = authority.lastIndex(of: ":") else { return authority.lowercased() }
        guard !authority[..<colon].contains(":") else { return nil }
        guard validPort(authority[authority.index(after: colon)...]) else { return nil }
        return String(authority[..<colon]).lowercased()
    }

    private static func validPort(_ digits: Substring) -> Bool {
        guard !digits.isEmpty, digits.utf8.allSatisfy({ $0 >= 48 && $0 <= 57 }),
              let port = Int(digits) else { return false }
        return (1...65_535).contains(port)
    }
}
