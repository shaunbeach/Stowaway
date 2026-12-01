import Foundation
import Metal
import TinyTitan

/// Agreement with llama.cpp on the same weights, token by token. The golden
/// check compares Stowaway with an older Stowaway, so a mistake the engine has
/// always made never shows there; this compares it with another engine.
/// `tools/llama_parity.py` drives it:
///
///   TinyTitanBench parity-tokens <model> <prompts.json> <out.json>
///     renders each prompt's messages through the install's own chat template
///     (thinking off) and writes the token ids, which llama-server then gets
///     verbatim, so both engines see exactly the same tokens.
///   TinyTitanBench parity-score <model> <reference.json> <out.json>
///     teacher-forces each case's prompt and llama.cpp's greedy continuation,
///     and writes, at every continuation position, Stowaway's own top 10 and
///     its log-probability for each of llama.cpp's top-10 ids. The family's
///     final logit softcap is applied first, as llama.cpp's graph does.
enum ParityCompare {
    static func runCommand(_ arguments: [String]) throws -> Bool {
        guard arguments.count > 1, ["parity-tokens", "parity-score"].contains(arguments[1]) else {
            return false
        }
        let rest = Array(arguments.dropFirst(2))
        guard rest.count == 3 else { throw ParityError.usage }
        if arguments[1] == "parity-tokens" {
            try KVCompare.runBlocking { try await tokens(model: rest[0], prompts: rest[1], out: rest[2]) }
        } else {
            try KVCompare.runBlocking { try await score(model: rest[0], reference: rest[1], out: rest[2]) }
        }
        return true
    }

    struct Prompt: Decodable {
        struct Message: Decodable { let role: String; let content: String }
        let id: String
        let messages: [Message]
    }

    struct Tokens: Codable {
        let id: String
        let tokens: [Int32]
    }

    struct Case: Decodable {
        let id: String
        let prompt: [Int32]
        let continuation: [Int32]
        /// llama.cpp's top ids at each continuation position (may be empty).
        let referenceTop: [[Int32]]

        enum CodingKeys: String, CodingKey {
            case id, prompt, continuation
            case referenceTop = "reference_top"
        }
    }

    struct Scored: Encodable {
        let id: String
        /// Per position: Stowaway's top 10 as [id, logprob] pairs.
        let top: [[[Double]]]
        /// Per position: Stowaway's logprob for each of llama.cpp's top ids.
        let referenceLogprobs: [[Double]]

        enum CodingKeys: String, CodingKey {
            case id, top
            case referenceLogprobs = "reference_logprobs"
        }
    }

    static func tokens(model: String, prompts: String, out: String) async throws {
        let modelURL = URL(fileURLWithPath: model)
        let tokenizer = try await GFTokenizer.load(forModelDirectory: modelURL, thinkingMode: .off)
        let cases = try JSONDecoder().decode([Prompt].self, from: Data(contentsOf: URL(fileURLWithPath: prompts)))
        let rendered = try cases.map { prompt -> Tokens in
            let messages = try prompt.messages.map { message -> GFTokenizer.Message in
                guard let role = GFTokenizer.Role(rawValue: message.role) else { throw ParityError.role(message.role) }
                return GFTokenizer.Message(role: role, content: message.content)
            }
            return Tokens(id: prompt.id, tokens: try tokenizer.encodeChat(messages))
        }
        try JSONEncoder().encode(rendered).write(to: URL(fileURLWithPath: out))
        print("parity-tokens \(rendered.count) prompts, \(rendered.map(\.tokens.count).reduce(0, +)) tokens -> \(out)")
    }

    static func score(model: String, reference: String, out: String) async throws {
        let modelURL = URL(fileURLWithPath: model)
        let cases = try JSONDecoder().decode([Case].self, from: Data(contentsOf: URL(fileURLWithPath: reference)))
        let longest = cases.map { $0.prompt.count + $0.continuation.count }.max() ?? 0
        let identity = try ManifestReader.peekIdentity(directoryURL: modelURL)
        let softcap = Float(try ArchConfig.resolved(forFamily: identity.family, directoryURL: modelURL)
            .finalLogitSoftcap)
        let (runner, vocab, logitRows, prefillConfig) = try KVCompare.loadRunner(
            modelURL: modelURL, maxContext: longest + 8, precision: .fp16)
        let logits = try KVCompare.makeLogits(rows: logitRows)
        let started = Date()
        var results: [Scored] = []
        for item in cases where !item.continuation.isEmpty && !item.prompt.isEmpty {
            await runner.resetSequence(slot: 0)
            let prefill = try await runner.prefillChunked(
                tokens: item.prompt[...], startPosition: 0, outputMode: .logits,
                config: prefillConfig, into: logits) { _ in }
            guard prefill.seed == .logitsWritten else { throw ParityError.noLogits }
            var top: [[[Double]]] = []
            var referenceLogprobs: [[Double]] = []
            for index in 0..<item.continuation.count {
                if index > 0 {
                    try await runner.produce(token: item.continuation[index - 1],
                                             position: item.prompt.count + index - 1, into: logits)
                }
                let row = logProbabilities(logits, vocab: vocab, softcap: softcap)
                let best = row.indices.sorted { row[$0] > row[$1] }.prefix(10)
                top.append(best.map { [Double($0), Double(row[$0])] })
                let ids = index < item.referenceTop.count ? item.referenceTop[index] : []
                referenceLogprobs.append(ids.map { Int($0) < vocab ? Double(row[Int($0)]) : -.infinity })
            }
            results.append(Scored(id: item.id, top: top, referenceLogprobs: referenceLogprobs))
        }
        try JSONEncoder().encode(results).write(to: URL(fileURLWithPath: out))
        print(String(format: "parity-score %d cases in %.1fs -> %@", results.count,
                     Date().timeIntervalSince(started), out))
    }

    /// Log-softmax of the head's raw logits after the final softcap.
    private static func logProbabilities(_ logits: MTLBuffer, vocab: Int, softcap: Float) -> [Float] {
        let half = logits.contents().bindMemory(to: Float16.self, capacity: vocab)
        var row = [Float](repeating: 0, count: vocab)
        var maxValue = -Float.infinity
        for i in 0..<vocab {
            var value = Float(half[i])
            if softcap > 0 { value = softcap * tanhf(value / softcap) }
            row[i] = value
            maxValue = max(maxValue, value)
        }
        var sum = 0.0
        for value in row { sum += Double(exp(value - maxValue)) }
        let logSum = Float(log(sum)) + maxValue
        for i in 0..<vocab { row[i] -= logSum }
        return row
    }

    private enum ParityError: Error, CustomStringConvertible {
        case usage, noLogits
        case role(String)
        var description: String {
            switch self {
            case .usage:
                return "usage: parity-tokens <model> <prompts.json> <out.json> | "
                    + "parity-score <model> <reference.json> <out.json>"
            case .noLogits: return "prefill did not write logits"
            case .role(let role): return "unsupported role \(role)"
            }
        }
    }
}
