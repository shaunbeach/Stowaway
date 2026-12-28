import Foundation

/// An explicit expert-cache slot count for every layer, from
/// `TINYTITAN_LAYER_SLOTS`: one number a layer, comma-separated.
///
/// Off unless set. Replaces the profile's `ExpertSlotLayout` and only moves
/// slots between layers: total slot bytes may not exceed what the base count
/// would take (checked in bytes because mixed-quant GGUF models pack layers at
/// different expert strides). Anything malformed or over budget throws.
struct ExpertLayerSlots: Sendable, Equatable {
    static let environmentKey = "TINYTITAN_LAYER_SLOTS"

    let counts: [Int]

    init(parsing text: String) throws {
        counts = try text.split(separator: ",", omittingEmptySubsequences: false).map {
            guard let value = Int($0.trimmingCharacters(in: .whitespaces)) else {
                throw Self.failure("'\($0)' is not a slot count")
            }
            return value
        }
    }

    static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> ExpertLayerSlots? {
        guard let raw = environment[environmentKey], !raw.isEmpty else { return nil }
        return try ExpertLayerSlots(parsing: raw)
    }

    /// The counts, checked against the install and the base count's memory.
    /// `slotBytes` is one page-aligned slot's size in each layer.
    func resolved(base: Int, slotBytes: [Int], minimum: Int, maximum: Int,
                  elasticSlots: Bool) throws -> [Int] {
        guard counts.count == slotBytes.count else {
            throw Self.failure("\(counts.count) counts for a \(slotBytes.count)-layer model")
        }
        guard !elasticSlots else {
            throw Self.failure("cannot be combined with TINYTITAN_ELASTIC_SLOTS=1")
        }
        let step = ExpertSlotLayout.granularity
        for (layer, count) in counts.enumerated() {
            if slotBytes[layer] == 0 {
                guard count == 0 else {
                    throw Self.failure("layer \(layer) is dense (0 bytes/slot) and must have 0 slots, got \(count)")
                }
                continue
            }
            guard count % step == 0 && count >= minimum && count <= maximum else {
                throw Self.failure("layer \(layer) has \(count) slots; "
                    + "allowed: multiples of \(step) from \(minimum) to \(maximum)")
            }
        }
        let wanted = zip(counts, slotBytes).reduce(0) { $0 + $1.0 * $1.1 }
        let budget = base * slotBytes.reduce(0, +)
        guard wanted <= budget else {
            throw Self.failure("\(wanted) bytes of slots, over the \(budget) that "
                + "\(base) a layer would take")
        }
        return counts
    }

    private static func failure(_ why: String) -> RuntimeConfigurationError {
        .invalidExpertLayerSlots(why)
    }
}
