import Testing
import Foundation
@testable import Stowaway

/// The descriptor's Qwen4 sections (sparse indexer, n-gram block) are optional:
/// every other family's snapshot and its saved metadata stay as they were.
@Suite("Inference-state snapshot descriptor")
struct InferenceStateSnapshotTests {
    @Test("A snapshot without the Qwen4 sections writes none of their keys")
    func otherFamiliesUnchanged() throws {
        let descriptor = InferenceStateSnapshotDescriptor(
            position: 10, kvSegmentLengths: [4, 4], gdnSegmentLengths: [2], payloadBytes: 10,
            indexerLayers: [], indexerSegmentLengths: [], pleSegmentLengths: [])
        let json = String(decoding: try JSONEncoder().encode(descriptor), as: UTF8.self)
        #expect(!json.contains("indexer"))
        #expect(!json.contains("ple"))
        #expect(try descriptor.validatedPayloadBytes() == 10)
    }

    @Test("Metadata saved before the Qwen4 sections still reads")
    func oldMetadataDecodes() throws {
        let json = #"{"version":1,"position":10,"kvSegmentLengths":[4,4],"gdnSegmentLengths":[2],"payloadBytes":10}"#
        let descriptor = try JSONDecoder().decode(InferenceStateSnapshotDescriptor.self,
                                                  from: Data(json.utf8))
        #expect(descriptor.indexerLayers == nil)
        #expect(descriptor.pleSegmentLengths == nil)
        #expect(try descriptor.validatedPayloadBytes() == 10)
    }

    @Test("The Qwen4 sections round-trip and count toward the payload")
    func qwen4SectionsCount() throws {
        let descriptor = InferenceStateSnapshotDescriptor(
            position: 10, kvSegmentLengths: [4, 4], gdnSegmentLengths: [2], payloadBytes: 36,
            indexerLayers: [3, 7], indexerSegmentLengths: [6, 2, 6, 2],
            pleSegmentLengths: [6, 4])
        #expect(try descriptor.validatedPayloadBytes() == 36)
        #expect(descriptor.allSegmentLengths == [4, 4, 2, 6, 2, 6, 2, 6, 4])
        let decoded = try JSONDecoder().decode(InferenceStateSnapshotDescriptor.self,
                                               from: try JSONEncoder().encode(descriptor))
        #expect(decoded == descriptor)
    }

    @Test("Indexer lengths that do not pair with its layers are refused")
    func indexerLayoutMismatch() throws {
        let descriptor = InferenceStateSnapshotDescriptor(
            position: 10, kvSegmentLengths: [4], gdnSegmentLengths: [], payloadBytes: 10,
            indexerLayers: [3, 7], indexerSegmentLengths: [6])
        #expect(throws: InferenceStateSnapshotError.invalidLayout) {
            try descriptor.validatedPayloadBytes()
        }
    }

    @Test("GDN state format defaults to omitted FP32 and auto-detects Q8_0 on decode")
    func gdnStateFormatBackwardCompatAndAutoDetect() throws {
        let fp32Implicit = InferenceStateSnapshotDescriptor(
            position: 10, kvSegmentLengths: [4, 4], gdnSegmentLengths: [128, 16],
            payloadBytes: 152, gdnStateFormat: "fp32")
        let fp32JSON = String(decoding: try JSONEncoder().encode(fp32Implicit), as: UTF8.self)
        #expect(!fp32JSON.contains("gdnStateFormat"))
        #expect(fp32Implicit.gdnStateFormat == nil)
        #expect(fp32Implicit.resolvedGDNSnapshotPrecision == .fp32)

        // Legacy FP32 JSON written before gdnStateFormat existed.
        let legacyJSON = #"{"version":1,"position":10,"kvSegmentLengths":[4,4],"gdnSegmentLengths":[128,16],"payloadBytes":152}"#
        let legacy = try JSONDecoder().decode(InferenceStateSnapshotDescriptor.self,
                                              from: Data(legacyJSON.utf8))
        #expect(legacy.gdnStateFormat == nil)
        #expect(legacy.resolvedGDNSnapshotPrecision == .fp32)
        #expect(try legacy.validatedPayloadBytes() == 152)

        // Q8_0 descriptor encodes its format so restore detects it without CLI matching.
        let q8 = InferenceStateSnapshotDescriptor(
            position: 10, kvSegmentLengths: [4, 4], gdnSegmentLengths: [34, 16],
            payloadBytes: 58, gdnStateFormat: GDNSnapshotPrecision.q8_0.label)
        let q8Data = try JSONEncoder().encode(q8)
        let q8JSON = String(decoding: q8Data, as: UTF8.self)
        #expect(q8JSON.contains(#""gdnStateFormat":"q8_0""#))
        let decodedQ8 = try JSONDecoder().decode(InferenceStateSnapshotDescriptor.self,
                                                 from: q8Data)
        #expect(decodedQ8 == q8)
        #expect(decodedQ8.resolvedGDNSnapshotPrecision == .q8_0)
        #expect(try decodedQ8.validatedPayloadBytes() == 58)

        // Unknown GDN format fails closed.
        let unknownJSON = #"{"version":1,"position":10,"kvSegmentLengths":[4,4],"gdnSegmentLengths":[34,16],"payloadBytes":58,"gdnStateFormat":"q4_0"}"#
        let unknown = try JSONDecoder().decode(InferenceStateSnapshotDescriptor.self,
                                               from: Data(unknownJSON.utf8))
        #expect(unknown.resolvedGDNSnapshotPrecision == nil)
        #expect(throws: InferenceStateSnapshotError.invalidLayout) {
            try unknown.validatedPayloadBytes()
        }
    }

    @Test("expert_warm metadata round-trips and remains backward-compatible with older snapshots")
    func expertWarmHintsBackwardCompat() throws {
        // Older snapshot without expert_warm decodes cleanly with nil.
        let legacyJSON = #"{"version":1,"position":10,"kvSegmentLengths":[4,4],"gdnSegmentLengths":[2],"payloadBytes":10}"#
        let legacy = try JSONDecoder().decode(InferenceStateSnapshotDescriptor.self,
                                              from: Data(legacyJSON.utf8))
        #expect(legacy.expertWarm == nil)
        #expect(try legacy.validatedPayloadBytes() == 10)

        // All-empty hints normalize to nil and omit the key.
        let empty = InferenceStateSnapshotDescriptor(
            position: 10, kvSegmentLengths: [4, 4], gdnSegmentLengths: [2],
            payloadBytes: 10, expertWarm: [[], []])
        let emptyJSON = String(decoding: try JSONEncoder().encode(empty), as: UTF8.self)
        #expect(!emptyJSON.contains("expert_warm"))
        #expect(empty.expertWarm == nil)

        // Populated hints serialize under "expert_warm" without affecting payloadBytes.
        let hinted = InferenceStateSnapshotDescriptor(
            position: 10, kvSegmentLengths: [4, 4], gdnSegmentLengths: [2],
            payloadBytes: 10, expertWarm: [[7, 2, 5], [], [3]])
        let data = try JSONEncoder().encode(hinted)
        let json = String(decoding: data, as: UTF8.self)
        #expect(json.contains(#""expert_warm""#))
        let decoded = try JSONDecoder().decode(InferenceStateSnapshotDescriptor.self, from: data)
        #expect(decoded == hinted)
        #expect(decoded.expertWarm == [[7, 2, 5], [], [3]])
        #expect(try decoded.validatedPayloadBytes() == 10)
    }
}
