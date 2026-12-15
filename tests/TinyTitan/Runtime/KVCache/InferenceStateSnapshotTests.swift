import Testing
import Foundation
@testable import TinyTitan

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
}
