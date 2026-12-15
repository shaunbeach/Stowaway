import Foundation
import Testing
import TinyTitan
@testable import TinyTitanServerCore

/// The stored-response store behind `previous_response_id`, `GET` and `DELETE`.
/// It is bounded and in memory, and the doc comment states the eviction rule:
/// "the oldest entry goes when the cap is reached".
@Suite struct ResponseStoreTests {
    private func entry(_ text: String) -> ResponseStore.Entry {
        ResponseStore.Entry(responseJSON: Data(text.utf8),
                            inputItems: [], outputItems: [], created: Date())
    }

    @Test func theCapDropsTheOldestEntry() {
        let store = ResponseStore(capacity: 2)
        store.put(id: "a", entry: entry("a"))
        store.put(id: "b", entry: entry("b"))
        store.put(id: "c", entry: entry("c"))

        #expect(store.get("a") == nil)
        #expect(store.get("b") != nil)
        #expect(store.get("c") != nil)
        #expect(store.count == 2)
    }

    /// A re-put is a write: the response just stored is the newest, so it must
    /// not be the one the cap reaches first. Keeping its original position made
    /// the store evict what the caller had just written and keep the entry it
    /// replaced.
    @Test func aRePutRefreshesTheEvictionOrder() {
        let store = ResponseStore(capacity: 2)
        store.put(id: "a", entry: entry("a1"))
        store.put(id: "b", entry: entry("b1"))
        store.put(id: "a", entry: entry("a2"))
        store.put(id: "c", entry: entry("c"))

        #expect(store.get("a")?.responseJSON == Data("a2".utf8),
                "the re-put did not replace the entry")
        #expect(store.get("c") != nil)
        #expect(store.get("b") == nil,
                "the cap dropped the re-stored entry instead of the oldest one")
        #expect(store.count == 2)
    }

    private func image(_ bytes: Int) -> ResponseStore.Entry {
        let url = JSONValue.string(String(repeating: "A", count: bytes))
        let part = JSONValue.object(["type": .string("input_image"), "image_url": url])
        return ResponseStore.Entry(
            responseJSON: Data(), inputItems: [.init(type: "message", role: "user", content: .array([part]))],
            outputItems: [], created: Date())
    }

    @Test func theOldestGoWhenTheStoreHoldsTooMuch() {
        let store = ResponseStore(maximumBytes: 10_000)
        for id in ["a", "b", "c"] { store.put(id: id, entry: image(4_000)) }
        #expect(store.get("a") == nil)
        #expect(store.get("b") != nil && store.get("c") != nil)
        #expect(store.storedBytes > 8_000 && store.storedBytes <= 10_000)
    }

    /// The next turn names the newest response, so it is kept whatever it holds.
    @Test func theNewestStaysEvenWhenItIsTooLargeAlone() {
        let store = ResponseStore(maximumBytes: 10_000)
        store.put(id: "a", entry: image(100))
        store.put(id: "b", entry: image(50_000))
        #expect(store.count == 1 && store.get("b") != nil)
        store.put(id: "c", entry: image(100))
        #expect(store.count == 1 && store.get("c") != nil)
        #expect(store.storedBytes < 1_000)
    }

    @Test func replacingAndDeletingGiveTheirMemoryBack() {
        let store = ResponseStore(maximumBytes: 10_000)
        store.put(id: "a", entry: image(5_000))
        store.put(id: "a", entry: image(100))
        #expect(store.storedBytes < 1_000)
        store.delete("a")
        #expect(store.storedBytes == 0 && store.count == 0)
    }

    @Test func deleteRemovesTheEntryAndItsOrderSlot() {
        let store = ResponseStore(capacity: 3)
        store.put(id: "a", entry: entry("a"))
        store.put(id: "b", entry: entry("b"))
        #expect(store.delete("a"))
        #expect(!store.delete("a"))
        store.put(id: "c", entry: entry("c"))
        store.put(id: "d", entry: entry("d"))
        // Capacity 3 with a removed: b, c, d all fit.
        #expect(store.count == 3)
        #expect(store.get("b") != nil)
    }
}
