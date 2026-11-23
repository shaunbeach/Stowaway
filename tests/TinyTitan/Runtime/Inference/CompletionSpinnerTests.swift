import Testing
import Foundation
import Metal
import QuartzCore
@testable import TinyTitan

/// `CompletionSpinner` returns only after the buffer has executed through its
/// signal, and what the GPU wrote is visible to the CPU at that point with no
/// blocking wait in between -- the property the decode loop's router readback
/// relies on. Repeated waits on one key exercise the learned sleep.
@Suite struct CompletionSpinnerTests {
    @Test func resultsAreVisibleWhenTheWaitReturns() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let source = """
        kernel void bump(device uint *p [[buffer(0)]], constant uint &v [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
            // Enough work per thread that the buffer runs for a while.
            uint x = v;
            for (uint k = 0; k < 2000; ++k) { x = x * 1664525u + 1013904223u; }
            p[i] = v + (x & 0u);
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        let pso = try device.makeComputePipelineState(
            function: try #require(library.makeFunction(name: "bump")))
        let count = 1 << 16
        let out = try #require(device.makeBuffer(length: count * 4, options: .storageModeShared))
        let spinner = try #require(CompletionSpinner(device: device, keys: 2))
        for round in 1...40 {
            var value = UInt32(round)
            let cb = try #require(queue.makeCommandBuffer())
            let encoder = try #require(cb.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pso)
            encoder.setBuffer(out, offset: 0, index: 0)
            encoder.setBytes(&value, length: 4, index: 1)
            encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.endEncoding()
            let ticket = spinner.arm(cb)
            cb.commit()
            try spinner.wait(for: ticket, of: cb, key: round % 2, committedAt: CACurrentMediaTime())
            let p = out.contents().bindMemory(to: UInt32.self, capacity: count)
            #expect(p[0] == value && p[count - 1] == value, "round \(round)")
            cb.waitUntilCompleted()
            #expect(cb.status == .completed)
        }
    }
}
