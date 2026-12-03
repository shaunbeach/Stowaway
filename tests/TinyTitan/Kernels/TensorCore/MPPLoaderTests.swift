import Foundation
import Metal
import Testing
@testable import TinyTitan

private let mppAvailable: Bool = {
    guard let context = try? MetalContext() else { return false }
    return MPPPrefillInt4QMM(context: context).isAvailable
}()

/// The `rows` weight loader must stage exactly the values the reference
/// loader stages, so the two kernels agree bit for bit on every shape the
/// prefill path can hand them. The benchmark (opt-in) times them on the
/// production projection shapes.
@Suite("MPP prefill weight loaders", .serialized)
struct MPPLoaderTests {
    struct Operands {
        let weights: MTLBuffer, scales: MTLBuffer, biases: MTLBuffer, x: MTLBuffer
        let weightOffset: Int
    }

    /// Deterministic pseudo-random operands in the ranges real installs use:
    /// any packed byte, bf16 scales around 0.002-0.02 with biases near
    /// -8 x scale, and activations within +-4.
    static func operands(device: MTLDevice, m: Int, n: Int, k: Int, bits: Int,
                         weightOffset: Int, seed: UInt64) throws -> Operands {
        var state = seed &* 0x9E37_79B9_7F4A_7C15 | 1
        func next() -> UInt64 {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17
            return state
        }
        func unit() -> Float { Float(next() >> 40) / Float(1 << 24) }
        let packedBytes = n * k * bits / 8
        let groups = n * (k / Quantization.groupSize)
        let weights = try #require(device.makeBuffer(length: weightOffset + packedBytes,
                                                     options: .storageModeShared))
        let w = weights.contents().advanced(by: weightOffset)
            .bindMemory(to: UInt8.self, capacity: packedBytes)
        for i in 0..<packedBytes { w[i] = UInt8(truncatingIfNeeded: next()) }
        let scales = try #require(device.makeBuffer(length: groups * 2, options: .storageModeShared))
        let biases = try #require(device.makeBuffer(length: groups * 2, options: .storageModeShared))
        let s = scales.contents().bindMemory(to: UInt16.self, capacity: groups)
        let b = biases.contents().bindMemory(to: UInt16.self, capacity: groups)
        for i in 0..<groups {
            let scale = 0.002 + unit() * 0.018
            s[i] = Quantization.bf16Bits(scale)
            b[i] = Quantization.bf16Bits(-8 * scale + (unit() - 0.5) * scale)
        }
        let x = try #require(device.makeBuffer(length: m * k * 2, options: .storageModeShared))
        let xp = x.contents().bindMemory(to: Float16.self, capacity: m * k)
        for i in 0..<(m * k) { xp[i] = Float16((unit() - 0.5) * 8) }
        return Operands(weights: weights, scales: scales, biases: biases, x: x,
                        weightOffset: weightOffset)
    }

    static func run(_ kernel: MPPPrefillInt4QMM, _ operands: Operands, context: MetalContext,
                    y: MTLBuffer, m: Int, n: Int, k: Int) throws -> Double {
        let commandBuffer = try #require(context.queue.makeCommandBuffer())
        let path = try kernel.encode(commandBuffer: commandBuffer,
                                     weights: operands.weights, weightsOffset: operands.weightOffset,
                                     scales: operands.scales, biases: operands.biases,
                                     x: operands.x, y: y, m: m, n: n, k: k, required: true)
        #expect(path == .affineThreadgroupF16)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }
        return commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
    }

    @Test("Production runs the rows loader unless the kill switch asks otherwise")
    func productionLoaderSelection() throws {
        #expect(MPPPrefillInt4QMM.Loader.resolved(environment: [:]) == .rows)
        #expect(MPPPrefillInt4QMM.Loader.resolved(
            environment: ["TINYTITAN_MPP_LOADER": "reference"]) == .reference)
        #expect(MPPPrefillInt4QMM.Loader.resolved(
            environment: ["TINYTITAN_MPP_LOADER": "rows"]) == .rows)
        if mppAvailable {
            let context = try MetalContext()
            #expect(MPPPrefillInt4QMM(context: context, loader: .rows).loader == .rows)
        }
    }

    @Test(.enabled(if: mppAvailable, "Requires runtime MPP TensorOps support"),
          arguments: [4, 8])
    func candidateLoadersAreBitIdentical(bits: Int) throws {
        let context = try MetalContext()
        let reference = MPPPrefillInt4QMM(context: context, weightBits: bits, loader: .reference)
        let candidates = MPPPrefillInt4QMM.Loader.allCases.filter { $0 != .reference }
            .map { ($0, MPPPrefillInt4QMM(context: context, weightBits: bits, loader: $0)) }
        for (_, candidate) in candidates { #expect(candidate.isAvailable) }
        // (m, n, k, weight offset): whole tiles, partial M and N tiles, one
        // token, K of one group, and the 1- and 2-byte offsets sub-tensors
        // inside model_weights.bin can start at.
        let shapes: [(Int, Int, Int, Int)] = [
            (64, 64, 128, 0), (65, 40, 192, 0), (1, 32, 64, 0), (130, 96, 512, 2),
            (100, 33, 256, 1), (256, 512, 2048, 2), (37, 2048, 512, 0),
        ]
        for (index, (m, n, k, offset)) in shapes.enumerated() {
            let operands = try Self.operands(device: context.device, m: m, n: n, k: k, bits: bits,
                                             weightOffset: offset, seed: UInt64(index + 1))
            let expected = try #require(context.device.makeBuffer(length: m * n * 2,
                                                                  options: .storageModeShared))
            _ = try Self.run(reference, operands, context: context, y: expected, m: m, n: n, k: k)
            let e = expected.contents().bindMemory(to: UInt16.self, capacity: m * n)
            for (loader, candidate) in candidates {
                let actual = try #require(context.device.makeBuffer(length: m * n * 2,
                                                                    options: .storageModeShared))
                _ = try Self.run(candidate, operands, context: context, y: actual, m: m, n: n, k: k)
                let a = actual.contents().bindMemory(to: UInt16.self, capacity: m * n)
                var mismatches = 0
                for i in 0..<(m * n) where e[i] != a[i] { mismatches += 1 }
                #expect(mismatches == 0,
                        "\(loader) \(bits)-bit m=\(m) n=\(n) k=\(k) offset=\(offset): \(mismatches) differ")
            }
        }
    }

    /// TINYTITAN_FLASH_BENCH=1. Interleaves the loaders (reference, rows,
    /// reference, ...) on each production shape and reports the best GPU time
    /// of each, so a clock change mid-run hits both arms alike.
    @Test(.enabled(if: mppAvailable, "Requires runtime MPP TensorOps support"))
    func loaderBenchmark() throws {
        guard ProcessInfo.processInfo.environment["TINYTITAN_FLASH_BENCH"] == "1" else { return }
        let context = try MetalContext()
        let env = ProcessInfo.processInfo.environment
        let m = env["MPP_BENCH_M"].flatMap(Int.init) ?? 4096
        let rounds = env["MPP_BENCH_ROUNDS"].flatMap(Int.init) ?? 5
        let bitsList = (env["MPP_BENCH_BITS"] ?? "4,8").split(separator: ",").compactMap { Int($0) }
        // (label, n, k): Qwen 3.6 GDN in_proj_qkv / z / out_proj, full
        // attention q+gate / kv / o, shared expert gate|up / down.
        let shapes: [(String, Int, Int)] = [
            ("gdn qkv", 8192, 2048), ("gdn z", 4096, 2048), ("gdn out", 2048, 4096),
            ("attn q+gate", 8192, 2048), ("attn kv", 512, 2048), ("attn o", 2048, 4096),
            ("shared gate", 512, 2048), ("shared down", 2048, 512),
        ]
        for bits in bitsList {
            let kernels = MPPPrefillInt4QMM.Loader.allCases
                .map { ($0, MPPPrefillInt4QMM(context: context, weightBits: bits, loader: $0)) }
            var totals = [Double](repeating: 0, count: kernels.count)
            for (label, n, k) in shapes {
                let operands = try Self.operands(device: context.device, m: m, n: n, k: k,
                                                 bits: bits, weightOffset: 2, seed: 7)
                let y = try #require(context.device.makeBuffer(length: m * n * 2,
                                                               options: .storageModeShared))
                for (_, kernel) in kernels {
                    _ = try Self.run(kernel, operands, context: context, y: y, m: m, n: n, k: k)
                }
                var best = [Double](repeating: .infinity, count: kernels.count)
                for _ in 0..<rounds {
                    for (index, (_, kernel)) in kernels.enumerated() {
                        best[index] = min(best[index], try Self.run(kernel, operands, context: context,
                                                                    y: y, m: m, n: n, k: k))
                    }
                }
                var line = String(format: "MPPBENCH %d-bit m=%d %-12@ n=%5d k=%5d ",
                                  bits, m, label as NSString, n, k)
                for (index, (loader, _)) in kernels.enumerated() {
                    totals[index] += best[index]
                    line += String(format: " %@ %.2f ms (x%.2f)", loader.rawValue.replacingOccurrences(
                        of: "mpp_prefill_affine_threadgroup_f16", with: "ref") as NSString,
                        best[index] * 1000, best[0] / best[index])
                }
                print(line)
            }
            var line = String(format: "MPPBENCH %d-bit m=%d total", bits, m)
            for (index, (loader, _)) in kernels.enumerated() {
                line += String(format: " %@ %.2f ms (x%.3f)", loader.rawValue.replacingOccurrences(
                    of: "mpp_prefill_affine_threadgroup_f16", with: "ref") as NSString,
                    totals[index] * 1000, totals[0] / totals[index])
            }
            print(line)
        }
    }
}
