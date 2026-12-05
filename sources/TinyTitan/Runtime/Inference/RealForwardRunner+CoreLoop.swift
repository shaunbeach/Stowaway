import Foundation
import Metal

/// The core loop's place in the layer schedule (see `CoreLoopAdapter`).
///
/// A visit's prologue runs before the layer reads the residual:
/// - entering the core on pass 0, the residual is saved as the anchor;
/// - entering it on a later pass, the residual (the previous pass's core
///   exit) is saved as the previous exit and replaced by the entry;
/// - at a mixer layer on a later pass, the mixer rewrites the residual.
/// The coda then reads the last pass's exit as it stands.
extension RealForwardRunner {
    /// The state layer layer `L` reads and writes on the current pass: its
    /// own index outside a loop, on pass 0, and outside the core.
    func stateLayer(_ L: Int) -> Int { cfg.loopStateLayer(L, pass: coreLoopPass) }

    func coreLoopPrologueNeeded(_ visit: LayerVisit) -> Bool {
        guard let loop = cfg.coreLoop, let kernels = coreLoopKernels else { return false }
        if visit.layer == loop.start { return true }
        return visit.pass > 0 && kernels.hasMixer(layer: visit.layer)
    }

    /// Encodes the visit's prologue over `rows` residual rows of `hidden`.
    func encodeCoreLoopPrologue(commandBuffer: MTLCommandBuffer, visit: LayerVisit,
                                hidden: MTLBuffer, anchor: MTLBuffer,
                                previousExit: MTLBuffer, rows: Int) throws {
        guard let loop = cfg.coreLoop, let kernels = coreLoopKernels else { return }
        if visit.layer == loop.start {
            if visit.pass == 0 {
                try kernels.encodeCopy(commandBuffer: commandBuffer, from: hidden,
                                       to: anchor, rows: rows)
            } else {
                try kernels.encodeCopy(commandBuffer: commandBuffer, from: hidden,
                                       to: previousExit, rows: rows)
                try kernels.encodeEntry(commandBuffer: commandBuffer, anchor: anchor,
                                        previousExit: previousExit, out: hidden,
                                        pass: visit.pass, rows: rows)
            }
        } else if visit.pass > 0, kernels.hasMixer(layer: visit.layer) {
            try kernels.encodeMixer(commandBuffer: commandBuffer, x: hidden,
                                    previousExit: previousExit, layer: visit.layer,
                                    pass: visit.pass, rows: rows)
        }
    }

    /// Decode: the prologue gets its own command buffer, committed before
    /// anything of the layer's. It must not ride the layer's first buffer: a
    /// sparse-attention layer (all four mixer layers are) may run its entry
    /// on a buffer of its own, committed ahead of that one. The previous
    /// layer's routed command was committed in its own iteration, so queue
    /// order puts this after it.
    func runCoreLoopPrologueDecode(visit: LayerVisit, position: Int) throws {
        guard coreLoopPrologueNeeded(visit), let kernels = coreLoopKernels else { return }
        let dumping = activationDumpActive(position: position)
        let tag = "loop_p\(visit.pass)_L\(visit.layer)"
        if dumping {
            // The top of the visit drained the previous layer's routed
            // command before its own dump, so the residual is settled.
            dumpActivation(tag + "_in", hidden, count: residualWidth, position: position)
        }
        guard let commandBuffer = ctx.queue.makeCommandBuffer() else {
            throw ModelError.residentBufferWrapFailed
        }
        try encodeCoreLoopPrologue(commandBuffer: commandBuffer, visit: visit, hidden: hidden,
                                   anchor: kernels.decodeAnchor,
                                   previousExit: kernels.decodePreviousExit, rows: 1)
        commandBuffer.commit()
        guard dumping else {
            // Its error state is checked with the layer's staged pieces.
            splitTimedBuffers.append((role: "loop.prologue", cb: commandBuffer))
            return
        }
        try waitForCompletion(commandBuffer)
        let width = residualWidth
        dumpActivation(tag + "_out", hidden, count: width, position: position)
        dumpActivation(tag + "_anchor", kernels.decodeAnchor, count: width, position: position)
        dumpActivation(tag + "_previous_exit", kernels.decodePreviousExit,
                       count: width, position: position)
    }

    /// Prefill: encoded into the chunk's command buffer, ahead of the layer.
    func encodeCoreLoopProloguePrefill(commandBuffer: MTLCommandBuffer, visit: LayerVisit,
                                       hidden: MTLBuffer, rows: Int) throws {
        guard coreLoopPrologueNeeded(visit), let kernels = coreLoopKernels else { return }
        let buffers = try kernels.prefillRows(rows)
        try encodeCoreLoopPrologue(commandBuffer: commandBuffer, visit: visit, hidden: hidden,
                                   anchor: buffers.anchor, previousExit: buffers.previousExit,
                                   rows: rows)
    }
}
