import Foundation
import Metal

/// What a prompt with images hands the runner for its prefill: each image's
/// placeholder span, the encoder's output rows for it, and the rotary sections
/// of the language model (`rope_parameters.mrope_section`).
///
/// unchecked-invariant: the embedding buffers are written once by the vision
/// encoder before the input is built and only read afterwards (by a blit in
/// the prefill command buffer); nothing mutates them while the input is alive.
public struct VisionPrefillInput: @unchecked Sendable {
    public struct Image {
        public let span: VisionImageSpan
        /// half `[span.tokenCount, hiddenSize]`, row-major.
        public let embeddings: MTLBuffer

        public init(span: VisionImageSpan, embeddings: MTLBuffer) {
            self.span = span
            self.embeddings = embeddings
        }
    }

    public let images: [Image]
    /// Rotary pairs that turn with the height and the width position
    /// (`mrope_section[1]`, `mrope_section[2]`), interleaved.
    public let sections: SIMD2<UInt32>
    /// How the images' positions are laid out.
    public let style: MRoPEPositions.Style

    public init(images: [Image], sections: SIMD2<UInt32>, style: MRoPEPositions.Style = .qwen) {
        self.images = images
        self.sections = sections
        self.style = style
    }
}
