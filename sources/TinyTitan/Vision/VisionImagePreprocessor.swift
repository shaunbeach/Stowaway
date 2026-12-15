import CoreGraphics
import Foundation
import ImageIO

/// An image ready for the vision tower: its patches in the order the tower and
/// its 2x2 merge expect, with each patch's grid coordinate.
public struct PreprocessedImage: Sendable, Equatable {
    /// Patch grid, in patches (both even).
    public let gridHeight: Int
    public let gridWidth: Int
    /// Normalized pixels, `[patchCount, 3 * patch * patch]`, channel-major
    /// inside a patch, patches in merge order: every run of four is one 2x2
    /// block, blocks row-major.
    public let patches: [Float16]
    /// (row, column) of each patch on the grid, in the same order.
    public let coordinates: [SIMD2<Int32>]

    public var patchCount: Int { gridHeight * gridWidth }
}

/// Decode, resize and patchify an image the way Qwen's image processor does
/// (`Qwen2VLImageProcessor`, which Qwen3-VL and Qwen 3.5 reuse): sides rounded
/// to a multiple of patch x merge, the area held between a minimum and a
/// maximum, pixels scaled to [0, 1] and normalized per channel.
///
/// The resampler is Core Graphics' high-quality one rather than PIL's bicubic,
/// so pixels differ from the reference by resampling noise; the grid, the patch
/// order and the normalization are exact.
public enum VisionImagePreprocessor {
    public enum PreprocessError: Error, Equatable, CustomStringConvertible {
        case undecodable
        case aspectRatio(Double)
        case tooSmall(width: Int, height: Int)
        case tooLarge(width: Int, height: Int)
        case context

        public var description: String {
            switch self {
            case .undecodable: "the image could not be decoded (PNG, JPEG, GIF, WebP, HEIC and TIFF are supported)"
            case .aspectRatio(let r): "the image's aspect ratio \(String(format: "%.0f", r)):1 exceeds 200:1"
            case .tooSmall(let w, let h): "the image is \(w)x\(h); both sides must be at least 1 pixel"
            case .tooLarge(let w, let h):
                "the image is \(w)x\(h); at most \(maximumPixels / 1_000_000) megapixels are supported, so resize it"
            case .context: "could not allocate an image buffer"
            }
        }
    }

    /// Pixel bounds on the resized image. Qwen's processor defaults to
    /// 65,536 at the low end; the high end is the server's choice, because it
    /// sets both the prompt length and the encoder's cost.
    public struct Limits: Sendable, Equatable {
        public let minPixels: Int
        public let maxPixels: Int

        public init(minPixels: Int, maxPixels: Int) {
            self.minPixels = minPixels
            self.maxPixels = max(minPixels, maxPixels)
        }

        /// Limits that allow between `minTokens` and `maxTokens` language-model
        /// tokens per image.
        public init(config: VisionTowerConfig, minTokens: Int = 64, maxTokens: Int) {
            let perToken = config.sideFactor * config.sideFactor
            self.init(minPixels: minTokens * perToken, maxPixels: maxTokens * perToken)
        }
    }

    /// Qwen's `smart_resize`: (height, width) rounded to multiples of
    /// `factor`, scaled into [minPixels, maxPixels] keeping the aspect ratio.
    /// Python's `round` is round-half-to-even, and so is this.
    public static func smartResize(height: Int, width: Int, factor: Int,
                                   limits: Limits) throws -> (height: Int, width: Int) {
        guard height > 0, width > 0 else { throw PreprocessError.tooSmall(width: width, height: height) }
        let ratio = Double(max(height, width)) / Double(min(height, width))
        guard ratio <= 200 else { throw PreprocessError.aspectRatio(ratio) }
        let f = Double(factor)
        var h = Int((Double(height) / f).rounded(.toNearestOrEven)) * factor
        var w = Int((Double(width) / f).rounded(.toNearestOrEven)) * factor
        if h * w > limits.maxPixels {
            let beta = (Double(height * width) / Double(limits.maxPixels)).squareRoot()
            h = max(factor, Int((Double(height) / beta / f).rounded(.down)) * factor)
            w = max(factor, Int((Double(width) / beta / f).rounded(.down)) * factor)
        } else if h * w < limits.minPixels {
            let beta = (Double(limits.minPixels) / Double(height * width)).squareRoot()
            h = Int((Double(height) * beta / f).rounded(.up)) * factor
            w = Int((Double(width) * beta / f).rounded(.up)) * factor
        }
        return (max(h, factor), max(w, factor))
    }

    public static func preprocess(data: Data, config: VisionTowerConfig,
                                  limits: Limits) throws -> PreprocessedImage {
        let decoded = try decode(data)
        let size = try smartResize(height: decoded.height, width: decoded.width,
                                   factor: config.sideFactor, limits: limits)
        let rgba = try draw(decoded.image, width: size.width, height: size.height)
        return patchify(rgba: rgba, width: size.width, height: size.height, config: config)
    }

    /// Up to this many pixels an image is decoded whole, which costs about
    /// 12 bytes a pixel at its peak. It takes in 24-megapixel phone photos and
    /// 6K screenshots.
    static let wholeDecodePixels = 25_000_000
    /// What a larger one is decoded at: the most pixels an encoder can be told
    /// to take (`--image-max-tokens` 16384 at 32x32 each), so it is never
    /// scaled back up.
    static let reducedDecodePixels = 1 << 24
    /// Past this an image is refused. ImageIO has to decode WebP, GIF and
    /// interlaced PNG whole however small a result is asked for, so a reduced
    /// decode bounds nothing there, and a file of a few hundred KB can hold
    /// gigabytes of pixels.
    static let maximumPixels = 120_000_000

    /// A decoded image and the size of the original, upright. The two differ
    /// only for an image decoded at a reduced size. An encoder's grid comes
    /// from the original, which is what the prompt was planned from.
    public struct DecodedImage {
        public let image: CGImage
        public let width: Int
        public let height: Int
    }

    /// Decode an image file, applying its EXIF orientation.
    public static func decode(_ data: Data) throws -> DecodedImage {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetCount(source) > 0,
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              var width = properties[kCGImagePropertyPixelWidth] as? Int,
              var height = properties[kCGImagePropertyPixelHeight] as? Int,
              width > 0, height > 0 else {
            throw PreprocessError.undecodable
        }
        let pixels = Double(width) * Double(height)
        guard pixels <= Double(maximumPixels) else {
            throw PreprocessError.tooLarge(width: width, height: height)
        }
        let reduced = pixels > Double(wholeDecodePixels)
        let scale = reduced ? (Double(reducedDecodePixels) / pixels).squareRoot() : 1
        // A thumbnail, even one as large as the image, applies the EXIF
        // orientation, so a phone photo arrives the way it is viewed.
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: Int((Double(max(width, height)) * scale).rounded(.up)),
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
                ?? CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw PreprocessError.undecodable
        }
        guard reduced else {
            return DecodedImage(image: image, width: image.width, height: image.height)
        }
        // Orientations 5-8 are the rotated ones.
        if let orientation = properties[kCGImagePropertyOrientation] as? Int, orientation >= 5 {
            swap(&width, &height)
        }
        return DecodedImage(image: image, width: width, height: height)
    }

    /// Resample `image` to `width` x `height` RGBA8 in sRGB.
    public static func draw(_ image: CGImage, width: Int, height: Int) throws -> [UInt8] {
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let drawn: Bool = rgba.withUnsafeMutableBytes { raw in
            guard let context = CGContext(
                data: raw.baseAddress, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: width * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            // Transparent pixels land on white, as a viewer shows them.
            context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
            context.fill(CGRect(x: 0, y: 0, width: width, height: height))
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw PreprocessError.context }
        return rgba
    }

    /// Cut an RGBA8 image whose sides are multiples of patch x merge into
    /// normalized patches in merge order.
    public static func patchify(rgba: [UInt8], width: Int, height: Int,
                                config: VisionTowerConfig) -> PreprocessedImage {
        let p = config.patchSize
        let m = config.spatialMergeSize
        let gridH = height / p
        let gridW = width / p
        let patchPixels = config.patchPixels
        var patches = [Float16](repeating: 0, count: gridH * gridW * patchPixels)
        var coordinates: [SIMD2<Int32>] = []
        coordinates.reserveCapacity(gridH * gridW)
        let scale = SIMD3<Float>(repeating: 1 / 255) / config.imageStd
        let shift = config.imageMean / config.imageStd
        var index = 0
        for blockRow in 0..<(gridH / m) {
            for blockCol in 0..<(gridW / m) {
                for innerRow in 0..<m {
                    for innerCol in 0..<m {
                        let row = blockRow * m + innerRow
                        let col = blockCol * m + innerCol
                        coordinates.append(SIMD2(Int32(row), Int32(col)))
                        let base = index * patchPixels
                        for y in 0..<p {
                            let pixelRow = (row * p + y) * width
                            for x in 0..<p {
                                let px = (pixelRow + col * p + x) * 4
                                let rgb = SIMD3<Float>(Float(rgba[px]), Float(rgba[px + 1]), Float(rgba[px + 2]))
                                let v = rgb * scale - shift
                                let offset = y * p + x
                                patches[base + offset] = Float16(v.x)
                                patches[base + p * p + offset] = Float16(v.y)
                                patches[base + 2 * p * p + offset] = Float16(v.z)
                            }
                        }
                        index += 1
                    }
                }
            }
        }
        return PreprocessedImage(gridHeight: gridH, gridWidth: gridW,
                                 patches: patches, coordinates: coordinates)
    }
}
