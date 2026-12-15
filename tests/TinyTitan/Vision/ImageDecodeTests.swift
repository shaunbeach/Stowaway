import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import TinyTitan

/// What an image costs to decode is set by its pixels, not its file size, so
/// the decoder bounds them from the header.
@Suite("Image decoding limits", .serialized)
struct ImageDecodeTests {
    private static func gradient(width: Int, height: Int) throws -> CGImage {
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let context = try #require(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
            space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        let colors = [CGColor(srgbRed: 1, green: 0.2, blue: 0, alpha: 1),
                      CGColor(srgbRed: 0, green: 0.6, blue: 1, alpha: 1)] as CFArray
        let ramp = try #require(CGGradient(colorsSpace: space, colors: colors, locations: nil))
        context.drawLinearGradient(ramp, start: .zero, end: CGPoint(x: width, y: height), options: [])
        return try #require(context.makeImage())
    }

    private static func file(_ image: CGImage, type: String = "public.jpeg",
                             orientation: Int = 1) throws -> Data {
        let data = NSMutableData()
        let destination = try #require(CGImageDestinationCreateWithData(data, type as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image,
                                   [kCGImagePropertyOrientation: orientation] as CFDictionary)
        #expect(CGImageDestinationFinalize(destination))
        return data as Data
    }

    /// One bit a pixel, so a huge image is cheap to make here.
    private static func blank(width: Int, height: Int) throws -> CGImage {
        let rowBytes = (width + 7) / 8
        let provider = try #require(CGDataProvider(data: Data(count: rowBytes * height) as CFData))
        return try #require(CGImage(
            width: width, height: height, bitsPerComponent: 1, bitsPerPixel: 1, bytesPerRow: rowBytes,
            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    @Test func anOrdinaryImageIsDecodedWhole() throws {
        let decoded = try VisionImagePreprocessor.decode(
            Self.file(Self.gradient(width: 640, height: 480), type: "public.png"))
        #expect(decoded.image.width == 640 && decoded.image.height == 480)
        #expect(decoded.width == 640 && decoded.height == 480)
    }

    @Test func aRotatedImageArrivesUpright() throws {
        let decoded = try VisionImagePreprocessor.decode(
            Self.file(Self.gradient(width: 640, height: 480), orientation: 6))
        #expect(decoded.image.width == 480 && decoded.image.height == 640)
        #expect(decoded.width == 480 && decoded.height == 640)
    }

    @Test(arguments: [1, 6])
    func aLargeImageIsDecodedSmallerAndKeepsItsOwnSize(_ orientation: Int) throws {
        let (width, height) = (6500, 4000)
        let source = try Self.gradient(width: width, height: height)
        let decoded = try VisionImagePreprocessor.decode(Self.file(source, orientation: orientation))
        let turned = orientation == 6
        #expect(decoded.width == (turned ? height : width))
        #expect(decoded.height == (turned ? width : height))
        let pixels = decoded.image.width * decoded.image.height
        #expect(pixels < 17_000_000 && pixels > 16_000_000)
        #expect((decoded.image.width > decoded.image.height) == !turned)
        guard !turned else { return }

        // The same picture, to within the resampler's rounding.
        let small = try VisionImagePreprocessor.draw(decoded.image, width: 640, height: 384)
        let whole = try VisionImagePreprocessor.draw(source, width: 640, height: 384)
        let worst = zip(small, whole).map { abs(Int($0) - Int($1)) }.max() ?? 0
        #expect(worst <= 4)
    }

    @Test func anOversizedImageIsRefusedByName() throws {
        let data = try Self.file(Self.blank(width: 12_000, height: 12_000), type: "public.png")
        #expect(data.count < 1_000_000)
        let error = VisionImagePreprocessor.PreprocessError.tooLarge(width: 12_000, height: 12_000)
        #expect(throws: error) { try VisionImagePreprocessor.decode(data) }
        #expect("\(error)".contains("12000x12000") && "\(error)".contains("120 megapixels"))
    }

    @Test func bytesThatAreNotAnImageAreUndecodable() {
        #expect(throws: VisionImagePreprocessor.PreprocessError.undecodable) {
            try VisionImagePreprocessor.decode(Data("not an image".utf8))
        }
    }
}
