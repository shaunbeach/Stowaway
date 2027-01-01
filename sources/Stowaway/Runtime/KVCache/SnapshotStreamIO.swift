import CryptoKit
import Darwin
import Foundation

/// Sequential `F_NOCACHE` snapshot payload writer that streams chunks directly
/// from Metal buffers (or `Data`) to disk while computing a running SHA-256.
public final class SnapshotStreamWriter {
    /// Chunk size per `pwrite` syscall (2 MiB): large enough for full NVMe
    /// bandwidth without large transient allocations.
    public static let chunkBytes = 2 * 1_048_576

    private var fd: Int32
    private var offset: Int64 = 0
    private var hasher = SHA256()

    public init(url: URL, permissions: mode_t = 0o600) throws {
        let opened = Darwin.open(url.path, O_WRONLY | O_CREAT | O_TRUNC, permissions)
        guard opened >= 0 else {
            throw InferenceStateSnapshotError.ioFailure(
                "open(\(url.path)) failed: \(String(cString: strerror(errno)))")
        }
        _ = fcntl(opened, F_NOCACHE, 1)
        _ = fchmod(opened, permissions)
        self.fd = opened
    }

    deinit {
        if fd >= 0 {
            Darwin.close(fd)
        }
    }

    public var bytesWritten: Int { Int(offset) }

    public func write(from base: UnsafeRawPointer, count: Int) throws {
        guard count >= 0 else { throw InferenceStateSnapshotError.invalidLayout }
        guard count > 0 else { return }
        guard fd >= 0 else {
            throw InferenceStateSnapshotError.ioFailure("snapshot writer already closed")
        }
        var srcOffset = 0
        var remaining = count
        while remaining > 0 {
            let step = min(remaining, Self.chunkBytes)
            let written = Darwin.pwrite(fd, base.advanced(by: srcOffset), step, offset)
            if written < 0 {
                if errno == EINTR { continue }
                throw InferenceStateSnapshotError.ioFailure(
                    "pwrite failed: \(String(cString: strerror(errno)))")
            }
            if written == 0 {
                throw InferenceStateSnapshotError.ioFailure("pwrite returned 0 bytes")
            }
            hasher.update(bufferPointer: UnsafeRawBufferPointer(
                start: base.advanced(by: srcOffset), count: written))
            srcOffset += written
            offset += Int64(written)
            remaining -= written
        }
    }

    public func write(data: Data) throws {
        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, !raw.isEmpty else { return }
            try write(from: base, count: raw.count)
        }
    }

    public func finish() throws -> (bytesWritten: Int, sha256: String) {
        guard fd >= 0 else {
            throw InferenceStateSnapshotError.ioFailure("snapshot writer already closed")
        }
        let rc = Darwin.close(fd)
        fd = -1
        if rc != 0 {
            throw InferenceStateSnapshotError.ioFailure(
                "close failed: \(String(cString: strerror(errno)))")
        }
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        return (Int(offset), digest)
    }
}

/// Sequential `F_NOCACHE` snapshot payload reader that streams chunks directly
/// into `.storageModeShared` Metal buffers while computing a running SHA-256.
public final class SnapshotStreamReader {
    /// Chunk size per `pread` syscall (2 MiB).
    public static let chunkBytes = 2 * 1_048_576

    private var fd: Int32
    private var offset: Int64 = 0
    public let fileSize: Int
    private var hasher = SHA256()

    public init(url: URL) throws {
        let opened = Darwin.open(url.path, O_RDONLY)
        guard opened >= 0 else {
            throw InferenceStateSnapshotError.ioFailure(
                "open(\(url.path)) failed: \(String(cString: strerror(errno)))")
        }
        _ = fcntl(opened, F_NOCACHE, 1)
        var st = stat()
        guard fstat(opened, &st) == 0 else {
            let err = errno
            Darwin.close(opened)
            throw InferenceStateSnapshotError.ioFailure(
                "fstat(\(url.path)) failed: \(String(cString: strerror(err)))")
        }
        self.fd = opened
        self.fileSize = Int(st.st_size)
    }

    deinit {
        if fd >= 0 {
            Darwin.close(fd)
        }
    }

    public var bytesRead: Int { Int(offset) }

    public func read(into destination: UnsafeMutableRawPointer, count: Int) throws {
        guard count >= 0 else { throw InferenceStateSnapshotError.invalidLayout }
        guard count > 0 else { return }
        guard fd >= 0 else {
            throw InferenceStateSnapshotError.ioFailure("snapshot reader already closed")
        }
        guard Int(offset) <= fileSize - count else {
            throw InferenceStateSnapshotError.invalidPayloadSize(
                expected: Int(offset) + count, actual: fileSize)
        }
        var dstOffset = 0
        var remaining = count
        while remaining > 0 {
            let step = min(remaining, Self.chunkBytes)
            let got = Darwin.pread(fd, destination.advanced(by: dstOffset), step, offset)
            if got < 0 {
                if errno == EINTR { continue }
                throw InferenceStateSnapshotError.ioFailure(
                    "pread failed: \(String(cString: strerror(errno)))")
            }
            if got == 0 {
                throw InferenceStateSnapshotError.invalidPayloadSize(
                    expected: Int(offset) + remaining, actual: Int(offset))
            }
            hasher.update(bufferPointer: UnsafeRawBufferPointer(
                start: destination.advanced(by: dstOffset), count: got))
            dstOffset += got
            offset += Int64(got)
            remaining -= got
        }
    }

    public func verifyAndFinish(expectedBytes: Int,
                                expectedSHA256: String? = nil) throws -> String {
        if fd >= 0 {
            Darwin.close(fd)
            fd = -1
        }
        guard Int(offset) == expectedBytes, fileSize == expectedBytes else {
            throw InferenceStateSnapshotError.invalidPayloadSize(
                expected: expectedBytes, actual: fileSize)
        }
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        if let expectedSHA256, digest != expectedSHA256 {
            throw InferenceStateSnapshotError.checksumMismatch(
                expected: expectedSHA256, actual: digest)
        }
        return digest
    }
}
