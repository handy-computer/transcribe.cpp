import Foundation
import XCTest

@testable import TranscribeCpp

/// `ModelOptions(metadataOnly: true)` on the toy fixtures: the same
/// introspection as a full load, from the whole file and from its GGUF header
/// alone, no backend, and no sessions.
final class MetadataOnlyTests: XCTestCase {
    /// Where a GGUF's tensor data starts: the header (KVs + tensor infos) plus
    /// its alignment padding. Walks the structure only.
    private static func dataOffset(_ b: [UInt8]) -> Int {
        var pos = 0
        func u32() -> UInt32 {
            defer { pos += 4 }
            return (0..<4).reduce(UInt32(0)) { $0 | UInt32(b[pos + $1]) << (8 * UInt32($1)) }
        }
        func u64() -> Int {
            defer { pos += 8 }
            return Int((0..<8).reduce(UInt64(0)) { $0 | UInt64(b[pos + $1]) << (8 * UInt64($1)) })
        }
        let sizes: [UInt32: Int] = [0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8]
        func skip(_ kind: UInt32) {
            switch kind {
            case 8: let n = u64(); pos += n
            case 9:
                let inner = u32()
                for _ in 0..<u64() { skip(inner) }
            default: pos += sizes[kind]!
            }
        }
        pos = 8  // magic + version
        let nTensors = u64()
        let nKv = u64()
        var alignment = 32
        for _ in 0..<nKv {
            let keyLen = u64()
            let key = String(decoding: b[pos..<pos + keyLen], as: UTF8.self)
            pos += keyLen
            let kind = u32()
            if key == "general.alignment" && kind == 4 { alignment = Int(u32()) } else { skip(kind) }
        }
        for _ in 0..<nTensors {
            let nameLen = u64()
            pos += nameLen
            let nDims = Int(u32())
            pos += 8 * nDims + 4 + 8
        }
        return (pos + alignment - 1) / alignment * alignment
    }

    /// The fixture cut at the start of its tensor data, in a temp file.
    private static func headerOnly(_ src: String) throws -> String {
        let bytes = [UInt8](try Data(contentsOf: URL(fileURLWithPath: src)))
        let end = dataOffset(bytes)
        XCTAssertLessThan(end, bytes.count)
        let dst = FileManager.default.temporaryDirectory
            .appendingPathComponent("transcribe_swift_metadata_only_\(UUID().uuidString).gguf")
        try Data(bytes[0..<end]).write(to: dst)
        return dst.path
    }

    private static func assertInvalidArgument<T>(_ body: @autoclosure () throws -> T) {
        XCTAssertThrowsError(try body()) { error in
            guard case TranscribeError.invalidArgument = error else { return XCTFail("\(error)") }
        }
    }

    func testAsrCapabilitiesMatchFullLoad() throws {
        let path = try Fixtures.toyModelPath("arch_qwen3_asr_minimal.gguf")
        let full = try Model(path: path, options: ModelOptions(backend: .cpu))
        XCTAssertFalse(full.backend.isEmpty)
        let header = try Self.headerOnly(path)
        defer { try? FileManager.default.removeItem(atPath: header) }

        for p in [path, header] {
            let meta = try Model(path: p, options: ModelOptions(metadataOnly: true))
            XCTAssertEqual(meta.arch, full.arch)
            XCTAssertEqual(meta.variant, full.variant)
            XCTAssertEqual(meta.roles, full.roles)
            XCTAssertEqual(try meta.capabilities, try full.capabilities)
            XCTAssertEqual(meta.backend, "")
            Self.assertInvalidArgument(try meta.session())
        }
        // A full load needs the tensor data the header-only file lacks.
        XCTAssertThrowsError(try Model(path: header, options: ModelOptions(backend: .cpu)))
    }

    func testRoleInfoMatchesFullLoad() throws {
        let vad = try Fixtures.vadToyModelPath()
        let fullVad = try Model(path: vad, options: ModelOptions(backend: .cpu))
        let header = try Self.headerOnly(vad)
        defer { try? FileManager.default.removeItem(atPath: header) }
        let metaVad = try Model(path: header, options: ModelOptions(metadataOnly: true))
        XCTAssertEqual(metaVad.roles, .vad)
        XCTAssertEqual(try metaVad.vadInfo, try fullVad.vadInfo)
        Self.assertInvalidArgument(try metaVad.vadSession())

        let langid = try Fixtures.langIdToyModelPath()
        let fullLid = try Model(path: langid, options: ModelOptions(backend: .cpu))
        let metaLid = try Model(path: langid, options: ModelOptions(metadataOnly: true))
        XCTAssertEqual(try metaLid.langIdInfo, try fullLid.langIdInfo)
        XCTAssertEqual(try metaLid.langIdLabels.map(\.code), try fullLid.langIdLabels.map(\.code))
        Self.assertInvalidArgument(try metaLid.langIdSession())
    }

    /// Sortformer (skips without TRANSCRIBE_SMOKE_SORTFORMER_MODEL): the
    /// diarize info, streaming support included, matches a full load; no
    /// diarize session, so no diarize stream either.
    func testDiarizeInfoMatchesFullLoad() throws {
        let path = try Fixtures.sortformerModelAndAudio().model
        let full = try Model(path: path, options: ModelOptions(backend: .cpu))
        let header = try Self.headerOnly(path)
        defer { try? FileManager.default.removeItem(atPath: header) }
        let meta = try Model(path: header, options: ModelOptions(metadataOnly: true))
        XCTAssertEqual(meta.roles, .diarize)
        XCTAssertEqual(try meta.diarizeInfo, try full.diarizeInfo)
        XCTAssertTrue(try meta.diarizeInfo.supportsStreaming)
        Self.assertInvalidArgument(try meta.diarizeSession())
    }
}
