import XCTest

@testable import TranscribeCpp

/// DIARIZE role (`DiarizeSession`).
final class DiarizeTests: XCTestCase {
    /// `p` is NaN on diarize rows, so compare the turns, not `SpeakerSegment`s.
    private func turns(_ rows: [SpeakerSegment]) -> [[Int64]] {
        rows.map { [$0.t0Ms, $0.t1Ms, Int64($0.speakerId)] }
    }

    private func assertUnsupportedRole(_ calls: [(String, () throws -> Void)]) {
        for (what, call) in calls {
            XCTAssertThrowsError(try call(), what) { error in
                guard case TranscribeError.unsupportedRole = error else {
                    return XCTFail("\(what): expected .unsupportedRole, got \(error)")
                }
            }
        }
    }

    func testAsrOnlyModelRefusesDiarize() throws {
        guard let path = Fixtures.modelPath() else { throw XCTSkip("no canary model") }
        let model = try Model(path: path)
        XCTAssertEqual(model.roles, .asr)
        XCTAssertFalse(model.accepts(DiarizeExtension.sortformer(SortformerDiarizeOptions())))
        assertUnsupportedRole([
            ("diarizeInfo", { _ = try model.diarizeInfo }),
            ("diarizeSession", { _ = try model.diarizeSession() }),
        ])
    }

    func testSortformerDiarizes() throws {
        let (path, pcm) = try Fixtures.sortformerModelAndAudio()
        // The golden turns are CPU numerics.
        let model = try Model(path: path, options: ModelOptions(backend: .cpu))
        XCTAssertEqual(model.roles, [.diarize])
        XCTAssertEqual(
            try model.diarizeInfo, DiarizeInfo(sampleRate: 16000, maxSpeakers: 4, supportsStreaming: true))
        XCTAssertTrue(model.accepts(DiarizeExtension.sortformer(SortformerDiarizeOptions())))
        assertUnsupportedRole([
            ("capabilities", { _ = try model.capabilities }),
            ("session", { _ = try model.session() }),
        ])

        // Segment values are pinned by the C test; here, check the rows are sane
        // and that the preset reaches the native run (.lowLatency moves turns).
        let session = try model.diarizeSession()
        let base = try session.run(pcm)
        XCTAssertFalse(base.isEmpty)
        for row in base {
            XCTAssertTrue((1...4).contains(row.speakerId), "\(row)")
            XCTAssertLessThan(row.t0Ms, row.t1Ms, "\(row)")
        }
        XCTAssertGreaterThan(session.timings.encodeMs, 0)
        let low = try session.run(
            pcm, options: DiarizeOptions(family: .sortformer(SortformerDiarizeOptions(preset: .lowLatency))))
        XCTAssertNotEqual(turns(low), turns(base), ".lowLatency must reach the native run")
    }

    func testCancelledRunAbortsAndRecovers() throws {
        let (path, pcm) = try Fixtures.sortformerModelAndAudio()
        let session = try Model(path: path).diarizeSession()
        let token = CancellationToken()
        token.cancel()
        session.setCancellationToken(token)
        XCTAssertThrowsError(try session.run(pcm)) { error in
            guard case TranscribeError.aborted = error else {
                return XCTFail("expected .aborted, got \(error)")
            }
        }
        session.clearCancellationToken()
        XCTAssertFalse(try session.run(pcm).isEmpty)
    }

    /// A diarize run shares the model's stream lease with ASR sessions.
    func testDiarizeRunIsBusyWhileAStreamIsActive() throws {
        let (path, pcm) = try Fixtures.sortformerModelAndAudio()
        let model = try Model(path: path)
        let session = try model.diarizeSession()
        // Sortformer cannot hold an ASR stream, so set the lease one would hold
        // directly. A diarize stream is session state: begin / feed / flush are
        // busy under the lease, reset is not.
        let stream = try session.stream()
        model.withCompute { model.streamActive = true }
        defer { model.withCompute { model.streamActive = false } }
        let calls: [(String, () throws -> Void)] = [
            ("run", { _ = try session.run(pcm) }),
            ("stream", { _ = try session.stream() }),
            ("feed", { _ = try stream.feed(pcm) }),
            ("flush", { _ = try stream.flush() }),
        ]
        for (what, call) in calls {
            XCTAssertThrowsError(try call(), what) { error in
                guard case TranscribeError.busy(let message) = error else {
                    return XCTFail("expected .busy, got \(error)")
                }
                XCTAssertEqual(
                    message, "a stream is active on this model; finish or drop it before diarize \(what)()")
            }
        }
        stream.reset()
    }

    func testDiarizeStreamEqualsRun() throws {
        let (path, pcm) = try Fixtures.sortformerModelAndAudio()
        let model = try Model(path: path, options: ModelOptions(backend: .cpu))
        let session = try model.diarizeSession()
        let options = DiarizeOptions(family: .sortformer(SortformerDiarizeOptions(preset: .lowLatency)))
        let reference = turns(try session.run(pcm, options: options))

        // Exact flush == run per preset and piece size is pinned in C; here the
        // binding round trip: open turns only grow, the run's turns come out.
        let stream = try session.stream(options: options)
        var prev = DiarizeUpdate(segments: [], processedMs: 0)
        for start in stride(from: 0, to: pcm.count, by: 2768) {
            let update = try stream.feed(Array(pcm[start..<min(start + 2768, pcm.count)]))
            XCTAssertGreaterThanOrEqual(update.processedMs, prev.processedMs)
            let now = turns(update.segments)
            for old in turns(prev.segments) {
                if old[1] == prev.processedMs {
                    XCTAssertTrue(now.contains { $0[2] == old[2] && $0[0] == old[0] && $0[1] >= old[1] })
                } else {
                    XCTAssertTrue(now.contains(old))
                }
            }
            prev = update
        }
        let last = try stream.flush()
        XCTAssertEqual(turns(last.segments), reference)
        XCTAssertEqual(last.processedMs, Int64(pcm.count) * 1000 / 16000)
        XCTAssertThrowsError(try stream.feed(Array(pcm[0..<160])))

        // A newer stream or a run ends an older stream object.
        let old = try session.stream(options: options)
        let new = try session.stream(options: options)
        XCTAssertThrowsError(try old.feed(Array(pcm[0..<160])))
        old.reset()  // does not touch the newer stream
        XCTAssertGreaterThan(try new.feed(Array(pcm[0..<(5 * 16000)])).processedMs, 0)
        _ = try session.run(pcm, options: options)
        XCTAssertThrowsError(try new.feed(Array(pcm[0..<160])))
    }
}
