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

    // The exact CPU flush == run checks (every preset, 1-sample to whole-file
    // pieces) are in tests/sortformer_diarize_unit.cpp; these check the binding
    // round trip on the cheap .highLatency preset (one mid-stream chunk here).
    private let high = DiarizeOptions(family: .sortformer(SortformerDiarizeOptions(preset: .highLatency)))

    private func assertInvalid<T>(_ call: @autoclosure () throws -> T, _ what: String = "",
                                  file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try call(), what, file: file, line: line) { error in
            guard case TranscribeError.invalidArgument = error else {
                return XCTFail("\(what): expected .invalidArgument, got \(error)", file: file, line: line)
            }
        }
    }

    func testDiarizeStreamEqualsRun() throws {
        let (path, pcm) = try Fixtures.sortformerModelAndAudio()
        let model = try Model(path: path, options: ModelOptions(backend: .cpu))
        let session = try model.diarizeSession()
        let reference = turns(try session.run(pcm, options: high))

        let stream = try session.stream(options: high)
        var prev = DiarizeUpdate(segments: [], processedMs: 0)
        let sizes = [0, 1, 2768, 4097, 0, 1, 16000]  // empty, 1-sample, odd and regular pieces
        var pos = 0, i = 0
        while pos < pcm.count {
            let end = min(pos + sizes[i % sizes.count], pcm.count)
            let update = try stream.feed(Array(pcm[pos..<end]))
            pos = end; i += 1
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
        XCTAssertGreaterThan(prev.processedMs, 0)
        let last = try stream.flush()
        XCTAssertEqual(turns(last.segments), reference)
        XCTAssertEqual(last.processedMs, Int64(pcm.count) * 1000 / 16000)
        assertInvalid(try stream.feed(Array(pcm[0..<160])), "feed after flush")
        assertInvalid(try stream.flush(), "second flush")
    }

    func testDiarizeStreamSurvivesRejectedInput() throws {
        let (path, pcm) = try Fixtures.sortformerModelAndAudio()
        let session = try Model(path: path, options: ModelOptions(backend: .cpu)).diarizeSession()
        let reference = turns(try session.run(pcm, options: high))
        let stream = try session.stream(options: high)
        let half = pcm.count / 2
        let update = try stream.feed(Array(pcm[0..<half]))
        assertInvalid(try stream.feed([Float](repeating: .nan, count: 16)), "NaN feed")
        assertInvalid(try stream.feed([Float](repeating: .infinity, count: 16)), "Inf feed")
        // A run rejected before it reaches the model does not end the stream.
        assertInvalid(try session.run([Float](repeating: .nan, count: 1600), options: high), "NaN run")
        XCTAssertEqual(try stream.feed([]).processedMs, update.processedMs)
        _ = try stream.feed(Array(pcm[half...]))
        XCTAssertEqual(turns(try stream.flush().segments), reference)
    }

    func testDiarizeStreamAbortAndReplacementEndIt() throws {
        let (path, pcm) = try Fixtures.sortformerModelAndAudio()
        let session = try Model(path: path, options: ModelOptions(backend: .cpu)).diarizeSession()
        let token = CancellationToken()
        session.setCancellationToken(token)
        let stream = try session.stream(options: high)
        _ = try stream.feed(Array(pcm[0..<16000]))
        token.cancel()
        XCTAssertThrowsError(try stream.feed(Array(pcm[16000..<32000]))) { error in
            guard case TranscribeError.aborted = error else { return XCTFail("expected .aborted, got \(error)") }
        }
        assertInvalid(try stream.feed(Array(pcm[0..<160])), "feed after abort")
        session.clearCancellationToken()

        // A newer stream or a run that reached the model ends an older stream object.
        let old = try session.stream(options: high)
        let new = try session.stream(options: high)
        assertInvalid(try old.feed(Array(pcm[0..<160])), "stale stream")
        old.reset()  // does not touch the newer stream
        XCTAssertGreaterThan(try new.feed(pcm).processedMs, 0)
        _ = try session.run(pcm, options: high)
        assertInvalid(try new.feed(Array(pcm[0..<160])), "after run")

        // Releasing a stream ends it: a new one starts from zero.
        do { _ = try session.stream(options: high).feed(pcm) }
        XCTAssertEqual(try session.stream(options: high).feed([]).processedMs, 0)
    }
}
