// DIARIZE role: model.roles, diarizeInfo and DiarizeSession wiring. Segment
// values are pinned by the C test (sortformer_diarize_unit); here we check the
// binding returns well-formed rows and passes the preset through.

import assert from "node:assert/strict";
import { modelTest, MODEL, SORTFORMER_MODEL, SORTFORMER_AUDIO, readWav } from "./common.mjs";
import { TranscribeModel, InvalidArgument, TranscribeError, UnsupportedRole } from "../dist/index.js";

const mix = () => readWav(SORTFORMER_AUDIO);

modelTest("an ASR-only model refuses the diarize role with UnsupportedRole", MODEL, async () => {
  const m = await TranscribeModel.load(MODEL);
  try {
    assert.deepEqual(m.roles, ["asr"]);
    assert.throws(() => m.diarizeInfo, UnsupportedRole);
    assert.throws(() => m.createDiarizeSession(), UnsupportedRole);
    assert.equal(m.accepts({ kind: "sortformer_diarize" }), false);
  } finally {
    m.dispose();
  }
});

modelTest("sortformer serves only diarize; diarizeInfo; ASR calls are refused", SORTFORMER_MODEL, async () => {
  const m = await TranscribeModel.load(SORTFORMER_MODEL);
  try {
    assert.deepEqual(m.roles, ["diarize"]);
    assert.deepEqual(m.diarizeInfo, { sampleRate: 16000, maxSpeakers: 4, supportsStreaming: true });
    assert.equal(m.accepts({ kind: "sortformer_diarize" }), true);
    assert.throws(() => m.capabilities, UnsupportedRole);
    assert.throws(() => m.createSession(), UnsupportedRole);
  } finally {
    m.dispose();
  }
});

modelTest("diarize run returns speaker turns and honors the preset", SORTFORMER_MODEL, async () => {
  const m = await TranscribeModel.load(SORTFORMER_MODEL, { backend: "cpu" });
  try {
    const pcm = mix();
    const d = m.createDiarizeSession({ nThreads: 4 });
    const turns = async (preset) =>
      (await d.run(pcm, { family: { kind: "sortformer_diarize", preset } })).map((r) => [
        r.t0Ms,
        r.t1Ms,
        r.speakerId,
      ]);
    const def = await turns("default");
    assert.ok(def.length > 0);
    for (const [t0, t1, spk] of def) {
      assert.ok(t0 < t1, `${t0} < ${t1}`);
      assert.ok(spk >= 1 && spk <= m.diarizeInfo.maxSpeakers, `speaker ${spk}`);
    }
    assert.notDeepEqual(await turns("low_latency"), def, "preset reaches the native run");
    assert.ok(d.timings.encodeMs > 0);
    d.dispose();
  } finally {
    m.dispose();
  }
});

modelTest("a bad preset or wrong-slot extension is rejected", SORTFORMER_MODEL, async () => {
  const m = await TranscribeModel.load(SORTFORMER_MODEL);
  try {
    const d = m.createDiarizeSession();
    const pcm = mix();
    await assert.rejects(
      () => d.run(pcm, { family: { kind: "sortformer_diarize", preset: "ultra_low_latency" } }),
      (e) => e instanceof TranscribeError && /invalid sortformer preset/.test(e.message),
    );
    await assert.rejects(() => d.run(pcm, { family: { kind: "whisper" } }), InvalidArgument);
    await assert.rejects(
      () => d.run(pcm, { family: { kind: "sortformer" } }),
      (e) => e instanceof InvalidArgument && /unknown family extension kind/.test(e.message),
    );
    assert.ok((await d.run(pcm)).length > 0);
    d.dispose();
  } finally {
    m.dispose();
  }
});

modelTest("a diarize stream fed in pieces ends with the run's turns", SORTFORMER_MODEL, async () => {
  // Exact flush == run per preset and piece size is pinned in C; here the
  // binding round trip: open turns only grow, the run's turns come out.
  const m = await TranscribeModel.load(SORTFORMER_MODEL, { backend: "cpu" });
  try {
    const pcm = mix();
    const d = m.createDiarizeSession();
    const family = { kind: "sortformer_diarize", preset: "low_latency" };
    const turns = (rows) => rows.map((r) => [r.t0Ms, r.t1Ms, r.speakerId]);
    const ref = turns(await d.run(pcm, { family }));

    const stream = await d.stream({ family });
    let prev = { segments: [], processedMs: 0 };
    for (let off = 0; off < pcm.length; off += 2768) {
      const up = await stream.feed(pcm.subarray(off, off + 2768));
      assert.ok(up.processedMs >= prev.processedMs);
      const now = turns(up.segments);
      for (const [t0, t1, spk] of turns(prev.segments)) {
        if (t1 === prev.processedMs)
          assert.ok(now.some(([a, b, s]) => s === spk && a === t0 && b >= t1), "open turn only extends");
        else assert.ok(now.some(([a, b, s]) => s === spk && a === t0 && b === t1), "closed turn is final");
      }
      prev = up;
    }
    assert.equal((await stream.feed(new Float32Array(0))).processedMs, prev.processedMs);
    const last = await stream.flush();
    assert.deepEqual(turns(last.segments), ref);
    assert.equal(last.processedMs, Math.floor((pcm.length * 1000) / 16000));
    await assert.rejects(() => stream.feed(pcm.subarray(0, 160)), InvalidArgument);

    // A newer stream or a run ends an older stream object.
    const older = await d.stream({ family });
    const newer = await d.stream({ family });
    await assert.rejects(() => older.feed(pcm.subarray(0, 160)), /has ended/);
    await older.reset(); // does not touch the newer stream
    assert.ok((await newer.feed(pcm.subarray(0, 5 * 16000))).processedMs > 0);
    await d.run(pcm, { family });
    await assert.rejects(() => newer.feed(pcm.subarray(0, 160)), /has ended/);
    d.dispose();
  } finally {
    m.dispose();
  }
});
