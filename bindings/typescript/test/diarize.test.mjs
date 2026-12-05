// DIARIZE role: model.roles, diarizeInfo and DiarizeSession wiring. Segment
// values are pinned by the C test (sortformer_diarize_unit); here we check the
// binding returns well-formed rows and passes the preset through.

import assert from "node:assert/strict";
import {
  modelTest,
  MODEL,
  SORTFORMER_MODEL,
  SORTFORMER_AUDIO,
  NEMOTRON3_DIAR_MODEL,
  readWav,
} from "./common.mjs";
import { TranscribeModel, Aborted, InvalidArgument, TranscribeError, UnsupportedRole } from "../dist/index.js";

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

// Exact flush == run per preset is in tests/sortformer_diarize_unit.cpp; here
// the binding round trip on the cheap high_latency preset.
const HIGH = { kind: "sortformer_diarize", preset: "high_latency" };
const turnsOf = (rows) => rows.map((r) => [r.t0Ms, r.t1Ms, r.speakerId]);

modelTest("a diarize stream fed in pieces ends with the run's turns", SORTFORMER_MODEL, async () => {
  const m = await TranscribeModel.load(SORTFORMER_MODEL, { backend: "cpu" });
  try {
    const pcm = mix();
    const d = m.createDiarizeSession();
    const ref = turnsOf(await d.run(pcm, { family: HIGH }));
    const stream = await d.stream({ family: HIGH });
    let prev = { segments: [], processedMs: 0 };
    const sizes = [0, 1, 2768, 4097, 0, 1, 16000]; // empty, 1-sample, odd and regular pieces
    for (let off = 0, i = 0; off < pcm.length; i++) {
      const end = Math.min(off + sizes[i % sizes.length], pcm.length);
      const up = await stream.feed(pcm.subarray(off, end));
      off = end;
      assert.ok(up.processedMs >= prev.processedMs);
      const now = turnsOf(up.segments);
      for (const [t0, t1, spk] of turnsOf(prev.segments)) {
        if (t1 === prev.processedMs)
          assert.ok(now.some(([a, b, s]) => s === spk && a === t0 && b >= t1), "open turn only extends");
        else assert.ok(now.some(([a, b, s]) => s === spk && a === t0 && b === t1), "closed turn is final");
      }
      prev = up;
    }
    assert.ok(prev.processedMs > 0);
    const last = await stream.flush();
    assert.deepEqual(turnsOf(last.segments), ref);
    assert.equal(last.processedMs, Math.floor((pcm.length * 1000) / 16000));
    await assert.rejects(() => stream.feed(pcm.subarray(0, 160)), InvalidArgument);
    await assert.rejects(() => stream.flush(), InvalidArgument);
    d.dispose();
  } finally {
    m.dispose();
  }
});

modelTest("rejected input keeps a diarize stream; bad chunks reject, never throw", SORTFORMER_MODEL, async () => {
  const m = await TranscribeModel.load(SORTFORMER_MODEL, { backend: "cpu" });
  try {
    const pcm = mix();
    const d = m.createDiarizeSession();
    const ref = turnsOf(await d.run(pcm, { family: HIGH }));
    const stream = await d.stream({ family: HIGH });
    const half = Math.floor(pcm.length / 2);
    const up = await stream.feed(pcm.subarray(0, half));
    await assert.rejects(() => stream.feed(new Float32Array(16).fill(NaN)), InvalidArgument);
    await assert.rejects(() => stream.feed(new Float32Array(16).fill(Infinity)), InvalidArgument);
    const bad = stream.feed("not audio"); // a promise, not a synchronous throw
    assert.ok(bad instanceof Promise);
    await assert.rejects(bad);
    // A run rejected before it reaches the model does not end the stream.
    await assert.rejects(() => d.run(new Float32Array(1600).fill(NaN), { family: HIGH }), InvalidArgument);
    assert.equal((await stream.feed(new Float32Array(0))).processedMs, up.processedMs);
    await stream.feed(pcm.subarray(half));
    assert.deepEqual(turnsOf((await stream.flush()).segments), ref);
    d.dispose();
  } finally {
    m.dispose();
  }
});

modelTest("abort, a newer stream, a run and asyncDispose end a diarize stream", SORTFORMER_MODEL, async () => {
  const m = await TranscribeModel.load(SORTFORMER_MODEL, { backend: "cpu" });
  try {
    const pcm = mix();
    const d = m.createDiarizeSession();
    const stream = await d.stream({ family: HIGH });
    await stream.feed(pcm.subarray(0, 16000));
    const ac = new AbortController();
    ac.abort();
    await assert.rejects(() => stream.feed(pcm.subarray(16000, 32000), { signal: ac.signal }), Aborted);
    await assert.rejects(() => stream.feed(pcm.subarray(0, 160)), InvalidArgument);

    const older = await d.stream({ family: HIGH });
    const newer = await d.stream({ family: HIGH });
    await assert.rejects(() => older.feed(pcm.subarray(0, 160)), /has ended/);
    await older.reset(); // does not touch the newer stream
    assert.ok((await newer.feed(pcm)).processedMs > 0);
    await d.run(pcm, { family: HIGH });
    await assert.rejects(() => newer.feed(pcm.subarray(0, 160)), /has ended/);

    const disposed = await d.stream({ family: HIGH });
    await disposed.feed(pcm);
    await disposed[Symbol.asyncDispose]();
    await assert.rejects(() => disposed.feed(pcm.subarray(0, 160)), InvalidArgument);
    d.dispose();
  } finally {
    m.dispose();
  }
});

modelTest("nemotron3_diar serves diarize, honors its preset and streams", NEMOTRON3_DIAR_MODEL, async () => {
  const m = await TranscribeModel.load(NEMOTRON3_DIAR_MODEL, { backend: "cpu" });
  try {
    assert.deepEqual(m.roles, ["diarize"]);
    assert.deepEqual(m.diarizeInfo, { sampleRate: 16000, maxSpeakers: 8, supportsStreaming: true });
    assert.equal(m.accepts({ kind: "nemotron3_diar_diarize" }), true);
    assert.equal(m.accepts({ kind: "sortformer_diarize" }), false);
    const d = m.createDiarizeSession();
    const pcm = mix();
    const rows = await d.run(pcm, { family: { kind: "nemotron3_diar_diarize", preset: "low_latency" } });
    assert.ok(rows.length > 0);
    await assert.rejects(
      () => d.run(pcm, { family: { kind: "nemotron3_diar_diarize", preset: "high_latency" } }),
      (e) => e instanceof TranscribeError && /invalid nemotron3_diar preset/.test(e.message),
    );
    // Stream in odd pieces at the cheapest live preset; flush equals the run.
    const LOW = { kind: "nemotron3_diar_diarize", preset: "low_latency" };
    const clip = pcm.subarray(0, 16000 * 20);
    const ref = turnsOf(await d.run(clip, { family: LOW }));
    const stream = await d.stream({ family: LOW });
    for (let off = 0; off < clip.length; off += 2768) await stream.feed(clip.subarray(off, off + 2768));
    assert.deepEqual(turnsOf((await stream.flush()).segments), ref);
    d.dispose();
  } finally {
    m.dispose();
  }
});
