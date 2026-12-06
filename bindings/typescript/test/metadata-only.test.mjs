// { metadataOnly: true } on the toy fixtures: the same introspection as a full
// load, from the whole file and from its GGUF header alone, no backend, and no
// sessions.

import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { modelTest, LANGID_TOY_MODEL, SORTFORMER_MODEL, VAD_TOY_MODEL } from "./common.mjs";
import { TranscribeModel, InvalidArgument } from "../dist/index.js";

const QWEN3_TOY_MODEL = path.resolve(VAD_TOY_MODEL, "../arch_qwen3_asr_minimal.gguf");

// Where a GGUF's tensor data starts: the header (KVs + tensor infos) plus its
// alignment padding. Walks the structure only.
function ggufDataOffset(buf) {
  const v = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 0;
  const u32 = () => ((pos += 4), v.getUint32(pos - 4, true));
  const u64 = () => ((pos += 8), Number(v.getBigUint64(pos - 8, true)));
  const size = { 0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8 };
  const skip = (kind) => {
    if (kind === 8) {
      const n = u64(); // read first: `pos += u64()` would add to the stale pos
      pos += n;
    } else if (kind === 9) {
      const inner = u32();
      const n = u64();
      for (let i = 0; i < n; i++) skip(inner);
    } else pos += size[kind];
  };
  assert.equal(buf.subarray(0, 4).toString("latin1"), "GGUF");
  pos = 8;
  const nTensors = u64();
  const nKv = u64();
  let alignment = 32;
  for (let i = 0; i < nKv; i++) {
    const keyLen = u64();
    const key = buf.subarray(pos, pos + keyLen).toString("utf8");
    pos += keyLen;
    const kind = u32();
    if (key === "general.alignment" && kind === 4) alignment = u32();
    else skip(kind);
  }
  for (let i = 0; i < nTensors; i++) {
    const nameLen = u64();
    pos += nameLen;
    const nDims = u32();
    pos += 8 * nDims + 4 + 8;
  }
  return Math.ceil(pos / alignment) * alignment;
}

function headerOnly(src, stem) {
  const buf = fs.readFileSync(src);
  const end = ggufDataOffset(buf);
  assert.ok(end < buf.length);
  const dst = path.join(os.tmpdir(), `transcribe_ts_metadata_only_${stem}_${process.pid}.gguf`);
  fs.writeFileSync(dst, buf.subarray(0, end));
  return dst;
}

const describe = (m) => ({ arch: m.arch, variant: m.variant, roles: m.roles });

modelTest("metadataOnly: ASR capabilities match a full load", QWEN3_TOY_MODEL, async () => {
  const full = await TranscribeModel.load(QWEN3_TOY_MODEL, { backend: "cpu" });
  const want = { ...describe(full), caps: full.capabilities };
  assert.notEqual(full.backend, "");
  full.dispose();

  const header = headerOnly(QWEN3_TOY_MODEL, "qwen3_asr");
  try {
    for (const p of [QWEN3_TOY_MODEL, header]) {
      const m = await TranscribeModel.load(p, { metadataOnly: true });
      try {
        assert.deepEqual({ ...describe(m), caps: m.capabilities }, want);
        assert.equal(m.backend, "");
        assert.throws(() => m.createSession(), InvalidArgument);
      } finally {
        m.dispose();
      }
    }
    // A full load needs the tensor data the header-only file lacks.
    await assert.rejects(TranscribeModel.load(header, { backend: "cpu" }));
  } finally {
    fs.rmSync(header, { force: true });
  }
});

modelTest("metadataOnly: VAD info from the header alone", VAD_TOY_MODEL, async () => {
  const full = await TranscribeModel.load(VAD_TOY_MODEL, { backend: "cpu" });
  const want = { ...describe(full), info: full.vadInfo };
  full.dispose();
  const header = headerOnly(VAD_TOY_MODEL, "silero_vad");
  try {
    const m = await TranscribeModel.load(header, { metadataOnly: true });
    try {
      assert.deepEqual({ ...describe(m), info: m.vadInfo }, want);
      assert.throws(() => m.createVadSession(), InvalidArgument);
    } finally {
      m.dispose();
    }
  } finally {
    fs.rmSync(header, { force: true });
  }
});

modelTest("metadataOnly: LANGID info and labels match a full load", LANGID_TOY_MODEL, async () => {
  const full = await TranscribeModel.load(LANGID_TOY_MODEL, { backend: "cpu" });
  const want = { info: full.langidInfo, labels: full.langidLabels };
  full.dispose();
  const m = await TranscribeModel.load(LANGID_TOY_MODEL, { metadataOnly: true });
  try {
    assert.deepEqual({ info: m.langidInfo, labels: m.langidLabels }, want);
    assert.throws(() => m.createLangIdSession(), InvalidArgument);
  } finally {
    m.dispose();
  }
});

// Skips without TRANSCRIBE_SMOKE_SORTFORMER_MODEL. No diarize session, so no
// diarize stream either.
modelTest("metadataOnly: DIARIZE info matches a full load", SORTFORMER_MODEL, async () => {
  const full = await TranscribeModel.load(SORTFORMER_MODEL, { backend: "cpu" });
  const want = { roles: full.roles, info: full.diarizeInfo };
  full.dispose();
  const header = headerOnly(SORTFORMER_MODEL, "sortformer");
  try {
    const m = await TranscribeModel.load(header, { metadataOnly: true });
    try {
      assert.deepEqual({ roles: m.roles, info: m.diarizeInfo }, want);
      assert.equal(m.diarizeInfo.supportsStreaming, true);
      assert.throws(() => m.createDiarizeSession(), InvalidArgument);
    } finally {
      m.dispose();
    }
  } finally {
    fs.rmSync(header, { force: true });
  }
});
