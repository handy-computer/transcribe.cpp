// arch/gigaam/stream.h - GigaAM-v4 streaming geometry and cache helpers.
//
// Host-side pieces of the chunked streaming encoder: how many frames a feed
// consumes, the band attention mask the reference builds per stage, and the
// cache roll. The graph side lives in encoder.cpp.

#pragma once

#include <cstdint>
#include <vector>

namespace transcribe::gigaam {

// Streaming preset from the GGUF hparams: the future context selects the feed
// length in frontend frames (40 ms each), the left context bounds attention.
struct StreamContext {
    int chunk = 0;  // frontend frames per feed (4, 8 or 16)
    int left  = 0;  // left attention context, frontend frames
};

// Frames to process from `pending + new_frames` buffered frontend frames.
// While the stream is open only whole chunks are processed; the final feed
// takes everything. `remaining` receives the frames left for the next feed.
int stream_ready_frames(int pending, int new_frames, int chunk, bool final, int * remaining);

// Additive attention bias over one stage's keys, ggml layout ne=[n_keys,
// n_queries] (element (k, q) at q * n_keys + k). A query frame attends a key
// when both fall in the same `chunk` of absolute frontend frames, or the key
// is within `geom.left` frames behind the query (the reference's window is
// [left, 0]); invalid keys -- outside the valid tail of the past cache or past
// the current valid frames -- never attend. Allowed cells are 0, masked cells
// are -INF.
//
// `position` is the absolute frontend frame of the first query of this feed,
// `ds` the stage downsampling (both query and key positions are spaced `ds`),
// `n_past` the cache length in stage frames and `n_past_valid` the valid tail
// of that cache. A query with no usable key gets its first cell opened so the
// row stays finite.
void stream_attn_bias_f32(float *       out,
                          int           n_q,
                          int           n_keys,
                          int64_t       position,
                          int           ds,
                          int           n_past,
                          int           n_past_valid,
                          int           n_valid,
                          StreamContext geom);

// Copy the last `rows` rows of a [row_elems, src_rows] buffer into the tail of
// a [row_elems, dst_rows] cache and zero the rows in front of it. `rows` is
// clamped to both sizes. Used by the streaming session driver when it carries
// the caches between feeds.
void stream_cache_roll_f32(float * dst, int dst_rows, const float * src, int src_rows, int rows, int row_elems);

// Band-major streaming mel buffer. Pending frames live at
// [start, start + frames) inside a [mels, cap] allocation; append() and pop()
// always use that one base, so a caller may interleave them with arbitrary
// batch sizes. Frames are [mels, n] band-major, the layout ggml's
// ne=[frames, mels] tensor reads.
struct StreamMelBuffer {
    std::vector<float> data;
    int                mels   = 0;
    int                cap    = 0;
    int                start  = 0;
    int                frames = 0;

    void reset(int n_mels);
    // Append `n` frames. Returns false only on invalid arguments.
    bool append(const float * band_major, int n);
    // Copy and drop the first `n` frames into `out` (band-major, row stride
    // `out_stride`). `n` is clamped to the pending count.
    void pop(float * out, int n, int out_stride);
};

}  // namespace transcribe::gigaam
