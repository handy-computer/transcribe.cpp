// arch/gigaam/stream.cpp - GigaAM-v4 streaming geometry and cache helpers.

#include "stream.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace transcribe::gigaam {

int stream_ready_frames(int pending, int new_frames, int chunk, bool final, int * remaining) {
    const int total = std::max(0, pending) + std::max(0, new_frames);
    int       ready = total;
    if (!final) {
        ready = chunk > 0 ? total / chunk * chunk : 0;
    }
    if (remaining != nullptr) {
        *remaining = total - ready;
    }
    return ready;
}

void stream_attn_bias_f32(float *       out,
                          int           n_q,
                          int           n_keys,
                          int64_t       position,
                          int           ds,
                          int           n_past,
                          int           n_past_valid,
                          int           n_valid,
                          StreamContext geom) {
    const float   masked = -std::numeric_limits<float>::infinity();
    const int64_t base   = position - static_cast<int64_t>(n_past) * ds;
    for (int q = 0; q < n_q; ++q) {
        const int64_t q_abs = position + static_cast<int64_t>(q) * ds;
        float *       row   = out + static_cast<size_t>(q) * n_keys;
        bool          any   = false;
        for (int k = 0; k < n_keys; ++k) {
            const int64_t k_abs      = base + static_cast<int64_t>(k) * ds;
            // Past keys count only in the valid tail of the cache; current
            // keys only up to the valid frame count.
            const bool    valid      = k >= n_past - n_past_valid && k < n_past + n_valid;
            // Same chunk (chunk alignment over absolute frames) or within the
            // left band behind the query. The reference's window is [left, 0];
            // a non-positive chunk means full attention (no chunk rule, no
            // band), as the reference's _attention_mask returns all-ones.
            const bool    same_chunk = geom.chunk > 0 && q_abs / geom.chunk == k_abs / geom.chunk;
            const bool    band       = k_abs <= q_abs && k_abs >= q_abs - geom.left;
            const bool    open       = geom.chunk <= 0 || same_chunk || band;
            const bool    usable     = valid && open;
            row[k]                   = usable ? 0.0f : masked;
            any                      = any || usable;
        }
        // A query with no usable key (a feed with zero valid frames) must
        // still produce a finite row: an all -INF softmax is NaN, and the
        // conv mean would spread it to the valid frames. The reference opens
        // all-masked rows the same way.
        if (!any && n_keys > 0) {
            row[0] = 0.0f;
        }
    }
}

void stream_cache_roll_f32(float * dst, int dst_rows, const float * src, int src_rows, int rows, int row_elems) {
    if (dst == nullptr || src == nullptr || dst_rows <= 0 || src_rows <= 0 || row_elems <= 0) {
        return;
    }
    rows               = std::min(rows, std::min(src_rows, dst_rows));
    rows               = std::max(rows, 0);
    const size_t elems = static_cast<size_t>(row_elems);
    const size_t zero  = static_cast<size_t>(dst_rows - rows) * elems;
    std::memset(dst, 0, zero * sizeof(float));
    std::memcpy(dst + zero, src + static_cast<size_t>(src_rows - rows) * elems,
                static_cast<size_t>(rows) * elems * sizeof(float));
}

void StreamMelBuffer::reset(int n_mels) {
    data.clear();
    mels   = n_mels;
    cap    = 0;
    start  = 0;
    frames = 0;
}

bool StreamMelBuffer::append(const float * band_major, int n) {
    if (n < 0 || mels <= 0) {
        return false;
    }
    if (n == 0) {
        return true;
    }
    // One base for the grow and the write: move the pending frames to the
    // front before every append.
    if (start > 0) {
        for (int m = 0; m < mels; ++m) {
            std::memmove(data.data() + static_cast<size_t>(m) * cap, data.data() + static_cast<size_t>(m) * cap + start,
                         static_cast<size_t>(frames) * sizeof(float));
        }
        start = 0;
    }
    if (frames + n > cap) {
        int next_cap = cap > 0 ? cap : 16;
        while (next_cap < frames + n) {
            next_cap *= 2;
        }
        std::vector<float> next(static_cast<size_t>(mels) * next_cap, 0.0f);
        for (int m = 0; m < mels; ++m) {
            std::memcpy(next.data() + static_cast<size_t>(m) * next_cap, data.data() + static_cast<size_t>(m) * cap,
                        static_cast<size_t>(frames) * sizeof(float));
        }
        data.swap(next);
        cap = next_cap;
    }
    for (int m = 0; m < mels; ++m) {
        std::memcpy(data.data() + static_cast<size_t>(m) * cap + frames, band_major + static_cast<size_t>(m) * n,
                    static_cast<size_t>(n) * sizeof(float));
    }
    frames += n;
    return true;
}

void StreamMelBuffer::pop(float * out, int n, int out_stride) {
    if (n <= 0) {
        return;
    }
    n                = std::min(n, frames);
    const int stride = out_stride > 0 ? out_stride : n;
    for (int m = 0; m < mels; ++m) {
        std::memcpy(out + static_cast<size_t>(m) * stride, data.data() + static_cast<size_t>(m) * cap + start,
                    static_cast<size_t>(n) * sizeof(float));
    }
    start += n;
    frames -= n;
    if (frames == 0) {
        start = 0;
    }
}

}  // namespace transcribe::gigaam
