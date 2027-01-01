// linear_batch.h - y[v] = bias + matrix * x[v] for several vectors in one pass
// over the matrix, for the beam search.
//
// Every output is summed in the order the decoders' scalar linear() uses (eight
// partial sums, then bias, partial sums and tail), so on a given build the
// blocking changes speed, not values. Builds that contract multiply-add differently
// for vector types (x86 with -march=native) may differ in the last bits.
#pragma once

#include <cstddef>
#include <cstring>

namespace transcribe::tinyasr {
namespace kernel {

#if defined(__GNUC__) || defined(__clang__)
typedef float Lanes __attribute__((vector_size(16)));

inline void load(Lanes & out, const float * p) {
    std::memcpy(&out, p, sizeof(out));
}

inline void multiply_add(Lanes & sum, const Lanes & a, const Lanes & b) {
    sum += a * b;
}
#else
struct Lanes {
    float v[4];

    float operator[](int k) const { return v[k]; }
};

inline void load(Lanes & out, const float * p) {
    std::memcpy(out.v, p, sizeof(out.v));
}

inline void multiply_add(Lanes & sum, const Lanes & a, const Lanes & b) {
    for (int k = 0; k < 4; ++k) {
        sum.v[k] += a.v[k] * b.v[k];
    }
}
#endif

// Rows [first, first + R) against V vectors.
template <int R, int V>
void block(const float * matrix, const float * bias, const float * const * x, float * const * y, int first, int cols) {
    Lanes low[R][V]  = {};
    Lanes high[R][V] = {};
    int   j          = 0;
    for (; j + 8 <= cols; j += 8) {
        Lanes x_low[V];
        Lanes x_high[V];
        for (int v = 0; v < V; ++v) {
            load(x_low[v], x[v] + j);
            load(x_high[v], x[v] + j + 4);
        }
        for (int r = 0; r < R; ++r) {
            const float * row = matrix + static_cast<size_t>(first + r) * cols + j;
            Lanes         row_low;
            Lanes         row_high;
            load(row_low, row);
            load(row_high, row + 4);
            for (int v = 0; v < V; ++v) {
                multiply_add(low[r][v], row_low, x_low[v]);
                multiply_add(high[r][v], row_high, x_high[v]);
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        const float * row = matrix + static_cast<size_t>(first + r) * cols;
        for (int v = 0; v < V; ++v) {
            float value = bias ? bias[first + r] : 0.0f;
            for (int k = 0; k < 4; ++k) {
                value += low[r][v][k];
            }
            for (int k = 0; k < 4; ++k) {
                value += high[r][v][k];
            }
            for (int t = j; t < cols; ++t) {
                value += row[t] * x[v][t];
            }
            y[v][first + r] = value;
        }
    }
}

template <int R, int V>
void all_rows(const float *         matrix,
              const float *         bias,
              const float * const * x,
              float * const *       y,
              int                   rows,
              int                   cols) {
    int i = 0;
    for (; i + R <= rows; i += R) {
        block<R, V>(matrix, bias, x, y, i, cols);
    }
    for (; i < rows; ++i) {
        block<1, V>(matrix, bias, x, y, i, cols);
    }
}

}  // namespace kernel

// matrix is [rows, cols] row-major, x[v] has cols values, y[v] rows values and
// bias rows values or is null. The block shapes keep the accumulators in
// registers: 32 of them on AArch64, 16 assumed elsewhere.
inline void linear_blocked(const float *         matrix,
                           const float *         bias,
                           const float * const * x,
                           float * const *       y,
                           int                   n,
                           int                   rows,
                           int                   cols) {
    int v = 0;
#if defined(__aarch64__)
    for (; v + 4 <= n; v += 4) {
        kernel::all_rows<2, 4>(matrix, bias, x + v, y + v, rows, cols);
    }
    for (; v + 2 <= n; v += 2) {
        kernel::all_rows<4, 2>(matrix, bias, x + v, y + v, rows, cols);
    }
#else
    for (; v + 2 <= n; v += 2) {
        kernel::all_rows<2, 2>(matrix, bias, x + v, y + v, rows, cols);
    }
#endif
    for (; v < n; ++v) {
        kernel::all_rows<4, 1>(matrix, bias, x + v, y + v, rows, cols);
    }
}

}  // namespace transcribe::tinyasr
