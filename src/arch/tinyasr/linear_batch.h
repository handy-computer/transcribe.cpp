// linear_batch.h - y[v] = bias + matrix * x[v] for several vectors in one pass
// over the matrix, for the beam search.
//
// Every output is summed in the order the decoders' scalar linear() uses (eight
// partial sums, then bias, partial sums and tail), so on a given build the
// blocking changes speed, not values. Builds that contract multiply-add differently
// for vector types (x86 with -march=native) may differ in the last bits.
// Each output row is independent, so a RowPool can split the rows over threads
// without changing any value.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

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
void row_range(const float *         matrix,
               const float *         bias,
               const float * const * x,
               float * const *       y,
               int                   first,
               int                   last,
               int                   cols) {
    int i = first;
    for (; i + R <= last; i += R) {
        block<R, V>(matrix, bias, x, y, i, cols);
    }
    for (; i < last; ++i) {
        block<1, V>(matrix, bias, x, y, i, cols);
    }
}

// Rows [first, last) against all n vectors. The block shapes keep the
// accumulators in registers: 32 of them on AArch64, 16 assumed elsewhere.
inline void vector_groups(const float *         matrix,
                          const float *         bias,
                          const float * const * x,
                          float * const *       y,
                          int                   n,
                          int                   first,
                          int                   last,
                          int                   cols) {
    int v = 0;
#if defined(__aarch64__)
    for (; v + 4 <= n; v += 4) {
        row_range<2, 4>(matrix, bias, x + v, y + v, first, last, cols);
    }
    for (; v + 2 <= n; v += 2) {
        row_range<4, 2>(matrix, bias, x + v, y + v, first, last, cols);
    }
#else
    for (; v + 2 <= n; v += 2) {
        row_range<2, 2>(matrix, bias, x + v, y + v, first, last, cols);
    }
#endif
    for (; v < n; ++v) {
        row_range<4, 1>(matrix, bias, x + v, y + v, first, last, cols);
    }
}

}  // namespace kernel

// Worker threads that live for one beam decode. run() is a fork-join: the
// products are tens of microseconds and follow each other closely, so a worker
// yields for a while before it sleeps.
class RowPool {
  public:
    // threads counts the calling thread. A failed launch leaves fewer workers.
    explicit RowPool(int threads) {
        for (int t = 1; t < threads; ++t) {
            try {
                workers_.emplace_back([this] { work(); });
            } catch (const std::system_error &) {
                break;
            }
        }
    }

    ~RowPool() {
        stop_ = true;
        start();
        for (std::thread & worker : workers_) {
            worker.join();
        }
    }

    RowPool(const RowPool &)             = delete;
    RowPool & operator=(const RowPool &) = delete;

    int threads() const { return static_cast<int>(workers_.size()) + 1; }

    // Calls task() on every thread and returns when all have. task must not throw.
    template <class Task> void run(const Task & task) {
        task_ = &task;
        call_ = [](const void * t) {
            (*static_cast<const Task *>(t))();
        };
        busy_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
        start();
        task();
        while (busy_.load(std::memory_order_acquire) != 0) {
            std::this_thread::yield();
        }
    }

  private:
    static constexpr int k_yields = 2000;

    void start() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            generation_.fetch_add(1, std::memory_order_release);
        }
        wake_.notify_all();
    }

    void work() {
        for (uint64_t seen = 0;; ++seen) {
            for (int i = 0; i < k_yields && generation_.load(std::memory_order_acquire) == seen; ++i) {
                std::this_thread::yield();
            }
            if (generation_.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return generation_.load(std::memory_order_acquire) != seen; });
            }
            if (stop_) {
                return;
            }
            call_(task_);
            busy_.fetch_sub(1, std::memory_order_release);
        }
    }

    std::vector<std::thread> workers_;
    std::mutex               mutex_;
    std::condition_variable  wake_;
    std::atomic<uint64_t>    generation_{ 0 };
    std::atomic<int>         busy_{ 0 };
    std::atomic<bool>        stop_{ false };
    const void *             task_ = nullptr;
    void (*call_)(const void *)    = nullptr;
};

// matrix is [rows, cols] row-major, x[v] has cols values, y[v] rows values and
// bias rows values or is null.
inline void linear_blocked(const float *         matrix,
                           const float *         bias,
                           const float * const * x,
                           float * const *       y,
                           int                   n,
                           int                   rows,
                           int                   cols,
                           RowPool *             pool = nullptr) {
    // Below this many multiply-adds, waking the workers costs more than it saves.
    constexpr size_t k_min_parallel = 100000;
    if (!pool || pool->threads() == 1 || static_cast<size_t>(rows) * cols * n < k_min_parallel) {
        kernel::vector_groups(matrix, bias, x, y, n, 0, rows, cols);
        return;
    }
    // Threads take chunks as they finish them, so a slow or busy core does less.
    const int        chunk = std::max(1, rows / (pool->threads() * 8) / 16) * 16;
    std::atomic<int> next{ 0 };
    pool->run([&] {
        for (int first = next.fetch_add(chunk); first < rows; first = next.fetch_add(chunk)) {
            kernel::vector_groups(matrix, bias, x, y, n, first, std::min(rows, first + chunk), cols);
        }
    });
}

}  // namespace transcribe::tinyasr
