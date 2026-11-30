// arch/kroko/position.h - shared Zipformer2 relative-position table.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace transcribe::kroko {

inline std::vector<float> relative_position(int64_t seq, int64_t pos_dim) {
    constexpr float    pi  = 3.14159265358979323846F;
    const int64_t      len = 2 * seq - 1;
    std::vector<float> out(size_t(len * pos_dim), 0.0F);
    const float        compression  = std::sqrt(float(pos_dim));
    const float        length_scale = float(pos_dim) / (2.0F * pi);
    for (int64_t row = 0; row < len; ++row) {
        float x          = float(row - (seq - 1));
        float sign       = x < 0 ? -1.0F : (x > 0 ? 1.0F : 0.0F);
        float compressed = compression * sign * (std::log(std::fabs(x) + compression) - std::log(compression));
        float angle      = std::atan(compressed / length_scale);
        for (int64_t d = 0; d < pos_dim / 2; ++d) {
            float f                                = float(d + 1);
            out[size_t(row * pos_dim + 2 * d)]     = std::cos(angle * f);
            out[size_t(row * pos_dim + 2 * d + 1)] = std::sin(angle * f);
        }
        out[size_t(row * pos_dim + pos_dim - 1)] = 1.0F;
    }
    return out;
}

}  // namespace transcribe::kroko
