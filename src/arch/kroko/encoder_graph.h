// arch/kroko/encoder_graph.h - backend graph encoder entry point.
#pragma once

#include "kroko.h"

#include <vector>

namespace transcribe::kroko {

// Backend graph path for CPU_ACCEL and GPU requests. Input and output are
// host F32 buffers; weights remain in their loaded backend storage.
std::vector<float> encode_graph(const Model &              m,
                                const std::vector<float> & fbank,
                                int64_t &                  out_frames,
                                Session &                  session,
                                int                        threads);

}  // namespace transcribe::kroko
