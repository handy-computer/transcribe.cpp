#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace transcribe::tinyasr {

// Collects tensor reads and runs them as one backend transfer. On a GPU every
// separate ggml_backend_tensor_get is a submission of its own, and streaming
// state is a few hundred tensors per chunk.
class ReadBatch {
  public:
    void add(const ggml_tensor * tensor, void * dst, size_t offset, size_t size) {
        tensors_.push_back(tensor);
        dst_.push_back(dst);
        offsets_.push_back(offset);
        sizes_.push_back(size);
        positions_.push_back(total_);
        total_ += size;
    }

    void run() {
        std::vector<uint8_t> staging(total_);
        ggml_backend_tensor_get_n(tensors_.data(), staging.data(), offsets_.data(), sizes_.data(), positions_.data(),
                                  tensors_.size());
        for (size_t i = 0; i < tensors_.size(); ++i) {
            std::memcpy(dst_[i], staging.data() + positions_[i], sizes_[i]);
        }
    }

  private:
    std::vector<const ggml_tensor *> tensors_;
    std::vector<void *>              dst_;
    std::vector<size_t>              offsets_;
    std::vector<size_t>              sizes_;
    std::vector<size_t>              positions_;
    size_t                           total_ = 0;
};

}  // namespace transcribe::tinyasr
