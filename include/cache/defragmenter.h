#pragma once
/// kv-cache-conductor  –  online GPU memory defragmenter
/// ═══════════════════════════════════════════════════════════════

#include "cache/types.h"
#include "cache/block_allocator.h"
#include <cuda_runtime.h>
#include <memory>
#include <vector>

namespace kvc {

/// Compacts scattered free blocks into contiguous regions by
/// moving occupied blocks toward the low end of the pool.
/// Runs on a dedicated CUDA stream to minimize interference.
class Defragmenter {
public:
    explicit Defragmenter(std::shared_ptr<BlockAllocator> allocator);
    ~Defragmenter();

    /// Run one defragmentation pass.
    /// Returns stats about what was moved.
    /// Must be called with exclusive access to the block pool
    /// (sequences paused or in a safe point).
    DefragStats run(cudaStream_t stream);

    /// Check if defrag would be beneficial
    bool should_defrag(double threshold = 0.30) const;

private:
    std::shared_ptr<BlockAllocator> allocator_;

    // staging buffer for block moves
    void*  staging_buffer_ = nullptr;
    size_t staging_size_   = 0;

    // Build a compaction plan: returns (src, dst) pairs of block indices
    struct MovePlan {
        std::vector<uint32_t> src;
        std::vector<uint32_t> dst;
    };
    MovePlan build_plan() const;
};

}  // namespace kvc