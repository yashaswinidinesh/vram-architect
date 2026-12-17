#pragma once
/// kv-cache-conductor  –  GPU block pool allocator with CoW support
/// ═══════════════════════════════════════════════════════════════

#include "cache/types.h"
#include <cuda_runtime.h>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace kvc {

/// Manages a contiguous GPU memory pool divided into fixed-size blocks.
/// Supports reference-counted sharing (copy-on-write) across sequences.
class BlockAllocator {
public:
    struct Config {
        size_t   pool_size_bytes  = 0;    // 0 → auto (90% of free GPU memory)
        uint32_t gpu_device_id   = 0;
        BlockGeometry geometry;
    };

    explicit BlockAllocator(const Config& cfg);
    ~BlockAllocator();

    // non-copyable, non-movable (owns GPU memory)
    BlockAllocator(const BlockAllocator&) = delete;
    BlockAllocator& operator=(const BlockAllocator&) = delete;

    /// Allocate `count` free blocks. Returns block IDs.
    /// If not enough free blocks, returns empty + sets `out_status`.
    std::vector<BlockId> allocate(uint32_t count, AllocStatus& out_status);

    /// Free blocks, decrementing ref counts. Blocks with ref_count=0
    /// return to the free pool.
    void free(const std::vector<BlockId>& blocks);

    /// Increment ref count on blocks (for CoW sharing).
    void ref(const std::vector<BlockId>& blocks);

    /// Copy-on-write: if block has ref_count > 1, allocate a new block,
    /// copy contents, decrement old ref, return new block ID.
    /// If ref_count == 1, returns the same block (no copy needed).
    BlockId cow_copy(BlockId block, cudaStream_t stream);

    /// Get the device pointer for a block.
    void* block_ptr(BlockId id) const;

    /// Get the base pointer of the entire pool (for defrag).
    void* pool_base() const { return pool_; }

    /// Query
    uint32_t total_blocks() const { return total_blocks_; }
    uint32_t free_count()   const { return static_cast<uint32_t>(free_list_.size()); }
    uint32_t used_count()   const { return total_blocks_ - free_count(); }

    uint32_t ref_count(BlockId id) const;
    const BlockMeta& meta(BlockId id) const;

    size_t block_bytes() const { return block_bytes_; }

    /// Pressure level based on utilization
    PressureLevel pressure() const;

    /// Fragmentation ratio (computed on CPU — iterates block metadata)
    double fragmentation_ratio() const;

    /// For defrag: swap metadata of two blocks after GPU move
    void swap_meta(BlockId a, BlockId b);

private:
    void*                pool_ = nullptr;
    size_t               pool_size_ = 0;
    size_t               block_bytes_ = 0;
    uint32_t             total_blocks_ = 0;

    std::vector<BlockMeta>  metadata_;
    std::vector<BlockId>    free_list_;
    std::vector<uint64_t>   owner_map_;  // block → owning SeqId (0 = free)

    mutable std::mutex mu_;

    int device_id_ = 0;
};

}  // namespace kvc