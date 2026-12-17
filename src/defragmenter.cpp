/// kv-cache-conductor  –  online GPU memory defragmenter
/// ═══════════════════════════════════════════════════════════════

#include "cache/defragmenter.h"
#include "cuda/cache_kernels.h"

#include <algorithm>
#include <chrono>

namespace kvc {

Defragmenter::Defragmenter(std::shared_ptr<BlockAllocator> allocator)
    : allocator_(std::move(allocator))
{
    // Pre-allocate a staging buffer for block moves.
    // Size it to handle moving up to 10% of blocks in one pass.
    uint32_t staging_blocks = std::max(1u, allocator_->total_blocks() / 10);
    staging_size_ = staging_blocks * allocator_->block_bytes();

    cudaError_t err = cudaMalloc(&staging_buffer_, staging_size_);
    if (err != cudaSuccess) {
        // Fallback: smaller staging
        staging_blocks = 1;
        staging_size_ = allocator_->block_bytes();
        cudaMalloc(&staging_buffer_, staging_size_);
    }
}

Defragmenter::~Defragmenter() {
    if (staging_buffer_) {
        cudaFree(staging_buffer_);
    }
}

bool Defragmenter::should_defrag(double threshold) const {
    return allocator_->fragmentation_ratio() > threshold;
}

Defragmenter::MovePlan Defragmenter::build_plan() const {
    MovePlan plan;
    uint32_t total = allocator_->total_blocks();

    // Simple compaction strategy:
    // Scan from both ends. When we find a free block on the left
    // and an occupied block on the right, plan a move right→left.
    // This pushes all occupied blocks to the low end of the pool.

    uint32_t left = 0;
    uint32_t right = total - 1;

    while (left < right) {
        // Find next free block from left
        while (left < right && allocator_->meta(left).ref_count > 0) left++;
        // Find next occupied block from right
        while (left < right && allocator_->meta(right).ref_count == 0) right--;

        if (left < right) {
            plan.src.push_back(right);
            plan.dst.push_back(left);
            left++;
            right--;
        }
    }

    return plan;
}

DefragStats Defragmenter::run(cudaStream_t stream) {
    auto start = std::chrono::steady_clock::now();

    DefragStats stats;
    stats.fragmentation_before = allocator_->fragmentation_ratio();

    auto plan = build_plan();
    if (plan.src.empty()) {
        stats.fragmentation_after = stats.fragmentation_before;
        return stats;
    }

    // Limit to staging buffer capacity
    uint32_t max_moves = static_cast<uint32_t>(staging_size_ / allocator_->block_bytes());
    uint32_t move_count = std::min(static_cast<uint32_t>(plan.src.size()), max_moves);

    // Upload src/dst index arrays to device
    uint32_t* d_src = nullptr;
    uint32_t* d_dst = nullptr;
    cudaMalloc(&d_src, move_count * sizeof(uint32_t));
    cudaMalloc(&d_dst, move_count * sizeof(uint32_t));
    cudaMemcpyAsync(d_src, plan.src.data(), move_count * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_dst, plan.dst.data(), move_count * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, stream);

    // Run GPU compaction
    cuda::launch_compact_blocks(
        allocator_->pool_base(),
        staging_buffer_,
        d_src, d_dst,
        allocator_->block_bytes(),
        move_count,
        stream
    );

    cudaStreamSynchronize(stream);

    // Update metadata on CPU side
    for (uint32_t i = 0; i < move_count; ++i) {
        allocator_->swap_meta(plan.src[i], plan.dst[i]);
    }

    cudaFree(d_src);
    cudaFree(d_dst);

    stats.blocks_moved = move_count;
    stats.bytes_compacted = move_count * allocator_->block_bytes();
    stats.fragmentation_after = allocator_->fragmentation_ratio();

    auto end = std::chrono::steady_clock::now();
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    return stats;
}

}  // namespace kvc