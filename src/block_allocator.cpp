/// kv-cache-conductor  –  GPU block pool allocator
/// ═══════════════════════════════════════════════════════════════

#include "cache/block_allocator.h"
#include "cuda/cache_kernels.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

namespace kvc {

BlockAllocator::BlockAllocator(const Config& cfg)
    : device_id_(cfg.gpu_device_id)
{
    cudaSetDevice(device_id_);

    block_bytes_ = cfg.geometry.block_bytes();
    if (block_bytes_ == 0) {
        throw std::runtime_error("Block size is zero — check geometry");
    }

    // Determine pool size
    size_t pool_size = cfg.pool_size_bytes;
    if (pool_size == 0) {
        size_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(&free_mem, &total_mem);
        pool_size = static_cast<size_t>(free_mem * 0.90);
    }

    // Round down to whole blocks
    total_blocks_ = static_cast<uint32_t>(pool_size / block_bytes_);
    pool_size_ = static_cast<size_t>(total_blocks_) * block_bytes_;

    if (total_blocks_ == 0) {
        throw std::runtime_error("Pool too small for even one block");
    }

    // Allocate GPU memory
    cudaError_t err = cudaMalloc(&pool_, pool_size_);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
    }
    cudaMemset(pool_, 0, pool_size_);

    // Initialize metadata and free list
    metadata_.resize(total_blocks_);
    owner_map_.resize(total_blocks_, 0);
    free_list_.reserve(total_blocks_);

    for (uint32_t i = 0; i < total_blocks_; ++i) {
        metadata_[i].id = i;
        metadata_[i].ref_count = 0;
        metadata_[i].tokens_used = 0;
        metadata_[i].dirty = false;
        free_list_.push_back(i);
    }
}

BlockAllocator::~BlockAllocator() {
    if (pool_) {
        cudaSetDevice(device_id_);
        cudaFree(pool_);
    }
}

std::vector<BlockId> BlockAllocator::allocate(uint32_t count,
                                               AllocStatus& out_status) {
    std::lock_guard<std::mutex> lock(mu_);

    if (count > free_list_.size()) {
        out_status = AllocStatus::kOOM;
        return {};
    }

    std::vector<BlockId> result;
    result.reserve(count);

    for (uint32_t i = 0; i < count; ++i) {
        BlockId id = free_list_.back();
        free_list_.pop_back();
        metadata_[id].ref_count = 1;
        metadata_[id].tokens_used = 0;
        metadata_[id].dirty = false;
        result.push_back(id);
    }

    out_status = AllocStatus::kOk;
    return result;
}

void BlockAllocator::free(const std::vector<BlockId>& blocks) {
    std::lock_guard<std::mutex> lock(mu_);

    for (BlockId id : blocks) {
        assert(id < total_blocks_);
        auto& m = metadata_[id];
        if (m.ref_count == 0) continue;  // already free

        m.ref_count--;
        if (m.ref_count == 0) {
            m.tokens_used = 0;
            m.dirty = false;
            m.last_owner = 0;
            owner_map_[id] = 0;
            free_list_.push_back(id);
        }
    }
}

void BlockAllocator::ref(const std::vector<BlockId>& blocks) {
    std::lock_guard<std::mutex> lock(mu_);
    for (BlockId id : blocks) {
        assert(id < total_blocks_);
        metadata_[id].ref_count++;
    }
}

BlockId BlockAllocator::cow_copy(BlockId block, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mu_);

    assert(block < total_blocks_);
    auto& old_meta = metadata_[block];

    if (old_meta.ref_count <= 1) {
        // No sharing — can write in place
        return block;
    }

    // Need to copy: allocate a new block
    if (free_list_.empty()) {
        return kInvalidBlock;  // OOM
    }

    BlockId new_id = free_list_.back();
    free_list_.pop_back();

    auto& new_meta = metadata_[new_id];
    new_meta.ref_count = 1;
    new_meta.tokens_used = old_meta.tokens_used;
    new_meta.dirty = true;

    // GPU copy
    const void* src = block_ptr(block);
    void* dst = block_ptr(new_id);

    // Direct cudaMemcpyAsync for single block (simpler than kernel for 1 block)
    cudaMemcpyAsync(dst, src, block_bytes_,
                    cudaMemcpyDeviceToDevice, stream);

    // Decrement old ref
    old_meta.ref_count--;

    return new_id;
}

void* BlockAllocator::block_ptr(BlockId id) const {
    assert(id < total_blocks_);
    return static_cast<char*>(pool_) + static_cast<size_t>(id) * block_bytes_;
}

uint32_t BlockAllocator::ref_count(BlockId id) const {
    std::lock_guard<std::mutex> lock(mu_);
    return metadata_[id].ref_count;
}

const BlockMeta& BlockAllocator::meta(BlockId id) const {
    return metadata_[id];
}

PressureLevel BlockAllocator::pressure() const {
    std::lock_guard<std::mutex> lock(mu_);
    double utilization = 1.0 - static_cast<double>(free_list_.size()) / total_blocks_;

    if (utilization > 0.90) return PressureLevel::kCritical;
    if (utilization > 0.75) return PressureLevel::kHigh;
    if (utilization > 0.50) return PressureLevel::kMedium;
    return PressureLevel::kLow;
}

double BlockAllocator::fragmentation_ratio() const {
    std::lock_guard<std::mutex> lock(mu_);

    uint32_t total_free = static_cast<uint32_t>(free_list_.size());
    if (total_free == 0) return 0.0;

    // Find longest contiguous free run
    uint32_t max_run = 0;
    uint32_t current_run = 0;
    for (uint32_t i = 0; i < total_blocks_; ++i) {
        if (metadata_[i].ref_count == 0) {
            current_run++;
            if (current_run > max_run) max_run = current_run;
        } else {
            current_run = 0;
        }
    }

    return 1.0 - static_cast<double>(max_run) / total_free;
}

void BlockAllocator::swap_meta(BlockId a, BlockId b) {
    std::lock_guard<std::mutex> lock(mu_);
    std::swap(metadata_[a], metadata_[b]);
    // Fix IDs
    metadata_[a].id = a;
    metadata_[b].id = b;
    std::swap(owner_map_[a], owner_map_[b]);
}

}  // namespace kvc