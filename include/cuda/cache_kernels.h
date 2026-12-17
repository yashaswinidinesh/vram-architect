#pragma once
/// kv-cache-conductor  –  CUDA kernel interfaces for block operations
/// ═══════════════════════════════════════════════════════════════

#include <cstdint>
#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace kvc {
namespace cuda {

// ── Block copy ───────────────────────────────────────────────
// Copy N blocks from src_ptrs[i] → dst_ptrs[i].
// Each block is `block_bytes` long.
// Runs asynchronously on `stream`.
void launch_block_copy(
    const void** src_ptrs,      // device array of src pointers
    void**       dst_ptrs,      // device array of dst pointers
    size_t       block_bytes,   // bytes per block
    uint32_t     num_blocks,    // number of blocks to copy
    cudaStream_t stream
);

// ── Block zero ───────────────────────────────────────────────
// Zero out blocks at dst_ptrs[0..num_blocks-1].
void launch_block_zero(
    void**       dst_ptrs,
    size_t       block_bytes,
    uint32_t     num_blocks,
    cudaStream_t stream
);

// ── Scatter KV tokens ────────────────────────────────────────
// Write new KV pairs into their target blocks.
// For each token i, writes K and V at:
//   block_ptrs[block_indices[i]] + token_offsets[i] * kv_stride
//
// kv_stride = 2 * head_dim * sizeof(half)
// tokens_data layout: [num_tokens × 2 × head_dim] interleaved K,V
void launch_scatter_kv(
    void**          block_ptrs,       // device: all block base pointers
    const uint32_t* block_indices,    // device: which block each token goes to
    const uint32_t* token_offsets,    // device: position within block
    const __half*   tokens_data,      // device: [num_tokens, 2, head_dim]
    uint32_t        head_dim,
    uint32_t        num_tokens,
    cudaStream_t    stream
);

// ── Gather KV tokens ─────────────────────────────────────────
// Read KV pairs out of paged blocks into a contiguous buffer.
// Inverse of scatter: reads from block_ptrs at given indices.
void launch_gather_kv(
    const void**    block_ptrs,
    const uint32_t* block_indices,
    const uint32_t* token_offsets,
    __half*         output,           // device: [num_tokens, 2, head_dim]
    uint32_t        head_dim,
    uint32_t        num_tokens,
    cudaStream_t    stream
);

// ── Fragmentation measurement ────────────────────────────────
// Given an array of block owner IDs (SeqId per block, 0 = free),
// compute fragmentation ratio = 1 - (largest_contiguous_free / total_free).
// Result written to `result` (device pointer to single float).
void launch_measure_fragmentation(
    const uint64_t* block_owners,   // device: owner per block
    uint32_t        total_blocks,
    float*          result,         // device: single float output
    cudaStream_t    stream
);

// ── Compaction (defrag) ──────────────────────────────────────
// Given a permutation map old_pos[i] → new_pos[i], move blocks
// to compact free space. Uses a temporary staging buffer.
void launch_compact_blocks(
    void*           pool_base,       // device: start of block pool
    void*           staging,         // device: temp buffer (≥ move_count blocks)
    const uint32_t* src_indices,     // device: source block positions
    const uint32_t* dst_indices,     // device: destination block positions
    size_t          block_bytes,
    uint32_t        move_count,
    cudaStream_t    stream
);

}  // namespace cuda
}  // namespace kvc