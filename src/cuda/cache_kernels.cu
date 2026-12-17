/// kv-cache-conductor  –  CUDA kernels for block-level KV-cache ops
/// ═══════════════════════════════════════════════════════════════

#include "cuda/cache_kernels.h"
#include <cstdio>

namespace kvc {
namespace cuda {

// ════════════════════════════════════════════════════════════════
// Block copy kernel
// One block per copy operation, 256 threads → memcpy in 128-bit chunks
// ════════════════════════════════════════════════════════════════

__global__ void kernel_block_copy(
    const void** __restrict__ src_ptrs,
    void**       __restrict__ dst_ptrs,
    size_t       block_bytes,
    uint32_t     num_blocks
) {
    uint32_t block_idx = blockIdx.x;
    if (block_idx >= num_blocks) return;

    const char* src = static_cast<const char*>(src_ptrs[block_idx]);
    char*       dst = static_cast<char*>(dst_ptrs[block_idx]);

    // Copy using 16-byte (int4) chunks for maximum throughput
    uint32_t num_int4 = static_cast<uint32_t>(block_bytes / sizeof(int4));
    const int4* src4 = reinterpret_cast<const int4*>(src);
    int4*       dst4 = reinterpret_cast<int4*>(dst);

    for (uint32_t i = threadIdx.x; i < num_int4; i += blockDim.x) {
        dst4[i] = src4[i];
    }

    // Handle remainder bytes
    uint32_t remainder_start = num_int4 * sizeof(int4);
    for (uint32_t i = remainder_start + threadIdx.x;
         i < block_bytes; i += blockDim.x) {
        dst[i] = src[i];
    }
}

void launch_block_copy(
    const void** src_ptrs,
    void**       dst_ptrs,
    size_t       block_bytes,
    uint32_t     num_blocks,
    cudaStream_t stream
) {
    if (num_blocks == 0) return;
    kernel_block_copy<<<num_blocks, 256, 0, stream>>>(
        src_ptrs, dst_ptrs, block_bytes, num_blocks
    );
}

// ════════════════════════════════════════════════════════════════
// Block zero kernel
// ════════════════════════════════════════════════════════════════

__global__ void kernel_block_zero(
    void**   __restrict__ dst_ptrs,
    size_t   block_bytes,
    uint32_t num_blocks
) {
    uint32_t block_idx = blockIdx.x;
    if (block_idx >= num_blocks) return;

    char* dst = static_cast<char*>(dst_ptrs[block_idx]);

    // Zero using int4 (16 bytes at a time)
    uint32_t num_int4 = static_cast<uint32_t>(block_bytes / sizeof(int4));
    int4* dst4 = reinterpret_cast<int4*>(dst);
    int4 zero4 = make_int4(0, 0, 0, 0);

    for (uint32_t i = threadIdx.x; i < num_int4; i += blockDim.x) {
        dst4[i] = zero4;
    }

    uint32_t remainder_start = num_int4 * sizeof(int4);
    for (uint32_t i = remainder_start + threadIdx.x;
         i < block_bytes; i += blockDim.x) {
        dst[i] = 0;
    }
}

void launch_block_zero(
    void**       dst_ptrs,
    size_t       block_bytes,
    uint32_t     num_blocks,
    cudaStream_t stream
) {
    if (num_blocks == 0) return;
    kernel_block_zero<<<num_blocks, 256, 0, stream>>>(
        dst_ptrs, block_bytes, num_blocks
    );
}

// ════════════════════════════════════════════════════════════════
// Scatter KV tokens into paged blocks
//
// Each thread handles one token. Reads K and V from the
// contiguous input buffer and writes them into the correct
// position within the target block.
//
// Block memory layout (per block, one head):
//   [token_0_K (head_dim halfs)] [token_0_V (head_dim halfs)]
//   [token_1_K ...]              [token_1_V ...]
//   ...
// ════════════════════════════════════════════════════════════════

__global__ void kernel_scatter_kv(
    void**                __restrict__ block_ptrs,
    const uint32_t*       __restrict__ block_indices,
    const uint32_t*       __restrict__ token_offsets,
    const __half*         __restrict__ tokens_data,
    uint32_t              head_dim,
    uint32_t              num_tokens
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tokens) return;

    uint32_t blk_idx = block_indices[tid];
    uint32_t tok_off = token_offsets[tid];

    // Source: contiguous buffer [num_tokens, 2, head_dim]
    const __half* src_kv = tokens_data + tid * 2 * head_dim;

    // Destination: inside the target block
    // stride per token = 2 * head_dim
    uint32_t kv_stride = 2 * head_dim;
    __half* dst = static_cast<__half*>(block_ptrs[blk_idx]) + tok_off * kv_stride;

    // Copy K and V (2 * head_dim values)
    for (uint32_t i = 0; i < kv_stride; ++i) {
        dst[i] = src_kv[i];
    }
}

void launch_scatter_kv(
    void**          block_ptrs,
    const uint32_t* block_indices,
    const uint32_t* token_offsets,
    const __half*   tokens_data,
    uint32_t        head_dim,
    uint32_t        num_tokens,
    cudaStream_t    stream
) {
    if (num_tokens == 0) return;
    uint32_t threads = 256;
    uint32_t blocks = (num_tokens + threads - 1) / threads;
    kernel_scatter_kv<<<blocks, threads, 0, stream>>>(
        block_ptrs, block_indices, token_offsets,
        tokens_data, head_dim, num_tokens
    );
}

// ════════════════════════════════════════════════════════════════
// Gather KV tokens from paged blocks into contiguous buffer
// (inverse of scatter)
// ════════════════════════════════════════════════════════════════

__global__ void kernel_gather_kv(
    const void**          __restrict__ block_ptrs,
    const uint32_t*       __restrict__ block_indices,
    const uint32_t*       __restrict__ token_offsets,
    __half*               __restrict__ output,
    uint32_t              head_dim,
    uint32_t              num_tokens
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tokens) return;

    uint32_t blk_idx = block_indices[tid];
    uint32_t tok_off = token_offsets[tid];
    uint32_t kv_stride = 2 * head_dim;

    const __half* src = static_cast<const __half*>(block_ptrs[blk_idx])
                        + tok_off * kv_stride;
    __half* dst = output + tid * kv_stride;

    for (uint32_t i = 0; i < kv_stride; ++i) {
        dst[i] = src[i];
    }
}

void launch_gather_kv(
    const void**    block_ptrs,
    const uint32_t* block_indices,
    const uint32_t* token_offsets,
    __half*         output,
    uint32_t        head_dim,
    uint32_t        num_tokens,
    cudaStream_t    stream
) {
    if (num_tokens == 0) return;
    uint32_t threads = 256;
    uint32_t blocks = (num_tokens + threads - 1) / threads;
    kernel_gather_kv<<<blocks, threads, 0, stream>>>(
        block_ptrs, block_indices, token_offsets,
        output, head_dim, num_tokens
    );
}

// ════════════════════════════════════════════════════════════════
// Fragmentation measurement
//
// Parallel reduction: each thread scans a chunk of the owner array,
// counts free blocks and finds the longest contiguous free run.
// Final reduction combines across threads with shared memory.
//
// fragmentation = 1 - (largest_contiguous_free / total_free)
// ════════════════════════════════════════════════════════════════

__global__ void kernel_measure_fragmentation(
    const uint64_t* __restrict__ block_owners,
    uint32_t        total_blocks,
    float*          result
) {
    __shared__ uint32_t s_total_free[256];
    __shared__ uint32_t s_max_run[256];

    uint32_t tid = threadIdx.x;
    uint32_t chunk_size = (total_blocks + blockDim.x - 1) / blockDim.x;
    uint32_t start = tid * chunk_size;
    uint32_t end = min(start + chunk_size, total_blocks);

    uint32_t local_free = 0;
    uint32_t local_max_run = 0;
    uint32_t current_run = 0;

    for (uint32_t i = start; i < end; ++i) {
        if (block_owners[i] == 0) {
            local_free++;
            current_run++;
            if (current_run > local_max_run) local_max_run = current_run;
        } else {
            current_run = 0;
        }
    }

    s_total_free[tid] = local_free;
    s_max_run[tid] = local_max_run;
    __syncthreads();

    // Simple reduction (single block kernel)
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_total_free[tid] += s_total_free[tid + stride];
            if (s_max_run[tid + stride] > s_max_run[tid]) {
                s_max_run[tid] = s_max_run[tid + stride];
            }
            // Check for runs spanning chunk boundaries
            // (conservative: we may miss some cross-boundary runs,
            //  but this gives a lower bound on max run)
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint32_t total_free = s_total_free[0];
        uint32_t max_run = s_max_run[0];
        if (total_free == 0) {
            *result = 0.0f;
        } else {
            *result = 1.0f - static_cast<float>(max_run) / static_cast<float>(total_free);
        }
    }
}

void launch_measure_fragmentation(
    const uint64_t* block_owners,
    uint32_t        total_blocks,
    float*          result,
    cudaStream_t    stream
) {
    kernel_measure_fragmentation<<<1, 256, 0, stream>>>(
        block_owners, total_blocks, result
    );
}

// ════════════════════════════════════════════════════════════════
// Compaction (defragmentation)
//
// Two-phase approach:
// 1. Copy all blocks-to-move from pool → staging buffer
// 2. Copy from staging buffer → new positions in pool
//
// This avoids in-place overwrites that could corrupt data
// if src and dst overlap.
// ════════════════════════════════════════════════════════════════

__global__ void kernel_compact_phase1(
    const char*     __restrict__ pool_base,
    char*           __restrict__ staging,
    const uint32_t* __restrict__ src_indices,
    size_t          block_bytes,
    uint32_t        move_count
) {
    uint32_t block_idx = blockIdx.x;
    if (block_idx >= move_count) return;

    const char* src = pool_base + src_indices[block_idx] * block_bytes;
    char*       dst = staging + block_idx * block_bytes;

    uint32_t num_int4 = static_cast<uint32_t>(block_bytes / sizeof(int4));
    const int4* src4 = reinterpret_cast<const int4*>(src);
    int4*       dst4 = reinterpret_cast<int4*>(dst);

    for (uint32_t i = threadIdx.x; i < num_int4; i += blockDim.x) {
        dst4[i] = src4[i];
    }
}

__global__ void kernel_compact_phase2(
    char*           __restrict__ pool_base,
    const char*     __restrict__ staging,
    const uint32_t* __restrict__ dst_indices,
    size_t          block_bytes,
    uint32_t        move_count
) {
    uint32_t block_idx = blockIdx.x;
    if (block_idx >= move_count) return;

    const char* src = staging + block_idx * block_bytes;
    char*       dst = pool_base + dst_indices[block_idx] * block_bytes;

    uint32_t num_int4 = static_cast<uint32_t>(block_bytes / sizeof(int4));
    const int4* src4 = reinterpret_cast<const int4*>(src);
    int4*       dst4 = reinterpret_cast<int4*>(dst);

    for (uint32_t i = threadIdx.x; i < num_int4; i += blockDim.x) {
        dst4[i] = src4[i];
    }
}

void launch_compact_blocks(
    void*           pool_base,
    void*           staging,
    const uint32_t* src_indices,
    const uint32_t* dst_indices,
    size_t          block_bytes,
    uint32_t        move_count,
    cudaStream_t    stream
) {
    if (move_count == 0) return;

    kernel_compact_phase1<<<move_count, 256, 0, stream>>>(
        static_cast<char*>(pool_base),
        static_cast<char*>(staging),
        src_indices, block_bytes, move_count
    );

    kernel_compact_phase2<<<move_count, 256, 0, stream>>>(
        static_cast<char*>(pool_base),
        static_cast<const char*>(staging),
        dst_indices, block_bytes, move_count
    );
}

}  // namespace cuda
}  // namespace kvc