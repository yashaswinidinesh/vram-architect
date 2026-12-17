#pragma once
/// kv-cache-conductor  –  core types
/// ═══════════════════════════════════════════════════════════════

#include <cstddef>
#include <cstdint>
#include <chrono>
#include <functional>
#include <string>
#include <vector>

namespace kvc {

// ── Identifiers ──────────────────────────────────────────────
using SeqId        = uint64_t;
using BlockId      = uint32_t;
using PageIdx      = uint32_t;
using LayerIdx     = uint16_t;
using HeadIdx      = uint16_t;

constexpr BlockId kInvalidBlock = UINT32_MAX;

// ── Block geometry ───────────────────────────────────────────
// Each physical block holds `tokens_per_block` KV pairs for one
// attention head in one layer.
//   block bytes = tokens_per_block × 2 (K+V) × head_dim × sizeof(half)

struct BlockGeometry {
    uint32_t tokens_per_block = 16;   // typical PagedAttention block
    uint32_t head_dim         = 128;  // GQA / MHA head dimension
    uint32_t num_layers       = 32;
    uint32_t num_kv_heads     = 8;    // GQA kv heads (may differ from q heads)

    /// Bytes per physical block (K+V, fp16)
    size_t block_bytes() const {
        return tokens_per_block * 2 * head_dim * sizeof(uint16_t);
    }

    /// Total blocks needed for one full sequence of `seq_len` tokens
    /// across all layers and heads
    size_t blocks_for_seq(uint32_t seq_len) const {
        uint32_t blocks_per_head = (seq_len + tokens_per_block - 1) / tokens_per_block;
        return static_cast<size_t>(blocks_per_head) * num_layers * num_kv_heads;
    }
};

// ── Reference counting for copy-on-write ─────────────────────
struct BlockMeta {
    BlockId   id        = kInvalidBlock;
    uint32_t  ref_count = 0;      // >1 means shared (CoW)
    uint32_t  tokens_used = 0;    // how many tokens written in this block
    bool      dirty     = false;  // modified since last CoW share
    SeqId     last_owner = 0;     // last sequence that wrote
};

// ── Sequence metadata ────────────────────────────────────────
struct SequenceState {
    SeqId   id           = 0;
    uint32_t seq_len     = 0;     // current token count
    uint32_t max_seq_len = 0;     // budget
    bool    is_active    = true;
    bool    is_prefill   = true;  // prefill vs. decode phase
    std::chrono::steady_clock::time_point created_at;
    std::chrono::steady_clock::time_point last_access;
    float   priority     = 1.0f;  // scheduler priority

    // page table: [layer][head] → list of BlockIds
    // flattened as layer * num_kv_heads + head
    std::vector<std::vector<BlockId>> page_table;
};

// ── Allocation result ────────────────────────────────────────
enum class AllocStatus {
    kOk,
    kEvicted,       // succeeded but had to evict other sequences
    kOOM,           // out of memory, could not allocate
};

struct AllocResult {
    AllocStatus status = AllocStatus::kOk;
    std::vector<BlockId> blocks;
    size_t evicted_sequences = 0;
};

// ── Defragmentation ──────────────────────────────────────────
struct DefragStats {
    uint64_t blocks_moved    = 0;
    uint64_t bytes_compacted = 0;
    double   fragmentation_before = 0.0;
    double   fragmentation_after  = 0.0;
    double   elapsed_ms          = 0.0;
};

// ── Memory pressure levels ───────────────────────────────────
enum class PressureLevel {
    kLow,       // <50% usage — normal operation
    kMedium,    // 50-75% — start declining low-priority
    kHigh,      // 75-90% — evict idle sequences
    kCritical,  // >90% — evict aggressively, pause new prefills
};

// ── Scheduler decisions ──────────────────────────────────────
struct ScheduleDecision {
    std::vector<SeqId> admit;       // sequences to begin prefill
    std::vector<SeqId> preempt;     // sequences to swap out
    std::vector<SeqId> resume;      // swapped sequences to bring back
    bool trigger_defrag = false;
};

// ── Metrics snapshot ─────────────────────────────────────────
struct CacheMetrics {
    // Capacity
    uint64_t total_blocks     = 0;
    uint64_t free_blocks      = 0;
    uint64_t used_blocks      = 0;
    uint64_t shared_blocks    = 0;  // ref_count > 1

    // Throughput
    uint64_t allocs_total     = 0;
    uint64_t frees_total      = 0;
    uint64_t cow_copies_total = 0;

    // Fragmentation
    double   fragmentation_ratio = 0.0;  // 0 = perfectly packed

    // Pressure
    PressureLevel pressure    = PressureLevel::kLow;

    // Sequences
    uint64_t active_sequences = 0;
    uint64_t preempted_seqs   = 0;
    uint64_t evicted_seqs     = 0;

    // Defrag
    uint64_t defrag_runs      = 0;
    double   defrag_total_ms  = 0.0;
};

}  // namespace kvc