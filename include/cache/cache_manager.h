#pragma once
/// kv-cache-conductor  –  top-level cache manager
/// ═══════════════════════════════════════════════════════════════

#include "cache/types.h"
#include "cache/block_allocator.h"
#include "cache/page_table.h"

#include <memory>
#include <mutex>
#include <unordered_map>

namespace kvc {

class Defragmenter;
class Scheduler;
class CacheMetricsCollector;

/// Top-level manager: creates/destroys sequences, coordinates allocation,
/// triggers eviction and defragmentation.
class CacheManager {
public:
    struct Config {
        BlockAllocator::Config alloc_config;
        float   eviction_watermark     = 0.90f;  // start evicting above this
        float   defrag_threshold       = 0.30f;  // trigger defrag above this fragmentation
        bool    enable_prefix_sharing  = true;
        bool    enable_auto_defrag     = true;
        uint32_t max_sequences         = 1024;
    };

    explicit CacheManager(const Config& cfg);
    ~CacheManager();

    /// Create a new sequence, allocating initial blocks for `prefill_len` tokens.
    AllocResult create_sequence(SeqId id, uint32_t prefill_len,
                                float priority = 1.0f);

    /// Extend a sequence by `new_tokens` tokens (decode step).
    AllocResult extend_sequence(SeqId id, uint32_t new_tokens);

    /// Fork a sequence (beam search, prefix sharing).
    /// The new sequence shares all existing blocks via CoW.
    AllocResult fork_sequence(SeqId src, SeqId dst);

    /// Remove a sequence, freeing its blocks.
    void destroy_sequence(SeqId id);

    /// Prepare a block for writing (triggers CoW if shared).
    BlockId prepare_write(SeqId id, LayerIdx layer, HeadIdx head,
                          uint32_t token_pos, cudaStream_t stream);

    /// Truncate a sequence to `new_len` tokens.
    void truncate_sequence(SeqId id, uint32_t new_len);

    /// Get the physical device pointer for a (seq, layer, head, token) location.
    void* resolve(SeqId id, LayerIdx layer, HeadIdx head, uint32_t token_pos) const;

    /// Trigger defragmentation (can be called explicitly or auto-triggered).
    DefragStats defragment(cudaStream_t stream);

    /// Evict lowest-priority sequences until free blocks ≥ target.
    size_t evict_until(uint32_t target_free_blocks);

    /// Query
    bool has_sequence(SeqId id) const;
    uint32_t sequence_count() const;
    CacheMetrics metrics() const;
    PressureLevel pressure() const;

    /// Access allocator (for tests / metrics)
    const BlockAllocator& allocator() const { return *allocator_; }

private:
    Config cfg_;
    std::shared_ptr<BlockAllocator> allocator_;
    std::unordered_map<SeqId, std::unique_ptr<PageTable>> sequences_;
    std::unordered_map<SeqId, SequenceState> states_;

    std::unique_ptr<Defragmenter> defragmenter_;
    std::unique_ptr<CacheMetricsCollector> metrics_collector_;

    mutable std::mutex mu_;

    // Eviction helpers
    std::vector<SeqId> eviction_candidates() const;
    void auto_manage_pressure();
};

}  // namespace kvc