#pragma once
/// kv-cache-conductor  –  per-sequence page table (virtual → physical mapping)
/// ═══════════════════════════════════════════════════════════════

#include "cache/types.h"
#include "cache/block_allocator.h"
#include <memory>

namespace kvc {

/// Maps (layer, head, token_position) → physical BlockId + offset for one sequence.
/// This is the "virtual memory" abstraction: sequences see a contiguous token space
/// while physical blocks are scattered across GPU memory.
class PageTable {
public:
    PageTable(SeqId seq_id, const BlockGeometry& geom,
              std::shared_ptr<BlockAllocator> allocator);
    ~PageTable();

    /// Extend the sequence by `new_tokens` tokens.
    /// Allocates new blocks as needed. Returns status.
    AllocStatus extend(uint32_t new_tokens);

    /// Look up the physical block and offset for a given (layer, head, token_pos).
    struct PhysicalAddr {
        BlockId  block;
        uint32_t offset;    // token position within the block
    };
    PhysicalAddr translate(LayerIdx layer, HeadIdx head, uint32_t token_pos) const;

    /// Fork: create a new PageTable sharing all blocks with copy-on-write.
    /// Used for beam search / speculative decoding / prefix sharing.
    std::unique_ptr<PageTable> fork(SeqId new_seq_id) const;

    /// Prepare a block for writing (CoW): if shared, copies to a new block.
    BlockId prepare_write(LayerIdx layer, HeadIdx head, uint32_t token_pos,
                          cudaStream_t stream);

    /// Release all blocks (decrements ref counts).
    void release_all();

    /// Truncate to `new_len` tokens, freeing tail blocks.
    void truncate(uint32_t new_len);

    /// Current token count
    uint32_t seq_len() const { return seq_len_; }

    /// Total blocks currently held
    uint32_t block_count() const;

    /// All block IDs held (for defrag coordination)
    std::vector<BlockId> all_blocks() const;

    SeqId seq_id() const { return seq_id_; }

private:
    SeqId                              seq_id_;
    BlockGeometry                      geom_;
    std::shared_ptr<BlockAllocator>    allocator_;
    uint32_t                           seq_len_ = 0;

    // page_table_[layer * num_kv_heads + head] = vector of BlockIds
    std::vector<std::vector<BlockId>>  entries_;

    uint32_t flat_idx(LayerIdx l, HeadIdx h) const {
        return static_cast<uint32_t>(l) * geom_.num_kv_heads + h;
    }
};

}  // namespace kvc