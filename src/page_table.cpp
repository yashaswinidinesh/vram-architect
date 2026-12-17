/// kv-cache-conductor  –  per-sequence page table
/// ═══════════════════════════════════════════════════════════════

#include "cache/page_table.h"
#include <cassert>
#include <stdexcept>

namespace kvc {

PageTable::PageTable(SeqId seq_id, const BlockGeometry& geom,
                     std::shared_ptr<BlockAllocator> allocator)
    : seq_id_(seq_id), geom_(geom), allocator_(std::move(allocator))
{
    uint32_t num_entries = geom_.num_layers * geom_.num_kv_heads;
    entries_.resize(num_entries);
}

PageTable::~PageTable() {
    release_all();
}

AllocStatus PageTable::extend(uint32_t new_tokens) {
    if (new_tokens == 0) return AllocStatus::kOk;

    uint32_t new_len = seq_len_ + new_tokens;
    uint32_t old_blocks_per_head =
        (seq_len_ + geom_.tokens_per_block - 1) / geom_.tokens_per_block;
    uint32_t new_blocks_per_head =
        (new_len + geom_.tokens_per_block - 1) / geom_.tokens_per_block;

    uint32_t blocks_needed_per_head = new_blocks_per_head - old_blocks_per_head;
    if (blocks_needed_per_head == 0) {
        seq_len_ = new_len;
        return AllocStatus::kOk;
    }

    uint32_t total_new_blocks =
        blocks_needed_per_head * geom_.num_layers * geom_.num_kv_heads;

    AllocStatus status;
    auto blocks = allocator_->allocate(total_new_blocks, status);
    if (status != AllocStatus::kOk) {
        return status;
    }

    // Distribute blocks across (layer, head) entries
    uint32_t idx = 0;
    for (uint32_t l = 0; l < geom_.num_layers; ++l) {
        for (uint32_t h = 0; h < geom_.num_kv_heads; ++h) {
            auto& entry = entries_[flat_idx(l, h)];
            for (uint32_t b = 0; b < blocks_needed_per_head; ++b) {
                entry.push_back(blocks[idx++]);
            }
        }
    }

    seq_len_ = new_len;
    return AllocStatus::kOk;
}

PageTable::PhysicalAddr PageTable::translate(LayerIdx layer, HeadIdx head,
                                              uint32_t token_pos) const {
    assert(token_pos < seq_len_);
    uint32_t block_in_seq = token_pos / geom_.tokens_per_block;
    uint32_t offset_in_block = token_pos % geom_.tokens_per_block;

    const auto& entry = entries_[flat_idx(layer, head)];
    assert(block_in_seq < entry.size());

    return PhysicalAddr{entry[block_in_seq], offset_in_block};
}

std::unique_ptr<PageTable> PageTable::fork(SeqId new_seq_id) const {
    auto forked = std::make_unique<PageTable>(new_seq_id, geom_, allocator_);
    forked->seq_len_ = seq_len_;

    // Share all blocks via CoW
    for (size_t i = 0; i < entries_.size(); ++i) {
        forked->entries_[i] = entries_[i];  // copy block IDs
        // Increment ref counts
        if (!entries_[i].empty()) {
            allocator_->ref(entries_[i]);
        }
    }

    return forked;
}

BlockId PageTable::prepare_write(LayerIdx layer, HeadIdx head,
                                  uint32_t token_pos, cudaStream_t stream) {
    assert(token_pos < seq_len_);
    uint32_t block_in_seq = token_pos / geom_.tokens_per_block;
    auto& entry = entries_[flat_idx(layer, head)];
    assert(block_in_seq < entry.size());

    BlockId old_id = entry[block_in_seq];
    BlockId new_id = allocator_->cow_copy(old_id, stream);

    if (new_id == kInvalidBlock) {
        return kInvalidBlock;  // OOM during CoW
    }

    entry[block_in_seq] = new_id;
    return new_id;
}

void PageTable::release_all() {
    for (auto& entry : entries_) {
        if (!entry.empty()) {
            allocator_->free(entry);
            entry.clear();
        }
    }
    seq_len_ = 0;
}

void PageTable::truncate(uint32_t new_len) {
    if (new_len >= seq_len_) return;

    uint32_t new_blocks_per_head =
        (new_len + geom_.tokens_per_block - 1) / geom_.tokens_per_block;

    for (size_t i = 0; i < entries_.size(); ++i) {
        auto& entry = entries_[i];
        if (entry.size() > new_blocks_per_head) {
            // Free the tail blocks
            std::vector<BlockId> to_free(
                entry.begin() + new_blocks_per_head, entry.end());
            allocator_->free(to_free);
            entry.resize(new_blocks_per_head);
        }
    }

    seq_len_ = new_len;
}

uint32_t PageTable::block_count() const {
    uint32_t count = 0;
    for (const auto& entry : entries_) {
        count += static_cast<uint32_t>(entry.size());
    }
    return count;
}

std::vector<BlockId> PageTable::all_blocks() const {
    std::vector<BlockId> result;
    for (const auto& entry : entries_) {
        result.insert(result.end(), entry.begin(), entry.end());
    }
    return result;
}

}  // namespace kvc