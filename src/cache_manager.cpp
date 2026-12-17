/// kv-cache-conductor  –  top-level cache manager
/// ═══════════════════════════════════════════════════════════════

#include "cache/cache_manager.h"
#include "cache/defragmenter.h"
#include "cache/metrics.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace kvc {

CacheManager::CacheManager(const Config& cfg)
    : cfg_(cfg)
{
    allocator_ = std::make_shared<BlockAllocator>(cfg.alloc_config);
    defragmenter_ = std::make_unique<Defragmenter>(allocator_);
    metrics_collector_ = std::make_unique<CacheMetricsCollector>();

    metrics_collector_->update_capacity(
        allocator_->total_blocks(),
        allocator_->free_count(),
        0
    );
}

CacheManager::~CacheManager() {
    std::lock_guard<std::mutex> lock(mu_);
    sequences_.clear();
    states_.clear();
}

AllocResult CacheManager::create_sequence(SeqId id, uint32_t prefill_len,
                                           float priority) {
    std::lock_guard<std::mutex> lock(mu_);

    if (sequences_.count(id)) {
        throw std::runtime_error("Sequence already exists: " + std::to_string(id));
    }
    if (sequences_.size() >= cfg_.max_sequences) {
        return AllocResult{AllocStatus::kOOM, {}, 0};
    }

    auto page_table = std::make_unique<PageTable>(
        id, cfg_.alloc_config.geometry, allocator_);

    AllocStatus status = page_table->extend(prefill_len);

    AllocResult result;
    result.status = status;

    if (status == AllocStatus::kOOM) {
        // Try eviction
        size_t evicted = evict_until(
            cfg_.alloc_config.geometry.blocks_for_seq(prefill_len));
        result.evicted_sequences = evicted;

        if (evicted > 0) {
            status = page_table->extend(prefill_len);
            result.status = status;
            if (status == AllocStatus::kOk) {
                result.status = AllocStatus::kEvicted;
            }
        }
    }

    if (result.status != AllocStatus::kOOM) {
        SequenceState state;
        state.id = id;
        state.seq_len = prefill_len;
        state.max_seq_len = prefill_len * 4;  // default budget
        state.is_active = true;
        state.is_prefill = true;
        state.created_at = std::chrono::steady_clock::now();
        state.last_access = state.created_at;
        state.priority = priority;

        states_[id] = std::move(state);
        sequences_[id] = std::move(page_table);

        metrics_collector_->record_alloc(
            static_cast<uint32_t>(
                cfg_.alloc_config.geometry.blocks_for_seq(prefill_len)));
        metrics_collector_->update_sequences(sequences_.size());
    }

    metrics_collector_->update_capacity(
        allocator_->total_blocks(),
        allocator_->free_count(),
        0  // TODO: count shared blocks
    );
    metrics_collector_->update_pressure(allocator_->pressure());

    return result;
}

AllocResult CacheManager::extend_sequence(SeqId id, uint32_t new_tokens) {
    std::lock_guard<std::mutex> lock(mu_);

    auto it = sequences_.find(id);
    if (it == sequences_.end()) {
        throw std::runtime_error("Unknown sequence: " + std::to_string(id));
    }

    auto& pt = it->second;
    AllocStatus status = pt->extend(new_tokens);

    AllocResult result;
    result.status = status;

    if (status == AllocStatus::kOOM) {
        // Try auto defrag first
        if (cfg_.enable_auto_defrag && defragmenter_->should_defrag(cfg_.defrag_threshold)) {
            cudaStream_t stream;
            cudaStreamCreate(&stream);
            auto stats = defragmenter_->run(stream);
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            metrics_collector_->record_defrag(stats);

            // Retry
            status = pt->extend(new_tokens);
            result.status = status;
        }

        if (status == AllocStatus::kOOM) {
            size_t evicted = evict_until(new_tokens);  // rough estimate
            result.evicted_sequences = evicted;
            if (evicted > 0) {
                status = pt->extend(new_tokens);
                result.status = status;
                if (status == AllocStatus::kOk) {
                    result.status = AllocStatus::kEvicted;
                }
            }
        }
    }

    if (result.status != AllocStatus::kOOM) {
        states_[id].seq_len += new_tokens;
        states_[id].last_access = std::chrono::steady_clock::now();
        states_[id].is_prefill = false;
    }

    metrics_collector_->update_capacity(
        allocator_->total_blocks(),
        allocator_->free_count(), 0);
    metrics_collector_->update_pressure(allocator_->pressure());

    return result;
}

AllocResult CacheManager::fork_sequence(SeqId src, SeqId dst) {
    std::lock_guard<std::mutex> lock(mu_);

    auto it = sequences_.find(src);
    if (it == sequences_.end()) {
        throw std::runtime_error("Source sequence not found: " + std::to_string(src));
    }
    if (sequences_.count(dst)) {
        throw std::runtime_error("Destination sequence already exists: " + std::to_string(dst));
    }

    auto forked_pt = it->second->fork(dst);

    // Copy state
    SequenceState new_state = states_[src];
    new_state.id = dst;
    new_state.created_at = std::chrono::steady_clock::now();
    new_state.last_access = new_state.created_at;

    states_[dst] = std::move(new_state);
    sequences_[dst] = std::move(forked_pt);

    metrics_collector_->record_cow_copy();
    metrics_collector_->update_sequences(sequences_.size());

    return AllocResult{AllocStatus::kOk, {}, 0};
}

void CacheManager::destroy_sequence(SeqId id) {
    std::lock_guard<std::mutex> lock(mu_);

    auto it = sequences_.find(id);
    if (it == sequences_.end()) return;

    uint32_t blocks_held = it->second->block_count();
    sequences_.erase(it);
    states_.erase(id);

    metrics_collector_->record_free(blocks_held);
    metrics_collector_->update_sequences(sequences_.size());
    metrics_collector_->update_capacity(
        allocator_->total_blocks(),
        allocator_->free_count(), 0);
    metrics_collector_->update_pressure(allocator_->pressure());
}

BlockId CacheManager::prepare_write(SeqId id, LayerIdx layer, HeadIdx head,
                                     uint32_t token_pos, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(id);
    if (it == sequences_.end()) {
        throw std::runtime_error("Unknown sequence: " + std::to_string(id));
    }
    return it->second->prepare_write(layer, head, token_pos, stream);
}

void CacheManager::truncate_sequence(SeqId id, uint32_t new_len) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(id);
    if (it == sequences_.end()) return;
    it->second->truncate(new_len);
    states_[id].seq_len = new_len;
}

void* CacheManager::resolve(SeqId id, LayerIdx layer, HeadIdx head,
                              uint32_t token_pos) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(id);
    if (it == sequences_.end()) return nullptr;

    auto addr = it->second->translate(layer, head, token_pos);
    char* base = static_cast<char*>(allocator_->block_ptr(addr.block));
    // offset within block: token_offset * kv_stride
    uint32_t kv_stride = 2 * cfg_.alloc_config.geometry.head_dim * sizeof(uint16_t);
    return base + addr.offset * kv_stride;
}

DefragStats CacheManager::defragment(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mu_);
    auto stats = defragmenter_->run(stream);
    metrics_collector_->record_defrag(stats);
    return stats;
}

size_t CacheManager::evict_until(uint32_t target_free_blocks) {
    // Caller holds mu_
    auto candidates = eviction_candidates();
    size_t evicted = 0;

    for (SeqId id : candidates) {
        if (allocator_->free_count() >= target_free_blocks) break;

        auto it = sequences_.find(id);
        if (it == sequences_.end()) continue;

        sequences_.erase(it);
        states_.erase(id);
        evicted++;
        metrics_collector_->record_eviction();
    }

    return evicted;
}

std::vector<SeqId> CacheManager::eviction_candidates() const {
    // Sort by: (1) is_active ascending, (2) priority ascending, (3) last_access ascending
    std::vector<std::pair<SeqId, float>> scored;
    for (const auto& [id, state] : states_) {
        float score = state.priority;
        if (!state.is_active) score -= 1000.0f;

        auto age = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - state.last_access).count();
        score -= static_cast<float>(age) * 0.01f;

        scored.push_back({id, score});
    }

    std::sort(scored.begin(), scored.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });

    std::vector<SeqId> result;
    for (const auto& [id, _] : scored) result.push_back(id);
    return result;
}

bool CacheManager::has_sequence(SeqId id) const {
    std::lock_guard<std::mutex> lock(mu_);
    return sequences_.count(id) > 0;
}

uint32_t CacheManager::sequence_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<uint32_t>(sequences_.size());
}

CacheMetrics CacheManager::metrics() const {
    return metrics_collector_->snapshot();
}

PressureLevel CacheManager::pressure() const {
    return allocator_->pressure();
}

}  // namespace kvc