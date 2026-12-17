#pragma once
/// kv-cache-conductor  –  metrics collection and export
/// ═══════════════════════════════════════════════════════════════

#include "cache/types.h"
#include <atomic>
#include <mutex>
#include <string>

namespace kvc {

class CacheMetricsCollector {
public:
    CacheMetricsCollector() = default;

    void record_alloc(uint32_t blocks_allocated);
    void record_free(uint32_t blocks_freed);
    void record_cow_copy();
    void record_eviction();
    void record_defrag(const DefragStats& stats);
    void record_preemption();

    void update_capacity(uint64_t total, uint64_t free, uint64_t shared);
    void update_sequences(uint64_t active);
    void update_fragmentation(double ratio);
    void update_pressure(PressureLevel level);

    CacheMetrics snapshot() const;

    /// Prometheus text exposition format
    std::string render_prometheus() const;

    /// Human-readable summary
    std::string render_summary() const;

private:
    std::atomic<uint64_t> allocs_total_{0};
    std::atomic<uint64_t> frees_total_{0};
    std::atomic<uint64_t> cow_copies_total_{0};
    std::atomic<uint64_t> evicted_seqs_{0};
    std::atomic<uint64_t> preempted_seqs_{0};
    std::atomic<uint64_t> defrag_runs_{0};
    std::atomic<uint64_t> defrag_total_us_{0};  // microseconds

    mutable std::mutex snapshot_mu_;
    uint64_t total_blocks_   = 0;
    uint64_t free_blocks_    = 0;
    uint64_t shared_blocks_  = 0;
    uint64_t active_seqs_    = 0;
    double   fragmentation_  = 0.0;
    PressureLevel pressure_  = PressureLevel::kLow;
};

}  // namespace kvc