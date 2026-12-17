/// kv-cache-conductor  –  metrics collection
/// ═══════════════════════════════════════════════════════════════

#include "cache/metrics.h"
#include <sstream>
#include <iomanip>

namespace kvc {

void CacheMetricsCollector::record_alloc(uint32_t blocks_allocated) {
    allocs_total_.fetch_add(blocks_allocated, std::memory_order_relaxed);
}

void CacheMetricsCollector::record_free(uint32_t blocks_freed) {
    frees_total_.fetch_add(blocks_freed, std::memory_order_relaxed);
}

void CacheMetricsCollector::record_cow_copy() {
    cow_copies_total_.fetch_add(1, std::memory_order_relaxed);
}

void CacheMetricsCollector::record_eviction() {
    evicted_seqs_.fetch_add(1, std::memory_order_relaxed);
}

void CacheMetricsCollector::record_preemption() {
    preempted_seqs_.fetch_add(1, std::memory_order_relaxed);
}

void CacheMetricsCollector::record_defrag(const DefragStats& stats) {
    defrag_runs_.fetch_add(1, std::memory_order_relaxed);
    defrag_total_us_.fetch_add(
        static_cast<uint64_t>(stats.elapsed_ms * 1000),
        std::memory_order_relaxed);
}

void CacheMetricsCollector::update_capacity(uint64_t total, uint64_t free,
                                             uint64_t shared) {
    std::lock_guard<std::mutex> lock(snapshot_mu_);
    total_blocks_ = total;
    free_blocks_ = free;
    shared_blocks_ = shared;
}

void CacheMetricsCollector::update_sequences(uint64_t active) {
    std::lock_guard<std::mutex> lock(snapshot_mu_);
    active_seqs_ = active;
}

void CacheMetricsCollector::update_fragmentation(double ratio) {
    std::lock_guard<std::mutex> lock(snapshot_mu_);
    fragmentation_ = ratio;
}

void CacheMetricsCollector::update_pressure(PressureLevel level) {
    std::lock_guard<std::mutex> lock(snapshot_mu_);
    pressure_ = level;
}

CacheMetrics CacheMetricsCollector::snapshot() const {
    std::lock_guard<std::mutex> lock(snapshot_mu_);

    CacheMetrics m;
    m.total_blocks     = total_blocks_;
    m.free_blocks      = free_blocks_;
    m.used_blocks      = total_blocks_ - free_blocks_;
    m.shared_blocks    = shared_blocks_;

    m.allocs_total     = allocs_total_.load(std::memory_order_relaxed);
    m.frees_total      = frees_total_.load(std::memory_order_relaxed);
    m.cow_copies_total = cow_copies_total_.load(std::memory_order_relaxed);

    m.fragmentation_ratio = fragmentation_;
    m.pressure         = pressure_;
    m.active_sequences = active_seqs_;
    m.preempted_seqs   = preempted_seqs_.load(std::memory_order_relaxed);
    m.evicted_seqs     = evicted_seqs_.load(std::memory_order_relaxed);

    m.defrag_runs      = defrag_runs_.load(std::memory_order_relaxed);
    m.defrag_total_ms  = static_cast<double>(
        defrag_total_us_.load(std::memory_order_relaxed)) / 1000.0;

    return m;
}

std::string CacheMetricsCollector::render_prometheus() const {
    auto m = snapshot();
    std::ostringstream ss;

    ss << "# HELP kvc_blocks_total Total blocks in pool\n"
       << "# TYPE kvc_blocks_total gauge\n"
       << "kvc_blocks_total " << m.total_blocks << "\n\n";

    ss << "# HELP kvc_blocks_free Free blocks\n"
       << "# TYPE kvc_blocks_free gauge\n"
       << "kvc_blocks_free " << m.free_blocks << "\n\n";

    ss << "# HELP kvc_blocks_used Used blocks\n"
       << "# TYPE kvc_blocks_used gauge\n"
       << "kvc_blocks_used " << m.used_blocks << "\n\n";

    ss << "# HELP kvc_blocks_shared Shared blocks (CoW)\n"
       << "# TYPE kvc_blocks_shared gauge\n"
       << "kvc_blocks_shared " << m.shared_blocks << "\n\n";

    ss << "# HELP kvc_allocs_total Total block allocations\n"
       << "# TYPE kvc_allocs_total counter\n"
       << "kvc_allocs_total " << m.allocs_total << "\n\n";

    ss << "# HELP kvc_frees_total Total block frees\n"
       << "# TYPE kvc_frees_total counter\n"
       << "kvc_frees_total " << m.frees_total << "\n\n";

    ss << "# HELP kvc_cow_copies_total Copy-on-write operations\n"
       << "# TYPE kvc_cow_copies_total counter\n"
       << "kvc_cow_copies_total " << m.cow_copies_total << "\n\n";

    ss << "# HELP kvc_fragmentation_ratio Memory fragmentation (0=compact)\n"
       << "# TYPE kvc_fragmentation_ratio gauge\n"
       << "kvc_fragmentation_ratio " << std::fixed << std::setprecision(4)
       << m.fragmentation_ratio << "\n\n";

    ss << "# HELP kvc_active_sequences Active sequences\n"
       << "# TYPE kvc_active_sequences gauge\n"
       << "kvc_active_sequences " << m.active_sequences << "\n\n";

    ss << "# HELP kvc_evicted_sequences_total Evicted sequences\n"
       << "# TYPE kvc_evicted_sequences_total counter\n"
       << "kvc_evicted_sequences_total " << m.evicted_seqs << "\n\n";

    ss << "# HELP kvc_defrag_runs_total Defrag runs\n"
       << "# TYPE kvc_defrag_runs_total counter\n"
       << "kvc_defrag_runs_total " << m.defrag_runs << "\n\n";

    return ss.str();
}

std::string CacheMetricsCollector::render_summary() const {
    auto m = snapshot();
    std::ostringstream ss;

    double util = m.total_blocks > 0
        ? 100.0 * m.used_blocks / m.total_blocks
        : 0.0;

    const char* pressure_str = "low";
    switch (m.pressure) {
        case PressureLevel::kMedium:   pressure_str = "medium";   break;
        case PressureLevel::kHigh:     pressure_str = "HIGH";     break;
        case PressureLevel::kCritical: pressure_str = "CRITICAL"; break;
        default: break;
    }

    ss << "═══ KV-Cache Conductor — Status ═══\n"
       << "  blocks: " << m.used_blocks << " / " << m.total_blocks
       << " used (" << std::fixed << std::setprecision(1) << util << "%)\n"
       << "  shared (CoW): " << m.shared_blocks << " blocks\n"
       << "  fragmentation: " << std::setprecision(1)
       << (m.fragmentation_ratio * 100) << "%\n"
       << "  pressure: " << pressure_str << "\n"
       << "  sequences: " << m.active_sequences << " active\n"
       << "  evictions: " << m.evicted_seqs
       << "  |  CoW copies: " << m.cow_copies_total
       << "  |  defrag runs: " << m.defrag_runs << "\n";

    return ss.str();
}

}  // namespace kvc