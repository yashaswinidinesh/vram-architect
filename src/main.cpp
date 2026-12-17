/// kv-cache-conductor  –  demo driver
/// ═══════════════════════════════════════════════════════════════

#include "cache/cache_manager.h"
#include "cache/scheduler.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <thread>

using namespace kvc;

int main() {
    std::cout << "═══════════════════════════════════════════════════\n"
              << "  KV-Cache Conductor — Demo\n"
              << "═══════════════════════════════════════════════════\n\n";

    // ── Configure ────────────────────────────────────────────
    CacheManager::Config cfg;
    cfg.alloc_config.gpu_device_id = 0;
    cfg.alloc_config.pool_size_bytes = 256ULL * 1024 * 1024;  // 256 MB pool
    cfg.alloc_config.geometry.tokens_per_block = 16;
    cfg.alloc_config.geometry.head_dim = 128;
    cfg.alloc_config.geometry.num_layers = 32;
    cfg.alloc_config.geometry.num_kv_heads = 8;
    cfg.eviction_watermark = 0.90f;
    cfg.defrag_threshold = 0.30f;
    cfg.enable_prefix_sharing = true;
    cfg.enable_auto_defrag = true;
    cfg.max_sequences = 256;

    std::cout << "Block geometry:\n"
              << "  tokens/block: " << cfg.alloc_config.geometry.tokens_per_block << "\n"
              << "  head_dim:     " << cfg.alloc_config.geometry.head_dim << "\n"
              << "  layers:       " << cfg.alloc_config.geometry.num_layers << "\n"
              << "  kv_heads:     " << cfg.alloc_config.geometry.num_kv_heads << "\n"
              << "  block size:   " << cfg.alloc_config.geometry.block_bytes() << " bytes\n\n";

    CacheManager manager(cfg);

    Scheduler::Config sched_cfg;
    sched_cfg.max_running_sequences = 128;
    Scheduler scheduler(sched_cfg);

    auto metrics = manager.metrics();
    std::cout << "Pool initialized: " << metrics.total_blocks << " blocks ("
              << (metrics.total_blocks * cfg.alloc_config.geometry.block_bytes())
                 / (1024 * 1024)
              << " MB)\n\n";

    // ── Phase 1: Create sequences with varying prefill lengths ──
    std::cout << "── Phase 1: Creating sequences ──\n";
    std::mt19937 rng(42);
    std::uniform_int_distribution<uint32_t> prefill_dist(32, 512);

    int num_sequences = 20;
    for (int i = 1; i <= num_sequences; ++i) {
        uint32_t prefill_len = prefill_dist(rng);
        auto result = manager.create_sequence(
            static_cast<SeqId>(i), prefill_len, 1.0f);

        const char* status_str =
            result.status == AllocStatus::kOk ? "ok" :
            result.status == AllocStatus::kEvicted ? "evicted" : "OOM";

        printf("  seq %2d: prefill=%3u tokens → %s\n", i, prefill_len, status_str);

        if (result.status == AllocStatus::kOOM) {
            printf("  ⚠ OOM at sequence %d, stopping creation\n", i);
            num_sequences = i - 1;
            break;
        }
    }

    metrics = manager.metrics();
    std::cout << "\n  " << metrics.active_sequences << " active sequences, "
              << metrics.free_blocks << " / " << metrics.total_blocks
              << " blocks free\n\n";

    // ── Phase 2: Extend sequences (decode steps) ─────────────
    std::cout << "── Phase 2: Decode steps (extend) ──\n";
    for (int step = 0; step < 5; ++step) {
        for (int i = 1; i <= num_sequences; ++i) {
            if (!manager.has_sequence(static_cast<SeqId>(i))) continue;
            auto result = manager.extend_sequence(static_cast<SeqId>(i), 1);
            if (result.status == AllocStatus::kOOM) {
                printf("  seq %d: OOM during decode step %d\n", i, step);
            }
        }
    }

    metrics = manager.metrics();
    std::cout << "  After 5 decode steps: "
              << metrics.free_blocks << " / " << metrics.total_blocks
              << " blocks free\n\n";

    // ── Phase 3: Fork sequences (beam search / prefix sharing) ─
    std::cout << "── Phase 3: Fork sequences (CoW) ──\n";
    for (int i = 1; i <= std::min(num_sequences, 5); ++i) {
        SeqId src = static_cast<SeqId>(i);
        SeqId dst = static_cast<SeqId>(1000 + i);
        auto result = manager.fork_sequence(src, dst);
        printf("  fork seq %llu → %llu: %s\n",
               (unsigned long long)src, (unsigned long long)dst,
               result.status == AllocStatus::kOk ? "ok (CoW, zero-copy)" : "failed");
    }

    metrics = manager.metrics();
    std::cout << "\n  After forks: " << metrics.active_sequences << " sequences, "
              << metrics.cow_copies_total << " CoW operations, "
              << metrics.free_blocks << " blocks free\n\n";

    // ── Phase 4: Destroy some sequences ──────────────────────
    std::cout << "── Phase 4: Destroy half the sequences ──\n";
    for (int i = 1; i <= num_sequences; i += 2) {
        manager.destroy_sequence(static_cast<SeqId>(i));
    }

    metrics = manager.metrics();
    double frag = static_cast<double>(metrics.fragmentation_ratio);
    std::cout << "  After partial destruction: "
              << metrics.free_blocks << " free blocks, "
              << "fragmentation: " << std::fixed << std::setprecision(1)
              << (frag * 100) << "%\n\n";

    // ── Phase 5: Defragment ──────────────────────────────────
    if (frag > 0.1) {
        std::cout << "── Phase 5: Defragmentation ──\n";

        cudaStream_t defrag_stream;
        cudaStreamCreate(&defrag_stream);

        auto defrag_stats = manager.defragment(defrag_stream);

        cudaStreamSynchronize(defrag_stream);
        cudaStreamDestroy(defrag_stream);

        printf("  moved %llu blocks (%.1f KB) in %.2f ms\n",
               (unsigned long long)defrag_stats.blocks_moved,
               defrag_stats.bytes_compacted / 1024.0,
               defrag_stats.elapsed_ms);
        printf("  fragmentation: %.1f%% → %.1f%%\n\n",
               defrag_stats.fragmentation_before * 100,
               defrag_stats.fragmentation_after * 100);
    }

    // ── Phase 6: Scheduler demo ──────────────────────────────
    std::cout << "── Phase 6: Scheduler decisions ──\n";
    for (int i = 100; i < 110; ++i) {
        scheduler.enqueue(
            static_cast<SeqId>(i), 0.5f + (i % 3) * 0.2f, 50);
    }

    std::unordered_map<SeqId, SequenceState> active_map;
    for (int i = 2; i <= num_sequences; i += 2) {
        SeqId id = static_cast<SeqId>(i);
        if (manager.has_sequence(id)) {
            SequenceState s;
            s.id = id;
            s.priority = 1.0f;
            s.last_access = std::chrono::steady_clock::now()
                - std::chrono::seconds(i * 10);
            active_map[id] = s;
        }
    }

    auto decision = scheduler.decide(
        manager.pressure(),
        static_cast<uint32_t>(metrics.free_blocks),
        frag,
        active_map
    );

    printf("  admit: %zu sequences\n", decision.admit.size());
    printf("  preempt: %zu sequences\n", decision.preempt.size());
    printf("  resume: %zu sequences\n", decision.resume.size());
    printf("  trigger_defrag: %s\n\n", decision.trigger_defrag ? "yes" : "no");

    // ── Final metrics ────────────────────────────────────────
    metrics = manager.metrics();
    std::cout << "═══ Final Metrics ═══\n";
    std::cout << "  total blocks:   " << metrics.total_blocks << "\n"
              << "  used blocks:    " << metrics.used_blocks << "\n"
              << "  free blocks:    " << metrics.free_blocks << "\n"
              << "  active seqs:    " << metrics.active_sequences << "\n"
              << "  evictions:      " << metrics.evicted_seqs << "\n"
              << "  CoW copies:     " << metrics.cow_copies_total << "\n"
              << "  defrag runs:    " << metrics.defrag_runs << "\n"
              << "  pressure:       ";

    switch (metrics.pressure) {
        case PressureLevel::kLow:      std::cout << "low\n"; break;
        case PressureLevel::kMedium:   std::cout << "medium\n"; break;
        case PressureLevel::kHigh:     std::cout << "HIGH\n"; break;
        case PressureLevel::kCritical: std::cout << "CRITICAL\n"; break;
    }

    std::cout << "\n═══ Done ═══\n";
    return 0;
}