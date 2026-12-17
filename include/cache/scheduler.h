#pragma once
/// kv-cache-conductor  –  memory-pressure-aware sequence scheduler
/// ═══════════════════════════════════════════════════════════════

#include "cache/types.h"
#include <chrono>
#include <functional>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <vector>

namespace kvc {

/// Decides which sequences to admit, preempt, or resume
/// based on current GPU memory pressure and sequence priorities.
class Scheduler {
public:
    struct Config {
        uint32_t max_running_sequences  = 256;
        uint32_t preempt_batch_size     = 4;     // preempt this many at once
        float    priority_decay_rate    = 0.001f; // decay per second idle
        bool     enable_priority_aging  = true;
    };

    explicit Scheduler(const Config& cfg);

    /// Register a new sequence waiting for admission
    void enqueue(SeqId id, float priority, uint32_t estimated_blocks);

    /// Remove a sequence from all queues
    void remove(SeqId id);

    /// Make a scheduling decision given current pressure
    ScheduleDecision decide(
        PressureLevel pressure,
        uint32_t free_blocks,
        double fragmentation,
        const std::unordered_map<SeqId, SequenceState>& active_seqs
    );

    /// Mark a sequence as preempted (swapped out)
    void mark_preempted(SeqId id);

    /// Pending queue size
    uint32_t pending_count() const;

    /// Preempted queue size
    uint32_t preempted_count() const;

private:
    Config cfg_;

    struct WaitingSeq {
        SeqId    id;
        float    priority;
        uint32_t estimated_blocks;
        std::chrono::steady_clock::time_point enqueued_at;

        bool operator<(const WaitingSeq& o) const {
            return priority < o.priority;  // max-heap by priority
        }
    };

    std::priority_queue<WaitingSeq> waiting_;
    std::vector<WaitingSeq>         preempted_;

    mutable std::mutex mu_;

    // Select sequences to preempt: lowest priority, longest idle
    std::vector<SeqId> select_preempt_victims(
        const std::unordered_map<SeqId, SequenceState>& active,
        uint32_t count
    ) const;
};

}  // namespace kvc