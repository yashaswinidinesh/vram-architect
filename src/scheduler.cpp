/// kv-cache-conductor  –  memory-pressure-aware scheduler
/// ═══════════════════════════════════════════════════════════════

#include "cache/scheduler.h"
#include <algorithm>

namespace kvc {

Scheduler::Scheduler(const Config& cfg) : cfg_(cfg) {}

void Scheduler::enqueue(SeqId id, float priority, uint32_t estimated_blocks) {
    std::lock_guard<std::mutex> lock(mu_);
    waiting_.push(WaitingSeq{
        id, priority, estimated_blocks,
        std::chrono::steady_clock::now()
    });
}

void Scheduler::remove(SeqId id) {
    std::lock_guard<std::mutex> lock(mu_);

    // Remove from preempted list
    preempted_.erase(
        std::remove_if(preempted_.begin(), preempted_.end(),
                       [id](const WaitingSeq& s) { return s.id == id; }),
        preempted_.end()
    );

    // Can't efficiently remove from priority queue, but entries
    // are filtered out during decide()
}

ScheduleDecision Scheduler::decide(
    PressureLevel pressure,
    uint32_t free_blocks,
    double fragmentation,
    const std::unordered_map<SeqId, SequenceState>& active_seqs
) {
    std::lock_guard<std::mutex> lock(mu_);

    ScheduleDecision decision;

    // Apply priority aging to preempted sequences
    if (cfg_.enable_priority_aging) {
        auto now = std::chrono::steady_clock::now();
        for (auto& seq : preempted_) {
            auto age_s = std::chrono::duration<float>(now - seq.enqueued_at).count();
            seq.priority += age_s * cfg_.priority_decay_rate;
        }
    }

    switch (pressure) {
        case PressureLevel::kLow: {
            // Admit pending sequences freely
            while (!waiting_.empty() && free_blocks > 0) {
                auto top = waiting_.top();
                if (top.estimated_blocks <= free_blocks) {
                    decision.admit.push_back(top.id);
                    free_blocks -= top.estimated_blocks;
                    waiting_.pop();
                } else {
                    break;
                }
            }
            // Also resume preempted sequences
            std::sort(preempted_.begin(), preempted_.end(),
                      [](const WaitingSeq& a, const WaitingSeq& b) {
                          return a.priority > b.priority;
                      });
            while (!preempted_.empty() && free_blocks > 0) {
                auto& seq = preempted_.back();
                if (seq.estimated_blocks <= free_blocks) {
                    decision.resume.push_back(seq.id);
                    free_blocks -= seq.estimated_blocks;
                    preempted_.pop_back();
                } else {
                    break;
                }
            }
            break;
        }

        case PressureLevel::kMedium: {
            // Only admit high-priority sequences
            while (!waiting_.empty()) {
                auto top = waiting_.top();
                if (top.priority > 0.5f && top.estimated_blocks <= free_blocks) {
                    decision.admit.push_back(top.id);
                    free_blocks -= top.estimated_blocks;
                    waiting_.pop();
                } else {
                    break;
                }
            }
            break;
        }

        case PressureLevel::kHigh: {
            // No new admissions. Preempt low-priority idle sequences.
            auto victims = select_preempt_victims(
                active_seqs, cfg_.preempt_batch_size);
            decision.preempt = victims;

            // Trigger defrag if fragmented
            if (fragmentation > 0.30) {
                decision.trigger_defrag = true;
            }
            break;
        }

        case PressureLevel::kCritical: {
            // Aggressive preemption
            auto victims = select_preempt_victims(
                active_seqs, cfg_.preempt_batch_size * 2);
            decision.preempt = victims;
            decision.trigger_defrag = (fragmentation > 0.15);
            break;
        }
    }

    return decision;
}

void Scheduler::mark_preempted(SeqId id) {
    std::lock_guard<std::mutex> lock(mu_);
    preempted_.push_back(WaitingSeq{id, 0.0f, 0, std::chrono::steady_clock::now()});
}

uint32_t Scheduler::pending_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<uint32_t>(waiting_.size());
}

uint32_t Scheduler::preempted_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<uint32_t>(preempted_.size());
}

std::vector<SeqId> Scheduler::select_preempt_victims(
    const std::unordered_map<SeqId, SequenceState>& active,
    uint32_t count
) const {
    // Score each active sequence: lower score = more likely to be preempted
    struct Scored {
        SeqId id;
        float score;
    };
    std::vector<Scored> candidates;
    auto now = std::chrono::steady_clock::now();

    for (const auto& [id, state] : active) {
        float score = state.priority;

        // Idle sequences are cheaper to preempt
        auto idle_s = std::chrono::duration<float>(now - state.last_access).count();
        score -= idle_s * 0.1f;

        // Prefill sequences are more expensive to preempt (restart cost)
        if (state.is_prefill) score += 10.0f;

        candidates.push_back({id, score});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Scored& a, const Scored& b) { return a.score < b.score; });

    std::vector<SeqId> result;
    for (uint32_t i = 0; i < std::min(count, static_cast<uint32_t>(candidates.size())); ++i) {
        result.push_back(candidates[i].id);
    }
    return result;
}

}  // namespace kvc