/// kv-cache-conductor  –  unit tests
/// ═══════════════════════════════════════════════════════════════

#include "cache/cache_manager.h"
#include "cache/block_allocator.h"
#include "cache/page_table.h"
#include "cache/scheduler.h"

#include <cassert>
#include <iostream>
#include <memory>

using namespace kvc;

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name)                                        \
    do {                                                  \
        std::cout << "  [TEST] " << #name << "... ";      \
        try {                                             \
            test_##name();                                \
            std::cout << "PASS\n";                        \
            tests_passed++;                               \
        } catch (const std::exception& e) {               \
            std::cout << "FAIL: " << e.what() << "\n";    \
            tests_failed++;                               \
        }                                                 \
    } while (0)

#define ASSERT_TRUE(cond)                                             \
    do { if (!(cond)) throw std::runtime_error(                       \
        std::string("Assertion failed: ") + #cond +                   \
        " at line " + std::to_string(__LINE__)); } while(0)

#define ASSERT_EQ(a, b)                                               \
    do { if ((a) != (b)) throw std::runtime_error(                    \
        std::string("Expected ") + std::to_string(b) +               \
        " but got " + std::to_string(a) +                             \
        " at line " + std::to_string(__LINE__)); } while(0)

static BlockAllocator::Config small_alloc_config() {
    BlockAllocator::Config cfg;
    cfg.pool_size_bytes = 4 * 1024 * 1024;  // 4 MB
    cfg.gpu_device_id = 0;
    cfg.geometry.tokens_per_block = 16;
    cfg.geometry.head_dim = 64;
    cfg.geometry.num_layers = 2;
    cfg.geometry.num_kv_heads = 2;
    return cfg;
}

// ── Test: allocator basic alloc/free ─────────────────────────
void test_allocator_basic() {
    auto cfg = small_alloc_config();
    BlockAllocator alloc(cfg);

    uint32_t total = alloc.total_blocks();
    ASSERT_TRUE(total > 0);
    ASSERT_EQ(alloc.free_count(), total);

    AllocStatus status;
    auto blocks = alloc.allocate(10, status);
    ASSERT_EQ(status, AllocStatus::kOk);
    ASSERT_EQ(blocks.size(), 10u);
    ASSERT_EQ(alloc.free_count(), total - 10);

    alloc.free(blocks);
    ASSERT_EQ(alloc.free_count(), total);
}

// ── Test: allocator OOM ──────────────────────────────────────
void test_allocator_oom() {
    auto cfg = small_alloc_config();
    BlockAllocator alloc(cfg);

    AllocStatus status;
    auto blocks = alloc.allocate(alloc.total_blocks() + 1, status);
    ASSERT_EQ(status, AllocStatus::kOOM);
    ASSERT_TRUE(blocks.empty());
}

// ── Test: CoW copy ───────────────────────────────────────────
void test_cow_copy() {
    auto cfg = small_alloc_config();
    BlockAllocator alloc(cfg);

    AllocStatus status;
    auto blocks = alloc.allocate(1, status);
    ASSERT_EQ(status, AllocStatus::kOk);
    BlockId orig = blocks[0];

    // Single ref → cow_copy returns same block
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    BlockId same = alloc.cow_copy(orig, stream);
    ASSERT_EQ(same, orig);

    // Add a ref → now it's shared
    alloc.ref({orig});
    ASSERT_EQ(alloc.ref_count(orig), 2u);

    // cow_copy now creates a new block
    BlockId copy = alloc.cow_copy(orig, stream);
    ASSERT_TRUE(copy != orig);
    ASSERT_TRUE(copy != kInvalidBlock);
    ASSERT_EQ(alloc.ref_count(orig), 1u);
    ASSERT_EQ(alloc.ref_count(copy), 1u);

    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);

    alloc.free({orig, copy});
}

// ── Test: page table translate ───────────────────────────────
void test_page_table() {
    auto cfg = small_alloc_config();
    auto alloc = std::make_shared<BlockAllocator>(cfg);

    PageTable pt(1, cfg.geometry, alloc);
    AllocStatus status = pt.extend(48);  // 3 blocks per (layer,head)
    ASSERT_EQ(status, AllocStatus::kOk);
    ASSERT_EQ(pt.seq_len(), 48u);

    // Translate first token
    auto addr = pt.translate(0, 0, 0);
    ASSERT_TRUE(addr.block != kInvalidBlock);
    ASSERT_EQ(addr.offset, 0u);

    // Translate token 20 → block index 1, offset 4
    addr = pt.translate(0, 0, 20);
    ASSERT_EQ(addr.offset, 4u);  // 20 % 16 = 4

    // Translate token 47 → block index 2, offset 15
    addr = pt.translate(0, 0, 47);
    ASSERT_EQ(addr.offset, 15u);  // 47 % 16 = 15
}

// ── Test: page table fork (CoW) ──────────────────────────────
void test_page_table_fork() {
    auto cfg = small_alloc_config();
    auto alloc = std::make_shared<BlockAllocator>(cfg);

    PageTable pt(1, cfg.geometry, alloc);
    pt.extend(32);

    uint32_t blocks_before = alloc->free_count();
    auto forked = pt.fork(2);

    // Fork should NOT allocate new blocks (zero-copy)
    ASSERT_EQ(alloc->free_count(), blocks_before);
    ASSERT_EQ(forked->seq_len(), 32u);

    // Both should translate to same physical blocks
    auto addr1 = pt.translate(0, 0, 0);
    auto addr2 = forked->translate(0, 0, 0);
    ASSERT_EQ(addr1.block, addr2.block);
}

// ── Test: page table truncate ────────────────────────────────
void test_page_table_truncate() {
    auto cfg = small_alloc_config();
    auto alloc = std::make_shared<BlockAllocator>(cfg);

    PageTable pt(1, cfg.geometry, alloc);
    pt.extend(64);  // 4 blocks per (layer,head)

    uint32_t blocks_held = pt.block_count();
    ASSERT_TRUE(blocks_held > 0);

    pt.truncate(16);  // 1 block per (layer,head)
    ASSERT_EQ(pt.seq_len(), 16u);
    ASSERT_TRUE(pt.block_count() < blocks_held);
}

// ── Test: cache manager lifecycle ────────────────────────────
void test_cache_manager() {
    CacheManager::Config cfg;
    cfg.alloc_config = small_alloc_config();
    cfg.max_sequences = 64;

    CacheManager mgr(cfg);

    auto result = mgr.create_sequence(1, 32);
    ASSERT_TRUE(result.status == AllocStatus::kOk);
    ASSERT_TRUE(mgr.has_sequence(1));
    ASSERT_EQ(mgr.sequence_count(), 1u);

    result = mgr.extend_sequence(1, 16);
    ASSERT_TRUE(result.status == AllocStatus::kOk);

    mgr.destroy_sequence(1);
    ASSERT_TRUE(!mgr.has_sequence(1));
    ASSERT_EQ(mgr.sequence_count(), 0u);
}

// ── Test: fork via cache manager ─────────────────────────────
void test_cache_manager_fork() {
    CacheManager::Config cfg;
    cfg.alloc_config = small_alloc_config();
    cfg.max_sequences = 64;

    CacheManager mgr(cfg);
    mgr.create_sequence(1, 64);

    auto result = mgr.fork_sequence(1, 2);
    ASSERT_TRUE(result.status == AllocStatus::kOk);
    ASSERT_EQ(mgr.sequence_count(), 2u);

    auto m = mgr.metrics();
    ASSERT_TRUE(m.cow_copies_total >= 1);
}

// ── Test: scheduler decisions ────────────────────────────────
void test_scheduler() {
    Scheduler::Config cfg;
    cfg.max_running_sequences = 10;
    Scheduler sched(cfg);

    for (int i = 0; i < 5; ++i) {
        sched.enqueue(static_cast<SeqId>(i), 0.5f + i * 0.1f, 10);
    }

    std::unordered_map<SeqId, SequenceState> active;
    auto decision = sched.decide(PressureLevel::kLow, 100, 0.0, active);

    ASSERT_EQ(decision.admit.size(), 5u);
    ASSERT_TRUE(decision.preempt.empty());
}

// ════════════════════════════════════════════════════════════════
int main() {
    std::cout << "═══ KV-Cache Conductor — Unit Tests ═══\n\n";

    TEST(allocator_basic);
    TEST(allocator_oom);
    TEST(cow_copy);
    TEST(page_table);
    TEST(page_table_fork);
    TEST(page_table_truncate);
    TEST(cache_manager);
    TEST(cache_manager_fork);
    TEST(scheduler);

    std::cout << "\n═══ Results: " << tests_passed << " passed, "
              << tests_failed << " failed ═══\n";

    return tests_failed > 0 ? 1 : 0;
}