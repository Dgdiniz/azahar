// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <cstring>
#include <deque>
#include "core/arm/fastinterp/fastinterp_types.h"

namespace Core::FastInterp {

// ============================================================================
// TLB-Style Block Cache
// ============================================================================
// Fixed-size, 4-way set-associative block cache (chosen over unordered_map for
// O(1) lookups with no per-entry allocation), with LRU replacement.

/// Number of sets in the cache (power of 2)
/// 16384 sets * 4 ways * ~660 bytes per block = ~43MB cache once every entry has had a block:
/// a large game runs some 18000 of them in one scene. Memory is taken as the entries fill.
constexpr size_t CACHE_SETS = 16384;

/// Number of ways per set (associativity)
constexpr size_t CACHE_WAYS = 4;

/// Total number of cache entries
constexpr size_t CACHE_SIZE = CACHE_SETS * CACHE_WAYS;

/// Invalid tag marker (a guest PC of 0xFFFFFFFF can never be a real block start)
constexpr u32 INVALID_TAG = 0xFFFFFFFF;

/// Set-associative block cache with LRU replacement
class BlockCache {
public:
    BlockCache() {
        Clear();
    }

    /// Clear all cache entries
    void Clear() {
        tags_.fill(INVALID_TAG);
        for (auto& block : pool_) {
            block.inst_count = 0;
            block.chain_target = nullptr; // Prevent dangling pointers
        }
        std::memset(lru_state_.data(), 0, lru_state_.size());
        code_pages_.fill(0);
    }

    /// Record that a decoded block covers [start_addr, end_addr). Must be called
    /// once the block's end_pc is known so InvalidateRange can skip pages that
    /// hold no decoded code.
    void MarkCode(u32 start_addr, u32 end_addr) {
        const u32 last = (end_addr > start_addr ? end_addr - 1 : start_addr) >> PAGE_BITS;
        for (u32 page = start_addr >> PAGE_BITS; page <= last; ++page) {
            code_pages_[page >> 6] |= u64{1} << (page & 63);
        }
    }

    /// Invalidate cache entries whose decoded range intersects [start_addr, start_addr+length)
    void InvalidateRange(u32 start_addr, u32 length) {
        // Set indices are hashed, so an address range does not map to a set
        // range: walk every entry and match on the block's own address range.
        // inst_count is zeroed so surviving pointers to the entry (chain
        // targets) fizzle instead of executing the stale decode.
        if (length == 0) {
            return;
        }
        const u64 end_addr = static_cast<u64>(start_addr) + length;
        const u32 first_page = start_addr >> PAGE_BITS;
        const u32 last_page = static_cast<u32>((end_addr - 1) >> PAGE_BITS);
        // Fast path: HLE relocation (LDR:RO) patches thousands of single words,
        // mostly data. Scanning all CACHE_SIZE blocks (~10MB) per word stalled
        // scene transitions for seconds; most ranges touch no decoded code.
        bool has_code = false;
        for (u32 page = first_page; page <= last_page && !has_code; ++page) {
            has_code = (code_pages_[page >> 6] >> (page & 63)) & 1;
        }
        if (!has_code) {
            return;
        }
        for (size_t i = 0; i < CACHE_SIZE; ++i) {
            if (tags_[i] == INVALID_TAG) {
                continue;
            }
            if (blocks_[i]->start_pc < end_addr && blocks_[i]->end_pc > start_addr) {
#ifdef FASTINTERP_RECOMPILER
                Release(i);
#endif
                tags_[i] = INVALID_TAG;
                blocks_[i]->inst_count = 0;
                blocks_[i]->chain_target = nullptr;
            }
        }
        // Every block overlapping a page fully inside the range was invalidated
        // above, so those pages hold no decoded code anymore.
        for (u32 page = first_page; page <= last_page; ++page) {
            const u64 page_start = static_cast<u64>(page) << PAGE_BITS;
            if (page_start >= start_addr && page_start + (u64{1} << PAGE_BITS) <= end_addr) {
                code_pages_[page >> 6] &= ~(u64{1} << (page & 63));
            }
        }
    }

    /// Look up a block by PC (returns nullptr if not found)
    BasicBlock* Lookup(u32 pc) {
        u32 set_idx = GetSetIndex(pc);
        u32 base = set_idx * CACHE_WAYS;

        for (u32 way = 0; way < CACHE_WAYS; ++way) {
            if (tags_[base + way] == pc) {
                UpdateLRU(set_idx, way);
                return blocks_[base + way];
            }
        }
        return nullptr;
    }

    /// Look up a block, allocating an LRU victim on miss; sets was_hit
    BasicBlock* LookupOrAllocate(u32 pc, bool& was_hit) {
        u32 set_idx = GetSetIndex(pc);
        u32 base = set_idx * CACHE_WAYS;

        for (u32 way = 0; way < CACHE_WAYS; ++way) {
            if (tags_[base + way] == pc) {
                UpdateLRU(set_idx, way);
                was_hit = true;
                return blocks_[base + way];
            }
        }

        was_hit = false;
        u32 victim_way = GetLRUVictim(set_idx);
        if (blocks_[base + victim_way] == nullptr) {
            blocks_[base + victim_way] = &pool_.emplace_back();
        }
        BasicBlock& block = *blocks_[base + victim_way];
#ifdef FASTINTERP_RECOMPILER
        Release(base + victim_way);
        block.run_limit = COMPILE_THRESHOLD;
#endif

        tags_[base + victim_way] = pc;
        block.start_pc = pc;
        block.end_pc = pc;
        block.inst_count = 0;
        block.exec_count = 0;
        block.flags = 0;
        block.chain_target = nullptr;

        UpdateLRU(set_idx, victim_way);
        return &block;
    }

#ifdef FASTINTERP_RECOMPILER
    /// Look up a block without noting that it's used
    BasicBlock* Find(u32 pc) {
        const u32 base = GetSetIndex(pc) * CACHE_WAYS;
        for (u32 way = 0; way < CACHE_WAYS; ++way) {
            if (tags_[base + way] == pc) {
                return blocks_[base + way];
            }
        }
        return nullptr;
    }

    /// Set what to call before a block that is part of compiled code is discarded
    void SetReleaser(void (*releaser)(void* context, BasicBlock* block), void* context) {
        releaser_ = releaser;
        releaser_context_ = context;
    }
#endif

private:
    /// Hash a PC to a set index. Multiply-xor-shift spreads the aligned,
    /// clustered PCs of real code across sets better than bit extraction.
    static u32 GetSetIndex(u32 pc) {
        constexpr u32 HASH_MULT = 0x9E3779B9; // 2^32 / golden ratio
        u32 hash = pc * HASH_MULT;
        hash ^= (hash >> 16);
        return (hash >> 4) & (CACHE_SETS - 1);
    }

    /// Update LRU state when way is accessed
    void UpdateLRU(u32 set_idx, u32 accessed_way) {
        // Simple pseudo-LRU using a 4-bit field per set
        // Bit i is set if way i was recently used
        u8& lru = lru_state_[set_idx];
        lru |= (1 << accessed_way);
        if (lru == 0x0F) {
            // All ways recently used, clear except accessed
            lru = (1 << accessed_way);
        }
    }

    /// Get LRU victim for eviction
    u32 GetLRUVictim(u32 set_idx) {
        u8 lru = lru_state_[set_idx];
#ifdef FASTINTERP_RECOMPILER
        // Compiled code doesn't come here for the blocks it's made of, so their use isn't noted:
        // the others go first
        for (const u8 used : {lru, u8{0}}) {
            for (u32 way = 0; way < CACHE_WAYS; ++way) {
                const u32 i = set_idx * CACHE_WAYS + way;
                if (!(used & (1 << way)) &&
                    (tags_[i] == INVALID_TAG || !blocks_[i]->IsCompiled())) {
                    return way;
                }
            }
        }
#endif
        // Find first way that wasn't recently used
        for (u32 way = 0; way < CACHE_WAYS; ++way) {
            if (!(lru & (1 << way))) {
                return way;
            }
        }
        // All recently used, pick way 0
        return 0;
    }

#ifdef FASTINTERP_RECOMPILER
    void Release(size_t i) {
        if (tags_[i] != INVALID_TAG && blocks_[i]->IsCompiled()) {
            releaser_(releaser_context_, blocks_[i]);
        }
    }

    void (*releaser_)(void* context, BasicBlock* block) = nullptr;
    void* releaser_context_ = nullptr;
#endif

    // Tags hold the full PC, so a match needs no start_pc re-check. Split from
    // the blocks (structure-of-arrays): a 4-way set probe touches one cache
    // line of tags instead of 4 far-apart block headers.
    std::array<u32, CACHE_SIZE> tags_;
    std::array<BasicBlock*, CACHE_SIZE> blocks_{}; // In pool_, or nullptr if never used
    std::deque<BasicBlock> pool_;
    std::array<u8, CACHE_SETS> lru_state_;

    /// One bit per 4KB guest page that may hold decoded blocks (conservative:
    /// evicted blocks leave their bit set until the page is invalidated).
    static constexpr u32 PAGE_BITS = 12;
    std::array<u64, (u64{1} << (32 - PAGE_BITS)) / 64> code_pages_;
};

} // namespace Core::FastInterp
