// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include "core/arm/fastinterp/fastinterp_cache.h"
#include "core/arm/fastinterp/wasm/region.h"
#include "core/arm/fastinterp/wasm/wasm_code.h"

namespace Memory {
class MemorySystem;
}

namespace Core::FastInterp::Wasm {

// Compiled code takes, and returns, how far the group of blocks the interpreter is running has
// got: the ticks of those run so far, and above them how many have gone on to another.
constexpr u32 TICK_BITS = 24;
constexpr u32 TICK_MASK = (1u << TICK_BITS) - 1;
constexpr u32 ONE_CHAIN = 1u << TICK_BITS;
constexpr u32 CHAIN_MASK = 0x1F;
/// How many blocks a group has after the first one, as in ARM_FastInterp::ExecuteBlock
constexpr u32 MAX_CHAINS = 16;
// And in the last bits of what it returns, what comes next: the block at the PC, one of the
// interpreter's instructions, or nothing more in this time slice.
constexpr u32 HAND_OVER = 1u << 30;
constexpr u32 STOP = 1u << 31;

/// Where compiled code starts, by address. That of Thumb code has bit 0 set.
struct Entry {
    u32 pc;
    u32 function;
};
constexpr u32 ENTRIES = 1 << 17;
/// An address and itself shifted by this choose the entry: a game's code is larger than the table
constexpr u32 ENTRY_FOLD = 13;

/// The processor compiled code is for: its addresses are part of the code
struct Processor {
    InterpreterState& state;
    BlockCache& cache;
    Memory::MemorySystem& memory;
    Entry* entries;
    /// Called when a group can have no more blocks: returns 0 to go on with another one, or STOP
    u32 (*end_group)(void* context, u32 progress);
    void* context;
    /// The instruction the interpreter goes on with after HAND_OVER, and its block
    const DecodedInst* resume_inst = nullptr;
    BasicBlock* resume_block = nullptr;
};

/// Finds the blocks that go with this one, and writes the function that runs them. Returns false
/// if not even its first instruction can be compiled.
bool CompileRegion(Processor& processor, BasicBlock* head, Region& region, Module& module,
                   u32 table_index);

inline Entry& EntryFor(Entry* entries, u32 pc) {
    return entries[((pc ^ (pc >> ENTRY_FOLD)) >> 2) & (ENTRIES - 1)];
}

} // namespace Core::FastInterp::Wasm
