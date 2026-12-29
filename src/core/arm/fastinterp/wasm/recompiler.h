// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Recompiler for a web page. The interpreter decodes the console's code into blocks and runs them.
// Those that run often wait in a queue, and are written as WebAssembly a few dozen at a time, once
// in a while: a module costs the browser about the same time whether it holds one function or many.

#pragma once

#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>
#include "core/arm/fastinterp/wasm/compiler.h"

namespace Core::FastInterp::Wasm {

/// Chooses the blocks of a processor that are worth compiling, and keeps what was compiled
class Recompiler {
public:
    /// Compiles nothing unless it's enabled
    Recompiler(bool enabled, InterpreterState& state, BlockCache& cache,
               Memory::MemorySystem& memory, u32 (*end_group)(void* context, u32 progress),
               void* context);
    ~Recompiler();

    /// A block has run as many times as its run_limit says
    void NoteRuns(BasicBlock* block);

    /// Called between time slices: compiles the blocks that wait, if it's time
    void NextSlice() {
        if (++slices >= BATCH_PERIOD && (urgent || queue.size() >= BATCH_WANTED)) {
            CompileQueue();
        }
    }

    /// Runs the compiled code that starts with a block. See TICK_BITS for what it takes and
    /// returns.
    static u32 Run(const BasicBlock* block, u32 progress) {
        return reinterpret_cast<u32 (*)(u32)>(static_cast<uintptr_t>(block->entry))(progress);
    }
    /// Gives a block's code its place in the table other code finds it by. There are fewer places
    /// than addresses, so two blocks may want the same one: the last one that was missed has it.
    void PutInTable(const BasicBlock* block) {
        EntryFor(entries.get(), block->start_pc) = {block->start_pc, block->entry};
    }

    /// Where the interpreter goes on after HAND_OVER
    BasicBlock* ResumeBlock() const {
        return processor.resume_block;
    }
    const DecodedInst* ResumeInst() const {
        return processor.resume_inst;
    }

    /// Forgets the code that a block is part of: it is about to be discarded, or decoded again
    void Release(BasicBlock* block);
    void ReleaseAll();

private:
    /// The most blocks to start compiling from in one go, and how many time slices to wait before
    /// the next ones
    static constexpr std::size_t BATCH_SIZE = 64;
    static constexpr u32 BATCH_PERIOD = 64;
    /// Blocks wait until there are this many of them, or until one has run this many times
    static constexpr std::size_t BATCH_WANTED = 32;
    static constexpr u32 URGENT_RUNS = 2000;
    /// With more than these, all are let go, and what still runs is compiled again: the browser
    /// keeps the code of every scene played since
    static constexpr std::size_t MAX_REGIONS = 16384;

    struct Compiled {
        u32 function;
        std::vector<BasicBlock*> blocks; // The first one is where it starts
    };

    void CompileQueue();
    void Release(Compiled* compiled);

    const bool enabled;
    Processor processor;
    std::unique_ptr<Entry[]> entries;

    struct Waiting {
        BasicBlock* block;
        u32 pc;        // The block may have been discarded since, or be another one's by now
        bool compiled; // It was already part of the code of others
    };
    std::deque<Waiting> queue;
    /// One of them has run a lot since
    bool urgent = false;
    /// Time slices since the last ones were compiled
    u32 slices = 0;

    std::unordered_map<Compiled*, std::unique_ptr<Compiled>> regions;
    /// The regions each block is part of
    std::unordered_map<BasicBlock*, std::vector<Compiled*>> regions_of;
};

} // namespace Core::FastInterp::Wasm
