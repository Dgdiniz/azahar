// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#ifdef __EMSCRIPTEN__

#include <algorithm>
#include "core/arm/fastinterp/wasm/recompiler.h"

namespace Core::FastInterp::Wasm {

namespace {
constexpr u32 NEVER = ~0u;

// The entries of the page's function table that are ours and free. The table never gets smaller,
// and every savestate that is loaded makes the processors again: they share them.
std::vector<u32> free_functions;
constexpr u32 TABLE_GROWTH = 1024;

u32 TakeFunction() {
    if (free_functions.empty()) {
        const u32 first = GrowTable(TABLE_GROWTH);
        for (u32 i = TABLE_GROWTH; i-- > 0;) {
            free_functions.push_back(first + i);
        }
    }
    const u32 function = free_functions.back();
    free_functions.pop_back();
    return function;
}

// What an entry with no compiled code leads to
u32 GoOn(u32 progress) {
    return progress;
}
Entry EmptyEntry() {
    return {0, static_cast<u32>(reinterpret_cast<uintptr_t>(GoOn))};
}
} // namespace

Recompiler::Recompiler(bool enabled, InterpreterState& state, BlockCache& cache,
                       Memory::MemorySystem& memory, u32 (*end_group)(void* context, u32 progress),
                       void* context)
    : enabled(enabled), processor{state, cache, memory, nullptr, end_group, context} {
    cache.SetReleaser(
        [](void* self, BasicBlock* block) { static_cast<Recompiler*>(self)->Release(block); },
        this);
}

Recompiler::~Recompiler() {
    ReleaseAll();
}

void Recompiler::NoteRuns(BasicBlock* block) {
    if (!enabled || block->IsThumb()) {
        block->run_limit = NEVER;
        return;
    }
    if (block->IsQueued()) {
        urgent = true;
        block->run_limit = NEVER;
        return;
    }
    block->SetQueued(true);
    block->run_limit = std::max(block->exec_count, URGENT_RUNS - 1) + 1;
    queue.push_back({block, block->start_pc, block->IsCompiled()});
}

void Recompiler::CompileQueue() {
    slices = 0;
    urgent = false;
    if (regions.size() > MAX_REGIONS) {
        ReleaseAll();
        return;
    }
    if (!entries) {
        entries = std::make_unique_for_overwrite<Entry[]>(ENTRIES);
        std::fill_n(entries.get(), ENTRIES, EmptyEntry());
        processor.entries = entries.get();
    }

    Module module;
    std::vector<Compiled*> added;
    while (!queue.empty() && added.size() < BATCH_SIZE) {
        const auto [head, pc, was_compiled] = queue.front();
        queue.pop_front();
        if (head->start_pc != pc || head->inst_count == 0 || !head->IsQueued()) {
            continue;
        }
        head->SetQueued(false);
        if (head->IsCompiled() && !was_compiled) {
            // It has just become part of the code of another, and may not be run apart any more
            head->run_limit = head->exec_count + COMPILE_THRESHOLD;
            continue;
        }
        const u32 function = TakeFunction();
        Region region;
        if (!CompileRegion(processor, head, region, module, function)) {
            free_functions.push_back(function);
            head->run_limit = NEVER;
            continue;
        }
        auto compiled = std::make_unique<Compiled>();
        compiled->function = function;
        for (const Node& node : region.nodes) {
            if (node.order >= 0) {
                compiled->blocks.push_back(node.block);
                node.block->SetCompiled(true);
                regions_of[node.block].push_back(compiled.get());
            }
        }
        added.push_back(compiled.get());
        regions.emplace(compiled.get(), std::move(compiled));
    }
    if (module.Empty()) {
        return;
    }
    if (!Instantiate(module)) {
        // The interpreter runs them for good
        for (Compiled* compiled : added) {
            BasicBlock* head = compiled->blocks[0];
            Release(compiled);
            head->run_limit = NEVER;
        }
        return;
    }
    for (Compiled* compiled : added) {
        BasicBlock* head = compiled->blocks[0];
        head->entry = compiled->function;
        head->first_opcode = head->instructions[0].opcode;
        head->instructions[0].opcode = Opcode::Compiled;
        head->run_limit = NEVER;
        EntryFor(entries.get(), head->start_pc) = {head->start_pc, compiled->function};
    }
}

void Recompiler::Release(BasicBlock* block) {
    const auto it = regions_of.find(block);
    if (it == regions_of.end()) {
        return;
    }
    const std::vector<Compiled*> of_block = it->second;
    for (Compiled* compiled : of_block) {
        Release(compiled);
    }
}

void Recompiler::Release(Compiled* compiled) {
    BasicBlock* head = compiled->blocks[0];
    if (head->instructions[0].opcode == Opcode::Compiled) {
        head->instructions[0].opcode = head->first_opcode;
        // It's compiled again once it has run enough
        head->run_limit = head->exec_count + COMPILE_THRESHOLD;
        Entry& entry = EntryFor(entries.get(), head->start_pc);
        if (entry.function == compiled->function) {
            entry = EmptyEntry();
        }
        ClearEntry(compiled->function);
    }
    free_functions.push_back(compiled->function);
    for (BasicBlock* block : compiled->blocks) {
        const auto it = regions_of.find(block);
        std::erase(it->second, compiled);
        if (it->second.empty()) {
            regions_of.erase(it);
            block->SetCompiled(false);
        }
    }
    regions.erase(compiled);
}

void Recompiler::ReleaseAll() {
    while (!regions.empty()) {
        Release(regions.begin()->first);
    }
}

} // namespace Core::FastInterp::Wasm

#endif
