// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Writes the instructions the interpreter has decoded as WebAssembly. What each of them does is
// what its handler in ../handlers does, and it takes the same ticks: the machine goes through the
// same states whether its code is compiled or not.

#ifdef __EMSCRIPTEN__

#include <algorithm>
#include <array>
#include "core/arm/fastinterp/wasm/compiler.h"
#include "core/memory.h"

namespace Core::FastInterp::Wasm {

namespace {

// A region has the blocks of one function of the game, or of part of it. With those of the
// functions it calls, the code written is twice as large, and no faster.
constexpr std::size_t MAX_NODES = 16;
constexpr u32 MAX_INSTRUCTIONS = 150;
/// A block joins the region of one that runs up to this many times as often
constexpr u32 RUN_SHARE = 16;

constexpr u32 ALWAYS = 0xE;
constexpr u32 PROGRESS = 0; // The parameter of every function
constexpr u32 NONE = ~0u;

constexpr u32 PACKED_N = 1u << 31;
constexpr u32 PACKED_Z = 1u << 30;
constexpr u32 PACKED_C = 1u << 29;
constexpr u32 PACKED_V = 1u << 28;

// A module's addresses have 32 bits
template <typename T>
u32 AddressOf(const T* p) {
    return static_cast<u32>(reinterpret_cast<uintptr_t>(p));
}

// ============================================================================
// Called by compiled code
// ============================================================================

u32 Read8(Memory::MemorySystem* memory, u32 addr) {
    return memory->Read8(addr);
}
u32 Read16(Memory::MemorySystem* memory, u32 addr) {
    return memory->Read16(addr);
}
u32 Read32(Memory::MemorySystem* memory, u32 addr) {
    return memory->Read32(addr);
}
void Write8(Memory::MemorySystem* memory, u32 addr, u32 value) {
    memory->Write8(addr, static_cast<u8>(value));
}
void Write16(Memory::MemorySystem* memory, u32 addr, u32 value) {
    memory->Write16(addr, static_cast<u16>(value));
}
void Write32(Memory::MemorySystem* memory, u32 addr, u32 value) {
    memory->Write32(addr, value);
}

// The words of a transfer that isn't all in one page of memory
std::array<u32, 32> words_apart;

u32 ReadWords(Memory::MemorySystem* memory, u32 addr, u32 count) {
    for (u32 i = 0; i < count; i++) {
        words_apart[i] = memory->Read32(addr + i * 4);
    }
    return AddressOf(words_apart.data());
}
void WriteWords(Memory::MemorySystem* memory, u32 addr, u32 count) {
    for (u32 i = 0; i < count; i++) {
        memory->Write32(addr + i * 4, words_apart[i]);
    }
}

u32 PackFlags(u32 kind, u32 result, u32 left, u32 right, u32 carry, u32 packed) {
    LazyFlags flags{static_cast<FlagOp>(kind), result, left, right, carry, packed};
    return flags.GetPacked();
}

// ============================================================================

class RegionWriter {
public:
    RegionWriter(const Processor& processor, Region& region, Module& module)
        : processor(processor), state(processor.state), region(region), module(module),
          entry_type(module.AddType({I32}, {I32})), tail_calls(HasTailCalls()), f(1) {}

    /// Finds out what a block does when it starts with the flags in this form
    void LookAt(int index, FlagForm form) {
        // What it writes is thrown away
        Function scratch(1);
        std::swap(f, scratch);
        const Locals kept = locals;
        locals = {};
        looking = true;

        Node& node = region.nodes[index];
        node.form = form;
        node.has_branch = false;
        node.has_next = false;
        node.calls = false;
        node.left_early = false;
        node.compiled = node.block->inst_count;
        WriteBlock(index);
        node.form_after = here.form;
        node.uses = here.uses;
        node.writes = here.writes;
        node.overwrites = here.overwrites;

        looking = false;
        locals = kept;
        std::swap(f, scratch);
    }

    /// Writes the function, once all that is in the nodes is known
    Function Write() {
        labels.resize(region.nodes.size());
        LoadRegisters(region.nodes[0].live);
        WriteTree(0);
        f.Do(op_unreachable);
        return std::move(f);
    }

private:
    // ------------------------------------------------------------------------
    // The blocks
    // ------------------------------------------------------------------------

    /// Writes a node, then those it dominates
    void WriteTree(int index) {
        const std::vector<Node>& nodes = region.nodes;
        // More than one node leads to these, so they can't be written where the branch is. The
        // last ones in order come first, since the others may lead to them.
        std::vector<int> merges;
        for (int i = 0; i < static_cast<int>(nodes.size()); i++) {
            if (nodes[i].merge && nodes[i].dominator == index && nodes[i].order >= 0 &&
                i != index) {
                merges.push_back(i);
            }
        }
        std::sort(merges.begin(), merges.end(),
                  [&](int a, int b) { return nodes[a].order > nodes[b].order; });

        if (nodes[index].loop) {
            labels[index].start = f.Loop();
        }
        for (const int merge : merges) {
            labels[merge].place = f.Block();
        }
        WriteBlock(index);
        for (auto it = merges.rbegin(); it != merges.rend(); ++it) {
            f.End();
            WriteTree(*it);
        }
        if (nodes[index].loop) {
            f.End();
        }
    }

    void WriteBlock(int index) {
        Node& node = region.nodes[index];
        const BasicBlock& block = *node.block;
        here = {};
        here.node = index;
        here.pc = block.start_pc;
        here.form = node.form;
        if (!looking) {
            here.dirty = node.dirty;
        }

        for (u32 i = 0; i < block.inst_count; i++) {
            if (!looking && i == node.compiled) {
                HandOver(i);
                return;
            }
            DecodedInst inst = block.instructions[i];
            if (i == 0) {
                inst.opcode = block.FirstOpcode();
            }
            if (inst.opcode == Opcode::PcSetup) {
                here.has_pc = true;
                here.pc_read = inst.imm32;
                continue;
            }
            here.last = i + 1 == block.inst_count;
            here.ticks += inst.ticks;
            unsupported = false;
            const bool left = WriteInst(inst);
            if (looking && unsupported) {
                // With the PC it reads
                node.compiled = here.has_pc ? i - 1 : i;
                node.left_early = true;
                return;
            }
            if (left) {
                return;
            }
            here.pc += inst.inst_size;
            here.has_pc = false;
        }
        GoTo(false, here.pc);
    }

    /// Leaves the block for one whose address is known
    void GoTo(bool branch, u32 pc) {
        Node& node = region.nodes[here.node];
        if (looking) {
            (branch ? node.has_branch : node.has_next) = true;
            (branch ? node.branch_pc : node.next_pc) = pc;
            return;
        }
        const int to = branch ? node.branch : node.next;
        if (to < 0) {
            Leave(pc);
            return;
        }
        EndBlock([&] {
            StoreRegisters(here.dirty);
            StorePc([&] { f.Int(pc); });
        });
        const Node& target = region.nodes[to];
        if (target.order <= node.order) {
            f.Branch(labels[to].start);
        } else if (target.merge) {
            f.Branch(labels[to].place);
        } else {
            WriteTree(to);
        }
    }

    /// Counts the block that ends. When its group can have no more of them, the processor may
    /// have to stop.
    template <typename Store>
    void EndBlock(Store store) {
        f.Get(PROGRESS);
        f.Int(here.ticks + ONE_CHAIN);
        f.Do(i32_add);
        f.Tee(PROGRESS);
        f.Int((MAX_CHAINS + 1) * ONE_CHAIN);
        f.Do(i32_ge_u);
        f.If(Void, Hint::Unlikely);
        f.Int(AddressOf(processor.context));
        f.Get(PROGRESS);
        f.Call(module.Import(processor.end_group, {I32, I32}, {I32}));
        f.Tee(PROGRESS);
        f.If(Void, Hint::Unlikely);
        store();
        f.Get(PROGRESS);
        f.Do(op_return);
        f.End();
        f.End();
    }

    /// Goes on out of the region
    void Leave(u32 pc) {
        StoreRegisters(here.dirty);
        StorePc([&] { f.Int(pc); });
        EndBlock([] {});
        if (tail_calls) {
            const Entry& entry = EntryFor(processor.entries, pc);
            f.Int(0);
            f.Memory(i32_load, AddressOf(&entry.pc));
            f.Int(pc);
            f.Do(i32_eq);
            f.If(Void, Hint::Likely);
            f.Get(PROGRESS);
            f.Int(0);
            f.Memory(i32_load, AddressOf(&entry.function));
            f.ReturnCallIndirect(entry_type);
            f.End();
        }
        f.Get(PROGRESS);
        f.Do(op_return);
    }

    /// Same, to the address in local variable `target`, whose bit 0 says if it's Thumb code
    void LeaveToTarget() {
        if (looking) {
            return;
        }
        const u32 target = Temporary(locals.target);
        StoreRegisters(here.dirty);
        StorePc([&] {
            f.Get(target);
            f.Int(~1u);
            f.Do(i32_and);
        });
        f.Int(0);
        f.Get(target);
        f.Int(1);
        f.Do(i32_and);
        f.Memory(i32_store8, AddressOf(&state.thumb_mode));
        EndBlock([] {});
        if (tail_calls) {
            const u32 entry = Temporary(locals.address);
            f.Get(target);
            f.Get(target);
            f.Int(ENTRY_FOLD);
            f.Do(i32_shr_u);
            f.Do(i32_xor);
            f.Int(1);
            f.Do(i32_shl);
            f.Int((ENTRIES - 1) * sizeof(Entry));
            f.Do(i32_and);
            f.Tee(entry);
            f.Memory(i32_load, AddressOf(&processor.entries->pc));
            f.Get(target);
            f.Do(i32_eq);
            f.If(Void, Hint::Likely);
            f.Get(PROGRESS);
            f.Get(entry);
            f.Memory(i32_load, AddressOf(&processor.entries->function));
            f.ReturnCallIndirect(entry_type);
            f.End();
        }
        f.Get(PROGRESS);
        f.Do(op_return);
    }

    /// Lets the interpreter go on from an instruction of the block
    void HandOver(u32 index) {
        const BasicBlock* block = region.nodes[here.node].block;
        StoreRegisters(here.dirty);
        StorePc([&] { f.Int(here.pc); });
        f.Int(0);
        f.Int(AddressOf(block));
        f.Memory(i32_store, AddressOf(&processor.resume_block));
        f.Int(0);
        f.Int(AddressOf(&block->instructions[index]));
        f.Memory(i32_store, AddressOf(&processor.resume_inst));
        f.Get(PROGRESS);
        f.Int(here.ticks + HAND_OVER);
        f.Do(i32_add);
        f.Do(op_return);
    }

    template <typename Push>
    void StorePc(Push push) {
        f.Int(0);
        push();
        f.Memory(i32_store, AddressOf(&state.regs[15]));
    }

    /// Writes code that leaves the block, for when a condition holds. Returns whether it always
    /// does.
    template <typename Write>
    bool LeaveWhen(u8 cond, Write write) {
        if (cond >= ALWAYS) {
            write();
            return true;
        }
        PushCondition(cond);
        f.If();
        const Here before = here;
        write();
        f.End();
        if (looking) {
            const Here after = here;
            here = before;
            here.uses |= after.uses;
            here.writes |= after.writes;
            region.nodes[here.node].left_early |= !here.last;
        } else {
            here = before;
        }
        return false;
    }

    /// Writes code that runs when a condition holds
    template <typename Write>
    void When(u8 cond, Write write) {
        if (cond >= ALWAYS) {
            write();
            return;
        }
        PushCondition(cond);
        const FlagForm before = here.form;
        f.If();
        here.conditional = true;
        write();
        here.conditional = false;
        f.End();
        if (here.form != before) {
            here.form = FlagForm::Unknown;
        }
    }

    // ------------------------------------------------------------------------
    // Registers
    // ------------------------------------------------------------------------

    static bool IsSingle(u32 reg) {
        return reg >= FirstSingle && reg < Fpscr;
    }

    u32 Local(u32 reg) {
        u32& local = locals.registers[reg];
        if (local == NONE) {
            local = f.AddLocal(IsSingle(reg) ? F32 : I32);
        }
        return local;
    }

    u32 Temporary(u32& local, Type type = I32) {
        if (local == NONE) {
            local = f.AddLocal(type);
        }
        return local;
    }

    void Get(u32 reg) {
        if (!here.overwrites[reg]) {
            here.uses.set(reg);
        }
        f.Get(Local(reg));
    }

    void Set(u32 reg) {
        here.writes.set(reg);
        here.dirty.set(reg);
        if (!here.conditional) {
            here.overwrites.set(reg);
        } else if (!here.overwrites[reg]) {
            here.uses.set(reg); // It may keep its value
        }
        f.Set(Local(reg));
    }

    u32 StateAddress(u32 reg) const {
        if (reg < FirstSingle) {
            return AddressOf(&state.regs[reg]);
        }
        if (reg < Fpscr) {
            return AddressOf(&state.vfp_regs[reg - FirstSingle]);
        }
        switch (reg) {
        case Fpscr:
            return AddressOf(&state.fpscr);
        case FlagKind:
            return AddressOf(&state.lazy_flags.op);
        case FlagResult:
            return AddressOf(&state.lazy_flags.result);
        case FlagLeft:
            return AddressOf(&state.lazy_flags.operand1);
        case FlagRight:
            return AddressOf(&state.lazy_flags.operand2);
        case FlagCarry:
            return AddressOf(&state.lazy_flags.shifter_carry);
        default:
            return AddressOf(&state.lazy_flags.nzcv);
        }
    }

    void LoadRegisters(const RegisterSet& regs) {
        for (u32 reg = 0; reg < RegisterCount; reg++) {
            if (regs[reg]) {
                f.Int(0);
                f.Memory(IsSingle(reg)     ? f32_load
                         : reg == FlagKind ? i32_load8_u
                                           : i32_load,
                         StateAddress(reg));
                f.Set(Local(reg));
            }
        }
    }

    void StoreRegisters(RegisterSet regs) {
        // Some of the fields mean nothing in some forms
        switch (here.form) {
        case FlagForm::Packed:
            regs.reset(FlagResult);
            regs.reset(FlagCarry);
            [[fallthrough]];
        case FlagForm::Logic:
            regs.reset(FlagLeft);
            regs.reset(FlagRight);
            break;
        case FlagForm::Sub:
        case FlagForm::Add:
            regs.reset(FlagCarry);
            regs.reset(FlagPacked);
            break;
        default:
            break;
        }
        for (u32 reg = 0; reg < RegisterCount; reg++) {
            if (regs[reg]) {
                f.Int(0);
                f.Get(Local(reg));
                f.Memory(IsSingle(reg)     ? f32_store
                         : reg == FlagKind ? i32_store8
                                           : i32_store,
                         StateAddress(reg));
            }
        }
    }

    /// Pushes a general register. The PC is only read after a PcSetup.
    void PushReg(u32 reg) {
        if (reg != 15) {
            Get(reg);
            return;
        }
        if (!here.has_pc) {
            unsupported = true;
        }
        f.Int(here.pc_read);
    }

    void PopReg(u32 reg) {
        if (reg == 15) {
            unsupported = true;
            f.Do(op_drop);
            return;
        }
        Set(reg);
    }

    /// Writes a general register if a condition holds
    template <typename Push>
    void SetReg(u8 cond, u32 reg, Push push) {
        push();
        if (cond < ALWAYS && reg != 15) {
            Get(reg);
            PushCondition(cond);
            f.Do(op_select);
        }
        PopReg(reg);
    }

    void PushSingle(u32 reg) {
        if (reg >= 32) {
            unsupported = true;
            reg = 0;
        }
        Get(FirstSingle + reg);
    }
    void PopSingle(u32 reg) {
        if (reg >= 32) {
            unsupported = true;
            reg = 0;
        }
        Set(FirstSingle + reg);
    }
    template <typename Push>
    void SetSingle(u8 cond, u32 reg, Push push) {
        push();
        if (cond < ALWAYS) {
            PushSingle(reg);
            PushCondition(cond);
            f.Do(op_select);
        }
        PopSingle(reg);
    }

    void PushDouble(u32 reg) {
        PushSingle(reg * 2);
        f.Do(i32_reinterpret_f32);
        f.Do(i64_extend_i32_u);
        PushSingle(reg * 2 + 1);
        f.Do(i32_reinterpret_f32);
        f.Do(i64_extend_i32_u);
        f.Long(32);
        f.Do(i64_shl);
        f.Do(i64_or);
        f.Do(f64_reinterpret_i64);
    }
    void PopDouble(u32 reg) {
        const u32 wide = Temporary(locals.wide, I64);
        f.Do(i64_reinterpret_f64);
        f.Tee(wide);
        f.Do(i32_wrap_i64);
        f.Do(f32_reinterpret_i32);
        PopSingle(reg * 2);
        f.Get(wide);
        f.Long(32);
        f.Do(i64_shr_u);
        f.Do(i32_wrap_i64);
        f.Do(f32_reinterpret_i32);
        PopSingle(reg * 2 + 1);
    }

    // ------------------------------------------------------------------------
    // Flags
    // ------------------------------------------------------------------------

    void SetFlagKind(FlagOp op) {
        f.Int(static_cast<u32>(op));
        Set(FlagKind);
    }

    /// Puts the flags in packed form
    void Pack() {
        for (const u32 reg : {FlagKind, FlagResult, FlagLeft, FlagRight, FlagCarry, FlagPacked}) {
            Get(reg);
        }
        f.Call(module.Import(PackFlags, {I32, I32, I32, I32, I32, I32}, {I32}));
        Set(FlagPacked);
        SetFlagKind(FlagOp::None);
        here.form = FlagForm::Packed;
    }

    void KnowForm() {
        if (here.form == FlagForm::Unknown || here.form == FlagForm::Unreached) {
            Pack();
        }
    }

    /// Sets the flags of a subtraction or an addition. Its operands are on the stack.
    void SetArithmeticFlags(FlagForm form) {
        Set(FlagRight);
        Set(FlagLeft);
        Get(FlagLeft);
        Get(FlagRight);
        f.Do(form == FlagForm::Sub ? i32_sub : i32_add);
        Set(FlagResult);
        SetFlagKind(form == FlagForm::Sub ? FlagOp::Sub : FlagOp::Add);
        here.form = form;
    }

    void PushTestedZero(Op op) {
        f.Int(0);
        f.Do(op);
    }

    void PushCompared(Op op, u32 left, u32 right) {
        Get(left);
        Get(right);
        f.Do(op);
    }

    /// Pushes a value whose bit 31 is the V flag of an operation
    void PushOverflow() {
        PushCompared(i32_xor, FlagLeft, here.form == FlagForm::Sub ? FlagRight : FlagResult);
        PushCompared(i32_xor, here.form == FlagForm::Sub ? FlagLeft : FlagRight, FlagResult);
        f.Do(i32_and);
    }

    /// Pushes the C flag as 0 or 1
    void PushCarry() {
        KnowForm();
        switch (here.form) {
        case FlagForm::Sub:
            PushCompared(i32_ge_u, FlagLeft, FlagRight);
            break;
        case FlagForm::Add:
            PushCompared(i32_lt_u, FlagResult, FlagLeft);
            break;
        case FlagForm::Logic:
            Get(FlagCarry);
            break;
        default:
            Get(FlagPacked);
            f.Int(29);
            f.Do(i32_shr_u);
            f.Int(1);
            f.Do(i32_and);
            break;
        }
    }

    /// Leaves the V flag where the logical instructions keep it
    void KeepOverflow() {
        KnowForm();
        if (here.form == FlagForm::Sub || here.form == FlagForm::Add) {
            PushOverflow();
            f.Int(3);
            f.Do(i32_shr_u);
            f.Int(PACKED_V);
            f.Do(i32_and);
            Set(FlagPacked);
        }
    }

    /// Sets N and Z by the value on the stack, and C by local variable `carry`. KeepOverflow()
    /// comes before.
    void SetLogicFlags() {
        Set(FlagResult);
        f.Get(Temporary(locals.carry));
        Set(FlagCarry);
        SetFlagKind(FlagOp::Mov);
        here.form = FlagForm::Logic;
    }

    /// Pushes whether the Z flag is clear
    void PushNotZero() {
        if (here.form == FlagForm::Packed) {
            Get(FlagPacked);
            f.Int(PACKED_Z);
            f.Do(i32_and);
            f.Do(i32_eqz);
        } else {
            Get(FlagResult);
            PushTestedZero(i32_ne);
        }
    }

    /// Pushes a value whose bit 31 is set when N and V differ
    void PushLess() {
        if (here.form == FlagForm::Packed) {
            Get(FlagPacked);
        } else {
            Get(FlagResult);
        }
        if (here.form == FlagForm::Add) {
            PushOverflow();
        } else {
            Get(FlagPacked);
            f.Int(3);
            f.Do(i32_shl);
        }
        f.Do(i32_xor);
    }

    /// Pushes whether a condition holds
    void PushCondition(u8 cond) {
        KnowForm();
        const bool sub = here.form == FlagForm::Sub;
        const bool opposite = (cond & 1) != 0;
        switch (cond >> 1) {
        case 0: // EQ, NE
            if (sub) {
                PushCompared(opposite ? i32_ne : i32_eq, FlagLeft, FlagRight);
                return;
            }
            PushNotZero();
            if (!opposite) {
                f.Do(i32_eqz);
            }
            return;
        case 1: // CS, CC
            if (sub) {
                PushCompared(opposite ? i32_lt_u : i32_ge_u, FlagLeft, FlagRight);
                return;
            }
            PushCarry();
            break;
        case 2: // MI, PL
            Get(here.form == FlagForm::Packed ? FlagPacked : FlagResult);
            PushTestedZero(opposite ? i32_ge_s : i32_lt_s);
            return;
        case 3: // VS, VC
            if (sub || here.form == FlagForm::Add) {
                PushOverflow();
                PushTestedZero(opposite ? i32_ge_s : i32_lt_s);
                return;
            }
            Get(FlagPacked);
            f.Int(PACKED_V);
            f.Do(i32_and);
            PushTestedZero(opposite ? i32_eq : i32_ne);
            return;
        case 4: // HI, LS
            if (sub) {
                PushCompared(opposite ? i32_le_u : i32_gt_u, FlagLeft, FlagRight);
                return;
            }
            PushCarry();
            PushNotZero();
            f.Do(i32_and);
            break;
        case 5: // GE, LT
            if (sub) {
                PushCompared(opposite ? i32_lt_s : i32_ge_s, FlagLeft, FlagRight);
                return;
            }
            PushLess();
            PushTestedZero(opposite ? i32_lt_s : i32_ge_s);
            return;
        case 6: // GT, LE
            if (sub) {
                PushCompared(opposite ? i32_le_s : i32_gt_s, FlagLeft, FlagRight);
                return;
            }
            PushLess();
            PushTestedZero(i32_ge_s);
            PushNotZero();
            f.Do(i32_and);
            break;
        default:
            f.Int(1);
            return;
        }
        if (opposite) {
            f.Do(i32_eqz);
        }
    }

    // ------------------------------------------------------------------------
    // Operands
    // ------------------------------------------------------------------------

    /// Pushes a register shifted by a constant
    void PushShifted(u32 reg, ShiftType type, u32 amount) {
        switch (type) {
        case ShiftType::LSL:
            PushReg(reg);
            if (amount != 0) {
                f.Int(amount);
                f.Do(i32_shl);
            }
            break;
        case ShiftType::LSR:
            if (amount == 0) { // 32
                f.Int(0);
                break;
            }
            PushReg(reg);
            f.Int(amount);
            f.Do(i32_shr_u);
            break;
        case ShiftType::ASR:
            PushReg(reg);
            f.Int(amount == 0 ? 31 : amount);
            f.Do(i32_shr_s);
            break;
        case ShiftType::ROR:
            if (amount == 0) { // RRX
                PushCarry();
                f.Int(31);
                f.Do(i32_shl);
                PushReg(reg);
                f.Int(1);
                f.Do(i32_shr_u);
                f.Do(i32_or);
                break;
            }
            PushReg(reg);
            f.Int(amount);
            f.Do(i32_rotr);
            break;
        }
    }

    /// Pushes a register shifted by the low byte of another
    void PushShiftedByReg(u32 reg, ShiftType type, u32 by) {
        const auto push_in_range = [&] {
            PushReg(by);
            f.Int(0xE0);
            f.Do(i32_and);
            f.Do(i32_eqz);
        };
        switch (type) {
        case ShiftType::LSL:
        case ShiftType::LSR:
            PushReg(reg);
            PushReg(by);
            f.Do(type == ShiftType::LSL ? i32_shl : i32_shr_u);
            f.Int(0);
            push_in_range();
            f.Do(op_select);
            break;
        case ShiftType::ASR:
            PushReg(reg);
            PushReg(by);
            f.Int(31);
            push_in_range();
            f.Do(op_select);
            f.Do(i32_shr_s);
            break;
        case ShiftType::ROR:
            PushReg(reg);
            PushReg(by);
            f.Do(i32_rotr);
            break;
        }
    }

    /// Pushes operand 2 of a data processing instruction
    void PushOperand(const DecodedInst& inst) {
        if (inst.dp.rm == 0xFF) {
            f.Int(inst.dp.imm);
        } else if (inst.dp.rs != 0xFF) {
            PushShiftedByReg(inst.dp.rm, inst.dp.shift_type, inst.dp.rs);
        } else {
            PushShifted(inst.dp.rm, inst.dp.shift_type, inst.dp.shift_imm);
        }
    }

    /// Same, for an instruction that sets the C flag by it: leaves it in local variable `operand`,
    /// and the flag in `carry`
    void FindOperand(const DecodedInst& inst) {
        const auto& dp = inst.dp;
        const auto push_bit = [&](u32 bit) {
            PushReg(dp.rm);
            if (bit != 0) {
                f.Int(bit);
                f.Do(i32_shr_u);
            }
            if (bit != 31) {
                f.Int(1);
                f.Do(i32_and);
            }
        };
        if (dp.rm == 0xFF) {
            if (dp.flags & 1) {
                f.Int(((dp.imm >> 31) ^ (dp.flags >> 1)) & 1);
            } else {
                PushCarry();
            }
        } else if (dp.rs != 0xFF) {
            FindOperandShiftedByRegister(inst);
            return;
        } else if (dp.shift_type == ShiftType::LSL) {
            if (dp.shift_imm == 0) {
                PushCarry();
            } else {
                push_bit(32 - dp.shift_imm);
            }
        } else if (dp.shift_type == ShiftType::ROR && dp.shift_imm == 0) {
            push_bit(0);
        } else {
            push_bit(dp.shift_imm == 0 ? 31 : dp.shift_imm - 1);
        }
        f.Set(Temporary(locals.carry));
        PushOperand(inst);
        f.Set(Temporary(locals.operand));
    }

    /// The amount is the low byte of a register. Shifting by 33 leaves nothing of the value, as any
    /// larger amount does, and by 0 leaves the C flag as it was.
    void FindOperandShiftedByRegister(const DecodedInst& inst) {
        const auto& dp = inst.dp;
        const u32 amount = Temporary(locals.amount);
        const u32 operand = Temporary(locals.operand);
        PushReg(dp.rs);
        f.Int(0xFF);
        f.Do(i32_and);
        f.Set(amount);
        if (dp.shift_type == ShiftType::ROR) {
            PushReg(dp.rm);
            f.Get(amount);
            f.Do(i32_rotr);
            f.Tee(operand);
            f.Int(31);
            f.Do(i32_shr_u);
        } else {
            // One bit more than the operand has, for the last one shifted out
            const u32 wide = Temporary(locals.wide, I64);
            const bool left = dp.shift_type == ShiftType::LSL;
            PushReg(dp.rm);
            f.Do(dp.shift_type == ShiftType::ASR ? i64_extend_i32_s : i64_extend_i32_u);
            if (!left) {
                f.Long(1);
                f.Do(i64_shl);
            }
            f.Get(amount);
            f.Int(33);
            f.Get(amount);
            f.Int(33);
            f.Do(i32_lt_u);
            f.Do(op_select);
            f.Do(i64_extend_i32_u);
            f.Do(left ? i64_shl : dp.shift_type == ShiftType::ASR ? i64_shr_s : i64_shr_u);
            f.Tee(wide);
            if (!left) {
                f.Long(1);
                f.Do(i64_shr_u);
            }
            f.Do(i32_wrap_i64);
            f.Set(operand);
            f.Get(wide);
            if (left) {
                f.Long(32);
                f.Do(i64_shr_u);
            }
            f.Do(i32_wrap_i64);
            f.Int(1);
            f.Do(i32_and);
        }
        PushCarry();
        f.Get(amount);
        f.Do(op_select);
        f.Set(Temporary(locals.carry));
    }

    // ------------------------------------------------------------------------
    // Memory
    // ------------------------------------------------------------------------

    /// Pushes where the page of the address in local variable `address` is, or 0
    void PushPage() {
        f.Get(Temporary(locals.address));
        f.Int(12);
        f.Do(i32_shr_u);
        f.Int(2);
        f.Do(i32_shl);
        f.Memory(i32_load, AddressOf(state.page_pointers));
    }
    void PushInPage() {
        f.Get(Temporary(locals.page));
        f.Get(Temporary(locals.address));
        f.Int(FASTINTERP_PAGE_MASK);
        f.Do(i32_and);
        f.Do(i32_add);
    }

    /// Reads from the address in local variable `address`, and pushes the value
    void Read(Op op) {
        const bool single = op == f32_load;
        PushPage();
        f.Tee(Temporary(locals.page));
        f.If(single ? F32 : I32, Hint::Likely);
        PushInPage();
        f.Memory(op, 0);
        f.Else();
        f.Int(AddressOf(&processor.memory));
        f.Get(Temporary(locals.address));
        switch (op) {
        case i32_load8_u:
        case i32_load8_s:
            f.Call(module.Import(Read8, {I32, I32}, {I32}));
            break;
        case i32_load16_u:
        case i32_load16_s:
            f.Call(module.Import(Read16, {I32, I32}, {I32}));
            break;
        default:
            f.Call(module.Import(Read32, {I32, I32}, {I32}));
            break;
        }
        if (op == i32_load8_s) {
            f.Do(i32_extend8_s);
        } else if (op == i32_load16_s) {
            f.Do(i32_extend16_s);
        } else if (single) {
            f.Do(f32_reinterpret_i32);
        }
        f.End();
    }

    /// Writes to the address in local variable `address`
    template <typename Push>
    void Write(Op op, Push push) {
        PushPage();
        f.Tee(Temporary(locals.page));
        f.If(Void, Hint::Likely);
        PushInPage();
        push();
        f.Memory(op, 0);
        f.Else();
        f.Int(AddressOf(&processor.memory));
        f.Get(Temporary(locals.address));
        push();
        switch (op) {
        case i32_store8:
            f.Call(module.Import(Write8, {I32, I32, I32}, {}));
            break;
        case i32_store16:
            f.Call(module.Import(Write16, {I32, I32, I32}, {}));
            break;
        case f32_store:
            f.Do(i32_reinterpret_f32);
            [[fallthrough]];
        default:
            f.Call(module.Import(Write32, {I32, I32, I32}, {}));
            break;
        }
        f.End();
    }

    /// Reads words from the address in local variable `address` on. pop(i) stores the one on the
    /// stack.
    template <typename Pop>
    void ReadWordsFrom(u32 count, Op op, Pop pop) {
        FindWords(count, true);
        for (u32 i = 0; i < count; i++) {
            f.Get(Temporary(locals.words));
            f.Memory(op, i * 4);
            pop(i);
        }
    }
    /// Same to write them: push(i) leaves one on the stack
    template <typename Push>
    void WriteWordsTo(u32 count, Op op, Push push) {
        FindWords(count, false);
        for (u32 i = 0; i < count; i++) {
            f.Get(Temporary(locals.words));
            push(i);
            f.Memory(op, i * 4);
        }
        f.Get(Temporary(locals.page));
        f.Do(i32_eqz);
        f.If(Void, Hint::Unlikely);
        f.Int(AddressOf(&processor.memory));
        f.Get(Temporary(locals.address));
        f.Int(count);
        f.Call(module.Import(WriteWords, {I32, I32, I32}, {}));
        f.End();
    }
    /// Sets local variable `words` to where they are, or to a copy if they aren't all in one page
    void FindWords(u32 count, bool read) {
        if (count == 0 || count > words_apart.size()) {
            unsupported = true;
        }
        PushPage();
        if (count > 1) {
            f.Int(0);
            f.Get(Temporary(locals.address));
            f.Get(Temporary(locals.address));
            f.Int(count * 4 - 4);
            f.Do(i32_add);
            f.Do(i32_xor);
            f.Int(12);
            f.Do(i32_shr_u);
            f.Do(i32_eqz);
            f.Do(op_select);
        }
        f.Tee(Temporary(locals.page));
        f.If(I32, Hint::Likely);
        PushInPage();
        f.Else();
        if (read) {
            f.Int(AddressOf(&processor.memory));
            f.Get(Temporary(locals.address));
            f.Int(count);
            f.Call(module.Import(ReadWords, {I32, I32, I32}, {I32}));
        } else {
            f.Int(AddressOf(words_apart.data()));
        }
        f.End();
        f.Set(Temporary(locals.words));
    }

    /// Works out the address of a load or a store, and writes its base register
    void FindAddress(const DecodedInst& inst, bool shifted) {
        const auto& ls = inst.ls;
        const u32 address = Temporary(locals.address);
        const auto push_sum = [&] {
            PushReg(ls.rn);
            if (ls.rm != 0xFF) {
                if (shifted) {
                    PushShifted(ls.rm, ls.shift_type, ls.shift_imm);
                } else {
                    PushReg(ls.rm);
                }
                f.Do(ls.flags & 1 ? i32_add : i32_sub);
            } else if (ls.offset != 0) {
                f.Int(static_cast<u32>(ls.offset));
                f.Do(i32_add);
            }
        };
        switch (ls.mode) {
        case AddrMode::Offset:
            push_sum();
            f.Set(address);
            break;
        case AddrMode::PreIndex:
            push_sum();
            f.Tee(address);
            PopReg(ls.rn);
            break;
        case AddrMode::PostIndex:
            PushReg(ls.rn);
            f.Set(address);
            push_sum();
            PopReg(ls.rn);
            break;
        }
    }

    // ------------------------------------------------------------------------
    // Kinds of instructions
    // ------------------------------------------------------------------------

    /// One that writes a register. When it's the PC, it is a branch.
    template <typename Push>
    bool Alu(const DecodedInst& inst, Push push) {
        if (inst.rd == 15) {
            return LeaveWhen(inst.cond, [&] {
                push();
                f.Set(Temporary(locals.target));
                LeaveToTarget();
            });
        }
        SetReg(inst.cond, inst.rd, push);
        return false;
    }

    bool Alu(const DecodedInst& inst, Op op, bool reversed = false) {
        return Alu(inst, [&] {
            if (!reversed) {
                PushReg(inst.dp.rn);
            }
            PushOperand(inst);
            if (reversed) {
                PushReg(inst.dp.rn);
            }
            f.Do(op);
        });
    }

    /// A subtraction or an addition that sets the flags
    void Arithmetic(const DecodedInst& inst, FlagForm form, bool reversed, bool writes) {
        When(inst.cond, [&] {
            if (!reversed) {
                PushReg(inst.dp.rn);
            }
            PushOperand(inst);
            if (reversed) {
                PushReg(inst.dp.rn);
            }
            SetArithmeticFlags(form);
            if (writes) {
                Get(FlagResult);
                PopReg(inst.rd);
            }
        });
    }

    /// One with the C flag, that sets the flags. Subtracting is adding the complement.
    void ArithmeticWithCarry(const DecodedInst& inst, bool subtracts, bool reversed) {
        When(inst.cond, [&] {
            const u32 left = Temporary(locals.address);
            const u32 right = Temporary(locals.operand);
            const u32 wide = Temporary(locals.wide, I64);
            PushOperand(inst);
            f.Set(reversed ? left : right);
            PushReg(inst.dp.rn);
            f.Set(reversed ? right : left);
            if (subtracts) {
                f.Get(right);
                f.Int(~0u);
                f.Do(i32_xor);
                f.Set(right);
            }
            f.Get(left);
            f.Do(i64_extend_i32_u);
            f.Get(right);
            f.Do(i64_extend_i32_u);
            f.Do(i64_add);
            PushCarry();
            f.Do(i64_extend_i32_u);
            f.Do(i64_add);
            f.Tee(wide);
            f.Do(i32_wrap_i64);
            Set(FlagResult);
            f.Get(wide);
            f.Long(32);
            f.Do(i64_shr_u);
            f.Do(i32_wrap_i64);
            Set(FlagCarry);
            f.Get(left);
            Get(FlagResult);
            f.Do(i32_xor);
            f.Get(right);
            Get(FlagResult);
            f.Do(i32_xor);
            f.Do(i32_and);
            f.Int(3);
            f.Do(i32_shr_u);
            f.Int(PACKED_V);
            f.Do(i32_and);
            Set(FlagPacked);
            SetFlagKind(FlagOp::Mov);
            here.form = FlagForm::Logic;
            Get(FlagResult);
            PopReg(inst.rd);
        });
    }

    /// A logical one that sets the flags. push() leaves the result on the stack, once operand 2 is
    /// in local variable `operand`.
    template <typename Push>
    void Logical(const DecodedInst& inst, bool writes, Push push) {
        When(inst.cond, [&] {
            FindOperand(inst);
            KeepOverflow();
            push();
            SetLogicFlags();
            if (writes) {
                Get(FlagResult);
                PopReg(inst.rd);
            }
        });
    }
    void Logical(const DecodedInst& inst, bool writes, Op op) {
        Logical(inst, writes, [&] {
            PushReg(inst.dp.rn);
            f.Get(Temporary(locals.operand));
            f.Do(op);
        });
    }

    /// Sets N and Z by the result of a multiplication, on the stack
    void SetMultiplyFlags() {
        // C and V stay
        const u32 result = Temporary(locals.operand);
        f.Set(result);
        PushCarry();
        f.Set(Temporary(locals.carry));
        KeepOverflow();
        f.Get(result);
        SetLogicFlags();
    }

    void Multiply(const DecodedInst& inst, bool adds, bool flags) {
        const auto push = [&] {
            PushReg(inst.mul.rm);
            PushReg(inst.mul.rs);
            f.Do(i32_mul);
            if (adds) {
                PushReg(inst.mul.rn);
                f.Do(i32_add);
            }
        };
        if (!flags) {
            SetReg(inst.cond, inst.rd, push);
            return;
        }
        When(inst.cond, [&] {
            push();
            PopReg(inst.rd);
            PushReg(inst.rd);
            SetMultiplyFlags();
        });
    }

    void PushWide(u32 low, u32 high) {
        PushReg(low);
        f.Do(i64_extend_i32_u);
        PushReg(high);
        f.Do(i64_extend_i32_u);
        f.Long(32);
        f.Do(i64_shl);
        f.Do(i64_or);
    }
    void PopWide(u32 low, u32 high) {
        const u32 wide = Temporary(locals.wide, I64);
        f.Tee(wide);
        f.Do(i32_wrap_i64);
        PopReg(low);
        f.Get(wide);
        f.Long(32);
        f.Do(i64_shr_u);
        f.Do(i32_wrap_i64);
        PopReg(high);
    }

    void MultiplyLong(const DecodedInst& inst, bool is_signed, bool adds, bool flags) {
        When(inst.cond, [&] {
            const Op extend = is_signed ? i64_extend_i32_s : i64_extend_i32_u;
            PushReg(inst.mul.rm);
            f.Do(extend);
            PushReg(inst.mul.rs);
            f.Do(extend);
            f.Do(i64_mul);
            if (adds) {
                PushWide(inst.rd, inst.mul.rdhi);
                f.Do(i64_add);
            }
            PopWide(inst.rd, inst.mul.rdhi);
            if (flags) {
                // N is its last bit, and Z is for all of them
                const u32 wide = locals.wide;
                f.Get(wide);
                f.Long(32);
                f.Do(i64_shr_u);
                f.Do(i32_wrap_i64);
                f.Get(wide);
                f.Do(i32_wrap_i64);
                PushTestedZero(i32_ne);
                f.Do(i32_or);
                SetMultiplyFlags();
            }
        });
    }

    /// Pushes a half of a register, with its sign
    void PushHalf(u32 reg, bool top) {
        PushReg(reg);
        if (top) {
            f.Int(16);
            f.Do(i32_shr_s);
        } else {
            f.Do(i32_extend16_s);
        }
    }

    /// Pushes the sum of the value on the stack and a register, and sets Q if it overflows
    void AddSettingQ(u32 reg) {
        const u32 left = Temporary(locals.operand);
        const u32 sum = Temporary(locals.address);
        f.Tee(left);
        PushReg(reg);
        f.Do(i32_add);
        f.Set(sum);
        // Operands of one sign, and a sum of the other
        f.Get(left);
        f.Get(sum);
        f.Do(i32_xor);
        PushReg(reg);
        f.Get(sum);
        f.Do(i32_xor);
        f.Do(i32_and);
        PushTestedZero(i32_lt_s);
        f.If(Void, Hint::Unlikely);
        f.Int(0);
        f.Int(0);
        f.Memory(i32_load, AddressOf(&state.cpsr_other));
        f.Int(1u << 27);
        f.Do(i32_or);
        f.Memory(i32_store, AddressOf(&state.cpsr_other));
        f.End();
        f.Get(sum);
    }

    void Load(const DecodedInst& inst, Op op, bool shifted) {
        When(inst.cond, [&] {
            FindAddress(inst, shifted);
            Read(op);
            PopReg(inst.rd);
        });
    }
    void Store(const DecodedInst& inst, Op op, bool shifted) {
        When(inst.cond, [&] {
            FindAddress(inst, shifted);
            Write(op, [&] { PushReg(inst.rd); });
        });
    }

    bool LoadMultiple(const DecodedInst& inst) {
        const auto& lsm = inst.lsm;
        const auto load = [&] {
            PushReg(lsm.rn);
            f.Int(static_cast<u32>(static_cast<s32>(lsm.base_off)));
            f.Do(i32_add);
            f.Set(Temporary(locals.address));
            u32 left = lsm.reg_list;
            ReadWordsFrom(lsm.count, i32_load, [&](u32) {
                const u32 reg = std::countr_zero(left);
                left &= left - 1;
                if (reg == 15) {
                    f.Set(Temporary(locals.target));
                } else {
                    Set(reg);
                }
            });
            if (lsm.flags & 1) {
                f.Get(Temporary(locals.address));
                f.Int(static_cast<u32>(lsm.wb_delta - lsm.base_off));
                f.Do(i32_add);
                PopReg(lsm.rn);
            }
        };
        if (lsm.reg_list & (1 << 15)) {
            return LeaveWhen(inst.cond, [&] {
                load();
                LeaveToTarget();
            });
        }
        When(inst.cond, load);
        return false;
    }

    void StoreMultiple(const DecodedInst& inst) {
        const auto& lsm = inst.lsm;
        When(inst.cond, [&] {
            PushReg(lsm.rn);
            f.Int(static_cast<u32>(static_cast<s32>(lsm.base_off)));
            f.Do(i32_add);
            f.Set(Temporary(locals.address));
            u32 left = lsm.reg_list;
            WriteWordsTo(lsm.count, i32_store, [&](u32) {
                const u32 reg = std::countr_zero(left);
                left &= left - 1;
                PushReg(reg);
            });
            if (lsm.flags & 1) {
                f.Get(Temporary(locals.address));
                f.Int(static_cast<u32>(lsm.wb_delta - lsm.base_off));
                f.Do(i32_add);
                PopReg(lsm.rn);
            }
        });
    }

    /// Loads or stores a run of single registers, two for each double
    void TransferSingles(const DecodedInst& inst, bool load, bool doubles) {
        const u32 count = inst.vfp.sn * (doubles ? 2 : 1);
        const u32 first = inst.vfp.sd * (doubles ? 2 : 1);
        const bool writes_back = inst.vfp.flags & 1;
        const bool decrement = inst.vfp.flags & 2;
        if (count == 0 || first + count > 32) {
            unsupported = true;
            return;
        }
        When(inst.cond, [&] {
            PushReg(inst.vfp.rn);
            if (decrement) {
                f.Int(count * 4);
                f.Do(i32_sub);
            }
            f.Set(Temporary(locals.address));
            if (load) {
                ReadWordsFrom(count, f32_load, [&](u32 i) { PopSingle(first + i); });
            } else {
                WriteWordsTo(count, f32_store, [&](u32 i) { PushSingle(first + i); });
            }
            if (writes_back) {
                f.Get(Temporary(locals.address));
                if (!decrement) {
                    f.Int(count * 4);
                    f.Do(i32_add);
                }
                PopReg(inst.vfp.rn);
            }
        });
    }

    void FindSingleAddress(const DecodedInst& inst) {
        PushReg(inst.vfp.rn);
        if (inst.vfp.offset != 0) {
            f.Int(static_cast<u32>(static_cast<s32>(inst.vfp.offset)));
            f.Do(i32_add);
        }
        f.Set(Temporary(locals.address));
    }

    /// sd = sn op sm
    void Singles(const DecodedInst& inst, Op op) {
        SetSingle(inst.cond, inst.vfp.sd, [&] {
            PushSingle(inst.vfp.sn);
            PushSingle(inst.vfp.sm);
            f.Do(op);
        });
    }
    /// sd = sn * sm op sd. The sign of a result that isn't a number depends on the order of the
    /// operands: here and below, it is the one they have in the interpreter once compiled.
    void ProductOfSingles(const DecodedInst& inst, Op op) {
        SetSingle(inst.cond, inst.vfp.sd, [&] {
            PushSingle(inst.vfp.sn);
            PushSingle(inst.vfp.sm);
            f.Do(f32_mul);
            PushSingle(inst.vfp.sd);
            f.Do(op);
        });
    }
    /// sd = sd - sn * sm
    void SinglesLessProduct(const DecodedInst& inst, bool negated) {
        SetSingle(inst.cond, inst.vfp.sd, [&] {
            PushSingle(inst.vfp.sd);
            if (negated) {
                f.Do(f32_neg);
            }
            PushSingle(inst.vfp.sn);
            PushSingle(inst.vfp.sm);
            f.Do(f32_mul);
            f.Do(f32_sub);
        });
    }
    void Single(const DecodedInst& inst, Op op) {
        SetSingle(inst.cond, inst.vfp.sd, [&] {
            PushSingle(inst.vfp.sm);
            f.Do(op);
        });
    }

    void Doubles(const DecodedInst& inst, Op op) {
        When(inst.cond, [&] {
            PushDouble(inst.vfp.sn);
            PushDouble(inst.vfp.sm);
            f.Do(op);
            PopDouble(inst.vfp.sd);
        });
    }
    void ProductOfDoubles(const DecodedInst& inst, Op op) {
        When(inst.cond, [&] {
            PushDouble(inst.vfp.sn);
            PushDouble(inst.vfp.sm);
            f.Do(f64_mul);
            PushDouble(inst.vfp.sd);
            f.Do(op);
            PopDouble(inst.vfp.sd);
        });
    }
    void DoublesLessProduct(const DecodedInst& inst, bool negated) {
        When(inst.cond, [&] {
            PushDouble(inst.vfp.sd);
            if (negated) {
                f.Do(f64_neg);
            }
            PushDouble(inst.vfp.sn);
            PushDouble(inst.vfp.sm);
            f.Do(f64_mul);
            f.Do(f64_sub);
            PopDouble(inst.vfp.sd);
        });
    }
    void Double(const DecodedInst& inst, Op op) {
        When(inst.cond, [&] {
            PushDouble(inst.vfp.sm);
            f.Do(op);
            PopDouble(inst.vfp.sd);
        });
    }

    /// Compares two numbers, in local variables of their type, and leaves the result in FPSCR
    template <typename Push>
    void CompareFloats(u8 cond, bool is_double, Push push) {
        When(cond, [&] {
            const Type type = is_double ? F64 : F32;
            const u32 a = Temporary(is_double ? locals.double_a : locals.single_a, type);
            const u32 b = Temporary(is_double ? locals.double_b : locals.single_b, type);
            push(a, b);
            const auto push_test = [&](Op single, Op dbl) {
                f.Get(a);
                f.Get(b);
                f.Do(is_double ? dbl : single);
            };
            f.Int(PACKED_N);
            f.Int(PACKED_Z | PACKED_C);
            f.Int(PACKED_C);
            f.Int(PACKED_C | PACKED_V); // One of them isn't a number
            push_test(f32_gt, f64_gt);
            f.Do(op_select);
            push_test(f32_eq, f64_eq);
            f.Do(op_select);
            push_test(f32_lt, f64_lt);
            f.Do(op_select);
            Get(Fpscr);
            f.Int(0x0FFFFFFF);
            f.Do(i32_and);
            f.Do(i32_or);
            Set(Fpscr);
        });
    }

    /// Compares two operands, on the stack, and branches
    bool CompareAndBranch(const DecodedInst& inst) {
        SetArithmeticFlags(FlagForm::Sub);
        return Branch(inst);
    }
    bool Branch(const DecodedInst& inst) {
        return LeaveWhen(inst.fused.branch_cond, [&] { GoTo(true, inst.fused.branch_target); });
    }
    /// Same, for a test: the result is on the stack
    bool TestAndBranch(const DecodedInst& inst, Op op, bool has_register) {
        if (!has_register && inst.fused.rm == 0xFE) {
            f.Int(inst.fused.imm >> 31);
        } else {
            PushCarry();
        }
        f.Set(Temporary(locals.carry));
        KeepOverflow();
        PushReg(inst.fused.rn);
        if (has_register) {
            PushReg(inst.fused.rm);
        } else {
            f.Int(inst.fused.imm);
        }
        f.Do(op);
        SetLogicFlags();
        return Branch(inst);
    }

    /// Pushes the register an extension instruction reads, rotated
    void PushRotated(const DecodedInst& inst) {
        PushReg(inst.dp.rm);
        if (inst.dp.shift_imm != 0) {
            f.Int(inst.dp.shift_imm);
            f.Do(i32_rotr);
        }
    }

    // ------------------------------------------------------------------------

    /// Returns whether the code never goes on to the next instruction
    bool WriteInst(const DecodedInst& inst);

    struct Labels {
        int start = 0; // Of a loop, to go back to
        int place = 0; // Of a node that several others lead to
    };

    struct Locals {
        Locals() {
            registers.fill(NONE);
        }
        std::array<u32, RegisterCount> registers;
        u32 address = NONE;
        u32 page = NONE;
        u32 words = NONE;
        u32 operand = NONE;
        u32 amount = NONE;
        u32 carry = NONE;
        u32 target = NONE;
        u32 wide = NONE;
        u32 single_a = NONE;
        u32 single_b = NONE;
        u32 double_a = NONE;
        u32 double_b = NONE;
    };

    /// The point of a block that is being written
    struct Here {
        int node = 0;
        u32 pc = 0;
        u32 ticks = 0; // Of the instructions so far, this one included
        bool last = false;
        bool conditional = false;
        // What it reads as the PC
        bool has_pc = false;
        u32 pc_read = 0;
        FlagForm form = FlagForm::Unknown;
        RegisterSet dirty;
        // See Node
        RegisterSet uses;
        RegisterSet writes;
        RegisterSet overwrites;
    };

    const Processor& processor;
    InterpreterState& state;
    Region& region;
    Module& module;
    const u32 entry_type;
    const bool tail_calls;
    Function f;
    Locals locals;
    Here here;
    std::vector<Labels> labels;
    bool looking = false;
    /// The instruction is left to the interpreter
    bool unsupported = false;
};

bool RegionWriter::WriteInst(const DecodedInst& inst) {
    const u8 cond = inst.cond;
    switch (inst.opcode) {
    case Opcode::Nop:
        return false;

    // Data processing
    case Opcode::And:
        return Alu(inst, i32_and);
    case Opcode::Eor:
        return Alu(inst, i32_xor);
    case Opcode::Sub:
        return Alu(inst, i32_sub);
    case Opcode::Rsb:
        return Alu(inst, i32_sub, true);
    case Opcode::Add:
        return Alu(inst, i32_add);
    case Opcode::Orr:
        return Alu(inst, i32_or);
    case Opcode::Adc:
        return Alu(inst, [&] {
            PushReg(inst.dp.rn);
            PushOperand(inst);
            f.Do(i32_add);
            PushCarry();
            f.Do(i32_add);
        });
    case Opcode::Sbc:
    case Opcode::Rsc:
        return Alu(inst, [&] {
            if (inst.opcode == Opcode::Sbc) {
                PushReg(inst.dp.rn);
                PushOperand(inst);
            } else {
                PushOperand(inst);
                PushReg(inst.dp.rn);
            }
            f.Do(i32_sub);
            PushCarry();
            f.Do(i32_add);
            f.Int(1);
            f.Do(i32_sub);
        });
    case Opcode::Mov:
        return Alu(inst, [&] { PushOperand(inst); });
    case Opcode::Mvn:
        return Alu(inst, [&] {
            PushOperand(inst);
            f.Int(~0u);
            f.Do(i32_xor);
        });
    case Opcode::Bic:
        return Alu(inst, [&] {
            PushReg(inst.dp.rn);
            PushOperand(inst);
            f.Int(~0u);
            f.Do(i32_xor);
            f.Do(i32_and);
        });

    case Opcode::Cmp:
        Arithmetic(inst, FlagForm::Sub, false, false);
        return false;
    case Opcode::Cmn:
        Arithmetic(inst, FlagForm::Add, false, false);
        return false;
    case Opcode::SubS:
        Arithmetic(inst, FlagForm::Sub, false, true);
        return false;
    case Opcode::RsbS:
        Arithmetic(inst, FlagForm::Sub, true, true);
        return false;
    case Opcode::AddS:
        Arithmetic(inst, FlagForm::Add, false, true);
        return false;
    case Opcode::AdcS:
        ArithmeticWithCarry(inst, false, false);
        return false;
    case Opcode::SbcS:
        ArithmeticWithCarry(inst, true, false);
        return false;
    case Opcode::RscS:
        ArithmeticWithCarry(inst, true, true);
        return false;

    case Opcode::Tst:
        Logical(inst, false, i32_and);
        return false;
    case Opcode::Teq:
        Logical(inst, false, i32_xor);
        return false;
    case Opcode::AndS:
        Logical(inst, true, i32_and);
        return false;
    case Opcode::EorS:
        Logical(inst, true, i32_xor);
        return false;
    case Opcode::OrrS:
        Logical(inst, true, i32_or);
        return false;
    case Opcode::MovS:
        Logical(inst, true, [&] { f.Get(locals.operand); });
        return false;
    case Opcode::MvnS:
        Logical(inst, true, [&] {
            f.Get(locals.operand);
            f.Int(~0u);
            f.Do(i32_xor);
        });
        return false;
    case Opcode::BicS:
        Logical(inst, true, [&] {
            PushReg(inst.dp.rn);
            f.Get(locals.operand);
            f.Int(~0u);
            f.Do(i32_xor);
            f.Do(i32_and);
        });
        return false;

    // Multiplications
    case Opcode::Mul:
        Multiply(inst, false, false);
        return false;
    case Opcode::MulS:
        Multiply(inst, false, true);
        return false;
    case Opcode::Mla:
        Multiply(inst, true, false);
        return false;
    case Opcode::MlaS:
        Multiply(inst, true, true);
        return false;
    case Opcode::Umull:
        MultiplyLong(inst, false, false, false);
        return false;
    case Opcode::UmullS:
        MultiplyLong(inst, false, false, true);
        return false;
    case Opcode::Umlal:
        MultiplyLong(inst, false, true, false);
        return false;
    case Opcode::UmlalS:
        MultiplyLong(inst, false, true, true);
        return false;
    case Opcode::Smull:
        MultiplyLong(inst, true, false, false);
        return false;
    case Opcode::SmullS:
        MultiplyLong(inst, true, false, true);
        return false;
    case Opcode::Smlal:
        MultiplyLong(inst, true, true, false);
        return false;
    case Opcode::SmlalS:
        MultiplyLong(inst, true, true, true);
        return false;
    case Opcode::Smulxy:
        SetReg(cond, inst.rd, [&] {
            PushHalf(inst.mul.rm, inst.mul.flags & 1);
            PushHalf(inst.mul.rs, inst.mul.flags & 2);
            f.Do(i32_mul);
        });
        return false;
    case Opcode::Smlaxy:
        When(cond, [&] {
            PushHalf(inst.mul.rm, inst.mul.flags & 1);
            PushHalf(inst.mul.rs, inst.mul.flags & 2);
            f.Do(i32_mul);
            AddSettingQ(inst.mul.rn);
            PopReg(inst.rd);
        });
        return false;
    case Opcode::Smulwy:
    case Opcode::Smlawy:
        When(cond, [&] {
            PushReg(inst.mul.rm);
            f.Do(i64_extend_i32_s);
            PushHalf(inst.mul.rs, inst.mul.flags & 2);
            f.Do(i64_extend_i32_s);
            f.Do(i64_mul);
            f.Long(16);
            f.Do(i64_shr_s);
            f.Do(i32_wrap_i64);
            if (inst.opcode == Opcode::Smlawy) {
                AddSettingQ(inst.mul.rn);
            }
            PopReg(inst.rd);
        });
        return false;
    case Opcode::Smlalxy:
        When(cond, [&] {
            PushHalf(inst.mul.rm, inst.mul.flags & 1);
            PushHalf(inst.mul.rs, inst.mul.flags & 2);
            f.Do(i32_mul);
            f.Do(i64_extend_i32_s);
            PushWide(inst.rd, inst.mul.rdhi);
            f.Do(i64_add);
            PopWide(inst.rd, inst.mul.rdhi);
        });
        return false;

    // Loads and stores
    case Opcode::Ldr:
        if (inst.rd == 15) {
            return LeaveWhen(cond, [&] {
                FindAddress(inst, true);
                Read(i32_load);
                f.Set(Temporary(locals.target));
                LeaveToTarget();
            });
        }
        Load(inst, i32_load, true);
        return false;
    case Opcode::LdrB:
        Load(inst, i32_load8_u, true);
        return false;
    case Opcode::LdrH:
        Load(inst, i32_load16_u, false);
        return false;
    case Opcode::LdrSB:
        Load(inst, i32_load8_s, false);
        return false;
    case Opcode::LdrSH:
        Load(inst, i32_load16_s, false);
        return false;
    case Opcode::Str:
        Store(inst, i32_store, true);
        return false;
    case Opcode::StrB:
        Store(inst, i32_store8, true);
        return false;
    case Opcode::StrH:
        Store(inst, i32_store16, false);
        return false;
    case Opcode::LdrImm:
        Load(inst, i32_load, false);
        return false;
    case Opcode::LdrBImm:
        Load(inst, i32_load8_u, false);
        return false;
    case Opcode::LdrHImm:
        Load(inst, i32_load16_u, false);
        return false;
    case Opcode::StrImm:
        Store(inst, i32_store, false);
        return false;
    case Opcode::StrBImm:
        Store(inst, i32_store8, false);
        return false;
    case Opcode::StrHImm:
        Store(inst, i32_store16, false);
        return false;
    case Opcode::LdrLit: {
        const auto read = [&] {
            f.Int(static_cast<u32>(inst.ls.offset));
            f.Set(Temporary(locals.address));
            Read(i32_load);
        };
        if (inst.rd == 15) {
            return LeaveWhen(cond, [&] {
                read();
                f.Set(Temporary(locals.target));
                LeaveToTarget();
            });
        }
        When(cond, [&] {
            read();
            PopReg(inst.rd);
        });
        return false;
    }
    case Opcode::Ldrd:
        if (inst.rd == 15 || inst.ls.rt2 == 15) {
            unsupported = true;
            return false;
        }
        When(cond, [&] {
            FindAddress(inst, false);
            ReadWordsFrom(2, i32_load, [&](u32 i) { Set(i == 0 ? inst.rd : inst.ls.rt2); });
        });
        return false;
    case Opcode::Strd:
        When(cond, [&] {
            FindAddress(inst, false);
            WriteWordsTo(2, i32_store, [&](u32 i) { PushReg(i == 0 ? inst.rd : inst.ls.rt2); });
        });
        return false;
    case Opcode::Ldm:
        return LoadMultiple(inst);
    case Opcode::Stm:
        StoreMultiple(inst);
        return false;

    // Branches
    case Opcode::B:
        return LeaveWhen(cond, [&] { GoTo(true, inst.branch.target); });
    case Opcode::Bl:
        return LeaveWhen(cond, [&] {
            f.Int(inst.branch.lr);
            Set(14);
            region.nodes[here.node].calls = true;
            GoTo(true, inst.branch.target);
        });
    case Opcode::Bx:
        return LeaveWhen(cond, [&] {
            PushReg(inst.branch.rm);
            f.Set(Temporary(locals.target));
            LeaveToTarget();
        });
    case Opcode::Blx:
        return LeaveWhen(cond, [&] {
            // In the order of the interpreter, which matters when it's LR
            f.Int(here.pc + 4);
            Set(14);
            PushReg(inst.branch.rm);
            f.Set(Temporary(locals.target));
            LeaveToTarget();
        });
    case Opcode::BlxImm:
        return LeaveWhen(cond, [&] {
            f.Int(inst.branch.lr);
            Set(14);
            f.Int(inst.branch.target | (inst.branch.rm != 0 ? 1 : 0));
            f.Set(Temporary(locals.target));
            LeaveToTarget();
        });

    case Opcode::FusedCmpBcc:
        PushReg(inst.fused.rn);
        f.Int(inst.fused.imm);
        return CompareAndBranch(inst);
    case Opcode::FusedCmpRegBcc:
        PushReg(inst.fused.rn);
        PushReg(inst.fused.rm);
        return CompareAndBranch(inst);
    case Opcode::FusedSubsBcc:
    case Opcode::FusedSubsRegBcc:
        PushReg(inst.fused.rn);
        if (inst.opcode == Opcode::FusedSubsBcc) {
            f.Int(inst.fused.imm);
        } else {
            PushReg(inst.fused.rm);
        }
        SetArithmeticFlags(FlagForm::Sub);
        Get(FlagResult);
        PopReg(inst.rd);
        return Branch(inst);
    case Opcode::FusedAddCmpBcc:
        PushReg(inst.fused.rn);
        f.Int(inst.fused.imm);
        f.Do(i32_add);
        PopReg(inst.rd);
        PushReg(inst.rd);
        PushReg(inst.fused.rm);
        return CompareAndBranch(inst);
    case Opcode::FusedTstBcc:
        return TestAndBranch(inst, i32_and, false);
    case Opcode::FusedTstRegBcc:
        return TestAndBranch(inst, i32_and, true);
    case Opcode::FusedTeqBcc:
        return TestAndBranch(inst, i32_xor, false);
    case Opcode::FusedTeqRegBcc:
        return TestAndBranch(inst, i32_xor, true);

    // Others
    case Opcode::Clz:
        SetReg(cond, inst.rd, [&] {
            PushReg(inst.dp.rm);
            f.Do(i32_clz);
        });
        return false;
    case Opcode::Sxtb:
    case Opcode::Sxtab:
    case Opcode::Sxth:
    case Opcode::Sxtah:
        SetReg(cond, inst.rd, [&] {
            PushRotated(inst);
            f.Do(inst.opcode == Opcode::Sxtb || inst.opcode == Opcode::Sxtab ? i32_extend8_s
                                                                             : i32_extend16_s);
            if (inst.opcode == Opcode::Sxtab || inst.opcode == Opcode::Sxtah) {
                PushReg(inst.dp.rn);
                f.Do(i32_add);
            }
        });
        return false;
    case Opcode::Uxtb:
    case Opcode::Uxtab:
    case Opcode::Uxth:
    case Opcode::Uxtah:
        SetReg(cond, inst.rd, [&] {
            PushRotated(inst);
            f.Int(inst.opcode == Opcode::Uxtb || inst.opcode == Opcode::Uxtab ? 0xFF : 0xFFFF);
            f.Do(i32_and);
            if (inst.opcode == Opcode::Uxtab || inst.opcode == Opcode::Uxtah) {
                PushReg(inst.dp.rn);
                f.Do(i32_add);
            }
        });
        return false;
    case Opcode::Rev:
    case Opcode::Rev16:
        // The bytes of each half change places, and for Rev the halves as well
        SetReg(cond, inst.rd, [&] {
            const auto push_value = [&] {
                PushReg(inst.dp.rm);
                if (inst.opcode == Opcode::Rev) {
                    f.Int(16);
                    f.Do(i32_rotl);
                }
            };
            push_value();
            f.Int(8);
            f.Do(i32_shr_u);
            f.Int(0x00FF00FF);
            f.Do(i32_and);
            push_value();
            f.Int(0x00FF00FF);
            f.Do(i32_and);
            f.Int(8);
            f.Do(i32_shl);
            f.Do(i32_or);
        });
        return false;
    case Opcode::Revsh:
        SetReg(cond, inst.rd, [&] {
            PushReg(inst.dp.rm);
            f.Int(24);
            f.Do(i32_shl);
            f.Int(16);
            f.Do(i32_shr_s);
            PushReg(inst.dp.rm);
            f.Int(8);
            f.Do(i32_shr_u);
            f.Int(0xFF);
            f.Do(i32_and);
            f.Do(i32_or);
        });
        return false;
    case Opcode::Pkhbt:
    case Opcode::Pkhtb:
        SetReg(cond, inst.rd, [&] {
            const bool top = inst.opcode == Opcode::Pkhtb;
            PushReg(inst.dp.rn);
            f.Int(top ? 0xFFFF0000 : 0xFFFF);
            f.Do(i32_and);
            PushShifted(inst.dp.rm, top ? ShiftType::ASR : ShiftType::LSL, inst.dp.shift_imm);
            f.Int(top ? 0xFFFF : 0xFFFF0000);
            f.Do(i32_and);
            f.Do(i32_or);
        });
        return false;
    case Opcode::Msr: {
        // The fields it sets, a byte each
        u32 mask = 0;
        for (u32 field = 0; field < 4; field++) {
            if (inst.dp.flags & (1 << field)) {
                mask |= 0xFF << (field * 8);
            }
        }
        When(cond, [&] {
            const u32 value = Temporary(locals.operand);
            if (inst.dp.rm == 0xFF) {
                f.Int(inst.dp.imm);
            } else {
                PushReg(inst.dp.rm);
            }
            f.Set(value);
            if (mask >> 24) {
                f.Get(value);
                f.Int(PACKED_N | PACKED_Z | PACKED_C | PACKED_V);
                f.Do(i32_and);
                Set(FlagPacked);
                SetFlagKind(FlagOp::None);
                here.form = FlagForm::Packed;
            }
            f.Int(0);
            f.Int(0);
            f.Memory(i32_load, AddressOf(&state.cpsr_other));
            f.Int(~mask & 0x0FFFFFDF); // Without T, which is clear: this is ARM code
            f.Do(i32_and);
            f.Get(value);
            f.Int(mask & 0x0FFFFFFF);
            f.Do(i32_and);
            f.Do(i32_or);
            f.Memory(i32_store, AddressOf(&state.cpsr_other));
        });
        return false;
    }
    case Opcode::Mrs:
        When(cond, [&] {
            Pack();
            Get(FlagPacked);
            f.Int(0);
            f.Memory(i32_load, AddressOf(&state.cpsr_other));
            f.Int(0x0FFFFFDF); // Without T, which is clear: this is ARM code
            f.Do(i32_and);
            f.Do(i32_or);
            PopReg(inst.rd);
        });
        return false;
    case Opcode::Mrc: {
        // The registers of the thread
        const bool thread = inst.dp.rn == 13 && inst.dp.rm == 0 && inst.dp.shift_imm == 0 &&
                            (inst.dp.imm == 2 || inst.dp.imm == 3);
        if (!thread) {
            unsupported = true;
            return false;
        }
        SetReg(cond, inst.rd, [&] {
            f.Int(0);
            f.Memory(i32_load, AddressOf(inst.dp.imm == 2 ? &state.cp15_thread_uprw
                                                          : &state.cp15_thread_uro));
        });
        return false;
    }

    // Floating point: transfers
    case Opcode::VmovArmToS:
        SetSingle(cond, inst.vfp.sd, [&] {
            PushReg(inst.vfp.rt);
            f.Do(f32_reinterpret_i32);
        });
        return false;
    case Opcode::VmovSToArm:
        SetReg(cond, inst.vfp.rt, [&] {
            PushSingle(inst.vfp.sd);
            f.Do(i32_reinterpret_f32);
        });
        return false;
    case Opcode::VmovArmToD:
        When(cond, [&] {
            PushReg(inst.vfp.rt);
            f.Do(f32_reinterpret_i32);
            PopSingle(inst.vfp.sd * 2);
            PushReg(inst.vfp.rt2);
            f.Do(f32_reinterpret_i32);
            PopSingle(inst.vfp.sd * 2 + 1);
        });
        return false;
    case Opcode::VmovDToArm:
        When(cond, [&] {
            PushSingle(inst.vfp.sd * 2);
            f.Do(i32_reinterpret_f32);
            PopReg(inst.vfp.rt);
            PushSingle(inst.vfp.sd * 2 + 1);
            f.Do(i32_reinterpret_f32);
            PopReg(inst.vfp.rt2);
        });
        return false;
    case Opcode::Vmrs:
        if (inst.vfp.rt != 15) {
            SetReg(cond, inst.vfp.rt, [&] { Get(Fpscr); });
            return false;
        }
        When(cond, [&] {
            Get(Fpscr);
            f.Int(PACKED_N | PACKED_Z | PACKED_C | PACKED_V);
            f.Do(i32_and);
            Set(FlagPacked);
            SetFlagKind(FlagOp::None);
            here.form = FlagForm::Packed;
        });
        return false;
    case Opcode::Vmsr:
        When(cond, [&] {
            PushReg(inst.vfp.rt);
            Set(Fpscr);
        });
        return false;

    // Floating point: arithmetic
    case Opcode::VaddS:
        Singles(inst, f32_add);
        return false;
    case Opcode::VsubS:
        Singles(inst, f32_sub);
        return false;
    case Opcode::VmulS:
        Singles(inst, f32_mul);
        return false;
    case Opcode::VdivS:
        Singles(inst, f32_div);
        return false;
    case Opcode::VmlaS:
        ProductOfSingles(inst, f32_add);
        return false;
    case Opcode::VmlsS:
        SinglesLessProduct(inst, false);
        return false;
    case Opcode::VnmlaS:
        SinglesLessProduct(inst, true);
        return false;
    case Opcode::VnmlsS:
        ProductOfSingles(inst, f32_sub);
        return false;
    case Opcode::VnmulS:
        SetSingle(cond, inst.vfp.sd, [&] {
            PushSingle(inst.vfp.sn);
            PushSingle(inst.vfp.sm);
            f.Do(f32_neg);
            f.Do(f32_mul);
        });
        return false;
    case Opcode::VabsS:
        Single(inst, f32_abs);
        return false;
    case Opcode::VnegS:
        Single(inst, f32_neg);
        return false;
    case Opcode::VsqrtS:
        Single(inst, f32_sqrt);
        return false;
    case Opcode::VmovS:
        SetSingle(cond, inst.vfp.sd, [&] { PushSingle(inst.vfp.sm); });
        return false;
    case Opcode::VmovImmS:
        SetSingle(cond, inst.vimm.sd, [&] { f.Float(inst.vimm.lo); });
        return false;
    case Opcode::VaddD:
        Doubles(inst, f64_add);
        return false;
    case Opcode::VsubD:
        Doubles(inst, f64_sub);
        return false;
    case Opcode::VmulD:
        Doubles(inst, f64_mul);
        return false;
    case Opcode::VdivD:
        Doubles(inst, f64_div);
        return false;
    case Opcode::VmlaD:
        ProductOfDoubles(inst, f64_add);
        return false;
    case Opcode::VmlsD:
        DoublesLessProduct(inst, false);
        return false;
    case Opcode::VnmlaD:
        DoublesLessProduct(inst, true);
        return false;
    case Opcode::VnmlsD:
        ProductOfDoubles(inst, f64_sub);
        return false;
    case Opcode::VnmulD:
        When(cond, [&] {
            PushDouble(inst.vfp.sn);
            PushDouble(inst.vfp.sm);
            f.Do(f64_neg);
            f.Do(f64_mul);
            PopDouble(inst.vfp.sd);
        });
        return false;
    case Opcode::VabsD:
        Double(inst, f64_abs);
        return false;
    case Opcode::VnegD:
        Double(inst, f64_neg);
        return false;
    case Opcode::VsqrtD:
        Double(inst, f64_sqrt);
        return false;
    case Opcode::VmovD:
        When(cond, [&] {
            PushSingle(inst.vfp.sm * 2);
            PopSingle(inst.vfp.sd * 2);
            PushSingle(inst.vfp.sm * 2 + 1);
            PopSingle(inst.vfp.sd * 2 + 1);
        });
        return false;
    case Opcode::VmovImmD:
        When(cond, [&] {
            f.Float(inst.vimm.lo);
            PopSingle(inst.vimm.sd * 2);
            f.Float(inst.vimm.hi);
            PopSingle(inst.vimm.sd * 2 + 1);
        });
        return false;

    case Opcode::VcmpS:
    case Opcode::VcmpzS:
        CompareFloats(cond, false, [&](u32 a, u32 b) {
            PushSingle(inst.vfp.sd);
            f.Set(a);
            if (inst.opcode == Opcode::VcmpS) {
                PushSingle(inst.vfp.sm);
            } else {
                f.Float(0);
            }
            f.Set(b);
        });
        return false;
    case Opcode::VcmpD:
    case Opcode::VcmpzD:
        CompareFloats(cond, true, [&](u32 a, u32 b) {
            PushDouble(inst.vfp.sd);
            f.Set(a);
            if (inst.opcode == Opcode::VcmpD) {
                PushDouble(inst.vfp.sm);
            } else {
                f.Double(0);
            }
            f.Set(b);
        });
        return false;

    // Floating point: conversions
    case Opcode::VcvtSToInt:
        SetSingle(cond, inst.vfp.sd, [&] {
            PushSingle(inst.vfp.sm);
            f.Do(inst.vfp.flags & 1 ? i32_trunc_sat_f32_u : i32_trunc_sat_f32_s);
            f.Do(f32_reinterpret_i32);
        });
        return false;
    case Opcode::VcvtIntToS:
        SetSingle(cond, inst.vfp.sd, [&] {
            PushSingle(inst.vfp.sm);
            f.Do(i32_reinterpret_f32);
            f.Do(inst.vfp.flags & 1 ? f32_convert_i32_u : f32_convert_i32_s);
        });
        return false;
    case Opcode::VcvtDToS:
        SetSingle(cond, inst.vfp.sd, [&] {
            PushDouble(inst.vfp.sm);
            f.Do(f32_demote_f64);
        });
        return false;
    case Opcode::VcvtSToD:
        When(cond, [&] {
            PushSingle(inst.vfp.sm);
            f.Do(f64_promote_f32);
            PopDouble(inst.vfp.sd);
        });
        return false;
    case Opcode::VcvtDToInt:
        SetSingle(cond, inst.vfp.sd, [&] {
            PushDouble(inst.vfp.sm);
            f.Do(inst.vfp.flags & 1 ? i32_trunc_sat_f64_u : i32_trunc_sat_f64_s);
            f.Do(f32_reinterpret_i32);
        });
        return false;
    case Opcode::VcvtIntToD:
        When(cond, [&] {
            PushSingle(inst.vfp.sm);
            f.Do(i32_reinterpret_f32);
            f.Do(inst.vfp.flags & 1 ? f64_convert_i32_u : f64_convert_i32_s);
            PopDouble(inst.vfp.sd);
        });
        return false;

    // Floating point: loads and stores
    case Opcode::VldrS:
        When(cond, [&] {
            FindSingleAddress(inst);
            Read(f32_load);
            PopSingle(inst.vfp.sd);
        });
        return false;
    case Opcode::VstrS:
        When(cond, [&] {
            FindSingleAddress(inst);
            Write(f32_store, [&] { PushSingle(inst.vfp.sd); });
        });
        return false;
    case Opcode::VldrD:
        When(cond, [&] {
            FindSingleAddress(inst);
            ReadWordsFrom(2, f32_load, [&](u32 i) { PopSingle(inst.vfp.sd * 2 + i); });
        });
        return false;
    case Opcode::VstrD:
        When(cond, [&] {
            FindSingleAddress(inst);
            WriteWordsTo(2, f32_store, [&](u32 i) { PushSingle(inst.vfp.sd * 2 + i); });
        });
        return false;
    case Opcode::VldmS:
        TransferSingles(inst, true, false);
        return false;
    case Opcode::VstmS:
        TransferSingles(inst, false, false);
        return false;
    case Opcode::VldmD:
        TransferSingles(inst, true, true);
        return false;
    case Opcode::VstmD:
        TransferSingles(inst, false, true);
        return false;

    default:
        unsupported = true;
        return false;
    }
}

} // namespace

bool CompileRegion(Processor& processor, BasicBlock* head, Region& region, Module& module,
                   u32 table_index) {
    RegionWriter writer(processor, region, module);
    std::vector<Node>& nodes = region.nodes;
    nodes.emplace_back(head);
    writer.LookAt(0, FlagForm::Unknown);
    if (nodes[0].compiled == 0) {
        return false;
    }

    // Follows the branches to the blocks that run about as often
    const u32 least_runs = std::max(head->exec_count / RUN_SHARE, 8u);
    u32 instructions = nodes[0].compiled;
    const auto find = [&](u32 pc) {
        BasicBlock* block = processor.cache.Find(pc);
        return block != nullptr && !block->IsThumb() && block->inst_count > 0 ? block : nullptr;
    };
    std::vector<BasicBlock*> refused;
    while (nodes.size() < MAX_NODES) {
        BasicBlock* best = nullptr;
        const auto consider = [&](bool has, u32 pc) {
            BasicBlock* block = has ? find(pc) : nullptr;
            if (block == nullptr || block->exec_count < least_runs ||
                (best != nullptr && best->exec_count >= block->exec_count) ||
                instructions + block->inst_count > MAX_INSTRUCTIONS ||
                std::find(refused.begin(), refused.end(), block) != refused.end() ||
                std::any_of(nodes.begin(), nodes.end(),
                            [&](const Node& node) { return node.block == block; })) {
                return;
            }
            best = block;
        };
        for (const Node& node : nodes) {
            consider(node.has_branch && !node.calls, node.branch_pc);
            consider(node.has_next, node.next_pc);
        }
        if (best == nullptr) {
            break;
        }
        nodes.emplace_back(best);
        writer.LookAt(static_cast<int>(nodes.size()) - 1, FlagForm::Unknown);
        if (nodes.back().compiled == 0) {
            nodes.pop_back();
            refused.push_back(best);
            continue;
        }
        instructions += nodes.back().compiled;
    }
    for (Node& node : nodes) {
        for (int i = 0; i < static_cast<int>(nodes.size()); i++) {
            if (node.has_branch && nodes[i].block->start_pc == node.branch_pc) {
                node.branch = i;
            }
            if (node.has_next && nodes[i].block->start_pc == node.next_pc) {
                node.next = i;
            }
        }
    }
    region.Structure();

    // The form of the flags at the start of each block, by the blocks that lead to it
    std::vector<int> by_order(nodes.size(), -1);
    for (int i = 0; i < static_cast<int>(nodes.size()); i++) {
        nodes[i].form = i == 0 ? FlagForm::Unknown : FlagForm::Unreached;
        if (nodes[i].order >= 0) {
            by_order[nodes[i].order] = i;
        }
    }
    std::vector<bool> changed(nodes.size());
    changed[0] = true;
    for (bool again = true; again;) {
        again = false;
        for (const int i : by_order) {
            if (i < 0 || !changed[i]) {
                continue;
            }
            changed[i] = false;
            writer.LookAt(i, nodes[i].form);
            for (const int target : {nodes[i].branch, nodes[i].next}) {
                if (target < 0) {
                    continue;
                }
                FlagForm& form = nodes[target].form;
                const FlagForm joined = form == FlagForm::Unreached || form == nodes[i].form_after
                                            ? nodes[i].form_after
                                            : FlagForm::Unknown;
                if (joined != form) {
                    form = joined;
                    changed[target] = true;
                    again = true;
                }
            }
        }
    }

    region.FollowRegisters();
    module.Add(writer.Write(), module.AddType({I32}, {I32}), table_index);
    return true;
}

} // namespace Core::FastInterp::Wasm

#endif
