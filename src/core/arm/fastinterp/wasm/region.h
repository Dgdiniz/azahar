// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <bitset>
#include <vector>
#include "core/arm/fastinterp/fastinterp_types.h"

namespace Core::FastInterp::Wasm {

/// What compiled code keeps in local variables, by number: the general registers but the PC, the
/// single precision ones, FPSCR, and the fields of LazyFlags.
enum : u8 {
    FirstSingle = 15,
    Fpscr = FirstSingle + 32,
    FlagKind,   // LazyFlags::op
    FlagResult, // result
    FlagLeft,   // operand1
    FlagRight,  // operand2
    FlagCarry,  // shifter_carry
    FlagPacked, // nzcv
    RegisterCount,
};
using RegisterSet = std::bitset<RegisterCount>;

/// The form the flags are known to have at some point of the code
enum class FlagForm : u8 {
    Unreached, // no path to this point has been looked at yet
    Unknown,   // FlagKind says
    Packed,    // FlagOp::None
    Sub,       // FlagOp::Sub: Sub, Cmp, and Rsb with its operands the other way round
    Add,       // FlagOp::Add: Add, Cmn
    Logic,     // FlagOp::Mov: N and Z of a result, C and V apart
};

/// A block of a region
struct Node {
    explicit Node(BasicBlock* block) : block(block) {}

    BasicBlock* block;

    // Where it goes when its branch is taken, and when it isn't. The nodes are -1 for what is out
    // of the region.
    bool has_branch = false;
    bool has_next = false;
    u32 branch_pc = 0;
    u32 next_pc = 0;
    int branch = -1;
    int next = -1;
    /// Its branch is a call
    bool calls = false;

    /// Instructions compiled, from the first one: the interpreter goes on with the others
    u32 compiled = 0;

    // Place in reverse postorder: a node comes before those it leads to, except when it leads
    // back to the start of a loop. -1 if it isn't reachable.
    int order = -1;
    /// The closest node that is on every path from the first one to this one
    int dominator = -1;
    /// Some node leads back here
    bool loop = false;
    /// More than one node leads here, not counting those that lead back
    bool merge = false;

    // The form of the flags when it starts and when it ends
    FlagForm form = FlagForm::Unreached;
    FlagForm form_after = FlagForm::Unreached;

    // Registers it reads before it surely writes them, those it may write, and those it surely
    // writes
    RegisterSet uses;
    RegisterSet writes;
    RegisterSet overwrites;
    /// It may be left before its end
    bool left_early = false;

    // When it starts: registers that may hold values not written to the state yet, and those
    // whose values are needed
    RegisterSet dirty;
    RegisterSet live;
};

/// The blocks compiled as one function, which starts with the first of them
class Region {
public:
    std::vector<Node> nodes;

    /// Orders the nodes, and leaves out the branches that WebAssembly has no way to write: those
    /// that enter a loop past its start
    void Structure();
    /// Finds what each node gets from those before it, and has to leave to those after
    void FollowRegisters();

private:
    void Visit();
    void ComputeDominators();
    bool Dominates(int a, int b) const;
};

} // namespace Core::FastInterp::Wasm
