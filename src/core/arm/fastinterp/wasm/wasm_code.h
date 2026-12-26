// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// WebAssembly's binary format, as far as the recompiler needs it: the body of a function, and a
// module that holds a few of them.
//
// The branch hints are written as flycast-wasm does (https://github.com/nasomers/flycast-wasm,
// Nick Somers, GPL-2.0).

#pragma once

#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "common/common_types.h"

namespace Core::FastInterp::Wasm {

enum Type : u8 {
    Void = 0x40,
    F64 = 0x7c,
    F32 = 0x7d,
    I64 = 0x7e,
    I32 = 0x7f,
};

enum Op : u16 {
    op_unreachable = 0x00,
    op_block = 0x02,
    op_loop = 0x03,
    op_if = 0x04,
    op_else = 0x05,
    op_end = 0x0b,
    op_br = 0x0c,
    op_return = 0x0f,
    op_call = 0x10,
    op_return_call_indirect = 0x13,
    op_drop = 0x1a,
    op_select = 0x1b,
    local_get = 0x20,
    local_set = 0x21,
    local_tee = 0x22,

    i32_load = 0x28,
    i64_load = 0x29,
    f32_load = 0x2a,
    i32_load8_s = 0x2c,
    i32_load8_u = 0x2d,
    i32_load16_s = 0x2e,
    i32_load16_u = 0x2f,
    i32_store = 0x36,
    f32_store = 0x38,
    i32_store8 = 0x3a,
    i32_store16 = 0x3b,

    i32_const = 0x41,
    i64_const = 0x42,
    f32_const = 0x43,
    f64_const = 0x44,

    i32_eqz = 0x45,
    i32_eq = 0x46,
    i32_ne = 0x47,
    i32_lt_s = 0x48,
    i32_lt_u = 0x49,
    i32_gt_s = 0x4a,
    i32_gt_u = 0x4b,
    i32_le_s = 0x4c,
    i32_le_u = 0x4d,
    i32_ge_s = 0x4e,
    i32_ge_u = 0x4f,
    i64_gt_s = 0x55,
    i64_lt_s = 0x53,
    i64_ge_u = 0x5a,
    f32_eq = 0x5b,
    f32_ne = 0x5c,
    f32_lt = 0x5d,
    f32_gt = 0x5e,
    f32_le = 0x5f,
    f32_ge = 0x60,
    f64_eq = 0x61,
    f64_ne = 0x62,
    f64_lt = 0x63,
    f64_gt = 0x64,

    i32_clz = 0x67,
    i32_add = 0x6a,
    i32_sub = 0x6b,
    i32_mul = 0x6c,
    i32_and = 0x71,
    i32_or = 0x72,
    i32_xor = 0x73,
    i32_shl = 0x74,
    i32_shr_s = 0x75,
    i32_shr_u = 0x76,
    i32_rotl = 0x77,
    i32_rotr = 0x78,
    i64_add = 0x7c,
    i64_sub = 0x7d,
    i64_mul = 0x7e,
    i64_and = 0x83,
    i64_or = 0x84,
    i64_shl = 0x86,
    i64_shr_s = 0x87,
    i64_shr_u = 0x88,
    f32_abs = 0x8b,
    f32_neg = 0x8c,
    f32_sqrt = 0x91,
    f32_add = 0x92,
    f32_sub = 0x93,
    f32_mul = 0x94,
    f32_div = 0x95,
    f64_abs = 0x99,
    f64_neg = 0x9a,
    f64_sqrt = 0x9f,
    f64_add = 0xa0,
    f64_sub = 0xa1,
    f64_mul = 0xa2,
    f64_div = 0xa3,

    i32_wrap_i64 = 0xa7,
    i64_extend_i32_s = 0xac,
    i64_extend_i32_u = 0xad,
    f32_convert_i32_s = 0xb2,
    f32_convert_i32_u = 0xb3,
    f32_demote_f64 = 0xb6,
    f64_convert_i32_s = 0xb7,
    f64_convert_i32_u = 0xb8,
    f64_promote_f32 = 0xbb,
    i32_reinterpret_f32 = 0xbc,
    i64_reinterpret_f64 = 0xbd,
    f32_reinterpret_i32 = 0xbe,
    f64_reinterpret_i64 = 0xbf,
    i32_extend8_s = 0xc0,
    i32_extend16_s = 0xc1,

    // After a 0xfc prefix
    i32_trunc_sat_f32_s = 0xfc00,
    i32_trunc_sat_f32_u = 0xfc01,
    i32_trunc_sat_f64_s = 0xfc02,
    i32_trunc_sat_f64_u = 0xfc03,
};

/// Which way a branch usually goes
enum class Hint { None, Unlikely, Likely };

class Bytes {
public:
    void Byte(u8 v) {
        data.push_back(v);
    }
    void Unsigned(u64 v) {
        do {
            const u8 b = v & 0x7f;
            v >>= 7;
            Byte(v != 0 ? b | 0x80 : b);
        } while (v != 0);
    }
    void Signed(s64 v) {
        for (;;) {
            const u8 b = v & 0x7f;
            v >>= 7;
            if ((v == 0 && !(b & 0x40)) || (v == -1 && (b & 0x40))) {
                Byte(b);
                return;
            }
            Byte(b | 0x80);
        }
    }
    void Raw(const void* p, std::size_t len) {
        const u8* from = static_cast<const u8*>(p);
        data.insert(data.end(), from, from + len);
    }
    void Name(const std::string& s) {
        Unsigned(s.length());
        Raw(s.data(), s.length());
    }
    void Append(const Bytes& other) {
        Raw(other.Data(), other.Size());
    }
    void Section(u8 id, const Bytes& content) {
        Byte(id);
        Unsigned(content.Size());
        Append(content);
    }
    std::size_t Size() const {
        return data.size();
    }
    const u8* Data() const {
        return data.data();
    }

private:
    std::vector<u8> data;
};

class Function {
public:
    /// The parameters are the first local variables
    explicit Function(u32 params) : params(params) {}

    u32 AddLocal(Type type) {
        locals.push_back(type);
        return params + static_cast<u32>(locals.size()) - 1;
    }

    void Do(Op op) {
        if (op > 0xff) {
            code.Byte(op >> 8);
            code.Unsigned(op & 0xff);
        } else {
            code.Byte(static_cast<u8>(op));
        }
    }
    void Get(u32 local) {
        Do(local_get);
        code.Unsigned(local);
    }
    void Set(u32 local) {
        Do(local_set);
        code.Unsigned(local);
    }
    void Tee(u32 local) {
        Do(local_tee);
        code.Unsigned(local);
    }
    void Int(u32 v) {
        Do(i32_const);
        code.Signed(static_cast<s32>(v));
    }
    void Long(u64 v) {
        Do(i64_const);
        code.Signed(static_cast<s64>(v));
    }
    void Float(u32 bits) {
        Do(f32_const);
        code.Raw(&bits, sizeof(bits));
    }
    void Double(u64 bits) {
        Do(f64_const);
        code.Raw(&bits, sizeof(bits));
    }
    /// The address is the one on the stack plus the offset
    void Memory(Op op, u32 offset) {
        Do(op);
        code.Unsigned(Alignment(op));
        code.Unsigned(offset);
    }

    // Blocks, loops and conditions. They return a label, for Branch().
    int Block(Type type = Void) {
        return Enter(op_block, type);
    }
    int Loop(Type type = Void) {
        return Enter(op_loop, type);
    }
    int If(Type type = Void, Hint hint = Hint::None) {
        if (hint != Hint::None) {
            hints.push_back({static_cast<u32>(code.Size()), hint == Hint::Likely});
        }
        return Enter(op_if, type);
    }
    void Else() {
        Do(op_else);
    }
    void End() {
        Do(op_end);
        depth--;
    }
    void Branch(int label) {
        Do(op_br);
        code.Unsigned(depth - label);
    }

    void Call(u32 function) {
        Do(op_call);
        code.Unsigned(function);
    }
    /// The index in the function table comes last on the stack
    void ReturnCallIndirect(u32 type) {
        Do(op_return_call_indirect);
        code.Unsigned(type);
        code.Byte(0);
    }

    std::size_t Size() const {
        return code.Size();
    }

private:
    int Enter(Op op, Type type) {
        Do(op);
        code.Byte(type);
        return ++depth;
    }

    static u32 Alignment(Op op) {
        switch (op) {
        case i32_load8_s:
        case i32_load8_u:
        case i32_store8:
            return 0;
        case i32_load16_s:
        case i32_load16_u:
        case i32_store16:
            return 1;
        case i64_load:
            return 3;
        default:
            return 2;
        }
    }

    struct BranchHint {
        u32 offset;
        bool likely;
    };

    u32 params;
    int depth = 0;
    std::vector<Type> locals;
    std::vector<BranchHint> hints;
    Bytes code;

    friend class Module;
};

/// Functions that are put in the page's function table when the module is instantiated. They use
/// the page's memory, and call functions of the emulator, which are imported by their index in
/// that table: a function pointer is one.
class Module {
public:
    u32 AddType(const std::vector<Type>& params, const std::vector<Type>& results);

    /// The index of a function of the emulator for Function::Call()
    template <typename F>
    u32 Import(F* function, const std::vector<Type>& params, const std::vector<Type>& results) {
        return ImportPointer(static_cast<u32>(reinterpret_cast<uintptr_t>(function)), params,
                             results);
    }

    void Add(Function function, u32 type, u32 table_index) {
        functions.push_back({std::move(function), type, table_index});
    }

    bool Empty() const {
        return functions.empty();
    }

    Bytes Write() const;

private:
    u32 ImportPointer(u32 pointer, const std::vector<Type>& params,
                      const std::vector<Type>& results);
    static Bytes LocalsOf(const Function& f);

    struct Definition {
        Function function;
        u32 type;
        u32 table_index;
    };

    std::map<std::string, u32> types;
    std::map<u32, u32> imports;
    Bytes type_section;
    Bytes import_section;
    std::vector<Definition> functions;
};

/// Adds entries to the page's function table and returns the first of them
u32 GrowTable(u32 count);
/// Empties an entry, so that the browser can forget its function
void ClearEntry(u32 entry);
/// Compiles a module, which puts its functions in the table
bool Instantiate(const Module& module);
/// Whether return_call_indirect can be used
bool HasTailCalls();

} // namespace Core::FastInterp::Wasm
