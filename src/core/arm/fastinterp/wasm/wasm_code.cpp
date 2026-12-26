// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#ifdef __EMSCRIPTEN__

#include <emscripten.h>

#include "core/arm/fastinterp/wasm/wasm_code.h"

// clang-format off
EM_JS_DEPS(azahar_wasm_code, "$wasmTable");

EM_JS(unsigned, azahar_grow_table, (unsigned count), {
    const first = wasmTable.length;
    wasmTable.grow(count);
    return first;
});

EM_JS(void, azahar_clear_entry, (unsigned entry), {
    wasmTable.set(entry, null);
});

EM_JS(bool, azahar_instantiate, (const void* code, unsigned size), {
    try {
        // The browser takes no code from memory that threads share
        const module = new WebAssembly.Module(HEAPU8.slice(code, code + size));
        new WebAssembly.Instance(module, {
            e: { memory: wasmMemory, table: wasmTable },
            f: new Proxy({}, { get: (_, pointer) => wasmTable.get(Number(pointer)) })
        });
        return true;
    } catch (e) {
        console.error('Azahar: a module could not be compiled:', e);
        return false;
    }
});

// Is a function whose body is a tail call a valid one? An iPhone or an iPad says that it is, but
// PlayAgain (playagain.app), whose PPSSPP has a recompiler for a web page too, found that it closes
// the whole page as a game opens with such code, and plays it without. An iPad may give itself a
// Mac's name, and a Mac has no touch screen.
EM_JS(bool, azahar_has_tail_calls, (), {
    const name = navigator.userAgent;
    if (/iPhone|iPad|iPod/.test(name) || (/Macintosh/.test(name) && navigator.maxTouchPoints > 1)) {
        return false;
    }
    return WebAssembly.validate(new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0,
        1, 4, 1, 96, 0, 0,
        3, 2, 1, 0,
        10, 6, 1, 4, 0, 18, 0, 11
    ]));
});
// clang-format on

namespace Core::FastInterp::Wasm {

u32 Module::AddType(const std::vector<Type>& params, const std::vector<Type>& results) {
    Bytes t;
    t.Byte(0x60);
    t.Unsigned(params.size());
    t.Raw(params.data(), params.size());
    t.Unsigned(results.size());
    t.Raw(results.data(), results.size());
    const std::string key(reinterpret_cast<const char*>(t.Data()), t.Size());
    const auto [it, added] = types.try_emplace(key, static_cast<u32>(types.size()));
    if (added) {
        type_section.Append(t);
    }
    return it->second;
}

u32 Module::ImportPointer(u32 pointer, const std::vector<Type>& params,
                          const std::vector<Type>& results) {
    const auto [it, added] = imports.try_emplace(pointer, static_cast<u32>(imports.size()));
    if (added) {
        import_section.Name("f");
        import_section.Name(std::to_string(pointer));
        import_section.Byte(0); // a function
        import_section.Unsigned(AddType(params, results));
    }
    return it->second;
}

Bytes Module::LocalsOf(const Function& f) {
    Bytes groups;
    u32 count = 0;
    for (std::size_t i = 0; i < f.locals.size();) {
        std::size_t end = i;
        while (end < f.locals.size() && f.locals[end] == f.locals[i]) {
            end++;
        }
        groups.Unsigned(end - i);
        groups.Byte(f.locals[i]);
        count++;
        i = end;
    }
    Bytes out;
    out.Unsigned(count);
    out.Append(groups);
    return out;
}

Bytes Module::Write() const {
    Bytes out;
    out.Raw("\0asm\1\0\0\0", 8);

    Bytes section;
    section.Unsigned(types.size());
    section.Append(type_section);
    out.Section(1, section);

    section = {};
    section.Unsigned(imports.size() + 2);
    // The functions come first, as they are numbered in that order
    section.Append(import_section);
    section.Name("e");
    section.Name("memory");
    section.Byte(2);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    section.Byte(3); // shared, with the most pages there may be
    section.Unsigned(1);
    section.Unsigned(65536);
#else
    section.Byte(0);
    section.Unsigned(1);
#endif
    section.Name("e");
    section.Name("table");
    section.Byte(1);
    section.Byte(0x70); // function references
    section.Byte(0);
    section.Unsigned(1);
    out.Section(2, section);

    section = {};
    section.Unsigned(functions.size());
    for (const Definition& def : functions) {
        section.Unsigned(def.type);
    }
    out.Section(3, section);

    section = {};
    section.Unsigned(functions.size());
    for (std::size_t i = 0; i < functions.size(); i++) {
        section.Byte(0); // at this index of table 0
        section.Byte(i32_const);
        section.Signed(static_cast<s32>(functions[i].table_index));
        section.Byte(op_end);
        section.Unsigned(1);
        section.Unsigned(imports.size() + i);
    }
    out.Section(9, section);

    Bytes hints;
    u32 hinted = 0;
    section = {};
    section.Unsigned(functions.size());
    for (std::size_t i = 0; i < functions.size(); i++) {
        const Function& f = functions[i].function;
        Bytes body = LocalsOf(f);
        if (!f.hints.empty()) {
            hinted++;
            hints.Unsigned(imports.size() + i);
            hints.Unsigned(f.hints.size());
            for (const Function::BranchHint& hint : f.hints) {
                hints.Unsigned(body.Size() + hint.offset);
                hints.Byte(1);
                hints.Byte(hint.likely);
            }
        }
        body.Append(f.code);
        body.Byte(op_end);
        section.Unsigned(body.Size());
        section.Append(body);
    }
    if (hinted != 0) {
        Bytes hint_section;
        hint_section.Name("metadata.code.branch_hint");
        hint_section.Unsigned(hinted);
        hint_section.Append(hints);
        out.Section(0, hint_section);
    }
    out.Section(10, section);

    return out;
}

u32 GrowTable(u32 count) {
    return azahar_grow_table(count);
}

void ClearEntry(u32 entry) {
    azahar_clear_entry(entry);
}

bool HasTailCalls() {
    static const bool has = azahar_has_tail_calls();
    return has;
}

bool Instantiate(const Module& module) {
    const Bytes code = module.Write();
    return azahar_instantiate(code.Data(), static_cast<u32>(code.Size()));
}

} // namespace Core::FastInterp::Wasm

#endif
