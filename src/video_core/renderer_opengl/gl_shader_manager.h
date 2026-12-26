// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <memory>
#ifdef __EMSCRIPTEN__
#include <unordered_map>
#endif
#include "video_core/rasterizer_interface.h"

namespace Frontend {
class EmuWindow;
}

namespace Pica {
struct RegsInternal;
struct ShaderSetup;
} // namespace Pica

namespace Pica::Shader {
union UserConfig;
}

namespace OpenGL {

class Driver;
class OpenGLState;

enum UniformBindings {
    VSPicaData = 0,
    VSData = 1,
    FSData = 2,
};

/// A class that manage different shader stages and configures them with given config data.
class ShaderProgramManager {
public:
    ShaderProgramManager(Frontend::EmuWindow& emu_window, const Driver& driver, u64 title_id,
                         bool separable, bool accurate_color_truncation);
    ~ShaderProgramManager();

    void LoadDiskCache(const std::atomic_bool& stop_loading,
                       const VideoCore::DiskResourceLoadCallback& callback, bool accurate_mul);

    bool UseProgrammableVertexShader(const Pica::RegsInternal& config, Pica::ShaderSetup& setup,
                                     bool accurate_mul);

    void UseTrivialVertexShader();

    void UseFixedGeometryShader(const Pica::RegsInternal& regs);

    void UseTrivialGeometryShader();

    void UseFragmentShader(const Pica::RegsInternal& config, const Pica::Shader::UserConfig& user);

    void ApplyTo(OpenGLState& state, bool accurate_mul);

    u64 GetProgramID() const;

#ifdef __EMSCRIPTEN__
    /// What became of a program the browser was asked for
    enum class ProgramState {
        Pending, ///< The browser is still compiling it, or is still to be asked for it
        Ready,   ///< It can draw
        Refused, ///< The browser did not take it
    };

    /**
     * Asks the browser for the program of the shaders in use, the first time they are used
     * together, and says whether it can draw. Does not wait for the browser: a program takes it up
     * to seconds, and the page would stand still meanwhile.
     * The browser is asked at the end of the frame, for the `urgent` ones first: those whose draws
     * are left out until they are ready.
     * A browser that cannot say when a program is ready, as Firefox, is waited for at once. One
     * that would take it too long, for a long vertex shader, stays Pending and is never asked for:
     * its draws are done in two steps.
     */
    ProgramState PrepareProgram(bool urgent);

    /**
     * The same for the two programs that draw in two steps what the program of the shaders in use
     * draws in one. The first works the vertices out and keeps them in a buffer, the second draws
     * them. The browser compiles the vertex shaders of the console slowly, and a game uses each of
     * them with many fragment shaders. The first step needs only one program for all of those, and
     * the program of the second is a small one.
     */
    ProgramState PrepareTwoSteps();

    void ApplyFirstStepTo(OpenGLState& state);
    void ApplySecondStepTo(OpenGLState& state);

    /// Ends a frame: takes the programs the browser has ready and asks it for the next ones.
    void TickFrame();
#endif

private:
    Frontend::EmuWindow& emu_window;
    const Driver& driver;
    bool strict_context_required;
    class Impl;
    std::unique_ptr<Impl> impl;

#ifdef __EMSCRIPTEN__
    /**
     * Loading a savestate builds the renderer again, in the same context. What the managers of the
     * old one had stays here meanwhile, by title, for those of the new one: asked for once more, a
     * browser would take a few frames to give the programs, and the first picture after each load
     * would have nothing drawn in it.
     */
    static std::unordered_map<u64, std::unique_ptr<Impl>> kept;
#endif
};
} // namespace OpenGL
