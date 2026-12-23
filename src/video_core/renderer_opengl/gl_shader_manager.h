// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <memory>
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
        Pending, ///< The browser is still compiling it
        Ready,   ///< It can draw
        Refused, ///< The browser did not take it
    };

    /**
     * Asks the browser for the program of the shaders in use, the first time they are used
     * together, and says whether it can draw. Does not wait for the browser: a program takes it up
     * to seconds, and the page would stand still meanwhile.
     * With `at_frame_end` the browser is asked at the end of the frame, behind the programs that
     * other draws of the frame are left out for.
     */
    ProgramState PrepareProgram(bool at_frame_end);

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

    /// Ends a frame: asks for the programs kept for its end, and the ones still pending are asked
    /// about again.
    void TickFrame();
#endif

private:
    Frontend::EmuWindow& emu_window;
    const Driver& driver;
    bool strict_context_required;
    class Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace OpenGL
