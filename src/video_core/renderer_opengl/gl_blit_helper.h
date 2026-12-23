// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <string>

#include "common/math_util.h"
#include "video_core/rasterizer_cache/utils.h"
#include "video_core/renderer_opengl/gl_resource_manager.h"
#include "video_core/renderer_opengl/gl_state.h"

namespace VideoCore {
struct Extent;
struct TextureBlit;
struct TextureCopy;
} // namespace VideoCore

namespace OpenGL {

class Driver;
class Surface;

/// A program that draws over a whole rectangle. It is built when it is first drawn with: there are
/// sixteen of them, a game uses few, and a browser takes long to build each.
class BlitProgram {
public:
    BlitProgram() = default;
    explicit BlitProgram(std::string_view frag, std::string_view debug_name);

    operator OGLProgram&();

private:
    std::string frag;
    std::string debug_name;
    OGLProgram program;
};

class BlitHelper {
public:
    explicit BlitHelper(const Driver& driver);
    ~BlitHelper();

    bool Filter(Surface& surface, const VideoCore::TextureBlit& blit);

    bool ConvertDS24S8ToRGBA8(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);

    bool ReinterpretColor16(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);

    // Resolve the MSAA texture into the non-msaa base/scaled texture
    void ResolveTexture(Surface& surface, u32 level = 0, u32 layer = 0);
    // Copy the non-MSAA based/scaled texture into the msaa texture
    void BlitMultisample(Surface& surface, const VideoCore::TextureBlit& blit);

private:
    void FilterAnime4K(Surface& surface, const VideoCore::TextureBlit& blit);
    void FilterBicubic(Surface& surface, const VideoCore::TextureBlit& blit);
    void FilterScaleForce(Surface& surface, const VideoCore::TextureBlit& blit);
    void FilterXbrz(Surface& surface, const VideoCore::TextureBlit& blit);
    void FilterMMPX(Surface& surface, const VideoCore::TextureBlit& blit);

    void SetParams(OGLProgram& program, const VideoCore::Extent& src_extent,
                   Common::Rectangle<u32> src_rect);
    void Draw(OGLProgram& program, GLuint dst_tex, GLuint dst_fbo, u32 dst_level,
              Common::Rectangle<u32> dst_rect, bool multisample = false);

private:
    const Driver& driver;
    OGLVertexArray vao;
    OpenGLState state;
    OGLFramebuffer read_fbo;
    OGLFramebuffer draw_fbo;
    OGLSampler linear_sampler;
    OGLSampler nearest_sampler;

    BlitProgram bicubic_program;
    BlitProgram pass_through_program;
    BlitProgram scale_force_program;
    BlitProgram xbrz_program;
    BlitProgram mmpx_program;
    BlitProgram gradient_x_program;
    BlitProgram gradient_y_program;
    BlitProgram refine_program;
    BlitProgram d24s8_to_rgba8;
    BlitProgram d24s8_to_rgba8_ms;
    std::array<std::array<BlitProgram, 3>, 3> color16_reinterpret;

    OGLTexture temp_tex;
    VideoCore::Extent temp_extent{};
    bool use_texture_view{true};
};

} // namespace OpenGL
