// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "common/alignment.h"
#include "common/assert.h"
#include "common/literals.h"
#include "common/logging/log.h"
#include "common/math_util.h"
#include "common/microprofile.h"
#include "core/loader/loader.h"
#include "video_core/pica/pica_core.h"
#include "video_core/renderer_opengl/gl_rasterizer.h"
#include "video_core/renderer_opengl/pica_to_gl.h"
#include "video_core/renderer_opengl/renderer_opengl.h"
#include "video_core/shader/generator/shader_gen.h"
#include "video_core/texture/texture_decode.h"

namespace OpenGL {

namespace {

MICROPROFILE_DEFINE(OpenGL_VAO, "OpenGL", "Vertex Array Setup", MP_RGB(255, 128, 0));
MICROPROFILE_DEFINE(OpenGL_VS, "OpenGL", "Vertex Shader Setup", MP_RGB(192, 128, 128));
MICROPROFILE_DEFINE(OpenGL_GS, "OpenGL", "Geometry Shader Setup", MP_RGB(128, 192, 128));
MICROPROFILE_DEFINE(OpenGL_Drawing, "OpenGL", "Drawing", MP_RGB(128, 128, 192));
MICROPROFILE_DEFINE(OpenGL_Display, "OpenGL", "Display", MP_RGB(128, 128, 192));

using VideoCore::SurfaceType;
using namespace Common::Literals;
using namespace Pica::Shader::Generator;

#ifdef __EMSCRIPTEN__
// Each upload gives the buffer new storage in the browser (see OGLStreamBuffer), so these are the
// largest single uploads, not the room of a whole frame.
constexpr std::size_t VERTEX_BUFFER_SIZE = 16_MiB;
constexpr std::size_t INDEX_BUFFER_SIZE = 256_KiB;
constexpr std::size_t UNIFORM_BUFFER_SIZE = 256_KiB;
// A byte takes four once it is a float.
constexpr std::size_t VERTEX_INPUT_LIMIT = VERTEX_BUFFER_SIZE / 4;
// The most vertices of a draw done in two steps, which is all that an index of 16 bits reaches.
constexpr std::size_t WORKED_OUT_VERTICES = 65536;
#else
constexpr std::size_t VERTEX_BUFFER_SIZE = 16_MiB;
constexpr std::size_t VERTEX_INPUT_LIMIT = VERTEX_BUFFER_SIZE;
constexpr std::size_t INDEX_BUFFER_SIZE = 2_MiB;
constexpr std::size_t UNIFORM_BUFFER_SIZE = 8_MiB;
#endif
constexpr std::size_t TEXTURE_BUFFER_SIZE = 2_MiB;

#ifdef __EMSCRIPTEN__
// The tables' textures: rows of RG32F, or half as many rows of RGBA32F over the same bytes. The
// width is written in FetchLut, in the fragment program.
constexpr GLsizei LUT_TEXTURE_WIDTH = 1024;
constexpr GLsizei LUT_TEXTURE_HEIGHT = 64;
#endif

GLenum MakePrimitiveMode(Pica::PipelineRegs::TriangleTopology topology) {
    switch (topology) {
    case Pica::PipelineRegs::TriangleTopology::Shader:
    case Pica::PipelineRegs::TriangleTopology::List:
        return GL_TRIANGLES;
    case Pica::PipelineRegs::TriangleTopology::Fan:
        return GL_TRIANGLE_FAN;
    case Pica::PipelineRegs::TriangleTopology::Strip:
        return GL_TRIANGLE_STRIP;
    default:
        UNREACHABLE();
    }
    return GL_TRIANGLES;
}

GLenum MakeAttributeType(Pica::PipelineRegs::VertexAttributeFormat format) {
    switch (format) {
    case Pica::PipelineRegs::VertexAttributeFormat::BYTE:
        return GL_BYTE;
    case Pica::PipelineRegs::VertexAttributeFormat::UBYTE:
        return GL_UNSIGNED_BYTE;
    case Pica::PipelineRegs::VertexAttributeFormat::SHORT:
        return GL_SHORT;
    case Pica::PipelineRegs::VertexAttributeFormat::FLOAT:
        return GL_FLOAT;
    }
    return GL_UNSIGNED_BYTE;
}

#ifdef __EMSCRIPTEN__
template <typename T, u32 num_elements>
u8* WriteAsFloats(u8* dest, const u8* src, u32 stride, u32 num_vertices) {
    auto* out = reinterpret_cast<float*>(dest);
    for (u32 vertex = 0; vertex < num_vertices; vertex++) {
        std::array<T, num_elements> elements;
        std::memcpy(elements.data(), src, sizeof(elements));
        for (u32 i = 0; i < num_elements; i++) {
            out[i] = static_cast<float>(elements[i]);
        }
        src += stride;
        out += num_elements;
    }
    return reinterpret_cast<u8*>(out);
}

template <typename T>
u8* WriteAsFloats(u8* dest, const u8* src, u32 stride, u32 num_elements, u32 num_vertices) {
    switch (num_elements) {
    case 1:
        return WriteAsFloats<T, 1>(dest, src, stride, num_vertices);
    case 2:
        return WriteAsFloats<T, 2>(dest, src, stride, num_vertices);
    case 3:
        return WriteAsFloats<T, 3>(dest, src, stride, num_vertices);
    default:
        return WriteAsFloats<T, 4>(dest, src, stride, num_vertices);
    }
}

/// Whether every attribute of a loader is made of floats already
bool HasOnlyFloats(const decltype(Pica::PipelineRegs::vertex_attributes)& attributes,
                   const auto& loader) {
    for (u32 comp = 0; comp < loader.component_count && comp < 12; ++comp) {
        const u32 attribute = loader.GetComponent(comp);
        if (attribute < 12 &&
            attributes.GetFormat(attribute) != Pica::PipelineRegs::VertexAttributeFormat::FLOAT) {
            return false;
        }
    }
    return true;
}

/// Writes one attribute of a run of vertices as floats, with nothing between two vertices, and
/// returns where the next can be written.
u8* WriteAsFloats(Pica::PipelineRegs::VertexAttributeFormat format, u8* dest, const u8* src,
                  u32 stride, u32 num_elements, u32 num_vertices) {
    switch (format) {
    case Pica::PipelineRegs::VertexAttributeFormat::BYTE:
        return WriteAsFloats<s8>(dest, src, stride, num_elements, num_vertices);
    case Pica::PipelineRegs::VertexAttributeFormat::UBYTE:
        return WriteAsFloats<u8>(dest, src, stride, num_elements, num_vertices);
    case Pica::PipelineRegs::VertexAttributeFormat::SHORT:
        return WriteAsFloats<s16>(dest, src, stride, num_elements, num_vertices);
    case Pica::PipelineRegs::VertexAttributeFormat::FLOAT:
        break;
    }
    return WriteAsFloats<float>(dest, src, stride, num_elements, num_vertices);
}
#endif

[[nodiscard]] GLsizeiptr TextureBufferSize(const Driver& driver, bool is_lf) {
    // Use the smallest texel size from the texel views
    // which corresponds to GL_RG32F
#ifdef __EMSCRIPTEN__
    // OpenGL ES 3.0 has no texture buffers: the tables are in textures of 1024 texels a row.
    return static_cast<GLsizeiptr>(LUT_TEXTURE_WIDTH) * LUT_TEXTURE_HEIGHT * sizeof(Common::Vec2f);
#endif
    GLint max_texel_buffer_size;
    glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &max_texel_buffer_size);
    GLsizeiptr candidate = std::min<GLsizeiptr>(max_texel_buffer_size * 8ULL, TEXTURE_BUFFER_SIZE);

    if (driver.HasBug(DriverBug::SlowTextureBufferWithBigSize) && !is_lf) {
        constexpr GLsizeiptr FIXUP_TEXTURE_BUFFER_SIZE = static_cast<GLsizeiptr>(1 << 14); // 16384
        return FIXUP_TEXTURE_BUFFER_SIZE;
    }

    return candidate;
}

} // Anonymous namespace

RasterizerOpenGL::RasterizerOpenGL(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                                   VideoCore::CustomTexManager& custom_tex_manager,
                                   VideoCore::RendererBase& renderer, Driver& driver_)
    : VideoCore::RasterizerAccelerated{memory, pica}, driver{driver_},
      render_window{renderer.GetRenderWindow()}, runtime{driver, renderer},
      res_cache{memory, custom_tex_manager, runtime, regs, renderer},
      vertex_buffer{driver, GL_ARRAY_BUFFER, VERTEX_BUFFER_SIZE},
      uniform_buffer{driver, GL_UNIFORM_BUFFER, UNIFORM_BUFFER_SIZE},
      index_buffer{driver, GL_ELEMENT_ARRAY_BUFFER, INDEX_BUFFER_SIZE},
      texture_buffer{driver, GL_TEXTURE_BUFFER, TextureBufferSize(driver, false)},
      texture_lf_buffer{driver, GL_TEXTURE_BUFFER, TextureBufferSize(driver, true)} {

    // Clipping plane 0 is always enabled for PICA fixed clip plane z <= 0
    state.clip_distance[0] = true;

    // Generate VAO
    sw_vao.Create();
    hw_vao.Create();

    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &uniform_buffer_alignment);
    uniform_size_aligned_vs_pica =
        Common::AlignUp<std::size_t>(sizeof(VSPicaUniformData), uniform_buffer_alignment);
    uniform_size_aligned_vs =
        Common::AlignUp<std::size_t>(sizeof(VSUniformData), uniform_buffer_alignment);
    uniform_size_aligned_fs =
        Common::AlignUp<std::size_t>(sizeof(FSUniformData), uniform_buffer_alignment);

    // Set vertex attributes for software shader path
    state.draw.vertex_array = sw_vao.handle;
    state.draw.vertex_buffer = vertex_buffer.GetHandle();
    state.Apply();

    glVertexAttribPointer(ATTRIBUTE_POSITION, 4, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, position));
    glEnableVertexAttribArray(ATTRIBUTE_POSITION);

    glVertexAttribPointer(ATTRIBUTE_COLOR, 4, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, color));
    glEnableVertexAttribArray(ATTRIBUTE_COLOR);

    glVertexAttribPointer(ATTRIBUTE_TEXCOORD0, 2, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, tex_coord0));
    glVertexAttribPointer(ATTRIBUTE_TEXCOORD1, 2, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, tex_coord1));
    glVertexAttribPointer(ATTRIBUTE_TEXCOORD2, 2, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, tex_coord2));
    glEnableVertexAttribArray(ATTRIBUTE_TEXCOORD0);
    glEnableVertexAttribArray(ATTRIBUTE_TEXCOORD1);
    glEnableVertexAttribArray(ATTRIBUTE_TEXCOORD2);

    glVertexAttribPointer(ATTRIBUTE_TEXCOORD0_W, 1, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, tex_coord0_w));
    glEnableVertexAttribArray(ATTRIBUTE_TEXCOORD0_W);

    glVertexAttribPointer(ATTRIBUTE_NORMQUAT, 4, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, normquat));
    glEnableVertexAttribArray(ATTRIBUTE_NORMQUAT);

    glVertexAttribPointer(ATTRIBUTE_VIEW, 3, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, view));
    glEnableVertexAttribArray(ATTRIBUTE_VIEW);

    // Allocate and bind texture buffer lut textures
    texture_buffer_lut_lf.Create();
    texture_buffer_lut_rg.Create();
    texture_buffer_lut_rgba.Create();
    state.texture_buffer_lut_lf.texture_buffer = texture_buffer_lut_lf.handle;
    state.texture_buffer_lut_rg.texture_buffer = texture_buffer_lut_rg.handle;
    state.texture_buffer_lut_rgba.texture_buffer = texture_buffer_lut_rgba.handle;
    state.Apply();
#ifdef __EMSCRIPTEN__
    const auto init_lut = [](GLenum unit, GLenum internal_format, GLsizei height) {
        glActiveTexture(unit);
        glTexStorage2D(GL_TEXTURE_2D, 1, internal_format, LUT_TEXTURE_WIDTH, height);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    };
    init_lut(TextureUnits::TextureBufferLUT_LF.Enum(), GL_RG32F, LUT_TEXTURE_HEIGHT);
    init_lut(TextureUnits::TextureBufferLUT_RG.Enum(), GL_RG32F, LUT_TEXTURE_HEIGHT);
    init_lut(TextureUnits::TextureBufferLUT_RGBA.Enum(), GL_RGBA32F, LUT_TEXTURE_HEIGHT / 2);
#else
    glActiveTexture(TextureUnits::TextureBufferLUT_LF.Enum());
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RG32F, texture_lf_buffer.GetHandle());
    glActiveTexture(TextureUnits::TextureBufferLUT_RG.Enum());
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RG32F, texture_buffer.GetHandle());
    glActiveTexture(TextureUnits::TextureBufferLUT_RGBA.Enum());
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, texture_buffer.GetHandle());
#endif

#ifdef __EMSCRIPTEN__
    // The vertices of the software shader path again, this time where the card leaves them
    worked_out_vertices.Create();
    worked_out_vao.Create();
    state.draw.vertex_array = worked_out_vao.handle;
    state.draw.vertex_buffer = worked_out_vertices.handle;
    state.Apply();
    glBufferData(GL_ARRAY_BUFFER, WORKED_OUT_VERTICES * sizeof(HardwareVertex), nullptr,
                 GL_STREAM_COPY);
    const auto set_attribute = [](GLuint attribute, GLint components, std::size_t offset) {
        glVertexAttribPointer(attribute, components, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                              reinterpret_cast<const void*>(offset));
        glEnableVertexAttribArray(attribute);
    };
    set_attribute(ATTRIBUTE_POSITION, 4, offsetof(HardwareVertex, position));
    set_attribute(ATTRIBUTE_COLOR, 4, offsetof(HardwareVertex, color));
    set_attribute(ATTRIBUTE_TEXCOORD0, 2, offsetof(HardwareVertex, tex_coord0));
    set_attribute(ATTRIBUTE_TEXCOORD1, 2, offsetof(HardwareVertex, tex_coord1));
    set_attribute(ATTRIBUTE_TEXCOORD2, 2, offsetof(HardwareVertex, tex_coord2));
    set_attribute(ATTRIBUTE_TEXCOORD0_W, 1, offsetof(HardwareVertex, tex_coord0_w));
    set_attribute(ATTRIBUTE_NORMQUAT, 4, offsetof(HardwareVertex, normquat));
    set_attribute(ATTRIBUTE_VIEW, 3, offsetof(HardwareVertex, view));
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffer.GetHandle());
    state.draw.vertex_buffer = vertex_buffer.GetHandle();
#endif

    // Bind index buffer for hardware shader path
    state.draw.vertex_array = hw_vao.handle;
    state.Apply();
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffer.GetHandle());

    glEnable(GL_BLEND);

#ifndef __EMSCRIPTEN__
    // GL_MULTISAMPLE is enabled by default by the OpenGL spec
    // Enable per-sample shading by default
    state.multisample.sample_shading = GL_TRUE;
    glMinSampleShading(1.0f);
#endif
}

RasterizerOpenGL::~RasterizerOpenGL() = default;

void RasterizerOpenGL::TickFrame() {
    res_cache.TickFrame();
#ifdef __EMSCRIPTEN__
    if (curr_shader_manager) {
        curr_shader_manager->TickFrame();
    }
#endif
}

void RasterizerOpenGL::LoadDefaultDiskResources(
    const std::atomic_bool& stop_loading, const VideoCore::DiskResourceLoadCallback& callback) {
    // First element in vector is the default one and cannot be removed.
    u64 program_id;
    if (Core::System::GetInstance().GetAppLoader().ReadProgramId(program_id) !=
        Loader::ResultStatus::Success) {
        program_id = 0;
    }

    shader_managers.clear();
    curr_shader_manager = shader_managers.emplace_back(std::make_shared<ShaderProgramManager>(
        render_window, driver, program_id, !driver.IsOpenGLES(), accurate_color_truncation));

    curr_shader_manager->LoadDiskCache(stop_loading, callback, accurate_mul);
}

void RasterizerOpenGL::SwitchDiskResources(u64 title_id) {
    // NOTE: curr_shader_manager can be null if emulation restarted without calling
    // LoadDefaultDiskResources

    // Check if the current manager is for the specified TID.
    if (curr_shader_manager && curr_shader_manager->GetProgramID() == title_id) {
        return;
    }

    // Search for an existing manager
    size_t new_pos = 0;
    for (new_pos = 0; new_pos < shader_managers.size(); new_pos++) {
        if (shader_managers[new_pos]->GetProgramID() == title_id) {
            break;
        }
    }
    // Manager does not exist, create it and append to the end
    if (new_pos >= shader_managers.size()) {
        new_pos = shader_managers.size();
        auto& new_manager = shader_managers.emplace_back(std::make_shared<ShaderProgramManager>(
            render_window, driver, title_id, !driver.IsOpenGLES(), accurate_color_truncation));

        if (switch_disk_resources_callback) {
            switch_disk_resources_callback(VideoCore::LoadCallbackStage::Prepare, 0, 0, "");
        }

        std::atomic_bool stop_loading;
        new_manager->LoadDiskCache(stop_loading, switch_disk_resources_callback, accurate_mul);

        if (switch_disk_resources_callback) {
            switch_disk_resources_callback(VideoCore::LoadCallbackStage::Complete, 0, 0, "");
        }
    }

    auto is_applet = [](u64 tid) {
        constexpr u32 APPLET_TID_HIGH = 0x00040030;
        return static_cast<u32>(tid >> 32) == APPLET_TID_HIGH;
    };

    bool prev_applet = curr_shader_manager ? is_applet(curr_shader_manager->GetProgramID()) : false;
    bool new_applet = is_applet(shader_managers[new_pos]->GetProgramID());
    curr_shader_manager = shader_managers[new_pos];

    if (prev_applet) {
        // If we came from an applet, clean up all other applets
        for (auto it = shader_managers.begin(); it != shader_managers.end();) {
            if (it == shader_managers.begin() || *it == curr_shader_manager ||
                !is_applet((*it)->GetProgramID())) {
                it++;
                continue;
            }
            it = shader_managers.erase(it);
        }
    }
    if (!new_applet) {
        // If we are going into a non-applet, clean up everything
        for (auto it = shader_managers.begin(); it != shader_managers.end();) {
            if (it == shader_managers.begin() || *it == curr_shader_manager) {
                it++;
                continue;
            }
            it = shader_managers.erase(it);
        }
    }
}

void RasterizerOpenGL::SyncDrawState() {
    SyncDrawUniforms();

    // SyncClipEnabled();
    state.clip_distance[1] = regs.rasterizer.clip_enable != 0;
    // SyncCullMode();
    state.cull.enabled = regs.rasterizer.cull_mode != Pica::RasterizerRegs::CullMode::KeepAll &&
                         regs.rasterizer.cull_mode != Pica::RasterizerRegs::CullMode::KeepAll2;
    if (state.cull.enabled) {
        state.cull.front_face =
            regs.rasterizer.cull_mode == Pica::RasterizerRegs::CullMode::KeepClockWise ? GL_CW
                                                                                       : GL_CCW;
    }
    // If the framebuffer is flipped, vertex shader flips vertex y, so invert culling
    const bool is_flipped = regs.framebuffer.framebuffer.IsFlipped();
    state.cull.mode = is_flipped && state.cull.enabled ? GL_FRONT : GL_BACK;
    // SyncBlendEnabled();
    state.blend.enabled = (regs.framebuffer.output_merger.alphablend_enable == 1);
    // SyncBlendFuncs();
    const bool has_minmax_factor = driver.HasBlendMinMaxFactor();
    state.blend.rgb_equation = PicaToGL::BlendEquation(
        regs.framebuffer.output_merger.alpha_blending.blend_equation_rgb, has_minmax_factor);
    state.blend.a_equation = PicaToGL::BlendEquation(
        regs.framebuffer.output_merger.alpha_blending.blend_equation_a, has_minmax_factor);
    state.blend.src_rgb_func =
        PicaToGL::BlendFunc(regs.framebuffer.output_merger.alpha_blending.factor_source_rgb);
    state.blend.dst_rgb_func =
        PicaToGL::BlendFunc(regs.framebuffer.output_merger.alpha_blending.factor_dest_rgb);
    state.blend.src_a_func =
        PicaToGL::BlendFunc(regs.framebuffer.output_merger.alpha_blending.factor_source_a);
    state.blend.dst_a_func =
        PicaToGL::BlendFunc(regs.framebuffer.output_merger.alpha_blending.factor_dest_a);
    if (!has_minmax_factor) {
        // Blending with min/max equations is emulated in the fragment shader so
        // configure blending to not modify the incoming fragment color.
        emulate_minmax_blend = false;
        if (state.EmulateColorBlend()) {
            emulate_minmax_blend = true;
            state.blend.rgb_equation = GL_FUNC_ADD;
            state.blend.src_rgb_func = GL_ONE;
            state.blend.dst_rgb_func = GL_ZERO;
        }
        if (state.EmulateAlphaBlend()) {
            emulate_minmax_blend = true;
            state.blend.a_equation = GL_FUNC_ADD;
            state.blend.src_a_func = GL_ONE;
            state.blend.dst_a_func = GL_ZERO;
        }
    }
    // SyncBlendColor();
    const auto blend_color = PicaToGL::ColorRGBA8(regs.framebuffer.output_merger.blend_const.raw);
    state.blend.color.red = blend_color[0];
    state.blend.color.green = blend_color[1];
    state.blend.color.blue = blend_color[2];
    state.blend.color.alpha = blend_color[3];
    // SyncLogicOp();
    // SyncColorWriteMask();
    state.logic_op = PicaToGL::LogicOp(regs.framebuffer.output_merger.logic_op);
    if (driver.IsOpenGLES() && !regs.framebuffer.output_merger.alphablend_enable &&
        regs.framebuffer.output_merger.logic_op == Pica::FramebufferRegs::LogicOp::NoOp) {
        // Color output is disabled by logic operation. We use color write mask to skip
        // color but allow depth write.
        state.color_mask = {};
    } else {
        auto is_color_write_enabled = [&](u32 value) {
            return (regs.framebuffer.framebuffer.allow_color_write != 0 && value != 0) ? GL_TRUE
                                                                                       : GL_FALSE;
        };
        state.color_mask.red_enabled =
            is_color_write_enabled(regs.framebuffer.output_merger.red_enable);
        state.color_mask.green_enabled =
            is_color_write_enabled(regs.framebuffer.output_merger.green_enable);
        state.color_mask.blue_enabled =
            is_color_write_enabled(regs.framebuffer.output_merger.blue_enable);
        state.color_mask.alpha_enabled =
            is_color_write_enabled(regs.framebuffer.output_merger.alpha_enable);
    }
    // SyncStencilTest();
    state.stencil.test_enabled =
        regs.framebuffer.output_merger.stencil_test.enable &&
        regs.framebuffer.framebuffer.depth_format == Pica::FramebufferRegs::DepthFormat::D24S8;
    state.stencil.test_func =
        PicaToGL::CompareFunc(regs.framebuffer.output_merger.stencil_test.func);
    state.stencil.test_ref = regs.framebuffer.output_merger.stencil_test.reference_value;
    state.stencil.test_mask = regs.framebuffer.output_merger.stencil_test.input_mask;
    state.stencil.action_stencil_fail =
        PicaToGL::StencilOp(regs.framebuffer.output_merger.stencil_test.action_stencil_fail);
    state.stencil.action_depth_fail =
        PicaToGL::StencilOp(regs.framebuffer.output_merger.stencil_test.action_depth_fail);
    state.stencil.action_depth_pass =
        PicaToGL::StencilOp(regs.framebuffer.output_merger.stencil_test.action_depth_pass);
    // SyncDepthTest();
    state.depth.test_enabled = regs.framebuffer.output_merger.depth_test_enable == 1 ||
                               regs.framebuffer.output_merger.depth_write_enable == 1;
    state.depth.test_func =
        regs.framebuffer.output_merger.depth_test_enable == 1
            ? PicaToGL::CompareFunc(regs.framebuffer.output_merger.depth_test_func)
            : GL_ALWAYS;
    // SyncStencilWriteMask();
    state.stencil.write_mask =
        (regs.framebuffer.framebuffer.allow_depth_stencil_write != 0)
            ? static_cast<GLuint>(regs.framebuffer.output_merger.stencil_test.write_mask)
            : 0;
    // SyncDepthWriteMask();
    state.depth.write_mask = (regs.framebuffer.framebuffer.allow_depth_stencil_write != 0 &&
                              regs.framebuffer.output_merger.depth_write_enable)
                                 ? GL_TRUE
                                 : GL_FALSE;
}

GLsizeiptr RasterizerOpenGL::SetupVertexArray(u8* array_ptr, GLintptr buffer_offset,
                                              GLuint vs_input_index_min,
                                              GLuint vs_input_index_max) {
    MICROPROFILE_SCOPE(OpenGL_VAO);
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    PAddr base_address = vertex_attributes.GetPhysicalBaseAddress();

    state.draw.vertex_array = hw_vao.handle;
    state.draw.vertex_buffer = vertex_buffer.GetHandle();
    state.Apply();

    const GLintptr begin = buffer_offset;
    std::array<bool, 16> enable_attributes{};
#ifdef __EMSCRIPTEN__
    // Every upload starts at the same place of the buffer, so most draws point where the last did.
    const auto point_to = [this](u32 input_reg, const AttributePointer& pointer) {
        if (std::exchange(hw_vao_pointers[input_reg], pointer) != pointer) {
            glVertexAttribPointer(input_reg, pointer.size, pointer.type, GL_FALSE, pointer.stride,
                                  reinterpret_cast<GLvoid*>(pointer.offset));
        }
    };
#endif

    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }

        const PAddr data_addr =
            base_address + loader.data_offset + (vs_input_index_min * loader.byte_count);

        const u32 vertex_num = vs_input_index_max - vs_input_index_min + 1;
        const u32 data_size = loader.byte_count * vertex_num;

        res_cache.FlushRegion(data_addr, data_size);
        const u8* data = memory.GetPhysicalPointer(data_addr);

#ifdef __EMSCRIPTEN__
        // On Windows WebGL runs over Direct3D, which has a vertex program compiled for the types of
        // its inputs. The browser has it ready for floats. For any other type it compiles it again
        // at the first draw, and the page waits.
        const bool as_floats = !HasOnlyFloats(vertex_attributes, loader);
#else
        constexpr bool as_floats = false;
#endif

        u32 offset = 0;
        for (u32 comp = 0; comp < loader.component_count && comp < 12; ++comp) {
            u32 attribute_index = loader.GetComponent(comp);
            if (attribute_index < 12) {
                if (vertex_attributes.GetNumElements(attribute_index) != 0) {
                    offset = Common::AlignUp(
                        offset, vertex_attributes.GetElementSizeInBytes(attribute_index));

                    u32 input_reg = regs.vs.GetRegisterForAttribute(attribute_index);
                    GLint size = vertex_attributes.GetNumElements(attribute_index);
                    GLenum type = MakeAttributeType(vertex_attributes.GetFormat(attribute_index));
                    GLsizei stride = loader.byte_count;
#ifdef __EMSCRIPTEN__
                    if (as_floats) {
                        const u8* end =
                            WriteAsFloats(vertex_attributes.GetFormat(attribute_index), array_ptr,
                                          data + offset, stride, size, vertex_num);
                        point_to(input_reg, {size, GL_FLOAT, 0, buffer_offset});
                        buffer_offset += end - array_ptr;
                        array_ptr += end - array_ptr;
                    } else {
                        point_to(input_reg, {size, type, stride,
                                             static_cast<GLintptr>(buffer_offset + offset)});
                    }
#else
                    glVertexAttribPointer(input_reg, size, type, GL_FALSE, stride,
                                          reinterpret_cast<GLvoid*>(buffer_offset + offset));
#endif
                    enable_attributes[input_reg] = true;

                    offset += vertex_attributes.GetStride(attribute_index);
                }
            } else {
                // Attribute ids 12, 13, 14 and 15 signify 4, 8, 12 and 16-byte paddings,
                // respectively
                offset = Common::AlignUp(offset, 4);
                offset += (attribute_index - 11) * 4;
            }
        }

        if (!as_floats) {
            std::memcpy(array_ptr, data, data_size);
            array_ptr += data_size;
            buffer_offset += data_size;
        }
    }

    for (std::size_t i = 0; i < enable_attributes.size(); ++i) {
        if (enable_attributes[i] != hw_vao_enabled_attributes[i]) {
            if (enable_attributes[i]) {
                glEnableVertexAttribArray(static_cast<GLuint>(i));
            } else {
                glDisableVertexAttribArray(static_cast<GLuint>(i));
            }
            hw_vao_enabled_attributes[i] = enable_attributes[i];
        }
    }
    SetDefaultAttributes();

    return buffer_offset - begin;
}

void RasterizerOpenGL::SetDefaultAttributes() {
    for (std::size_t i = 0; i < hw_vao_enabled_attributes.size(); ++i) {
        if (regs.pipeline.vertex_attributes.IsDefaultAttribute(i)) {
            const u32 reg = regs.vs.GetRegisterForAttribute(i);
            if (!hw_vao_enabled_attributes[reg]) {
                const auto& attr = pica.input_default_attributes[i];
                glVertexAttrib4f(reg, attr.x.ToFloat32(), attr.y.ToFloat32(), attr.z.ToFloat32(),
                                 attr.w.ToFloat32());
            }
        }
    }
}

bool RasterizerOpenGL::SetupVertexShader() {
    MICROPROFILE_SCOPE(OpenGL_VS);
    return curr_shader_manager->UseProgrammableVertexShader(regs, pica.vs_setup, accurate_mul);
}

bool RasterizerOpenGL::SetupGeometryShader() {
    MICROPROFILE_SCOPE(OpenGL_GS);

    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        LOG_ERROR(Render_OpenGL, "Accelerate draw doesn't support geometry shader");
        return false;
    }

    // Enable the quaternion fix-up geometry-shader only if we are actually doing per-fragment
    // lighting and care about proper quaternions. Otherwise just use standard vertex+fragment
    // shaders
    if (regs.lighting.disable) {
        curr_shader_manager->UseTrivialGeometryShader();
    } else {
        curr_shader_manager->UseFixedGeometryShader(regs);
    }

    return true;
}

bool RasterizerOpenGL::AccelerateDrawBatch(bool is_indexed) {
    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        if (regs.pipeline.gs_config.mode != Pica::PipelineRegs::GSMode::Point) {
            return false;
        }
        if (regs.pipeline.triangle_topology != Pica::PipelineRegs::TriangleTopology::Shader) {
            return false;
        }
    }

    if (!SetupVertexShader()) {
        return false;
    }

    if (!SetupGeometryShader()) {
        return false;
    }

    return Draw(true, is_indexed);
}

#ifdef __EMSCRIPTEN__
void RasterizerOpenGL::WorkVerticesOut(u32 num_vertices) {
    // Nothing is to be drawn yet. Over Direct3D a browser discards what is rasterized by taking the
    // fragment shader away, and what is left would still write its depth.
    const bool depth_test = std::exchange(state.depth.test_enabled, false);
    const bool stencil_test = std::exchange(state.stencil.test_enabled, false);
    curr_shader_manager->ApplyFirstStepTo(state);
    state.Apply();

    // The card does all this in order, so every draw can leave its vertices in the same place.
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, worked_out_vertices.handle);
    // As points, so that each vertex is worked out once and the indices still apply.
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_POINTS, 0, num_vertices);
    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);

    state.depth.test_enabled = depth_test;
    state.stencil.test_enabled = stencil_test;
    state.draw.vertex_array = worked_out_vao.handle;
    curr_shader_manager->ApplySecondStepTo(state);
    state.Apply();
}
#endif

bool RasterizerOpenGL::AccelerateDrawBatchInternal(bool is_indexed,
                                                   [[maybe_unused]] bool in_two_steps) {
    const GLenum primitive_mode = MakePrimitiveMode(regs.pipeline.triangle_topology);
#ifdef __EMSCRIPTEN__
    const bool holds_indices = is_indexed && HoldsIndices();
    const auto vertex_array_info =
        holds_indices ? VertexArrayBetween(held_indices.vertex_min, held_indices.vertex_max)
                      : AnalyzeVertexArray(is_indexed);
#else
    const auto vertex_array_info = AnalyzeVertexArray(is_indexed);
#endif

    if (vertex_array_info.Invalid()) {
        // Do not draw anything if the vertex array is invalid.
        return true;
    }

    if (vertex_array_info.vs_input_size > VERTEX_INPUT_LIMIT) {
        LOG_WARNING(Render_OpenGL, "Too large vertex input size {}",
                    vertex_array_info.vs_input_size);
        return false;
    }

    state.draw.vertex_buffer = vertex_buffer.GetHandle();
    state.Apply();

    u8* buffer_ptr;
    GLintptr buffer_offset;
#ifdef __EMSCRIPTEN__
    if (HoldsVertices(vertex_array_info)) {
        state.draw.vertex_array = hw_vao.handle;
        state.Apply();
        SetDefaultAttributes();
    } else
#endif
    {
        std::tie(buffer_ptr, buffer_offset, std::ignore) = vertex_buffer.Map(
            vertex_array_info.vs_input_size * (VERTEX_BUFFER_SIZE / VERTEX_INPUT_LIMIT), 4);
        vertex_buffer.Unmap(SetupVertexArray(buffer_ptr, buffer_offset,
                                             vertex_array_info.vs_input_index_min,
                                             vertex_array_info.vs_input_index_max));
#ifdef __EMSCRIPTEN__
        held_vertices = {
            .cmd_list = pica.RunningCmdList(),
            .attributes = regs.pipeline.vertex_attributes,
            .registers = {regs.vs.input_attribute_to_register_map_low,
                          regs.vs.input_attribute_to_register_map_high},
            .vertex_min = vertex_array_info.vs_input_index_min,
            .vertex_max = vertex_array_info.vs_input_index_max,
        };
#endif
    }

#ifdef __EMSCRIPTEN__
    if (in_two_steps) {
        const u32 num_vertices =
            vertex_array_info.vs_input_index_max - vertex_array_info.vs_input_index_min + 1;
        if (num_vertices > WORKED_OUT_VERTICES) {
            return false;
        }
        WorkVerticesOut(num_vertices);
    } else
#endif
    {
        curr_shader_manager->ApplyTo(state, accurate_mul);
        state.Apply();
    }

    if (is_indexed) {
        bool index_u16 = regs.pipeline.index_array.format != 0;
#ifdef __EMSCRIPTEN__
        // WebGL takes the largest number of an index's type for the start of another primitive, so
        // the indices are written as 16-bit numbers whatever the game's are (255 is a byte's), and
        // a draw that reaches the largest of those is left to the vertices worked out by the core.
        const u32 min_index = vertex_array_info.vs_input_index_min;
        const u32 last_index = vertex_array_info.vs_input_index_max - min_index;
        if (last_index >= 0xFFFF) {
            return false;
        }
        std::size_t index_buffer_size = regs.pipeline.num_vertices * sizeof(u16);
#else
        std::size_t index_buffer_size = regs.pipeline.num_vertices * (index_u16 ? 2 : 1);
#endif

        if (index_buffer_size > INDEX_BUFFER_SIZE) {
            LOG_WARNING(Render_OpenGL, "Too large index input size {}", index_buffer_size);
            return false;
        }

        const PAddr index_address = regs.pipeline.vertex_attributes.GetPhysicalBaseAddress() +
                                    regs.pipeline.index_array.offset;
        const u8* index_data = memory.GetPhysicalPointer(index_address);
#ifdef __EMSCRIPTEN__
        if (!holds_indices) {
            // OpenGL ES 3.0 draws without a base vertex: the indices themselves start from the
            // first vertex uploaded.
            std::tie(buffer_ptr, std::ignore, std::ignore) = index_buffer.Map(index_buffer_size, 4);
            const auto write_indices = [&](const auto* src) {
                auto* dst = reinterpret_cast<u16*>(buffer_ptr);
                for (u32 i = 0; i < regs.pipeline.num_vertices; i++) {
                    dst[i] = static_cast<u16>(src[i] - min_index);
                }
            };
            if (index_u16) {
                write_indices(reinterpret_cast<const u16*>(index_data));
            } else {
                write_indices(index_data);
            }
            index_buffer.Unmap(index_buffer_size);
            held_indices = {
                .cmd_list = pica.RunningCmdList(),
                .address = index_address,
                .format = index_u16,
                .count = regs.pipeline.num_vertices,
                .vertex_min = min_index,
                .vertex_max = vertex_array_info.vs_input_index_max,
            };
        }

        // Every upload starts the buffer again.
        glDrawRangeElements(primitive_mode, 0, last_index, regs.pipeline.num_vertices,
                            GL_UNSIGNED_SHORT, nullptr);
#else
        std::tie(buffer_ptr, buffer_offset, std::ignore) = index_buffer.Map(index_buffer_size, 4);
        std::memcpy(buffer_ptr, index_data, index_buffer_size);
        index_buffer.Unmap(index_buffer_size);

        glDrawRangeElementsBaseVertex(primitive_mode, vertex_array_info.vs_input_index_min,
                                      vertex_array_info.vs_input_index_max,
                                      regs.pipeline.num_vertices,
                                      index_u16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE,
                                      reinterpret_cast<const void*>(buffer_offset),
                                      -static_cast<GLint>(vertex_array_info.vs_input_index_min));
#endif
    } else {
        glDrawArrays(primitive_mode, 0, regs.pipeline.num_vertices);
    }
    return true;
}

#ifdef __EMSCRIPTEN__
bool RasterizerOpenGL::HoldsIndices() const {
    return held_indices.cmd_list != 0 && held_indices.cmd_list == pica.RunningCmdList() &&
           held_indices.address == regs.pipeline.vertex_attributes.GetPhysicalBaseAddress() +
                                       regs.pipeline.index_array.offset &&
           held_indices.format == (regs.pipeline.index_array.format != 0) &&
           held_indices.count == regs.pipeline.num_vertices;
}

bool RasterizerOpenGL::HoldsVertices(const VertexArrayInfo& info) const {
    return held_vertices.cmd_list != 0 && held_vertices.cmd_list == pica.RunningCmdList() &&
           held_vertices.vertex_min == info.vs_input_index_min &&
           held_vertices.vertex_max == info.vs_input_index_max &&
           held_vertices.registers[0] == regs.vs.input_attribute_to_register_map_low &&
           held_vertices.registers[1] == regs.vs.input_attribute_to_register_map_high &&
           std::memcmp(&held_vertices.attributes, &regs.pipeline.vertex_attributes,
                       sizeof(held_vertices.attributes)) == 0;
}
#endif

void RasterizerOpenGL::DrawTriangles() {
    if (vertex_batch.empty())
        return;
    Draw(false, false);
}

bool RasterizerOpenGL::Draw(bool accelerate, bool is_indexed) {
    MICROPROFILE_SCOPE(OpenGL_Drawing);
    const DebugScope scope(runtime, Common::Vec4f{}, "RasterizerOpenGL::Draw");

    SyncDrawState();

    const bool shadow_rendering = regs.framebuffer.IsShadowRendering();
    const bool has_stencil = regs.framebuffer.HasStencil();

    const bool write_color_fb = shadow_rendering || state.color_mask.red_enabled == GL_TRUE ||
                                state.color_mask.green_enabled == GL_TRUE ||
                                state.color_mask.blue_enabled == GL_TRUE ||
                                state.color_mask.alpha_enabled == GL_TRUE;

    const bool write_depth_fb =
        (state.depth.test_enabled && state.depth.write_mask == GL_TRUE) ||
        (has_stencil && state.stencil.test_enabled && state.stencil.write_mask != 0);

    const bool using_color_fb =
        regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress() != 0 && write_color_fb;
    const bool using_depth_fb =
        !shadow_rendering && regs.framebuffer.framebuffer.GetDepthBufferPhysicalAddress() != 0 &&
        (write_depth_fb || regs.framebuffer.output_merger.depth_test_enable != 0 ||
         (has_stencil && state.stencil.test_enabled));

    const auto fb_helper = res_cache.GetFramebufferSurfaces(using_color_fb, using_depth_fb);
    const Framebuffer* framebuffer = fb_helper.Framebuffer();
    if (!framebuffer->color_id && framebuffer->shadow_rendering) {
        return true;
    }
#ifdef __EMSCRIPTEN__
    // A shadow map is written as an image, which OpenGL ES 3.0 does not have. The programs that
    // read one take everything as lit.
    if (shadow_rendering) {
        return true;
    }
#endif

    const auto draw_rect = fb_helper.DrawRect();
    if (draw_rect.GetArea() == 0) {
        return true;
    }

    // Bind the framebuffer surfaces
    if (shadow_rendering) {
        state.image_shadow_buffer = framebuffer->Attachment(SurfaceType::Color);
    } else {
        state.image_shadow_buffer = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID).Handle();
    }
    state.draw.draw_framebuffer = framebuffer->Handle();

    // Update scissor uniforms
    const auto [scissor_x1, scissor_y2, scissor_x2, scissor_y1] = fb_helper.Scissor();
    if (fs_data.scissor_x1 != scissor_x1 || fs_data.scissor_x2 != scissor_x2 ||
        fs_data.scissor_y1 != scissor_y1 || fs_data.scissor_y2 != scissor_y2) {

        fs_data.scissor_x1 = scissor_x1;
        fs_data.scissor_x2 = scissor_x2;
        fs_data.scissor_y1 = scissor_y1;
        fs_data.scissor_y2 = scissor_y2;
        fs_data_dirty = true;
    }

    // Sync and bind the texture surfaces
    SyncTextureUnits(framebuffer);
    state.Apply();

    // Sync and bind the shader
    curr_shader_manager->UseFragmentShader(regs, user_config);
    if (!accelerate) {
        curr_shader_manager->UseTrivialVertexShader();
        curr_shader_manager->UseTrivialGeometryShader();
    }

#ifdef __EMSCRIPTEN__
    // While the browser compiles the program of a draw, the draw is done in two steps, whose
    // programs are ready much sooner. Until they are, it is left out, as the Vulkan renderer does
    // when it compiles shaders asynchronously. One whose program the browser refused is drawn with
    // its vertices worked out by the core.
    using ProgramState = ShaderProgramManager::ProgramState;
    bool in_two_steps = false;
    if (!accelerate) {
        if (curr_shader_manager->PrepareProgram(true) != ProgramState::Ready) {
            vertex_batch.clear();
            return true;
        }
    } else if (const auto program_state = curr_shader_manager->PrepareProgram(false);
               program_state != ProgramState::Ready) {
        if (program_state == ProgramState::Refused) {
            return false;
        }
        in_two_steps = curr_shader_manager->PrepareTwoSteps() == ProgramState::Ready;
        if (!in_two_steps) {
            return true;
        }
    }
#else
    constexpr bool in_two_steps = false;
#endif

    // Sync the LUTs within the texture buffer
    SyncAndUploadLUTs();
    SyncAndUploadLUTsLF();

    // Sync the uniform data
    UploadUniforms(accelerate);

    // Draw the vertex batch once for every wrap of the viewport
    bool succeeded = true;
    for (const auto& [viewport, rect] : fb_helper.Placements()) {
        state.viewport.x = static_cast<GLint>(viewport.x);
        state.viewport.y = static_cast<GLint>(viewport.y);
        state.viewport.width = static_cast<GLsizei>(viewport.width);
        state.viewport.height = static_cast<GLsizei>(viewport.height);

        // Viewport can have negative offsets or larger dimensions than our framebuffer sub-rect.
        // Enable scissor test to prevent drawing outside of the framebuffer region
        state.scissor.enabled = true;
        state.scissor.x = rect.left;
        state.scissor.y = rect.bottom;
        state.scissor.width = rect.GetWidth();
        state.scissor.height = rect.GetHeight();

        if (accelerate) {
            succeeded = AccelerateDrawBatchInternal(is_indexed, in_two_steps);
            if (!succeeded) {
                break;
            }
            continue;
        }

        state.draw.vertex_array = sw_vao.handle;
        state.draw.vertex_buffer = vertex_buffer.GetHandle();
        curr_shader_manager->ApplyTo(state, accurate_mul);
        state.Apply();

#ifdef __EMSCRIPTEN__
        held_vertices.cmd_list = 0; // written over below
#endif
        std::size_t max_vertices = 3 * (VERTEX_BUFFER_SIZE / (3 * sizeof(HardwareVertex)));
        for (std::size_t base_vertex = 0; base_vertex < vertex_batch.size();
             base_vertex += max_vertices) {
            const std::size_t vertices = std::min(max_vertices, vertex_batch.size() - base_vertex);
            const std::size_t vertex_size = vertices * sizeof(HardwareVertex);

            const auto [vbo, offset, _] = vertex_buffer.Map(vertex_size, sizeof(HardwareVertex));
            std::memcpy(vbo, vertex_batch.data() + base_vertex, vertex_size);
            vertex_buffer.Unmap(vertex_size);

            glDrawArrays(GL_TRIANGLES, static_cast<GLint>(offset / sizeof(HardwareVertex)),
                         static_cast<GLsizei>(vertices));
        }
    }

    // Resolve after drawing, slow initial approach to ensure the MSAA and non-MSAA buffers are
    // always in sync
    if (framebuffer->color_id != VideoCore::SurfaceId{}) {
        Surface& color_surface = res_cache.GetSurface(framebuffer->color_id);
        if (color_surface.GetSampleCount() > 1) {
            runtime.ResolveTexture(color_surface, framebuffer->color_level);
        }
    }

    if (framebuffer->depth_id != VideoCore::SurfaceId{}) {
        Surface& depth_surface = res_cache.GetSurface(framebuffer->depth_id);
        if (depth_surface.GetSampleCount() > 1) {
            runtime.ResolveTexture(depth_surface, framebuffer->depth_level);
        }
    }

    vertex_batch.clear();

#ifndef __EMSCRIPTEN__
    if (shadow_rendering) {
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                        GL_TEXTURE_UPDATE_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
    }
#endif

    return succeeded;
}

void RasterizerOpenGL::SyncTextureUnits(const Framebuffer* framebuffer) {
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;

    // Reset transient draw state
    state.color_buffer.texture_2d = 0;
    user_config = {};

    const auto pica_textures = regs.texturing.GetTextures();
    for (u32 texture_index = 0; texture_index < pica_textures.size(); ++texture_index) {
        const auto& texture = pica_textures[texture_index];

        // If the texture unit is disabled unbind the corresponding gl unit
        if (!texture.enabled) {
            switch (texture.config.type.Value()) {
            case TextureType::TextureCube:
            case TextureType::ShadowCube: {
                state.texture_units[texture_index].texture_2d =
                    res_cache.GetSurface(VideoCore::NULL_SURFACE_CUBE_ID).Handle();
                state.texture_units[texture_index].target = GL_TEXTURE_CUBE_MAP;
                break;
            }
            default: {
                state.texture_units[texture_index].texture_2d =
                    res_cache.GetSurface(VideoCore::NULL_SURFACE_ID).Handle();
                state.texture_units[texture_index].target = GL_TEXTURE_2D;
                break;
            }
            }
            continue;
        }

        // Handle special tex0 configurations
        if (texture_index == 0) {
            switch (texture.config.type.Value()) {
            case TextureType::Shadow2D: {
                Surface& surface = res_cache.GetTextureSurface(texture);
                surface.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
                state.image_shadow_texture_px = surface.Handle();
                continue;
            }
            case TextureType::ShadowCube: {
                BindShadowCube(texture);
                continue;
            }
            case TextureType::TextureCube: {
                BindTextureCube(texture);
                continue;
            }
            default:
                UnbindSpecial();
            }
        }

        // Sync texture unit sampler
        Sampler& sampler = res_cache.GetSampler(texture.config);
        state.texture_units[texture_index].sampler = sampler.Handle();

        // Bind the texture provided by the rasterizer cache
        Surface& surface = res_cache.GetTextureSurface(texture);
        if (!IsFeedbackLoop(texture_index, framebuffer, surface)) {
            BindMaterial(texture_index, surface);
            state.texture_units[texture_index].texture_2d = surface.Handle();
            state.texture_units[texture_index].target = GL_TEXTURE_2D;
        }
    }

    if (emulate_minmax_blend && !driver.HasShaderFramebufferFetch()) {
        state.color_buffer.texture_2d = framebuffer->Attachment(SurfaceType::Color);
    }
}

void RasterizerOpenGL::BindShadowCube(const Pica::TexturingRegs::FullTextureConfig& texture) {
    using CubeFace = Pica::TexturingRegs::CubeFace;
    auto info = Pica::Texture::TextureInfo::FromPicaRegister(texture.config, texture.format);
    constexpr std::array faces = {
        CubeFace::PositiveX, CubeFace::NegativeX, CubeFace::PositiveY,
        CubeFace::NegativeY, CubeFace::PositiveZ, CubeFace::NegativeZ,
    };

    for (CubeFace face : faces) {
        const u32 binding = static_cast<u32>(face);
        info.physical_address = regs.texturing.GetCubePhysicalAddress(face);

        VideoCore::SurfaceId surface_id = res_cache.GetTextureSurface(info);
        Surface& surface = res_cache.GetSurface(surface_id);
        surface.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
        state.image_shadow_texture[binding] = surface.Handle();
    }
}

void RasterizerOpenGL::BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture) {
    using CubeFace = Pica::TexturingRegs::CubeFace;
    const VideoCore::TextureCubeConfig config = {
        .px = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveX),
        .nx = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeX),
        .py = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveY),
        .ny = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeY),
        .pz = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveZ),
        .nz = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeZ),
        .width = texture.config.width,
        .levels = texture.config.lod.max_level + 1,
        .format = texture.format,
    };

    Surface& surface = res_cache.GetTextureCube(config);
    Sampler& sampler = res_cache.GetSampler(texture.config);
    state.texture_units[0].target = GL_TEXTURE_CUBE_MAP;
    state.texture_units[0].texture_2d = surface.Handle();
    state.texture_units[0].sampler = sampler.Handle();
}

void RasterizerOpenGL::BindMaterial(u32 texture_index, Surface& surface) {
    if (!surface.IsCustom()) {
        return;
    }

    const GLuint sampler = state.texture_units[texture_index].sampler;
    if (surface.HasNormalMap()) {
        if (regs.lighting.disable) {
            LOG_WARNING(Render_OpenGL, "Custom normal map used but scene has no light enabled");
        }
        glActiveTexture(TextureUnits::TextureNormalMap.Enum());
        glBindTexture(GL_TEXTURE_2D, surface.Handle(2));
        glBindSampler(TextureUnits::TextureNormalMap.id, sampler);
        user_config.use_custom_normal.Assign(1);
    }
}

bool RasterizerOpenGL::IsFeedbackLoop(u32 texture_index, const Framebuffer* framebuffer,
                                      Surface& surface) {
    const GLuint color_attachment = framebuffer->Attachment(SurfaceType::Color);
    const bool is_feedback_loop = color_attachment == surface.Handle();
    if (!is_feedback_loop) {
        return false;
    }

    state.texture_units[texture_index].texture_2d = surface.CopyHandle();
    return true;
}

void RasterizerOpenGL::UnbindSpecial() {
    state.texture_units[0].texture_2d = 0;
    state.texture_units[0].target = GL_TEXTURE_2D;
    state.image_shadow_texture_px = 0;
    state.image_shadow_texture_nx = 0;
    state.image_shadow_texture_py = 0;
    state.image_shadow_texture_ny = 0;
    state.image_shadow_texture_pz = 0;
    state.image_shadow_texture_nz = 0;
}

void RasterizerOpenGL::FlushAll() {
    res_cache.FlushAll();
}

void RasterizerOpenGL::FlushRegion(PAddr addr, u32 size) {
    res_cache.FlushRegion(addr, size);
}

void RasterizerOpenGL::InvalidateRegion(PAddr addr, u32 size) {
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerOpenGL::FlushAndInvalidateRegion(PAddr addr, u32 size) {
    res_cache.FlushRegion(addr, size);
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerOpenGL::ClearAll(bool flush) {
    res_cache.ClearAll(flush);
}

#ifdef ENABLE_SURFACE_VIEWER
void RasterizerOpenGL::SetSurfaceDebugTracking(bool enabled) {
    res_cache.SetDebugTracking(enabled);
}

std::optional<VideoCore::SurfaceCacheDebugInfo> RasterizerOpenGL::GetSurfaceDebugInfo() {
    return res_cache.GetDebugInfo();
}

VideoCore::SurfaceDebugImage RasterizerOpenGL::ReadSurfaceForDebug(
    u32 index, const VideoCore::SurfaceParams& params, u32 level, bool upscaled) {
    return res_cache.ReadSurfaceForDebug(index, params, level, upscaled);
}

VideoCore::SurfaceDebugResult RasterizerOpenGL::ImportSurfaceForDebug(
    u32 index, const VideoCore::SurfaceParams& params, const std::string& path, bool upscaled) {
    return res_cache.ImportSurfaceForDebug(index, params, path, upscaled);
}

VideoCore::SurfaceDebugResult RasterizerOpenGL::RevertSurfaceImportForDebug(
    u32 index, const VideoCore::SurfaceParams& params) {
    return res_cache.RevertSurfaceImportForDebug(index, params);
}

VideoCore::SurfaceDebugResult RasterizerOpenGL::SaveSurfaceToPackForDebug(
    u32 index, const VideoCore::SurfaceParams& params, u32 level) {
    return res_cache.SaveSurfaceToPackForDebug(index, params, level);
}
#endif

bool RasterizerOpenGL::AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) {
    return res_cache.AccelerateDisplayTransfer(config);
}

bool RasterizerOpenGL::AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) {
    return res_cache.AccelerateTextureCopy(config);
}

bool RasterizerOpenGL::AccelerateFill(const Pica::MemoryFillConfig& config) {
    return res_cache.AccelerateFill(config);
}

bool RasterizerOpenGL::AccelerateDisplay(const Pica::FramebufferConfig& config,
                                         PAddr framebuffer_addr, u32 pixel_stride,
                                         ScreenInfo& screen_info) {
    if (framebuffer_addr == 0) {
        return false;
    }
    MICROPROFILE_SCOPE(OpenGL_Display);

    VideoCore::SurfaceParams src_params;
    src_params.addr = framebuffer_addr;
    src_params.width = std::min(config.width.Value(), pixel_stride);
    src_params.height = config.height;
    src_params.stride = pixel_stride;
    src_params.is_tiled = false;
    src_params.pixel_format = VideoCore::PixelFormatFromGPUPixelFormat(config.color_format);
    src_params.UpdateParams();

    const auto [src_surface_id, src_rect] =
        res_cache.GetSurfaceSubRect(src_params, VideoCore::ScaleMatch::Ignore, true);
    if (!src_surface_id) {
        return false;
    }
    res_cache.MarkDebugUsage(src_surface_id, VideoCore::SurfaceUsageBits::Display);

    const DebugScope scope{runtime,
                           Common::Vec4f{0.f, 1.f, 1.f, 1.f},
                           "RasterizerOpenGL::AccelerateDisplay ({}x{} {} at {:#X})",
                           src_params.width,
                           src_params.height,
                           VideoCore::PixelFormatAsString(src_params.pixel_format),
                           src_params.addr};

    const Surface& src_surface = res_cache.GetSurface(src_surface_id);
    const u32 scaled_width = src_surface.GetScaledWidth();
    const u32 scaled_height = src_surface.GetScaledHeight();

    screen_info.display_texcoords = Common::Rectangle<float>(
        (float)src_rect.bottom / (float)scaled_height, (float)src_rect.left / (float)scaled_width,
        (float)src_rect.top / (float)scaled_height, (float)src_rect.right / (float)scaled_width);

    screen_info.display_texture = src_surface.Handle();

    return true;
}

void RasterizerOpenGL::SyncAndUploadLUTsLF() {
    constexpr std::size_t max_size =
        sizeof(Common::Vec2f) * 256 * Pica::LightingRegs::NumLightingSampler +
        sizeof(Common::Vec2f) * 128; // fog

    if (!pica.lighting.lut_dirty && !pica.fog.lut_dirty) {
        return;
    }

    std::size_t bytes_used = 0;
#ifdef __EMSCRIPTEN__
    constexpr std::size_t row_bytes = LUT_TEXTURE_WIDTH * sizeof(Common::Vec2f);
    const auto [buffer, offset, invalidate] = texture_lf_buffer.Map(max_size, row_bytes);
#else
    glBindBuffer(GL_TEXTURE_BUFFER, texture_lf_buffer.GetHandle());
    const auto [buffer, offset, invalidate] =
        texture_lf_buffer.Map(max_size, sizeof(Common::Vec4f));
#endif

    if (invalidate) {
        pica.lighting.lut_dirty = pica.lighting.LutAllDirty;
        pica.fog.lut_dirty = true;
    }

    // Sync the lighting luts
    while (pica.lighting.lut_dirty) {
        const u32 index = std::countr_zero(pica.lighting.lut_dirty);
        pica.lighting.lut_dirty &= ~(1 << index);

        Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        const auto& source_lut = pica.lighting.luts[index];
        for (u32 i = 0; i < source_lut.size(); i++) {
            new_data[i] = {source_lut[i].ToFloat(), source_lut[i].DiffToFloat()};
        }
        fs_data.lighting_lut_offset[index / 4][index % 4] =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += source_lut.size() * sizeof(Common::Vec2f);
    }

    // Sync the fog lut
    if (pica.fog.lut_dirty) {
        Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.fog.lut.size(); i++) {
            new_data[i] = {pica.fog.lut[i].ToFloat(), pica.fog.lut[i].DiffToFloat()};
        }
        fs_data.fog_lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += pica.fog.lut.size() * sizeof(Common::Vec2f);
        pica.fog.lut_dirty = false;
    }

#ifdef __EMSCRIPTEN__
    if (bytes_used > 0) {
        const GLint y = static_cast<GLint>(offset / row_bytes);
        const GLsizei rows = static_cast<GLsizei>((bytes_used + row_bytes - 1) / row_bytes);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glActiveTexture(TextureUnits::TextureBufferLUT_LF.Enum());
        glBindTexture(GL_TEXTURE_2D, texture_buffer_lut_lf.handle);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, y, LUT_TEXTURE_WIDTH, rows, GL_RG, GL_FLOAT, buffer);
    }
#endif
    texture_lf_buffer.Unmap(bytes_used);
}

void RasterizerOpenGL::SyncAndUploadLUTs() {
    constexpr std::size_t max_size =
        sizeof(Common::Vec2f) * 128 * 3 + // proctex: noise + color + alpha
        sizeof(Common::Vec4f) * 256 +     // proctex
        sizeof(Common::Vec4f) * 256;      // proctex diff

    if (!pica.proctex.table_dirty) {
        return;
    }

    std::size_t bytes_used = 0;
#ifdef __EMSCRIPTEN__
    constexpr std::size_t row_bytes = LUT_TEXTURE_WIDTH * sizeof(Common::Vec4f);
    const auto [buffer, offset, invalidate] = texture_buffer.Map(max_size, row_bytes);
#else
    glBindBuffer(GL_TEXTURE_BUFFER, texture_buffer.GetHandle());
    const auto [buffer, offset, invalidate] = texture_buffer.Map(max_size, sizeof(Common::Vec4f));
#endif

    if (invalidate) {
        pica.proctex.table_dirty = pica.proctex.TableAllDirty;
    }

    // helper function for SyncProcTexNoiseLUT/ColorMap/AlphaMap
    const auto sync_proc_tex_value_lut = [&](const auto& lut, GLint& lut_offset) {
        Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        for (u32 i = 0; i < lut.size(); i++) {
            new_data[i] = {lut[i].ToFloat(), lut[i].DiffToFloat()};
        }
        lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += lut.size() * sizeof(Common::Vec2f);
    };

    // Sync the proctex noise lut
    if (pica.proctex.noise_lut_dirty) {
        sync_proc_tex_value_lut(pica.proctex.noise_table, fs_data.proctex_noise_lut_offset);
    }

    // Sync the proctex color map
    if (pica.proctex.color_map_dirty) {
        sync_proc_tex_value_lut(pica.proctex.color_map_table, fs_data.proctex_color_map_offset);
    }

    // Sync the proctex alpha map
    if (pica.proctex.alpha_map_dirty) {
        sync_proc_tex_value_lut(pica.proctex.alpha_map_table, fs_data.proctex_alpha_map_offset);
    }

    // Sync the proctex lut
    if (pica.proctex.color_lut_dirty) {
        Common::Vec4f* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.proctex.color_table.size(); i++) {
            new_data[i] = pica.proctex.color_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        fs_data_dirty = true;
        bytes_used += pica.proctex.color_table.size() * sizeof(Common::Vec4f);
    }

    // Sync the proctex difference lut
    if (pica.proctex.color_diff_lut_dirty) {
        Common::Vec4f* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.proctex.color_diff_table.size(); i++) {
            new_data[i] = pica.proctex.color_diff_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_diff_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        fs_data_dirty = true;
        bytes_used += pica.proctex.color_diff_table.size() * sizeof(Common::Vec4f);
    }

    pica.proctex.table_dirty = 0;

#ifdef __EMSCRIPTEN__
    if (bytes_used > 0) {
        // The same bytes in both textures: a row of RGBA32F is two rows of RG32F.
        const GLint y_rgba = static_cast<GLint>(offset / row_bytes);
        const GLint y_rg = y_rgba * 2;
        const GLsizei rows_rgba = static_cast<GLsizei>((bytes_used + row_bytes - 1) / row_bytes);
        const GLsizei rows_rg = rows_rgba * 2;
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glActiveTexture(TextureUnits::TextureBufferLUT_RG.Enum());
        glBindTexture(GL_TEXTURE_2D, texture_buffer_lut_rg.handle);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, y_rg, LUT_TEXTURE_WIDTH, rows_rg, GL_RG, GL_FLOAT,
                        buffer);
        glActiveTexture(TextureUnits::TextureBufferLUT_RGBA.Enum());
        glBindTexture(GL_TEXTURE_2D, texture_buffer_lut_rgba.handle);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, y_rgba, LUT_TEXTURE_WIDTH, rows_rgba, GL_RGBA,
                        GL_FLOAT, buffer);
    }
#endif
    texture_buffer.Unmap(bytes_used);
}

void RasterizerOpenGL::UploadUniforms(bool accelerate_draw) {
    // glBindBufferRange also changes the generic buffer binding point, so we sync the state
    // first.
    state.draw.uniform_buffer = uniform_buffer.GetHandle();
    state.Apply();

    const bool sync_vs_pica = accelerate_draw && pica.vs_setup.uniforms_dirty;
    if (!sync_vs_pica && !vs_data_dirty && !fs_data_dirty) {
        return;
    }

    std::size_t uniform_size =
        uniform_size_aligned_vs_pica + uniform_size_aligned_vs + uniform_size_aligned_fs;
    std::size_t used_bytes = 0;

    const auto [uniforms, offset, invalidate] =
        uniform_buffer.Map(uniform_size, uniform_buffer_alignment);

    const auto bind_block = [&](GLuint binding, std::size_t size) {
#ifdef __EMSCRIPTEN__
        // Every upload has all the blocks, at the same places of the buffer.
        if (has_bound_uniforms) {
            return;
        }
#endif
        glBindBufferRange(GL_UNIFORM_BUFFER, binding, uniform_buffer.GetHandle(),
                          offset + used_bytes, size);
    };

    if (vs_data_dirty || invalidate) {
        std::memcpy(uniforms + used_bytes, &vs_data, sizeof(vs_data));
        bind_block(UniformBindings::VSData, sizeof(vs_data));
        vs_data_dirty = false;
        used_bytes += uniform_size_aligned_vs;
    }

    if (fs_data_dirty || invalidate) {
        std::memcpy(uniforms + used_bytes, &fs_data, sizeof(fs_data));
        bind_block(UniformBindings::FSData, sizeof(fs_data));
        fs_data_dirty = false;
        used_bytes += uniform_size_aligned_fs;
    }

    if (sync_vs_pica || invalidate) {
        VSPicaUniformData vs_uniforms;
        vs_uniforms.SetFromRegs(pica.vs_setup);
        std::memcpy(uniforms + used_bytes, &vs_uniforms, sizeof(vs_uniforms));
        bind_block(UniformBindings::VSPicaData, sizeof(vs_uniforms));
        pica.vs_setup.uniforms_dirty = false;
        used_bytes += uniform_size_aligned_vs_pica;
    }

    uniform_buffer.Unmap(used_bytes);
#ifdef __EMSCRIPTEN__
    has_bound_uniforms = true;
#endif
}

} // namespace OpenGL
