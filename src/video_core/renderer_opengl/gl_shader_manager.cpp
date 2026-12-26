// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <chrono>
#include <mutex>
#include <set>
#include <span>
#include <thread>
#include <unordered_map>
#include <variant>
#include "common/hash.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/frontend/emu_window.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/renderer_opengl/gl_driver.h"
#include "video_core/renderer_opengl/gl_resource_manager.h"
#include "video_core/renderer_opengl/gl_shader_disk_cache.h"
#include "video_core/renderer_opengl/gl_shader_manager.h"
#include "video_core/renderer_opengl/gl_shader_util.h"
#include "video_core/renderer_opengl/gl_state.h"
#include "video_core/shader/generator/glsl_fs_shader_gen.h"
#include "video_core/shader/generator/glsl_shader_gen.h"
#include "video_core/shader/generator/profile.h"

using namespace Pica::Shader::Generator;
using Pica::Shader::FSConfig;

namespace OpenGL {

static u64 GetUniqueIdentifier(const Pica::RegsInternal& regs, const ProgramCode& code) {
    std::size_t hash = 0;
    u64 regs_uid =
        Common::ComputeHash64(regs.reg_array.data(), Pica::RegsInternal::NUM_REGS * sizeof(u32));
    hash = Common::HashCombine(hash, regs_uid);

    if (code.size() > 0) {
        u64 code_uid = Common::ComputeHash64(code.data(), code.size() * sizeof(u32));
        hash = Common::HashCombine(hash, code_uid);
    }

    return hash;
}

static OGLProgram GeneratePrecompiledProgram(const ShaderDiskCacheDump& dump,
                                             const std::set<GLenum>& supported_formats,
                                             bool separable) {

    if (supported_formats.find(dump.binary_format) == supported_formats.end()) {
        LOG_INFO(Render_OpenGL, "Precompiled cache entry with unsupported format - removing");
        return {};
    }

    auto shader = OGLProgram();
    shader.handle = glCreateProgram();
    if (separable) {
        glProgramParameteri(shader.handle, GL_PROGRAM_SEPARABLE, GL_TRUE);
    }
    glProgramBinary(shader.handle, dump.binary_format, dump.binary.data(),
                    static_cast<GLsizei>(dump.binary.size()));

    GLint link_status{};
    glGetProgramiv(shader.handle, GL_LINK_STATUS, &link_status);
    if (link_status == GL_FALSE) {
        LOG_INFO(Render_OpenGL, "Precompiled cache rejected by the driver - removing");
        return {};
    }

    return shader;
}

static std::set<GLenum> GetSupportedFormats() {
    std::set<GLenum> supported_formats;

    GLint num_formats{};
    glGetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &num_formats);

    std::vector<GLint> formats(num_formats);
    glGetIntegerv(GL_PROGRAM_BINARY_FORMATS, formats.data());

    for (const GLint format : formats)
        supported_formats.insert(static_cast<GLenum>(format));
    return supported_formats;
}

static std::tuple<PicaVSConfig, Pica::ShaderSetup> BuildVSConfigFromRaw(
    const ShaderDiskCacheRaw& raw, const Driver& driver, bool accurate_mul) {
    Pica::ProgramCode program_code{};
    Pica::SwizzleData swizzle_data{};
    std::copy_n(raw.GetProgramCode().begin(), Pica::MAX_PROGRAM_CODE_LENGTH, program_code.begin());
    std::copy_n(raw.GetProgramCode().begin() + Pica::MAX_PROGRAM_CODE_LENGTH,
                Pica::MAX_SWIZZLE_DATA_LENGTH, swizzle_data.begin());
    Pica::ShaderSetup setup;
    setup.UpdateProgramCode(program_code);
    setup.UpdateSwizzleData(swizzle_data);

    return {PicaVSConfig{raw.GetRawShaderConfig(), setup}, setup};
}

/**
 * An object representing a shader program staging. It can be either a shader object or a program
 * object, depending on whether separable program is used.
 */
class OGLShaderStage {
public:
    explicit OGLShaderStage(bool separable) {
        if (separable) {
            shader_or_program = OGLProgram();
        } else {
            shader_or_program = OGLShader();
        }
    }

    void Create(const char* source, GLenum type) {
        if (shader_or_program.index() == 0) {
            std::get<OGLShader>(shader_or_program).Create(source, type);
        } else {
            OGLShader shader;
            shader.Create(source, type);
            OGLProgram& program = std::get<OGLProgram>(shader_or_program);
            program.Create(true, std::array{shader.handle});
        }
    }

    GLuint GetHandle() const {
        if (shader_or_program.index() == 0) {
            return std::get<OGLShader>(shader_or_program).handle;
        } else {
            return std::get<OGLProgram>(shader_or_program).handle;
        }
    }

    void Inject(OGLProgram&& program) {
        shader_or_program = std::move(program);
    }

private:
    std::variant<OGLShader, OGLProgram> shader_or_program;
};

class TrivialVertexShader {
public:
    explicit TrivialVertexShader(const Driver& driver, bool separable) : program(separable) {
        const auto code =
            GLSL::GenerateTrivialVertexShader(driver.HasClipCullDistance(), separable);
        program.Create(code.c_str(), GL_VERTEX_SHADER);
    }
    GLuint Get() const {
        return program.GetHandle();
    }

private:
    OGLShaderStage program;
};

template <typename KeyConfigType, auto CodeGenerator, GLenum ShaderType>
class ShaderCache {
public:
    explicit ShaderCache(bool separable_) : separable{separable_} {}
    ~ShaderCache() = default;

    template <typename... Args>
    std::tuple<u64, GLuint, std::optional<std::string>> Get(const KeyConfigType& config,
                                                            Args&&... args) {
        auto [iter, new_shader] = shaders.emplace(config.Hash(), OGLShaderStage{separable});
        OGLShaderStage& cached_shader = iter->second;
        std::optional<std::string> result{};
        if (new_shader) {
            result = CodeGenerator(config, args...);
            cached_shader.Create(result->c_str(), ShaderType);
        }
        return {iter->first, cached_shader.GetHandle(), std::move(result)};
    }

    void Inject(const KeyConfigType& key, OGLProgram&& program) {
        OGLShaderStage stage{separable};
        stage.Inject(std::move(program));
        shaders.emplace(key.Hash(), std::move(stage));
    }

    void Inject(const KeyConfigType& key, OGLShaderStage&& stage) {
        shaders.emplace(key.Hash(), std::move(stage));
    }

private:
    bool separable;
    std::unordered_map<u64, OGLShaderStage> shaders;
};

// This is a cache designed for shaders translated from PICA shaders. The first cache matches the
// config structure like a normal cache does. On cache miss, the second cache matches the generated
// GLSL code. The configuration is like this because there might be leftover code in the PICA shader
// program buffer from the previous shader, which is hashed into the config, resulting several
// different config values from the same shader program.
template <typename KeyConfigType, typename ExtraConfigType,
          std::string (*CodeGenerator)(const Pica::ShaderSetup&, const KeyConfigType&,
                                       const ExtraConfigType&),
          GLenum ShaderType>
class ShaderDoubleCache {
public:
    explicit ShaderDoubleCache(bool _separable) : separable{_separable} {}
    std::tuple<u64, GLuint, std::optional<std::string>> Get(const KeyConfigType& key,
                                                            const ExtraConfigType& extra,
                                                            const Pica::ShaderSetup& setup) {
        std::optional<std::string> result{};
        const size_t key_hash = key.Hash();
        auto map_it = shader_map.find(key_hash);
        if (map_it == shader_map.end()) {
            auto program = Common::HashableString(CodeGenerator(setup, key, extra));
            if (program.empty()) {
                shader_map[key_hash] = nullptr;
                return {0, 0, std::nullopt};
            }

            auto [iter, new_shader] =
                shader_cache.emplace(program.Hash(), OGLShaderStage{separable});
            OGLShaderStage& cached_shader = iter->second;
            if (new_shader) {
                result = std::move(program);
                cached_shader.Create((*result).c_str(), ShaderType);
            }
            shader_map[key_hash] = &cached_shader;
            return {key_hash, cached_shader.GetHandle(), std::move(result)};
        }

        if (map_it->second == nullptr) {
            return {0, 0, std::nullopt};
        }

        return {key_hash, map_it->second->GetHandle(), std::nullopt};
    }

    void Inject(const KeyConfigType& key, std::string decomp, OGLProgram&& program) {
        OGLShaderStage stage{separable};
        stage.Inject(std::move(program));
        auto decomp_hash = Common::HashableString(std::move(decomp));
        const auto iter = shader_cache.emplace(decomp_hash.Hash(), std::move(stage)).first;
        OGLShaderStage& cached_shader = iter->second;
        shader_map.insert_or_assign(key.Hash(), &cached_shader);
    }

    void Inject(const KeyConfigType& key, std::string decomp, OGLShaderStage&& stage) {
        auto decomp_hash = Common::HashableString(std::move(decomp));
        const auto iter = shader_cache.emplace(decomp_hash.Hash(), std::move(stage)).first;
        OGLShaderStage& cached_shader = iter->second;
        shader_map.insert_or_assign(key.Hash(), &cached_shader);
    }

private:
    bool separable;
    std::unordered_map<u64, OGLShaderStage*> shader_map;
    std::unordered_map<u64, OGLShaderStage> shader_cache;
};

using ProgrammableVertexShaders =
    ShaderDoubleCache<PicaVSConfig, ExtraVSConfig, &GLSL::GenerateVertexShader, GL_VERTEX_SHADER>;

using FixedGeometryShaders =
    ShaderCache<PicaFixedGSConfig, &GLSL::GenerateFixedGeometryShader, GL_GEOMETRY_SHADER>;

using FragmentShaders = ShaderCache<FSConfig, &GLSL::GenerateFragmentShader, GL_FRAGMENT_SHADER>;

class ShaderProgramManager::Impl {
public:
    explicit Impl(const Driver& driver, u64 title_id, bool separable, bool color_truncation)
        : separable(separable), accurate_color_truncation(color_truncation),
          programmable_vertex_shaders(separable), trivial_vertex_shader(driver, separable),
          fixed_geometry_shaders(separable), fragment_shaders(separable),
          disk_cache(title_id, separable) {
        if (separable) {
            pipeline.Create();
        }
#ifdef __EMSCRIPTEN__
        no_fragments.Create("void main() {}\n", GL_FRAGMENT_SHADER);
#endif
        profile = Pica::Shader::Profile{
            .has_separable_shaders = separable,
            .has_clip_planes = driver.HasClipCullDistance(),
            .has_geometry_shader = driver.HasGeometryShader(),
#ifdef __EMSCRIPTEN__
            .has_custom_border_color = false,
#else
            .has_custom_border_color = true,
#endif
            .has_fragment_shader_interlock = driver.HasArbFragmentShaderInterlock(),
            // TODO: This extension requires GLSL 450 / OpenGL 4.5 context.
            .has_fragment_shader_barycentric = false,
            // TODO: GL_AMD_gpu_shader_half_float requires GLSL 450 / OpenGL 4.0 context.
            // TODO: GL_NV_gpu_shader5 requires GLSL 150 / OpenGL 3.2 context.
            // Only OpenGL ES has vendor-agnostic half-float support with `mediump` precision
            // specifiers.
            .has_float16 =
                driver.IsOpenGLES() && Settings::values.shaders_fast_precision.GetValue(),
            .has_blend_minmax_factor = driver.HasBlendMinMaxFactor(),
            .has_minus_one_to_one_range = true,
            .has_logic_op = !driver.IsOpenGLES(),
            .has_gl_ext_framebuffer_fetch = driver.HasExtFramebufferFetch(),
            .has_gl_arm_framebuffer_fetch = driver.HasArmShaderFramebufferFetch(),
            .has_gl_nv_fragment_shader_interlock = driver.HasNvFragmentShaderInterlock(),
            .has_gl_intel_fragment_shader_ordering = driver.HasIntelFragmentShaderOrdering(),
            // TODO: This extension requires GLSL 450 / OpenGL 4.5 context.
            .has_gl_nv_fragment_shader_barycentric = false,
            .is_vulkan = false,
        };
    }

    struct ShaderTuple {
        std::size_t vs_hash = 0;
        std::size_t gs_hash = 0;
        std::size_t fs_hash = 0;

        GLuint vs = 0;
        GLuint gs = 0;
        GLuint fs = 0;

        bool operator==(const ShaderTuple& rhs) const {
            return std::tie(vs, gs, fs) == std::tie(rhs.vs, rhs.gs, rhs.fs);
        }

        bool operator!=(const ShaderTuple& rhs) const {
            return std::tie(vs, gs, fs) != std::tie(rhs.vs, rhs.gs, rhs.fs);
        }

        std::size_t GetConfigHash() const {
            return Common::ComputeHash64(this, sizeof(std::size_t) * 3);
        }
    };

    static_assert(offsetof(ShaderTuple, vs_hash) == 0, "ShaderTuple layout changed!");
    static_assert(offsetof(ShaderTuple, fs_hash) == sizeof(std::size_t) * 2,
                  "ShaderTuple layout changed!");

    bool separable;
    bool accurate_color_truncation;
    Pica::Shader::Profile profile{};
    ShaderTuple current;

    ProgrammableVertexShaders programmable_vertex_shaders;
    TrivialVertexShader trivial_vertex_shader;

    FixedGeometryShaders fixed_geometry_shaders;

    FragmentShaders fragment_shaders;
    // Fragment shader of each register state, to prevent normalizing on every draw
    std::unordered_map<u64, std::pair<u64, GLuint>> reg_hash_to_fs;
    std::unordered_map<u64, OGLProgram> program_cache;
#ifdef __EMSCRIPTEN__
    /// A program some draw has asked for
    struct RequestedProgram {
        OGLProgram program;
        ProgramState state = ProgramState::Pending;
        std::chrono::steady_clock::time_point requested_at;
        u64 asked_in_frame = 0; ///< The last frame with a draw that asked for it
        bool urgent = false;    ///< Its draws are left out until it is ready
    };

    /// The programs by the handles of their two shaders. Several configurations of the console give
    /// the same shaders, and one program is enough for all of them.
    std::unordered_map<u64, RequestedProgram> requested_programs;

    /// A vertex shader of the console, where the browser is waited for
    struct WaitedVertexShader {
        std::size_t length = 0;   ///< Of its text
        std::size_t programs = 0; ///< Those waited for with it and a fragment shader of the console
    };
    std::unordered_map<GLuint, WaitedVertexShader> waited_vertex_shaders;

    /// Over Direct3D a browser compiles a vertex shader again for each fragment shader it is linked
    /// with. Firefox takes 40 ms for a program with one of 6,600 characters, most of them for the
    /// fragment shader, but 200 with one of 20,000 and 740 with one of 45,700. In two steps it
    /// takes that once for each vertex shader and then 30 ms for each fragment shader, and drawing
    /// takes longer. So a long vertex shader is waited for in whole programs only until this many
    /// characters of it were compiled, and one of any other length always.
    static constexpr std::size_t LONG_VERTEX_SHADER = 12000;
    static constexpr std::size_t WAITED_CHARACTERS = 45000;

    /// Those the browser is still to be asked for
    std::vector<u64> waiting_programs;
    /// Those the browser is compiling
    std::vector<u64> compiling_programs;
    u64 frame = 0;

    static u64 ProgramKey(GLuint vs, GLuint fs) {
        return static_cast<u64>(vs) << 32 | fs;
    }

    /// The fragment shader of the programs that only work vertices out
    OGLShader no_fragments;
    /// What those keep of a vertex, in the order of HardwareVertex
    static constexpr std::array KEPT_OUTPUTS{"raw_position", "primary_color", "texcoord0",
                                             "texcoord1",    "texcoord2",     "texcoord0_w",
                                             "normquat",     "view"};

    bool IsWorthWaitingFor(u64 key);
    ProgramState Prepare(u64 key, bool has_parallel_compile, bool urgent);
    void Request(u64 key);
    ProgramState Finish(u64 key);
#endif
    OGLPipeline pipeline;
    ShaderDiskCache disk_cache;

    Pica::Shader::Generator::ExtraVSConfig CalcExtraConfig(
        const Pica::Shader::Generator::PicaVSConfig& config, bool accurate_mul) {
        auto res = ExtraVSConfig();

        // Enable the geometry-shader only if we are actually doing per-fragment lighting
        // and care about proper quaternions. Otherwise just use standard vertex+fragment shaders.
        const bool use_geometry_shader =
            profile.has_geometry_shader && !config.state.lighting_disable;

        res.use_clip_planes = profile.has_clip_planes;
        res.use_geometry_shader = use_geometry_shader;
        res.sanitize_mul = accurate_mul;
        res.separable_shader = separable;
        res.load_flags.fill(AttribLoadFlags::Float);

        return res;
    }
};

ShaderProgramManager::ShaderProgramManager(Frontend::EmuWindow& emu_window_, const Driver& driver_,
                                           u64 title_id, bool separable, bool color_truncation)
    : emu_window{emu_window_}, driver{driver_},
      strict_context_required{emu_window.StrictContextRequired()} {
#ifdef __EMSCRIPTEN__
    if (auto node = kept.extract(title_id);
        node && node.mapped()->separable == separable &&
        node.mapped()->accurate_color_truncation == color_truncation) {
        impl = std::move(node.mapped());
        return;
    }
#endif
    impl = std::make_unique<Impl>(driver_, title_id, separable, color_truncation);
}

#ifdef __EMSCRIPTEN__
std::unordered_map<u64, std::unique_ptr<ShaderProgramManager::Impl>> ShaderProgramManager::kept;

ShaderProgramManager::~ShaderProgramManager() {
    using SaveStateStatus = Core::System::SaveStateStatus;
    if (Core::System::GetInstance().GetSaveStateStatus() == SaveStateStatus::LOADING) {
        const u64 title_id = GetProgramID();
        kept.insert_or_assign(title_id, std::move(impl));
    }
}
#else
ShaderProgramManager::~ShaderProgramManager() = default;
#endif

bool ShaderProgramManager::UseProgrammableVertexShader(const Pica::RegsInternal& regs,
                                                       Pica::ShaderSetup& setup,
                                                       bool accurate_mul) {

    PicaVSConfig config{regs, setup};
    ExtraVSConfig extra = impl->CalcExtraConfig(config, accurate_mul);

    auto [hash, handle, result] = impl->programmable_vertex_shaders.Get(config, extra, setup);
    if (handle == 0)
        return false;
    impl->current.vs = handle;
    impl->current.vs_hash = hash;

#ifdef __EMSCRIPTEN__
    if (result) {
        impl->waited_vertex_shaders[handle].length = result->size();
    }
#endif

    // Save VS to the disk cache if its a new shader
    if (result) {
        auto& disk_cache = impl->disk_cache;
        const auto& program_code = setup.GetProgramCode();
        const auto& swizzle_data = setup.GetSwizzleData();
        ProgramCode new_program_code{program_code.begin(), program_code.end()};
        new_program_code.insert(new_program_code.end(), swizzle_data.begin(), swizzle_data.end());
        const u64 unique_identifier = GetUniqueIdentifier(regs, new_program_code);
        const ShaderDiskCacheRaw raw{unique_identifier, ProgramType::VS, regs,
                                     std::move(new_program_code)};
        disk_cache.SaveRaw(raw);
        disk_cache.SaveDecompiled(unique_identifier, *result, accurate_mul);
    }
    return true;
}

void ShaderProgramManager::UseTrivialVertexShader() {
    impl->current.vs = impl->trivial_vertex_shader.Get();
    impl->current.vs_hash = 0;
}

void ShaderProgramManager::UseFixedGeometryShader(const Pica::RegsInternal& regs) {
    // Without one, the quaternions of a triangle keep the signs its vertices give them.
    if (!impl->profile.has_geometry_shader) {
        UseTrivialGeometryShader();
        return;
    }

    PicaFixedGSConfig gs_config(regs);
    ExtraFixedGSConfig extra{
        .use_clip_planes = driver.HasClipCullDistance(),
        .separable_shader = impl->separable,
    };

    auto [hash, handle, _] = impl->fixed_geometry_shaders.Get(gs_config, extra);
    impl->current.gs = handle;
    impl->current.gs_hash = hash;
}

void ShaderProgramManager::UseTrivialGeometryShader() {
    impl->current.gs = 0;
    impl->current.gs_hash = 0;
}

void ShaderProgramManager::UseFragmentShader(const Pica::RegsInternal& regs,
                                             const Pica::Shader::UserConfig& user) {
    FSConfig fs_config{regs, false, impl->accurate_color_truncation};
    const auto [it_regs, new_regs] = impl->reg_hash_to_fs.try_emplace(fs_config.Hash());
    if (!new_regs) {
        std::tie(impl->current.fs_hash, impl->current.fs) = it_regs->second;
        return;
    }

    fs_config.Normalize();
    auto [hash, handle, result] = impl->fragment_shaders.Get(fs_config, user, impl->profile);
    it_regs->second = {hash, handle};
    impl->current.fs = handle;
    impl->current.fs_hash = hash;
    // Save FS to the disk cache if its a new shader
    if (result) {
        auto& disk_cache = impl->disk_cache;
        u64 unique_identifier = GetUniqueIdentifier(regs, {});
        ShaderDiskCacheRaw raw{unique_identifier, ProgramType::FS, regs, {}};
        disk_cache.SaveRaw(raw);
        disk_cache.SaveDecompiled(unique_identifier, *result, false);
    }
}

void ShaderProgramManager::ApplyTo(OpenGLState& state, bool accurate_mul) {
    if (impl->separable) {
        if (driver.HasBug(DriverBug::ShaderStageChangeFreeze)) {
            glUseProgramStages(
                impl->pipeline.handle,
                GL_VERTEX_SHADER_BIT | GL_GEOMETRY_SHADER_BIT | GL_FRAGMENT_SHADER_BIT, 0);
        }

        glUseProgramStages(impl->pipeline.handle, GL_VERTEX_SHADER_BIT, impl->current.vs);
        glUseProgramStages(impl->pipeline.handle, GL_GEOMETRY_SHADER_BIT, impl->current.gs);
        glUseProgramStages(impl->pipeline.handle, GL_FRAGMENT_SHADER_BIT, impl->current.fs);
        state.draw.shader_program = 0;
        state.draw.program_pipeline = impl->pipeline.handle;
    } else {
#ifdef __EMSCRIPTEN__
        state.draw.shader_program =
            impl->requested_programs[Impl::ProgramKey(impl->current.vs, impl->current.fs)]
                .program.handle;
#else
        const u64 unique_identifier = impl->current.GetConfigHash();
        OGLProgram& cached_program = impl->program_cache[unique_identifier];
        if (cached_program.handle == 0) {
            cached_program.Create(false,
                                  std::array{impl->current.vs, impl->current.gs, impl->current.fs});
            auto& disk_cache = impl->disk_cache;
            disk_cache.SaveDumpToFile(unique_identifier, cached_program.handle, accurate_mul);
        }
        state.draw.shader_program = cached_program.handle;
#endif
    }
}

#ifdef __EMSCRIPTEN__
bool ShaderProgramManager::Impl::IsWorthWaitingFor(u64 key) {
    if (requested_programs.contains(key)) {
        return true;
    }
    auto& shader = waited_vertex_shaders[static_cast<GLuint>(key >> 32)];
    if (shader.length < LONG_VERTEX_SHADER) {
        return true;
    }
    if ((shader.programs + 1) * shader.length <= WAITED_CHARACTERS) {
        shader.programs++;
        return true;
    }
    // With either step refused, the whole program is the only way to draw.
    const auto is_refused = [this](GLuint vs, GLuint fs) {
        const auto it = requested_programs.find(ProgramKey(vs, fs));
        return it != requested_programs.end() && it->second.state == ProgramState::Refused;
    };
    return is_refused(static_cast<GLuint>(key >> 32), no_fragments.handle) ||
           is_refused(trivial_vertex_shader.Get(), static_cast<GLuint>(key));
}

ShaderProgramManager::ProgramState ShaderProgramManager::Impl::Prepare(u64 key,
                                                                       bool has_parallel_compile,
                                                                       bool urgent) {
    const auto [it, is_new] = requested_programs.try_emplace(key);
    auto& requested = it->second;
    if (requested.state != ProgramState::Pending) {
        return requested.state;
    }
    if (!has_parallel_compile) {
        // This browser does not say when a program is ready, so it is waited for.
        Request(key);
        return Finish(key);
    }
    if (is_new) {
        requested.urgent = urgent;
        waiting_programs.push_back(key);
    }
    requested.asked_in_frame = frame;
    return ProgramState::Pending;
}

void ShaderProgramManager::Impl::Request(u64 key) {
    auto& requested = requested_programs[key];
    const std::array shaders{static_cast<GLuint>(key >> 32), static_cast<GLuint>(key)};
    requested.program.handle = shaders[1] == no_fragments.handle
                                   ? RequestProgram(shaders, KEPT_OUTPUTS)
                                   : RequestProgram(shaders);
    requested.requested_at = std::chrono::steady_clock::now();
}

ShaderProgramManager::ProgramState ShaderProgramManager::Impl::Finish(u64 key) {
    auto& requested = requested_programs[key];
    const std::array shaders{static_cast<GLuint>(key >> 32), static_cast<GLuint>(key)};
    const bool linked = FinishProgram(requested.program.handle, shaders,
                                      fmt::format("of shaders {} and {}", shaders[0], shaders[1]));
    requested.state = linked ? ProgramState::Ready : ProgramState::Refused;
    LOG_DEBUG(Render_OpenGL, "Program {} {} after {} ms", requested.program.handle,
              linked ? "ready" : "refused",
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - requested.requested_at)
                  .count());
    return requested.state;
}

ShaderProgramManager::ProgramState ShaderProgramManager::PrepareProgram(bool urgent) {
    const u64 key = Impl::ProgramKey(impl->current.vs, impl->current.fs);
    const bool has_parallel_compile = driver.HasParallelShaderCompile();
    if (!has_parallel_compile && !urgent && !impl->IsWorthWaitingFor(key)) {
        return ProgramState::Pending;
    }
    return impl->Prepare(key, has_parallel_compile, urgent);
}

ShaderProgramManager::ProgramState ShaderProgramManager::PrepareTwoSteps() {
    // Both are asked for in the same frame, the slow one first.
    const bool has_parallel_compile = driver.HasParallelShaderCompile();
    const auto first = impl->Prepare(Impl::ProgramKey(impl->current.vs, impl->no_fragments.handle),
                                     has_parallel_compile, true);
    const auto second =
        impl->Prepare(Impl::ProgramKey(impl->trivial_vertex_shader.Get(), impl->current.fs),
                      has_parallel_compile, true);
    if (first == ProgramState::Refused || second == ProgramState::Refused) {
        return ProgramState::Refused;
    }
    return first == ProgramState::Ready ? second : first;
}

void ShaderProgramManager::ApplyFirstStepTo(OpenGLState& state) {
    state.draw.shader_program =
        impl->requested_programs[Impl::ProgramKey(impl->current.vs, impl->no_fragments.handle)]
            .program.handle;
}

void ShaderProgramManager::ApplySecondStepTo(OpenGLState& state) {
    state.draw.shader_program =
        impl->requested_programs[Impl::ProgramKey(impl->trivial_vertex_shader.Get(),
                                                  impl->current.fs)]
            .program.handle;
}

void ShaderProgramManager::TickFrame() {
    auto& programs = impl->requested_programs;
    auto& waiting = impl->waiting_programs;
    auto& compiling = impl->compiling_programs;

    std::erase_if(compiling, [&](u64 key) {
        if (!IsProgramReady(programs[key].program.handle)) {
            return false;
        }
        impl->Finish(key);
        return true;
    });

    // The browser compiles as many programs at a time as there are processors, and with nothing
    // left for the game it stops. So it gets a part of them at a time: first those whose draws are
    // left out, and among those of a kind the ones the frame that ends has asked for.
    const std::size_t processors = std::thread::hardware_concurrency();
    while (!waiting.empty()) {
        const auto next = std::ranges::max_element(waiting, {}, [&](u64 key) {
            return std::pair{programs[key].urgent, programs[key].asked_in_frame};
        });
        const std::size_t limit = processors / (programs[*next].urgent ? 2 : 4);
        if (compiling.size() >= std::max<std::size_t>(limit, 1)) {
            break;
        }
        impl->Request(*next);
        compiling.push_back(*next);
        waiting.erase(next);
    }
    impl->frame++;
}
#endif

u64 ShaderProgramManager::GetProgramID() const {
    return impl->disk_cache.GetProgramID();
}

void ShaderProgramManager::LoadDiskCache(const std::atomic_bool& stop_loading,
                                         const VideoCore::DiskResourceLoadCallback& callback,
                                         bool accurate_mul) {
    auto& disk_cache = impl->disk_cache;
    const auto transferable = disk_cache.LoadTransferable();
    if (!transferable) {
        return;
    }
    const auto& raws = *transferable;

    // Load uncompressed precompiled file for non-separable shaders.
    // Precompiled file for separable shaders is compressed.
    auto [decompiled, dumps] = disk_cache.LoadPrecompiled(impl->separable);

    if (stop_loading) {
        return;
    }

    std::set<GLenum> supported_formats = GetSupportedFormats();

    // Track if precompiled cache was altered during loading to know if we have to serialize the
    // virtual precompiled cache file back to the hard drive
    bool precompiled_cache_altered = false;

    std::mutex mutex;
    std::atomic_bool compilation_failed = false;
    if (callback) {
        callback(VideoCore::LoadCallbackStage::Decompile, 0, raws.size(), "");
    }
    std::vector<std::size_t> load_raws_index;
    // Loads both decompiled and precompiled shaders from the cache. If either one is missing for
    const auto LoadPrecompiledShader = [&](std::size_t begin, std::size_t end,
                                           std::span<const ShaderDiskCacheRaw> raw_cache,
                                           const ShaderDecompiledMap& decompiled_map,
                                           const ShaderDumpsMap& dump_map) {
        for (std::size_t i = begin; i < end; ++i) {
            if (stop_loading || compilation_failed) {
                return;
            }
            const auto& raw{raw_cache[i]};
            const u64 unique_identifier{raw.GetUniqueIdentifier()};

            const u64 calculated_hash =
                GetUniqueIdentifier(raw.GetRawShaderConfig(), raw.GetProgramCode());
            if (unique_identifier != calculated_hash) {
                LOG_ERROR(Render_OpenGL,
                          "Invalid hash in entry={:016x} (obtained hash={:016x}) - removing "
                          "shader cache",
                          raw.GetUniqueIdentifier(), calculated_hash);
                disk_cache.InvalidateAll();
                return;
            }

            const auto dump{dump_map.find(unique_identifier)};
            const auto decomp{decompiled_map.find(unique_identifier)};

            OGLProgram shader;

            if (dump != dump_map.end() && decomp != decompiled_map.end()) {
                // Only load the vertex shader if its sanitize_mul setting matches
                if (raw.GetProgramType() == ProgramType::VS &&
                    decomp->second.sanitize_mul != accurate_mul) {
                    continue;
                }

                // If the shader is dumped, attempt to load it
                shader =
                    GeneratePrecompiledProgram(dump->second, supported_formats, impl->separable);
                if (shader.handle == 0) {
                    // If any shader failed, stop trying to compile, delete the cache, and start
                    // loading from raws
                    compilation_failed = true;
                    return;
                }
                // we have both the binary shader and the decompiled, so inject it into the
                // cache
                if (raw.GetProgramType() == ProgramType::VS) {
                    auto [conf, setup] = BuildVSConfigFromRaw(raw, driver, accurate_mul);
                    std::scoped_lock lock(mutex);
                    impl->programmable_vertex_shaders.Inject(conf, decomp->second.code,
                                                             std::move(shader));
                } else if (raw.GetProgramType() == ProgramType::FS) {
                    // TODO: Support UserConfig in disk shader cache
                    const FSConfig conf(raw.GetRawShaderConfig(), true,
                                        impl->accurate_color_truncation);
                    std::scoped_lock lock(mutex);
                    impl->fragment_shaders.Inject(conf, std::move(shader));
                } else {
                    // Unsupported shader type got stored somehow so nuke the cache

                    LOG_CRITICAL(Frontend, "failed to load raw ProgramType {}",
                                 raw.GetProgramType());
                    compilation_failed = true;
                    return;
                }
            } else {
                // Since precompiled didn't have the dump, we'll load them in the next phase
                std::scoped_lock lock(mutex);
                load_raws_index.push_back(i);
            }
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Decompile, i, raw_cache.size(), "");
            }
        }
    };

    const auto LoadPrecompiledProgram = [&](const ShaderDecompiledMap& decompiled_map,
                                            const ShaderDumpsMap& dump_map) {
        std::size_t i{0};
        for (const auto& dump : dump_map) {
            if (stop_loading) {
                break;
            }
            const u64 unique_identifier{dump.first};
            const auto decomp{decompiled_map.find(unique_identifier)};

            // Only load the program if its sanitize_mul setting matches
            if (decomp->second.sanitize_mul != accurate_mul) {
                continue;
            }

            // If the shader program is dumped, attempt to load it
            OGLProgram shader =
                GeneratePrecompiledProgram(dump.second, supported_formats, impl->separable);
            if (shader.handle != 0) {
                impl->program_cache.emplace(unique_identifier, std::move(shader));
            } else {
                LOG_ERROR(Frontend, "Failed to link Precompiled program!");
                compilation_failed = true;
                break;
            }
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Decompile, ++i, dump_map.size(), "");
            }
        }
    };

    if (impl->separable) {
        LoadPrecompiledShader(0, raws.size(), raws, decompiled, dumps);
    } else {
        LoadPrecompiledProgram(decompiled, dumps);
    }

    bool load_all_raws = false;
    if (compilation_failed) {
        // Invalidate the precompiled cache if a shader dumped shader was rejected
        impl->program_cache.clear();
        disk_cache.InvalidatePrecompiled();
        dumps.clear();
        precompiled_cache_altered = true;
        load_all_raws = true;
    }
    // TODO(SachinV): Skip loading raws until we implement a proper way to link non-seperable
    // shaders.
    if (!impl->separable) {
        return;
    }

    const std::size_t load_raws_size = load_all_raws ? raws.size() : load_raws_index.size();

    if (callback) {
        callback(VideoCore::LoadCallbackStage::Build, 0, load_raws_size, "Shader");
    }

    compilation_failed = false;

    std::size_t built_shaders = 0; // It doesn't have be atomic since it's used behind a mutex
    const auto LoadRawSepareble = [&](std::size_t begin, std::size_t end,
                                      Frontend::GraphicsContext* context = nullptr) {
        const auto scope = context->Acquire();
        for (std::size_t i = begin; i < end; ++i) {
            if (stop_loading || compilation_failed) {
                return;
            }

            const std::size_t raws_index = load_all_raws ? i : load_raws_index[i];
            const auto& raw{raws[raws_index]};
            const u64 unique_identifier{raw.GetUniqueIdentifier()};

            bool sanitize_mul = false;
            GLuint handle{0};
            std::string code;
            // Otherwise decompile and build the shader at boot and save the result to the
            // precompiled file
            if (raw.GetProgramType() == ProgramType::VS) {
                auto [conf, setup] = BuildVSConfigFromRaw(raw, driver, accurate_mul);
                ExtraVSConfig extra = impl->CalcExtraConfig(conf, accurate_mul);
                code = GLSL::GenerateVertexShader(setup, conf, extra);
                OGLShaderStage stage{impl->separable};
                stage.Create(code.c_str(), GL_VERTEX_SHADER);
                handle = stage.GetHandle();
                sanitize_mul = accurate_mul;
                std::scoped_lock lock(mutex);
                impl->programmable_vertex_shaders.Inject(conf, code, std::move(stage));
            } else if (raw.GetProgramType() == ProgramType::FS) {
                // TODO: Support UserConfig in disk shader cache
                const FSConfig fs_config{raw.GetRawShaderConfig(), true,
                                         impl->accurate_color_truncation};
                code = GLSL::GenerateFragmentShader(fs_config, {}, impl->profile);
                OGLShaderStage stage{impl->separable};
                stage.Create(code.c_str(), GL_FRAGMENT_SHADER);
                handle = stage.GetHandle();
                std::scoped_lock lock(mutex);
                impl->fragment_shaders.Inject(fs_config, std::move(stage));
            } else {
                // Unsupported shader type got stored somehow so nuke the cache
                LOG_ERROR(Frontend, "failed to load raw ProgramType {}", raw.GetProgramType());
                compilation_failed = true;
                return;
            }
            if (handle == 0) {
                LOG_ERROR(Frontend, "compilation from raw failed {:x} {:x}",
                          raw.GetProgramCode().at(0), raw.GetProgramCode().at(1));
                compilation_failed = true;
                return;
            }

            std::scoped_lock lock(mutex);
            // If this is a new separable shader, add it the precompiled cache
            if (!code.empty()) {
                disk_cache.SaveDecompiled(unique_identifier, code, sanitize_mul);
                disk_cache.SaveDump(unique_identifier, handle);
                precompiled_cache_altered = true;
            }

            if (callback) {
                callback(VideoCore::LoadCallbackStage::Build, ++built_shaders, load_raws_size,
                         "Shader");
            }
        }
    };

    if (!strict_context_required) {
        const std::size_t num_workers{std::max(1U, std::thread::hardware_concurrency())};
        const std::size_t bucket_size{load_raws_size / num_workers};
        std::vector<std::unique_ptr<Frontend::GraphicsContext>> contexts(num_workers);
        std::vector<std::thread> threads(num_workers);

        emu_window.SaveContext();
        for (std::size_t i = 0; i < num_workers; ++i) {
            const bool is_last_worker = i + 1 == num_workers;
            const std::size_t start{bucket_size * i};
            const std::size_t end{is_last_worker ? load_raws_size : start + bucket_size};

            // On some platforms the shared context has to be created from the GUI thread
            contexts[i] = emu_window.CreateSharedContext();
            // Release the context, so it can be immediately used by the spawned thread
            contexts[i]->DoneCurrent();
            threads[i] = std::thread(LoadRawSepareble, start, end, contexts[i].get());
        }
        for (auto& thread : threads) {
            thread.join();
        }
        emu_window.RestoreContext();
    } else {
        const auto dummy_context{std::make_unique<Frontend::GraphicsContext>()};
        LoadRawSepareble(0, load_raws_size, dummy_context.get());
    }

    if (compilation_failed) {
        disk_cache.InvalidateAll();
    }

    if (precompiled_cache_altered) {
        disk_cache.SaveVirtualPrecompiledFile();
    }
}

} // namespace OpenGL
