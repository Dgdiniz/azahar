// Copyright 2014-2025 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include <charconv>
#include <string>
#include <unordered_map>
#include <vector>
#include <glad/glad.h>
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/renderer_opengl/gl_shader_util.h"
#include "video_core/renderer_opengl/gl_state.h"
#include "video_core/renderer_opengl/gl_vars.h"

namespace OpenGL {

#ifdef __EMSCRIPTEN__
namespace {

/// A sampler or a uniform block, with the unit or the point its declaration binds it to.
struct ResourceBinding {
    std::string name;
    GLuint binding;
    bool is_block;
};

// OpenGL ES 3.0 takes no bindings in the text of a shader. What the text said waits here, by
// shader, for the program that is linked with it.
std::unordered_map<GLuint, std::vector<ResourceBinding>> shader_bindings;

constexpr std::string_view NAME_CHARACTERS =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";

/// The name a uniform declaration gives, from the text that follows its layout.
std::string_view DeclaredName(std::string_view declaration, bool is_block) {
    if (is_block) {
        declaration.remove_prefix(declaration.find("uniform") + std::string_view{"uniform"}.size());
        declaration.remove_prefix(declaration.find_first_of(NAME_CHARACTERS));
        return declaration.substr(0, declaration.find_first_not_of(NAME_CHARACTERS));
    }
    declaration = declaration.substr(0, declaration.find_first_of(";["));
    declaration = declaration.substr(0, declaration.find_last_of(NAME_CHARACTERS) + 1);
    return declaration.substr(declaration.find_last_not_of(NAME_CHARACTERS) + 1);
}

/// Rewrites the text of a shader for OpenGL ES 3.0, which is what WebGL 2 takes. It has no layouts
/// with bindings, and locations only on what a vertex shader reads and a fragment shader writes.
std::string AdaptToES30(std::string_view source, GLenum type,
                        std::vector<ResourceBinding>& bindings) {
    constexpr std::string_view LAYOUT = "layout";
    std::string text;
    text.reserve(source.size());

    std::size_t position = 0;
    while (true) {
        const std::size_t start = source.find(LAYOUT, position);
        const std::size_t open =
            start == source.npos ? start : source.find_first_not_of(' ', start + LAYOUT.size());
        const std::size_t close = open == source.npos ? open : source.find(')', open);
        if (close == source.npos) {
            text += source.substr(position);
            return text;
        }
        if (source[open] != '(') {
            text += source.substr(position, open - position);
            position = open;
            continue;
        }

        text += source.substr(position, start - position);
        const std::string_view qualifiers = source.substr(open + 1, close - open - 1);
        const std::string_view declaration = source.substr(source.find_first_not_of(' ', close + 1));
        position = close + 1;

        if (const std::size_t binding = qualifiers.find("binding"); binding != qualifiers.npos) {
            const bool is_block = qualifiers.find("std140") != qualifiers.npos;
            const std::size_t digits = qualifiers.find_first_of("0123456789", binding);
            GLuint value = 0;
            std::from_chars(qualifiers.data() + digits, qualifiers.data() + qualifiers.size(),
                            value);
            bindings.push_back({std::string{DeclaredName(declaration, is_block)}, value, is_block});
            if (is_block) {
                text += "layout(std140)";
            }
            continue;
        }
        const bool keeps_location = (type == GL_VERTEX_SHADER && declaration.starts_with("in ")) ||
                                    (type == GL_FRAGMENT_SHADER && declaration.starts_with("out "));
        if (qualifiers.find("location") == qualifiers.npos || keeps_location) {
            text += source.substr(start, close + 1 - start);
        }
    }
}

/// Gives a linked program the bindings its shaders' texts had.
void ApplyBindings(GLuint program_id, std::span<const GLuint> shaders) {
    glUseProgram(program_id);
    for (const GLuint shader : shaders) {
        const auto it = shader_bindings.find(shader);
        if (it == shader_bindings.end()) {
            continue;
        }
        for (const auto& [name, binding, is_block] : it->second) {
            if (is_block) {
                const GLuint index = glGetUniformBlockIndex(program_id, name.c_str());
                if (index != GL_INVALID_INDEX) {
                    glUniformBlockBinding(program_id, index, binding);
                }
            } else {
                // -1, for a sampler the program does not use, is accepted and ignored.
                glUniform1i(glGetUniformLocation(program_id, name.c_str()),
                            static_cast<GLint>(binding));
            }
        }
    }
    glUseProgram(OpenGLState::GetCurState().draw.shader_program);
}

} // Anonymous namespace
#endif

namespace {

/// Logs what the compiler said about a shader. Waits for it to be compiled.
void LogCompileResult(GLuint shader_id, std::string_view debug_type, const std::string& debug_name,
                      std::span<const GLchar* const> source) {
    GLint result = GL_FALSE;
    GLint info_log_length;
    glGetShaderiv(shader_id, GL_COMPILE_STATUS, &result);
    glGetShaderiv(shader_id, GL_INFO_LOG_LENGTH, &info_log_length);

    if (info_log_length > 1) {
        std::vector<char> shader_error(info_log_length);
        glGetShaderInfoLog(shader_id, info_log_length, nullptr, &shader_error[0]);
        if (result == GL_TRUE) {
            LOG_DEBUG(Render_OpenGL, "Compile message for {} shader {}:\n{}", debug_type,
                      debug_name, &shader_error[0]);
        } else {
            LOG_ERROR(Render_OpenGL, "Error compiling {} shader {}:\n{}", debug_type, debug_name,
                      &shader_error[0]);
            for (const GLchar* text : source) {
                LOG_ERROR(Render_OpenGL, "Shader source code:\n{}", text);
            }
        }
    } else if (result == GL_FALSE) {
        LOG_ERROR(Render_OpenGL, "Error compiling {} shader {}:\nNo log produced.", debug_type,
                  debug_name);
    }
}

/// Logs what the linker said about a program, and returns whether it is linked. Waits for it.
bool CheckLinkResult(GLuint program_id, const std::string& debug_name) {
    GLint result = GL_FALSE;
    GLint info_log_length;
    glGetProgramiv(program_id, GL_LINK_STATUS, &result);
#ifdef __EMSCRIPTEN__
    // Every question to the browser waits for the commands before it, so one that is only of
    // interest when something is wrong is not asked otherwise.
    if (result == GL_TRUE) {
        return true;
    }
#endif
    glGetProgramiv(program_id, GL_INFO_LOG_LENGTH, &info_log_length);

    if (info_log_length > 1) {
        std::vector<char> program_error(info_log_length);
        glGetProgramInfoLog(program_id, info_log_length, nullptr, &program_error[0]);
        if (result == GL_TRUE) {
            LOG_DEBUG(Render_OpenGL, "Link message for shader {}:\n{}", debug_name,
                      &program_error[0]);
        } else {
            LOG_ERROR(Render_OpenGL, "Error linking shader {}:\n{}", debug_name,
                      &program_error[0]);
        }
    } else if (result == GL_FALSE) {
        LOG_ERROR(Render_OpenGL, "Error linking shader {}: No log produced.", debug_name);
    }
    return result == GL_TRUE;
}

} // Anonymous namespace

GLuint LoadShader(std::string_view source, GLenum type, const std::string& debug_name) {
    std::string preamble;
#ifdef __EMSCRIPTEN__
    std::vector<ResourceBinding> bindings;
    const std::string adapted_source = AdaptToES30(source, type, bindings);
    source = adapted_source;
    preamble = R"(#version 300 es

#if defined(GL_ANGLE_clip_cull_distance)
#extension GL_ANGLE_clip_cull_distance : enable
#endif // defined(GL_ANGLE_clip_cull_distance)

#define fma(a, b, c) ((a) * (b) + (c))
)";
#else
    if (GLES) {
        preamble = R"(#version 320 es

#if defined(GL_ANDROID_extension_pack_es31a)
#extension GL_ANDROID_extension_pack_es31a : enable
#endif // defined(GL_ANDROID_extension_pack_es31a)

#if defined(GL_EXT_clip_cull_distance)
#extension GL_EXT_clip_cull_distance : enable
#endif // defined(GL_EXT_clip_cull_distance)
)";
    } else {
        preamble = "#version 430 core\n";
    }
#endif

    std::string_view debug_type;
    switch (type) {
    case GL_VERTEX_SHADER:
        debug_type = "vertex";
        break;
    case GL_GEOMETRY_SHADER:
        debug_type = "geometry";
        break;
    case GL_FRAGMENT_SHADER:
        debug_type = "fragment";
        break;
    default:
        UNREACHABLE();
    }

    std::array<const GLchar*, 2> src_arr{preamble.data(), source.data()};
    std::array<GLint, 2> lengths{static_cast<GLint>(preamble.size()),
                                 static_cast<GLint>(source.size())};
    GLuint shader_id = glCreateShader(type);
    if (shader_id == 0) {
        GLenum err = glGetError();
        LOG_ERROR(Render_OpenGL, "glCreateShader failed for {} shader {} (err {})", debug_type,
                  debug_name, err);
        return shader_id;
    }
#ifdef __EMSCRIPTEN__
    shader_bindings.insert_or_assign(shader_id, std::move(bindings));
#endif

    glShaderSource(shader_id, static_cast<GLsizei>(src_arr.size()), src_arr.data(), lengths.data());
    LOG_DEBUG(Render_OpenGL, "Compiling {} shader {}...", debug_type, debug_name);
    glCompileShader(shader_id);

#ifndef __EMSCRIPTEN__
    // In a browser the question would wait for the answer: a program that does not link says why.
    LogCompileResult(shader_id, debug_type, debug_name, src_arr);
#endif
    return shader_id;
}

#ifdef __EMSCRIPTEN__

GLuint RequestProgram(std::span<const GLuint> shaders, std::span<const char* const> kept_outputs) {
    const GLuint program_id = glCreateProgram();
    for (const GLuint shader : shaders) {
        if (shader != 0) {
            glAttachShader(program_id, shader);
        }
    }
    if (!kept_outputs.empty()) {
        glTransformFeedbackVaryings(program_id, static_cast<GLsizei>(kept_outputs.size()),
                                    kept_outputs.data(), GL_INTERLEAVED_ATTRIBS);
    }
    glLinkProgram(program_id);
    return program_id;
}

bool IsProgramReady(GLuint program_id) {
    constexpr GLenum COMPLETION_STATUS_KHR = 0x91B1;
    GLint done = GL_FALSE;
    glGetProgramiv(program_id, COMPLETION_STATUS_KHR, &done);
    return done == GL_TRUE;
}

bool FinishProgram(GLuint program_id, std::span<const GLuint> shaders,
                   const std::string& debug_name) {
    const bool linked = CheckLinkResult(program_id, debug_name);
    if (linked) {
        ApplyBindings(program_id, shaders);
    }
    for (const GLuint shader : shaders) {
        if (shader == 0) {
            continue;
        }
        if (!linked) {
            LogCompileResult(shader, "a", debug_name, {});
        }
        glDetachShader(program_id, shader);
    }
    return linked;
}

GLuint LoadProgram(bool, std::span<const GLuint> shaders, const std::string& debug_name) {
    const GLuint program_id = RequestProgram(shaders);
    FinishProgram(program_id, shaders, debug_name);
    return program_id;
}

#else

GLuint LoadProgram(bool separable_program, std::span<const GLuint> shaders,
                   const std::string& debug_name) {
    // Link the program
    LOG_DEBUG(Render_OpenGL, "Linking program...");

    GLuint program_id = glCreateProgram();

    for (GLuint shader : shaders) {
        if (shader != 0) {
            glAttachShader(program_id, shader);
        }
    }

    if (separable_program) {
        glProgramParameteri(program_id, GL_PROGRAM_SEPARABLE, GL_TRUE);
    }

    glProgramParameteri(program_id, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
    glLinkProgram(program_id);

    // Check the program
    CheckLinkResult(program_id, debug_name);

    for (GLuint shader : shaders) {
        if (shader != 0) {
            glDetachShader(program_id, shader);
        }
    }

    return program_id;
}

#endif

} // namespace OpenGL
