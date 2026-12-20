#include "render/shader_system.hpp"

#include "render/csm_shadow.hpp"
#include "render/pgi.hpp"
#include "render/reflection.hpp"
#include "render/shading.hpp"
#include "render/shadow_sun.hpp"
#include "render/transmittance.hpp"
#include "render/transparent.hpp"
#include "render/visbuffer.hpp"
#include "scene/scene_runtime.hpp"
#include "view.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <print>
#include <format>
#include <glm/glm.hpp>
#include <span>
#include <string>
#include <system_error>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace {

auto shadercExecutable() -> std::string {
    if (const char* env = std::getenv("BLUTMOND_SHADERC"); env != nullptr && *env != '\0') {
        return env;
    }
#ifdef BLUTMOND_SHADERC_EXE
    return BLUTMOND_SHADERC_EXE;
#else
    return "shaderc";
#endif
}

auto cacheDir() -> std::filesystem::path {
    if (const char* env = std::getenv("BLUTMOND_SHADER_CACHE"); env != nullptr && *env != '\0') {
        return env;
    }
    std::error_code ec;
    auto dir = std::filesystem::temp_directory_path(ec);
    if (ec) {
        return std::filesystem::path{"cache/shaders"};
    }
    return dir / "blutmond_shader_cache";
}

auto shellQuote(const std::filesystem::path& path) -> std::string {
    const std::string raw = path.string();
#ifdef _WIN32
    return "\"" + raw + "\"";
#else
    std::string out = "'";
    for (const char ch : raw) {
        if (ch == '\'') {
            out += "'\\''";
        } else {
            out += ch;
        }
    }
    out += "'";
    return out;
#endif
}

auto runCapture(const std::string& command) -> std::pair<int, std::string> {
#ifdef _WIN32
    FILE* pipe = _popen(command.c_str(), "r");
#else
    FILE* pipe = popen(command.c_str(), "r");
#endif
    if (pipe == nullptr) {
        return {-1, "could not start command"};
    }
    std::string output;
    std::array<char, 512> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        output += buffer.data();
    }
#ifdef _WIN32
    const int code = _pclose(pipe);
#else
    const int status = pclose(pipe);
    const int code = (status != -1 && WIFEXITED(status)) ? WEXITSTATUS(status) : -1;
#endif
    return {code, output};
}

auto hashMix(uint64_t& hash, std::string_view text) -> void {
    for (const char ch : text) {
        hash ^= static_cast<uint8_t>(ch);
        hash *= 1099511628211ULL;
    }
}

auto artifactStem(const std::filesystem::path& path, std::string_view tag) -> std::filesystem::path {
    uint64_t hash = 1469598103934665603ULL;
    std::error_code ec;
    hashMix(hash, std::filesystem::absolute(path, ec).string());
    hashMix(hash, tag);
    const auto dir = cacheDir();
    std::filesystem::create_directories(dir, ec);
    const std::string name = path.stem().string() + "-" + std::format("{:016x}", hash);
    return dir / name;
}

auto artifactStemList(const std::vector<std::filesystem::path>& paths, std::string_view tag,
                      bool fallbackVertex) -> std::filesystem::path {
    uint64_t hash = 1469598103934665603ULL;
    std::error_code ec;
    for (const auto& path : paths) {
        hashMix(hash, std::filesystem::absolute(path, ec).string());
        hashMix(hash, "|");
    }
    hashMix(hash, tag);
    if (fallbackVertex) {
        hashMix(hash, "|fallback");
    }
    const auto dir = cacheDir();
    std::filesystem::create_directories(dir, ec);
    const std::string name = paths.front().stem().string() + "-" + std::format("{:016x}", hash);
    return dir / name;
}

struct MetaReader {
    const std::vector<uint8_t>& data;
    size_t pos = 0;

    auto readRaw(void* out, size_t size) -> bool {
        if (pos + size > data.size()) {
            return false;
        }
        std::memcpy(out, data.data() + pos, size);
        pos += size;
        return true;
    }

    auto readU32(uint32_t& out) -> bool {
        return readRaw(&out, sizeof(out));
    }

    auto readString(std::string& out) -> bool {
        uint32_t size = 0;
        if (!readU32(size) || size == 0xFFFFFFFFU || pos + size > data.size()) {
            return false;
        }
        out.assign(reinterpret_cast<const char*>(data.data() + pos), size);
        pos += size;
        return true;
    }
};

auto parseReflection(const std::filesystem::path& metaPath, ShaderEffect& effect) -> std::expected<void, std::string> {
    std::ifstream in(metaPath, std::ios::binary | std::ios::ate);
    if (!in) {
        return std::unexpected("shader metadata: cannot read '" + metaPath.string() + "'");
    }
    const auto size = static_cast<size_t>(in.tellg());
    if (size < 40) {
        return std::unexpected("shader metadata: malformed file '" + metaPath.string() + "'");
    }
    std::vector<uint8_t> data(size);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
    if (!in.good() || std::memcmp(data.data(), "BMREFL01", 8) != 0) {
        return std::unexpected("shader metadata: bad magic in '" + metaPath.string() + "'");
    }
    MetaReader r{data, 8};
    uint32_t version = 0;
    uint32_t kind = 0;
    uint32_t maxParam = 0;
    uint32_t paramSize = 0;
    uint32_t hookMask = 0;
    uint32_t renderModes = 0;
    if (!r.readU32(version) || (version != 1 && version != 2) || !r.readU32(kind) || !r.readU32(maxParam) ||
        !r.readU32(paramSize) || !r.readU32(hookMask)) {
        return std::unexpected("shader metadata: unsupported or truncated header in '" + metaPath.string() + "'");
    }
    if (version >= 2 && !r.readU32(renderModes)) {
        return std::unexpected("shader metadata: truncated render modes in '" + metaPath.string() + "'");
    }
    std::string name;
    if (!r.readString(name)) {
        return std::unexpected("shader metadata: truncated name in '" + metaPath.string() + "'");
    }
    uint32_t featureCount = 0;
    if (!r.readU32(featureCount)) {
        return std::unexpected("shader metadata: truncated features in '" + metaPath.string() + "'");
    }
    effect.features_.clear();
    for (uint32_t i = 0; i < featureCount; ++i) {
        std::string featureName;
        uint8_t enabled = 0;
        std::array<uint8_t, 3> pad{};
        if (!r.readString(featureName) || !r.readRaw(&enabled, 1) || !r.readRaw(pad.data(), pad.size())) {
            return std::unexpected("shader metadata: truncated feature entry in '" + metaPath.string() + "'");
        }
        effect.features_.push_back(ShaderFeature{.name = std::move(featureName), .defaultValue = enabled != 0});
    }
    uint32_t uniformCount = 0;
    if (!r.readU32(uniformCount)) {
        return std::unexpected("shader metadata: truncated uniforms in '" + metaPath.string() + "'");
    }
    effect.name_ = name;
    effect.kindCode_ = kind;
    effect.type_ = kind == 0 ? ShaderType::Post : ShaderType::Spatial;
    if (paramSize > kShaderParamBudget) {
        return std::unexpected("shader metadata: parameter block exceeds budget in '" + metaPath.string() + "'");
    }
    effect.maxParamBytes_ = maxParam;
    effect.paramSize_ = paramSize;
    effect.hasPost_ = (hookMask & 1U) != 0;
    effect.hasVertex_ = (hookMask & 2U) != 0;
    effect.hasSurface_ = (hookMask & 4U) != 0;
    effect.hasAlpha_ = (hookMask & 8U) != 0;
    effect.renderModes_ = renderModes;
    effect.uniforms_.clear();
    effect.params_.fill(std::byte{0});
    for (uint32_t i = 0; i < uniformCount; ++i) {
        ShaderUniform uniform;
        uint8_t typeCode = 0;
        uint8_t components = 0;
        uint16_t pad = 0;
        uint32_t offset = 0;
        uint32_t defaultCount = 0;
        if (!r.readString(uniform.name) || !r.readRaw(&typeCode, 1) || !r.readRaw(&components, 1) ||
            !r.readRaw(&pad, sizeof(pad)) || !r.readU32(offset) || !r.readU32(defaultCount)) {
            return std::unexpected("shader metadata: truncated uniform entry in '" + metaPath.string() + "'");
        }
        uniform.components = components;
        uniform.offset = offset == 0xFFFFFFFFU ? 0U : offset;
        uniform.isInt = typeCode == 1 || typeCode == 2 || typeCode == 3;
        uniform.isSampler = typeCode == 9 || typeCode == 10;
        uniform.defaultValue.fill(0.0F);
        for (uint32_t c = 0; c < defaultCount; ++c) {
            float value = 0.0F;
            if (!r.readRaw(&value, sizeof(value))) {
                return std::unexpected("shader metadata: truncated default values in '" + metaPath.string() + "'");
            }
            if (c < uniform.defaultValue.size()) {
                uniform.defaultValue[c] = value;
            }
            if (offset != 0xFFFFFFFFU && offset + c * 4U + 4U <= effect.params_.size()) {
                if (uniform.isInt) {
                    const int32_t iv = static_cast<int32_t>(value);
                    std::memcpy(effect.params_.data() + offset + c * 4U, &iv, sizeof(iv));
                } else {
                    std::memcpy(effect.params_.data() + offset + c * 4U, &value, sizeof(value));
                }
            }
        }
        std::string hint;
        uint32_t hintLen = 0;
        if (!r.readU32(hintLen)) {
            return std::unexpected("shader metadata: truncated hint in '" + metaPath.string() + "'");
        }
        if (hintLen != 0xFFFFFFFFU) {
            if (r.pos + hintLen > data.size()) {
                return std::unexpected("shader metadata: truncated hint text in '" + metaPath.string() + "'");
            }
            hint.assign(reinterpret_cast<const char*>(data.data() + r.pos), hintLen);
            r.pos += hintLen;
        }
        uniform.hint = std::move(hint);
        effect.uniforms_.push_back(std::move(uniform));
    }
    return {};
}

auto readSpirv(const std::filesystem::path& spvPath) -> std::expected<std::vector<uint32_t>, std::string> {
    std::ifstream in(spvPath, std::ios::binary | std::ios::ate);
    if (!in) {
        return std::unexpected("shader artifact: cannot read '" + spvPath.string() + "'");
    }
    const auto size = static_cast<size_t>(in.tellg());
    if (size == 0 || size % sizeof(uint32_t) != 0) {
        return std::unexpected("shader artifact: malformed SPIR-V '" + spvPath.string() + "'");
    }
    std::vector<uint32_t> code(size / sizeof(uint32_t));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size));
    if (!in.good()) {
        return std::unexpected("shader artifact: failed reading '" + spvPath.string() + "'");
    }
    return code;
}

auto loadReflection(const std::filesystem::path& path, ShaderEffect& effect) -> std::expected<void, std::string> {
    const auto base = artifactStem(path, "reflect");
    const auto metaPath = base.string() + ".bin";
    const std::string command = shellQuote(shadercExecutable()) + " reflect " + shellQuote(path) + " --meta " +
                                shellQuote(metaPath) + " 2>&1";
    const auto [code, output] = runCapture(command);
    if (code != 0) {
        return std::unexpected("shaderc reflect failed for '" + path.string() + "':\n" + output);
    }
    return parseReflection(metaPath, effect);
}

auto compileArtifact(const std::filesystem::path& path, std::string_view hook, bool raster,
                     ShaderEffect& effect, std::string_view wrap = {}, bool bound = false)
    -> std::expected<std::vector<uint32_t>, std::string> {
    std::string tag{hook};
    if (!wrap.empty()) {
        tag += "-";
        tag += wrap;
    }
    if (bound) {
        tag += "-bound";
    }
    const auto base = artifactStem(path, tag);
    const auto spvPath = base.string() + ".spv";
    const auto metaPath = base.string() + ".bin";
    std::string command = shellQuote(shadercExecutable()) + " compile " + shellQuote(path) + " --hook " +
                          std::string{hook} + " --out " + shellQuote(spvPath) + " --meta " + shellQuote(metaPath);
    if (!wrap.empty()) {
        command += " --wrap " + std::string{wrap};
    }
    if (raster) {
        command += " --raster";
    }
    if (bound) {
        command += " --bound";
    }
    command += " 2>&1";
    const auto [code, output] = runCapture(command);
    if (code != 0) {
        return std::unexpected("shaderc compile failed for '" + path.string() + "':\n" + output);
    }
    effect.path_ = path;
    if (auto meta = parseReflection(metaPath, effect); !meta) {
        return std::unexpected(meta.error());
    }
    return readSpirv(spvPath);
}


}

auto ShaderSystem::compileCollectionArtifact(const std::vector<std::filesystem::path>& paths, const std::string_view hook,
                               const bool raster, ShaderEffect& effect, const std::string_view wrap,
                               const bool fallbackVertex) -> std::expected<std::vector<uint32_t>, std::string> {
    std::string tag{hook};
    if (!wrap.empty()) {
        tag += "-";
        tag += wrap;
    }
    tag += "-collection";
    const auto base = artifactStemList(paths, tag, fallbackVertex);
    const auto spvPath = base.string() + ".spv";
    const auto metaPath = base.string() + ".bin";
    std::string command = shellQuote(shadercExecutable()) + " compile " + shellQuote(paths.front()) +
                          " --collection --hook " + std::string{hook} + " --out " + shellQuote(spvPath) +
                          " --meta " + shellQuote(metaPath);
    for (size_t i = 1; i < paths.size(); ++i) {
        command += " --member " + shellQuote(paths[i]);
    }
    if (fallbackVertex) {
        command += " --fallback-vertex";
    }
    if (!wrap.empty()) {
        command += " --wrap " + std::string{wrap};
    }
    if (raster) {
        command += " --raster";
    }
    command += " 2>&1";
    const auto [code, output] = runCapture(command);
    if (code != 0) {
        return std::unexpected("shaderc compile failed for '" + paths.front().string() + "':\n" + output);
    }
    effect.path_ = paths.front();
    if (auto meta = parseReflection(metaPath, effect); !meta) {
        return std::unexpected(meta.error());
    }
    return readSpirv(spvPath);

}

auto ShaderEffect::setParam(const std::string_view name, const float* values, const size_t count) -> bool {
    for (const ShaderUniform& u : uniforms_) {
        if (u.name != name) {
            continue;
        }
        if (count < u.components) {
            return false;
        }
        for (uint32_t c = 0; c < u.components; ++c) {
            if (u.offset + c * 4U + 4U > params_.size()) {
                return false;
            }
            if (u.isInt) {
                const int32_t iv = static_cast<int32_t>(values[c]);
                std::memcpy(params_.data() + u.offset + c * 4U, &iv, sizeof(int32_t));
            } else {
                const float fv = values[c];
                std::memcpy(params_.data() + u.offset + c * 4U, &fv, sizeof(float));
            }
        }
        return true;
    }
    return false;
}

auto ShaderEffect::setParam(const std::string_view name, const float value) -> bool {
    return setParam(name, &value, 1);
}

auto ShaderEffect::setParam(const std::string_view name, const glm::vec2& value) -> bool {
    return setParam(name, &value.x, 2);
}

auto ShaderEffect::setParam(const std::string_view name, const glm::vec3& value) -> bool {
    return setParam(name, &value.x, 3);
}

auto ShaderEffect::setParam(const std::string_view name, const glm::vec4& value) -> bool {
    return setParam(name, &value.x, 4);
}

auto ShaderEffect::getParam(const std::string_view name, float* values, const size_t count) const -> bool {
    for (const ShaderUniform& u : uniforms_) {
        if (u.name != name) {
            continue;
        }
        if (count < u.components) {
            return false;
        }
        for (uint32_t c = 0; c < u.components; ++c) {
            if (u.offset + c * 4U + 4U > params_.size()) {
                return false;
            }
            if (u.isInt) {
                int32_t iv = 0;
                std::memcpy(&iv, params_.data() + u.offset + c * 4U, sizeof(int32_t));
                values[c] = static_cast<float>(iv);
            } else {
                float fv = 0.0F;
                std::memcpy(&fv, params_.data() + u.offset + c * 4U, sizeof(float));
                values[c] = fv;
            }
        }
        return true;
    }
    return false;
}

auto ShaderEffect::setTexture(const std::string_view name, const uint32_t sampledSlot) -> bool {
    for (const ShaderUniform& u : uniforms_) {
        if (u.name != name || !u.isSampler) {
            continue;
        }
        if (u.offset + sizeof(uint32_t) > params_.size()) {
            return false;
        }
        std::memcpy(params_.data() + u.offset, &sampledSlot, sizeof(uint32_t));
        return true;
    }
    return false;
}

auto ShaderEffect::getTexture(const std::string_view name, uint32_t& sampledSlot) const -> bool {
    for (const ShaderUniform& u : uniforms_) {
        if (u.name != name || !u.isSampler) {
            continue;
        }
        if (u.offset + sizeof(uint32_t) > params_.size()) {
            return false;
        }
        std::memcpy(&sampledSlot, params_.data() + u.offset, sizeof(uint32_t));
        return true;
    }
    return false;
}

ShaderSystem::ShaderSystem(const Context& ctx, Bindless& bindless, Visbuffer& visbuffer, Shading& shading)
    : ctx_(&ctx), bindless_(&bindless), visbuffer_(&visbuffer), shading_(&shading) {
    paramSlots_.fill(0xFFFFFFFFU);
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        paramBuffers_[i] = createBuffer(ctx, static_cast<gfx::DeviceSize>(kArtistParamBufferFloats * sizeof(float)),
                                        gfx::BufferUsage::Storage, MemKind::HostSequential);
        paramSlots_[i] = bindless.addHeapBuffer(BufferHeapKind::ArtistParams, paramBuffers_[i]).value_or(0xFFFFFFFFU);
    }
    artistSampler_ = gfx::createSampler(ctx, gfx::SamplerDesc{.magFilter = gfx::Filter::Linear,
                                                              .minFilter = gfx::Filter::Linear,
                                                              .mipmapMode = gfx::MipmapMode::Linear,
                                                              .addressU = gfx::AddressMode::Repeat,
                                                              .addressV = gfx::AddressMode::Repeat,
                                                              .addressW = gfx::AddressMode::Repeat,
                                                              .maxLod = 1000.0F});
    samplerSlot_ = bindless.addSampler(artistSampler_);
    copyPipeline_ = gfx::createComputePipeline(ctx, bindless, gfx::loadShader(ctx, "ldr_copy"), "copyLdr", false);
}

ShaderSystem::ShaderSystem(frame::CreateMode mode) {
    (void)mode;
    paramSlots_.fill(0xFFFFFFFFU);
}

ShaderSystem::~ShaderSystem() {
    clearAll();
    if (bindless_ != nullptr) {
        for (const uint32_t slot : paramSlots_) {
            if (slot != 0xFFFFFFFFU) {
                bindless_->removeHeapBuffer(BufferHeapKind::ArtistParams, slot);
            }
        }
    }
}

auto ShaderSystem::allocateParamBlock() -> std::optional<uint32_t> {
    for (uint32_t block = 0; block < kArtistParamBlocks; ++block) {
        if (!paramBlockUsed_[block]) {
            paramBlockUsed_[block] = true;
            return block;
        }
    }
    return std::nullopt;
}

auto ShaderSystem::allocateMaterialParamBlock() -> std::optional<uint32_t> {
    for (uint32_t block = 1; block < kArtistParamBlocks; ++block) {
        if (!paramBlockUsed_[block]) {
            paramBlockUsed_[block] = true;
            return block;
        }
    }
    return std::nullopt;
}

void ShaderSystem::releaseParamBlock(const ShaderEffect* effect) {
    if (effect == nullptr || effect->paramBlock_ >= kArtistParamBlocks) {
        return;
    }
    paramBlockUsed_[effect->paramBlock_] = false;
}

void ShaderSystem::setCsmShadow(CsmShadow* csm) {
    csmShadow_ = csm;
    if (csmShadow_ == nullptr) {
        return;
    }
    waitIdleForPipelineSwap();
    csmShadow_->clearVertexShader();
    if (ctx_ == nullptr || vertex_ == nullptr) {
        return;
    }
    bool raster = false;
#ifdef BLUTMOND_BACKEND_VULKAN
    raster = !ctx_->features.meshShader;
#endif
    ShaderEffect shadowMeta;
    auto spirv = compileArtifact(vertex_->path_, "shadow", raster, shadowMeta, {}, vertexBound_);
    if (!spirv) {
        std::println(stderr, "vertex shadow shader: {}", spirv.error());
        return;
    }
    const gfx::ShaderModule module = makeModule(*spirv);
    if (!module) {
        return;
    }
    csmShadow_->setVertexShader(*ctx_, *bindless_, module, vertex_.get());
    if (!csmShadow_->hasVertexShader()) {
        std::println(stderr, "vertex shadow shader: failed to create custom shadow pipelines");
    }
}

void ShaderSystem::bindScenePasses(SceneRuntime& scene, View& view) {
    waitIdleForPipelineSwap();
    scene.setShaderSystem(this);
    setCsmShadow(scene.csm());
    reflection_ = view.reflection();
    transparent_ = view.transparent();
    transmittance_ = view.transmittance();
    pgi_ = scene.pgi();
    shadowSun_ = scene.shadow();
    if (!rtAlphaCode_.empty() && material_ != nullptr && ctx_ != nullptr && ctx_->features.rayQuery) {
        if (auto installed = installMaterialRtWrappers(); !installed) {
            std::println(stderr, "shader: {}", installed.error());
        }
    } else if (programs_.empty() && material_ != nullptr && (material_->hasAlpha_ || material_->hasSurface_) &&
               ctx_ != nullptr && ctx_->features.rayQuery) {
        if (auto installed = installAlphaWrappers(material_->path_, material_.get()); !installed) {
            std::println(stderr, "shader: {}", installed.error());
        }
    }
}

auto ShaderSystem::materialProgramHasVertex(const uint32_t slot) const -> bool {
    for (const MaterialProgram& program : programs_) {
        if (program.slot == slot) {
            return program.hasVertex;
        }
    }
    return false;
}

void ShaderSystem::prepareFrame(const uint32_t frameSlot) {
    if (ctx_ == nullptr || bindless_ == nullptr) {
        return;
    }
    if (vertex_ == nullptr && material_ == nullptr && posts_.empty()) {
        return;
    }
    const uint32_t slotIndex = frameSlot % kFramesInFlight;
    const uint32_t slot = paramSlots_[slotIndex];
    if (slot == 0xFFFFFFFFU) {
        return;
    }
    auto* floats = static_cast<float*>(paramBuffers_[slotIndex].mapped);
    size_t usedFloats = 0;
    auto store = [&](const std::shared_ptr<ShaderEffect>& fx) {
        if (fx == nullptr) {
            return;
        }
        fx->paramSlot_ = slot;
        const auto bytes = fx->paramBytes();
        const size_t offsetFloats = fx->paramOffsetFloats();
        const size_t countFloats = bytes.size() / sizeof(float);
        if (offsetFloats + countFloats > kArtistParamBufferFloats) {
            return;
        }
        if (!bytes.empty()) {
            std::memcpy(floats + offsetFloats, bytes.data(), bytes.size());
        }
        usedFloats = std::max(usedFloats, offsetFloats + countFloats);
    };
    store(vertex_);
    for (const auto& program : programs_) {
        store(program.base);
    }
    if (programs_.empty()) {
        store(material_);
    }
    for (const auto& instance : materialInstances_) {
        store(instance);
    }
    for (const auto& post : posts_) {
        store(post);
    }
    if (usedFloats == 0) {
        return;
    }
    flushBuffer(*ctx_, paramBuffers_[slotIndex], 0, static_cast<gfx::DeviceSize>(usedFloats * sizeof(float)));
}

auto ShaderSystem::makeModule(const std::vector<uint32_t>& spirv) -> gfx::ShaderModule {
    if (ctx_ == nullptr) {
        return {};
    }
    return gfx::createShaderModule(*ctx_, spirv);
}

void ShaderSystem::waitIdleForPipelineSwap() {
    if (ctx_ != nullptr) {
        gfx::waitIdle(*ctx_);
    }
}

auto ShaderSystem::compileRtAlphaModules(const std::filesystem::path& path,
                                           std::vector<std::pair<std::string, std::vector<uint32_t>>>& out)
    -> std::expected<void, std::string> {
    static constexpr std::array<std::string_view, 5> kWraps{
        "reflection", "pgi_trace", "forward_glass", "shadow_sun", "shadow_transmittance"};
    ShaderEffect meta;
    if (auto loaded = loadReflection(path, meta); !loaded) {
        return std::unexpected(loaded.error());
    }
    out.clear();
    out.reserve(kWraps.size());
    for (const std::string_view wrap : kWraps) {
        const bool surfaceCapable = wrap == "reflection" || wrap == "pgi_trace" || wrap == "forward_glass";
        std::string hook;
        if (meta.hasSurface_ && surfaceCapable) {
            hook = "surface";
        } else if (meta.hasAlpha_) {
            hook = "alpha";
        } else {
            continue;
        }
        ShaderEffect outMeta;
        auto spirv = compileArtifact(path, hook, false, outMeta, wrap);
        if (!spirv) {
            return std::unexpected(spirv.error());
        }
        out.emplace_back(std::string{wrap}, std::move(*spirv));
    }
    return {};
}

auto ShaderSystem::compileRtCollection(const std::vector<std::filesystem::path>& paths, const bool fallbackVertex,
                                        std::vector<std::pair<std::string, std::vector<uint32_t>>>& out)
    -> std::expected<void, std::string> {
    static constexpr std::array<std::string_view, 5> kWraps{
        "reflection", "pgi_trace", "forward_glass", "shadow_sun", "shadow_transmittance"};
    bool anySurface = false;
    bool anyAlpha = false;
    for (const auto& path : paths) {
        ShaderEffect meta;
        if (auto loaded = loadReflection(path, meta); !loaded) {
            return std::unexpected(loaded.error());
        }
        anySurface = anySurface || meta.hasSurface_;
        anyAlpha = anyAlpha || meta.hasAlpha_;
    }
    out.clear();
    out.reserve(kWraps.size());
    for (const std::string_view wrap : kWraps) {
        const bool surfaceCapable = wrap == "reflection" || wrap == "pgi_trace" || wrap == "forward_glass";
        std::string hook;
        if (anySurface && surfaceCapable) {
            hook = "surface";
        } else if (anyAlpha) {
            hook = "alpha";
        } else {
            continue;
        }
        ShaderEffect outMeta;
        auto spirv = compileCollectionArtifact(paths, hook, false, outMeta, wrap, fallbackVertex);
        if (!spirv) {
            return std::unexpected(spirv.error());
        }
        out.emplace_back(std::string{wrap}, std::move(*spirv));
    }
    return {};
}

auto ShaderSystem::installMaterialRtWrappers() -> std::expected<void, std::string> {
    if (rtAlphaCode_.empty()) {
        return {};
    }
    return installRtAlphaModules(rtAlphaCode_, material_.get());
}

auto ShaderSystem::installRtAlphaModules(
    const std::vector<std::pair<std::string, std::vector<uint32_t>>>& modules, const ShaderEffect* effect)
    -> std::expected<void, std::string> {
    if (ctx_ == nullptr || bindless_ == nullptr) {
        return {};
    }
    waitIdleForPipelineSwap();
    std::vector<gfx::ShaderModule> created;
    created.reserve(modules.size());
    for (const auto& [wrap, spirv] : modules) {
        (void)wrap;
        const gfx::ShaderModule module = makeModule(spirv);
        if (!module) {
            return std::unexpected("runtime shaders are not supported by this GPU backend");
        }
        created.push_back(module);
    }
    for (size_t i = 0; i < modules.size(); ++i) {
        const std::string& wrap = modules[i].first;
        const gfx::ShaderModule& module = created[i];
        bool ok = true;
        if (wrap == "reflection" && reflection_ != nullptr) {
            ok = reflection_->setMaterialShader(*ctx_, *bindless_, module, effect);
        } else if (wrap == "pgi_trace" && pgi_ != nullptr) {
            ok = pgi_->setMaterialShader(*ctx_, *bindless_, module, effect);
        } else if (wrap == "forward_glass" && transparent_ != nullptr) {
            ok = transparent_->setMaterialShader(*ctx_, *bindless_, module, effect);
        } else if (wrap == "shadow_sun" && shadowSun_ != nullptr) {
            ok = shadowSun_->setMaterialShader(*ctx_, *bindless_, module, effect);
        } else if (wrap == "shadow_transmittance" && transmittance_ != nullptr) {
            ok = transmittance_->setMaterialShader(*ctx_, *bindless_, module, effect);
        }
        if (!ok) {
            return std::unexpected("failed to create the custom alpha " + wrap + " pipeline");
        }
    }
    return {};
}

auto ShaderSystem::installAlphaWrappers(const std::filesystem::path& path, const ShaderEffect* effect)
    -> std::expected<void, std::string> {
    if (ctx_ == nullptr) {
        return {};
    }
    std::vector<std::pair<std::string, std::vector<uint32_t>>> modules;
    if (auto compiled = compileRtAlphaModules(path, modules); !compiled) {
        return std::unexpected(compiled.error());
    }
    return installRtAlphaModules(modules, effect);
}

void ShaderSystem::clearRtMaterialPasses() {
    waitIdleForPipelineSwap();
    if (reflection_ != nullptr) {
        reflection_->clearMaterialShader();
    }
    if (pgi_ != nullptr) {
        pgi_->clearMaterialShader();
    }
    if (transparent_ != nullptr) {
        transparent_->clearMaterialShader();
    }
    if (shadowSun_ != nullptr) {
        shadowSun_->clearMaterialShader();
    }
    if (transmittance_ != nullptr) {
        transmittance_->clearMaterialShader();
    }
}

auto ShaderSystem::compileForHook(const std::filesystem::path& path, const ShaderType type, const bool wantVertex,
                                  const bool wantSurface, const bool bound)
    -> std::expected<std::shared_ptr<ShaderEffect>, std::string> {
    waitIdleForPipelineSwap();
    auto effect = std::make_shared<ShaderEffect>();
    const bool post = type == ShaderType::Post;
    bool raster = false;
    if (!post && ctx_ != nullptr) {
#ifdef BLUTMOND_BACKEND_VULKAN
        if (wantVertex && !ctx_->features.meshShader) {
            raster = true;
        }
        if (wantSurface && !ctx_->features.rayQuery) {
            raster = true;
        }
#endif
    }
    effect->path_ = path;
    effect->name_ = path.stem().string();
    effect->samplerSlot_ = samplerSlot_;
    auto finish = [&](const bool materialBlock = false)
        -> std::expected<std::shared_ptr<ShaderEffect>, std::string> {
        auto block = materialBlock ? allocateMaterialParamBlock() : allocateParamBlock();
        if (!block) {
            return std::unexpected(path.string() + ": artist parameter block pool is full");
        }
        effect->paramBlock_ = *block;
        return effect;
    };
    if (wantSurface) {
        ShaderEffect meta;
        if (auto loaded = loadReflection(path, meta); !loaded) {
            return std::unexpected(loaded.error());
        }
        if (meta.type_ != ShaderType::Spatial) {
            return std::unexpected(path.string() + ": expected shader_type spatial");
        }
        if (!meta.hasSurface_ && !meta.hasAlpha_) {
            return std::unexpected(path.string() + ": spatial shader has no surface(...) or alpha(...) hook");
        }
        std::vector<uint32_t> surfaceSpirv;
        if (meta.hasSurface_) {
            auto spirv = compileArtifact(path, "surface", raster, *effect);
            if (!spirv) {
                return std::unexpected(spirv.error());
            }
            surfaceSpirv = std::move(*spirv);
        }
        std::vector<uint32_t> alphaSpirv;
        std::vector<uint32_t> shadeAlphaSpirv;
        std::vector<std::pair<std::string, std::vector<uint32_t>>> rtModules;
        if (meta.hasAlpha_) {
            bool alphaRaster = false;
#ifdef BLUTMOND_BACKEND_VULKAN
            alphaRaster = ctx_ != nullptr && !ctx_->features.meshShader;
#endif
            ShaderEffect alphaMeta;
            auto spirv = compileArtifact(path, "alpha", alphaRaster, alphaMeta);
            if (!spirv) {
                return std::unexpected(spirv.error());
            }
            alphaSpirv = std::move(*spirv);
            if (!meta.hasSurface_) {
                ShaderEffect shadeMeta;
                auto shadeSpirv = compileArtifact(path, "alpha", false, shadeMeta, "shade_opaque");
                if (!shadeSpirv) {
                    return std::unexpected(shadeSpirv.error());
                }
                shadeAlphaSpirv = std::move(*shadeSpirv);
                *effect = std::move(alphaMeta);
                effect->path_ = path;
                effect->name_ = path.stem().string();
                effect->samplerSlot_ = samplerSlot_;
            }
        }
        if (ctx_ == nullptr || ctx_->features.rayQuery) {
            if (auto compiled = compileRtAlphaModules(path, rtModules); !compiled) {
                return std::unexpected(compiled.error());
            }
        }
        if (ctx_ != nullptr && meta.hasAlpha_ && vertex_ != nullptr && vertex_->path_ != path) {
            return std::unexpected(path.string() +
                                   ": alpha(...) requires vertex(...) and alpha(...) in the same shader file");
        }
        if (ctx_ == nullptr) {
            return finish();
        }
        if (meta.hasSurface_ || !shadeAlphaSpirv.empty()) {
            const std::vector<uint32_t>& code = meta.hasSurface_ ? surfaceSpirv : shadeAlphaSpirv;
            const gfx::ShaderModule module = makeModule(code);
            if (!module) {
                return std::unexpected(path.string() + ": runtime shaders are not supported by this GPU backend");
            }
            shading_->setMaterialShader(*ctx_, *bindless_, module, effect.get());
            if (!shading_->hasMaterialShader()) {
                return std::unexpected(path.string() + ": failed to create the custom material pipeline");
            }
        }
        if (meta.hasAlpha_) {
            const gfx::ShaderModule module = makeModule(alphaSpirv);
            if (!module) {
                return std::unexpected(path.string() + ": runtime shaders are not supported by this GPU backend");
            }
            visbuffer_->setAlphaShader(*ctx_, *bindless_, module, effect.get());
            if (!visbuffer_->hasAlphaShader()) {
                return std::unexpected(path.string() + ": failed to create the custom alpha pipeline");
            }
        }
        if (!rtModules.empty()) {
            if (auto installed = installRtAlphaModules(rtModules, effect.get()); !installed) {
                return std::unexpected(installed.error());
            }
        }
        return finish(true);
    }
    if (wantVertex && type == ShaderType::Spatial) {
        const std::string_view hook = "vertex";
        auto spirv = compileArtifact(path, hook, raster, *effect, {}, bound);
        if (!spirv) {
            return std::unexpected(spirv.error());
        }
        if (!effect->hasVertex_) {
            return std::unexpected(path.string() + ": spatial shader has no vertex(...) hook");
        }
        if (ctx_ == nullptr) {
            return finish();
        }
        if (csmShadow_ != nullptr) {
            ShaderEffect shadowMeta;
            auto shadowSpirv = compileArtifact(path, "shadow", raster, shadowMeta, {}, bound);
            if (!shadowSpirv) {
                return std::unexpected(shadowSpirv.error());
            }
            const gfx::ShaderModule shadowModule = makeModule(*shadowSpirv);
            if (!shadowModule) {
                return std::unexpected(path.string() + ": runtime shadow shaders are not supported by this GPU backend");
            }
            csmShadow_->setVertexShader(*ctx_, *bindless_, shadowModule, effect.get());
            if (!csmShadow_->hasVertexShader()) {
                return std::unexpected(path.string() + ": failed to create the custom vertex shadow pipelines");
            }
        }
        const gfx::ShaderModule module = makeModule(*spirv);
        if (!module) {
            return std::unexpected(path.string() + ": runtime shaders are not supported by this GPU backend");
        }
        visbuffer_->setVertexShader(*ctx_, *bindless_, module, effect.get());
        if (!visbuffer_->hasVertexShader()) {
            return std::unexpected(path.string() + ": failed to create the custom vertex pipelines");
        }
        return finish();
    }
    const std::string_view hook = post ? "post" : "surface";
    auto spirv = compileArtifact(path, hook, raster, *effect);
    if (!spirv) {
        return std::unexpected(spirv.error());
    }
    if (post) {
        if (!effect->hasPost_) {
            return std::unexpected(path.string() + ": shader has no post_process hook");
        }
        if (ctx_ != nullptr) {
            const gfx::ShaderModule module = makeModule(*spirv);
            if (!module) {
                return std::unexpected(path.string() + ": runtime shaders are not supported by this GPU backend");
            }
            effect->postPipeline_ = gfx::createComputePipeline(*ctx_, *bindless_, module, "bmPostProcess", false);
            if (!effect->postPipeline_) {
                return std::unexpected(path.string() + ": failed to create post-process pipeline");
            }
        }
        return finish();
    }
    return std::unexpected(path.string() + ": invalid shader hook request");
}

auto ShaderSystem::addPostShader(const std::filesystem::path& path, std::string name)
    -> std::expected<ShaderEffect*, std::string> {
    auto result = compileForHook(path, ShaderType::Post, false, false);
    if (!result) {
        return std::unexpected(result.error());
    }
    std::shared_ptr<ShaderEffect> effect = std::move(*result);
    if (!name.empty()) {
        effect->name_ = std::move(name);
    }
    posts_.push_back(effect);
    ++revision_;
    return effect.get();
}

auto ShaderSystem::setSpatialShader(const std::filesystem::path& path)
    -> std::expected<ShaderEffect*, std::string> {
    ShaderEffect meta;
    if (auto loaded = loadReflection(path, meta); !loaded) {
        return std::unexpected(loaded.error());
    }
    if (meta.type_ != ShaderType::Spatial) {
        return std::unexpected(path.string() + ": expected shader_type spatial");
    }
    if (!meta.hasVertex_ && !meta.hasSurface_ && !meta.hasAlpha_) {
        return std::unexpected(path.string() + ": spatial shader must define vertex(...), surface(...) and/or alpha(...)");
    }
    std::shared_ptr<ShaderEffect> vertex;
    std::shared_ptr<ShaderEffect> surface;
    if (meta.hasVertex_) {
        clearVertexShader();
        auto result = compileForHook(path, ShaderType::Spatial, true, false);
        if (!result) {
            return std::unexpected(result.error());
        }
        vertex = std::move(*result);
    }
    if (meta.hasSurface_ || meta.hasAlpha_) {
        auto result = compileForHook(path, ShaderType::Spatial, false, true);
        if (!result) {
            if (vertex) {
                clearVertexShader();
            }
            return std::unexpected(result.error());
        }
        surface = std::move(*result);
    }
    if (vertex) {
        vertex_ = std::move(vertex);
    }
    if (surface) {
        const ShaderEffect* const old = material_.get();
        const bool hadAlpha = old != nullptr && old->hasAlpha_;
        for (const auto& instance : materialInstances_) {
            releaseParamBlock(instance.get());
        }
        materialInstances_.clear();
        releaseParamBlock(old);
        material_ = std::move(surface);
        if (hadAlpha && !material_->hasAlpha_) {
            if (visbuffer_ != nullptr && visbuffer_->alphaEffect() == old) {
                visbuffer_->clearAlphaShader();
            }
            clearRtMaterialPasses();
        }
    }
    ++revision_;
    return (material_ ? material_ : vertex_).get();
}

auto ShaderSystem::materialProgramEffect(const std::filesystem::path& path) -> ShaderEffect* {
    const size_t index = programIndexForPath(path);
    if (index >= programs_.size()) {
        return nullptr;
    }
    return programs_[index].base.get();
}

auto ShaderSystem::hasMaterialAlpha() const -> bool {
    for (const auto& program : programs_) {
        if (program.hasAlpha) {
            return true;
        }
    }
    return material_ != nullptr && material_->hasAlpha_;
}

auto ShaderSystem::programIndexForPath(const std::filesystem::path& path) const -> size_t {
    if (path.empty()) {
        return programs_.empty() ? 0 : 0;
    }
    for (size_t i = 0; i < programs_.size(); ++i) {
        if (programs_[i].path == path) {
            return i;
        }
    }
    return programs_.size();
}

auto ShaderSystem::setMaterialPrograms(const std::vector<std::filesystem::path>& inputPaths)
    -> std::expected<void, std::string> {
    waitIdleForPipelineSwap();
    std::vector<std::filesystem::path> paths;
    for (const auto& path : inputPaths) {
        if (path.empty()) {
            continue;
        }
        if (std::find(paths.begin(), paths.end(), path) == paths.end()) {
            paths.push_back(path);
        }
    }
    if (paths.empty()) {
        clearMaterialShader();
        return {};
    }
    constexpr size_t kMaxPrograms = 32;
    if (paths.size() > kMaxPrograms) {
        return std::unexpected("too many material shader programs (max 32)");
    }
    std::vector<ShaderEffect> metas(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        auto loaded = loadReflection(paths[i], metas[i]);
        if (!loaded) {
            return std::unexpected(loaded.error());
        }
        if (metas[i].type_ != ShaderType::Spatial) {
            return std::unexpected(paths[i].string() + ": expected shader_type spatial");
        }
        if (!metas[i].hasVertex_ && !metas[i].hasSurface_ && !metas[i].hasAlpha_) {
            return std::unexpected(paths[i].string() +
                                   ": spatial shader must define vertex(...), surface(...) and/or alpha(...)");
        }
    }
    bool fallbackVertex = false;
    if (vertex_ != nullptr) {
        const bool sameAsProgram = std::find(paths.begin(), paths.end(), vertex_->path_) != paths.end();
        if (!sameAsProgram && vertex_->hasVertex_) {
            fallbackVertex = true;
        }
    }
    std::vector<std::filesystem::path> compilePaths = paths;
    if (fallbackVertex) {
        compilePaths.push_back(vertex_->path_);
    }
    bool anySurface = false;
    bool anyAlpha = false;
    bool anyVertex = fallbackVertex;
    for (const auto& meta : metas) {
        anySurface = anySurface || meta.hasSurface_;
        anyAlpha = anyAlpha || meta.hasAlpha_;
        anyVertex = anyVertex || meta.hasVertex_;
    }
    const bool meshShader = ctx_ != nullptr && ctx_->features.meshShader;
    const bool rayQuery = ctx_ != nullptr && ctx_->features.rayQuery;
    ShaderEffect tmpMeta;
    std::vector<uint32_t> surfaceSpirv;
    std::vector<uint32_t> alphaSpirv;
    std::vector<uint32_t> vertexSpirv;
    std::vector<uint32_t> shadowSpirv;
    if (anySurface) {
        const bool raster = ctx_ != nullptr && !rayQuery;
        auto r = compileCollectionArtifact(compilePaths, "surface", raster, tmpMeta, {}, fallbackVertex);
        if (!r) {
            return std::unexpected(r.error());
        }
        surfaceSpirv = std::move(*r);
    }
    if (anyAlpha) {
        const bool raster = ctx_ != nullptr && !meshShader;
        auto r = compileCollectionArtifact(compilePaths, "alpha", raster, tmpMeta, {}, fallbackVertex);
        if (!r) {
            return std::unexpected(r.error());
        }
        alphaSpirv = std::move(*r);
    }
    std::vector<uint32_t> displaceSpirv;
    if (anyVertex) {
        const bool raster = ctx_ != nullptr && !meshShader;
        auto vr = compileCollectionArtifact(compilePaths, "vertex", raster, tmpMeta, {}, fallbackVertex);
        if (!vr) {
            return std::unexpected(vr.error());
        }
        vertexSpirv = std::move(*vr);
        auto sr = compileCollectionArtifact(compilePaths, "shadow", raster, tmpMeta, {}, fallbackVertex);
        if (!sr) {
            return std::unexpected(sr.error());
        }
        shadowSpirv = std::move(*sr);
        auto dr = compileCollectionArtifact(compilePaths, "vertex", false, tmpMeta, "displace", fallbackVertex);
        if (!dr) {
            return std::unexpected(dr.error());
        }
        displaceSpirv = std::move(*dr);
    }
    std::vector<std::pair<std::string, std::vector<uint32_t>>> rtCode;
    if ((anyAlpha || anySurface) && (ctx_ == nullptr || rayQuery)) {
        auto rt = compileRtCollection(compilePaths, fallbackVertex, rtCode);
        if (!rt) {
            return std::unexpected(rt.error());
        }
    }
    if (ctx_ == nullptr) {
        std::vector<MaterialProgram> newPrograms;
        std::vector<std::shared_ptr<ShaderEffect>> created;
        for (size_t i = 0; i < paths.size(); ++i) {
            auto base = std::make_shared<ShaderEffect>();
            base->path_ = paths[i];
            base->name_ = paths[i].stem().string();
            base->type_ = ShaderType::Spatial;
            base->hasVertex_ = metas[i].hasVertex_;
            base->hasSurface_ = metas[i].hasSurface_;
            base->hasPost_ = metas[i].hasPost_;
            base->hasAlpha_ = metas[i].hasAlpha_;
            base->renderModes_ = metas[i].renderModes_;
            base->paramSize_ = metas[i].paramSize_;
            base->maxParamBytes_ = metas[i].maxParamBytes_;
            base->uniforms_ = metas[i].uniforms_;
            base->features_ = metas[i].features_;
            base->params_ = metas[i].params_;
            base->samplerSlot_ = samplerSlot_;
            base->programSlot_ = static_cast<uint32_t>(i);
            auto block = allocateMaterialParamBlock();
            if (!block) {
                for (const auto& fx : created) {
                    releaseParamBlock(fx.get());
                }
                return std::unexpected(paths[i].string() + ": artist parameter block pool is full");
            }
            base->paramBlock_ = *block;
            created.push_back(base);
            newPrograms.push_back(MaterialProgram{paths[i], base, static_cast<uint32_t>(i), metas[i].hasVertex_,
                                                   metas[i].hasSurface_, metas[i].hasAlpha_});
        }
        for (const auto& program : programs_) {
            releaseParamBlock(program.base.get());
        }
        for (const auto& instance : materialInstances_) {
            releaseParamBlock(instance.get());
        }
        materialInstances_.clear();
        programs_ = std::move(newPrograms);
        material_ = programs_.front().base;
        rtAlphaCode_ = std::move(rtCode);
        materialFallback_ = fallbackVertex;
        ++revision_;
        return {};
    }
    gfx::ShaderModule surfaceModule{};
    gfx::ShaderModule alphaModule{};
    gfx::ShaderModule vertexModule{};
    gfx::ShaderModule shadowModule{};
    if (anySurface) {
        surfaceModule = makeModule(surfaceSpirv);
        if (!surfaceModule) {
            return std::unexpected(paths.front().string() + ": runtime shaders are not supported by this GPU backend");
        }
    }
    if (anyAlpha) {
        alphaModule = makeModule(alphaSpirv);
        if (!alphaModule) {
            return std::unexpected(paths.front().string() + ": runtime shaders are not supported by this GPU backend");
        }
    }
    gfx::Pipeline newDisplacePipeline{};
    if (anyVertex) {
        vertexModule = makeModule(vertexSpirv);
        if (!vertexModule) {
            return std::unexpected(paths.front().string() + ": runtime shaders are not supported by this GPU backend");
        }
        shadowModule = makeModule(shadowSpirv);
        if (!shadowModule) {
            return std::unexpected(paths.front().string() + ": runtime shadow shaders are not supported by this GPU backend");
        }
        const gfx::ShaderModule displaceModule = makeModule(displaceSpirv);
        if (!displaceModule) {
            return std::unexpected(paths.front().string() + ": runtime displacement shaders are not supported by this GPU backend");
        }
        newDisplacePipeline = gfx::createComputePipeline(*ctx_, *bindless_, displaceModule, "displaceMain", false);
        if (!newDisplacePipeline) {
            return std::unexpected(paths.front().string() + ": failed to create the displacement compute pipeline");
        }
    }
    std::vector<MaterialProgram> newPrograms;
    newPrograms.reserve(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        auto base = std::make_shared<ShaderEffect>();
        base->path_ = paths[i];
        base->name_ = paths[i].stem().string();
        base->type_ = ShaderType::Spatial;
        base->hasVertex_ = metas[i].hasVertex_;
        base->hasSurface_ = metas[i].hasSurface_;
        base->hasPost_ = metas[i].hasPost_;
        base->hasAlpha_ = metas[i].hasAlpha_;
        base->paramSize_ = metas[i].paramSize_;
        base->maxParamBytes_ = metas[i].maxParamBytes_;
        base->uniforms_ = metas[i].uniforms_;
        base->params_ = metas[i].params_;
        base->samplerSlot_ = samplerSlot_;
        base->programSlot_ = static_cast<uint32_t>(i);
        auto block = allocateMaterialParamBlock();
        if (!block) {
            for (const auto& program : newPrograms) {
                releaseParamBlock(program.base.get());
            }
            return std::unexpected(paths[i].string() + ": artist parameter block pool is full");
        }
        base->paramBlock_ = *block;
        newPrograms.push_back(MaterialProgram{paths[i], base, static_cast<uint32_t>(i), metas[i].hasVertex_,
                                               metas[i].hasSurface_, metas[i].hasAlpha_});
    }
    auto commit = [&]() {
        for (const auto& program : programs_) {
            releaseParamBlock(program.base.get());
        }
        for (const auto& instance : materialInstances_) {
            releaseParamBlock(instance.get());
        }
        materialInstances_.clear();
        programs_ = std::move(newPrograms);
        material_ = programs_.front().base;
        rtAlphaCode_ = std::move(rtCode);
        displacePipeline_ = std::move(newDisplacePipeline);
        materialFallback_ = fallbackVertex;
        ++revision_;
    };
    auto discardNew = [&]() {
        for (const auto& program : newPrograms) {
            releaseParamBlock(program.base.get());
        }
    };
    ShaderEffect* const pushEffect = fallbackVertex ? vertex_.get() : newPrograms.front().base.get();
    bool installedAny = false;
    std::string error;
    if (anySurface) {
        shading_->setMaterialShader(*ctx_, *bindless_, surfaceModule, newPrograms.front().base.get());
        installedAny = true;
        if (!shading_->hasMaterialShader()) {
            error = paths.front().string() + ": failed to create the custom material pipeline";
        }
    } else if (shading_->hasMaterialShader()) {
        shading_->clearMaterialShader();
    }
    if (error.empty()) {
        if (anyAlpha) {
            visbuffer_->setAlphaShader(*ctx_, *bindless_, alphaModule, newPrograms.front().base.get());
            installedAny = true;
            if (!visbuffer_->hasAlphaShader()) {
                error = paths.front().string() + ": failed to create the custom alpha pipeline";
            }
        } else if (visbuffer_->hasAlphaShader()) {
            visbuffer_->clearAlphaShader();
        }
    }
    if (error.empty()) {
        if (anyVertex) {
            visbuffer_->setVertexShader(*ctx_, *bindless_, vertexModule, pushEffect);
            installedAny = true;
            if (!visbuffer_->hasVertexShader()) {
                error = paths.front().string() + ": failed to create the custom vertex pipelines";
            }
        } else if (visbuffer_->hasVertexShader()) {
            visbuffer_->clearVertexShader();
        }
    }
    if (error.empty() && csmShadow_ != nullptr) {
        if (anyVertex) {
            csmShadow_->setVertexShader(*ctx_, *bindless_, shadowModule, pushEffect);
            installedAny = true;
            if (!csmShadow_->hasVertexShader()) {
                error = paths.front().string() + ": failed to create the custom vertex shadow pipelines";
            }
        } else if (csmShadow_->hasVertexShader()) {
            csmShadow_->clearVertexShader();
        }
    }
    if (error.empty()) {
        if (!rtCode.empty()) {
            if (reflection_ != nullptr || pgi_ != nullptr || transparent_ != nullptr ||
                shadowSun_ != nullptr || transmittance_ != nullptr) {
                auto installed = installRtAlphaModules(rtCode, newPrograms.front().base.get());
                if (!installed) {
                    error = installed.error();
                }
            }
        } else if (!anyAlpha && !anySurface) {
            clearRtMaterialPasses();
        }
    }
    if (!error.empty()) {
        if (installedAny) {
            commit();
        } else {
            discardNew();
        }
        return std::unexpected(error);
    }
    commit();
    return {};
}

auto ShaderSystem::setVertexShader(const std::filesystem::path& path, const bool bound)
    -> std::expected<ShaderEffect*, std::string> {
    if (!programs_.empty() && !bound) {
        ShaderEffect meta;
        auto loaded = loadReflection(path, meta);
        if (!loaded) {
            return std::unexpected(loaded.error());
        }
        if (meta.type_ != ShaderType::Spatial || !meta.hasVertex_) {
            return std::unexpected(path.string() + ": spatial shader has no vertex(...) hook");
        }
        auto effect = std::make_shared<ShaderEffect>();
        effect->path_ = path;
        effect->name_ = path.stem().string();
        effect->type_ = ShaderType::Spatial;
        effect->hasVertex_ = meta.hasVertex_;
        effect->hasSurface_ = meta.hasSurface_;
        effect->hasPost_ = meta.hasPost_;
        effect->hasAlpha_ = meta.hasAlpha_;
        effect->renderModes_ = meta.renderModes_;
        effect->paramSize_ = meta.paramSize_;
        effect->maxParamBytes_ = meta.maxParamBytes_;
        effect->uniforms_ = meta.uniforms_;
        effect->features_ = meta.features_;
        effect->params_ = meta.params_;
        effect->samplerSlot_ = samplerSlot_;
        effect->programSlot_ = 0;
        auto block = allocateParamBlock();
        if (!block) {
            return std::unexpected(path.string() + ": artist parameter block pool is full");
        }
        effect->paramBlock_ = *block;
        releaseParamBlock(vertex_.get());
        vertex_ = std::move(effect);
        vertexBound_ = false;
        ++revision_;
        return vertex_.get();
    }
    auto result = compileForHook(path, ShaderType::Spatial, true, false, bound);
    if (!result) {
        return std::unexpected(result.error());
    }
    const bool wasBound = vertexBound_;
    releaseParamBlock(vertex_.get());
    vertex_ = std::move(*result);
    vertexBound_ = bound;
    ++revision_;
    if (csmShadow_ != nullptr && (bound != wasBound || vertex_ != nullptr)) {
        setCsmShadow(csmShadow_);
    }
    return vertex_.get();
}

auto ShaderSystem::setMaterialShader(const std::filesystem::path& path)
    -> std::expected<ShaderEffect*, std::string> {
    if (auto r = setMaterialPrograms({path}); !r) {
        return std::unexpected(r.error());
    }
    return material_.get();
}

auto ShaderSystem::createMaterialInstance(const std::filesystem::path& path)
    -> std::expected<ShaderEffect*, std::string> {
    if (programs_.empty()) {
        return std::unexpected("no active material shader program");
    }
    const size_t index = programIndexForPath(path);
    if (index >= programs_.size()) {
        return std::unexpected(path.string() + ": material shader program is not active");
    }
    const MaterialProgram& program = programs_[index];
    auto instance = std::make_shared<ShaderEffect>();
    instance->name_ = program.base->name_;
    instance->path_ = program.base->path_;
    instance->type_ = ShaderType::Spatial;
    instance->hasVertex_ = program.hasVertex;
    instance->hasSurface_ = program.hasSurface;
    instance->hasPost_ = program.base->hasPost_;
    instance->hasAlpha_ = program.hasAlpha;
    instance->renderModes_ = program.base->renderModes_;
    instance->paramSize_ = program.base->paramSize_;
    instance->maxParamBytes_ = program.base->maxParamBytes_;
    instance->uniforms_ = program.base->uniforms_;
    instance->features_ = program.base->features_;
    instance->params_ = program.base->params_;
    instance->samplerSlot_ = samplerSlot_;
    instance->programSlot_ = program.slot;
    auto block = allocateMaterialParamBlock();
    if (!block) {
        return std::unexpected(program.path.string() + ": artist parameter block pool is full");
    }
    instance->paramBlock_ = *block;
    materialInstances_.push_back(instance);
    ++revision_;
    return instance.get();
}

void ShaderSystem::clearPostShaders() {
    waitIdleForPipelineSwap();
    for (const auto& post : posts_) {
        releaseParamBlock(post.get());
    }
    posts_.clear();
    ++revision_;
}

void ShaderSystem::clearVertexShader() {
    waitIdleForPipelineSwap();
    if (visbuffer_ != nullptr) {
        visbuffer_->clearVertexShader();
    }
    if (csmShadow_ != nullptr) {
        csmShadow_->clearVertexShader();
    }
    releaseParamBlock(vertex_.get());
    vertex_.reset();
    vertexBound_ = false;
    ++revision_;
}

void ShaderSystem::clearMaterialShader() {
    waitIdleForPipelineSwap();
    if (shading_ != nullptr) {
        shading_->clearMaterialShader();
    }
    if (visbuffer_ != nullptr && visbuffer_->hasAlphaShader()) {
        visbuffer_->clearAlphaShader();
    }
    clearRtMaterialPasses();
    for (const auto& instance : materialInstances_) {
        releaseParamBlock(instance.get());
    }
    materialInstances_.clear();
    const bool hadPrograms = !programs_.empty();
    for (const auto& program : programs_) {
        releaseParamBlock(program.base.get());
    }
    programs_.clear();
    rtAlphaCode_.clear();
    displacePipeline_ = {};
    if (material_ != nullptr && !hadPrograms) {
        releaseParamBlock(material_.get());
    }
    material_.reset();
    materialFallback_ = false;
    ++revision_;
}

void ShaderSystem::clearAll() {
    clearPostShaders();
    clearVertexShader();
    clearMaterialShader();
    paramBlockUsed_.fill(false);
}

auto ShaderSystem::findPost(const std::string_view name) const -> ShaderEffect* {
    for (const auto& effect : posts_) {
        if (effect->name_ == name) {
            return effect.get();
        }
    }
    return nullptr;
}

void ShaderSystem::recordPostPasses(rg::RenderGraph& graph, const rg::TextureHandle ldr,
                                     const DeviceRef<GlobalData> globals, const gfx::Extent2D extent) const {
    if (posts_.empty() || ctx_ == nullptr) {
        return;
    }
    struct PostParams {
        rg::TexRead input;
        rg::TexWrite output;
        void visit(rg::PassUsageVisitor& v) const {
            input.visit(v);
            output.visit(v);
        }
    };
    struct CopyParams {
        rg::TexRead input;
        rg::TexWrite output;
        void visit(rg::PassUsageVisitor& v) const {
            input.visit(v);
            output.visit(v);
        }
    };
    const auto makeDesc = [&]() {
        return rg::TextureDesc{.size = rg::SizeSpec::absolute(extent.width, extent.height),
                               .format = gfx::Format::R8G8B8A8Unorm,
                               .mipLevels = 1,
                               .arrayLayers = 1,
                               .usage = gfx::ImageUsage::Sampled | gfx::ImageUsage::Storage};
    };
    rg::TextureHandle tempA{};
    rg::TextureHandle tempB{};
    if (posts_.size() == 1) {
        tempA = graph.createTexture(makeDesc(), "artist_post.tmp");
    } else {
        tempA = graph.createTexture(makeDesc(), "artist_post.a");
        tempB = graph.createTexture(makeDesc(), "artist_post.b");
    }
    rg::TextureHandle input = ldr;
    for (size_t i = 0; i < posts_.size(); ++i) {
        ShaderEffect* const fx = posts_[i].get();
        const bool last = i + 1 == posts_.size();
        rg::TextureHandle output = ldr;
        if (!last) {
            output = (i % 2 == 0) ? tempA : tempB;
        } else if (posts_.size() == 1) {
            output = tempA;
        }
        const std::string passName = "artist_post_" + fx->name_;
        graph.addPass<PostParams>(
            passName, rg::PassKind::Compute,
            PostParams{.input = rg::sampled(input), .output = rg::storageWrite(output)},
            [fx, input, output, globals, extent](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
                const DeviceRef<GlobalData> globalsAddress = rt != nullptr ? rt->shading.globals : globals;
                const gfx::Extent2D dispatchExtent =
                    rt != nullptr && rt->shading.extent.width != 0 ? rt->shading.extent : extent;
                std::array<std::byte, 128> push{};
                std::memcpy(push.data(), &globalsAddress, sizeof(globalsAddress));
                const uint32_t outputSlot = ctx.storageSlot(output);
                const uint32_t inputSlot = ctx.sampledSlot(input);
                std::memcpy(push.data() + 8, &outputSlot, sizeof(outputSlot));
                std::memcpy(push.data() + 12, &inputSlot, sizeof(inputSlot));
                const uint32_t paramSlot = fx->paramSlot();
                const uint32_t paramOffset = fx->paramOffsetFloats();
                const uint32_t samplerSlot = fx->artistSamplerSlot();
                std::memcpy(push.data() + 16, &paramSlot, sizeof(paramSlot));
                std::memcpy(push.data() + 20, &paramOffset, sizeof(paramOffset));
                std::memcpy(push.data() + 24, &samplerSlot, sizeof(samplerSlot));
                const uint32_t groupsX = (dispatchExtent.width + 7U) / 8U;
                const uint32_t groupsY = (dispatchExtent.height + 7U) / 8U;
                cmd.bindBindless(gfx::BindPoint::Compute);
                cmd.bindPipeline(fx->postPipeline_);
                cmd.pushConstants({push.data(), sizeof(push)});
                cmd.dispatch(groupsX, groupsY, 1);
            },
            {.sideEffect = true});
        input = output;
    }
    if (posts_.size() == 1) {
        graph.addPass<CopyParams>(
            "artist_post_copy", rg::PassKind::Compute,
            CopyParams{.input = rg::sampled(tempA), .output = rg::storageWrite(ldr)},
            [tempA, ldr, globals, extent, this](gfx::CommandEncoder& cmd, const rg::PassContext& ctx) {
                const frame::FrameRuntime* rt = ctx.frame<frame::FrameRuntime>();
                const DeviceRef<GlobalData> globalsAddress = rt != nullptr ? rt->shading.globals : globals;
                const gfx::Extent2D dispatchExtent =
                    rt != nullptr && rt->shading.extent.width != 0 ? rt->shading.extent : extent;
                std::array<std::byte, 16> push{};
                std::memcpy(push.data(), &globalsAddress, sizeof(globalsAddress));
                const uint32_t srcSlot = ctx.sampledSlot(tempA);
                const uint32_t dstSlot = ctx.storageSlot(ldr);
                std::memcpy(push.data() + 8, &srcSlot, sizeof(srcSlot));
                std::memcpy(push.data() + 12, &dstSlot, sizeof(dstSlot));
                const uint32_t groupsX = (dispatchExtent.width + 7U) / 8U;
                const uint32_t groupsY = (dispatchExtent.height + 7U) / 8U;
                cmd.bindBindless(gfx::BindPoint::Compute);
                cmd.bindPipeline(copyPipeline_);
                cmd.pushConstants({push.data(), sizeof(push)});
                cmd.dispatch(groupsX, groupsY, 1);
            },
            {.sideEffect = true});
    }
}

auto ShaderSystem::fileDependencies(const std::filesystem::path& path) -> std::vector<std::filesystem::path> {
    std::vector<std::filesystem::path> deps;
    const auto base = artifactStem(path, "reflect");
    std::ifstream in(base.string() + ".deps");
    if (!in) {
        return deps;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty()) {
            deps.emplace_back(line);
        }
    }
    return deps;
}

auto ShaderSystem::validateFile(const std::filesystem::path& path) -> std::expected<void, std::string> {
    const std::string command = shellQuote(shadercExecutable()) + " check " + shellQuote(path) + " 2>&1";
    const auto [code, output] = runCapture(command);
    if (code != 0) {
        return std::unexpected(output);
    }
    return {};
}

auto ShaderSystem::inspectFile(const std::filesystem::path& path) -> std::expected<ShaderFileInfo, std::string> {
    ShaderEffect meta;
    if (auto loaded = loadReflection(path, meta); !loaded) {
        return std::unexpected(loaded.error());
    }
    ShaderFileInfo info;
    info.type = meta.type_;
    info.hasPost = meta.hasPost_;
    info.hasVertex = meta.hasVertex_;
    info.hasSurface = meta.hasSurface_;
    info.hasAlpha = meta.hasAlpha_;
    info.isMaterialLayer = meta.kindCode_ == 2U;
    info.isMaterialLayerBlend = meta.kindCode_ == 3U;
    return info;
}

auto ShaderSystem::compileFile(const std::filesystem::path& path, const ShaderType expected, const Context* ctx,
                               const bool raster, const bool meshShader,
                               std::shared_ptr<ShaderEffect>& infoOut)
    -> std::expected<std::vector<uint32_t>, std::string> {
    (void)ctx;
    (void)meshShader;
    auto info = std::make_shared<ShaderEffect>();
    const std::string_view hook = expected == ShaderType::Post ? "post" : (raster ? "vertex" : "vertex");
    auto spirv = compileArtifact(path, hook, raster, *info);
    if (!spirv) {
        return std::unexpected(spirv.error());
    }
    if (expected == ShaderType::Post && !info->hasPost_) {
        return std::unexpected(path.string() + ": not a post shader");
    }
    if (expected == ShaderType::Spatial && info->type_ != ShaderType::Spatial) {
        return std::unexpected(path.string() + ": not a spatial shader");
    }
    infoOut = std::move(info);
    return spirv;
}
