#include "scene/asset_cache.hpp"

#include <chrono>
#include <cstring>

#include "scene/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <format>
#include <fstream>
#include <future>
#include <print>
#include <system_error>
#include <type_traits>
#include <unordered_map>

#if defined(_WIN32)
    #include <process.h>
    #define getpid _getpid
#else
    #include <unistd.h>
#endif


namespace scene::cache {
namespace {
constexpr std::array<char, 4> kMagic{'B', 'M', 'A', 'C'};
constexpr uint32_t kHeaderBytes = 48;
constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnvPrime = 0x100000001b3ULL;
constexpr uint64_t kMaxElements = 1ULL << 30;

auto fnv(uint64_t hash, const void* data, size_t bytes) -> uint64_t {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= kFnvPrime;
    }
    return hash;
}

template <typename T>
void put(std::vector<std::byte>& out, const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* p = reinterpret_cast<const std::byte*>(&value);
    out.insert(out.end(), p, p + sizeof(T));
}

void putBytes(std::vector<std::byte>& out, const void* data, const size_t bytes) {
    const auto* p = static_cast<const std::byte*>(data);
    out.insert(out.end(), p, p + bytes);
}

struct Cursor {
    std::span<const std::byte> bytes;
    size_t at = 0;

    template <typename T>
    auto get(T& value) -> bool {
        static_assert(std::is_trivially_copyable_v<T>);
        if (at + sizeof(T) > bytes.size()) {
            return false;
        }
        std::memcpy(&value, bytes.data() + at, sizeof(T));
        at += sizeof(T);
        return true;
    }

    auto getBytes(const size_t count) -> std::span<const std::byte> {
        if (at + count > bytes.size()) {
            return {};
        }
        const auto out = bytes.subspan(at, count);
        at += count;
        return out;
    }

    auto remaining() const -> size_t {
        return bytes.size() - at;
    }
};

auto sectionFits(const uint64_t offset, const uint64_t size, const uint64_t blobBytes) -> bool {
    return offset <= blobBytes && size <= blobBytes && offset <= blobBytes - size;
}

auto validLod(const BuiltLod& lod) -> bool {
    if (lod.blob.empty() || lod.meshletCount == 0 || lod.vertexCount == 0 || lod.triangleCount == 0 ||
        lod.meshletCount > kMaxElements || lod.vertexCount > kMaxElements || lod.triangleCount > kMaxElements) {
        return false;
    }
    const uint64_t size = lod.blob.size();
    const auto& o = lod.offsets;
    const uint64_t meshlets = static_cast<uint64_t>(lod.meshletCount) * sizeof(Meshlet);
    const uint64_t bounds = static_cast<uint64_t>(lod.meshletCount) * sizeof(BoundingSphere);
    const uint64_t aabbs = static_cast<uint64_t>(lod.meshletCount) * sizeof(Aabb);
    const uint64_t indirect = static_cast<uint64_t>(lod.vertexCount) * sizeof(uint32_t);
    const uint64_t primitive = static_cast<uint64_t>(lod.triangleCount) * 3ULL * sizeof(uint32_t);
    const uint64_t positions = static_cast<uint64_t>(lod.vertexCount) * sizeof(float3);
    const uint64_t uvs = lod.hasUvs ? static_cast<uint64_t>(lod.vertexCount) * sizeof(float2) : 0;
    const uint64_t normals = lod.hasNormals ? static_cast<uint64_t>(lod.vertexCount) * sizeof(float3) : 0;
    const uint64_t colors = lod.hasColors ? static_cast<uint64_t>(lod.vertexCount) * sizeof(float4) : 0;
    const uint64_t joints = lod.hasJoints ? static_cast<uint64_t>(lod.vertexCount) * 2ULL * sizeof(uint4) : 0;
    const uint64_t weights = lod.hasJoints ? static_cast<uint64_t>(lod.vertexCount) * 2ULL * sizeof(float4) : 0;
    const uint64_t morphPositions = static_cast<uint64_t>(lod.morphCount) * lod.vertexCount * sizeof(float3);
    const uint64_t morphNormals = static_cast<uint64_t>(lod.morphCount) * lod.vertexCount * sizeof(float3);
    return sectionFits(o.meshlets, meshlets, size) && sectionFits(o.bounds, bounds, size) &&
           sectionFits(o.aabbs, aabbs, size) && sectionFits(o.micro, 0, size) &&
           sectionFits(o.indirect, indirect, size) && sectionFits(o.primitive, primitive, size) &&
           sectionFits(o.positions, positions, size) && sectionFits(o.uvs, uvs, size) &&
           sectionFits(o.normals, normals, size) && sectionFits(o.colors, colors, size) &&
           sectionFits(o.joints, joints, size) && sectionFits(o.weights, weights, size) &&
           sectionFits(o.morphPositions, morphPositions, size) && sectionFits(o.morphNormals, morphNormals, size) &&
           o.meshlets % 4 == 0 && o.positions % 4 == 0 && o.micro % 4 == 0;
}

auto cacheFileName(const uint64_t sourceHash) -> std::string {
    return std::format("{:016x}-{:016x}.bma", sourceHash, paramsHash());
}

}

auto paramsHash() -> uint64_t {
    uint64_t hash = kFnvOffset;
    hash = fnv(hash, &kFormatVersion, sizeof(kFormatVersion));
    hash = fnv(hash, &kLodGeneratorVersion, sizeof(kLodGeneratorVersion));
    constexpr uint32_t kMaxLods = MAX_LODS;
    hash = fnv(hash, &kMaxLods, sizeof(kMaxLods));
    constexpr std::string_view kGenerator = "meshoptimizer-0.22";
    hash = fnv(hash, kGenerator.data(), kGenerator.size());
    return hash;
}

auto hashMesh(const MeshInput& mesh) -> uint64_t {
    uint64_t hash = kFnvOffset;
    const std::array<uint64_t, 10> counts{mesh.positions.size(), mesh.normals.size(), mesh.uvs.size(), mesh.colors.size(),
                                          mesh.joints.size(), mesh.weights.size(), mesh.joints2.size(),
                                          mesh.weights2.size(), mesh.morphPositions.size(), mesh.morphNormals.size()};
    hash = fnv(hash, counts.data(), sizeof(counts));
    const uint64_t indices = mesh.indices.size();
    hash = fnv(hash, &indices, sizeof(indices));
    if (!mesh.positions.empty()) {
        hash = fnv(hash, mesh.positions.data(), mesh.positions.size() * sizeof(float3));
    }
    if (!mesh.normals.empty()) {
        hash = fnv(hash, mesh.normals.data(), mesh.normals.size() * sizeof(float3));
    }
    if (!mesh.uvs.empty()) {
        hash = fnv(hash, mesh.uvs.data(), mesh.uvs.size() * sizeof(float2));
    }
    if (!mesh.colors.empty()) {
        hash = fnv(hash, mesh.colors.data(), mesh.colors.size() * sizeof(float4));
    }
    if (!mesh.joints.empty()) {
        hash = fnv(hash, mesh.joints.data(), mesh.joints.size() * sizeof(uint4));
    }
    if (!mesh.weights.empty()) {
        hash = fnv(hash, mesh.weights.data(), mesh.weights.size() * sizeof(float4));
    }
    if (!mesh.joints2.empty()) {
        hash = fnv(hash, mesh.joints2.data(), mesh.joints2.size() * sizeof(uint4));
    }
    if (!mesh.weights2.empty()) {
        hash = fnv(hash, mesh.weights2.data(), mesh.weights2.size() * sizeof(float4));
    }
    for (const std::vector<float3>& target : mesh.morphPositions) {
        hash = fnv(hash, target.data(), target.size() * sizeof(float3));
    }
    for (const std::vector<float3>& target : mesh.morphNormals) {
        hash = fnv(hash, target.data(), target.size() * sizeof(float3));
    }
    if (!mesh.indices.empty()) {
        hash = fnv(hash, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t));
    }
    return hash;
}

auto hashFile(const std::filesystem::path& path) -> std::expected<uint64_t, std::string> {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::unexpected(std::format("cannot open '{}'", path.string()));
    }
    uint64_t hash = kFnvOffset;
    std::array<char, 1 << 16> buffer{};
    while (file) {
        file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize got = file.gcount();
        if (got > 0) {
            hash = fnv(hash, buffer.data(), static_cast<size_t>(got));
        }
    }
    if (!file.eof() && file.fail()) {
        return std::unexpected(std::format("read failed on '{}'", path.string()));
    }
    return hash;
}

auto encode(const std::vector<Entry>& entries) -> std::vector<std::byte> {
    std::vector<std::byte> body;
    body.reserve(entries.size() * 128);
    for (const Entry& entry : entries) {
        put<uint64_t>(body, entry.meshHash);
        put<uint32_t>(body, static_cast<uint32_t>(entry.lods.size()));
        for (const BuiltLod& lod : entry.lods) {
            put<uint32_t>(body, lod.meshletCount);
            put<uint32_t>(body, lod.vertexCount);
            put<uint32_t>(body, lod.triangleCount);
            put<float>(body, lod.lodError);
            put<float3>(body, lod.aabb.min);
            put<float3>(body, lod.aabb.max);
            put<float3>(body, lod.sphere.center);
            put<float>(body, lod.sphere.radius);
            put<uint8_t>(body, lod.hasUvs ? 1U : 0U);
            put<uint8_t>(body, lod.hasNormals ? 1U : 0U);
            put<uint8_t>(body, lod.hasJoints ? 1U : 0U);
            put<uint8_t>(body, lod.hasColors ? 1U : 0U);
            put<uint32_t>(body, lod.morphCount);
            put<uint64_t>(body, lod.offsets.meshlets);
            put<uint64_t>(body, lod.offsets.bounds);
            put<uint64_t>(body, lod.offsets.aabbs);
            put<uint64_t>(body, lod.offsets.micro);
            put<uint64_t>(body, lod.offsets.indirect);
            put<uint64_t>(body, lod.offsets.primitive);
            put<uint64_t>(body, lod.offsets.positions);
            put<uint64_t>(body, lod.offsets.uvs);
            put<uint64_t>(body, lod.offsets.normals);
            put<uint64_t>(body, lod.offsets.colors);
            put<uint64_t>(body, lod.offsets.joints);
            put<uint64_t>(body, lod.offsets.weights);
            put<uint64_t>(body, lod.offsets.morphPositions);
            put<uint64_t>(body, lod.offsets.morphNormals);
            put<uint64_t>(body, static_cast<uint64_t>(lod.blob.size()));
            putBytes(body, lod.blob.data(), lod.blob.size());
        }
    }

    std::vector<std::byte> out;
    out.reserve(kHeaderBytes + body.size());
    putBytes(out, kMagic.data(), kMagic.size());
    put<uint32_t>(out, kFormatVersion);
    put<uint32_t>(out, kHeaderBytes);
    put<uint64_t>(out, paramsHash());
    put<uint32_t>(out, static_cast<uint32_t>(entries.size()));
    put<uint32_t>(out, 0);
    put<uint64_t>(out, fnv(kFnvOffset, body.data(), body.size()));
    put<uint64_t>(out, 0);
    put<uint32_t>(out, 0);
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

auto decode(std::span<const std::byte> bytes, std::string* error) -> std::optional<std::vector<Entry>> {
    const auto fail = [error](std::string message) -> std::optional<std::vector<Entry>> {
        if (error != nullptr) {
            *error = std::move(message);
        }
        return std::nullopt;
    };
    if (bytes.size() < kHeaderBytes) {
        return fail("truncated header");
    }
    Cursor header{.bytes = bytes.subspan(0, kHeaderBytes)};
    std::array<char, 4> magic{};
    uint32_t version = 0;
    uint32_t headerBytes = 0;
    uint64_t params = 0;
    uint32_t entryCount = 0;
    uint32_t reserved0 = 0;
    uint64_t bodyHash = 0;
    uint64_t reserved1 = 0;
    uint32_t reserved2 = 0;
    if (header.at + 4 > header.bytes.size()) {
        return fail("truncated header");
    }
    std::memcpy(magic.data(), header.bytes.data(), magic.size());
    header.at += magic.size();
    if (magic != kMagic) {
        return fail("bad magic");
    }
    if (!header.get(version) || !header.get(headerBytes) || !header.get(params) || !header.get(entryCount) ||
        !header.get(reserved0) || !header.get(bodyHash) || !header.get(reserved1) || !header.get(reserved2)) {
        return fail("truncated header");
    }
    if (version != kFormatVersion) {
        return fail(std::format("format version {} (expected {})", version, kFormatVersion));
    }
    if (headerBytes != kHeaderBytes || headerBytes > bytes.size()) {
        return fail("bad header size");
    }
    if (params != paramsHash()) {
        return fail("generator/params changed");
    }
    if (entryCount > kMaxElements) {
        return fail("implausible entry count");
    }
    const std::span<const std::byte> body = bytes.subspan(headerBytes);
    if (fnv(kFnvOffset, body.data(), body.size()) != bodyHash) {
        return fail("body hash mismatch");
    }
    Cursor cursor{.bytes = body};
    std::vector<Entry> entries;
    entries.reserve(entryCount);
    for (uint32_t e = 0; e < entryCount; ++e) {
        Entry entry;
        uint32_t lodCount = 0;
        if (!cursor.get(entry.meshHash) || !cursor.get(lodCount)) {
            return fail("truncated entry");
        }
        if (lodCount > MAX_LODS) {
            return fail("lod count");
        }
        entry.lods.resize(lodCount);
        for (BuiltLod& lod : entry.lods) {
            uint8_t hasUvs = 0;
            uint8_t hasNormals = 0;
            uint8_t hasJoints = 0;
            uint8_t hasColors = 0;
            uint64_t blobBytes = 0;
            if (!cursor.get(lod.meshletCount) || !cursor.get(lod.vertexCount) || !cursor.get(lod.triangleCount) ||
                !cursor.get(lod.lodError) || !cursor.get(lod.aabb.min) || !cursor.get(lod.aabb.max) ||
                !cursor.get(lod.sphere.center) || !cursor.get(lod.sphere.radius) || !cursor.get(hasUvs) ||
                !cursor.get(hasNormals) || !cursor.get(hasJoints) || !cursor.get(hasColors) ||
                !cursor.get(lod.morphCount) || !cursor.get(lod.offsets.meshlets) ||
                !cursor.get(lod.offsets.bounds) || !cursor.get(lod.offsets.aabbs) ||
                !cursor.get(lod.offsets.micro) || !cursor.get(lod.offsets.indirect) ||
                !cursor.get(lod.offsets.primitive) || !cursor.get(lod.offsets.positions) ||
                !cursor.get(lod.offsets.uvs) || !cursor.get(lod.offsets.normals) || !cursor.get(lod.offsets.colors) ||
                !cursor.get(lod.offsets.joints) || !cursor.get(lod.offsets.weights) ||
                !cursor.get(lod.offsets.morphPositions) || !cursor.get(lod.offsets.morphNormals) ||
                !cursor.get(blobBytes)) {
                return fail("truncated lod");
            }
            lod.hasUvs = hasUvs != 0;
            lod.hasNormals = hasNormals != 0;
            lod.hasJoints = hasJoints != 0;
            lod.hasColors = hasColors != 0;
            if (blobBytes > cursor.remaining()) {
                return fail("truncated blob");
            }
            const auto blob = cursor.getBytes(static_cast<size_t>(blobBytes));
            lod.blob.assign(blob.begin(), blob.end());
            if (!validLod(lod)) {
                return fail("invalid lod section");
            }
        }
        entries.push_back(std::move(entry));
    }
    if (cursor.remaining() != 0) {
        return fail("trailing bytes");
    }
    return entries;
}

auto readFile(const std::filesystem::path& path) -> std::expected<std::vector<std::byte>, std::string> {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return std::vector<std::byte>{};
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return std::unexpected(std::format("cannot open '{}'", path.string()));
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        return std::unexpected(std::format("cannot size '{}'", path.string()));
    }
    std::vector<std::byte> bytes(static_cast<size_t>(size));
    file.seekg(0);
    if (size > 0) {
        file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
        if (!file) {
            return std::unexpected(std::format("read failed on '{}'", path.string()));
        }
    }
    return bytes;
}

auto writeFile(const std::filesystem::path& path, std::span<const std::byte> bytes)
    -> std::expected<void, std::string> {
    std::error_code ec;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(std::format("cannot create '{}': {}", path.parent_path().string(), ec.message()));
        }
    }
    const std::filesystem::path tmp = path.string() + std::format(".tmp-{}", std::to_string(getpid()));
    {
        std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
        if (!file) {
            return std::unexpected(std::format("cannot write '{}'", tmp.string()));
        }
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        file.flush();
        if (!file) {
            std::filesystem::remove(tmp, ec);
            return std::unexpected(std::format("write failed on '{}'", tmp.string()));
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        return std::unexpected(std::format("cannot replace '{}': {}", path.string(), ec.message()));
    }
    return {};
}

auto buildLods(const CpuScene& cpu) -> std::vector<std::vector<BuiltLod>> {
    std::vector<std::vector<BuiltLod>> out(cpu.meshGroups.size());
    if (cpu.meshGroups.empty()) {
        return out;
    }
    ThreadPool pool;
    const size_t window = pool.size() * 2;
    struct Pending {
        size_t group;
        std::future<std::vector<BuiltLod>> result;
    };
    std::deque<Pending> pending;
    size_t next = 0;
    const auto submitMore = [&] {
        while (pending.size() < window && next < cpu.meshGroups.size()) {
            const size_t g = next++;
            const MeshInput* mesh = &cpu.meshGroups[g].mesh;
            pending.push_back({.group = g, .result = pool.submit([mesh] { return buildMeshLods(*mesh); })});
        }
    };
    submitMore();
    while (!pending.empty()) {
        Pending job = std::move(pending.front());
        pending.pop_front();
        submitMore();
        out[job.group] = job.result.get();
        if (out[job.group].empty()) {
            std::println(stderr, "asset cache: mesh group {} ('{}') produced no LODs", job.group,
                         cpu.meshGroups[job.group].name);
        }
    }
    return out;
}

auto loadLods(const std::filesystem::path& sourcePath, const CpuScene& cpu, const Options& options, Stats* stats)
    -> std::vector<std::vector<BuiltLod>> {
    const auto started = std::chrono::steady_clock::now();
    Stats local;
    local.groups = static_cast<uint32_t>(cpu.meshGroups.size());
    std::vector<std::vector<BuiltLod>> result(cpu.meshGroups.size());
    const auto publish = [&] {
        if (stats != nullptr) {
            *stats = local;
        }
        return std::move(result);
    };
    if (cpu.meshGroups.empty() || !options.enabled || options.dir.empty()) {
        result = buildLods(cpu);
        local.buildSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return publish();
    }

    const auto key = hashFile(sourcePath);
    if (!key) {
        std::println(stderr, "asset cache: {}; building without it", key.error());
        result = buildLods(cpu);
        local.buildSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return publish();
    }
    const std::filesystem::path file = options.dir / cacheFileName(*key);
    std::vector<Entry> entries;
    if (!options.rebuild) {
        if (auto bytes = readFile(file); bytes) {
            local.bytesRead = bytes->size();
            std::string error;
            if (!bytes->empty()) {
                if (auto decoded = decode(*bytes, &error); decoded) {
                    entries = std::move(*decoded);
                } else {
                    std::println(stderr, "asset cache: ignoring '{}': {}", file.string(), error);
                }
            }
        } else {
            std::println(stderr, "asset cache: {}", bytes.error());
        }
    }
    std::unordered_map<uint64_t, const Entry*> byHash;
    byHash.reserve((entries.size() * 2) + 1);
    for (const Entry& entry : entries) {
        byHash.emplace(entry.meshHash, &entry);
    }

    std::vector<uint64_t> hashes(cpu.meshGroups.size());
    std::unordered_map<uint64_t, std::vector<size_t>> queued;
    for (size_t g = 0; g < cpu.meshGroups.size(); ++g) {
        hashes[g] = hashMesh(cpu.meshGroups[g].mesh);
        if (const auto it = byHash.find(hashes[g]); it != byHash.end() && !it->second->lods.empty()) {
            result[g] = it->second->lods;
            ++local.hits;
        } else {
            queued[hashes[g]].push_back(g);
        }
    }

    const auto loadEnded = std::chrono::steady_clock::now();
    std::vector<std::pair<uint64_t, std::vector<BuiltLod>>> built;
    built.reserve(queued.size());
    if (!queued.empty()) {
        ThreadPool pool;
        std::vector<std::pair<uint64_t, std::future<std::vector<BuiltLod>>>> futures;
        futures.reserve(queued.size());
        for (const auto& [hash, groups] : queued) {
            const size_t g = groups.front();
            const MeshInput* mesh = &cpu.meshGroups[g].mesh;
            futures.emplace_back(hash, pool.submit([mesh] { return buildMeshLods(*mesh); }));
        }
        for (auto& [hash, future] : futures) {
            built.emplace_back(hash, future.get());
        }
    }
    const auto buildEnded = std::chrono::steady_clock::now();

    bool dirty = options.rebuild && !entries.empty();
    for (const auto& [hash, groups] : queued) {
        const auto it =
            std::find_if(built.begin(), built.end(), [hash](const auto& item) { return item.first == hash; });
        if (it == built.end()) {
            continue;
        }
        for (const size_t g : groups) {
            result[g] = it->second;
        }
        local.misses += static_cast<uint32_t>(groups.size());
        entries.push_back({.meshHash = hash, .lods = it->second});
        dirty = true;
    }
    if (dirty) {
        const std::vector<std::byte> bytes = encode(entries);
        if (auto written = writeFile(file, bytes); written) {
            local.bytesWritten = bytes.size();
        } else {
            std::println(stderr, "asset cache: {}; continuing without a cache write", written.error());
        }
    }
    local.loadSeconds = std::chrono::duration<double>(loadEnded - started).count();
    local.buildSeconds = std::chrono::duration<double>(buildEnded - loadEnded).count();
    return publish();
}

auto prune(const std::filesystem::path& dir, const uint64_t keepParams, const std::chrono::seconds maxAge) -> uint32_t {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return 0;
    }
    const std::string keep = std::format("-{:016x}.bma", keepParams);
    const auto now = std::filesystem::file_time_type::clock::now();
    uint32_t removed = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec || !entry.is_regular_file(ec)) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (name.size() < keep.size() || name.ends_with(keep)) {
            continue;
        }
        if (!name.ends_with(".bma")) {
            continue;
        }
        const auto written = entry.last_write_time(ec);
        if (ec) {
            continue;
        }
        if (now - written < maxAge) {
            continue;
        }
        if (std::filesystem::remove(entry.path(), ec)) {
            ++removed;
        }
        ec.clear();
    }
    if (removed != 0) {
        std::println("asset cache: pruned {} stale file(s) in '{}'", removed, dir.string());
    }
    return removed;
}

}
