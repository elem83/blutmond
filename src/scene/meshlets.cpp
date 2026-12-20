#include "scene/meshlets.hpp"

#include <cfloat>
#include <cmath>
#include <cstring>

#include <algorithm>
#include <meshoptimizer.h>
#include <utility>

namespace {

constexpr size_t kBlobAlign = 48;
constexpr float kNormalWeight = 3.0F;
constexpr float kUvWeight = 1.0F;
constexpr float kMaxTotalError = 0.5F;
constexpr size_t kMinIndices = 12;
constexpr float kConeWeight = 1.0F;

static_assert(sizeof(float3) == 3 * sizeof(float) && sizeof(float2) == 2 * sizeof(float));

auto alignUp(size_t v, size_t a) -> size_t {
    return (v + a - 1) / a * a;
}

auto positionData(const std::vector<float3>& v) -> const float* {
    return v.empty() ? nullptr : &v.front().x;
}

template <typename T>
auto remapVertices(const std::vector<T>& src, const std::vector<unsigned int>& remap, size_t uniqueCount)
    -> std::vector<T> {
    std::vector<T> out;
    if (!src.empty()) {
        out.resize(uniqueCount);
        meshopt_remapVertexBuffer(out.data(), src.data(), src.size(), sizeof(T), remap.data());
    }
    return out;
}

template <typename T>
void writeSection(std::vector<std::byte>& blob, uint64_t offset, const std::vector<T>& data) {
    if (!data.empty()) {
        std::memcpy(blob.data() + offset, data.data(), data.size() * sizeof(T));
    }
}

auto buildLod(const MeshInput& src, const std::vector<uint32_t>& indices, float lodError) -> BuiltLod {
    BuiltLod lod;
    lod.lodError = lodError;
    lod.hasUvs = !src.uvs.empty();
    lod.hasNormals = !src.normals.empty();
    lod.hasColors = !src.colors.empty();
    lod.hasJoints = !src.joints.empty();
    lod.morphCount = static_cast<uint32_t>(src.morphPositions.size());

    const size_t indexCount = indices.size();
    const size_t srcVertexCount = src.positions.size();
    std::vector<unsigned int> remap(srcVertexCount);
    const size_t uniqueCount =
        meshopt_optimizeVertexFetchRemap(remap.data(), indices.data(), indexCount, srcVertexCount);

    std::vector<uint32_t> tris(indexCount);
    meshopt_remapIndexBuffer(tris.data(), indices.data(), indexCount, remap.data());
    meshopt_optimizeVertexCache(tris.data(), tris.data(), indexCount, uniqueCount);
    const std::vector<float3> positions = remapVertices(src.positions, remap, uniqueCount);
    const std::vector<float3> normals = remapVertices(src.normals, remap, uniqueCount);
    const std::vector<float2> uvs = remapVertices(src.uvs, remap, uniqueCount);
    const std::vector<float4> colors = remapVertices(src.colors, remap, uniqueCount);
    const std::vector<uint4> joints = remapVertices(src.joints, remap, uniqueCount);
    const std::vector<float4> weights = remapVertices(src.weights, remap, uniqueCount);
    const std::vector<uint4> joints2 = remapVertices(src.joints2, remap, uniqueCount);
    const std::vector<float4> weights2 = remapVertices(src.weights2, remap, uniqueCount);
    std::vector<float3> morphPositions;
    std::vector<float3> morphNormals;
    for (const std::vector<float3>& target : src.morphPositions) {
        const std::vector<float3> remapped = remapVertices(target, remap, uniqueCount);
        morphPositions.insert(morphPositions.end(), remapped.begin(), remapped.end());
    }
    for (const std::vector<float3>& target : src.morphNormals) {
        const std::vector<float3> remapped = remapVertices(target, remap, uniqueCount);
        morphNormals.insert(morphNormals.end(), remapped.begin(), remapped.end());
    }
    std::vector<uint4> jointsAll;
    std::vector<float4> weightsAll;
    if (lod.hasJoints) {
        jointsAll.resize(uniqueCount * 2);
        weightsAll.resize(uniqueCount * 2);
        for (size_t v = 0; v < uniqueCount; ++v) {
            jointsAll[v * 2] = joints[v];
            weightsAll[v * 2] = weights[v];
            jointsAll[v * 2 + 1] = joints2.empty() ? uint4{0U} : joints2[v];
            weightsAll[v * 2 + 1] = weights2.empty() ? float4{0.0F} : weights2[v];
        }
    }

    // Meshlets.
    const size_t maxMeshlets = meshopt_buildMeshletsBound(indexCount, MAX_MESHLET_VERTICES, MAX_MESHLET_TRIANGLES);
    std::vector<meshopt_Meshlet> mm(maxMeshlets);
    std::vector<unsigned int> mvertices(maxMeshlets * MAX_MESHLET_VERTICES);
    std::vector<unsigned char> mtriangles(maxMeshlets * MAX_MESHLET_TRIANGLES * 3);
    const size_t meshletCount = meshopt_buildMeshlets(mm.data(), mvertices.data(), mtriangles.data(), tris.data(),
                                                      indexCount, positionData(positions), uniqueCount, sizeof(float3),
                                                      MAX_MESHLET_VERTICES, MAX_MESHLET_TRIANGLES, kConeWeight);
    mm.resize(meshletCount);
    if (meshletCount != 0) {
        const meshopt_Meshlet& last = mm.back();
        mvertices.resize(last.vertex_offset + last.vertex_count);
        mtriangles.resize(last.triangle_offset + ((last.triangle_count * 3 + 3) & ~3U));  // meshopt pads each run to 4
    }

    std::vector<Meshlet> meshlets(meshletCount);
    std::vector<BoundingSphere> bounds(meshletCount);
    std::vector<Aabb> aabbs(meshletCount);
    Aabb meshAabb{float3{FLT_MAX}, float3{-FLT_MAX}};
    for (size_t i = 0; i < meshletCount; ++i) {
        const meshopt_Meshlet& m = mm[i];
        meshlets[i] = Meshlet{m.vertex_offset, m.triangle_offset, m.vertex_count, m.triangle_count};

        const meshopt_Bounds b =
            meshopt_computeMeshletBounds(&mvertices[m.vertex_offset], &mtriangles[m.triangle_offset], m.triangle_count,
                                         positionData(positions), uniqueCount, sizeof(float3));
        bounds[i] = BoundingSphere{float3{b.center[0], b.center[1], b.center[2]}, b.radius};

        Aabb a{float3{FLT_MAX}, float3{-FLT_MAX}};
        for (unsigned int k = 0; k < m.vertex_count; ++k) {
            const float3& p = positions[mvertices[m.vertex_offset + k]];
            a.min = glm::min(a.min, p);
            a.max = glm::max(a.max, p);
        }
        aabbs[i] = a;
        meshAabb.min = glm::min(meshAabb.min, a.min);
        meshAabb.max = glm::max(meshAabb.max, a.max);
    }
    lod.aabb = meshAabb;

    // Mesh sphere: AABB centre, radius = farthest vertex.
    const float3 center = (meshAabb.min + meshAabb.max) * 0.5F;
    float radius2 = 0.0F;
    for (const float3& p : positions) {
        const float3 d = p - center;
        radius2 = std::max(radius2, glm::dot(d, d));
    }
    // sqrt rounds to nearest; nudge up one ulp so the sphere never loses a vertex to rounding.
    lod.sphere = BoundingSphere{center, std::nextafter(std::sqrt(radius2), FLT_MAX)};

    lod.meshletCount = static_cast<uint32_t>(meshletCount);
    lod.vertexCount = static_cast<uint32_t>(uniqueCount);
    lod.triangleCount = static_cast<uint32_t>(indexCount / 3);
    lod.primitiveIndices = tris;

    // Blob layout.
    size_t cursor = 0;
    const auto section = [&cursor](size_t bytes) -> uint64_t {
        const size_t off = alignUp(cursor, kBlobAlign);
        cursor = off + bytes;
        return off;
    };
    BuiltLod::Offsets& o = lod.offsets;
    o.meshlets = section(meshlets.size() * sizeof(Meshlet));
    o.bounds = section(bounds.size() * sizeof(BoundingSphere));
    o.aabbs = section(aabbs.size() * sizeof(Aabb));
    o.micro = section(alignUp(mtriangles.size(), 4));
    o.indirect = section(mvertices.size() * sizeof(uint32_t));
    o.primitive = section(tris.size() * sizeof(uint32_t));
    o.positions = section(positions.size() * sizeof(float3));
    o.uvs = section(uvs.size() * sizeof(float2));
    o.normals = section(normals.size() * sizeof(float3));
    o.colors = section(colors.size() * sizeof(float4));
    o.joints = section(jointsAll.size() * sizeof(uint4));
    o.weights = section(weightsAll.size() * sizeof(float4));
    o.morphPositions = section(morphPositions.size() * sizeof(float3));
    o.morphNormals = section(morphNormals.size() * sizeof(float3));
    lod.blob.assign(alignUp(cursor, kBlobAlign), std::byte{0});

    writeSection(lod.blob, o.meshlets, meshlets);
    writeSection(lod.blob, o.bounds, bounds);
    writeSection(lod.blob, o.aabbs, aabbs);
    writeSection(lod.blob, o.micro, mtriangles);
    writeSection(lod.blob, o.indirect, mvertices);
    writeSection(lod.blob, o.primitive, tris);
    writeSection(lod.blob, o.positions, positions);
    writeSection(lod.blob, o.uvs, uvs);
    writeSection(lod.blob, o.normals, normals);
    writeSection(lod.blob, o.colors, colors);
    writeSection(lod.blob, o.joints, jointsAll);
    writeSection(lod.blob, o.weights, weightsAll);
    writeSection(lod.blob, o.morphPositions, morphPositions);
    writeSection(lod.blob, o.morphNormals, morphNormals);
    return lod;
}

auto validInput(const MeshInput& in) -> bool {
    if (in.positions.empty() || in.indices.empty() || in.indices.size() % 3 != 0) {
        return false;
    }
    if (!in.normals.empty() && in.normals.size() != in.positions.size()) {
        return false;
    }
    if (!in.uvs.empty() && in.uvs.size() != in.positions.size()) {
        return false;
    }
    if (!in.colors.empty() && in.colors.size() != in.positions.size()) {
        return false;
    }
    if (!in.joints.empty() && in.joints.size() != in.positions.size()) {
        return false;
    }
    if (!in.weights.empty() && in.weights.size() != in.positions.size()) {
        return false;
    }
    if (in.joints.empty() != in.weights.empty()) {
        return false;
    }
    if (!in.joints2.empty() && in.joints2.size() != in.positions.size()) {
        return false;
    }
    if (!in.weights2.empty() && in.weights2.size() != in.positions.size()) {
        return false;
    }
    for (const std::vector<float3>& target : in.morphPositions) {
        if (target.size() != in.positions.size()) {
            return false;
        }
    }
    for (const std::vector<float3>& target : in.morphNormals) {
        if (target.size() != in.positions.size()) {
            return false;
        }
    }
    return std::ranges::all_of(in.indices, [n = in.positions.size()](uint32_t i) { return i < n; });
}

}  // namespace

auto BuiltLod::meshletsView() const -> std::vector<Meshlet> {
    std::vector<Meshlet> out(meshletCount);
    if (meshletCount != 0) {
        std::memcpy(out.data(), blob.data() + offsets.meshlets, out.size() * sizeof(Meshlet));
    }
    return out;
}

auto buildMeshLods(const MeshInput& input) -> std::vector<BuiltLod> {
    std::vector<BuiltLod> lods;
    if (!validInput(input)) {
        return lods;
    }

    const MeshInput& src = input;  // no copy: only read
    const size_t vertexCount = src.positions.size();

    const size_t normalFloats = src.normals.empty() ? 0 : 3;
    const size_t uvFloats = src.uvs.empty() ? 0 : 2;
    const size_t skinFloats = src.joints.empty() ? 0 : 8;
    const size_t attrCount = normalFloats + uvFloats + skinFloats;
    std::vector<float> attributes(vertexCount * attrCount);
    std::vector<float> weights;
    weights.insert(weights.end(), normalFloats, kNormalWeight);
    weights.insert(weights.end(), uvFloats, kUvWeight);
    weights.insert(weights.end(), skinFloats, 2.0F);
    for (size_t v = 0; v < vertexCount; ++v) {
        float* dst = attributes.data() + v * attrCount;
        if (normalFloats != 0) {
            std::memcpy(dst, &src.normals[v].x, sizeof(float3));
        }
        if (uvFloats != 0) {
            std::memcpy(dst + normalFloats, &src.uvs[v].x, sizeof(float2));
        }
        if (skinFloats != 0) {
            float* skinDst = dst + normalFloats + uvFloats;
            std::memcpy(skinDst, &src.weights[v].x, sizeof(float4));
            const float4 second = src.weights2.empty() ? float4{0.0F} : src.weights2[v];
            std::memcpy(skinDst + 4, &second.x, sizeof(float4));
        }
    }

    std::vector<uint32_t> current(input.indices.size());
    meshopt_optimizeVertexCache(current.data(), input.indices.data(), input.indices.size(), vertexCount);

    lods.push_back(buildLod(src, current, 0.0F));

    const float scale = meshopt_simplifyScale(positionData(src.positions), vertexCount, sizeof(float3));
    float accumulatedError = 0.0F;  // relative, drives the stop rule
    while (lods.size() < MAX_LODS && current.size() >= kMinIndices) {
        // Half the indices, rounded down to whole triangles.
        const size_t target = (current.size() / 2) / 3 * 3;
        std::vector<uint32_t> simplified(current.size());
        float error = 0.0F;
        const size_t count = meshopt_simplifyWithAttributes(
            simplified.data(), current.data(), current.size(), positionData(src.positions), vertexCount, sizeof(float3),
            attributes.empty() ? nullptr : attributes.data(), attrCount * sizeof(float),
            weights.empty() ? nullptr : weights.data(), attrCount, nullptr, target, FLT_MAX, meshopt_SimplifyLockBorder,
            &error);
        if (count > target + target / 2 || count < kMinIndices || count >= current.size()) {
            break;  // stalled (> 1.5x target), too small, or no progress
        }
        accumulatedError += error;
        if (accumulatedError > kMaxTotalError) {
            break;
        }
        simplified.resize(count);
        current = std::move(simplified);
        lods.push_back(buildLod(src, current, accumulatedError * scale));
    }
    return lods;
}
