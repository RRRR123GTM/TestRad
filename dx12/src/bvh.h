#pragma once

#include "dx12_math.h"
#include "skinning.h"

#include <cstdint>
#include <vector>

namespace dx12 {

struct alignas(16) TriGpu {
    float v0[4]; // xyz = v0, w = uv0.x
    float e1[4]; // xyz = e1, w = uv0.y
    float e2[4]; // xyz = e2, w = uv1.x
    float n0[4]; // xyz = n0, w = uv1.y
    float n1[4]; // xyz = n1, w = uv2.x
    float n2[4]; // xyz = n2, w = uv2.y
};

static_assert(sizeof(TriGpu) == 96, "TriGpu must be exactly 96 bytes");

struct alignas(16) BvhNodeGpu {
    float bmin[3];
    uint32_t leftOrFirst;
    float bmax[3];
    uint32_t triCount;
};

static_assert(sizeof(BvhNodeGpu) == 32, "BvhNodeGpu must be exactly 32 bytes");

struct MeshBvhData {
    std::vector<TriGpu> tris;
    std::vector<BvhNodeGpu> nodes;
    std::vector<uint32_t> reorderedTriVertIndices; // triCount * 3 in post-SAH triangle order
    uint32_t triCount = 0;
    uint32_t nodeCount = 0;
    Vec3 localMin{0.0f, 0.0f, 0.0f};
    Vec3 localMax{0.0f, 0.0f, 0.0f};
};

MeshBvhData buildMeshBvh(
    const std::vector<float>& positions,
    const std::vector<float>& normals,
    const std::vector<float>& uvs,
    const std::vector<uint32_t>& indices
);

void refitSkinnedMeshBvh(
    MeshBvhData& bvh,
    const SkinnedRigData& rig,
    const std::vector<Mat4>& skinMats
);

void writeOffsetBvhNodes(
    const MeshBvhData& bvh,
    uint32_t bvhOffset,
    uint32_t triOffset,
    BvhNodeGpu* dst
);

float intersectMeshTrianglesLocal(
    const MeshBvhData& bvh,
    const Vec3& ro,
    const Vec3& rd,
    float tMax
);

} // namespace dx12
