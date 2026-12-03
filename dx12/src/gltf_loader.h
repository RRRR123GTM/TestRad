#pragma once

#include "bvh.h"
#include "dx12_math.h"
#include "skinning.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dx12 {

struct ParsedGltfSubMesh {
    std::string name;
    MeshBvhData bvh;
    std::shared_ptr<SkinnedRigData> skinRig; // null for static meshes

    Vec3 color{0.82f, 0.80f, 0.78f};
    float metallic = 0.0f;
    float roughness = 0.4f;
    float clearcoat = 0.0f;
    bool isEmissive = false;
    float emissivePower = 3.0f;

    // Local indices into ParsedGltfResult::decodedTextures (-1 = none)
    int32_t albedoLocalTex = -1;
    int32_t mrLocalTex = -1;
    int32_t normalLocalTex = -1;
    int32_t emissiveLocalTex = -1;
};

struct ParsedGltfResult {
    std::vector<ParsedGltfSubMesh> subMeshes;
    std::vector<std::vector<uint8_t>> decodedTextures; // each is 512*512*4 RGBA
};

bool loadGltfOrGlbFromFile(
    const std::string& filePath,
    ParsedGltfResult& outResult,
    std::string& outError
);

} // namespace dx12
