#pragma once

#include "bvh.h"
#include "dx12_math.h"
#include "skinning.h"
#include "uniforms.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace dx12 {

enum class MeshType : uint32_t {
    TriangleBvh = 0,
    Sphere = 1,
    Box = 2,
};

enum class WallOpeningType : uint32_t {
    Solid = 0,
    Door = 1,
    Window = 2,
};

struct alignas(16) MeshGpu {
    float pos[3];
    float scale;
    float aabbMin[3];
    uint32_t bvhRoot;
    float aabbMax[3];
    uint32_t meshType;
    float color[3];
    uint32_t flags;
    float emissivePower;
    float rotY;
    float invScale;
    uint32_t triOffset;
    float dims[3];
    float metallic;
    float pbrParams[4];
    int32_t texIds[4];
};

static_assert(sizeof(MeshGpu) == 128, "MeshGpu must be exactly 128 bytes");

constexpr uint32_t kFlagCapsuleShadow = 16u;
constexpr uint32_t kFlagWallDoor = 32u;
constexpr uint32_t kFlagWallWindow = 64u;
constexpr uint32_t kFlagProxyBox = 128u;
constexpr uint32_t kMaxCapsules = 256u;

struct alignas(16) CapsuleGpu {
    float aRad[4];
    float bSoft[4];
    float meta[4];
};
static_assert(sizeof(CapsuleGpu) == 48, "CapsuleGpu must be 48 bytes");

struct alignas(16) CapsulesBufferData {
    uint32_t header[4];
    CapsuleGpu caps[kMaxCapsules];
    float pad[15][4];
};
static_assert(sizeof(CapsulesBufferData) == 12544, "CapsulesBufferData must be 12544 bytes");

struct MeshOffsets {
    uint32_t bvhRoot = 0;
    uint32_t triOffset = 0;
    uint32_t triCount = 0;
    uint32_t nodeCount = 0;
};

struct SceneMesh {
    std::string id;
    std::string name;
    MeshType meshType = MeshType::TriangleBvh;
    Vec3 pos{0.5f, 0.25f, 0.5f};
    float scale = 0.2f;
    float rotY = 0.0f;
    Vec3 dims{0.1f, 0.1f, 0.1f};
    Vec3 color{0.85f, 0.85f, 0.85f};
    bool isEmissive = false;
    float emissivePower = 3.0f;
    bool isMirror = false;
    bool isWall = false;
    WallOpeningType opening = WallOpeningType::Solid;
    float metallic = 0.0f;
    float roughness = 0.35f;
    float clearcoat = 0.0f;
    float ior = 1.5f;
    int32_t albedoTexIdx = -1;
    int32_t mrTexIdx = -1;
    int32_t normalTexIdx = -1;
    int32_t emissiveTexIdx = -1;
    bool excludeFromRadiance = false;
    bool visible = true;

    // Per-mesh skeletal animation controls
    bool animPlaying = true;
    uint32_t animClipIndex = 0;
    float animSpeed = 1.0f;
    float animLocalTime = 0.0f;

    // Capsule shadows for skinned meshes
    bool capsuleShadows = false;
    float capsuleShadowSoftness = 1.0f;

    std::shared_ptr<MeshBvhData> bvhData;
    std::shared_ptr<SkinnedRigData> skinRig;
};

struct MeshRaycastHit {
    bool hit = false;
    int32_t meshIndex = -1;
    float t = 1e30f;
    Vec3 point{};
};

struct WallRaycastHit {
    bool hit = false;
    std::string wallId; // "left", "right", "floor", "ceil", "back", "front", "arch"
    float t = 1e30f;
    Vec3 point{};
};

std::vector<SceneMesh> createDefaultSceneMeshes();
void computeWorldAabb(const SceneMesh& m, Vec3& outMin, Vec3& outMax);
std::vector<BvhNodeGpu> buildSceneTlas(const std::vector<SceneMesh>& meshes);

MeshRaycastHit raycastMeshes(
    const std::vector<SceneMesh>& meshes,
    const Vec3& ro,
    const Vec3& rd,
    float maxT = 1e30f
);

WallRaycastHit raycastRoomWalls(
    const RoomWallsState& walls,
    float roomScale,
    int scene,
    const Vec3& ro,
    const Vec3& rd,
    uint32_t studioMask = 0u
);

constexpr uint32_t kWallAtlasTileSize = 128u;
constexpr uint32_t kWallAtlasCols = 16u;
constexpr uint32_t kWallAtlasRows = 12u;
constexpr uint32_t kWallAtlasW = kWallAtlasTileSize * kWallAtlasCols; // 2048
constexpr uint32_t kWallAtlasH = kWallAtlasTileSize * kWallAtlasRows; // 1536
constexpr uint32_t kMaxWallAtlasSlots = 192u;
constexpr uint32_t kMaxWallAtlasBoxes = 32u;

struct WallSurfacePlan {
    std::vector<uint32_t> wallFaces;
    uint32_t wallFaceCount = 0u;
    std::vector<uint32_t> wallTileBaseByIndex;
};

WallSurfacePlan buildWallSurfacePlan(const std::vector<SceneMesh>& meshes);

constexpr uint32_t kProxyTileSize = 64u;
constexpr uint32_t kProxyAtlasCols = 24u;
constexpr uint32_t kProxyAtlasRows = 16u;
constexpr uint32_t kProxyAtlasW = kProxyTileSize * kProxyAtlasCols; // 1536
constexpr uint32_t kProxyAtlasH = kProxyTileSize * kProxyAtlasRows; // 1024
constexpr uint32_t kMaxProxySlots = 384u;
constexpr uint32_t kMaxProxyBoxes = 64u;

struct ProxyBoxPlan {
    std::vector<uint32_t> proxyFaces;
    uint32_t proxyFaceCount = 0u;
    std::vector<uint32_t> proxyTileBaseByIndex;
};

ProxyBoxPlan buildProxyBoxPlan(const std::vector<SceneMesh>& meshes);

void packMeshesMetadataOnly(
    const std::vector<SceneMesh>& meshes,
    const std::unordered_map<std::string, MeshOffsets>& offsetMap,
    std::vector<MeshGpu>& outMeshes,
    const std::vector<uint32_t>* wallTileBaseByIndex = nullptr,
    const std::vector<uint32_t>* proxyTileBaseByIndex = nullptr
);

void packFullSceneGeometry(
    const std::vector<SceneMesh>& meshes,
    std::vector<MeshGpu>& outMeshes,
    std::vector<BvhNodeGpu>& outBvhNodes,
    std::vector<TriGpu>& outTris,
    std::unordered_map<std::string, MeshOffsets>& outOffsetMap,
    const std::vector<uint32_t>* wallTileBaseByIndex = nullptr,
    const std::vector<uint32_t>* proxyTileBaseByIndex = nullptr
);

void packCapsulesBuffer(
    const std::vector<SceneMesh>& meshes,
    CapsulesBufferData& outData
);

} // namespace dx12
