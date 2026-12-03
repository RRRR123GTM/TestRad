#pragma once

#include "lights.h"
#include "scene_meshes.h"
#include "uniforms.h"

#include <array>
#include <string>
#include <vector>

namespace dx12 {

enum class HousePresetId {
    Pentagon = 0,
    LShape = 1,
    Courtyard = 2,
};

struct WallSegmentOptions {
    float floorY = 0.0f;
    float height = 0.86f;
    float thickness = 0.065f;
    Vec3 color{0.91f, 0.88f, 0.82f};
    float roughness = 0.78f;
    float metallic = 0.0f;
    WallOpeningType opening = WallOpeningType::Solid;
    bool miterExtend = true;
};

struct HousePresetResult {
    std::string name;
    std::vector<SceneMesh> meshes;
    std::vector<SceneLight> lights;
    Vec3 cameraPos{1.2f, 0.48f, 2.1f};
    Vec3 cameraTarget{0.0f, 0.36f, 0.1f};
    RadianceVolumeState radianceVolume{};
};

struct FloorWallFootprint {
    std::string id;
    float x0 = 0, z0 = 0;
    float x1 = 0, z1 = 0;
    float thickness = 0.065f;
    float height = 0.86f;
    Vec3 color{0.9f, 0.9f, 0.9f};
    bool isSlab = false;
    WallOpeningType opening = WallOpeningType::Solid;
};

std::vector<SceneMesh> buildWallSegmentMeshes(
    float x0,
    float z0,
    float x1,
    float z1,
    const WallSegmentOptions& opts,
    const std::string& idPrefix,
    const std::string& labelBase = "Wall"
);

std::vector<SceneMesh> carveWallOpening(
    const SceneMesh& wall,
    WallOpeningType opening,
    const std::string& idPrefix
);

bool isWallSlab(const SceneMesh& m);
std::vector<FloorWallFootprint> extractWallFootprints(const std::vector<SceneMesh>& meshes);
std::vector<std::array<float, 2>> extractWallEndpointsXZ(const std::vector<SceneMesh>& meshes);

bool snapFloorPoint(
    float rawX,
    float rawZ,
    const std::vector<SceneMesh>& meshes,
    const std::vector<std::array<float, 2>>& extraPts,
    float gridStep,
    float endpointSnapRadius,
    float& outX,
    float& outZ
);

RadianceVolumeState computeHouseRadianceBounds(const std::vector<SceneMesh>& meshes, float S);
SceneMesh createGroundYardMesh(float S, float cx = 0.0f, float cz = 0.0f);
HousePresetResult buildHousePreset(HousePresetId preset, float S);

} // namespace dx12
