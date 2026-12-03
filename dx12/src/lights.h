#pragma once

#include "dx12_math.h"

#include <cstdint>
#include <string>
#include <vector>

namespace dx12 {

enum class LightType : uint32_t {
    Spot = 0,
    Point = 1,
    Directional = 2,
    Rect = 3,
    Torus = 4,
    Tube = 5,
};

struct SceneLight {
    std::string id;
    std::string name;
    LightType type = LightType::Spot;
    bool enabled = true;
    Vec3 pos{0.5f, 0.52f, 0.5f};
    float yaw = 0.0f;
    float pitch = -1.25f;
    Vec3 color{1.0f, 0.95f, 0.88f};
    float intensity = 10.0f;
    float range = 2.6f;
    float innerAngleDeg = 22.0f;
    float outerAngleDeg = 42.0f;
    bool castShadows = true;
    float width = 0.34f;
    float height = 0.22f;
    float radius = 0.14f;
    float tubeRadius = 0.022f;
    float length = 0.45f;
    bool twoSided = false;
    bool showFixture = true;
    int32_t projectorTexId = -1; // -1 = none, >= 1 = PBR_TEX layer
    std::string projectorName;
};

struct alignas(16) LightGpu {
    float pos[3];
    float intensity;
    float dir[3];
    float cosInner;
    float color[3];
    float cosOuter;
    float range;
    uint32_t castShadows;
    uint32_t enabled;
    uint32_t lightType;
    float shape[4]; // x = hx / R / hl, y = hy / tubeR, z = twoSided, w = showFixture
};

static_assert(sizeof(LightGpu) == 80, "LightGpu must be exactly 80 bytes");

SceneLight createDefaultLight(LightType type, int index, const Vec3& pos);
void packLights(const std::vector<SceneLight>& lights, std::vector<LightGpu>& out);

} // namespace dx12
