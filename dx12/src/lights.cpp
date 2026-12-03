#include "lights.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace dx12 {

SceneLight createDefaultLight(LightType type, int index, const Vec3& pos) {
    SceneLight l;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "light-%d", index);
    l.id = buf;
    l.pos = pos;
    l.enabled = true;
    l.castShadows = true;
    l.showFixture = true;

    switch (type) {
        case LightType::Spot:
            l.name = "Spotlight " + std::to_string(index);
            l.type = LightType::Spot;
            l.yaw = 0.35f;
            l.pitch = -1.15f;
            l.color = {1.0f, 0.94f, 0.85f};
            l.intensity = 12.0f;
            l.range = 3.2f;
            l.innerAngleDeg = 18.0f;
            l.outerAngleDeg = 38.0f;
            l.tubeRadius = 0.022f;
            break;
        case LightType::Point:
            l.name = "Point Light " + std::to_string(index);
            l.type = LightType::Point;
            l.yaw = 0.0f;
            l.pitch = -1.57f;
            l.color = {0.95f, 0.85f, 1.0f};
            l.intensity = 8.0f;
            l.range = 2.8f;
            l.tubeRadius = 0.026f;
            break;
        case LightType::Directional:
            l.name = "Directional " + std::to_string(index);
            l.type = LightType::Directional;
            l.yaw = 0.7f;
            l.pitch = -0.85f;
            l.color = {1.0f, 0.96f, 0.9f};
            l.intensity = 4.0f;
            l.range = 10.0f;
            break;
        case LightType::Rect:
            l.name = "Rect Light " + std::to_string(index);
            l.type = LightType::Rect;
            l.yaw = 0.0f;
            l.pitch = -1.57f;
            l.color = {0.88f, 0.95f, 1.0f};
            l.intensity = 14.0f;
            l.range = 3.2f;
            l.width = 0.34f;
            l.height = 0.22f;
            break;
        case LightType::Torus:
            l.name = "Torus Light " + std::to_string(index);
            l.type = LightType::Torus;
            l.yaw = 0.0f;
            l.pitch = -1.57f;
            l.color = {1.0f, 0.72f, 0.38f};
            l.intensity = 12.0f;
            l.range = 3.0f;
            l.radius = 0.14f;
            l.tubeRadius = 0.018f;
            break;
        case LightType::Tube:
            l.name = "Tube Light " + std::to_string(index);
            l.type = LightType::Tube;
            l.yaw = 0.0f;
            l.pitch = -1.57f;
            l.color = {0.45f, 0.85f, 1.0f};
            l.intensity = 11.0f;
            l.range = 3.0f;
            l.length = 0.45f;
            l.tubeRadius = 0.018f;
            break;
    }
    return l;
}

void packLights(const std::vector<SceneLight>& lights, std::vector<LightGpu>& out) {
    out.resize(lights.size());
    for (size_t i = 0; i < lights.size(); i++) {
        const SceneLight& l = lights[i];
        LightGpu& g = out[i];
        Vec3 dir = lightDirection(l.yaw, l.pitch);

        float innerDeg = clampf(l.innerAngleDeg, 0.5f, 89.0f);
        float outerDeg = clampf(std::max(innerDeg + 0.5f, l.outerAngleDeg), 1.0f, 89.5f);
        float cosInner = std::cos((innerDeg * kPi) / 180.0f);
        float cosOuter = std::cos((outerDeg * kPi) / 180.0f);

        g.pos[0] = l.pos.x;
        g.pos[1] = l.pos.y;
        g.pos[2] = l.pos.z;
        g.intensity = std::max(0.0f, l.intensity);

        g.dir[0] = dir.x;
        g.dir[1] = dir.y;
        g.dir[2] = dir.z;
        g.cosInner = (l.type == LightType::Rect)
            ? ((l.projectorTexId >= 1) ? static_cast<float>(l.projectorTexId) : -1.0f)
            : cosInner;

        g.color[0] = clampf(l.color.x, 0.0f, 1.0f);
        g.color[1] = clampf(l.color.y, 0.0f, 1.0f);
        g.color[2] = clampf(l.color.z, 0.0f, 1.0f);
        g.cosOuter = cosOuter;

        g.range = std::max(0.05f, l.range);
        g.castShadows = l.castShadows ? 1u : 0u;
        g.enabled = l.enabled ? 1u : 0u;
        g.lightType = static_cast<uint32_t>(l.type);

        float shapeX = 0.0f;
        float shapeY = 0.0f;
        if (l.type == LightType::Rect) {
            shapeX = std::max(0.02f, l.width * 0.5f);
            shapeY = std::max(0.02f, l.height * 0.5f);
        } else if (l.type == LightType::Torus) {
            shapeX = std::max(0.02f, l.radius);
            shapeY = std::max(0.005f, l.tubeRadius);
        } else if (l.type == LightType::Tube) {
            shapeX = std::max(0.02f, l.length * 0.5f);
            shapeY = std::max(0.005f, l.tubeRadius);
        } else if (l.type == LightType::Spot) {
            shapeX = (l.projectorTexId >= 0) ? static_cast<float>(l.projectorTexId) : -1.0f;
            shapeY = std::max(0.004f, l.tubeRadius);
        } else if (l.type == LightType::Point) {
            shapeY = std::max(0.004f, l.tubeRadius);
        }

        g.shape[0] = shapeX;
        g.shape[1] = shapeY;
        g.shape[2] = l.twoSided ? 1.0f : 0.0f;
        g.shape[3] = l.showFixture ? 1.0f : 0.0f;
    }
}

} // namespace dx12
