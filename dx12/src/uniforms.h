#pragma once

#include "camera.h"
#include "dx12_math.h"

#include <algorithm>
#include <cstdint>

namespace dx12 {

enum class QualityPreset : uint32_t {
    Low = 0,
    Medium = 1,
    High = 2,
    Ultra = 3,
};

struct QualityConfig {
    const char* name;
    uint32_t code;
    uint32_t cascadeStride;
};

inline QualityConfig getQualityConfig(QualityPreset q) {
    switch (q) {
        case QualityPreset::Low:    return {"Low", 0u, 3u};
        case QualityPreset::Medium: return {"Medium", 1u, 2u};
        case QualityPreset::High:   return {"High", 2u, 1u};
        case QualityPreset::Ultra:  return {"Ultra", 3u, 1u};
    }
    return {"Medium", 1u, 2u};
}

enum class LightingMode {
    Live,
    Interval,
    Baked,
};

enum class GiMethod : uint32_t {
    Default = 0,
    Cascades3d = 1,
};

enum class DebugProbeMode : uint32_t {
    ShIrradiance = 0,
    Validity = 1,
    MeanDistance = 2,
};

struct RoomWallsState {
    float xMin = -0.35f;
    float xMax = 1.35f;
    float yMin = 0.0f;
    float yMax = 0.65f;
    float zMin = -0.35f;
    float zMax = 1.35f;
    float wallZ = 0.35f;
};

struct RadianceVolumeState {
    Vec3 origin{0.5f, 0.325f, 0.5f};
    Vec3 size{1.7f, 0.65f, 1.7f};
};

inline RadianceVolumeState createDefaultRadianceVolume(const RoomWallsState& walls, float roomScale) {
    float S = std::max(0.25f, roomScale);
    return {
        {
            (walls.xMin + walls.xMax) * 0.5f * S,
            (walls.yMin + walls.yMax) * 0.5f * S,
            (walls.zMin + walls.zMax) * 0.5f * S,
        },
        {
            std::max(0.2f * S, (walls.xMax - walls.xMin) * S),
            std::max(0.2f * S, (walls.yMax - walls.yMin) * S),
            std::max(0.2f * S, (walls.zMax - walls.zMin) * S),
        }
    };
}

struct VolumetricState {
    bool enabled = false;
    float density = 0.45f;
    float anisotropy = 0.58f;
    float maxDistance = 6.0f;
    float intensity = 1.25f;
};

enum class IblPreset : uint32_t {
    Procedural = 0,
    Studio = 1,
    Cathedral = 2,
    Neon = 3,
    Sunset = 4,
    Custom = 5,
};

struct IblState {
    bool enabled = true;
    IblPreset preset = IblPreset::Studio;
    int32_t texId = 6; // -1 = procedural sky, >= 1 = PBR_TEX array layer
    float intensity = 0.85f;
    float rotationDeg = 0.0f;
    bool showBackground = true;
    float diffuseWeight = 0.35f;
};

struct PrevCameraState {
    Vec3 pos{};
    Vec3 right{};
    Vec3 up{};
    Vec3 forward{};
    bool historyValid = false;
};

// Exact 272-byte cbuffer matching UniformsCB in shaders/common.hlsli.
struct alignas(16) UniformsData {
    float camPos[3];
    float animTime;
    float camRight[3];
    float cameraMode;
    float camUp[3];
    uint32_t meshCount;
    float camForward[3];
    int32_t selectedMesh;
    float resolution[2];
    float frameIndex;
    float scene;
    float roomScale;
    uint32_t lightCount;
    uint32_t showRoom;
    uint32_t quality;
    float wallMin[4];
    float wallMax[4];
    float radMin[4];
    float radMax[4];
    float prevCamPos[3];
    float taaBlend;
    float prevCamRight[3];
    float jitterX;
    float prevCamUp[3];
    float jitterY;
    float prevCamForward[3];
    uint32_t taaFlags;
    float volParams[4];
    float ssaoParams[4];
    float iblParams[4];
};

static_assert(sizeof(UniformsData) == 272, "UniformsData must be exactly 272 bytes");

inline void packUniforms(
    UniformsData& u,
    const Camera& cam,
    uint32_t width,
    uint32_t height,
    float animTime,
    float cameraMode,
    uint32_t frameIndex,
    int scene,
    uint32_t meshCount,
    int32_t selectedMesh,
    float roomScale,
    uint32_t lightCount,
    bool showRoom,
    uint32_t qualityCode,
    const RoomWallsState& walls,
    bool debugCascadeBounds,
    const RadianceVolumeState& radVol,
    const PrevCameraState* prevCam,
    Vec2 jitter,
    float taaBlend,
    bool taaEnabled,
    bool softShadows,
    bool tlasEnabled,
    const VolumetricState& vol,
    bool ssaoEnabled,
    float ssaoIntensity,
    bool rasterOnly,
    const IblState& ibl,
    bool debugProbeGrid = false,
    DebugProbeMode debugProbeMode = DebugProbeMode::ShIrradiance,
    float debugProbeScale = 1.0f,
    bool debugProbeHideInvalid = false,
    uint32_t studioMask = 0u,
    uint32_t giAccumBase = 0u,
    uint32_t wallFaceCount = 0u,
    GiMethod giMethod = GiMethod::Default
) {
    CameraBasis b = cam.basis();
    float S = std::max(0.25f, roomScale);

    u.camPos[0] = cam.pos.x;
    u.camPos[1] = cam.pos.y;
    u.camPos[2] = cam.pos.z;
    u.animTime = animTime;

    u.camRight[0] = b.right.x;
    u.camRight[1] = b.right.y;
    u.camRight[2] = b.right.z;
    u.cameraMode = cameraMode;

    u.camUp[0] = b.up.x;
    u.camUp[1] = b.up.y;
    u.camUp[2] = b.up.z;
    u.meshCount = meshCount;

    u.camForward[0] = b.forward.x;
    u.camForward[1] = b.forward.y;
    u.camForward[2] = b.forward.z;
    u.selectedMesh = selectedMesh;

    u.resolution[0] = static_cast<float>(std::max(1u, width));
    u.resolution[1] = static_cast<float>(std::max(1u, height));
    u.frameIndex = static_cast<float>(frameIndex);
    u.scene = static_cast<float>(scene);

    u.roomScale = S;
    u.lightCount = lightCount;
    u.showRoom = showRoom ? 1u : 0u;
    u.quality = qualityCode;

    u.wallMin[0] = walls.xMin;
    u.wallMin[1] = walls.yMin;
    u.wallMin[2] = walls.zMin;
    u.wallMin[3] = walls.wallZ;

    u.wallMax[0] = walls.xMax;
    u.wallMax[1] = walls.yMax;
    u.wallMax[2] = walls.zMax;
    u.wallMax[3] = debugCascadeBounds ? 1.0f : 0.0f;

    float hx = std::max(0.1f * S, std::abs(radVol.size.x) * 0.5f);
    float hy = std::max(0.1f * S, std::abs(radVol.size.y) * 0.5f);
    float hz = std::max(0.1f * S, std::abs(radVol.size.z) * 0.5f);
    u.radMin[0] = radVol.origin.x - hx;
    u.radMin[1] = radVol.origin.y - hy;
    u.radMin[2] = radVol.origin.z - hz;
    u.radMin[3] = 0.0f;

    u.radMax[0] = radVol.origin.x + hx;
    u.radMax[1] = radVol.origin.y + hy;
    u.radMax[2] = radVol.origin.z + hz;
    u.radMax[3] = 0.0f;

    if (prevCam && prevCam->historyValid) {
        u.prevCamPos[0] = prevCam->pos.x;
        u.prevCamPos[1] = prevCam->pos.y;
        u.prevCamPos[2] = prevCam->pos.z;
        u.taaBlend = taaBlend;

        u.prevCamRight[0] = prevCam->right.x;
        u.prevCamRight[1] = prevCam->right.y;
        u.prevCamRight[2] = prevCam->right.z;

        u.prevCamUp[0] = prevCam->up.x;
        u.prevCamUp[1] = prevCam->up.y;
        u.prevCamUp[2] = prevCam->up.z;

        u.prevCamForward[0] = prevCam->forward.x;
        u.prevCamForward[1] = prevCam->forward.y;
        u.prevCamForward[2] = prevCam->forward.z;
    } else {
        u.prevCamPos[0] = cam.pos.x;
        u.prevCamPos[1] = cam.pos.y;
        u.prevCamPos[2] = cam.pos.z;
        u.taaBlend = 0.0f;

        u.prevCamRight[0] = b.right.x;
        u.prevCamRight[1] = b.right.y;
        u.prevCamRight[2] = b.right.z;

        u.prevCamUp[0] = b.up.x;
        u.prevCamUp[1] = b.up.y;
        u.prevCamUp[2] = b.up.z;

        u.prevCamForward[0] = b.forward.x;
        u.prevCamForward[1] = b.forward.y;
        u.prevCamForward[2] = b.forward.z;
    }

    u.jitterX = jitter.x;
    u.jitterY = jitter.y;

    uint32_t probeModeBits = (static_cast<uint32_t>(debugProbeMode) & 3u) << 9u;
    uint32_t studioMaskBits = (studioMask & 0x7fu) << 12u;
    uint32_t cascades3dBit = (giMethod == GiMethod::Cascades3d) ? 524288u : 0u;
    u.taaFlags =
        (taaEnabled ? 1u : 0u) |
        (softShadows ? 2u : 0u) |
        (tlasEnabled ? 4u : 0u) |
        (ssaoEnabled ? 8u : 0u) |
        ((vol.enabled && vol.density > 1e-4f && lightCount > 0) ? 16u : 0u) |
        (rasterOnly ? 32u : 0u) |
        (ibl.enabled ? 64u : 0u) |
        (ibl.showBackground ? 128u : 0u) |
        (debugProbeGrid ? 256u : 0u) |
        probeModeBits |
        (debugProbeHideInvalid ? 2048u : 0u) |
        studioMaskBits |
        cascades3dBit;

    u.volParams[0] = vol.enabled ? std::max(0.0f, vol.density) : 0.0f;
    u.volParams[1] = clampf(vol.anisotropy, -0.4f, 0.92f);
    u.volParams[2] = std::max(0.25f, vol.maxDistance);
    u.volParams[3] = std::max(0.0f, vol.intensity);

    u.ssaoParams[0] = clampf(ssaoIntensity, 0.0f, 2.0f);
    u.ssaoParams[1] = clampf(debugProbeScale, 0.2f, 2.0f);
    u.ssaoParams[2] = static_cast<float>(giAccumBase);
    u.ssaoParams[3] = static_cast<float>(wallFaceCount);

    u.iblParams[0] = std::max(0.0f, ibl.intensity);
    u.iblParams[1] = (ibl.rotationDeg * kPi) / 180.0f;
    u.iblParams[2] = static_cast<float>(ibl.texId);
    u.iblParams[3] = clampf(ibl.diffuseWeight, 0.0f, 2.0f);
}

} // namespace dx12
