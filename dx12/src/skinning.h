#pragma once

#include "dx12_math.h"

#include <cstdint>
#include <string>
#include <vector>

namespace dx12 {

enum class SkinInterpolation {
    Linear,
    Step,
    Cubicspline,
};

enum class SkinTargetPath {
    Translation,
    Rotation,
    Scale,
};

struct SkinTransform {
    Vec3 t{0.0f, 0.0f, 0.0f};
    Quat r{0.0f, 0.0f, 0.0f, 1.0f};
    Vec3 s{1.0f, 1.0f, 1.0f};
};

struct SkinNode {
    int32_t parent = -1;
    Vec3 t{0.0f, 0.0f, 0.0f};
    Quat r{0.0f, 0.0f, 0.0f, 1.0f};
    Vec3 s{1.0f, 1.0f, 1.0f};
    bool hasFixedMatrix = false;
    Mat4 fixedMatrix = Mat4::identity();
};

struct SkinSampler {
    std::vector<float> times;
    std::vector<float> values;
    SkinInterpolation interpolation = SkinInterpolation::Linear;
};

struct SkinChannel {
    uint32_t targetNode = 0;
    SkinTargetPath path = SkinTargetPath::Translation;
    uint32_t samplerIndex = 0;
};

struct SkinClip {
    std::string name;
    float duration = 1.0f;
    std::vector<SkinSampler> samplers;
    std::vector<SkinChannel> channels;
};

struct BoneCapsule {
    uint32_t jointIndex = 0;
    Vec3 localA{};
    Vec3 localB{};
    float radius = 0.05f;
};

struct WorldCapsule {
    Vec3 a{};
    Vec3 b{};
    float radius = 0.05f;
};

struct SkinnedRigData {
    std::vector<Vec3> bindPos;
    std::vector<Vec3> bindNorm;
    std::vector<Vec2> uvs;
    std::vector<uint32_t> indices;
    Vec3 normScale{1.0f, 1.0f, 1.0f};
    Vec3 normOffset{0.0f, 0.0f, 0.0f};

    uint32_t jointCount = 0;
    std::vector<SkinNode> nodes;
    std::vector<uint32_t> jointNodeIndices;
    int32_t meshNodeIndex = -1;
    std::vector<Mat4> inverseBindMatrices;

    std::vector<uint16_t> joints0;  // 4 per vertex
    std::vector<float> weights0;    // 4 per vertex
    std::vector<SkinClip> clips;
    uint32_t activeClip = 0;

    std::vector<BoneCapsule> capsules;
    std::vector<Mat4> poseJointMeshMatrices;
};

struct SkinnedMeshPayload {
    std::vector<float> positions; // flat xyz
    std::vector<float> normals;   // flat xyz
    std::vector<float> uvs;       // flat uv
    std::vector<uint32_t> indices;
    SkinnedRigData rig;
};

Mat4 composeTRS(const Vec3& t, const Quat& r, const Vec3& s);
Mat4 mulMat4(const Mat4& a, const Mat4& b);
Mat4 invertMat4(const Mat4& m);

void evaluateSkinPose(
    const SkinnedRigData& rig,
    float timeSec,
    uint32_t clipIndex,
    std::vector<Mat4>& outSkinMats,
    std::vector<Mat4>& outJointMeshMats
);

void evaluateSkinMatrices(
    const SkinnedRigData& rig,
    float timeSec,
    uint32_t clipIndex,
    std::vector<Mat4>& outSkinMats
);

std::vector<BoneCapsule> extractBoneCapsules(
    const SkinnedRigData& rig,
    uint32_t maxCapsulesPerRig = 48
);

uint32_t transformBoneCapsulesToWorld(
    const SkinnedRigData& rig,
    const Vec3& meshPos,
    float meshScale,
    float meshRotY,
    std::vector<WorldCapsule>& outCapsules,
    uint32_t maxOut
);

SkinnedMeshPayload createProceduralSkinnedRig(uint32_t clipIndex = 0);

} // namespace dx12
