#include "skinning.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace dx12 {

namespace {

Quat quatFromAxisAngle(float ax, float ay, float az, float angle) {
    float half = angle * 0.5f;
    float s = std::sin(half);
    Vec3 n = normalize3({ax, ay, az});
    return {n.x * s, n.y * s, n.z * s, std::cos(half)};
}

Quat quatNormalize(Quat q) {
    float len = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (len < 1e-8f) return {0.0f, 0.0f, 0.0f, 1.0f};
    float inv = 1.0f / len;
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

Quat quatSlerp(Quat a, Quat b, float t) {
    float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    if (dot < 0.0f) {
        b = {-b.x, -b.y, -b.z, -b.w};
        dot = -dot;
    }
    if (dot > 0.9995f) {
        return quatNormalize({
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t
        });
    }
    float theta0 = std::acos(clampf(dot, -1.0f, 1.0f));
    float theta = theta0 * t;
    float sinTheta = std::sin(theta);
    float sinTheta0 = std::sin(theta0);
    float s0 = std::cos(theta) - (dot * sinTheta) / sinTheta0;
    float s1 = sinTheta / sinTheta0;
    return {
        s0 * a.x + s1 * b.x,
        s0 * a.y + s1 * b.y,
        s0 * a.z + s1 * b.z,
        s0 * a.w + s1 * b.w
    };
}

Mat4 translationMat4(float tx, float ty, float tz) {
    Mat4 m = Mat4::identity();
    m.m[12] = tx;
    m.m[13] = ty;
    m.m[14] = tz;
    return m;
}

void sampleVec3Channel(const SkinSampler& smp, float t, Vec3& out) {
    const size_t n = smp.times.size();
    if (n == 0 || smp.values.size() < 3) return;
    if (n == 1 || t <= smp.times[0]) {
        size_t base = (smp.interpolation == SkinInterpolation::Cubicspline) ? 3 : 0;
        if (base + 2 < smp.values.size()) {
            out = {smp.values[base], smp.values[base + 1], smp.values[base + 2]};
        }
        return;
    }
    if (t >= smp.times[n - 1]) {
        size_t base = (smp.interpolation == SkinInterpolation::Cubicspline)
            ? ((n - 1) * 9 + 3) : ((n - 1) * 3);
        if (base + 2 < smp.values.size()) {
            out = {smp.values[base], smp.values[base + 1], smp.values[base + 2]};
        }
        return;
    }

    size_t lo = 0, hi = n - 1;
    while (lo + 1 < hi) {
        size_t mid = (lo + hi) >> 1;
        if (smp.times[mid] <= t) lo = mid;
        else hi = mid;
    }
    float t0 = smp.times[lo];
    float t1 = smp.times[hi];
    float dt = t1 - t0;
    float alpha = dt > 1e-6f ? clampf((t - t0) / dt, 0.0f, 1.0f) : 0.0f;

    if (smp.interpolation == SkinInterpolation::Step) {
        size_t b = lo * 3;
        if (b + 2 < smp.values.size()) {
            out = {smp.values[b], smp.values[b + 1], smp.values[b + 2]};
        }
        return;
    }

    if (smp.interpolation == SkinInterpolation::Cubicspline) {
        float u = alpha, u2 = u * u, u3 = u2 * u;
        float h00 = 2 * u3 - 3 * u2 + 1;
        float h10 = u3 - 2 * u2 + u;
        float h01 = -2 * u3 + 3 * u2;
        float h11 = u3 - u2;
        size_t i0 = lo * 9, i1 = hi * 9;
        if (i1 + 8 < smp.values.size()) {
            out = {
                h00 * smp.values[i0 + 3] + h10 * dt * smp.values[i0 + 6] + h01 * smp.values[i1 + 3] + h11 * dt * smp.values[i1 + 0],
                h00 * smp.values[i0 + 4] + h10 * dt * smp.values[i0 + 7] + h01 * smp.values[i1 + 4] + h11 * dt * smp.values[i1 + 1],
                h00 * smp.values[i0 + 5] + h10 * dt * smp.values[i0 + 8] + h01 * smp.values[i1 + 5] + h11 * dt * smp.values[i1 + 2]
            };
        }
        return;
    }

    size_t i0 = lo * 3, i1 = hi * 3;
    if (i1 + 2 < smp.values.size()) {
        out = {
            smp.values[i0]     + (smp.values[i1]     - smp.values[i0])     * alpha,
            smp.values[i0 + 1] + (smp.values[i1 + 1] - smp.values[i0 + 1]) * alpha,
            smp.values[i0 + 2] + (smp.values[i1 + 2] - smp.values[i0 + 2]) * alpha
        };
    }
}

void sampleQuatChannel(const SkinSampler& smp, float t, Quat& out) {
    const size_t n = smp.times.size();
    if (n == 0 || smp.values.size() < 4) return;
    if (n == 1 || t <= smp.times[0]) {
        size_t b = (smp.interpolation == SkinInterpolation::Cubicspline) ? 4 : 0;
        if (b + 3 < smp.values.size()) {
            out = quatNormalize({smp.values[b], smp.values[b + 1], smp.values[b + 2], smp.values[b + 3]});
        }
        return;
    }
    if (t >= smp.times[n - 1]) {
        size_t b = (smp.interpolation == SkinInterpolation::Cubicspline) ? ((n - 1) * 12 + 4) : ((n - 1) * 4);
        if (b + 3 < smp.values.size()) {
            out = quatNormalize({smp.values[b], smp.values[b + 1], smp.values[b + 2], smp.values[b + 3]});
        }
        return;
    }

    size_t lo = 0, hi = n - 1;
    while (lo + 1 < hi) {
        size_t mid = (lo + hi) >> 1;
        if (smp.times[mid] <= t) lo = mid;
        else hi = mid;
    }
    float t0 = smp.times[lo];
    float t1 = smp.times[hi];
    float dt = t1 - t0;
    float alpha = dt > 1e-6f ? clampf((t - t0) / dt, 0.0f, 1.0f) : 0.0f;

    if (smp.interpolation == SkinInterpolation::Step) {
        size_t b = lo * 4;
        if (b + 3 < smp.values.size()) {
            out = quatNormalize({smp.values[b], smp.values[b + 1], smp.values[b + 2], smp.values[b + 3]});
        }
        return;
    }

    if (smp.interpolation == SkinInterpolation::Cubicspline) {
        float u = alpha, u2 = u * u, u3 = u2 * u;
        float h00 = 2 * u3 - 3 * u2 + 1;
        float h10 = u3 - 2 * u2 + u;
        float h01 = -2 * u3 + 3 * u2;
        float h11 = u3 - u2;
        size_t i0 = lo * 12, i1 = hi * 12;
        if (i1 + 11 < smp.values.size()) {
            out = quatNormalize({
                h00 * smp.values[i0 + 4] + h10 * dt * smp.values[i0 + 8]  + h01 * smp.values[i1 + 4] + h11 * dt * smp.values[i1 + 0],
                h00 * smp.values[i0 + 5] + h10 * dt * smp.values[i0 + 9]  + h01 * smp.values[i1 + 5] + h11 * dt * smp.values[i1 + 1],
                h00 * smp.values[i0 + 6] + h10 * dt * smp.values[i0 + 10] + h01 * smp.values[i1 + 6] + h11 * dt * smp.values[i1 + 2],
                h00 * smp.values[i0 + 7] + h10 * dt * smp.values[i0 + 11] + h01 * smp.values[i1 + 7] + h11 * dt * smp.values[i1 + 3]
            });
        }
        return;
    }

    size_t i0 = lo * 4, i1 = hi * 4;
    if (i1 + 3 < smp.values.size()) {
        Quat q0{smp.values[i0], smp.values[i0 + 1], smp.values[i0 + 2], smp.values[i0 + 3]};
        Quat q1{smp.values[i1], smp.values[i1 + 1], smp.values[i1 + 2], smp.values[i1 + 3]};
        out = quatSlerp(q0, q1, alpha);
    }
}

struct RigBuilder {
    std::vector<float> pos;
    std::vector<float> norm;
    std::vector<float> uv;
    std::vector<uint32_t> idx;
    std::vector<uint16_t> jnt;
    std::vector<float> wgt;

    void addBox(
        float cx, float cy, float cz,
        float hx, float hy, float hz,
        const std::vector<std::pair<uint16_t, float>>& weights
    ) {
        uint16_t j4[4]{0, 0, 0, 0};
        float w4[4]{1, 0, 0, 0};
        float sum = 0.0f;
        for (size_t k = 0; k < 4 && k < weights.size(); k++) {
            j4[k] = weights[k].first;
            w4[k] = weights[k].second;
            sum += w4[k];
        }
        if (sum > 1e-6f) {
            for (float& w : w4) w /= sum;
        }

        struct FaceDef { float n[3]; float c[4][3]; };
        static const FaceDef faces[6] = {
            {{ 1, 0, 0}, {{ 1,-1,-1}, { 1, 1,-1}, { 1, 1, 1}, { 1,-1, 1}}},
            {{-1, 0, 0}, {{-1,-1, 1}, {-1, 1, 1}, {-1, 1,-1}, {-1,-1,-1}}},
            {{ 0, 1, 0}, {{-1, 1,-1}, {-1, 1, 1}, { 1, 1, 1}, { 1, 1,-1}}},
            {{ 0,-1, 0}, {{-1,-1, 1}, {-1,-1,-1}, { 1,-1,-1}, { 1,-1, 1}}},
            {{ 0, 0, 1}, {{-1,-1, 1}, { 1,-1, 1}, { 1, 1, 1}, {-1, 1, 1}}},
            {{ 0, 0,-1}, {{ 1,-1,-1}, {-1,-1,-1}, {-1, 1,-1}, { 1, 1,-1}}},
        };
        static const float faceUv[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};

        for (const auto& f : faces) {
            uint32_t base = static_cast<uint32_t>(pos.size() / 3);
            for (int k = 0; k < 4; k++) {
                pos.push_back(cx + f.c[k][0] * hx);
                pos.push_back(cy + f.c[k][1] * hy);
                pos.push_back(cz + f.c[k][2] * hz);
                norm.push_back(f.n[0]);
                norm.push_back(f.n[1]);
                norm.push_back(f.n[2]);
                uv.push_back(faceUv[k][0]);
                uv.push_back(faceUv[k][1]);
                for (int i = 0; i < 4; i++) {
                    jnt.push_back(j4[i]);
                    wgt.push_back(w4[i]);
                }
            }
            idx.push_back(base); idx.push_back(base + 1); idx.push_back(base + 2);
            idx.push_back(base); idx.push_back(base + 2); idx.push_back(base + 3);
        }
    }

    void addSegmentedLimb(
        float cx, float yTop, float yBot, float rTop, float rBot,
        int segs, uint16_t jTop, uint16_t jBot, float cz = 0.0f
    ) {
        const int rings = 3;
        std::vector<uint32_t> ringStarts;
        for (int r = 0; r <= rings; r++) {
            float v = static_cast<float>(r) / static_cast<float>(rings);
            float y = yTop + (yBot - yTop) * v;
            float rad = rTop + (rBot - rTop) * v;
            float wBot = v;
            float wTop = 1.0f - v;
            uint32_t start = static_cast<uint32_t>(pos.size() / 3);
            ringStarts.push_back(start);

            for (int s = 0; s <= segs; s++) {
                float u = static_cast<float>(s) / static_cast<float>(segs);
                float ang = u * 2.0f * kPi;
                float nx = std::cos(ang);
                float nz = std::sin(ang);
                pos.push_back(cx + nx * rad);
                pos.push_back(y);
                pos.push_back(cz + nz * rad);
                norm.push_back(nx);
                norm.push_back(0.0f);
                norm.push_back(nz);
                uv.push_back(u);
                uv.push_back(v);
                jnt.push_back(jTop); jnt.push_back(jBot); jnt.push_back(0); jnt.push_back(0);
                wgt.push_back(wTop); wgt.push_back(wBot); wgt.push_back(0.0f); wgt.push_back(0.0f);
            }
        }

        for (int r = 0; r < rings; r++) {
            for (int s = 0; s < segs; s++) {
                uint32_t a = ringStarts[r] + static_cast<uint32_t>(s);
                uint32_t b = a + 1;
                uint32_t c = ringStarts[r + 1] + static_cast<uint32_t>(s);
                uint32_t d = c + 1;
                idx.push_back(a); idx.push_back(c); idx.push_back(b);
                idx.push_back(b); idx.push_back(c); idx.push_back(d);
            }
        }
    }
};

} // namespace

Mat4 composeTRS(const Vec3& t, const Quat& r, const Vec3& s) {
    float x = r.x, y = r.y, z = r.z, w = r.w;
    float x2 = x + x, y2 = y + y, z2 = z + z;
    float xx = x * x2, xy = x * y2, xz = x * z2;
    float yy = y * y2, yz = y * z2, zz = z * z2;
    float wx = w * x2, wy = w * y2, wz = w * z2;

    Mat4 out{};
    out.m[0] = (1.0f - (yy + zz)) * s.x;
    out.m[1] = (xy + wz) * s.x;
    out.m[2] = (xz - wy) * s.x;
    out.m[3] = 0.0f;

    out.m[4] = (xy - wz) * s.y;
    out.m[5] = (1.0f - (xx + zz)) * s.y;
    out.m[6] = (yz + wx) * s.y;
    out.m[7] = 0.0f;

    out.m[8] = (xz + wy) * s.z;
    out.m[9] = (yz - wx) * s.z;
    out.m[10] = (1.0f - (xx + yy)) * s.z;
    out.m[11] = 0.0f;

    out.m[12] = t.x;
    out.m[13] = t.y;
    out.m[14] = t.z;
    out.m[15] = 1.0f;
    return out;
}

Mat4 mulMat4(const Mat4& a, const Mat4& b) {
    Mat4 out{};
    for (int col = 0; col < 4; col++) {
        float b0 = b.m[col * 4 + 0];
        float b1 = b.m[col * 4 + 1];
        float b2 = b.m[col * 4 + 2];
        float b3 = b.m[col * 4 + 3];
        out.m[col * 4 + 0] = a.m[0] * b0 + a.m[4] * b1 + a.m[8]  * b2 + a.m[12] * b3;
        out.m[col * 4 + 1] = a.m[1] * b0 + a.m[5] * b1 + a.m[9]  * b2 + a.m[13] * b3;
        out.m[col * 4 + 2] = a.m[2] * b0 + a.m[6] * b1 + a.m[10] * b2 + a.m[14] * b3;
        out.m[col * 4 + 3] = a.m[3] * b0 + a.m[7] * b1 + a.m[11] * b2 + a.m[15] * b3;
    }
    return out;
}

Mat4 invertMat4(const Mat4& mat) {
    const auto& m = mat.m;
    float a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
    float a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
    float a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
    float a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

    float b00 = a00 * a11 - a01 * a10;
    float b01 = a00 * a12 - a02 * a10;
    float b02 = a00 * a13 - a03 * a10;
    float b03 = a01 * a12 - a02 * a11;
    float b04 = a01 * a13 - a03 * a11;
    float b05 = a02 * a13 - a03 * a12;
    float b06 = a20 * a31 - a21 * a30;
    float b07 = a20 * a32 - a22 * a30;
    float b08 = a20 * a33 - a23 * a30;
    float b09 = a21 * a32 - a22 * a31;
    float b10 = a21 * a33 - a23 * a31;
    float b11 = a22 * a33 - a23 * a32;

    float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (std::abs(det) < 1e-12f) return Mat4::identity();
    float invDet = 1.0f / det;

    Mat4 out{};
    out.m[0]  = ( a11 * b11 - a12 * b10 + a13 * b09) * invDet;
    out.m[1]  = (-a01 * b11 + a02 * b10 - a03 * b09) * invDet;
    out.m[2]  = ( a31 * b05 - a32 * b04 + a33 * b03) * invDet;
    out.m[3]  = (-a21 * b05 + a22 * b04 - a23 * b03) * invDet;
    out.m[4]  = (-a10 * b11 + a12 * b08 - a13 * b07) * invDet;
    out.m[5]  = ( a00 * b11 - a02 * b08 + a03 * b07) * invDet;
    out.m[6]  = (-a30 * b05 + a32 * b02 - a33 * b01) * invDet;
    out.m[7]  = ( a20 * b05 - a22 * b02 + a23 * b01) * invDet;
    out.m[8]  = ( a10 * b10 - a11 * b08 + a13 * b06) * invDet;
    out.m[9]  = (-a00 * b10 + a01 * b08 - a03 * b06) * invDet;
    out.m[10] = ( a30 * b04 - a31 * b02 + a33 * b00) * invDet;
    out.m[11] = (-a20 * b04 + a21 * b02 - a23 * b00) * invDet;
    out.m[12] = (-a10 * b09 + a11 * b07 - a12 * b06) * invDet;
    out.m[13] = ( a00 * b09 - a01 * b07 + a02 * b06) * invDet;
    out.m[14] = (-a30 * b03 + a31 * b01 - a32 * b00) * invDet;
    out.m[15] = ( a20 * b03 - a21 * b01 + a22 * b00) * invDet;
    return out;
}

void evaluateSkinPose(
    const SkinnedRigData& rig,
    float timeSec,
    uint32_t clipIndex,
    std::vector<Mat4>& outSkinMats,
    std::vector<Mat4>& outJointMeshMats
) {
    const uint32_t N = static_cast<uint32_t>(rig.nodes.size());
    const uint32_t J = rig.jointCount;
    outSkinMats.resize(J);
    outJointMeshMats.resize(J);
    if (N == 0 || J == 0) return;

    std::vector<Vec3> curT(N);
    std::vector<Quat> curR(N);
    std::vector<Vec3> curS(N);
    std::vector<bool> animated(N, false);

    for (uint32_t i = 0; i < N; i++) {
        curT[i] = rig.nodes[i].t;
        curR[i] = rig.nodes[i].r;
        curS[i] = rig.nodes[i].s;
    }

    if (!rig.clips.empty()) {
        uint32_t ci = std::min(clipIndex, static_cast<uint32_t>(rig.clips.size() - 1));
        const SkinClip& clip = rig.clips[ci];
        float t = (clip.duration > 1e-6f) ? std::fmod(timeSec, clip.duration) : 0.0f;
        if (t < 0.0f) t += clip.duration;

        for (const auto& ch : clip.channels) {
            if (ch.targetNode >= N || ch.samplerIndex >= clip.samplers.size()) continue;
            animated[ch.targetNode] = true;
            const SkinSampler& smp = clip.samplers[ch.samplerIndex];
            if (ch.path == SkinTargetPath::Translation) {
                sampleVec3Channel(smp, t, curT[ch.targetNode]);
            } else if (ch.path == SkinTargetPath::Rotation) {
                sampleQuatChannel(smp, t, curR[ch.targetNode]);
            } else {
                sampleVec3Channel(smp, t, curS[ch.targetNode]);
            }
        }
    }

    std::vector<Mat4> globals(N);
    std::vector<uint8_t> done(N, 0);
    auto computeGlobal = [&](auto& self, uint32_t idx) -> const Mat4& {
        if (done[idx]) return globals[idx];
        const SkinNode& nd = rig.nodes[idx];
        Mat4 local = (nd.hasFixedMatrix && !animated[idx])
            ? nd.fixedMatrix
            : composeTRS(curT[idx], curR[idx], curS[idx]);
        if (nd.parent >= 0 && static_cast<uint32_t>(nd.parent) < N && static_cast<uint32_t>(nd.parent) != idx) {
            globals[idx] = mulMat4(self(self, static_cast<uint32_t>(nd.parent)), local);
        } else {
            globals[idx] = local;
        }
        done[idx] = 1;
        return globals[idx];
    };

    Mat4 invMeshWorld = Mat4::identity();
    if (rig.meshNodeIndex >= 0 && static_cast<uint32_t>(rig.meshNodeIndex) < N) {
        invMeshWorld = invertMat4(computeGlobal(computeGlobal, static_cast<uint32_t>(rig.meshNodeIndex)));
    }

    for (uint32_t j = 0; j < J; j++) {
        uint32_t jNode = (j < rig.jointNodeIndices.size()) ? rig.jointNodeIndices[j] : j;
        if (jNode >= N) {
            outJointMeshMats[j] = Mat4::identity();
            outSkinMats[j] = Mat4::identity();
            continue;
        }
        const Mat4& g = computeGlobal(computeGlobal, jNode);
        Mat4 worldRel = mulMat4(invMeshWorld, g);
        outJointMeshMats[j] = worldRel;
        outSkinMats[j] = (j < rig.inverseBindMatrices.size())
            ? mulMat4(worldRel, rig.inverseBindMatrices[j])
            : worldRel;
    }
}

void evaluateSkinMatrices(
    const SkinnedRigData& rig,
    float timeSec,
    uint32_t clipIndex,
    std::vector<Mat4>& outSkinMats
) {
    std::vector<Mat4> unusedJointMeshMats;
    evaluateSkinPose(rig, timeSec, clipIndex, outSkinMats, unusedJointMeshMats);
}

namespace {

float sortedPercentile(const std::vector<float>& sorted, float p) {
    if (sorted.empty()) return 0.0f;
    float idx = clampf(p * static_cast<float>(sorted.size() - 1), 0.0f, static_cast<float>(sorted.size() - 1));
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(sorted.size() - 1, lo + 1);
    float frac = idx - static_cast<float>(lo);
    return sorted[lo] * (1.0f - frac) + sorted[hi] * frac;
}

Vec3 dominantAxis3x3(float cxx, float cxy, float cxz, float cyy, float cyz, float czz) {
    float vx = 1.0f, vy = 0.0f, vz = 0.0f;
    if (cyy >= cxx && cyy >= czz) {
        vx = 0.0f; vy = 1.0f; vz = 0.0f;
    } else if (czz >= cxx && czz >= cyy) {
        vx = 0.0f; vy = 0.0f; vz = 1.0f;
    }
    for (int iter = 0; iter < 14; iter++) {
        float nx = cxx * vx + cxy * vy + cxz * vz;
        float ny = cxy * vx + cyy * vy + cyz * vz;
        float nz = cxz * vx + cyz * vy + czz * vz;
        float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len < 1e-12f) break;
        vx = nx / len;
        vy = ny / len;
        vz = nz / len;
    }
    float norm = std::sqrt(vx * vx + vy * vy + vz * vz);
    return norm > 1e-8f ? Vec3{vx / norm, vy / norm, vz / norm} : Vec3{0.0f, 1.0f, 0.0f};
}

} // namespace

std::vector<BoneCapsule> extractBoneCapsules(
    const SkinnedRigData& rig,
    uint32_t maxCapsulesPerRig
) {
    const uint32_t J = rig.jointCount;
    const size_t vCount = rig.bindPos.size();
    if (J == 0 || vCount == 0 || rig.joints0.size() < vCount * 4 || rig.weights0.size() < vCount * 4) {
        return {};
    }

    const size_t nodeCount = rig.nodes.size();
    std::unordered_map<uint32_t, uint32_t> nodeToJoint;
    nodeToJoint.reserve(J);
    for (uint32_t j = 0; j < J; j++) {
        if (j < rig.jointNodeIndices.size()) {
            nodeToJoint[rig.jointNodeIndices[j]] = j;
        }
    }

    std::vector<std::vector<uint32_t>> childJoints(J);
    for (uint32_t j = 0; j < J; j++) {
        uint32_t jNode = (j < rig.jointNodeIndices.size()) ? rig.jointNodeIndices[j] : j;
        int32_t p = (jNode < nodeCount) ? rig.nodes[jNode].parent : -1;
        while (p >= 0 && static_cast<size_t>(p) < nodeCount) {
            auto it = nodeToJoint.find(static_cast<uint32_t>(p));
            if (it != nodeToJoint.end()) {
                childJoints[it->second].push_back(j);
                break;
            }
            p = rig.nodes[p].parent;
        }
    }

    std::vector<Mat4> invIbm(J, Mat4::identity());
    for (uint32_t j = 0; j < J; j++) {
        if (j < rig.inverseBindMatrices.size()) {
            invIbm[j] = invertMat4(rig.inverseBindMatrices[j]);
        }
    }

    struct VWeight { size_t vi; float w; };
    std::vector<std::vector<VWeight>> vertBuckets(J);
    std::vector<std::vector<VWeight>> fallbackBuckets(J);
    for (size_t i = 0; i < vCount; i++) {
        for (int k = 0; k < 4; k++) {
            float w = rig.weights0[i * 4 + k];
            if (w < 0.08f) continue;
            uint16_t jIdx = rig.joints0[i * 4 + k];
            if (jIdx >= J) continue;
            fallbackBuckets[jIdx].push_back({i, w});
            if (w >= 0.25f) vertBuckets[jIdx].push_back({i, w});
        }
    }

    struct ExtractedCap {
        BoneCapsule cap;
        float volume;
    };
    std::vector<ExtractedCap> extracted;

    for (uint32_t j = 0; j < J; j++) {
        const auto& bucket = (vertBuckets[j].size() >= 4) ? vertBuckets[j] : fallbackBuckets[j];
        if (bucket.size() < 3) continue;

        Mat4 ibm = (j < rig.inverseBindMatrices.size()) ? rig.inverseBindMatrices[j] : Mat4::identity();
        const float* m = ibm.m.data();

        struct Pt { float x, y, z, w; };
        std::vector<Pt> pts;
        pts.reserve(bucket.size());
        float wSum = 0.0f;
        float mx = 0.0f, my = 0.0f, mz = 0.0f;

        for (const auto& bw : bucket) {
            const Vec3& vp = rig.bindPos[bw.vi];
            float lx = m[0] * vp.x + m[4] * vp.y + m[8]  * vp.z + m[12];
            float ly = m[1] * vp.x + m[5] * vp.y + m[9]  * vp.z + m[13];
            float lz = m[2] * vp.x + m[6] * vp.y + m[10] * vp.z + m[14];
            pts.push_back({lx, ly, lz, bw.w});
            wSum += bw.w;
            mx += lx * bw.w;
            my += ly * bw.w;
            mz += lz * bw.w;
        }
        if (wSum <= 1e-6f) continue;
        mx /= wSum; my /= wSum; mz /= wSum;

        struct ChildPivot { float x, y, z, dist; };
        std::vector<ChildPivot> nonTrivialChildren;
        for (uint32_t c : childJoints[j]) {
            const float* cm = invIbm[c].m.data();
            float cxMesh = cm[12], cyMesh = cm[13], czMesh = cm[14];
            float cx = m[0] * cxMesh + m[4] * cyMesh + m[8]  * czMesh + m[12];
            float cy = m[1] * cxMesh + m[5] * cyMesh + m[9]  * czMesh + m[13];
            float cz = m[2] * cxMesh + m[6] * cyMesh + m[10] * czMesh + m[14];
            float dist = std::sqrt(cx * cx + cy * cy + cz * cz);
            if (dist > 1e-4f) {
                nonTrivialChildren.push_back({cx, cy, cz, dist});
            }
        }

        Vec3 origin{mx, my, mz};
        Vec3 dir{0.0f, 1.0f, 0.0f};
        bool useBoneSpan = false;
        float boneLen = 0.0f;

        if (nonTrivialChildren.size() == 1) {
            const auto& ch = nonTrivialChildren[0];
            origin = {0.0f, 0.0f, 0.0f};
            dir = {ch.x / ch.dist, ch.y / ch.dist, ch.z / ch.dist};
            boneLen = ch.dist;
            useBoneSpan = true;
        } else {
            float cxx = 0, cxy = 0, cxz = 0, cyy = 0, cyz = 0, czz = 0;
            for (const auto& p : pts) {
                float px = p.x - mx, py = p.y - my, pz = p.z - mz;
                cxx += p.w * px * px;
                cxy += p.w * px * py;
                cxz += p.w * px * pz;
                cyy += p.w * py * py;
                cyz += p.w * py * pz;
                czz += p.w * pz * pz;
            }
            dir = dominantAxis3x3(cxx, cxy, cxz, cyy, cyz, czz);
        }

        std::vector<float> projList;
        std::vector<float> perpList;
        projList.reserve(pts.size());
        perpList.reserve(pts.size());
        for (const auto& p : pts) {
            float rx = p.x - origin.x, ry = p.y - origin.y, rz = p.z - origin.z;
            float s = rx * dir.x + ry * dir.y + rz * dir.z;
            if (useBoneSpan && (s < -0.3f * boneLen || s > 1.3f * boneLen)) continue;
            float px = rx - dir.x * s;
            float py = ry - dir.y * s;
            float pz = rz - dir.z * s;
            projList.push_back(s);
            perpList.push_back(std::sqrt(px * px + py * py + pz * pz));
        }

        if (projList.size() < 3) {
            projList.clear();
            perpList.clear();
            for (const auto& p : pts) {
                float rx = p.x - origin.x, ry = p.y - origin.y, rz = p.z - origin.z;
                float s = rx * dir.x + ry * dir.y + rz * dir.z;
                float px = rx - dir.x * s;
                float py = ry - dir.y * s;
                float pz = rz - dir.z * s;
                projList.push_back(s);
                perpList.push_back(std::sqrt(px * px + py * py + pz * pz));
            }
        }

        std::sort(projList.begin(), projList.end());
        std::sort(perpList.begin(), perpList.end());

        float tMin = sortedPercentile(projList, 0.04f);
        float tMax = sortedPercentile(projList, 0.96f);
        float radius = std::max(1e-4f, sortedPercentile(perpList, 0.72f) * 0.94f);
        float segLen = std::max(0.0f, tMax - tMin);
        float inset = (segLen > 1e-5f) ? std::min(0.42f * radius, 0.34f * segLen) : 0.0f;
        float aT = tMin + inset;
        float bT = tMax - inset;
        if (bT < aT) {
            float mid = (tMin + tMax) * 0.5f;
            aT = mid;
            bT = mid;
        }

        BoneCapsule cap;
        cap.jointIndex = j;
        cap.localA = origin + dir * aT;
        cap.localB = origin + dir * bT;
        cap.radius = radius;

        float coreLen = std::max(0.0f, bT - aT);
        float volume = radius * radius * (coreLen + (4.0f / 3.0f) * radius);
        extracted.push_back({cap, volume});
    }

    std::sort(extracted.begin(), extracted.end(), [](const ExtractedCap& a, const ExtractedCap& b) {
        return a.volume > b.volume;
    });

    size_t count = std::min<size_t>(maxCapsulesPerRig, extracted.size());
    std::vector<BoneCapsule> out;
    out.reserve(count);
    for (size_t i = 0; i < count; i++) out.push_back(extracted[i].cap);
    return out;
}

uint32_t transformBoneCapsulesToWorld(
    const SkinnedRigData& rig,
    const Vec3& meshPos,
    float meshScale,
    float meshRotY,
    std::vector<WorldCapsule>& outCapsules,
    uint32_t maxOut
) {
    if (rig.capsules.empty()) return 0;

    float s = std::max(0.005f, meshScale);
    float nsAvg = (rig.normScale.x + rig.normScale.y + rig.normScale.z) / 3.0f;
    bool hasPose = !rig.poseJointMeshMatrices.empty();
    uint32_t written = 0;

    for (size_t i = 0; i < rig.capsules.size() && written < maxOut; i++) {
        const BoneCapsule& cap = rig.capsules[i];
        Mat4 mat = Mat4::identity();
        if (hasPose && cap.jointIndex < rig.poseJointMeshMatrices.size()) {
            mat = rig.poseJointMeshMatrices[cap.jointIndex];
        } else if (cap.jointIndex < rig.inverseBindMatrices.size()) {
            mat = invertMat4(rig.inverseBindMatrices[cap.jointIndex]);
        }
        const float* m = mat.m.data();
        float c0 = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2]  * m[2]);
        float c1 = std::sqrt(m[4] * m[4] + m[5] * m[5] + m[6]  * m[6]);
        float c2 = std::sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
        float jScale = (c0 + c1 + c2) / 3.0f;

        auto toWorld = [&](const Vec3& p) -> Vec3 {
            float rx = m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12];
            float ry = m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13];
            float rz = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
            Vec3 local = {
                (rx * rig.normScale.x + rig.normOffset.x) * s,
                (ry * rig.normScale.y + rig.normOffset.y) * s,
                (rz * rig.normScale.z + rig.normOffset.z) * s
            };
            return rotYVec(local, meshRotY) + meshPos;
        };

        WorldCapsule wc;
        wc.a = toWorld(cap.localA);
        wc.b = toWorld(cap.localB);
        wc.radius = std::max(1e-4f, cap.radius * jScale * nsAvg * s);
        outCapsules.push_back(wc);
        written++;
    }
    return written;
}

SkinnedMeshPayload createProceduralSkinnedRig(uint32_t clipIndex) {
    const uint32_t J = 12;
    std::vector<int32_t> parents = {-1, 0, 1, 2, 2, 4, 2, 6, 0, 8, 0, 10};
    std::vector<Vec3> restPos = {
        { 0.00f,  0.00f, 0.0f}, // 0 Hips
        { 0.00f,  0.16f, 0.0f}, // 1 Spine
        { 0.00f,  0.22f, 0.0f}, // 2 Chest
        { 0.00f,  0.18f, 0.0f}, // 3 Head
        {-0.22f,  0.08f, 0.0f}, // 4 ShoulderL
        { 0.00f, -0.28f, 0.0f}, // 5 ArmL
        { 0.22f,  0.08f, 0.0f}, // 6 ShoulderR
        { 0.00f, -0.28f, 0.0f}, // 7 ArmR
        {-0.11f, -0.06f, 0.0f}, // 8 ThighL
        { 0.00f, -0.36f, 0.0f}, // 9 ShinL
        { 0.11f, -0.06f, 0.0f}, // 10 ThighR
        { 0.00f, -0.36f, 0.0f}, // 11 ShinR
    };

    std::vector<SkinNode> nodes(J);
    std::vector<uint32_t> jointNodeIndices(J);
    std::vector<Vec3> bindWorld(J);
    std::vector<Mat4> invBind(J);
    for (uint32_t j = 0; j < J; j++) {
        nodes[j].parent = parents[j];
        nodes[j].t = restPos[j];
        nodes[j].r = {0.0f, 0.0f, 0.0f, 1.0f};
        nodes[j].s = {1.0f, 1.0f, 1.0f};
        nodes[j].hasFixedMatrix = false;
        jointNodeIndices[j] = j;
        bindWorld[j] = (parents[j] >= 0) ? (bindWorld[parents[j]] + restPos[j]) : restPos[j];
        invBind[j] = translationMat4(-bindWorld[j].x, -bindWorld[j].y, -bindWorld[j].z);
    }

    RigBuilder rb;
    rb.addBox(0.0f, 0.0f, 0.0f, 0.14f, 0.09f, 0.09f, {{0, 1.0f}});
    rb.addSegmentedLimb(0.0f, 0.05f, 0.40f, 0.125f, 0.165f, 8, 1, 2);
    rb.addBox(0.0f, 0.66f, 0.0f, 0.105f, 0.115f, 0.105f, {{3, 1.0f}});
    rb.addBox(0.0f, 0.68f, 0.105f, 0.075f, 0.03f, 0.015f, {{3, 1.0f}});
    rb.addSegmentedLimb(-0.22f, 0.46f, -0.10f, 0.052f, 0.040f, 7, 4, 5);
    rb.addBox(-0.22f, -0.12f, 0.0f, 0.045f, 0.055f, 0.045f, {{5, 1.0f}});
    rb.addSegmentedLimb(0.22f, 0.46f, -0.10f, 0.052f, 0.040f, 7, 6, 7);
    rb.addBox(0.22f, -0.12f, 0.0f, 0.045f, 0.055f, 0.045f, {{7, 1.0f}});
    rb.addSegmentedLimb(-0.11f, -0.06f, -0.78f, 0.072f, 0.050f, 7, 8, 9);
    rb.addBox(-0.11f, -0.82f, 0.03f, 0.055f, 0.045f, 0.095f, {{9, 1.0f}});
    rb.addSegmentedLimb(0.11f, -0.06f, -0.78f, 0.072f, 0.050f, 7, 10, 11);
    rb.addBox(0.11f, -0.82f, 0.03f, 0.055f, 0.045f, 0.095f, {{11, 1.0f}});

    const size_t vCount = rb.pos.size() / 3;
    std::vector<Vec3> bindP(vCount), bindN(vCount);
    std::vector<Vec2> bindU(vCount);
    for (size_t i = 0; i < vCount; i++) {
        bindP[i] = {rb.pos[i * 3], rb.pos[i * 3 + 1], rb.pos[i * 3 + 2]};
        bindN[i] = {rb.norm[i * 3], rb.norm[i * 3 + 1], rb.norm[i * 3 + 2]};
        bindU[i] = {rb.uv[i * 2], rb.uv[i * 2 + 1]};
    }

    auto makeClip = [](const std::string& name, float duration, const std::vector<float>& times, auto fn) {
        SkinClip clip;
        clip.name = name;
        clip.duration = duration;
        struct KeyAcc {
            uint32_t j = 0;
            SkinTargetPath p = SkinTargetPath::Rotation;
            std::vector<float> vals;
        };
        std::unordered_map<uint64_t, size_t> keyMap;
        std::vector<KeyAcc> accs;

        auto pushQ = [&](uint32_t j, Quat q) {
            uint64_t k = (static_cast<uint64_t>(j) << 8) | 1ULL;
            auto it = keyMap.find(k);
            size_t idx = 0;
            if (it == keyMap.end()) {
                idx = accs.size();
                keyMap[k] = idx;
                accs.push_back({j, SkinTargetPath::Rotation, {}});
            } else idx = it->second;
            accs[idx].vals.push_back(q.x);
            accs[idx].vals.push_back(q.y);
            accs[idx].vals.push_back(q.z);
            accs[idx].vals.push_back(q.w);
        };
        auto pushT = [&](uint32_t j, Vec3 v) {
            uint64_t k = (static_cast<uint64_t>(j) << 8) | 0ULL;
            auto it = keyMap.find(k);
            size_t idx = 0;
            if (it == keyMap.end()) {
                idx = accs.size();
                keyMap[k] = idx;
                accs.push_back({j, SkinTargetPath::Translation, {}});
            } else idx = it->second;
            accs[idx].vals.push_back(v.x);
            accs[idx].vals.push_back(v.y);
            accs[idx].vals.push_back(v.z);
        };

        for (float t : times) {
            fn(t / duration, pushQ, pushT);
        }
        for (const auto& a : accs) {
            uint32_t si = static_cast<uint32_t>(clip.samplers.size());
            clip.samplers.push_back({times, a.vals, SkinInterpolation::Linear});
            clip.channels.push_back({a.j, a.p, si});
        }
        return clip;
    };

    const int steps = 16;
    std::vector<float> times1(steps + 1);
    for (int i = 0; i <= steps; i++) times1[i] = (static_cast<float>(i) / steps) * 1.6f;

    SkinClip walkClip = makeClip("Walk Cycle", 1.6f, times1, [&](float phase, auto pushQ, auto pushT) {
        float a = phase * 2.0f * kPi;
        float bob = std::abs(std::sin(a)) * 0.055f;
        pushT(0, {0.0f, bob, 0.0f});
        pushQ(0, quatFromAxisAngle(0, 1, 0, std::sin(a) * 0.14f));
        pushQ(1, quatFromAxisAngle(1, 0, 0, 0.06f));
        pushQ(2, quatFromAxisAngle(0, 1, 0, -std::sin(a) * 0.18f));
        pushQ(3, quatFromAxisAngle(0, 1, 0, std::sin(a * 0.5f) * 0.15f));

        pushQ(4, quatFromAxisAngle(1, 0, 0, -std::sin(a) * 0.65f));
        pushQ(5, quatFromAxisAngle(1, 0, 0, -0.35f + std::max(0.0f, std::sin(a)) * 0.45f));
        pushQ(6, quatFromAxisAngle(1, 0, 0, std::sin(a) * 0.65f));
        pushQ(7, quatFromAxisAngle(1, 0, 0, -0.35f + std::max(0.0f, -std::sin(a)) * 0.45f));

        pushQ(8, quatFromAxisAngle(1, 0, 0, std::sin(a) * 0.55f));
        pushQ(9, quatFromAxisAngle(1, 0, 0, std::max(0.0f, -std::sin(a + 0.6f)) * 0.85f));
        pushQ(10, quatFromAxisAngle(1, 0, 0, -std::sin(a) * 0.55f));
        pushQ(11, quatFromAxisAngle(1, 0, 0, std::max(0.0f, std::sin(a + 0.6f)) * 0.85f));
    });

    std::vector<float> times2(steps + 1);
    for (int i = 0; i <= steps; i++) times2[i] = (static_cast<float>(i) / steps) * 2.0f;

    SkinClip waveClip = makeClip("Wave & Look", 2.0f, times2, [&](float phase, auto pushQ, auto pushT) {
        float a = phase * 2.0f * kPi;
        pushT(0, {0.0f, std::sin(a) * 0.02f, 0.0f});
        pushQ(2, quatFromAxisAngle(0, 0, 1, std::sin(a) * 0.08f));
        pushQ(3, quatFromAxisAngle(0, 1, 0, std::sin(a) * 0.45f));
        pushQ(6, quatFromAxisAngle(0, 0, 1, 2.3f + std::sin(a * 3.0f) * 0.35f));
        pushQ(7, quatFromAxisAngle(0, 0, 1, 0.35f + std::cos(a * 3.0f) * 0.35f));
        pushQ(4, quatFromAxisAngle(0, 0, 1, -0.18f));
        pushQ(5, quatFromAxisAngle(1, 0, 0, -0.2f));
    });

    SkinnedMeshPayload payload;
    payload.positions = std::move(rb.pos);
    payload.normals = std::move(rb.norm);
    payload.uvs = std::move(rb.uv);
    payload.indices = std::move(rb.idx);
    payload.rig.bindPos = std::move(bindP);
    payload.rig.bindNorm = std::move(bindN);
    payload.rig.uvs = std::move(bindU);
    payload.rig.indices = payload.indices;
    payload.rig.normScale = {1.0f, 1.0f, 1.0f};
    payload.rig.normOffset = {0.0f, 0.0f, 0.0f};
    payload.rig.jointCount = J;
    payload.rig.nodes = std::move(nodes);
    payload.rig.jointNodeIndices = std::move(jointNodeIndices);
    payload.rig.meshNodeIndex = -1;
    payload.rig.inverseBindMatrices = std::move(invBind);
    payload.rig.joints0 = std::move(rb.jnt);
    payload.rig.weights0 = std::move(rb.wgt);
    payload.rig.clips = {std::move(walkClip), std::move(waveClip)};
    payload.rig.activeClip = std::min(clipIndex, static_cast<uint32_t>(payload.rig.clips.size() - 1));
    payload.rig.capsules = extractBoneCapsules(payload.rig);
    return payload;
}

} // namespace dx12
