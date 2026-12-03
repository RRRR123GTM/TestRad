#include "bvh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace dx12 {

namespace {

inline float slabIntersect(const Vec3& ro, const Vec3& invRd, const float* bmin, const float* bmax, float tMax) {
    float t1 = (bmin[0] - ro.x) * invRd.x;
    float t2 = (bmax[0] - ro.x) * invRd.x;
    float t3 = (bmin[1] - ro.y) * invRd.y;
    float t4 = (bmax[1] - ro.y) * invRd.y;
    float t5 = (bmin[2] - ro.z) * invRd.z;
    float t6 = (bmax[2] - ro.z) * invRd.z;

    float tmin = std::max(std::max(std::min(t1, t2), std::min(t3, t4)), std::min(t5, t6));
    float tmax = std::min(std::min(std::max(t1, t2), std::max(t3, t4)), std::max(t5, t6));
    if (tmax < 0.0f || tmin > tmax || tmin >= tMax) return 1e30f;
    return std::max(tmin, 0.0f);
}

inline void extractTriBounds(
    const float* p, uint32_t i0, uint32_t i1, uint32_t i2,
    Vec3& outMin, Vec3& outMax, Vec3& outCent
) {
    float x0 = p[i0 * 3 + 0], y0 = p[i0 * 3 + 1], z0 = p[i0 * 3 + 2];
    float x1 = p[i1 * 3 + 0], y1 = p[i1 * 3 + 1], z1 = p[i1 * 3 + 2];
    float x2 = p[i2 * 3 + 0], y2 = p[i2 * 3 + 1], z2 = p[i2 * 3 + 2];
    outMin = {std::min({x0, x1, x2}), std::min({y0, y1, y2}), std::min({z0, z1, z2})};
    outMax = {std::max({x0, x1, x2}), std::max({y0, y1, y2}), std::max({z0, z1, z2})};
    outCent = {(x0 + x1 + x2) / 3.0f, (y0 + y1 + y2) / 3.0f, (z0 + z1 + z2) / 3.0f};
}

} // namespace

MeshBvhData buildMeshBvh(
    const std::vector<float>& positions,
    const std::vector<float>& normals,
    const std::vector<float>& uvs,
    const std::vector<uint32_t>& indices
) {
    const uint32_t triCount = static_cast<uint32_t>(indices.size() / 3);
    MeshBvhData out;
    out.triCount = triCount;
    if (triCount == 0) {
        out.nodeCount = 1;
        out.nodes.push_back({{0, 0, 0}, 0, {0, 0, 0}, 0});
        return out;
    }

    std::vector<Vec3> triMin(triCount), triMax(triCount), triCent(triCount);
    for (uint32_t t = 0; t < triCount; t++) {
        extractTriBounds(
            positions.data(),
            indices[t * 3 + 0], indices[t * 3 + 1], indices[t * 3 + 2],
            triMin[t], triMax[t], triCent[t]
        );
    }

    std::vector<uint32_t> triOrder(triCount);
    std::iota(triOrder.begin(), triOrder.end(), 0u);

    std::vector<BvhNodeGpu> nodes(triCount * 2 + 1);
    uint32_t nodesUsed = 1;

    struct StackItem {
        uint32_t nodeIdx;
        uint32_t start;
        uint32_t count;
    };
    std::vector<StackItem> stack;
    stack.reserve(128);
    stack.push_back({0u, 0u, triCount});

    constexpr int kBins = 8;
    while (!stack.empty()) {
        auto [nodeIdx, start, count] = stack.back();
        stack.pop_back();

        Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
        Vec3 cmin{1e30f, 1e30f, 1e30f}, cmax{-1e30f, -1e30f, -1e30f};
        for (uint32_t i = start; i < start + count; i++) {
            uint32_t t = triOrder[i];
            bmin = min3(bmin, triMin[t]);
            bmax = max3(bmax, triMax[t]);
            cmin = min3(cmin, triCent[t]);
            cmax = max3(cmax, triCent[t]);
        }

        BvhNodeGpu& node = nodes[nodeIdx];
        node.bmin[0] = bmin.x - 1e-5f;
        node.bmin[1] = bmin.y - 1e-5f;
        node.bmin[2] = bmin.z - 1e-5f;
        node.bmax[0] = bmax.x + 1e-5f;
        node.bmax[1] = bmax.y + 1e-5f;
        node.bmax[2] = bmax.z + 1e-5f;

        if (count <= 2) {
            node.leftOrFirst = start;
            node.triCount = count;
            continue;
        }

        Vec3 ext = bmax - bmin;
        float parentArea = std::max(1e-8f, ext.x * ext.y + ext.y * ext.z + ext.z * ext.x);

        int bestAxis = -1;
        float bestPos = 0.0f;
        float bestCost = static_cast<float>(count);

        for (int axis = 0; axis < 3; axis++) {
            float cSpan = cmax[axis] - cmin[axis];
            if (cSpan < 1e-5f) continue;

            uint32_t binCnt[kBins]{};
            Vec3 binMin[kBins], binMax[kBins];
            for (int b = 0; b < kBins; b++) {
                binMin[b] = {1e30f, 1e30f, 1e30f};
                binMax[b] = {-1e30f, -1e30f, -1e30f};
            }

            float scale = static_cast<float>(kBins) / cSpan;
            for (uint32_t i = start; i < start + count; i++) {
                uint32_t t = triOrder[i];
                int bi = std::min(kBins - 1, std::max(0, static_cast<int>((triCent[t][axis] - cmin[axis]) * scale)));
                binCnt[bi]++;
                binMin[bi] = min3(binMin[bi], triMin[t]);
                binMax[bi] = max3(binMax[bi], triMax[t]);
            }

            float leftArea[kBins]{}, rightArea[kBins]{};
            uint32_t leftCnt[kBins]{}, rightCnt[kBins]{};
            Vec3 lMin{1e30f, 1e30f, 1e30f}, lMax{-1e30f, -1e30f, -1e30f};
            Vec3 rMin{1e30f, 1e30f, 1e30f}, rMax{-1e30f, -1e30f, -1e30f};
            uint32_t lSum = 0, rSum = 0;

            for (int i = 0; i < kBins - 1; i++) {
                if (binCnt[i] > 0) {
                    lSum += binCnt[i];
                    lMin = min3(lMin, binMin[i]);
                    lMax = max3(lMax, binMax[i]);
                }
                leftCnt[i] = lSum;
                if (lSum > 0) {
                    Vec3 le = lMax - lMin;
                    leftArea[i] = le.x * le.y + le.y * le.z + le.z * le.x;
                }

                int ri = kBins - 1 - i;
                if (binCnt[ri] > 0) {
                    rSum += binCnt[ri];
                    rMin = min3(rMin, binMin[ri]);
                    rMax = max3(rMax, binMax[ri]);
                }
                rightCnt[ri - 1] = rSum;
                if (rSum > 0) {
                    Vec3 re = rMax - rMin;
                    rightArea[ri - 1] = re.x * re.y + re.y * re.z + re.z * re.x;
                }
            }

            for (int i = 0; i < kBins - 1; i++) {
                if (leftCnt[i] == 0 || rightCnt[i] == 0) continue;
                float cost = 0.25f + (leftCnt[i] * leftArea[i] + rightCnt[i] * rightArea[i]) / parentArea;
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = axis;
                    bestPos = cmin[axis] + (cSpan * static_cast<float>(i + 1)) / static_cast<float>(kBins);
                }
            }
        }

        uint32_t mid = start;
        if (bestAxis >= 0) {
            auto it = std::partition(triOrder.begin() + start, triOrder.begin() + start + count, [&](uint32_t t) {
                return triCent[t][bestAxis] < bestPos;
            });
            mid = static_cast<uint32_t>(it - triOrder.begin());
        } else if (count > 4) {
            int axis = 0;
            if (ext.y >= ext.x && ext.y >= ext.z) axis = 1;
            else if (ext.z >= ext.x && ext.z >= ext.y) axis = 2;
            mid = start + (count >> 1);
            std::nth_element(triOrder.begin() + start, triOrder.begin() + mid, triOrder.begin() + start + count,
                [&](uint32_t a, uint32_t b) { return triCent[a][axis] < triCent[b][axis]; });
        }

        if (mid == start || mid == start + count) {
            if (count <= 4) {
                node.leftOrFirst = start;
                node.triCount = count;
                continue;
            }
            mid = start + (count >> 1);
        }

        uint32_t leftIdx = nodesUsed++;
        uint32_t rightIdx = nodesUsed++;
        node.leftOrFirst = leftIdx;
        node.triCount = 0;

        stack.push_back({rightIdx, mid, start + count - mid});
        stack.push_back({leftIdx, start, mid - start});
    }

    nodes.resize(nodesUsed);
    out.nodes = std::move(nodes);
    out.nodeCount = nodesUsed;
    out.tris.resize(triCount);
    out.reorderedTriVertIndices.resize(static_cast<size_t>(triCount) * 3);

    for (uint32_t k = 0; k < triCount; k++) {
        uint32_t t = triOrder[k];
        uint32_t i0 = indices[t * 3 + 0];
        uint32_t i1 = indices[t * 3 + 1];
        uint32_t i2 = indices[t * 3 + 2];
        out.reorderedTriVertIndices[k * 3 + 0] = i0;
        out.reorderedTriVertIndices[k * 3 + 1] = i1;
        out.reorderedTriVertIndices[k * 3 + 2] = i2;

        Vec3 v0{positions[i0 * 3 + 0], positions[i0 * 3 + 1], positions[i0 * 3 + 2]};
        Vec3 v1{positions[i1 * 3 + 0], positions[i1 * 3 + 1], positions[i1 * 3 + 2]};
        Vec3 v2{positions[i2 * 3 + 0], positions[i2 * 3 + 1], positions[i2 * 3 + 2]};
        Vec3 e1 = v1 - v0;
        Vec3 e2 = v2 - v0;

        Vec3 n0{0, 0, 0}, n1{0, 0, 0}, n2{0, 0, 0};
        if (!normals.empty()) {
            n0 = {normals[i0 * 3 + 0], normals[i0 * 3 + 1], normals[i0 * 3 + 2]};
            n1 = {normals[i1 * 3 + 0], normals[i1 * 3 + 1], normals[i1 * 3 + 2]};
            n2 = {normals[i2 * 3 + 0], normals[i2 * 3 + 1], normals[i2 * 3 + 2]};
        } else {
            Vec3 fn = normalize3(cross3(e1, e2));
            n0 = n1 = n2 = fn;
        }

        float u0x = !uvs.empty() ? uvs[i0 * 2 + 0] : 0.0f;
        float u0y = !uvs.empty() ? uvs[i0 * 2 + 1] : 0.0f;
        float u1x = !uvs.empty() ? uvs[i1 * 2 + 0] : 0.0f;
        float u1y = !uvs.empty() ? uvs[i1 * 2 + 1] : 0.0f;
        float u2x = !uvs.empty() ? uvs[i2 * 2 + 0] : 0.0f;
        float u2y = !uvs.empty() ? uvs[i2 * 2 + 1] : 0.0f;

        TriGpu& g = out.tris[k];
        g.v0[0] = v0.x; g.v0[1] = v0.y; g.v0[2] = v0.z; g.v0[3] = u0x;
        g.e1[0] = e1.x; g.e1[1] = e1.y; g.e1[2] = e1.z; g.e1[3] = u0y;
        g.e2[0] = e2.x; g.e2[1] = e2.y; g.e2[2] = e2.z; g.e2[3] = u1x;
        g.n0[0] = n0.x; g.n0[1] = n0.y; g.n0[2] = n0.z; g.n0[3] = u1y;
        g.n1[0] = n1.x; g.n1[1] = n1.y; g.n1[2] = n1.z; g.n1[3] = u2x;
        g.n2[0] = n2.x; g.n2[1] = n2.y; g.n2[2] = n2.z; g.n2[3] = u2y;
    }

    out.localMin = {out.nodes[0].bmin[0], out.nodes[0].bmin[1], out.nodes[0].bmin[2]};
    out.localMax = {out.nodes[0].bmax[0], out.nodes[0].bmax[1], out.nodes[0].bmax[2]};
    return out;
}

void refitSkinnedMeshBvh(
    MeshBvhData& bvh,
    const SkinnedRigData& rig,
    const std::vector<Mat4>& skinMats
) {
    const size_t vCount = rig.bindPos.size();
    if (vCount == 0 || bvh.triCount == 0 || bvh.nodeCount == 0) return;

    std::vector<Vec3> skinnedP(vCount), skinnedN(vCount);
    const Vec3 ns = rig.normScale;
    const Vec3 no = rig.normOffset;

    for (size_t v = 0; v < vCount; v++) {
        Vec3 bp = rig.bindPos[v];
        Vec3 bn = rig.bindNorm[v];
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
        bool hasWeight = false;
        for (int k = 0; k < 4; k++) {
            float w = rig.weights0[v * 4 + k];
            if (w <= 1e-6f) continue;
            hasWeight = true;
            uint16_t j = rig.joints0[v * 4 + k];
            if (j >= skinMats.size()) {
                px += w * bp.x; py += w * bp.y; pz += w * bp.z;
                nx += w * bn.x; ny += w * bn.y; nz += w * bn.z;
                continue;
            }
            const auto& m = skinMats[j].m;
            px += w * (m[0] * bp.x + m[4] * bp.y + m[8]  * bp.z + m[12]);
            py += w * (m[1] * bp.x + m[5] * bp.y + m[9]  * bp.z + m[13]);
            pz += w * (m[2] * bp.x + m[6] * bp.y + m[10] * bp.z + m[14]);
            nx += w * (m[0] * bn.x + m[4] * bn.y + m[8]  * bn.z);
            ny += w * (m[1] * bn.x + m[5] * bn.y + m[9]  * bn.z);
            nz += w * (m[2] * bn.x + m[6] * bn.y + m[10] * bn.z);
        }
        if (!hasWeight) {
            px = bp.x; py = bp.y; pz = bp.z;
            nx = bn.x; ny = bn.y; nz = bn.z;
        }
        skinnedP[v] = {px * ns.x + no.x, py * ns.y + no.y, pz * ns.z + no.z};
        skinnedN[v] = normalize3({nx, ny, nz});
    }

    // 1. Update triangles in-place preserving SAH reordered index topology
    for (uint32_t k = 0; k < bvh.triCount; k++) {
        uint32_t i0 = bvh.reorderedTriVertIndices[k * 3 + 0];
        uint32_t i1 = bvh.reorderedTriVertIndices[k * 3 + 1];
        uint32_t i2 = bvh.reorderedTriVertIndices[k * 3 + 2];

        const Vec3& p0 = skinnedP[i0];
        const Vec3& p1 = skinnedP[i1];
        const Vec3& p2 = skinnedP[i2];
        const Vec3& n0 = skinnedN[i0];
        const Vec3& n1 = skinnedN[i1];
        const Vec3& n2 = skinnedN[i2];

        TriGpu& g = bvh.tris[k];
        g.v0[0] = p0.x;       g.v0[1] = p0.y;       g.v0[2] = p0.z;
        g.e1[0] = p1.x - p0.x; g.e1[1] = p1.y - p0.y; g.e1[2] = p1.z - p0.z;
        g.e2[0] = p2.x - p0.x; g.e2[1] = p2.y - p0.y; g.e2[2] = p2.z - p0.z;
        g.n0[0] = n0.x;       g.n0[1] = n0.y;       g.n0[2] = n0.z;
        g.n1[0] = n1.x;       g.n1[1] = n1.y;       g.n1[2] = n1.z;
        g.n2[0] = n2.x;       g.n2[1] = n2.y;       g.n2[2] = n2.z;
    }

    // 2. True O(N) bottom-up BVH refit (leaves then internal nodes bottom-up because parentIdx < childIdx)
    for (int32_t ni = static_cast<int32_t>(bvh.nodeCount) - 1; ni >= 0; ni--) {
        BvhNodeGpu& node = bvh.nodes[ni];
        if (node.triCount > 0) {
            Vec3 bmin{1e30f, 1e30f, 1e30f};
            Vec3 bmax{-1e30f, -1e30f, -1e30f};
            for (uint32_t k = 0; k < node.triCount; k++) {
                const TriGpu& tri = bvh.tris[node.leftOrFirst + k];
                Vec3 p0{tri.v0[0], tri.v0[1], tri.v0[2]};
                Vec3 p1{p0.x + tri.e1[0], p0.y + tri.e1[1], p0.z + tri.e1[2]};
                Vec3 p2{p0.x + tri.e2[0], p0.y + tri.e2[1], p0.z + tri.e2[2]};
                bmin = min3(bmin, min3(p0, min3(p1, p2)));
                bmax = max3(bmax, max3(p0, max3(p1, p2)));
            }
            node.bmin[0] = bmin.x - 1e-4f; node.bmin[1] = bmin.y - 1e-4f; node.bmin[2] = bmin.z - 1e-4f;
            node.bmax[0] = bmax.x + 1e-4f; node.bmax[1] = bmax.y + 1e-4f; node.bmax[2] = bmax.z + 1e-4f;
        } else {
            uint32_t c0 = node.leftOrFirst;
            uint32_t c1 = c0 + 1;
            const BvhNodeGpu& n0 = bvh.nodes[c0];
            const BvhNodeGpu& n1 = bvh.nodes[c1];
            for (int a = 0; a < 3; a++) {
                node.bmin[a] = std::min(n0.bmin[a], n1.bmin[a]);
                node.bmax[a] = std::max(n0.bmax[a], n1.bmax[a]);
            }
        }
    }

    bvh.localMin = {bvh.nodes[0].bmin[0], bvh.nodes[0].bmin[1], bvh.nodes[0].bmin[2]};
    bvh.localMax = {bvh.nodes[0].bmax[0], bvh.nodes[0].bmax[1], bvh.nodes[0].bmax[2]};
}

void writeOffsetBvhNodes(
    const MeshBvhData& bvh,
    uint32_t bvhOffset,
    uint32_t triOffset,
    BvhNodeGpu* dst
) {
    for (uint32_t i = 0; i < bvh.nodeCount; i++) {
        BvhNodeGpu n = bvh.nodes[i];
        n.leftOrFirst += (n.triCount == 0) ? bvhOffset : triOffset;
        dst[i] = n;
    }
}

float intersectMeshTrianglesLocal(
    const MeshBvhData& bvh,
    const Vec3& ro,
    const Vec3& rd,
    float tMax
) {
    if (bvh.nodeCount == 0 || bvh.triCount == 0) return -1.0f;
    Vec3 invRd{
        1.0f / (std::abs(rd.x) < 1e-8f ? (rd.x >= 0 ? 1e-8f : -1e-8f) : rd.x),
        1.0f / (std::abs(rd.y) < 1e-8f ? (rd.y >= 0 ? 1e-8f : -1e-8f) : rd.y),
        1.0f / (std::abs(rd.z) < 1e-8f ? (rd.z >= 0 ? 1e-8f : -1e-8f) : rd.z)
    };

    float bestT = tMax;
    bool hit = false;
    uint32_t stack[64];
    int sp = 0;
    if (slabIntersect(ro, invRd, bvh.nodes[0].bmin, bvh.nodes[0].bmax, bestT) < bestT) {
        stack[sp++] = 0u;
    }

    while (sp > 0) {
        const BvhNodeGpu& node = bvh.nodes[stack[--sp]];
        if (node.triCount > 0) {
            for (uint32_t k = 0; k < node.triCount; k++) {
                const TriGpu& tri = bvh.tris[node.leftOrFirst + k];
                Vec3 v0{tri.v0[0], tri.v0[1], tri.v0[2]};
                Vec3 e1{tri.e1[0], tri.e1[1], tri.e1[2]};
                Vec3 e2{tri.e2[0], tri.e2[1], tri.e2[2]};
                Vec3 pvec = cross3(rd, e2);
                float det = dot3(e1, pvec);
                if (std::abs(det) < 1e-8f) continue;
                float invDet = 1.0f / det;
                Vec3 tvec = ro - v0;
                float u = dot3(tvec, pvec) * invDet;
                if (u < 0.0f || u > 1.0f) continue;
                Vec3 qvec = cross3(tvec, e1);
                float v = dot3(rd, qvec) * invDet;
                if (v < 0.0f || u + v > 1.0f) continue;
                float t = dot3(e2, qvec) * invDet;
                if (t > 1e-5f && t < bestT) {
                    bestT = t;
                    hit = true;
                }
            }
        } else {
            uint32_t c0 = node.leftOrFirst;
            uint32_t c1 = c0 + 1;
            float d0 = slabIntersect(ro, invRd, bvh.nodes[c0].bmin, bvh.nodes[c0].bmax, bestT);
            float d1 = slabIntersect(ro, invRd, bvh.nodes[c1].bmin, bvh.nodes[c1].bmax, bestT);
            if (d0 < d1) {
                if (d1 < bestT && sp < 63) stack[sp++] = c1;
                if (d0 < bestT && sp < 63) stack[sp++] = c0;
            } else {
                if (d0 < bestT && sp < 63) stack[sp++] = c0;
                if (d1 < bestT && sp < 63) stack[sp++] = c1;
            }
        }
    }
    return hit ? bestT : -1.0f;
}

} // namespace dx12
