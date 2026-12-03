#include "scene_meshes.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace dx12 {

std::vector<SceneMesh> createDefaultSceneMeshes() {
    SceneMesh sphere;
    sphere.id = "builtin-sphere";
    sphere.name = "Mirror Sphere";
    sphere.meshType = MeshType::Sphere;
    sphere.pos = {0.22f, 0.16f, 0.25f};
    sphere.scale = 0.16f;
    sphere.rotY = 0.0f;
    sphere.dims = {0.16f, 0.16f, 0.16f};
    sphere.color = {1.0f, 0.996f, 0.973f};
    sphere.isMirror = true;
    sphere.metallic = 1.0f;
    sphere.roughness = 0.04f;
    sphere.ior = 1.5f;
    sphere.excludeFromRadiance = false;
    sphere.visible = true;

    SceneMesh box;
    box.id = "builtin-box";
    box.name = "Mirror Box";
    box.meshType = MeshType::Box;
    box.pos = {0.22f, 0.18f, 0.68f};
    box.scale = 0.15f;
    box.rotY = -0.35f;
    box.dims = {0.15f, 0.18f, 0.11f};
    box.color = {1.0f, 0.996f, 0.973f};
    box.isMirror = true;
    box.metallic = 1.0f;
    box.roughness = 0.05f;
    box.ior = 1.5f;
    box.excludeFromRadiance = false;
    box.visible = true;

    return {std::move(sphere), std::move(box)};
}

void computeWorldAabb(const SceneMesh& m, Vec3& outMin, Vec3& outMax) {
    if (m.meshType == MeshType::Sphere) {
        float r = std::max(0.005f, m.scale);
        outMin = {m.pos.x - r - 1e-4f, m.pos.y - r - 1e-4f, m.pos.z - r - 1e-4f};
        outMax = {m.pos.x + r + 1e-4f, m.pos.y + r + 1e-4f, m.pos.z + r + 1e-4f};
        return;
    }

    Vec3 lmin{-m.dims.x, -m.dims.y, -m.dims.z};
    Vec3 lmax{ m.dims.x,  m.dims.y,  m.dims.z};
    float scale = 1.0f;
    if (m.meshType == MeshType::TriangleBvh && m.bvhData) {
        lmin = m.bvhData->localMin;
        lmax = m.bvhData->localMax;
        scale = m.scale;
    }

    float c = std::abs(std::cos(m.rotY));
    float s = std::abs(std::sin(m.rotY));
    Vec3 lcen = (lmin + lmax) * 0.5f;
    Vec3 lext = (lmax - lmin) * 0.5f;

    Vec3 wcen = rotYVec(lcen * scale, m.rotY) + m.pos;
    float ex = (c * lext.x + s * lext.z) * scale;
    float ey = lext.y * scale;
    float ez = (s * lext.x + c * lext.z) * scale;
    outMin = {wcen.x - ex - 1e-4f, wcen.y - ey - 1e-4f, wcen.z - ez - 1e-4f};
    outMax = {wcen.x + ex + 1e-4f, wcen.y + ey + 1e-4f, wcen.z + ez + 1e-4f};
}

MeshRaycastHit raycastMeshes(
    const std::vector<SceneMesh>& meshes,
    const Vec3& ro,
    const Vec3& rd,
    float maxT
) {
    MeshRaycastHit best;
    best.t = maxT;
    for (size_t i = 0; i < meshes.size(); i++) {
        const SceneMesh& m = meshes[i];
        if (!m.visible) continue;

        if (m.meshType == MeshType::Sphere) {
            Vec3 oc = ro - m.pos;
            float b = dot3(oc, rd);
            float c = dot3(oc, oc) - m.scale * m.scale;
            float disc = b * b - c;
            if (disc >= 0.0f) {
                float s = std::sqrt(disc);
                float t = -b - s;
                if (t < 1e-4f) t = -b + s;
                if (t > 1e-4f && t < best.t) {
                    best.hit = true;
                    best.meshIndex = static_cast<int32_t>(i);
                    best.t = t;
                    best.point = ro + rd * t;
                }
            }
        } else if (m.meshType == MeshType::Box) {
            Vec3 lro = rotYVec(ro - m.pos, -m.rotY);
            Vec3 lrd = rotYVec(rd, -m.rotY);
            float ix = 1.0f / (std::abs(lrd.x) < 1e-8f ? (lrd.x >= 0 ? 1e-8f : -1e-8f) : lrd.x);
            float iy = 1.0f / (std::abs(lrd.y) < 1e-8f ? (lrd.y >= 0 ? 1e-8f : -1e-8f) : lrd.y);
            float iz = 1.0f / (std::abs(lrd.z) < 1e-8f ? (lrd.z >= 0 ? 1e-8f : -1e-8f) : lrd.z);
            float t1x = (-m.dims.x - lro.x) * ix, t2x = (m.dims.x - lro.x) * ix;
            float t1y = (-m.dims.y - lro.y) * iy, t2y = (m.dims.y - lro.y) * iy;
            float t1z = (-m.dims.z - lro.z) * iz, t2z = (m.dims.z - lro.z) * iz;
            float tNear = std::max({std::min(t1x, t2x), std::min(t1y, t2y), std::min(t1z, t2z)});
            float tFar  = std::min({std::max(t1x, t2x), std::max(t1y, t2y), std::max(t1z, t2z)});
            if (tFar <= std::max(tNear, 0.0f) || tFar <= 1e-4f) continue;

            float hitT = 1e30f;
            float len = 2.0f * m.dims.x;
            float H = 2.0f * m.dims.y;
            float T = 2.0f * m.dims.z;
            bool hasOpening = (m.opening != WallOpeningType::Solid) && len >= T * 2.4f && H >= 0.08f;
            float ox = 0.0f, oy0 = 0.0f, oy1 = 0.0f;
            if (hasOpening) {
                float rawHalfW = (m.opening == WallOpeningType::Door)
                    ? std::min(m.dims.x * 0.54f, std::max(m.dims.x * 0.20f, m.dims.y * 0.48f))
                    : std::min(m.dims.x * 0.56f, std::max(m.dims.x * 0.24f, m.dims.y * 0.62f));
                float marginX = std::max(0.02f * m.dims.y, m.dims.z * 0.55f);
                ox = std::min(rawHalfW, m.dims.x - marginX);
                if (ox <= 0.02f * m.dims.x) {
                    hasOpening = false;
                } else if (m.opening == WallOpeningType::Door) {
                    float doorH = std::min(H * 0.80f, std::max(H * 0.55f, H - T * 1.4f));
                    oy0 = -m.dims.y - std::max(0.001f, m.dims.y * 0.01f);
                    oy1 = -m.dims.y + doorH;
                } else {
                    oy0 = -m.dims.y + H * 0.34f;
                    oy1 = -m.dims.y + H * 0.78f;
                }
            }

            if (!hasOpening) {
                if (tNear > 1e-4f) hitT = tNear;
            } else {
                float hzPad = m.dims.z + std::max(0.02f, m.dims.z * 0.25f);
                float h1x = (-ox - lro.x) * ix, h2x = (ox - lro.x) * ix;
                float h1y = (oy0 - lro.y) * iy, h2y = (oy1 - lro.y) * iy;
                float h1z = (-hzPad - lro.z) * iz, h2z = (hzPad - lro.z) * iz;
                float hNear = std::max({std::min(h1x, h2x), std::min(h1y, h2y), std::min(h1z, h2z)});
                float hFar  = std::min({std::max(h1x, h2x), std::max(h1y, h2y), std::max(h1z, h2z)});
                if (hNear >= hFar || hFar <= tNear || hNear >= tFar) {
                    if (tNear > 1e-4f) hitT = tNear;
                } else if (tNear < hNear && tNear > 1e-4f) {
                    hitT = tNear;
                } else if (!(tNear < hNear && hNear > 1e-4f) && hFar < tFar && hFar > 1e-4f) {
                    hitT = hFar;
                }
            }

            if (hitT > 1e-4f && hitT < best.t) {
                best.hit = true;
                best.meshIndex = static_cast<int32_t>(i);
                best.t = hitT;
                best.point = ro + rd * hitT;
            }
        } else if (m.bvhData) {
            float safeScale = std::max(0.005f, m.scale);
            float invScale = 1.0f / safeScale;
            Vec3 lro = rotYVec(ro - m.pos, -m.rotY) * invScale;
            Vec3 lrd = rotYVec(rd, -m.rotY) * invScale;
            float tLocal = intersectMeshTrianglesLocal(*m.bvhData, lro, lrd, best.t);
            if (tLocal > 1e-4f && tLocal < best.t) {
                best.hit = true;
                best.meshIndex = static_cast<int32_t>(i);
                best.t = tLocal;
                best.point = ro + rd * tLocal;
            }
        }
    }
    return best;
}

WallRaycastHit raycastRoomWalls(
    const RoomWallsState& walls,
    float roomScale,
    int scene,
    const Vec3& ro,
    const Vec3& rd,
    uint32_t studioMask
) {
    WallRaycastHit best;
    float S = std::max(0.25f, roomScale);
    float x0 = walls.xMin * S, x1 = walls.xMax * S;
    float y0 = walls.yMin * S, y1 = walls.yMax * S;
    float z0 = walls.zMin * S, z1 = walls.zMax * S;
    float archZ = walls.wallZ * S;

    auto testPlane = [&](const char* id, int axis, float planeVal, float uMin, float uMax, float vMin, float vMax, int uAxis, int vAxis) {
        if (std::abs(rd[axis]) < 1e-6f) return;
        float t = (planeVal - ro[axis]) / rd[axis];
        if (t <= 1e-3f || t >= best.t) return;
        Vec3 p = ro + rd * t;
        if (p[uAxis] >= uMin && p[uAxis] <= uMax && p[vAxis] >= vMin && p[vAxis] <= vMax) {
            best.hit = true;
            best.wallId = id;
            best.t = t;
            best.point = p;
        }
    };

    if ((studioMask & 4u) == 0u) testPlane("left",  0, x0, y0, y1, z0, z1, 1, 2);
    if ((studioMask & 8u) == 0u) testPlane("right", 0, x1, y0, y1, z0, z1, 1, 2);
    if ((studioMask & 1u) == 0u) testPlane("floor", 1, y0, x0, x1, z0, z1, 0, 2);
    if ((studioMask & 2u) == 0u) testPlane("ceil",  1, y1, x0, x1, z0, z1, 0, 2);
    if ((studioMask & 16u) == 0u) testPlane("back",  2, z0, x0, x1, y0, y1, 0, 1);
    if ((studioMask & 32u) == 0u) testPlane("front", 2, z1, x0, x1, y0, y1, 0, 1);
    if (scene != 3 && scene != 4 && (studioMask & 64u) == 0u) {
        testPlane("arch", 2, archZ, x0, x1, y0, y1, 0, 1);
    }
    return best;
}

std::vector<BvhNodeGpu> buildSceneTlas(const std::vector<SceneMesh>& meshes) {
    struct TlasItem {
        uint32_t meshIdx;
        Vec3 bmin;
        Vec3 bmax;
        Vec3 cent;
    };

    std::vector<TlasItem> items;
    items.reserve(meshes.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(meshes.size()); i++) {
        if (!meshes[i].visible) continue;
        Vec3 mn, mx;
        computeWorldAabb(meshes[i], mn, mx);
        items.push_back({i, mn, mx, (mn + mx) * 0.5f});
    }

    const uint32_t n = static_cast<uint32_t>(items.size());
    if (n == 0) {
        return {};
    }

    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<BvhNodeGpu> nodes(n * 2 + 1);
    uint32_t nodesUsed = 1;

    struct StackItem { uint32_t nodeIdx, start, count; };
    std::vector<StackItem> stack;
    stack.push_back({0u, 0u, n});

    constexpr int kBins = 8;
    while (!stack.empty()) {
        auto [nodeIdx, start, count] = stack.back();
        stack.pop_back();

        Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
        Vec3 cmin{1e30f, 1e30f, 1e30f}, cmax{-1e30f, -1e30f, -1e30f};
        for (uint32_t i = start; i < start + count; i++) {
            const auto& it = items[order[i]];
            bmin = min3(bmin, it.bmin);
            bmax = max3(bmax, it.bmax);
            cmin = min3(cmin, it.cent);
            cmax = max3(cmax, it.cent);
        }

        BvhNodeGpu& node = nodes[nodeIdx];
        node.bmin[0] = bmin.x - 1e-4f;
        node.bmin[1] = bmin.y - 1e-4f;
        node.bmin[2] = bmin.z - 1e-4f;
        node.bmax[0] = bmax.x + 1e-4f;
        node.bmax[1] = bmax.y + 1e-4f;
        node.bmax[2] = bmax.z + 1e-4f;

        if (count == 1) {
            node.leftOrFirst = items[order[start]].meshIdx;
            node.triCount = 1u;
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
                const auto& it = items[order[i]];
                int bi = std::min(kBins - 1, std::max(0, static_cast<int>((it.cent[axis] - cmin[axis]) * scale)));
                binCnt[bi]++;
                binMin[bi] = min3(binMin[bi], it.bmin);
                binMax[bi] = max3(binMax[bi], it.bmax);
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
            auto it = std::partition(order.begin() + start, order.begin() + start + count, [&](uint32_t idx) {
                return items[idx].cent[bestAxis] < bestPos;
            });
            mid = static_cast<uint32_t>(it - order.begin());
        }
        if (mid == start || mid == start + count) {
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
    return nodes;
}

WallSurfacePlan buildWallSurfacePlan(const std::vector<SceneMesh>& meshes) {
    WallSurfacePlan plan;
    plan.wallFaces.assign(kMaxWallAtlasSlots, 0u);
    plan.wallTileBaseByIndex.assign(meshes.size(), 0u);

    struct Cand {
        uint32_t idx;
        bool isWall;
        float area;
    };
    std::vector<Cand> cands;
    cands.reserve(meshes.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(meshes.size()); i++) {
        const SceneMesh& m = meshes[i];
        if (!m.visible || m.meshType != MeshType::Box) continue;
        if (m.isEmissive || m.isMirror) continue;
        float area = m.dims.x * m.dims.y + m.dims.y * m.dims.z + m.dims.z * m.dims.x;
        cands.push_back({i, m.isWall, area});
    }

    std::vector<uint32_t> selected;
    if (cands.size() <= kMaxWallAtlasBoxes) {
        selected.reserve(cands.size());
        for (const auto& c : cands) selected.push_back(c.idx);
    } else {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.isWall != b.isWall) return a.isWall;
            return a.area > b.area;
        });
        selected.reserve(kMaxWallAtlasBoxes);
        for (uint32_t k = 0; k < kMaxWallAtlasBoxes; k++) selected.push_back(cands[k].idx);
        std::sort(selected.begin(), selected.end());
    }

    uint32_t faceCursor = 0u;
    for (uint32_t meshIdx : selected) {
        plan.wallTileBaseByIndex[meshIdx] = faceCursor + 1u;
        for (uint32_t f = 0u; f < 6u; f++) {
            plan.wallFaces[faceCursor + f] = ((meshIdx & 0x1fffffffu) << 3u) | (f & 7u);
        }
        faceCursor += 6u;
    }
    plan.wallFaceCount = faceCursor;
    return plan;
}

ProxyBoxPlan buildProxyBoxPlan(const std::vector<SceneMesh>& meshes) {
    ProxyBoxPlan plan;
    plan.proxyFaces.assign(kMaxProxySlots, 0u);
    plan.proxyTileBaseByIndex.assign(meshes.size(), 0u);

    struct Cand {
        uint32_t idx;
        float area;
    };
    std::vector<Cand> cands;
    cands.reserve(meshes.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(meshes.size()); i++) {
        const SceneMesh& m = meshes[i];
        if (!m.visible || m.isEmissive || m.isMirror) continue;
        if (m.meshType == MeshType::Box || m.skinRig != nullptr) continue;
        if (m.meshType == MeshType::TriangleBvh && !m.bvhData) continue;

        Vec3 wmin, wmax;
        computeWorldAabb(m, wmin, wmax);
        float sx = std::max(1e-4f, wmax.x - wmin.x);
        float sy = std::max(1e-4f, wmax.y - wmin.y);
        float sz = std::max(1e-4f, wmax.z - wmin.z);
        float area = sx * sy + sy * sz + sz * sx;
        cands.push_back({i, area});
    }

    std::vector<uint32_t> selected;
    if (cands.size() <= kMaxProxyBoxes) {
        selected.reserve(cands.size());
        for (const auto& c : cands) selected.push_back(c.idx);
    } else {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.area > b.area;
        });
        selected.reserve(kMaxProxyBoxes);
        for (uint32_t k = 0; k < kMaxProxyBoxes; k++) selected.push_back(cands[k].idx);
        std::sort(selected.begin(), selected.end());
    }

    uint32_t faceCursor = 0u;
    for (uint32_t meshIdx : selected) {
        plan.proxyTileBaseByIndex[meshIdx] = faceCursor + 1u;
        for (uint32_t f = 0u; f < 6u; f++) {
            plan.proxyFaces[faceCursor + f] = ((meshIdx & 0x1fffffffu) << 3u) | (f & 7u);
        }
        faceCursor += 6u;
    }
    plan.proxyFaceCount = faceCursor;
    return plan;
}

void packMeshesMetadataOnly(
    const std::vector<SceneMesh>& meshes,
    const std::unordered_map<std::string, MeshOffsets>& offsetMap,
    std::vector<MeshGpu>& outMeshes,
    const std::vector<uint32_t>* wallTileBaseByIndex,
    const std::vector<uint32_t>* proxyTileBaseByIndex
) {
    outMeshes.resize(meshes.size());
    for (size_t i = 0; i < meshes.size(); i++) {
        const SceneMesh& m = meshes[i];
        MeshGpu& g = outMeshes[i];

        float safeScale = std::max(0.005f, m.scale);
        Vec3 wmin, wmax;
        computeWorldAabb(m, wmin, wmax);

        auto it = offsetMap.find(m.id);
        uint32_t bvhRoot = (it != offsetMap.end()) ? it->second.bvhRoot : 0u;
        uint32_t triOffset = (it != offsetMap.end()) ? it->second.triOffset : 0u;

        uint32_t wallBase = (wallTileBaseByIndex && i < wallTileBaseByIndex->size())
            ? (*wallTileBaseByIndex)[i]
            : 0u;
        uint32_t proxyBase = (proxyTileBaseByIndex && i < proxyTileBaseByIndex->size())
            ? (*proxyTileBaseByIndex)[i]
            : 0u;

        bool useCap = m.capsuleShadows && m.skinRig && !m.skinRig->capsules.empty();
        uint32_t flags =
            (m.isEmissive ? 1u : 0u) |
            (m.isMirror ? 2u : 0u) |
            (m.excludeFromRadiance ? 4u : 0u) |
            (m.visible ? 8u : 0u) |
            (useCap ? kFlagCapsuleShadow : 0u) |
            (m.meshType == MeshType::Box && m.opening == WallOpeningType::Door ? kFlagWallDoor : 0u) |
            (m.meshType == MeshType::Box && m.opening == WallOpeningType::Window ? kFlagWallWindow : 0u) |
            ((proxyBase > 0u && wallBase == 0u) ? kFlagProxyBox : 0u);

        g.pos[0] = m.pos.x; g.pos[1] = m.pos.y; g.pos[2] = m.pos.z;
        g.scale = safeScale;

        g.aabbMin[0] = wmin.x; g.aabbMin[1] = wmin.y; g.aabbMin[2] = wmin.z;
        g.bvhRoot = bvhRoot;

        g.aabbMax[0] = wmax.x; g.aabbMax[1] = wmax.y; g.aabbMax[2] = wmax.z;
        g.meshType = static_cast<uint32_t>(m.meshType);

        g.color[0] = m.color.x; g.color[1] = m.color.y; g.color[2] = m.color.z;
        g.flags = flags;

        g.emissivePower = m.emissivePower;
        g.rotY = m.rotY;
        g.invScale = 1.0f / safeScale;
        g.triOffset = triOffset;

        g.dims[0] = m.dims.x; g.dims[1] = m.dims.y; g.dims[2] = m.dims.z;
        g.metallic = clampf(m.metallic, 0.0f, 1.0f);

        g.pbrParams[0] = clampf(m.roughness, 0.02f, 1.0f);
        g.pbrParams[1] = clampf(m.clearcoat, 0.0f, 1.0f);
        g.pbrParams[2] = clampf(m.ior, 1.0f, 3.0f);
        g.pbrParams[3] = static_cast<float>(wallBase > 0u ? wallBase : proxyBase);

        g.texIds[0] = m.albedoTexIdx;
        g.texIds[1] = m.mrTexIdx;
        g.texIds[2] = m.normalTexIdx;
        g.texIds[3] = m.emissiveTexIdx;
    }
}

void packFullSceneGeometry(
    const std::vector<SceneMesh>& meshes,
    std::vector<MeshGpu>& outMeshes,
    std::vector<BvhNodeGpu>& outBvhNodes,
    std::vector<TriGpu>& outTris,
    std::unordered_map<std::string, MeshOffsets>& outOffsetMap,
    const std::vector<uint32_t>* wallTileBaseByIndex,
    const std::vector<uint32_t>* proxyTileBaseByIndex
) {
    outOffsetMap.clear();
    uint32_t totalNodes = 0;
    uint32_t totalTris = 0;
    for (const auto& m : meshes) {
        if (m.meshType == MeshType::TriangleBvh && m.bvhData) {
            totalNodes += m.bvhData->nodeCount;
            totalTris += m.bvhData->triCount;
        }
    }

    outBvhNodes.resize(std::max<uint32_t>(1u, totalNodes));
    outTris.resize(std::max<uint32_t>(1u, totalTris));
    if (totalNodes == 0) outBvhNodes[0] = {};
    if (totalTris == 0) outTris[0] = {};

    uint32_t nodeCursor = 0;
    uint32_t triCursor = 0;
    for (const auto& m : meshes) {
        if (m.meshType != MeshType::TriangleBvh || !m.bvhData) continue;
        const auto& bvh = *m.bvhData;
        outOffsetMap[m.id] = {nodeCursor, triCursor, bvh.triCount, bvh.nodeCount};

        if (bvh.triCount > 0) {
            std::copy(bvh.tris.begin(), bvh.tris.end(), outTris.begin() + triCursor);
        }
        if (bvh.nodeCount > 0) {
            writeOffsetBvhNodes(bvh, nodeCursor, triCursor, outBvhNodes.data() + nodeCursor);
        }
        nodeCursor += bvh.nodeCount;
        triCursor += bvh.triCount;
    }

    packMeshesMetadataOnly(meshes, outOffsetMap, outMeshes, wallTileBaseByIndex, proxyTileBaseByIndex);
}

void packCapsulesBuffer(
    const std::vector<SceneMesh>& meshes,
    CapsulesBufferData& outData
) {
    outData = {};
    std::vector<WorldCapsule> tmpCaps;
    uint32_t totalCount = 0;

    for (size_t i = 0; i < meshes.size() && totalCount < kMaxCapsules; i++) {
        const SceneMesh& m = meshes[i];
        if (!m.visible || !m.capsuleShadows || !m.skinRig || m.skinRig->capsules.empty()) continue;

        tmpCaps.clear();
        uint32_t written = transformBoneCapsulesToWorld(
            *m.skinRig, m.pos, m.scale, m.rotY, tmpCaps, kMaxCapsules - totalCount
        );

        float softness = clampf(m.capsuleShadowSoftness, 0.15f, 3.0f);
        for (uint32_t k = 0; k < written; k++) {
            const WorldCapsule& wc = tmpCaps[k];
            CapsuleGpu& dst = outData.caps[totalCount + k];
            dst.aRad[0] = wc.a.x; dst.aRad[1] = wc.a.y; dst.aRad[2] = wc.a.z; dst.aRad[3] = wc.radius;
            dst.bSoft[0] = wc.b.x; dst.bSoft[1] = wc.b.y; dst.bSoft[2] = wc.b.z; dst.bSoft[3] = softness;
            dst.meta[0] = static_cast<float>(i);
            dst.meta[1] = 1.0f;
            dst.meta[2] = 0.0f;
            dst.meta[3] = 0.0f;
        }
        totalCount += written;
    }

    outData.header[0] = totalCount;
}

} // namespace dx12
