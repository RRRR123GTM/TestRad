#include "house_builder.h"
#include "bvh.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <memory>

namespace dx12 {

namespace {

std::string toLowerCopy(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

SceneMesh makeWallPart(
    const std::string& id,
    const std::string& name,
    const Vec3& pos,
    const Vec3& fullDims,
    float rotY,
    const Vec3& color,
    float roughness = 0.78f,
    float metallic = 0.0f,
    WallOpeningType opening = WallOpeningType::Solid
) {
    SceneMesh m{};
    m.id = id;
    m.name = name;
    m.meshType = MeshType::Box;
    m.isWall = true;
    m.opening = opening;
    m.pos = pos;
    m.scale = 1.0f;
    m.dims = {
        std::max(0.005f, fullDims.x * 0.5f),
        std::max(0.005f, fullDims.y * 0.5f),
        std::max(0.005f, fullDims.z * 0.5f),
    };
    m.rotY = rotY;
    m.color = color;
    m.roughness = roughness;
    m.metallic = metallic;
    m.visible = true;
    return m;
}

Vec3 hexColorLinearApprox(float r, float g, float b) {
    return {
        std::pow(clampf(r, 0.0f, 1.0f), 2.2f),
        std::pow(clampf(g, 0.0f, 1.0f), 2.2f),
        std::pow(clampf(b, 0.0f, 1.0f), 2.2f),
    };
}

Vec3 srgbByteColor(uint8_t r, uint8_t g, uint8_t b) {
    return hexColorLinearApprox(r / 255.0f, g / 255.0f, b / 255.0f);
}

using Pt2 = std::array<float, 2>;

std::vector<Pt2> orientPolygonXZ(std::vector<Pt2> pts) {
    float area2 = 0.0f;
    size_t n = pts.size();
    for (size_t i = 0; i < n; i++) {
        const auto& a = pts[i];
        const auto& b = pts[(i + 1) % n];
        area2 += a[0] * b[1] - a[1] * b[0];
    }
    if (area2 > 0.0f) {
        std::reverse(pts.begin(), pts.end());
    }
    return pts;
}

std::vector<Pt2> expandPolygonXZ(const std::vector<Pt2>& pts, float expand) {
    if (std::abs(expand) < 1e-6f || pts.size() < 3) return pts;
    size_t n = pts.size();
    std::vector<Pt2> edgeNorms(n);
    for (size_t i = 0; i < n; i++) {
        const auto& a = pts[i];
        const auto& b = pts[(i + 1) % n];
        float dx = b[0] - a[0];
        float dz = b[1] - a[1];
        float len = std::max(1e-6f, std::hypot(dx, dz));
        edgeNorms[i] = {-dz / len, dx / len};
    }
    std::vector<Pt2> out;
    out.reserve(n);
    for (size_t i = 0; i < n; i++) {
        const auto& nPrev = edgeNorms[(i + n - 1) % n];
        const auto& nNext = edgeNorms[i];
        float mx = nPrev[0] + nNext[0];
        float mz = nPrev[1] + nNext[1];
        float mLen = std::hypot(mx, mz);
        if (mLen < 1e-5f) {
            out.push_back({pts[i][0] + nNext[0] * expand, pts[i][1] + nNext[1] * expand});
        } else {
            float ux = mx / mLen;
            float uz = mz / mLen;
            float cosHalf = std::max(0.45f, ux * nPrev[0] + uz * nPrev[1]);
            float dist = expand / cosHalf;
            out.push_back({pts[i][0] + ux * dist, pts[i][1] + uz * dist});
        }
    }
    return out;
}

float cross2XZ(const Pt2& a, const Pt2& b, const Pt2& c) {
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

std::vector<std::array<uint32_t, 3>> earClipXZ(const std::vector<Pt2>& poly) {
    size_t n = poly.size();
    std::vector<std::array<uint32_t, 3>> tris;
    if (n < 3) return tris;
    std::vector<uint32_t> indices(n);
    for (size_t i = 0; i < n; i++) indices[i] = static_cast<uint32_t>(i);
    size_t guard = n * n + 16;

    while (indices.size() > 3 && guard-- > 0) {
        bool clipped = false;
        size_t m = indices.size();
        for (size_t k = 0; k < m; k++) {
            uint32_t i0 = indices[(k + m - 1) % m];
            uint32_t i1 = indices[k];
            uint32_t i2 = indices[(k + 1) % m];
            const auto& a = poly[i0];
            const auto& b = poly[i1];
            const auto& c = poly[i2];
            if (cross2XZ(a, b, c) >= -1e-7f) continue;

            bool containsAny = false;
            for (size_t j = 0; j < m; j++) {
                uint32_t idx = indices[j];
                if (idx == i0 || idx == i1 || idx == i2) continue;
                const auto& p = poly[idx];
                if (cross2XZ(a, b, p) <= 1e-7f && cross2XZ(b, c, p) <= 1e-7f && cross2XZ(c, a, p) <= 1e-7f) {
                    containsAny = true;
                    break;
                }
            }
            if (!containsAny) {
                tris.push_back({i0, i1, i2});
                indices.erase(indices.begin() + static_cast<ptrdiff_t>(k));
                clipped = true;
                break;
            }
        }
        if (!clipped) break;
    }

    if (indices.size() == 3) {
        tris.push_back({indices[0], indices[1], indices[2]});
    }
    return tris;
}

SceneMesh makeTriMeshPart(
    const std::string& id,
    const std::string& name,
    const Vec3& pos,
    float rotY,
    const Vec3& color,
    float roughness,
    float metallic,
    const std::vector<float>& positions,
    const std::vector<float>& normals,
    const std::vector<float>& uvs,
    const std::vector<uint32_t>& indices
) {
    auto bvh = std::make_shared<MeshBvhData>(buildMeshBvh(positions, normals, uvs, indices));
    SceneMesh m{};
    m.id = id;
    m.name = name;
    m.meshType = MeshType::TriangleBvh;
    m.isWall = false;
    m.pos = pos;
    m.scale = 1.0f;
    m.rotY = rotY;
    m.color = color;
    m.roughness = roughness;
    m.metallic = metallic;
    m.visible = true;
    m.bvhData = std::move(bvh);
    return m;
}

SceneMesh buildPolygonPrismMesh(
    const std::string& id,
    const std::string& name,
    const std::vector<Pt2>& rawPolyXZ,
    float yBottom,
    float yTop,
    const Vec3& color,
    float roughness,
    float metallic = 0.0f,
    float outwardExpand = 0.0f
) {
    auto poly = expandPolygonXZ(orientPolygonXZ(rawPolyXZ), outwardExpand);
    auto tris = earClipXZ(poly);

    float minX = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float minZ = std::numeric_limits<float>::infinity();
    float maxZ = -std::numeric_limits<float>::infinity();
    for (const auto& p : poly) {
        minX = std::min(minX, p[0]);
        maxX = std::max(maxX, p[0]);
        minZ = std::min(minZ, p[1]);
        maxZ = std::max(maxZ, p[1]);
    }
    float cx = (minX + maxX) * 0.5f;
    float cy = (yBottom + yTop) * 0.5f;
    float cz = (minZ + maxZ) * 0.5f;
    float yb = yBottom - cy;
    float yt = yTop - cy;

    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<uint32_t> indices;

    auto pushTri = [&](float ax, float ay, float az,
                       float bx, float by, float bz,
                       float cxp, float cyp, float czp,
                       float nx, float ny, float nz,
                       float u0, float v0, float u1, float v1, float u2, float v2) {
        uint32_t base = static_cast<uint32_t>(positions.size() / 3);
        positions.insert(positions.end(), {ax, ay, az, bx, by, bz, cxp, cyp, czp});
        normals.insert(normals.end(), {nx, ny, nz, nx, ny, nz, nx, ny, nz});
        uvs.insert(uvs.end(), {u0, v0, u1, v1, u2, v2});
        indices.insert(indices.end(), {base, base + 1, base + 2});
    };

    for (const auto& t : tris) {
        const auto& p0 = poly[t[0]];
        const auto& p1 = poly[t[1]];
        const auto& p2 = poly[t[2]];
        float x0 = p0[0] - cx, z0 = p0[1] - cz;
        float x1 = p1[0] - cx, z1 = p1[1] - cz;
        float x2 = p2[0] - cx, z2 = p2[1] - cz;
        pushTri(x0, yt, z0, x1, yt, z1, x2, yt, z2, 0.0f, 1.0f, 0.0f,
                p0[0] * 0.5f, p0[1] * 0.5f, p1[0] * 0.5f, p1[1] * 0.5f, p2[0] * 0.5f, p2[1] * 0.5f);
        pushTri(x0, yb, z0, x2, yb, z2, x1, yb, z1, 0.0f, -1.0f, 0.0f,
                p0[0] * 0.5f, p0[1] * 0.5f, p2[0] * 0.5f, p2[1] * 0.5f, p1[0] * 0.5f, p1[1] * 0.5f);
    }

    size_t n = poly.size();
    for (size_t i = 0; i < n; i++) {
        const auto& a = poly[i];
        const auto& b = poly[(i + 1) % n];
        float dx = b[0] - a[0];
        float dz = b[1] - a[1];
        float len = std::max(1e-6f, std::hypot(dx, dz));
        float nx = -dz / len;
        float nz = dx / len;
        float ax = a[0] - cx, az = a[1] - cz;
        float bx = b[0] - cx, bz = b[1] - cz;
        pushTri(ax, yb, az, bx, yb, bz, bx, yt, bz, nx, 0.0f, nz, 0.0f, 0.0f, len, 0.0f, len, 1.0f);
        pushTri(ax, yb, az, bx, yt, bz, ax, yt, az, nx, 0.0f, nz, 0.0f, 0.0f, len, 1.0f, 0.0f, 1.0f);
    }

    return makeTriMeshPart(id, name, {cx, cy, cz}, 0.0f, color, roughness, metallic, positions, normals, uvs, indices);
}

void pushBoxTris(
    std::vector<float>& positions,
    std::vector<float>& normals,
    std::vector<float>& uvs,
    std::vector<uint32_t>& indices,
    float cx,
    float cy,
    float cz,
    float sx,
    float sy,
    float sz
) {
    float hx = sx * 0.5f;
    float hy = sy * 0.5f;
    float hz = sz * 0.5f;
    float x0 = cx - hx, x1 = cx + hx;
    float y0 = cy - hy, y1 = cy + hy;
    float z0 = cz - hz, z1 = cz + hz;

    auto quad = [&](float ax, float ay, float az,
                    float bx, float by, float bz,
                    float cxp, float cyp, float czp,
                    float dxp, float dyp, float dzp,
                    float nx, float ny, float nz) {
        uint32_t base = static_cast<uint32_t>(positions.size() / 3);
        positions.insert(positions.end(), {ax, ay, az, bx, by, bz, cxp, cyp, czp, dxp, dyp, dzp});
        for (int i = 0; i < 4; i++) normals.insert(normals.end(), {nx, ny, nz});
        uvs.insert(uvs.end(), {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f});
        indices.insert(indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    };

    quad(x1, y0, z1, x1, y0, z0, x1, y1, z0, x1, y1, z1, 1.0f, 0.0f, 0.0f);
    quad(x0, y0, z0, x0, y0, z1, x0, y1, z1, x0, y1, z0, -1.0f, 0.0f, 0.0f);
    quad(x0, y1, z1, x1, y1, z1, x1, y1, z0, x0, y1, z0, 0.0f, 1.0f, 0.0f);
    quad(x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, 0.0f, -1.0f, 0.0f);
    quad(x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1, 0.0f, 0.0f, 1.0f);
    quad(x1, y0, z0, x0, y0, z0, x0, y1, z0, x1, y1, z0, 0.0f, 0.0f, -1.0f);
}

SceneMesh buildGroundedTableMesh(
    const std::string& id,
    const std::string& name,
    float px,
    float pz,
    float floorTopY,
    float width,
    float height,
    float depth,
    float rotY,
    const Vec3& color
) {
    std::vector<float> positions, normals, uvs;
    std::vector<uint32_t> indices;
    float topThick = std::max(0.014f, height * 0.17f);
    float legH = std::max(0.02f, height - topThick);
    float legW = std::max(0.012f, std::min(width, depth) * 0.085f);
    float halfH = height * 0.5f;

    pushBoxTris(positions, normals, uvs, indices, 0.0f, halfH - topThick * 0.5f, 0.0f, width, topThick, depth);

    float lx = width * 0.5f - legW * 1.1f;
    float lz = depth * 0.5f - legW * 1.1f;
    float legY = -halfH + legH * 0.5f;
    pushBoxTris(positions, normals, uvs, indices, -lx, legY, -lz, legW, legH, legW);
    pushBoxTris(positions, normals, uvs, indices, +lx, legY, -lz, legW, legH, legW);
    pushBoxTris(positions, normals, uvs, indices, +lx, legY, +lz, legW, legH, legW);
    pushBoxTris(positions, normals, uvs, indices, -lx, legY, +lz, legW, legH, legW);

    return makeTriMeshPart(id, name, {px, floorTopY + halfH, pz}, rotY, color, 0.40f, 0.04f, positions, normals, uvs, indices);
}

std::vector<SceneMesh> buildCornerPosts(
    const std::vector<Pt2>& pts,
    float floorY,
    float height,
    float thickness,
    const Vec3& color,
    const std::string& idPrefix
) {
    std::vector<SceneMesh> out;
    size_t n = pts.size();
    for (size_t i = 0; i < n; i++) {
        const auto& pPrev = pts[(i + n - 1) % n];
        const auto& pCurr = pts[i];
        const auto& pNext = pts[(i + 1) % n];
        float dx1 = pCurr[0] - pPrev[0], dz1 = pCurr[1] - pPrev[1];
        float dx2 = pNext[0] - pCurr[0], dz2 = pNext[1] - pCurr[1];
        float l1 = std::max(1e-5f, std::hypot(dx1, dz1));
        float l2 = std::max(1e-5f, std::hypot(dx2, dz2));
        float bx = dx1 / l1 + dx2 / l2;
        float bz = dz1 / l1 + dz2 / l2;
        float rotY = (std::hypot(bx, bz) > 1e-4f) ? std::atan2(-bz, bx) : std::atan2(-dz2, dx2);
        out.push_back(makeWallPart(
            idPrefix + "-c" + std::to_string(i + 1),
            "Corner Trim " + std::to_string(i + 1),
            {pCurr[0], floorY + height * 0.5f, pCurr[1]},
            {thickness * 1.04f, height + 0.0005f, thickness * 1.04f},
            rotY,
            color,
            0.74f,
            0.0f
        ));
    }
    return out;
}

} // namespace

std::vector<SceneMesh> buildWallSegmentMeshes(
    float x0,
    float z0,
    float x1,
    float z1,
    const WallSegmentOptions& opts,
    const std::string& idPrefix,
    const std::string& labelBase
) {
    float dx = x1 - x0;
    float dz = z1 - z0;
    float len = std::hypot(dx, dz);
    if (len < 0.04f) return {};

    float H = std::max(0.15f, opts.height);
    float T = std::max(0.02f, opts.thickness);
    float rotY = std::atan2(-dz, dx);
    float midX = (x0 + x1) * 0.5f;
    float midZ = (z0 + z1) * 0.5f;
    float ext = opts.miterExtend ? (T * 0.45f) : 0.0f;
    WallOpeningType op = (opts.opening == WallOpeningType::Solid || len < T * 2.4f)
        ? WallOpeningType::Solid
        : opts.opening;

    return {
        makeWallPart(
            idPrefix + "-w",
            labelBase,
            {midX, opts.floorY + H * 0.5f, midZ},
            {len + ext, H, T},
            rotY,
            opts.color,
            opts.roughness,
            opts.metallic,
            op
        )
    };
}

std::vector<SceneMesh> carveWallOpening(
    const SceneMesh& wall,
    WallOpeningType opening,
    const std::string& /*idPrefix*/
) {
    SceneMesh out = wall;
    out.opening = opening;
    return {std::move(out)};
}

bool isWallSlab(const SceneMesh& m) {
    if (m.meshType != MeshType::Box || !m.isWall) return false;
    if (m.id == "house-ground" || m.id.rfind("house-corner-", 0) == 0 || m.id == "house-rug" || m.id == "house-pillar") {
        return true;
    }
    std::string lower = toLowerCopy(m.name);
    if (lower.find("ground") != std::string::npos ||
        lower.find("roof") != std::string::npos ||
        lower.find("floor") != std::string::npos ||
        lower.find("ceiling") != std::string::npos ||
        lower.find("rug") != std::string::npos ||
        lower.find("patio") != std::string::npos) {
        return true;
    }
    return m.dims.z > m.dims.y * 1.15f;
}

std::vector<FloorWallFootprint> extractWallFootprints(const std::vector<SceneMesh>& meshes) {
    std::vector<FloorWallFootprint> out;
    for (const auto& m : meshes) {
        if (!m.visible || m.meshType != MeshType::Box || !m.isWall) continue;
        if (m.id == "house-ground" ||
            m.id.rfind("house-corner-", 0) == 0 ||
            m.id == "house-rug" ||
            toLowerCopy(m.name).find("ground") != std::string::npos) {
            continue;
        }
        float len = m.dims.x * 2.0f;
        float h = m.dims.y * 2.0f;
        float thick = m.dims.z * 2.0f;
        float tx = std::cos(m.rotY);
        float tz = -std::sin(m.rotY);
        FloorWallFootprint fp{};
        fp.id = m.id;
        fp.x0 = m.pos.x - tx * len * 0.5f;
        fp.z0 = m.pos.z - tz * len * 0.5f;
        fp.x1 = m.pos.x + tx * len * 0.5f;
        fp.z1 = m.pos.z + tz * len * 0.5f;
        fp.thickness = thick;
        fp.height = h;
        fp.color = m.color;
        fp.isSlab = isWallSlab(m);
        fp.opening = m.opening;
        out.push_back(std::move(fp));
    }
    return out;
}

std::vector<std::array<float, 2>> extractWallEndpointsXZ(const std::vector<SceneMesh>& meshes) {
    std::vector<std::array<float, 2>> pts;
    for (const auto& m : meshes) {
        if (!m.visible || m.meshType != MeshType::Box || !m.isWall || isWallSlab(m)) continue;
        if (m.dims.y * 2.0f < 0.25f) continue;
        float halfLen = m.dims.x;
        float tx = std::cos(m.rotY);
        float tz = -std::sin(m.rotY);
        pts.push_back({m.pos.x - tx * halfLen, m.pos.z - tz * halfLen});
        pts.push_back({m.pos.x + tx * halfLen, m.pos.z + tz * halfLen});
    }
    return pts;
}

bool snapFloorPoint(
    float rawX,
    float rawZ,
    const std::vector<SceneMesh>& meshes,
    const std::vector<std::array<float, 2>>& extraPts,
    float gridStep,
    float endpointSnapRadius,
    float& outX,
    float& outZ
) {
    float bestDist = endpointSnapRadius;
    bool found = false;
    float bestX = rawX, bestZ = rawZ;

    auto pts = extractWallEndpointsXZ(meshes);
    pts.insert(pts.end(), extraPts.begin(), extraPts.end());
    for (const auto& c : pts) {
        float d = std::hypot(c[0] - rawX, c[1] - rawZ);
        if (d < bestDist) {
            bestDist = d;
            bestX = c[0];
            bestZ = c[1];
            found = true;
        }
    }
    if (found) {
        outX = bestX;
        outZ = bestZ;
        return true;
    }
    if (gridStep > 1e-4f) {
        outX = std::round(rawX / gridStep) * gridStep;
        outZ = std::round(rawZ / gridStep) * gridStep;
    } else {
        outX = rawX;
        outZ = rawZ;
    }
    return false;
}

RadianceVolumeState computeHouseRadianceBounds(const std::vector<SceneMesh>& meshes, float S) {
    float minX = std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float minZ = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    float maxZ = -std::numeric_limits<float>::infinity();

    for (const auto& m : meshes) {
        if (!m.visible) continue;
        if (m.id == "house-ground" || toLowerCopy(m.name).find("ground") != std::string::npos) continue;
        Vec3 bmin{}, bmax{};
        computeWorldAabb(m, bmin, bmax);
        minX = std::min(minX, bmin.x);
        minY = std::min(minY, bmin.y);
        minZ = std::min(minZ, bmin.z);
        maxX = std::max(maxX, bmax.x);
        maxY = std::max(maxY, bmax.y);
        maxZ = std::max(maxZ, bmax.z);
    }

    if (!std::isfinite(minX)) {
        return {{0.0f, 0.45f * S, 0.0f}, {2.8f * S, 1.3f * S, 2.8f * S}};
    }

    float padXZ = 0.36f * S;
    float padTop = 0.24f * S;
    float padBot = 0.04f * S;
    minX -= padXZ;
    maxX += padXZ;
    minZ -= padXZ;
    maxZ += padXZ;
    minY -= padBot;
    maxY += padTop;

    RadianceVolumeState rv{};
    rv.origin = {(minX + maxX) * 0.5f, (minY + maxY) * 0.5f, (minZ + maxZ) * 0.5f};
    rv.size = {
        std::max(1.0f * S, maxX - minX),
        std::max(0.8f * S, maxY - minY),
        std::max(1.0f * S, maxZ - minZ),
    };
    return rv;
}

SceneMesh createGroundYardMesh(float S, float cx, float cz) {
    return makeWallPart(
        "house-ground",
        "Ground Yard",
        {cx, -0.025f * S, cz},
        {14.0f * S, 0.05f * S, 14.0f * S},
        0.0f,
        srgbByteColor(92, 102, 78),
        0.92f,
        0.0f
    );
}

HousePresetResult buildHousePreset(HousePresetId preset, float S) {
    float H = 0.86f * S;
    float T = 0.065f * S;
    float floorTop = 0.018f * S;
    HousePresetResult res{};
    res.meshes.push_back(createGroundYardMesh(S, 0.0f, 0.15f * S));

    auto append = [&](std::vector<SceneMesh>&& part) {
        for (auto& m : part) res.meshes.push_back(std::move(m));
    };

    auto makeOpts = [&](const Vec3& color, WallOpeningType op) -> WallSegmentOptions {
        WallSegmentOptions o{};
        o.floorY = 0.0f;
        o.height = H;
        o.thickness = T;
        o.color = color;
        o.roughness = 0.78f;
        o.opening = op;
        o.miterExtend = false;
        return o;
    };

    Vec3 trim = srgbByteColor(223, 216, 204);
    Vec3 ceilingPlaster = srgbByteColor(235, 228, 216);

    if (preset == HousePresetId::Pentagon) {
        res.name = "5-Wall House";
        Vec3 cream = srgbByteColor(231, 224, 210);
        Vec3 terra = srgbByteColor(201, 111, 83);
        Vec3 sage = srgbByteColor(125, 152, 138);
        Vec3 oak = srgbByteColor(168, 127, 86);
        Vec3 slate = srgbByteColor(69, 74, 84);

        std::vector<Pt2> pts = {
            {-0.72f * S, -0.58f * S},
            {+0.72f * S, -0.58f * S},
            {+1.18f * S, +0.36f * S},
            {+0.00f * S, +1.24f * S},
            {-1.14f * S, +0.40f * S},
        };

        append(buildWallSegmentMeshes(pts[0][0], pts[0][1], pts[1][0], pts[1][1], makeOpts(cream, WallOpeningType::Window), "house-p1", "Back Window Wall"));
        append(buildWallSegmentMeshes(pts[1][0], pts[1][1], pts[2][0], pts[2][1], makeOpts(terra, WallOpeningType::Solid), "house-p2", "East Terracotta Wall"));
        append(buildWallSegmentMeshes(pts[2][0], pts[2][1], pts[3][0], pts[3][1], makeOpts(cream, WallOpeningType::Door), "house-p3", "Front Entry Wall"));
        append(buildWallSegmentMeshes(pts[3][0], pts[3][1], pts[4][0], pts[4][1], makeOpts(cream, WallOpeningType::Window), "house-p4", "Front Window Wall"));
        append(buildWallSegmentMeshes(pts[4][0], pts[4][1], pts[0][0], pts[0][1], makeOpts(sage, WallOpeningType::Solid), "house-p5", "West Sage Wall"));
        append(buildCornerPosts(pts, 0.0f, H, T, trim, "house-corner-p"));

        res.meshes.push_back(buildPolygonPrismMesh("house-floor", "House Hardwood Floor", pts, 0.0f, floorTop, oak, 0.48f, 0.0f, T * 0.46f));
        res.meshes.push_back(buildPolygonPrismMesh("house-ceiling", "House Plaster Ceiling", pts, H - 0.016f * S, H, ceilingPlaster, 0.86f, 0.0f, T * 0.46f));
        res.meshes.push_back(buildPolygonPrismMesh("house-roof", "House Slate Roof", pts, H + 0.001f * S, H + 0.052f * S, slate, 0.72f, 0.0f, T * 1.8f));

        res.meshes.push_back(makeWallPart("house-rug", "Woven Area Rug", {0.0f, floorTop + 0.002f * S, 0.14f * S}, {0.84f * S, 0.004f * S, 0.62f * S}, 0.22f, srgbByteColor(207, 198, 182), 0.90f));
        res.meshes.push_back(buildGroundedTableMesh("house-table", "Coffee Table", 0.02f * S, 0.12f * S, floorTop + 0.004f * S, 0.46f * S, 0.155f * S, 0.30f * S, 0.22f, srgbByteColor(216, 202, 184)));
        res.meshes.push_back(makeWallPart("house-pillar", "Accent Pedestal", {-0.45f * S, floorTop + 0.15f * S, -0.18f * S}, {0.16f * S, 0.30f * S, 0.16f * S}, 0.35f, srgbByteColor(214, 178, 110), 0.34f, 0.25f));

        SceneMesh orb{};
        orb.id = "house-orb";
        orb.name = "Sculpture Orb";
        orb.meshType = MeshType::Sphere;
        orb.pos = {-0.45f * S, floorTop + 0.30f * S + 0.055f * S, -0.18f * S};
        orb.scale = 0.055f * S;
        orb.color = srgbByteColor(236, 228, 213);
        orb.metallic = 0.15f;
        orb.roughness = 0.20f;
        orb.clearcoat = 0.55f;
        orb.visible = true;
        res.meshes.push_back(std::move(orb));

        SceneLight l1{};
        l1.id = "house-light-main";
        l1.name = "Living Ceiling Lamp";
        l1.type = LightType::Point;
        l1.pos = {0.0f, H - 0.11f * S, 0.15f * S};
        l1.color = hexColorLinearApprox(1.0f, 209.0f / 255.0f, 148.0f / 255.0f);
        l1.intensity = 8.5f;
        l1.range = 3.4f * S;
        l1.tubeRadius = 0.032f * S;
        l1.showFixture = true;
        l1.castShadows = true;
        res.lights.push_back(l1);

        SceneLight l2{};
        l2.id = "house-light-fill";
        l2.name = "Porch Accent Spot";
        l2.type = LightType::Spot;
        l2.pos = {0.72f * S, H - 0.08f * S, 0.96f * S};
        l2.yaw = -0.6f;
        l2.pitch = -1.1f;
        l2.color = hexColorLinearApprox(1.0f, 232.0f / 255.0f, 194.0f / 255.0f);
        l2.intensity = 6.0f;
        l2.innerAngleDeg = 22.0f;
        l2.outerAngleDeg = 48.0f;
        l2.range = 3.2f * S;
        l2.showFixture = true;
        l2.castShadows = true;
        res.lights.push_back(l2);

        res.cameraPos = {1.45f * S, 0.44f * S, 1.98f * S};
        res.cameraTarget = {0.08f * S, 0.34f * S, 0.24f * S};
    } else if (preset == HousePresetId::LShape) {
        res.name = "L-Shape House";
        Vec3 cream = srgbByteColor(232, 227, 217);
        Vec3 terra = srgbByteColor(194, 107, 79);
        Vec3 blueGray = srgbByteColor(108, 132, 150);
        Vec3 sage = srgbByteColor(126, 148, 130);
        Vec3 oak = srgbByteColor(164, 124, 84);
        Vec3 slate = srgbByteColor(62, 66, 73);

        std::vector<Pt2> pts = {
            {-1.15f * S, -0.82f * S},
            {+1.15f * S, -0.82f * S},
            {+1.15f * S, +0.08f * S},
            {+0.15f * S, +0.08f * S},
            {+0.15f * S, +1.05f * S},
            {-1.15f * S, +1.05f * S},
        };

        append(buildWallSegmentMeshes(pts[0][0], pts[0][1], pts[1][0], pts[1][1], makeOpts(cream, WallOpeningType::Window), "house-l1", "North Window Wall"));
        append(buildWallSegmentMeshes(pts[1][0], pts[1][1], pts[2][0], pts[2][1], makeOpts(terra, WallOpeningType::Window), "house-l2", "East Wing Wall"));
        append(buildWallSegmentMeshes(pts[2][0], pts[2][1], pts[3][0], pts[3][1], makeOpts(cream, WallOpeningType::Door), "house-l3", "Patio Door Wall"));
        append(buildWallSegmentMeshes(pts[3][0], pts[3][1], pts[4][0], pts[4][1], makeOpts(blueGray, WallOpeningType::Window), "house-l4", "Courtyard Window"));
        append(buildWallSegmentMeshes(pts[4][0], pts[4][1], pts[5][0], pts[5][1], makeOpts(cream, WallOpeningType::Door), "house-l5", "South Entry Wall"));
        append(buildWallSegmentMeshes(pts[5][0], pts[5][1], pts[0][0], pts[0][1], makeOpts(sage, WallOpeningType::Solid), "house-l6", "West Garden Wall"));
        append(buildWallSegmentMeshes(0.15f * S, -0.82f * S, 0.15f * S, 0.08f * S, makeOpts(cream, WallOpeningType::Door), "house-l-part", "Interior Archway"));
        append(buildCornerPosts(pts, 0.0f, H, T, trim, "house-corner-l"));

        res.meshes.push_back(buildPolygonPrismMesh("house-floor", "House Hardwood Floor", pts, 0.0f, floorTop, oak, 0.46f, 0.0f, T * 0.46f));
        res.meshes.push_back(buildPolygonPrismMesh("house-ceiling", "House Plaster Ceiling", pts, H - 0.016f * S, H, ceilingPlaster, 0.86f, 0.0f, T * 0.46f));
        res.meshes.push_back(buildPolygonPrismMesh("house-roof", "House Slate Roof", pts, H + 0.001f * S, H + 0.052f * S, slate, 0.75f, 0.0f, T * 1.8f));
        res.meshes.push_back(makeWallPart("house-rug", "Lounge Area Rug", {-0.52f * S, floorTop + 0.002f * S, 0.48f * S}, {0.78f * S, 0.004f * S, 0.62f * S}, 0.0f, srgbByteColor(210, 201, 184), 0.90f));
        res.meshes.push_back(buildGroundedTableMesh("house-table", "Lounge Coffee Table", -0.52f * S, 0.48f * S, floorTop + 0.004f * S, 0.44f * S, 0.15f * S, 0.28f * S, 0.0f, srgbByteColor(217, 204, 185)));

        SceneLight l1{};
        l1.id = "house-l-light1";
        l1.name = "East Study Lamp";
        l1.type = LightType::Point;
        l1.pos = {0.68f * S, H - 0.11f * S, -0.36f * S};
        l1.color = hexColorLinearApprox(1.0f, 208.0f / 255.0f, 144.0f / 255.0f);
        l1.intensity = 7.5f;
        l1.range = 3.0f * S;
        l1.tubeRadius = 0.03f * S;
        l1.showFixture = true;
        l1.castShadows = true;
        res.lights.push_back(l1);

        SceneLight l2{};
        l2.id = "house-l-light2";
        l2.name = "Living Softbox";
        l2.type = LightType::Rect;
        l2.pos = {-0.52f * S, H - 0.05f * S, 0.42f * S};
        l2.yaw = 0.0f;
        l2.pitch = -1.55f;
        l2.color = hexColorLinearApprox(1.0f, 228.0f / 255.0f, 190.0f / 255.0f);
        l2.intensity = 8.0f;
        l2.range = 3.4f * S;
        l2.width = 0.44f * S;
        l2.height = 0.30f * S;
        l2.showFixture = true;
        l2.castShadows = true;
        res.lights.push_back(l2);

        res.cameraPos = {1.55f * S, 0.52f * S, 1.85f * S};
        res.cameraTarget = {-0.15f * S, 0.36f * S, 0.15f * S};
    } else {
        res.name = "U-Villa Courtyard";
        Vec3 cream = srgbByteColor(235, 227, 213);
        Vec3 terra = srgbByteColor(200, 115, 85);
        Vec3 sage = srgbByteColor(143, 165, 154);
        Vec3 ochre = srgbByteColor(213, 168, 107);
        Vec3 oak = srgbByteColor(166, 125, 84);
        Vec3 stone = srgbByteColor(191, 184, 172);
        Vec3 slate = srgbByteColor(68, 72, 80);

        std::vector<Pt2> pts = {
            {-1.30f * S, -0.95f * S},
            {+1.30f * S, -0.95f * S},
            {+1.30f * S, +0.95f * S},
            {+0.52f * S, +0.95f * S},
            {+0.52f * S, +0.02f * S},
            {-0.52f * S, +0.02f * S},
            {-0.52f * S, +0.95f * S},
            {-1.30f * S, +0.95f * S},
        };
        WallOpeningType openings[8] = {
            WallOpeningType::Window, WallOpeningType::Solid, WallOpeningType::Solid, WallOpeningType::Door,
            WallOpeningType::Window, WallOpeningType::Door, WallOpeningType::Solid, WallOpeningType::Solid,
        };
        Vec3 colors[8] = {cream, terra, cream, cream, sage, cream, cream, ochre};
        for (int i = 0; i < 8; i++) {
            int j = (i + 1) % 8;
            append(buildWallSegmentMeshes(
                pts[i][0], pts[i][1], pts[j][0], pts[j][1],
                makeOpts(colors[i], openings[i]),
                "house-u" + std::to_string(i + 1),
                "Villa Wall " + std::to_string(i + 1)
            ));
        }
        append(buildCornerPosts(pts, 0.0f, H, T, trim, "house-corner-u"));
        res.meshes.push_back(buildPolygonPrismMesh("house-floor", "Villa Oak Floor", pts, 0.0f, floorTop, oak, 0.48f, 0.0f, T * 0.46f));
        res.meshes.push_back(buildPolygonPrismMesh("house-ceiling", "Villa Plaster Ceiling", pts, H - 0.016f * S, H, ceilingPlaster, 0.86f, 0.0f, T * 0.46f));
        res.meshes.push_back(buildPolygonPrismMesh("house-roof", "Villa Slate Roof", pts, H + 0.001f * S, H + 0.052f * S, slate, 0.72f, 0.0f, T * 1.75f));
        res.meshes.push_back(makeWallPart("house-patio", "Courtyard Stone Patio", {0.0f, 0.006f * S, 0.52f * S}, {0.96f * S, 0.012f * S, 0.90f * S}, 0.0f, stone, 0.85f));
        res.meshes.push_back(buildGroundedTableMesh("house-table", "Courtyard Table", 0.0f, 0.48f * S, 0.012f * S, 0.42f * S, 0.145f * S, 0.28f * S, 0.0f, srgbByteColor(216, 202, 184)));

        SceneLight l1{};
        l1.id = "house-u-light1";
        l1.name = "Gallery Ceiling Light";
        l1.type = LightType::Point;
        l1.pos = {0.0f, H - 0.11f * S, -0.46f * S};
        l1.color = hexColorLinearApprox(1.0f, 210.0f / 255.0f, 150.0f / 255.0f);
        l1.intensity = 8.0f;
        l1.range = 3.4f * S;
        l1.tubeRadius = 0.03f * S;
        l1.showFixture = true;
        l1.castShadows = true;
        res.lights.push_back(l1);

        SceneLight l2{};
        l2.id = "house-u-light2";
        l2.name = "East Wing Lamp";
        l2.type = LightType::Point;
        l2.pos = {0.90f * S, H - 0.11f * S, 0.48f * S};
        l2.color = hexColorLinearApprox(1.0f, 207.0f / 255.0f, 142.0f / 255.0f);
        l2.intensity = 6.5f;
        l2.range = 2.8f * S;
        l2.tubeRadius = 0.028f * S;
        l2.showFixture = true;
        l2.castShadows = true;
        res.lights.push_back(l2);

        res.cameraPos = {0.0f, 0.62f * S, 2.25f * S};
        res.cameraTarget = {0.0f, 0.35f * S, 0.10f * S};
    }

    res.radianceVolume = computeHouseRadianceBounds(res.meshes, S);
    return res;
}

} // namespace dx12
