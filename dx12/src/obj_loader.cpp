#include "obj_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace dx12 {

namespace {

int resolveObjIndex(int raw, int count) {
    if (raw > 0) return raw - 1;
    if (raw < 0) return count + raw;
    return -1;
}

ParsedMeshData finalizeNormalizedMesh(
    const std::string& name,
    std::vector<float> positions,
    std::vector<float> normals,
    std::vector<float> uvs,
    std::vector<uint32_t> indices
) {
    // Normalize centered around bounding box center, bottom at y = -minHalf?
    // Match objParser.ts: scale so max half-extent = 0.5 (unit diameter ~1.0) centered at origin.
    size_t vCount = positions.size() / 3;
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    for (size_t i = 0; i < vCount; i++) {
        Vec3 p{positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]};
        bmin = min3(bmin, p);
        bmax = max3(bmax, p);
    }
    Vec3 center = (bmin + bmax) * 0.5f;
    Vec3 span = bmax - bmin;
    float maxSpan = std::max({span.x, span.y, span.z, 1e-6f});
    float normScale = 1.0f / maxSpan;
    for (size_t i = 0; i < vCount; i++) {
        positions[i * 3 + 0] = (positions[i * 3 + 0] - center.x) * normScale;
        positions[i * 3 + 1] = (positions[i * 3 + 1] - bmin.y) * normScale; // bottom aligned y=0
        positions[i * 3 + 2] = (positions[i * 3 + 2] - center.z) * normScale;
    }

    ParsedMeshData out;
    out.name = name;
    out.bvh = buildMeshBvh(positions, normals, uvs, indices);
    out.positions = std::move(positions);
    out.normals = std::move(normals);
    out.uvs = std::move(uvs);
    out.indices = std::move(indices);
    return out;
}

} // namespace

bool parseObjText(const std::string& name, const std::string& objText, ParsedMeshData& out, std::string& outError) {
    std::vector<Vec3> rawPos;
    std::vector<Vec2> rawUv;
    std::vector<Vec3> rawNorm;

    struct FaceCorner {
        int vi = -1;
        int ti = -1;
        int ni = -1;
    };
    struct RawTri {
        FaceCorner c[3];
    };
    std::vector<RawTri> rawTris;

    std::istringstream iss(objText);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "v") {
            float x = 0, y = 0, z = 0;
            if (ls >> x >> y >> z) rawPos.push_back({x, y, z});
        } else if (tag == "vt") {
            float u = 0, v = 0;
            if (ls >> u >> v) rawUv.push_back({u, v});
        } else if (tag == "vn") {
            float x = 0, y = 0, z = 0;
            if (ls >> x >> y >> z) rawNorm.push_back(normalize3({x, y, z}));
        } else if (tag == "f") {
            std::vector<FaceCorner> poly;
            std::string tok;
            while (ls >> tok) {
                FaceCorner fc;
                size_t s1 = tok.find('/');
                if (s1 == std::string::npos) {
                    fc.vi = resolveObjIndex(std::atoi(tok.c_str()), static_cast<int>(rawPos.size()));
                } else {
                    fc.vi = resolveObjIndex(std::atoi(tok.substr(0, s1).c_str()), static_cast<int>(rawPos.size()));
                    size_t s2 = tok.find('/', s1 + 1);
                    if (s2 == std::string::npos) {
                        if (s1 + 1 < tok.size()) {
                            fc.ti = resolveObjIndex(std::atoi(tok.substr(s1 + 1).c_str()), static_cast<int>(rawUv.size()));
                        }
                    } else {
                        if (s2 > s1 + 1) {
                            fc.ti = resolveObjIndex(std::atoi(tok.substr(s1 + 1, s2 - s1 - 1).c_str()), static_cast<int>(rawUv.size()));
                        }
                        if (s2 + 1 < tok.size()) {
                            fc.ni = resolveObjIndex(std::atoi(tok.substr(s2 + 1).c_str()), static_cast<int>(rawNorm.size()));
                        }
                    }
                }
                if (fc.vi >= 0 && static_cast<size_t>(fc.vi) < rawPos.size()) {
                    poly.push_back(fc);
                }
            }
            for (size_t k = 1; k + 1 < poly.size(); k++) {
                rawTris.push_back({{poly[0], poly[k], poly[k + 1]}});
            }
        }
    }

    if (rawTris.empty()) {
        outError = "OBJ file contains no valid triangles.";
        return false;
    }

    // Compute flat face normals and area-weighted smooth normals per raw position for fallback normals
    std::vector<Vec3> smoothAcc(rawPos.size(), {0.0f, 0.0f, 0.0f});
    std::vector<Vec3> triFaceN(rawTris.size());
    for (size_t t = 0; t < rawTris.size(); t++) {
        Vec3 p0 = rawPos[rawTris[t].c[0].vi];
        Vec3 p1 = rawPos[rawTris[t].c[1].vi];
        Vec3 p2 = rawPos[rawTris[t].c[2].vi];
        Vec3 crossN = cross3(p1 - p0, p2 - p0);
        triFaceN[t] = normalize3(crossN);
        for (int k = 0; k < 3; k++) {
            int vi = rawTris[t].c[k].vi;
            smoothAcc[vi] = smoothAcc[vi] + crossN;
        }
    }

    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<uint32_t> indices;
    positions.reserve(rawTris.size() * 9);
    normals.reserve(rawTris.size() * 9);
    uvs.reserve(rawTris.size() * 6);
    indices.reserve(rawTris.size() * 3);

    for (size_t t = 0; t < rawTris.size(); t++) {
        Vec3 fn = triFaceN[t];
        for (int k = 0; k < 3; k++) {
            const FaceCorner& fc = rawTris[t].c[k];
            Vec3 p = rawPos[fc.vi];
            Vec3 n = fn;
            if (fc.ni >= 0 && static_cast<size_t>(fc.ni) < rawNorm.size()) {
                n = rawNorm[fc.ni];
            } else {
                Vec3 sn = normalize3(smoothAcc[fc.vi]);
                n = (dot3(sn, fn) > 0.55f) ? sn : fn;
            }
            Vec2 uv{0.0f, 0.0f};
            if (fc.ti >= 0 && static_cast<size_t>(fc.ti) < rawUv.size()) {
                uv = rawUv[fc.ti];
            }
            uint32_t idx = static_cast<uint32_t>(positions.size() / 3);
            positions.push_back(p.x); positions.push_back(p.y); positions.push_back(p.z);
            normals.push_back(n.x); normals.push_back(n.y); normals.push_back(n.z);
            uvs.push_back(uv.x); uvs.push_back(uv.y);
            indices.push_back(idx);
        }
    }

    out = finalizeNormalizedMesh(name, std::move(positions), std::move(normals), std::move(uvs), std::move(indices));
    return true;
}

bool loadObjFromFile(const std::string& path, ParsedMeshData& out, std::string& outError) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        outError = "Could not open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    size_t slash = path.find_last_of("\\/");
    std::string baseName = (slash == std::string::npos) ? path : path.substr(slash + 1);
    return parseObjText(baseName, ss.str(), out, outError);
}

ParsedMeshData createProceduralTorusMesh(float majR, float minR, int segU, int segV) {
    std::vector<float> positions, normals, uvs;
    std::vector<uint32_t> indices;
    for (int iu = 0; iu <= segU; iu++) {
        float u = static_cast<float>(iu) / segU;
        float phi = u * 2.0f * kPi;
        float cp = std::cos(phi), sp = std::sin(phi);
        for (int iv = 0; iv <= segV; iv++) {
            float v = static_cast<float>(iv) / segV;
            float theta = v * 2.0f * kPi;
            float ct = std::cos(theta), st = std::sin(theta);
            float r = majR + minR * ct;
            positions.push_back(r * cp);
            positions.push_back(minR * st);
            positions.push_back(r * sp);
            normals.push_back(ct * cp);
            normals.push_back(st);
            normals.push_back(ct * sp);
            uvs.push_back(u);
            uvs.push_back(v);
        }
    }
    int stride = segV + 1;
    for (int iu = 0; iu < segU; iu++) {
        for (int iv = 0; iv < segV; iv++) {
            uint32_t a = iu * stride + iv;
            uint32_t b = (iu + 1) * stride + iv;
            uint32_t c = (iu + 1) * stride + (iv + 1);
            uint32_t d = iu * stride + (iv + 1);
            indices.push_back(a); indices.push_back(b); indices.push_back(c);
            indices.push_back(a); indices.push_back(c); indices.push_back(d);
        }
    }
    return finalizeNormalizedMesh("Torus.obj", std::move(positions), std::move(normals), std::move(uvs), std::move(indices));
}

ParsedMeshData createProceduralTeapotDiamondMesh() {
    // Low-poly twisted sculpture column for crisp GI showcase
    std::vector<float> positions, normals, uvs;
    std::vector<uint32_t> indices;
    const int rings = 14;
    const int sides = 10;
    for (int r = 0; r <= rings; r++) {
        float v = static_cast<float>(r) / rings;
        float y = v;
        float radius = 0.25f + 0.12f * std::sin(v * kPi * 2.0f);
        float twist = v * 1.2f;
        for (int s = 0; s <= sides; s++) {
            float u = static_cast<float>(s) / sides;
            float a = u * 2.0f * kPi + twist;
            Vec3 n = normalize3({std::cos(a), 0.1f, std::sin(a)});
            positions.push_back(std::cos(a) * radius);
            positions.push_back(y);
            positions.push_back(std::sin(a) * radius);
            normals.push_back(n.x);
            normals.push_back(n.y);
            normals.push_back(n.z);
            uvs.push_back(u);
            uvs.push_back(v);
        }
    }
    int stride = sides + 1;
    for (int r = 0; r < rings; r++) {
        for (int s = 0; s < sides; s++) {
            uint32_t a = r * stride + s;
            uint32_t b = (r + 1) * stride + s;
            uint32_t c = (r + 1) * stride + (s + 1);
            uint32_t d = r * stride + (s + 1);
            indices.push_back(a); indices.push_back(b); indices.push_back(c);
            indices.push_back(a); indices.push_back(c); indices.push_back(d);
        }
    }
    return finalizeNormalizedMesh("Sculpture", std::move(positions), std::move(normals), std::move(uvs), std::move(indices));
}

} // namespace dx12
