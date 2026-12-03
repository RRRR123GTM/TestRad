#include "gltf_loader.h"

#include "json_min.h"
#include "pbr_textures.h"
#include "wic_io.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace dx12 {

namespace {

bool readBinaryFile(const std::filesystem::path& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0) ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return ifs.good() || ifs.eof();
}

std::vector<uint8_t> decodeBase64(const std::string& b64) {
    static const int8_t kLut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : b64) {
        if (c == '=') break;
        int8_t d = kLut[c];
        if (d == -1) continue;
        val = (val << 6) + static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

bool decodeDataUri(const std::string& uri, std::vector<uint8_t>& outBytes) {
    if (uri.rfind("data:", 0) != 0) return false;
    size_t comma = uri.find(',');
    if (comma == std::string::npos) return false;
    std::string header = uri.substr(0, comma);
    std::string payload = uri.substr(comma + 1);
    if (header.find(";base64") != std::string::npos) {
        outBytes = decodeBase64(payload);
        return true;
    }
    return false;
}

uint32_t readU32LE(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

int componentSizeBytes(int compType) {
    switch (compType) {
        case 5120: case 5121: return 1; // BYTE / UBYTE
        case 5122: case 5123: return 2; // SHORT / USHORT
        case 5125: case 5126: return 4; // UINT / FLOAT
        default: return 4;
    }
}

int numComponentsForType(const std::string& typeStr) {
    if (typeStr == "SCALAR") return 1;
    if (typeStr == "VEC2") return 2;
    if (typeStr == "VEC3") return 3;
    if (typeStr == "VEC4" || typeStr == "MAT2") return 4;
    if (typeStr == "MAT3") return 9;
    if (typeStr == "MAT4") return 16;
    return 1;
}

float readComponentFloat(const uint8_t* p, int compType, bool normalized) {
    switch (compType) {
        case 5126: { // FLOAT
            float v = 0.0f;
            std::memcpy(&v, p, 4);
            return v;
        }
        case 5120: { // BYTE
            int8_t v = static_cast<int8_t>(p[0]);
            return normalized ? std::max(static_cast<float>(v) / 127.0f, -1.0f) : static_cast<float>(v);
        }
        case 5121: { // UBYTE
            uint8_t v = p[0];
            return normalized ? (static_cast<float>(v) / 255.0f) : static_cast<float>(v);
        }
        case 5122: { // SHORT
            int16_t v = 0;
            std::memcpy(&v, p, 2);
            return normalized ? std::max(static_cast<float>(v) / 32767.0f, -1.0f) : static_cast<float>(v);
        }
        case 5123: { // USHORT
            uint16_t v = 0;
            std::memcpy(&v, p, 2);
            return normalized ? (static_cast<float>(v) / 65535.0f) : static_cast<float>(v);
        }
        case 5125: { // UINT
            uint32_t v = 0;
            std::memcpy(&v, p, 4);
            return static_cast<float>(v);
        }
        default: return 0.0f;
    }
}

uint32_t readComponentUint(const uint8_t* p, int compType) {
    switch (compType) {
        case 5121: return p[0];
        case 5123: { uint16_t v = 0; std::memcpy(&v, p, 2); return v; }
        case 5125: { uint32_t v = 0; std::memcpy(&v, p, 4); return v; }
        case 5126: { float v = 0.0f; std::memcpy(&v, p, 4); return static_cast<uint32_t>(v); }
        default: return p[0];
    }
}

struct GltfContext {
    JsonValue root;
    std::vector<std::vector<uint8_t>> buffers;
    std::filesystem::path baseDir;
    std::unordered_map<int, int32_t> textureCache; // gltf texture idx -> local decodedTextures idx
    ParsedGltfResult result;

    std::vector<float> readAccessorFloat(int accessorIdx) const {
        const JsonValue& accessors = root["accessors"];
        if (!accessors.isArray() || accessorIdx < 0 || static_cast<size_t>(accessorIdx) >= accessors.size()) {
            return {};
        }
        const JsonValue& acc = accessors[static_cast<size_t>(accessorIdx)];
        int count = acc["count"].asInt(0);
        int compType = acc["componentType"].asInt(5126);
        int nComp = numComponentsForType(acc["type"].asString());
        bool normalized = acc["normalized"].asBool(false);
        size_t totalElems = static_cast<size_t>(std::max(0, count)) * static_cast<size_t>(nComp);
        std::vector<float> out(totalElems, 0.0f);

        int compSize = componentSizeBytes(compType);
        if (acc.hasKey("bufferView") && !acc["bufferView"].isNull()) {
            int bvIdx = acc["bufferView"].asInt(-1);
            const JsonValue& bvs = root["bufferViews"];
            if (bvIdx >= 0 && static_cast<size_t>(bvIdx) < bvs.size()) {
                const JsonValue& bv = bvs[static_cast<size_t>(bvIdx)];
                int bufIdx = bv["buffer"].asInt(0);
                if (bufIdx >= 0 && static_cast<size_t>(bufIdx) < buffers.size()) {
                    const auto& buf = buffers[static_cast<size_t>(bufIdx)];
                    size_t offset = static_cast<size_t>(bv["byteOffset"].asInt(0) + acc["byteOffset"].asInt(0));
                    size_t stride = bv.hasKey("byteStride")
                        ? static_cast<size_t>(bv["byteStride"].asInt(compSize * nComp))
                        : static_cast<size_t>(compSize * nComp);
                    for (int i = 0; i < count; i++) {
                        size_t elemOff = offset + static_cast<size_t>(i) * stride;
                        for (int c = 0; c < nComp; c++) {
                            size_t bytePos = elemOff + static_cast<size_t>(c) * compSize;
                            if (bytePos + compSize <= buf.size()) {
                                out[static_cast<size_t>(i) * nComp + c] = readComponentFloat(buf.data() + bytePos, compType, normalized);
                            }
                        }
                    }
                }
            }
        }

        // Sparse accessor override
        const JsonValue& sparse = acc["sparse"];
        if (sparse.isObject() && sparse.hasKey("count")) {
            int sCount = sparse["count"].asInt(0);
            const JsonValue& si = sparse["indices"];
            const JsonValue& sv = sparse["values"];
            const JsonValue& bvs = root["bufferViews"];
            int siBvIdx = si["bufferView"].asInt(-1);
            int svBvIdx = sv["bufferView"].asInt(-1);
            if (sCount > 0 && siBvIdx >= 0 && svBvIdx >= 0 &&
                static_cast<size_t>(siBvIdx) < bvs.size() && static_cast<size_t>(svBvIdx) < bvs.size()) {
                const JsonValue& idxBv = bvs[static_cast<size_t>(siBvIdx)];
                const JsonValue& valBv = bvs[static_cast<size_t>(svBvIdx)];
                int idxBufId = idxBv["buffer"].asInt(0);
                int valBufId = valBv["buffer"].asInt(0);
                if (idxBufId >= 0 && static_cast<size_t>(idxBufId) < buffers.size() &&
                    valBufId >= 0 && static_cast<size_t>(valBufId) < buffers.size()) {
                    const auto& idxBuf = buffers[static_cast<size_t>(idxBufId)];
                    const auto& valBuf = buffers[static_cast<size_t>(valBufId)];
                    size_t idxOff = static_cast<size_t>(idxBv["byteOffset"].asInt(0) + si["byteOffset"].asInt(0));
                    size_t valOff = static_cast<size_t>(valBv["byteOffset"].asInt(0) + sv["byteOffset"].asInt(0));
                    int idxCompType = si["componentType"].asInt(5123);
                    int idxSize = componentSizeBytes(idxCompType);
                    for (int k = 0; k < sCount; k++) {
                        size_t ip = idxOff + static_cast<size_t>(k) * idxSize;
                        if (ip + idxSize > idxBuf.size()) continue;
                        uint32_t targetIdx = readComponentUint(idxBuf.data() + ip, idxCompType);
                        if (static_cast<int>(targetIdx) >= count) continue;
                        for (int c = 0; c < nComp; c++) {
                            size_t vp = valOff + (static_cast<size_t>(k) * nComp + c) * compSize;
                            if (vp + compSize <= valBuf.size()) {
                                out[static_cast<size_t>(targetIdx) * nComp + c] = readComponentFloat(valBuf.data() + vp, compType, normalized);
                            }
                        }
                    }
                }
            }
        }
        return out;
    }

    std::vector<uint32_t> readAccessorUint(int accessorIdx) const {
        const JsonValue& accessors = root["accessors"];
        if (!accessors.isArray() || accessorIdx < 0 || static_cast<size_t>(accessorIdx) >= accessors.size()) {
            return {};
        }
        const JsonValue& acc = accessors[static_cast<size_t>(accessorIdx)];
        int count = acc["count"].asInt(0);
        int compType = acc["componentType"].asInt(5123);
        int nComp = numComponentsForType(acc["type"].asString());
        int compSize = componentSizeBytes(compType);
        std::vector<uint32_t> out(static_cast<size_t>(std::max(0, count)) * nComp, 0u);

        if (acc.hasKey("bufferView") && !acc["bufferView"].isNull()) {
            int bvIdx = acc["bufferView"].asInt(-1);
            const JsonValue& bvs = root["bufferViews"];
            if (bvIdx >= 0 && static_cast<size_t>(bvIdx) < bvs.size()) {
                const JsonValue& bv = bvs[static_cast<size_t>(bvIdx)];
                int bufIdx = bv["buffer"].asInt(0);
                if (bufIdx >= 0 && static_cast<size_t>(bufIdx) < buffers.size()) {
                    const auto& buf = buffers[static_cast<size_t>(bufIdx)];
                    size_t offset = static_cast<size_t>(bv["byteOffset"].asInt(0) + acc["byteOffset"].asInt(0));
                    size_t stride = bv.hasKey("byteStride")
                        ? static_cast<size_t>(bv["byteStride"].asInt(compSize * nComp))
                        : static_cast<size_t>(compSize * nComp);
                    for (int i = 0; i < count; i++) {
                        size_t elemOff = offset + static_cast<size_t>(i) * stride;
                        for (int c = 0; c < nComp; c++) {
                            size_t bytePos = elemOff + static_cast<size_t>(c) * compSize;
                            if (bytePos + compSize <= buf.size()) {
                                out[static_cast<size_t>(i) * nComp + c] = readComponentUint(buf.data() + bytePos, compType);
                            }
                        }
                    }
                }
            }
        }
        return out;
    }

    int32_t loadTextureSlot(int texIdx) {
        if (texIdx < 0) return -1;
        auto cached = textureCache.find(texIdx);
        if (cached != textureCache.end()) return cached->second;

        const JsonValue& textures = root["textures"];
        const JsonValue& images = root["images"];
        if (!textures.isArray() || static_cast<size_t>(texIdx) >= textures.size() || !images.isArray()) {
            textureCache[texIdx] = -1;
            return -1;
        }
        int sourceIdx = textures[static_cast<size_t>(texIdx)]["source"].asInt(-1);
        if (sourceIdx < 0 || static_cast<size_t>(sourceIdx) >= images.size()) {
            textureCache[texIdx] = -1;
            return -1;
        }

        const JsonValue& img = images[static_cast<size_t>(sourceIdx)];
        std::vector<uint8_t> encoded;
        if (img.hasKey("bufferView") && !img["bufferView"].isNull()) {
            int bvIdx = img["bufferView"].asInt(-1);
            const JsonValue& bvs = root["bufferViews"];
            if (bvIdx >= 0 && static_cast<size_t>(bvIdx) < bvs.size()) {
                const JsonValue& bv = bvs[static_cast<size_t>(bvIdx)];
                int bufIdx = bv["buffer"].asInt(0);
                size_t byteOffset = static_cast<size_t>(bv["byteOffset"].asInt(0));
                size_t byteLen = static_cast<size_t>(bv["byteLength"].asInt(0));
                if (bufIdx >= 0 && static_cast<size_t>(bufIdx) < buffers.size() &&
                    byteOffset + byteLen <= buffers[static_cast<size_t>(bufIdx)].size()) {
                    const auto& buf = buffers[static_cast<size_t>(bufIdx)];
                    encoded.assign(buf.begin() + byteOffset, buf.begin() + byteOffset + byteLen);
                }
            }
        } else if (img.hasKey("uri") && img["uri"].isString()) {
            const std::string& uri = img["uri"].asString();
            if (!decodeDataUri(uri, encoded)) {
                readBinaryFile(baseDir / uri, encoded);
            }
        }

        if (encoded.empty()) {
            textureCache[texIdx] = -1;
            return -1;
        }

        std::vector<uint8_t> rgba;
        if (!decodeImageToRgba(encoded.data(), encoded.size(), kPbrTexSize, rgba)) {
            textureCache[texIdx] = -1;
            return -1;
        }

        int32_t localId = static_cast<int32_t>(result.decodedTextures.size());
        result.decodedTextures.push_back(std::move(rgba));
        textureCache[texIdx] = localId;
        return localId;
    }
};

struct ExtractedMaterial {
    Vec3 color{0.82f, 0.80f, 0.78f};
    float metallic = 0.0f;
    float roughness = 0.4f;
    float clearcoat = 0.0f;
    bool isEmissive = false;
    float emissivePower = 3.0f;
    int32_t albedoLocalTex = -1;
    int32_t mrLocalTex = -1;
    int32_t normalLocalTex = -1;
    int32_t emissiveLocalTex = -1;
};

ExtractedMaterial extractMaterial(GltfContext& ctx, int matIdx) {
    ExtractedMaterial em;
    const JsonValue& materials = ctx.root["materials"];
    if (!materials.isArray() || matIdx < 0 || static_cast<size_t>(matIdx) >= materials.size()) {
        return em;
    }
    const JsonValue& m = materials[static_cast<size_t>(matIdx)];
    const JsonValue& pbr = m["pbrMetallicRoughness"];
    if (pbr.isObject()) {
        const JsonValue& bcf = pbr["baseColorFactor"];
        if (bcf.isArray() && bcf.size() >= 3) {
            em.color = {bcf[0].asFloat(1.0f), bcf[1].asFloat(1.0f), bcf[2].asFloat(1.0f)};
        }
        if (pbr.hasKey("metallicFactor")) em.metallic = pbr["metallicFactor"].asFloat(1.0f);
        if (pbr.hasKey("roughnessFactor")) em.roughness = pbr["roughnessFactor"].asFloat(1.0f);
        if (pbr["baseColorTexture"].isObject() && pbr["baseColorTexture"].hasKey("index")) {
            em.albedoLocalTex = ctx.loadTextureSlot(pbr["baseColorTexture"]["index"].asInt(-1));
        }
        if (pbr["metallicRoughnessTexture"].isObject() && pbr["metallicRoughnessTexture"].hasKey("index")) {
            em.mrLocalTex = ctx.loadTextureSlot(pbr["metallicRoughnessTexture"]["index"].asInt(-1));
        }
    }
    if (m["normalTexture"].isObject() && m["normalTexture"].hasKey("index")) {
        em.normalLocalTex = ctx.loadTextureSlot(m["normalTexture"]["index"].asInt(-1));
    }
    if (m["emissiveTexture"].isObject() && m["emissiveTexture"].hasKey("index")) {
        em.emissiveLocalTex = ctx.loadTextureSlot(m["emissiveTexture"]["index"].asInt(-1));
    }
    const JsonValue& ef = m["emissiveFactor"];
    if (ef.isArray() && ef.size() >= 3) {
        float er = ef[0].asFloat(0.0f), eg = ef[1].asFloat(0.0f), eb = ef[2].asFloat(0.0f);
        float maxE = std::max({er, eg, eb});
        if (maxE > 0.01f) {
            em.isEmissive = true;
            em.emissivePower = std::max(1.5f, maxE * 4.0f);
            em.color = {er / std::max(1e-4f, maxE), eg / std::max(1e-4f, maxE), eb / std::max(1e-4f, maxE)};
        }
    }
    const JsonValue& ext = m["extensions"];
    if (ext.isObject() && ext["KHR_materials_clearcoat"].isObject()) {
        em.clearcoat = ext["KHR_materials_clearcoat"]["clearcoatFactor"].asFloat(0.0f);
    }
    return em;
}

void generateFlatNormals(const std::vector<float>& positions, const std::vector<uint32_t>& indices, std::vector<float>& outNormals) {
    outNormals.assign(positions.size(), 0.0f);
    const size_t triCount = indices.size() / 3;
    for (size_t t = 0; t < triCount; t++) {
        uint32_t i0 = indices[t * 3 + 0];
        uint32_t i1 = indices[t * 3 + 1];
        uint32_t i2 = indices[t * 3 + 2];
        Vec3 p0{positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2]};
        Vec3 p1{positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2]};
        Vec3 p2{positions[i2 * 3], positions[i2 * 3 + 1], positions[i2 * 3 + 2]};
        Vec3 fn = cross3(p1 - p0, p2 - p0);
        for (uint32_t idx : {i0, i1, i2}) {
            outNormals[idx * 3 + 0] += fn.x;
            outNormals[idx * 3 + 1] += fn.y;
            outNormals[idx * 3 + 2] += fn.z;
        }
    }
    const size_t vCount = positions.size() / 3;
    for (size_t v = 0; v < vCount; v++) {
        Vec3 n = normalize3({outNormals[v * 3], outNormals[v * 3 + 1], outNormals[v * 3 + 2]});
        outNormals[v * 3 + 0] = n.x;
        outNormals[v * 3 + 1] = n.y;
        outNormals[v * 3 + 2] = n.z;
    }
}

void transformPointMat4(const Mat4& m, float x, float y, float z, float& ox, float& oy, float& oz) {
    ox = m.m[0] * x + m.m[4] * y + m.m[8]  * z + m.m[12];
    oy = m.m[1] * x + m.m[5] * y + m.m[9]  * z + m.m[13];
    oz = m.m[2] * x + m.m[6] * y + m.m[10] * z + m.m[14];
}

void transformNormalMat4(const Mat4& m, float x, float y, float z, float& ox, float& oy, float& oz) {
    float nx = m.m[0] * x + m.m[4] * y + m.m[8]  * z;
    float ny = m.m[1] * x + m.m[5] * y + m.m[9]  * z;
    float nz = m.m[2] * x + m.m[6] * y + m.m[10] * z;
    Vec3 n = normalize3({nx, ny, nz});
    ox = n.x; oy = n.y; oz = n.z;
}

std::vector<SkinClip> parseAllAnimations(const JsonValue& root, const GltfContext& ctx) {
    std::vector<SkinClip> clips;
    const JsonValue& anims = root["animations"];
    if (!anims.isArray()) return clips;

    for (size_t aIdx = 0; aIdx < anims.size(); aIdx++) {
        const JsonValue& anim = anims[aIdx];
        SkinClip clip;
        clip.name = anim["name"].isString() && !anim["name"].asString().empty()
            ? anim["name"].asString()
            : ("Animation " + std::to_string(aIdx + 1));
        float maxDuration = 0.01f;

        const JsonValue& samplers = anim["samplers"];
        if (samplers.isArray()) {
            for (size_t sIdx = 0; sIdx < samplers.size(); sIdx++) {
                const JsonValue& smp = samplers[sIdx];
                SkinSampler ss;
                ss.times = ctx.readAccessorFloat(smp["input"].asInt(-1));
                ss.values = ctx.readAccessorFloat(smp["output"].asInt(-1));
                std::string interp = smp["interpolation"].asString();
                if (interp == "STEP") ss.interpolation = SkinInterpolation::Step;
                else if (interp == "CUBICSPLINE") ss.interpolation = SkinInterpolation::Cubicspline;
                else ss.interpolation = SkinInterpolation::Linear;
                if (!ss.times.empty()) {
                    maxDuration = std::max(maxDuration, ss.times.back());
                }
                clip.samplers.push_back(std::move(ss));
            }
        }

        const JsonValue& channels = anim["channels"];
        if (channels.isArray()) {
            for (size_t cIdx = 0; cIdx < channels.size(); cIdx++) {
                const JsonValue& ch = channels[cIdx];
                const JsonValue& tgt = ch["target"];
                if (!tgt.isObject() || !tgt.hasKey("node")) continue;
                int targetNode = tgt["node"].asInt(-1);
                if (targetNode < 0) continue;
                std::string pathStr = tgt["path"].asString();
                SkinTargetPath path = SkinTargetPath::Translation;
                if (pathStr == "rotation") path = SkinTargetPath::Rotation;
                else if (pathStr == "scale") path = SkinTargetPath::Scale;
                else if (pathStr != "translation") continue;

                uint32_t smpIdx = ch["sampler"].asUInt(0);
                clip.channels.push_back({static_cast<uint32_t>(targetNode), path, smpIdx});
            }
        }
        clip.duration = maxDuration;
        if (!clip.channels.empty()) {
            clips.push_back(std::move(clip));
        }
    }
    return clips;
}

} // namespace

bool loadGltfOrGlbFromFile(
    const std::string& filePath,
    ParsedGltfResult& outResult,
    std::string& outError
) {
    outResult = {};
    std::filesystem::path fpath(filePath);
    std::vector<uint8_t> raw;
    if (!readBinaryFile(fpath, raw)) {
        outError = "Could not open glTF/GLB file: " + filePath;
        return false;
    }

    GltfContext ctx;
    ctx.baseDir = fpath.parent_path();

    std::vector<uint8_t> glbBin;
    bool isGlb = (raw.size() >= 12 && readU32LE(raw.data()) == 0x46546C67u);
    if (isGlb) {
        uint32_t version = readU32LE(raw.data() + 4);
        if (version != 2u) {
            outError = "Unsupported GLB version (only glTF 2.0 is supported).";
            return false;
        }
        size_t offset = 12;
        std::string jsonText;
        while (offset + 8 <= raw.size()) {
            uint32_t chunkLen = readU32LE(raw.data() + offset);
            uint32_t chunkType = readU32LE(raw.data() + offset + 4);
            offset += 8;
            if (offset + chunkLen > raw.size()) break;
            if (chunkType == 0x4E4F534Au) { // JSON
                jsonText.assign(reinterpret_cast<const char*>(raw.data() + offset), chunkLen);
            } else if (chunkType == 0x004E4942u) { // BIN
                glbBin.assign(raw.data() + offset, raw.data() + offset + chunkLen);
            }
            offset += chunkLen;
        }
        if (jsonText.empty()) {
            outError = "GLB missing JSON chunk.";
            return false;
        }
        if (!parseJson(jsonText, ctx.root, outError)) return false;
    } else {
        std::string jsonText(reinterpret_cast<const char*>(raw.data()), raw.size());
        if (!parseJson(jsonText, ctx.root, outError)) return false;
    }

    // Load buffers
    const JsonValue& jsonBufs = ctx.root["buffers"];
    if (jsonBufs.isArray()) {
        for (size_t i = 0; i < jsonBufs.size(); i++) {
            const JsonValue& jb = jsonBufs[i];
            if (i == 0 && !jb.hasKey("uri") && !glbBin.empty()) {
                ctx.buffers.push_back(std::move(glbBin));
            } else if (jb.hasKey("uri") && jb["uri"].isString()) {
                std::vector<uint8_t> bytes;
                const std::string& uri = jb["uri"].asString();
                if (!decodeDataUri(uri, bytes)) {
                    readBinaryFile(ctx.baseDir / uri, bytes);
                }
                ctx.buffers.push_back(std::move(bytes));
            } else {
                ctx.buffers.emplace_back();
            }
        }
    } else if (!glbBin.empty()) {
        ctx.buffers.push_back(std::move(glbBin));
    }

    const JsonValue& nodesJson = ctx.root["nodes"];
    const size_t nodeCount = nodesJson.isArray() ? nodesJson.size() : 0;
    std::vector<SkinNode> skinNodes(nodeCount);
    std::vector<Mat4> localMatrices(nodeCount, Mat4::identity());
    std::vector<Mat4> worldMatrices(nodeCount, Mat4::identity());

    for (size_t i = 0; i < nodeCount; i++) {
        const JsonValue& nd = nodesJson[i];
        SkinNode& sn = skinNodes[i];
        const JsonValue& tArr = nd["translation"];
        if (tArr.isArray() && tArr.size() >= 3) {
            sn.t = {tArr[0].asFloat(0.0f), tArr[1].asFloat(0.0f), tArr[2].asFloat(0.0f)};
        }
        const JsonValue& rArr = nd["rotation"];
        if (rArr.isArray() && rArr.size() >= 4) {
            sn.r = {rArr[0].asFloat(0.0f), rArr[1].asFloat(0.0f), rArr[2].asFloat(0.0f), rArr[3].asFloat(1.0f)};
        }
        const JsonValue& sArr = nd["scale"];
        if (sArr.isArray() && sArr.size() >= 3) {
            sn.s = {sArr[0].asFloat(1.0f), sArr[1].asFloat(1.0f), sArr[2].asFloat(1.0f)};
        }
        const JsonValue& matArr = nd["matrix"];
        if (matArr.isArray() && matArr.size() >= 16) {
            sn.hasFixedMatrix = true;
            for (int k = 0; k < 16; k++) sn.fixedMatrix.m[k] = matArr[static_cast<size_t>(k)].asFloat(k % 5 == 0 ? 1.0f : 0.0f);
            localMatrices[i] = sn.fixedMatrix;
        } else {
            localMatrices[i] = composeTRS(sn.t, sn.r, sn.s);
        }

        const JsonValue& children = nd["children"];
        if (children.isArray()) {
            for (size_t c = 0; c < children.size(); c++) {
                int childIdx = children[c].asInt(-1);
                if (childIdx >= 0 && static_cast<size_t>(childIdx) < nodeCount) {
                    skinNodes[static_cast<size_t>(childIdx)].parent = static_cast<int32_t>(i);
                }
            }
        }
    }

    auto visitWorld = [&](auto& self, size_t nodeIdx, const Mat4& parentWorld) -> void {
        worldMatrices[nodeIdx] = mulMat4(parentWorld, localMatrices[nodeIdx]);
        const JsonValue& children = nodesJson[nodeIdx]["children"];
        if (children.isArray()) {
            for (size_t c = 0; c < children.size(); c++) {
                int ch = children[c].asInt(-1);
                if (ch >= 0 && static_cast<size_t>(ch) < nodeCount) {
                    self(self, static_cast<size_t>(ch), worldMatrices[nodeIdx]);
                }
            }
        }
    };

    const JsonValue& scenesJson = ctx.root["scenes"];
    int defScene = ctx.root["scene"].asInt(0);
    if (scenesJson.isArray() && defScene >= 0 && static_cast<size_t>(defScene) < scenesJson.size() &&
        scenesJson[static_cast<size_t>(defScene)]["nodes"].isArray()) {
        const JsonValue& roots = scenesJson[static_cast<size_t>(defScene)]["nodes"];
        for (size_t r = 0; r < roots.size(); r++) {
            int rIdx = roots[r].asInt(-1);
            if (rIdx >= 0 && static_cast<size_t>(rIdx) < nodeCount) {
                visitWorld(visitWorld, static_cast<size_t>(rIdx), Mat4::identity());
            }
        }
    } else {
        for (size_t i = 0; i < nodeCount; i++) {
            if (skinNodes[i].parent == -1) visitWorld(visitWorld, i, Mat4::identity());
        }
    }

    std::vector<SkinClip> allClips = parseAllAnimations(ctx.root, ctx);
    std::string baseName = fpath.stem().string();
    const JsonValue& meshesJson = ctx.root["meshes"];
    const JsonValue& skinsJson = ctx.root["skins"];
    if (!meshesJson.isArray() || meshesJson.size() == 0) {
        outError = "No meshes found in glTF/GLB file.";
        return false;
    }

    struct MeshInstance {
        int meshIdx = 0;
        int skinIdx = -1;
        int nodeIdx = -1;
        Mat4 world = Mat4::identity();
        std::string nodeName;
    };
    std::vector<MeshInstance> instances;
    if (nodeCount > 0) {
        for (size_t i = 0; i < nodeCount; i++) {
            if (nodesJson[i].hasKey("mesh")) {
                int mIdx = nodesJson[i]["mesh"].asInt(-1);
                if (mIdx >= 0 && static_cast<size_t>(mIdx) < meshesJson.size()) {
                    int sIdx = nodesJson[i].hasKey("skin") ? nodesJson[i]["skin"].asInt(-1) : -1;
                    instances.push_back({mIdx, sIdx, static_cast<int>(i), worldMatrices[i], nodesJson[i]["name"].asString()});
                }
            }
        }
    } else {
        instances.push_back({0, -1, -1, Mat4::identity(), ""});
    }

    if (instances.empty()) {
        instances.push_back({0, -1, -1, Mat4::identity(), ""});
    }

    for (const auto& inst : instances) {
        const JsonValue& gltfMesh = meshesJson[static_cast<size_t>(inst.meshIdx)];
        const JsonValue& primitives = gltfMesh["primitives"];
        if (!primitives.isArray()) continue;

        bool isSkinned = (inst.skinIdx >= 0 && skinsJson.isArray() && static_cast<size_t>(inst.skinIdx) < skinsJson.size());
        std::vector<uint32_t> jointNodeIndices;
        std::vector<Mat4> ibm;
        if (isSkinned) {
            const JsonValue& skin = skinsJson[static_cast<size_t>(inst.skinIdx)];
            const JsonValue& jArr = skin["joints"];
            if (jArr.isArray()) {
                for (size_t j = 0; j < jArr.size(); j++) {
                    jointNodeIndices.push_back(jArr[j].asUInt(0));
                }
            }
            std::vector<float> ibmFloats = skin.hasKey("inverseBindMatrices")
                ? ctx.readAccessorFloat(skin["inverseBindMatrices"].asInt(-1))
                : std::vector<float>{};
            ibm.resize(jointNodeIndices.size(), Mat4::identity());
            for (size_t j = 0; j < jointNodeIndices.size(); j++) {
                if ((j + 1) * 16 <= ibmFloats.size()) {
                    for (int k = 0; k < 16; k++) ibm[j].m[k] = ibmFloats[j * 16 + k];
                }
            }
            if (jointNodeIndices.empty()) isSkinned = false;
        }

        for (size_t pIdx = 0; pIdx < primitives.size(); pIdx++) {
            const JsonValue& prim = primitives[pIdx];
            int mode = prim["mode"].asInt(4);
            if (mode != 4) continue;
            const JsonValue& attrs = prim["attributes"];
            if (!attrs.hasKey("POSITION")) continue;

            std::vector<float> pos = ctx.readAccessorFloat(attrs["POSITION"].asInt(-1));
            if (pos.size() < 9) continue;
            size_t vCount = pos.size() / 3;

            std::vector<float> norm = attrs.hasKey("NORMAL") ? ctx.readAccessorFloat(attrs["NORMAL"].asInt(-1)) : std::vector<float>{};
            std::vector<float> uv = attrs.hasKey("TEXCOORD_0") ? ctx.readAccessorFloat(attrs["TEXCOORD_0"].asInt(-1)) : std::vector<float>(vCount * 2, 0.0f);
            if (uv.size() < vCount * 2) uv.resize(vCount * 2, 0.0f);

            std::vector<uint32_t> indices;
            if (prim.hasKey("indices")) {
                indices = ctx.readAccessorUint(prim["indices"].asInt(-1));
            } else {
                indices.resize(vCount);
                for (size_t v = 0; v < vCount; v++) indices[v] = static_cast<uint32_t>(v);
            }
            if (indices.size() < 3) continue;

            if (norm.size() < vCount * 3) {
                generateFlatNormals(pos, indices, norm);
            }

            ExtractedMaterial mat = extractMaterial(ctx, prim.hasKey("material") ? prim["material"].asInt(-1) : -1);
            std::string subName = gltfMesh["name"].isString() && !gltfMesh["name"].asString().empty()
                ? gltfMesh["name"].asString()
                : (!inst.nodeName.empty() ? inst.nodeName : baseName);
            if (primitives.size() > 1) {
                subName += " [" + std::to_string(pIdx + 1) + "]";
            }

            if (isSkinned && attrs.hasKey("JOINTS_0") && attrs.hasKey("WEIGHTS_0")) {
                std::vector<uint32_t> j32 = ctx.readAccessorUint(attrs["JOINTS_0"].asInt(-1));
                std::vector<float> wgt = ctx.readAccessorFloat(attrs["WEIGHTS_0"].asInt(-1));
                if (j32.size() >= vCount * 4 && wgt.size() >= vCount * 4) {
                    std::vector<uint16_t> joints16(vCount * 4, 0);
                    for (size_t v = 0; v < vCount; v++) {
                        float sum = wgt[v * 4] + wgt[v * 4 + 1] + wgt[v * 4 + 2] + wgt[v * 4 + 3];
                        for (int k = 0; k < 4; k++) {
                            joints16[v * 4 + k] = static_cast<uint16_t>(j32[v * 4 + k]);
                            wgt[v * 4 + k] = (sum > 1e-6f) ? (wgt[v * 4 + k] / sum) : (k == 0 ? 1.0f : 0.0f);
                        }
                    }

                    auto rig = std::make_shared<SkinnedRigData>();
                    rig->bindPos.resize(vCount);
                    rig->bindNorm.resize(vCount);
                    rig->uvs.resize(vCount);
                    for (size_t v = 0; v < vCount; v++) {
                        rig->bindPos[v] = {pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]};
                        rig->bindNorm[v] = normalize3({norm[v * 3], norm[v * 3 + 1], norm[v * 3 + 2]});
                        rig->uvs[v] = {uv[v * 2], uv[v * 2 + 1]};
                    }
                    rig->indices = indices;
                    rig->jointCount = static_cast<uint32_t>(jointNodeIndices.size());
                    rig->nodes = skinNodes;
                    rig->jointNodeIndices = jointNodeIndices;
                    rig->meshNodeIndex = inst.nodeIdx;
                    rig->inverseBindMatrices = ibm;
                    rig->joints0 = std::move(joints16);
                    rig->weights0 = std::move(wgt);
                    rig->clips = allClips;
                    rig->activeClip = 0;

                    // Compute normalization transform matching bind pose so model fits neatly in [-1, 1]^3
                    std::vector<Mat4> bindSkinMats;
                    evaluateSkinPose(*rig, 0.0f, 0, bindSkinMats, rig->poseJointMeshMatrices);
                    rig->capsules = extractBoneCapsules(*rig);
                    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
                    std::vector<float> initP(vCount * 3), initN(vCount * 3);
                    for (size_t v = 0; v < vCount; v++) {
                        Vec3 bp = rig->bindPos[v];
                        Vec3 bn = rig->bindNorm[v];
                        float px = 0, py = 0, pz = 0, nx = 0, ny = 0, nz = 0;
                        bool hw = false;
                        for (int k = 0; k < 4; k++) {
                            float w = rig->weights0[v * 4 + k];
                            if (w <= 1e-6f) continue;
                            hw = true;
                            uint16_t j = rig->joints0[v * 4 + k];
                            if (j >= bindSkinMats.size()) continue;
                            const auto& m = bindSkinMats[j].m;
                            px += w * (m[0] * bp.x + m[4] * bp.y + m[8]  * bp.z + m[12]);
                            py += w * (m[1] * bp.x + m[5] * bp.y + m[9]  * bp.z + m[13]);
                            pz += w * (m[2] * bp.x + m[6] * bp.y + m[10] * bp.z + m[14]);
                            nx += w * (m[0] * bn.x + m[4] * bn.y + m[8]  * bn.z);
                            ny += w * (m[1] * bn.x + m[5] * bn.y + m[9]  * bn.z);
                            nz += w * (m[2] * bn.x + m[6] * bn.y + m[10] * bn.z);
                        }
                        if (!hw) {
                            px = bp.x; py = bp.y; pz = bp.z;
                            nx = bn.x; ny = bn.y; nz = bn.z;
                        }
                        initP[v * 3] = px; initP[v * 3 + 1] = py; initP[v * 3 + 2] = pz;
                        Vec3 nn = normalize3({nx, ny, nz});
                        initN[v * 3] = nn.x; initN[v * 3 + 1] = nn.y; initN[v * 3 + 2] = nn.z;
                        bmin = min3(bmin, {px, py, pz});
                        bmax = max3(bmax, {px, py, pz});
                    }
                    Vec3 cent = (bmin + bmax) * 0.5f;
                    float maxSpan = std::max({bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z, 1e-5f});
                    float nScale = 2.0f / maxSpan;
                    rig->normScale = {nScale, nScale, nScale};
                    rig->normOffset = {-cent.x * nScale, -bmin.y * nScale - 1.0f, -cent.z * nScale};

                    for (size_t v = 0; v < vCount; v++) {
                        initP[v * 3 + 0] = initP[v * 3 + 0] * rig->normScale.x + rig->normOffset.x;
                        initP[v * 3 + 1] = initP[v * 3 + 1] * rig->normScale.y + rig->normOffset.y;
                        initP[v * 3 + 2] = initP[v * 3 + 2] * rig->normScale.z + rig->normOffset.z;
                    }

                    MeshBvhData bvh = buildMeshBvh(initP, initN, uv, indices);
                    refitSkinnedMeshBvh(bvh, *rig, bindSkinMats);

                    ParsedGltfSubMesh sub;
                    sub.name = subName;
                    sub.bvh = std::move(bvh);
                    sub.skinRig = rig;
                    sub.color = mat.color;
                    sub.metallic = mat.metallic;
                    sub.roughness = mat.roughness;
                    sub.clearcoat = mat.clearcoat;
                    sub.isEmissive = mat.isEmissive;
                    sub.emissivePower = mat.emissivePower;
                    sub.albedoLocalTex = mat.albedoLocalTex;
                    sub.mrLocalTex = mat.mrLocalTex;
                    sub.normalLocalTex = mat.normalLocalTex;
                    sub.emissiveLocalTex = mat.emissiveLocalTex;
                    outResult.subMeshes.push_back(std::move(sub));
                    continue;
                }
            }

            // Static primitive: bake node world transform & normalize to [-1, 1]
            std::vector<float> worldP(vCount * 3), worldN(vCount * 3);
            Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
            for (size_t v = 0; v < vCount; v++) {
                float wx, wy, wz, nx, ny, nz;
                transformPointMat4(inst.world, pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2], wx, wy, wz);
                transformNormalMat4(inst.world, norm[v * 3], norm[v * 3 + 1], norm[v * 3 + 2], nx, ny, nz);
                worldP[v * 3] = wx; worldP[v * 3 + 1] = wy; worldP[v * 3 + 2] = wz;
                worldN[v * 3] = nx; worldN[v * 3 + 1] = ny; worldN[v * 3 + 2] = nz;
                bmin = min3(bmin, {wx, wy, wz});
                bmax = max3(bmax, {wx, wy, wz});
            }
            Vec3 cent = (bmin + bmax) * 0.5f;
            float maxSpan = std::max({bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z, 1e-5f});
            float invScale = 2.0f / maxSpan;
            for (size_t v = 0; v < vCount; v++) {
                worldP[v * 3 + 0] = (worldP[v * 3 + 0] - cent.x) * invScale;
                worldP[v * 3 + 1] = (worldP[v * 3 + 1] - cent.y) * invScale;
                worldP[v * 3 + 2] = (worldP[v * 3 + 2] - cent.z) * invScale;
            }

            ParsedGltfSubMesh sub;
            sub.name = subName;
            sub.bvh = buildMeshBvh(worldP, worldN, uv, indices);
            sub.color = mat.color;
            sub.metallic = mat.metallic;
            sub.roughness = mat.roughness;
            sub.clearcoat = mat.clearcoat;
            sub.isEmissive = mat.isEmissive;
            sub.emissivePower = mat.emissivePower;
            sub.albedoLocalTex = mat.albedoLocalTex;
            sub.mrLocalTex = mat.mrLocalTex;
            sub.normalLocalTex = mat.normalLocalTex;
            sub.emissiveLocalTex = mat.emissiveLocalTex;
            outResult.subMeshes.push_back(std::move(sub));
        }
    }

    if (outResult.subMeshes.empty()) {
        outError = "No valid triangle primitives found in glTF/GLB file.";
        return false;
    }

    outResult.decodedTextures = std::move(ctx.result.decodedTextures);
    return true;
}

} // namespace dx12
