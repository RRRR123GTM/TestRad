#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <windowsx.h>
#include <commdlg.h>
#include <objbase.h>
#include <shellapi.h>

#include "imgui.h"
#include "imgui_impl_dx12.h"
#include "imgui_impl_win32.h"

#include "camera.h"
#include "dx12_device.h"
#include "gltf_loader.h"
#include "house_builder.h"
#include "lights.h"
#include "obj_loader.h"
#include "pbr_textures.h"
#include "renderer.h"
#include "scene_meshes.h"
#include "skinning.h"
#include "uniforms.h"
#include "wic_io.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace dx12 {

enum class CursorMode {
    Look = 0,
    Move = 1,
    DrawWall = 2,
};

enum class DragAxis {
    View = 0,
    X = 1,
    Y = 2,
    Z = 3,
};

enum class DragKind {
    None = 0,
    Mesh = 1,
    Light = 2,
    Wall = 3,
};

struct SceneMeta {
    const char* name;
    const char* description;
};

static constexpr SceneMeta kSceneMeta[5] = {
    {"Studio Room", "Cornell-inspired gallery with arch partition and movable mirrors."},
    {"Swarm", "32 orbiting emissive & glossy spheres around the showcase room."},
    {"Color Bleed", "Saturated warm/cool diffusers showcasing multi-bounce diffuse GI."},
    {"Apertures", "Narrow doorway slits and ceiling bounce channels for cascade stress-testing."},
    {"Neon Pulse", "High-contrast emissive bars pulsing across reflective surfaces."},
};

struct EffectiveCamBasis {
    Vec3 pos;
    Vec3 right;
    Vec3 up;
    Vec3 forward;
};

struct DragState {
    DragKind kind = DragKind::None;
    int32_t index = -1;
    std::string wallId;
    Vec3 startObjPos{};
    float startWallVal = 0.0f;
    Vec3 planeOrigin{};
    Vec3 planeNormal{0, 1, 0};
    Vec3 grabOffset{};
    float wheelDist = 0.0f;
};

struct AppState {
    Dx12Device dev;
    Renderer renderer;
    Camera cam;

    int scene = 0;
    float animTime = 0.0f;
    bool paused = false;
    bool shadertoyCam = false;
    float flySpeed = 1.0f;

    RenderOptions opts;
    std::vector<SceneMesh> meshes;
    std::vector<SceneLight> lights;
    int32_t selectedMesh = -1;
    int32_t selectedLight = -1;
    int nextLightIdx = 1;
    int nextMeshIdx = 1;

    // UI & Interaction states matching WebGPU App.tsx
    CursorMode cursorMode = CursorMode::Move;
    DragAxis dragAxis = DragAxis::View;
    bool hudVisible = true;
    bool drawerVisible = true;
    uint32_t bakePasses = 8;
    bool bakeStale = false;
    int32_t customIblTexId = -1;
    std::string customIblName;

    DragState drag;
    int32_t hoverMesh = -1;
    int32_t hoverLight = -1;
    std::string hoverWall;

    // Sims-style House Builder (Open World)
    std::string activeHouseName;
    WallOpeningType wallOpening = WallOpeningType::Solid;
    float wallHeight = 0.86f;
    float wallThick = 0.065f;
    float wallSnap = 0.10f;
    Vec3 wallColor{231.0f / 255.0f, 224.0f / 255.0f, 210.0f / 255.0f};
    bool hasWallChainOrigin = false;
    std::array<float, 2> wallChainOrigin{0.0f, 0.0f};
    bool hasWallChainStart = false;
    std::array<float, 2> wallChainStart{0.0f, 0.0f};
    bool hasWallPreview = false;
    std::array<float, 2> wallPreviewXZ{0.0f, 0.0f};
    bool wallPreviewSnapped = false;

    // Stats & status toast
    float fps = 0.0f;
    float frameMs = 0.0f;
    std::string statusBanner;
    float statusTimer = 0.0f;

    bool screenshotPending = false;
    std::string screenshotPath;

    bool rmbDown = false;
    POINT lastMouse{0, 0};

    bool vsync = false;
    bool running = true;
    uint32_t winWidth = 1440;
    uint32_t winHeight = 860;
    bool resizedPending = false;
    HWND hwnd = nullptr;
};

static std::string toLowerAscii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static void markSceneDirty(AppState& app, bool invalidateCascadesToo = true) {
    if (invalidateCascadesToo) app.renderer.invalidateCascades();
    app.renderer.resetHistory();
    if (app.opts.lightingMode == LightingMode::Baked) {
        app.bakeStale = true;
    }
}

static EffectiveCamBasis getEffectiveCamBasis(const AppState& app) {
    if (!app.shadertoyCam) {
        CameraBasis b = app.cam.basis();
        return {app.cam.pos, b.right, b.up, b.forward};
    }
    float S = std::max(0.25f, app.opts.roomScale);
    float nt = 1.0f + app.animTime * 0.2f;
    float cycleTime = (nt - 1.0f) * 2.0f;
    Vec3 pos{0.5f * S, 0.2f * S, (0.2f + (std::cos(cycleTime) * 0.5f + 0.5f) * 0.6f) * S};
    float sunA = nt * 2.4f;
    Vec3 target{(std::sin(sunA) * 0.5f + 0.5f) * S, 0.1f * S, (std::cos(sunA) * 0.5f + 0.5f) * S};
    Vec3 fwd = normalize3(target - pos);
    Vec3 right = normalize3(cross3(fwd, {0.0f, 1.0f, 0.0f}));
    Vec3 up = normalize3(cross3(right, fwd));
    return {pos, right, up, fwd};
}

static void screenPixelToRay(const EffectiveCamBasis& cb, float px, float py, float w, float h, Vec3& outRo, Vec3& outRd) {
    float fw = std::max(1.0f, w);
    float fh = std::max(1.0f, h);
    float fragY = fh - py;
    float aspect = fw / fh;
    float ndcX = ((px / fw) * 2.0f - 1.0f) * aspect;
    float ndcY = (fragY / fh) * 2.0f - 1.0f;
    outRo = cb.pos;
    outRd = normalize3(cb.right * ndcX + cb.up * ndcY + cb.forward);
}

static bool projectWorldToScreenUnbounded(
    const Vec3& worldPos,
    const EffectiveCamBasis& cb,
    float w,
    float h,
    ImVec2& outScreen
) {
    Vec3 v = worldPos - cb.pos;
    float z = dot3(v, cb.forward);
    if (z <= 0.02f) return false;
    float x = dot3(v, cb.right);
    float y = dot3(v, cb.up);
    float aspect = w / std::max(1.0f, h);
    float sx = ((x / (z * aspect)) * 0.5f + 0.5f) * w;
    float sy = (1.0f - ((y / z) * 0.5f + 0.5f)) * h;
    outScreen = ImVec2(sx, sy);
    return true;
}

static bool projectWorldToScreen(
    const Vec3& worldPos,
    const EffectiveCamBasis& cb,
    float w,
    float h,
    ImVec2& outScreen
) {
    ImVec2 pt;
    if (!projectWorldToScreenUnbounded(worldPos, cb, w, h, pt)) return false;
    if (pt.x < -60.0f || pt.x > w + 60.0f || pt.y < -60.0f || pt.y > h + 60.0f) return false;
    outScreen = pt;
    return true;
}

static bool rayPlaneHit(const Vec3& ro, const Vec3& rd, const Vec3& p0, const Vec3& n, Vec3& outHit) {
    float denom = dot3(rd, n);
    if (std::abs(denom) < 1e-5f) return false;
    float t = dot3(p0 - ro, n) / denom;
    if (t < 0.01f || t > 120.0f) return false;
    outHit = ro + rd * t;
    return true;
}

static int32_t pickLightGizmo(const AppState& app, const EffectiveCamBasis& cb, float mx, float my) {
    int32_t bestIdx = -1;
    float bestDist = 15.0f;
    float w = static_cast<float>(app.winWidth);
    float h = static_cast<float>(app.winHeight);
    for (size_t i = 0; i < app.lights.size(); i++) {
        if (app.lights[i].type == LightType::Directional) continue;
        ImVec2 pt;
        if (!projectWorldToScreen(app.lights[i].pos, cb, w, h, pt)) continue;
        float d = std::hypot(pt.x - mx, pt.y - my);
        if (d < bestDist) {
            bestDist = d;
            bestIdx = static_cast<int32_t>(i);
        }
    }
    return bestIdx;
}

static void initDragPlane(AppState& app, const EffectiveCamBasis& cb, const Vec3& origin, Vec3& outNormal) {
    if (app.dragAxis == DragAxis::X) {
        outNormal = normalize3(std::abs(cb.forward.z) >= std::abs(cb.forward.y) ? Vec3{0, 0, 1} : Vec3{0, 1, 0});
    } else if (app.dragAxis == DragAxis::Y) {
        Vec3 n = normalize3({cb.forward.x, 0.0f, cb.forward.z});
        outNormal = length3(n) > 0.1f ? n : Vec3{0, 0, 1};
    } else if (app.dragAxis == DragAxis::Z) {
        outNormal = normalize3(std::abs(cb.forward.x) >= std::abs(cb.forward.y) ? Vec3{1, 0, 0} : Vec3{0, 1, 0});
    } else {
        outNormal = cb.forward;
    }
    app.drag.planeOrigin = origin;
    app.drag.planeNormal = outNormal;
}

static Vec3 constrainDelta(DragAxis axis, const Vec3& delta) {
    switch (axis) {
        case DragAxis::X: return {delta.x, 0.0f, 0.0f};
        case DragAxis::Y: return {0.0f, delta.y, 0.0f};
        case DragAxis::Z: return {0.0f, 0.0f, delta.z};
        default: return delta;
    }
}

static std::string findShadersDirectory() {
    char exePath[MAX_PATH]{};
    GetModuleFileNameA(nullptr, exePath, MAX_PATH);
    std::filesystem::path exeDir = std::filesystem::path(exePath).parent_path();

    std::filesystem::path candidates[] = {
        exeDir / "shaders",
        std::filesystem::current_path() / "shaders",
        std::filesystem::current_path() / "dx12" / "shaders",
        exeDir.parent_path() / "shaders",
        exeDir.parent_path().parent_path() / "shaders",
    };
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c / "common.hlsli")) {
            return c.string();
        }
    }
    return "shaders";
}

static bool openModelDialog(HWND owner, std::string& outPath) {
    char fileBuf[MAX_PATH]{};
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = owner;
    ofn.lpstrFilter =
        "3D Models (*.obj;*.glb;*.gltf)\0*.obj;*.glb;*.gltf\0"
        "glTF / GLB (*.glb;*.gltf)\0*.glb;*.gltf\0"
        "Wavefront OBJ (*.obj)\0*.obj\0"
        "All Files (*.*)\0*.*\0";
    ofn.lpstrFile = fileBuf;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameA(&ofn)) {
        outPath = fileBuf;
        return true;
    }
    return false;
}

static bool openImageDialog(HWND owner, std::string& outPath) {
    char fileBuf[MAX_PATH]{};
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = owner;
    ofn.lpstrFilter =
        "Image Files (*.png;*.jpg;*.jpeg;*.bmp;*.tga;*.webp)\0*.png;*.jpg;*.jpeg;*.bmp;*.tga;*.webp\0"
        "All Files (*.*)\0*.*\0";
    ofn.lpstrFile = fileBuf;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameA(&ofn)) {
        outPath = fileBuf;
        return true;
    }
    return false;
}

static bool loadImageFileToPbrAtlas(AppState& app, const std::string& path, int32_t& outTexId, std::string& outErr) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        outErr = "Failed to open image file.";
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        outErr = "Image file is empty.";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        outErr = "Failed to read image bytes.";
        return false;
    }
    std::vector<uint8_t> rgba;
    if (!dx12::decodeImageToRgba(bytes.data(), bytes.size(), dx12::kPbrTexSize, rgba)) {
        outErr = "Unsupported or corrupted image format.";
        return false;
    }
    outTexId = app.renderer.registerPbrTexture(rgba);
    app.renderer.syncPbrTextures(app.dev);
    return true;
}

static bool savePngDialog(HWND owner, const std::string& defaultName, std::string& outPath) {
    char fileBuf[MAX_PATH]{};
    std::snprintf(fileBuf, sizeof(fileBuf), "%s", defaultName.c_str());
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = owner;
    ofn.lpstrFilter = "PNG Image (*.png)\0*.png\0";
    ofn.lpstrDefExt = "png";
    ofn.lpstrFile = fileBuf;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetSaveFileNameA(&ofn)) {
        outPath = fileBuf;
        return true;
    }
    return false;
}

static void spawnParsedMesh(
    AppState& app,
    ParsedMeshData&& pm,
    const Vec3& pos,
    float scale,
    const Vec3& color,
    float metallic,
    float roughness
) {
    SceneMesh m;
    m.id = "mesh-" + std::to_string(app.nextMeshIdx++);
    m.name = pm.name;
    m.meshType = MeshType::TriangleBvh;
    m.pos = pos;
    m.scale = scale;
    m.color = color;
    m.metallic = metallic;
    m.roughness = roughness;
    m.bvhData = std::make_shared<MeshBvhData>(std::move(pm.bvh));
    app.meshes.push_back(std::move(m));
    app.selectedMesh = static_cast<int32_t>(app.meshes.size() - 1);
    app.selectedLight = -1;
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    markSceneDirty(app);
}

static void importModelFile(AppState& app, const std::string& path) {
    std::filesystem::path p(path);
    std::string ext = toLowerAscii(p.extension().string());
    CameraBasis cb = app.cam.basis();
    float S = std::max(0.25f, app.opts.roomScale);
    Vec3 spawnPos = app.cam.pos + cb.forward * (0.48f * S);
    spawnPos.y = clampf(spawnPos.y, 0.14f * S, 0.65f * S);

    if (ext == ".glb" || ext == ".gltf") {
        ParsedGltfResult gltf;
        std::string err;
        if (!loadGltfOrGlbFromFile(path, gltf, err)) {
            app.statusBanner = "glTF Error: " + err;
            app.statusTimer = 5.0f;
            MessageBoxA(app.hwnd, err.c_str(), "glTF/GLB Load Error", MB_ICONERROR);
            return;
        }

        std::vector<int32_t> globalTexIds(gltf.decodedTextures.size(), -1);
        for (size_t t = 0; t < gltf.decodedTextures.size(); t++) {
            globalTexIds[t] = app.renderer.registerPbrTexture(gltf.decodedTextures[t]);
        }
        if (!gltf.decodedTextures.empty()) {
            app.renderer.syncPbrTextures(app.dev);
        }

        int32_t firstAdded = -1;
        size_t skinCount = 0;
        for (size_t i = 0; i < gltf.subMeshes.size(); i++) {
            auto& sub = gltf.subMeshes[i];
            SceneMesh m;
            m.id = "gltf-" + std::to_string(app.nextMeshIdx++);
            m.name = sub.name;
            m.meshType = MeshType::TriangleBvh;
            m.pos = spawnPos;
            m.scale = 0.22f * S;
            m.color = sub.color;
            m.metallic = sub.metallic;
            m.roughness = sub.roughness;
            m.clearcoat = sub.clearcoat;
            m.isEmissive = sub.isEmissive;
            m.emissivePower = sub.emissivePower;
            m.albedoTexIdx = (sub.albedoLocalTex >= 0) ? globalTexIds[sub.albedoLocalTex] : -1;
            m.mrTexIdx = (sub.mrLocalTex >= 0) ? globalTexIds[sub.mrLocalTex] : -1;
            m.normalTexIdx = (sub.normalLocalTex >= 0) ? globalTexIds[sub.normalLocalTex] : -1;
            m.emissiveTexIdx = (sub.emissiveLocalTex >= 0) ? globalTexIds[sub.emissiveLocalTex] : -1;
            m.bvhData = std::make_shared<MeshBvhData>(std::move(sub.bvh));
            m.skinRig = sub.skinRig;
            if (m.skinRig) skinCount++;
            app.meshes.push_back(std::move(m));
            if (firstAdded < 0) firstAdded = static_cast<int32_t>(app.meshes.size() - 1);
        }

        app.selectedMesh = firstAdded;
        app.selectedLight = -1;
        app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
        markSceneDirty(app);

        char msg[256];
        std::snprintf(
            msg, sizeof(msg),
            "Loaded %s (%zu part%s, %zu skinned, %zu textures)",
            p.filename().string().c_str(),
            gltf.subMeshes.size(), gltf.subMeshes.size() == 1 ? "" : "s",
            skinCount, gltf.decodedTextures.size()
        );
        app.statusBanner = msg;
        app.statusTimer = 4.5f;
    } else {
        ParsedMeshData pm;
        std::string err;
        if (!loadObjFromFile(path, pm, err)) {
            app.statusBanner = "OBJ Error: " + err;
            app.statusTimer = 5.0f;
            MessageBoxA(app.hwnd, err.c_str(), "OBJ Load Error", MB_ICONERROR);
            return;
        }
        spawnParsedMesh(app, std::move(pm), spawnPos, 0.25f * S, {0.88f, 0.86f, 0.82f}, 0.0f, 0.35f);
        app.statusBanner = "Loaded OBJ: " + p.filename().string();
        app.statusTimer = 4.0f;
    }
}

static void spawnSkinnedRig(AppState& app) {
    uint32_t clipIdx = static_cast<uint32_t>(app.nextMeshIdx % 2);
    SkinnedMeshPayload payload = createProceduralSkinnedRig(clipIdx);
    MeshBvhData bvh = buildMeshBvh(payload.positions, payload.normals, payload.uvs, payload.indices);

    CameraBasis cb = app.cam.basis();
    float S = std::max(0.25f, app.opts.roomScale);
    Vec3 spawnPos = app.cam.pos + cb.forward * (0.55f * S);
    spawnPos.y = 0.16f * S;

    SceneMesh m;
    m.id = "skinned-" + std::to_string(app.nextMeshIdx++);
    m.name = "Skinned Rig";
    m.meshType = MeshType::TriangleBvh;
    m.pos = spawnPos;
    m.scale = 0.16f * S;
    m.color = {0.82f, 0.72f, 0.60f};
    m.metallic = 0.1f;
    m.roughness = 0.42f;
    m.animPlaying = true;
    m.animClipIndex = clipIdx;
    m.animSpeed = 1.0f;
    m.bvhData = std::make_shared<MeshBvhData>(std::move(bvh));
    m.skinRig = std::make_shared<SkinnedRigData>(std::move(payload.rig));
    {
        std::vector<Mat4> initMats;
        evaluateSkinPose(*m.skinRig, 0.0f, clipIdx, initMats, m.skinRig->poseJointMeshMatrices);
        refitSkinnedMeshBvh(*m.bvhData, *m.skinRig, initMats);
    }

    app.meshes.push_back(std::move(m));
    app.selectedMesh = static_cast<int32_t>(app.meshes.size() - 1);
    app.selectedLight = -1;
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    markSceneDirty(app);
}

static void spawnWallBox(AppState& app) {
    CameraBasis cb = app.cam.basis();
    float S = std::max(0.25f, app.opts.roomScale);
    const auto& w = app.opts.walls;
    bool inStudio = app.opts.showRoom;
    float studioH = std::max(0.08f * S, (w.yMax - w.yMin) * S);
    float floorY = inStudio ? w.yMin * S : 0.0f;
    float wallH = inStudio ? studioH : app.wallHeight * S;
    float thick = std::max(0.03f * S, app.wallThick * S);
    float spanW = inStudio ? std::max(0.2f * S, (w.xMax - w.xMin) * S * 0.55f) : 0.55f * S;

    float fwdXZLen = std::hypot(cb.forward.x, cb.forward.z);
    float fx = fwdXZLen > 1e-4f ? cb.forward.x / fwdXZLen : 0.0f;
    float fz = fwdXZLen > 1e-4f ? cb.forward.z / fwdXZLen : 1.0f;
    float sx = app.cam.pos.x + fx * (0.38f * S);
    float sz = app.cam.pos.z + fz * (0.38f * S);
    if (inStudio) {
        float pad = 0.08f * S;
        sx = clampf(sx, w.xMin * S + pad, w.xMax * S - pad);
        sz = clampf(sz, w.zMin * S + pad, w.zMax * S - pad);
    }

    int wallNum = 1;
    for (const auto& existing : app.meshes) {
        if (existing.meshType == MeshType::Box && existing.isWall) wallNum++;
    }

    SceneMesh m;
    m.id = "wall-" + std::to_string(app.nextMeshIdx++);
    m.name = "Studio Wall " + std::to_string(wallNum);
    m.meshType = MeshType::Box;
    m.isWall = true;
    m.pos = {sx, floorY + wallH * 0.5f, sz};
    m.dims = {spanW * 0.5f, wallH * 0.5f, thick * 0.5f};
    m.scale = 1.0f;
    m.rotY = std::atan2(-fx, fz);
    if (inStudio) {
        float c = std::pow(229.0f / 255.0f, 2.2f);
        m.color = {c, c, c};
    } else {
        m.color = {
            std::pow(clampf(app.wallColor.x, 0.0f, 1.0f), 2.2f),
            std::pow(clampf(app.wallColor.y, 0.0f, 1.0f), 2.2f),
            std::pow(clampf(app.wallColor.z, 0.0f, 1.0f), 2.2f),
        };
    }
    m.metallic = 0.0f;
    m.roughness = 0.9f;
    m.clearcoat = 0.0f;
    m.isMirror = false;
    app.meshes.push_back(std::move(m));
    app.selectedMesh = static_cast<int32_t>(app.meshes.size() - 1);
    app.selectedLight = -1;
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    markSceneDirty(app);
}

static void convertStudioSurface(AppState& app, const std::string& wallId, bool openInspector = true) {
    uint32_t bitIdx = 4u;
    if (wallId == "yMin") bitIdx = 0u;
    else if (wallId == "yMax") bitIdx = 1u;
    else if (wallId == "xMin") bitIdx = 2u;
    else if (wallId == "xMax") bitIdx = 3u;
    else if (wallId == "zMin") bitIdx = 4u;
    else if (wallId == "zMax") bitIdx = 5u;
    else if (wallId == "wallZ") bitIdx = 6u;

    uint32_t bit = 1u << bitIdx;
    float S = std::max(0.25f, app.opts.roomScale);
    const auto& w = app.opts.walls;
    float x0 = w.xMin * S, x1 = w.xMax * S;
    float y0 = w.yMin * S, y1 = w.yMax * S;
    float z0 = w.zMin * S, z1 = w.zMax * S;
    float wsX = std::max(0.1f * S, x1 - x0);
    float wsY = std::max(0.08f * S, y1 - y0);
    float wsZ = std::max(0.1f * S, z1 - z0);
    float t = std::max(0.04f * S, app.wallThick * S);

    Vec3 colRgb{0.9f, 0.9f, 0.9f};
    bool isEmissive = false;
    if (app.scene == 1) {
        colRgb = {0.55f, 0.55f, 0.55f};
    } else if (app.scene == 2) {
        if (bitIdx == 1u) { colRgb = {1.0f, 0.77f, 0.5f}; isEmissive = true; }
        else if (bitIdx == 2u) colRgb = {0.95f, 0.04f, 0.04f};
        else if (bitIdx == 3u) colRgb = {0.04f, 0.9f, 0.1f};
        else if (bitIdx == 4u) colRgb = {0.06f, 0.16f, 1.0f};
        else colRgb = {0.55f, 0.55f, 0.55f};
    } else if (app.scene == 3) {
        if (bitIdx == 4u) { colRgb = {0.85f, 0.75f, 0.95f}; isEmissive = true; }
        else colRgb = {0.4f, 0.4f, 0.4f};
    } else if (app.scene == 4) {
        colRgb = {0.18f, 0.18f, 0.18f};
    } else {
        if (bitIdx == 2u) colRgb = {0.9f, 0.1f, 0.1f};
        else if (bitIdx == 3u) colRgb = {0.05f, 0.95f, 0.1f};
        else if (bitIdx == 6u) colRgb = {0.99f, 0.99f, 0.99f};
        else colRgb = {0.9f, 0.9f, 0.9f};
    }

    Vec3 pos{0.0f, 0.0f, 0.0f};
    Vec3 fullDims{wsX, wsY, t};
    float rotY = 0.0f;
    std::string label = "Studio Wall";
    if (wallId == "yMin") {
        label = "Studio Floor (Y-)";
        pos = {(x0 + x1) * 0.5f, y0 - t * 0.5f, (z0 + z1) * 0.5f};
        fullDims = {wsX + t * 2.0f, t, wsZ + t * 2.0f};
    } else if (wallId == "yMax") {
        label = "Studio Ceiling (Y+)";
        pos = {(x0 + x1) * 0.5f, y1 + t * 0.5f, (z0 + z1) * 0.5f};
        fullDims = {wsX + t * 2.0f, t, wsZ + t * 2.0f};
    } else if (wallId == "xMin") {
        label = "Studio Left Wall (X-)";
        pos = {x0 - t * 0.5f, (y0 + y1) * 0.5f, (z0 + z1) * 0.5f};
        fullDims = {wsZ, wsY, t};
        rotY = kPi * 0.5f;
    } else if (wallId == "xMax") {
        label = "Studio Right Wall (X+)";
        pos = {x1 + t * 0.5f, (y0 + y1) * 0.5f, (z0 + z1) * 0.5f};
        fullDims = {wsZ, wsY, t};
        rotY = kPi * 0.5f;
    } else if (wallId == "zMin") {
        label = "Studio Back Wall (Z-)";
        pos = {(x0 + x1) * 0.5f, (y0 + y1) * 0.5f, z0 - t * 0.5f};
        fullDims = {wsX, wsY, t};
    } else if (wallId == "zMax") {
        label = "Studio Front Wall (Z+)";
        pos = {(x0 + x1) * 0.5f, (y0 + y1) * 0.5f, z1 + t * 0.5f};
        fullDims = {wsX, wsY, t};
    } else {
        label = "Studio Arch Wall (Z)";
        pos = {(x0 + x1) * 0.5f, (y0 + y1) * 0.5f, w.wallZ * S};
        fullDims = {wsX, wsY, std::min(t, 0.06f * S)};
    }

    SceneMesh m{};
    m.id = "studio-conv-" + wallId + "-" + std::to_string(app.nextMeshIdx++);
    m.name = label;
    m.meshType = MeshType::Box;
    m.isWall = true;
    m.pos = pos;
    m.scale = 1.0f;
    m.dims = {fullDims.x * 0.5f, fullDims.y * 0.5f, fullDims.z * 0.5f};
    m.rotY = rotY;
    m.color = colRgb;
    m.isEmissive = isEmissive;
    m.emissivePower = 3.0f;
    m.metallic = 0.0f;
    m.roughness = 0.9f;
    m.clearcoat = 0.0f;
    m.visible = true;

    app.opts.studioMask = (app.opts.studioMask | bit) & 0x7Fu;
    app.meshes.push_back(std::move(m));
    app.selectedMesh = static_cast<int32_t>(app.meshes.size() - 1);
    app.selectedLight = -1;
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    markSceneDirty(app);
    if (openInspector) {
        app.cursorMode = CursorMode::Move;
    }
}

static void convertAllStudioSurfaces(AppState& app) {
    const char* order[7] = {"yMin", "yMax", "xMin", "xMax", "zMin", "zMax", "wallZ"};
    for (uint32_t i = 0; i < 7; i++) {
        if ((app.opts.studioMask & (1u << i)) == 0u) {
            convertStudioSurface(app, order[i], i == 6u);
        }
    }
}

static void clearWallChainState(AppState& app) {
    app.hasWallChainOrigin = false;
    app.hasWallChainStart = false;
    app.hasWallPreview = false;
    app.wallPreviewSnapped = false;
}

static void setCursorMode(AppState& app, CursorMode next) {
    app.cursorMode = next;
    if (next != CursorMode::DrawWall) {
        clearWallChainState(app);
    }
}

static void fitRadVolumeToHouse(AppState& app) {
    float S = std::max(0.25f, app.opts.roomScale);
    app.opts.radianceVolume = computeHouseRadianceBounds(app.meshes, S);
    if (app.opts.lightingMode == LightingMode::Baked) {
        app.opts.pendingBakePasses = app.bakePasses;
        app.bakeStale = false;
        app.renderer.invalidateCascades();
        app.renderer.resetHistory();
    } else {
        markSceneDirty(app);
    }
}

static void applyHousePreset(AppState& app, HousePresetId preset) {
    float S = std::max(0.25f, app.opts.roomScale);
    HousePresetResult res = buildHousePreset(preset, S);
    app.opts.showRoom = false;
    app.activeHouseName = res.name;

    std::vector<SceneMesh> preserved;
    for (auto& m : app.meshes) {
        if (m.id.rfind("house-", 0) != 0 && m.id != "builtin-sphere" && m.id != "builtin-box") {
            preserved.push_back(std::move(m));
        }
    }

    app.meshes = std::move(res.meshes);
    for (auto& pm : preserved) {
        app.meshes.push_back(std::move(pm));
    }

    app.selectedMesh = -1;
    for (size_t i = 0; i < app.meshes.size(); i++) {
        if (app.meshes[i].id != "house-ground") {
            app.selectedMesh = static_cast<int32_t>(i);
            break;
        }
    }

    app.lights = std::move(res.lights);
    app.selectedLight = app.lights.empty() ? -1 : 0;
    app.opts.radianceVolume = res.radianceVolume;

    app.shadertoyCam = false;
    app.cam.pos = res.cameraPos;
    directionToYawPitch(res.cameraTarget - res.cameraPos, app.cam.yaw, app.cam.pitch);

    clearWallChainState(app);
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    app.renderer.syncLights(app.dev, app.lights);
    if (app.opts.lightingMode == LightingMode::Baked) {
        app.opts.pendingBakePasses = app.bakePasses;
        app.bakeStale = false;
        app.renderer.invalidateCascades();
        app.renderer.resetHistory();
    } else {
        markSceneDirty(app);
    }

    app.statusBanner = "Loaded " + res.name + " (Open World)";
    app.statusTimer = 4.0f;
}

static void clearHouseParts(AppState& app) {
    std::string selMeshId;
    if (app.selectedMesh >= 0 && static_cast<size_t>(app.selectedMesh) < app.meshes.size()) {
        selMeshId = app.meshes[static_cast<size_t>(app.selectedMesh)].id;
    }
    std::vector<SceneMesh> nextMeshes;
    for (auto& m : app.meshes) {
        if (m.id.rfind("house-", 0) != 0) nextMeshes.push_back(std::move(m));
    }
    app.meshes = std::move(nextMeshes);
    app.selectedMesh = -1;
    for (size_t i = 0; i < app.meshes.size(); i++) {
        if (app.meshes[i].id == selMeshId) { app.selectedMesh = static_cast<int32_t>(i); break; }
    }

    std::string selLightId;
    if (app.selectedLight >= 0 && static_cast<size_t>(app.selectedLight) < app.lights.size()) {
        selLightId = app.lights[static_cast<size_t>(app.selectedLight)].id;
    }
    std::vector<SceneLight> nextLights;
    for (auto& l : app.lights) {
        if (l.id.rfind("house-", 0) != 0) nextLights.push_back(std::move(l));
    }
    app.lights = std::move(nextLights);
    app.selectedLight = -1;
    for (size_t i = 0; i < app.lights.size(); i++) {
        if (app.lights[i].id == selLightId) { app.selectedLight = static_cast<int32_t>(i); break; }
    }

    app.activeHouseName.clear();
    clearWallChainState(app);
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    app.renderer.syncLights(app.dev, app.lights);
    if (app.opts.lightingMode == LightingMode::Baked) {
        app.opts.pendingBakePasses = app.bakePasses;
        app.bakeStale = false;
        app.renderer.invalidateCascades();
        app.renderer.resetHistory();
    } else {
        markSceneDirty(app);
    }
}

static void addHouseGroundYard(AppState& app) {
    float S = std::max(0.25f, app.opts.roomScale);
    app.opts.showRoom = false;
    std::vector<SceneMesh> next;
    next.push_back(createGroundYardMesh(S, 0.0f, 0.0f));
    for (auto& m : app.meshes) {
        if (m.id != "house-ground") next.push_back(std::move(m));
    }
    app.meshes = std::move(next);
    app.selectedMesh = -1;
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    markSceneDirty(app);
}

static void addRoofOverHouse(AppState& app) {
    float S = std::max(0.25f, app.opts.roomScale);
    float minX = 1e30f, minZ = 1e30f, maxX = -1e30f, maxZ = -1e30f, maxY = 0.86f * S;
    int wallCount = 0;
    for (const auto& m : app.meshes) {
        if (!m.visible || m.meshType != MeshType::Box || !m.isWall || m.id == "house-ground") continue;
        if (m.id.rfind("house-corner-", 0) == 0 || m.id == "house-rug" || m.id == "house-pillar") continue;
        std::string lowerName = toLowerAscii(m.name);
        if (lowerName.find("roof") != std::string::npos || lowerName.find("ceiling") != std::string::npos) continue;
        float cosR = std::abs(std::cos(m.rotY));
        float sinR = std::abs(std::sin(m.rotY));
        float hx = m.dims.x * cosR + m.dims.z * sinR;
        float hz = m.dims.x * sinR + m.dims.z * cosR;
        minX = std::min(minX, m.pos.x - hx);
        maxX = std::max(maxX, m.pos.x + hx);
        minZ = std::min(minZ, m.pos.z - hz);
        maxZ = std::max(maxZ, m.pos.z + hz);
        maxY = std::max(maxY, m.pos.y + m.dims.y);
        wallCount++;
    }
    if (wallCount == 0) return;

    float pad = 0.16f * S;
    SceneMesh roof{};
    roof.id = "house-roof-" + std::to_string(app.nextMeshIdx++);
    roof.name = "House Roof";
    roof.meshType = MeshType::Box;
    roof.isWall = true;
    roof.pos = {(minX + maxX) * 0.5f, maxY + 0.025f * S, (minZ + maxZ) * 0.5f};
    roof.scale = 1.0f;
    roof.dims = {(maxX - minX) * 0.5f + pad, 0.025f * S, (maxZ - minZ) * 0.5f + pad};
    roof.rotY = 0.0f;
    roof.color = {
        std::pow(70.0f / 255.0f, 2.2f),
        std::pow(74.0f / 255.0f, 2.2f),
        std::pow(82.0f / 255.0f, 2.2f),
    };
    roof.roughness = 0.72f;
    roof.visible = true;

    app.meshes.push_back(std::move(roof));
    app.selectedMesh = static_cast<int32_t>(app.meshes.size() - 1);
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    markSceneDirty(app);
}

static void carveSelectedWall(AppState& app, int32_t wallIndex, WallOpeningType opening) {
    if (wallIndex < 0 || static_cast<size_t>(wallIndex) >= app.meshes.size()) return;
    SceneMesh& target = app.meshes[static_cast<size_t>(wallIndex)];
    if (target.meshType != MeshType::Box || !target.isWall) return;
    std::vector<SceneMesh> parts = carveWallOpening(target, opening);
    if (parts.empty()) return;
    target = std::move(parts[0]);
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    markSceneDirty(app);
}

static void addLightOfType(AppState& app, LightType ltType) {
    CameraBasis cb = app.cam.basis();
    float S = std::max(0.25f, app.opts.roomScale);
    Vec3 p = app.cam.pos + cb.forward * (0.45f * S);
    p.y = clampf(p.y, 0.08f * S, 0.60f * S);

    SceneLight l = createDefaultLight(ltType, app.nextLightIdx++, p);
    l.range *= S;
    l.width *= S;
    l.height *= S;
    l.radius *= S;
    l.length *= S;
    l.tubeRadius *= S;
    l.yaw = app.cam.yaw;
    l.pitch = -1.1f;

    app.lights.push_back(std::move(l));
    app.selectedLight = static_cast<int32_t>(app.lights.size() - 1);
    app.selectedMesh = -1;
    app.renderer.syncLights(app.dev, app.lights);
    markSceneDirty(app);
}

static void changeRoomScale(AppState& app, float newScale) {
    float oldScale = std::max(0.25f, app.opts.roomScale);
    float s = clampf(newScale, 0.25f, 10.0f);
    float ratio = s / oldScale;
    if (std::abs(ratio - 1.0f) < 1e-4f) return;

    app.opts.roomScale = s;
    app.cam.pos = app.cam.pos * ratio;
    app.opts.radianceVolume.origin = app.opts.radianceVolume.origin * ratio;
    app.opts.radianceVolume.size = app.opts.radianceVolume.size * ratio;

    for (auto& m : app.meshes) {
        m.pos = m.pos * ratio;
        m.scale *= ratio;
        m.dims = m.dims * ratio;
    }
    for (auto& l : app.lights) {
        l.pos = l.pos * ratio;
        l.range *= ratio;
        l.width *= ratio;
        l.height *= ratio;
        l.radius *= ratio;
        l.length *= ratio;
        l.tubeRadius *= ratio;
    }

    app.renderer.syncSceneMeshes(app.dev, app.meshes, false);
    app.renderer.syncLights(app.dev, app.lights);
    markSceneDirty(app);
}

static void triggerBake(AppState& app) {
    app.opts.lightingMode = LightingMode::Baked;
    app.opts.pendingBakePasses = app.bakePasses;
    app.bakeStale = false;
    app.renderer.invalidateCascades();
    app.renderer.resetHistory();
}

static void resetDefaults(AppState& app) {
    app.cam.reset();
    app.scene = 0;
    app.animTime = 0.0f;
    app.paused = false;
    app.shadertoyCam = false;
    app.opts.walls = RoomWallsState{};
    app.opts.roomScale = 1.0f;
    app.opts.radianceVolume = createDefaultRadianceVolume(app.opts.walls, app.opts.roomScale);
    app.opts.showRoom = true;
    app.opts.quality = QualityPreset::Medium;
    app.opts.lightingMode = LightingMode::Live;
    app.opts.giMethod = GiMethod::Default;
    app.opts.intervalN = 4;
    app.opts.pendingBakePasses = 0;
    app.opts.taaEnabled = true;
    app.opts.softShadows = true;
    app.opts.ssaoEnabled = true;
    app.opts.ssaoIntensity = 0.75f;
    app.opts.rasterOnly = false;
    app.opts.volumetric = VolumetricState{};
    app.opts.ibl = IblState{};
    app.opts.shadowResolution = kDefaultShadowRes;
    app.opts.debugCascadeBounds = false;
    app.opts.debugProbeGrid = false;
    app.opts.debugProbeMode = DebugProbeMode::ShIrradiance;
    app.opts.debugProbeScale = 1.0f;
    app.opts.debugProbeHideInvalid = false;
    app.opts.studioMask = 0u;
    app.bakeStale = false;
    app.activeHouseName.clear();
    app.customIblTexId = -1;
    app.customIblName.clear();

    app.meshes = createDefaultSceneMeshes();
    app.lights.clear();
    app.selectedMesh = -1;
    app.selectedLight = -1;
    setCursorMode(app, CursorMode::Move);
    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
    app.renderer.syncLights(app.dev, app.lights);
    app.renderer.invalidateCascades();
    app.renderer.resetHistory();
}

static void setupImGuiStyle() {
    ImGuiStyle& st = ImGui::GetStyle();
    st.WindowRounding = 8.0f;
    st.ChildRounding = 6.0f;
    st.FrameRounding = 5.0f;
    st.PopupRounding = 6.0f;
    st.ScrollbarRounding = 6.0f;
    st.GrabRounding = 4.0f;
    st.WindowBorderSize = 1.0f;
    st.FrameBorderSize = 1.0f;
    st.WindowPadding = ImVec2(10, 10);
    st.FramePadding = ImVec2(7, 4);
    st.ItemSpacing = ImVec2(6, 5);

    ImVec4* c = st.Colors;
    c[ImGuiCol_WindowBg]         = ImVec4(0.055f, 0.082f, 0.145f, 0.88f);
    c[ImGuiCol_ChildBg]          = ImVec4(0.035f, 0.055f, 0.105f, 0.72f);
    c[ImGuiCol_PopupBg]          = ImVec4(0.06f, 0.09f, 0.16f, 0.96f);
    c[ImGuiCol_Border]           = ImVec4(0.32f, 0.42f, 0.58f, 0.35f);
    c[ImGuiCol_FrameBg]          = ImVec4(0.11f, 0.16f, 0.26f, 0.85f);
    c[ImGuiCol_FrameBgHovered]   = ImVec4(0.17f, 0.24f, 0.38f, 0.95f);
    c[ImGuiCol_FrameBgActive]    = ImVec4(0.22f, 0.32f, 0.50f, 1.00f);
    c[ImGuiCol_TitleBg]          = ImVec4(0.045f, 0.068f, 0.125f, 0.95f);
    c[ImGuiCol_TitleBgActive]    = ImVec4(0.065f, 0.10f, 0.185f, 0.98f);
    c[ImGuiCol_Button]           = ImVec4(0.14f, 0.21f, 0.34f, 0.85f);
    c[ImGuiCol_ButtonHovered]    = ImVec4(0.20f, 0.31f, 0.50f, 0.95f);
    c[ImGuiCol_ButtonActive]     = ImVec4(0.10f, 0.45f, 0.65f, 1.00f);
    c[ImGuiCol_Header]           = ImVec4(0.14f, 0.26f, 0.42f, 0.80f);
    c[ImGuiCol_HeaderHovered]    = ImVec4(0.18f, 0.35f, 0.55f, 0.90f);
    c[ImGuiCol_HeaderActive]     = ImVec4(0.20f, 0.42f, 0.68f, 1.00f);
    c[ImGuiCol_SliderGrab]       = ImVec4(0.22f, 0.74f, 0.96f, 0.90f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.38f, 0.85f, 1.00f, 1.00f);
    c[ImGuiCol_CheckMark]        = ImVec4(0.22f, 0.80f, 0.98f, 1.00f);
    c[ImGuiCol_Text]             = ImVec4(0.93f, 0.95f, 0.98f, 1.00f);
    c[ImGuiCol_TextDisabled]     = ImVec4(0.55f, 0.62f, 0.72f, 1.00f);
}

static bool accentButton(const char* label, bool active, const ImVec4& activeCol, const ImVec2& size = ImVec2(0, 0)) {
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, activeCol);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(
            std::min(1.0f, activeCol.x + 0.1f),
            std::min(1.0f, activeCol.y + 0.1f),
            std::min(1.0f, activeCol.z + 0.1f),
            1.0f));
    }
    bool clicked = ImGui::Button(label, size);
    if (active) ImGui::PopStyleColor(2);
    return clicked;
}

static void drawViewportOverlays(AppState& app) {
    if (!app.hudVisible) return;
    ImDrawList* bg = ImGui::GetBackgroundDrawList();
    EffectiveCamBasis cb = getEffectiveCamBasis(app);
    float w = static_cast<float>(app.winWidth);
    float h = static_cast<float>(app.winHeight);

    // 1. Selected Mesh Screen Reticle
    if (app.selectedMesh >= 0 && static_cast<size_t>(app.selectedMesh) < app.meshes.size()) {
        const SceneMesh& m = app.meshes[static_cast<size_t>(app.selectedMesh)];
        if (m.visible) {
            ImVec2 pt;
            if (projectWorldToScreen(m.pos, cb, w, h, pt)) {
                ImU32 col = IM_COL32(34, 211, 238, 235);
                ImU32 dark = IM_COL32(8, 14, 26, 200);
                bg->AddCircle(pt, 16.0f, dark, 24, 3.0f);
                bg->AddCircle(pt, 16.0f, col, 24, 1.8f);
                bg->AddCircleFilled(pt, 3.5f, col);
                const float r = 21.0f;
                bg->AddLine(ImVec2(pt.x - r, pt.y), ImVec2(pt.x - 10.0f, pt.y), col, 1.5f);
                bg->AddLine(ImVec2(pt.x + 10.0f, pt.y), ImVec2(pt.x + r, pt.y), col, 1.5f);
                bg->AddLine(ImVec2(pt.x, pt.y - r), ImVec2(pt.x, pt.y - 10.0f), col, 1.5f);
                bg->AddLine(ImVec2(pt.x, pt.y + 10.0f), ImVec2(pt.x, pt.y + r), col, 1.5f);
                std::string label = m.name + (app.cursorMode == CursorMode::Move ? " (Drag)" : "");
                bg->AddRectFilled(ImVec2(pt.x + 18, pt.y - 10), ImVec2(pt.x + 26 + ImGui::CalcTextSize(label.c_str()).x, pt.y + 10), dark, 4.0f);
                bg->AddText(ImVec2(pt.x + 22, pt.y - 7), col, label.c_str());
            }
        }
    }

    // 2. Interactive Light Handles in Move Mode (matches App.tsx SVG gizmos)
    if (app.cursorMode == CursorMode::Move) {
        for (size_t i = 0; i < app.lights.size(); i++) {
            const SceneLight& l = app.lights[i];
            if (l.type == LightType::Directional) continue;
            ImVec2 pt;
            if (!projectWorldToScreen(l.pos, cb, w, h, pt)) continue;

            bool isSel = (static_cast<int32_t>(i) == app.selectedLight);
            bool isHov = (static_cast<int32_t>(i) == app.hoverLight);
            ImU32 fillCol = IM_COL32(
                static_cast<int>(clampf(l.color.x, 0.0f, 1.0f) * 255.0f),
                static_cast<int>(clampf(l.color.y, 0.0f, 1.0f) * 255.0f),
                static_cast<int>(clampf(l.color.z, 0.0f, 1.0f) * 255.0f),
                l.enabled ? 235 : 100
            );
            ImU32 ringCol = isSel ? IM_COL32(251, 191, 36, 255) : (isHov ? IM_COL32(56, 189, 248, 240) : IM_COL32(255, 255, 255, 190));

            if (l.type != LightType::Point) {
                Vec3 dir = lightDirection(l.yaw, l.pitch);
                Vec3 tipWorld = l.pos + dir * (0.28f * std::max(0.25f, app.opts.roomScale));
                ImVec2 tip;
                if (projectWorldToScreen(tipWorld, cb, w, h, tip)) {
                    bg->AddLine(pt, tip, isSel ? IM_COL32(251, 191, 36, 220) : IM_COL32(255, 255, 255, 130), isSel ? 2.2f : 1.4f);
                    bg->AddCircleFilled(tip, 4.0f, fillCol);
                }
            }

            float rad = isSel ? 11.0f : 8.5f;
            bg->AddCircleFilled(pt, rad, IM_COL32(10, 15, 28, 200));
            bg->AddCircleFilled(pt, rad - 2.5f, fillCol);
            bg->AddCircle(pt, rad + (isSel ? 3.0f : 0.5f), ringCol, 20, isSel ? 2.2f : 1.5f);

            const char* tag = (l.type == LightType::Spot) ? "SP"
                : (l.type == LightType::Point) ? "PT"
                : (l.type == LightType::Rect) ? "RC"
                : (l.type == LightType::Torus) ? "TR" : "TB";
            bg->AddText(ImVec2(pt.x + rad + 4.0f, pt.y - 7.0f), ringCol, tag);
        }
    }

    // 3. Draw Wall Chain Ghost Overlay (Open World Sims Wall Tool)
    if (app.cursorMode == CursorMode::DrawWall && app.hasWallPreview) {
        float S = std::max(0.25f, app.opts.roomScale);
        float px = app.wallPreviewXZ[0];
        float pz = app.wallPreviewXZ[1];
        float floorY = app.opts.showRoom ? app.opts.walls.yMin * S : 0.0f;
        float H = app.opts.showRoom
            ? std::max(0.08f * S, (app.opts.walls.yMax - app.opts.walls.yMin) * S)
            : app.wallHeight * S;
        ImVec2 p1b{};
        bool hasP1 = projectWorldToScreenUnbounded({px, floorY, pz}, cb, w, h, p1b);

        if (app.hasWallChainStart) {
            float sx = app.wallChainStart[0];
            float sz = app.wallChainStart[1];
            float segLen = std::hypot(px - sx, pz - sz);
            ImVec2 p0b{}, p0t{}, p1t{};
            if (hasP1 &&
                projectWorldToScreenUnbounded({sx, floorY, sz}, cb, w, h, p0b) &&
                projectWorldToScreenUnbounded({sx, floorY + H, sz}, cb, w, h, p0t) &&
                projectWorldToScreenUnbounded({px, floorY + H, pz}, cb, w, h, p1t)) {
                bg->AddQuadFilled(p0b, p1b, p1t, p0t, IM_COL32(16, 185, 129, 72));
                bg->AddQuad(p0b, p1b, p1t, p0t, IM_COL32(52, 211, 153, 240), 2.0f);
            }
            if (hasP1) {
                char msg[96];
                std::snprintf(msg, sizeof(msg), "%.2fm | LMB End / RMB Done", segLen);
                bg->AddRectFilled(
                    ImVec2(p1b.x + 12.0f, p1b.y - 24.0f),
                    ImVec2(p1b.x + 20.0f + ImGui::CalcTextSize(msg).x, p1b.y - 4.0f),
                    IM_COL32(8, 14, 24, 210), 4.0f
                );
                bg->AddText(ImVec2(p1b.x + 16.0f, p1b.y - 21.0f), IM_COL32(110, 231, 183, 255), msg);
            }
        } else if (hasP1) {
            const char* tip = app.wallPreviewSnapped ? "Snap Endpoint (LMB Start)" : "Click Floor to Start Wall";
            bg->AddRectFilled(
                ImVec2(p1b.x + 12.0f, p1b.y - 24.0f),
                ImVec2(p1b.x + 20.0f + ImGui::CalcTextSize(tip).x, p1b.y - 4.0f),
                IM_COL32(8, 14, 24, 210), 4.0f
            );
            bg->AddText(ImVec2(p1b.x + 16.0f, p1b.y - 21.0f), IM_COL32(251, 191, 36, 255), tip);
        }

        if (hasP1) {
            ImU32 dotCol = app.wallPreviewSnapped ? IM_COL32(52, 211, 153, 255) : IM_COL32(251, 191, 36, 255);
            bg->AddCircleFilled(p1b, app.wallPreviewSnapped ? 7.0f : 4.5f, dotCol);
            bg->AddCircle(p1b, 10.0f, IM_COL32(255, 255, 255, 200), 20, 1.5f);
        }
    }
}

static void drawImGuiInterface(AppState& app) {
    // 1. Minimal HUD Hidden Floating Pill (or top-right unhide)
    if (!app.hudVisible) {
        ImGui::SetNextWindowPos(ImVec2(static_cast<float>(app.winWidth) - 125.0f, 12.0f), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.75f);
        if (ImGui::Begin("##ShowHudBtn", nullptr,
                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
            if (ImGui::Button("Show HUD (H)")) {
                app.hudVisible = true;
            }
        }
        ImGui::End();
        return;
    }

    const float pad = 12.0f;
    const float drawerW = 355.0f;
    const SceneMeta& sm = kSceneMeta[clampf(static_cast<float>(app.scene), 0.0f, 4.0f) >= 0 ? app.scene : 0];
    QualityConfig qc = getQualityConfig(app.opts.quality);

    // 2. Top-Left HUD Card
    ImGui::SetNextWindowPos(ImVec2(pad, pad), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.84f);
    if (ImGui::Begin("##TopLeftHud", nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        ImGui::TextColored(ImVec4(0.95f, 0.97f, 1.0f, 1.0f), "PROVIDENTIA V5");
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.22f, 0.78f, 0.98f, 1.0f), "| DirectX 12 SM 5.1");
        ImGui::SameLine();
        ImGui::TextDisabled("| %s", app.dev.adapterName().c_str());

        ImGui::TextColored(ImVec4(0.32f, 0.90f, 0.56f, 1.0f), "%.0f FPS", app.fps);
        ImGui::SameLine();
        ImGui::TextDisabled("(%.2f ms) | %s", app.frameMs, qc.name);
        ImGui::SameLine();

        if (app.opts.lightingMode == LightingMode::Live) {
            ImGui::TextColored(ImVec4(0.30f, 0.88f, 0.52f, 1.0f), "GI: LIVE");
        } else if (app.opts.lightingMode == LightingMode::Interval) {
            ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.25f, 1.0f), "GI: EVERY %uF", app.opts.intervalN);
        } else {
            ImVec4 col = app.bakeStale ? ImVec4(0.98f, 0.55f, 0.22f, 1.0f) : ImVec4(0.45f, 0.78f, 1.0f, 1.0f);
            ImGui::TextColored(col, app.bakeStale ? "GI: BAKED (STALE)" : "GI: BAKED");
        }

        if (app.opts.rasterOnly) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.98f, 0.65f, 0.25f, 1.0f), "[RASTER ONLY]");
        }
        if (app.opts.giMethod == GiMethod::Cascades3d) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.28f, 0.88f, 0.96f, 1.0f), "[3D CASCADES]");
        }

        if (!app.opts.showRoom) {
            ImGui::TextColored(ImVec4(0.85f, 0.90f, 0.98f, 1.0f), "Open World: %s",
                app.activeHouseName.empty() ? "Custom House & Exterior" : app.activeHouseName.c_str());
            ImGui::TextDisabled("Dynamic 24x12x24 Probe Volume GI (Arbitrary House Shapes)");
        } else {
            ImGui::TextColored(ImVec4(0.85f, 0.90f, 0.98f, 1.0f), "Scene %d: %s", app.scene + 1, sm.name);
            ImGui::TextDisabled("%s", sm.description);
        }

        if (app.statusTimer > 0.0f && !app.statusBanner.empty()) {
            ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.72f, 1.0f), "%s", app.statusBanner.c_str());
        }
    }
    ImGui::End();

    // 3. Top-Right Mode Bar
    ImGui::SetNextWindowPos(ImVec2(static_cast<float>(app.winWidth) - pad, pad), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.84f);
    if (ImGui::Begin("##TopRightBar", nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        if (accentButton("Fly Look", app.cursorMode == CursorMode::Look, ImVec4(0.08f, 0.48f, 0.72f, 1.0f))) {
            setCursorMode(app, CursorMode::Look);
        }
        ImGui::SameLine();
        if (accentButton("Move (M)", app.cursorMode == CursorMode::Move, ImVec4(0.75f, 0.45f, 0.08f, 1.0f))) {
            setCursorMode(app, CursorMode::Move);
        }
        ImGui::SameLine();
        if (accentButton("Draw Wall", app.cursorMode == CursorMode::DrawWall, ImVec4(0.10f, 0.62f, 0.42f, 1.0f))) {
            if (app.cursorMode == CursorMode::DrawWall) {
                setCursorMode(app, CursorMode::Look);
            } else {
                setCursorMode(app, CursorMode::DrawWall);
            }
        }
        ImGui::SameLine();
        if (ImGui::Button(app.drawerVisible ? "Hide Panel" : "Show Panel")) {
            app.drawerVisible = !app.drawerVisible;
        }
        ImGui::SameLine();
        if (ImGui::Button("Hide HUD (H)")) {
            app.hudVisible = false;
        }
    }
    ImGui::End();

    // 4. Right Inspector Drawer ("Scene & Lighting")
    if (app.drawerVisible) {
        float topY = 58.0f;
        float maxH = std::max(240.0f, static_cast<float>(app.winHeight) - topY - 68.0f);
        ImGui::SetNextWindowPos(ImVec2(static_cast<float>(app.winWidth) - drawerW - pad, topY), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(drawerW, maxH), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.88f);

        if (ImGui::Begin("Scene & Lighting##Drawer", nullptr,
                ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse)) {
            if (accentButton("Upload Mesh (.obj / .glb / .gltf)", false, ImVec4(0, 0, 0, 0), ImVec2(-1, 28))) {
                std::string path;
                if (openModelDialog(app.hwnd, path)) {
                    importModelFile(app, path);
                }
            }
            ImGui::TextDisabled("Tip: drag-and-drop .obj / .glb / .gltf onto the window.");

            // --- QUALITY & RADIANCE GI ---
            if (ImGui::CollapsingHeader("Quality & Radiance GI", ImGuiTreeNodeFlags_DefaultOpen)) {
                float bw = (ImGui::GetContentRegionAvail().x - 18.0f) * 0.25f;
                const char* qNames[4] = {"Low", "Medium", "High", "Ultra"};
                for (int q = 0; q < 4; q++) {
                    if (q > 0) ImGui::SameLine();
                    if (accentButton(qNames[q], static_cast<int>(app.opts.quality) == q, ImVec4(0.12f, 0.50f, 0.78f, 1.0f), ImVec2(bw, 0))) {
                        app.opts.quality = static_cast<QualityPreset>(q);
                        app.renderer.invalidateCascades();
                    }
                }

                ImGui::Spacing();
                ImGui::TextDisabled("GI Method");
                {
                    float gmw = (ImGui::GetContentRegionAvail().x - 6.0f) * 0.5f;
                    if (accentButton("Surface + DDGI", app.opts.giMethod == GiMethod::Default, ImVec4(0.14f, 0.65f, 0.78f, 1.0f), ImVec2(gmw, 0))) {
                        app.opts.giMethod = GiMethod::Default;
                        app.renderer.invalidateCascades();
                        if (app.opts.lightingMode == LightingMode::Baked) {
                            triggerBake(app);
                        }
                    }
                    ImGui::SameLine();
                    if (accentButton("3D Cascades", app.opts.giMethod == GiMethod::Cascades3d, ImVec4(0.14f, 0.65f, 0.78f, 1.0f), ImVec2(gmw, 0))) {
                        app.opts.giMethod = GiMethod::Cascades3d;
                        app.renderer.invalidateCascades();
                        if (app.opts.lightingMode == LightingMode::Baked) {
                            triggerBake(app);
                        }
                    }
                }

                ImGui::Spacing();
                ImGui::TextDisabled("Lighting Mode");
                float mw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                if (accentButton("Live", app.opts.lightingMode == LightingMode::Live, ImVec4(0.10f, 0.56f, 0.36f, 1.0f), ImVec2(mw, 0))) {
                    app.opts.lightingMode = LightingMode::Live;
                    app.bakeStale = false;
                }
                ImGui::SameLine();
                if (accentButton("Every N", app.opts.lightingMode == LightingMode::Interval, ImVec4(0.68f, 0.48f, 0.10f, 1.0f), ImVec2(mw, 0))) {
                    app.opts.lightingMode = LightingMode::Interval;
                    app.bakeStale = false;
                }
                ImGui::SameLine();
                if (accentButton("Baked", app.opts.lightingMode == LightingMode::Baked, ImVec4(0.18f, 0.45f, 0.78f, 1.0f), ImVec2(mw, 0))) {
                    triggerBake(app);
                }

                if (app.opts.lightingMode == LightingMode::Interval) {
                    int iv = static_cast<int>(app.opts.intervalN);
                    if (ImGui::SliderInt("Update Every N Frames", &iv, 1, 30)) {
                        app.opts.intervalN = static_cast<uint32_t>(std::max(1, iv));
                    }
                }

                if (app.opts.lightingMode == LightingMode::Baked) {
                    ImGui::TextDisabled("Bake Multi-Bounce Passes:");
                    const uint32_t passChoices[4] = {1u, 8u, 12u, 24u};
                    float pw = (ImGui::GetContentRegionAvail().x - 18.0f) * 0.25f;
                    for (int i = 0; i < 4; i++) {
                        if (i > 0) ImGui::SameLine();
                        char pbuf[16];
                        std::snprintf(pbuf, sizeof(pbuf), "%ux", passChoices[i]);
                        if (accentButton(pbuf, app.bakePasses == passChoices[i], ImVec4(0.22f, 0.50f, 0.80f, 1.0f), ImVec2(pw, 0))) {
                            app.bakePasses = passChoices[i];
                        }
                    }
                    const char* bakeLabel = app.bakeStale ? "Update Baked Lighting (B) [STALE]" : "Re-Bake Lighting (B)";
                    if (accentButton(bakeLabel, true, app.bakeStale ? ImVec4(0.78f, 0.42f, 0.10f, 1.0f) : ImVec4(0.15f, 0.45f, 0.76f, 1.0f), ImVec2(-1, 26))) {
                        triggerBake(app);
                    }
                }

                ImGui::Spacing();
                if (ImGui::Checkbox("Temporal AA (TAA)", &app.opts.taaEnabled)) {
                    app.renderer.resetHistory();
                }
                ImGui::Checkbox("Soft Shadows", &app.opts.softShadows);
                ImGui::Checkbox("Screen-Space AO (SSAO)", &app.opts.ssaoEnabled);
                if (app.opts.ssaoEnabled) {
                    ImGui::SliderFloat("SSAO Intensity", &app.opts.ssaoIntensity, 0.10f, 2.00f, "%.2f");
                }
                if (ImGui::Checkbox("Rasterizer Only (Keep GI)", &app.opts.rasterOnly)) {
                    app.renderer.resetHistory();
                }

                ImGui::TextDisabled("Shadow Map Resolution (%ux%u)", app.opts.shadowResolution, app.opts.shadowResolution);
                {
                    const uint32_t resChoices[4] = {256u, 512u, 1024u, 2048u};
                    float rw = (ImGui::GetContentRegionAvail().x - 18.0f) * 0.25f;
                    for (int i = 0; i < 4; i++) {
                        if (i > 0) ImGui::SameLine();
                        char rbuf[16];
                        std::snprintf(rbuf, sizeof(rbuf), "%u", resChoices[i]);
                        if (accentButton(rbuf, app.opts.shadowResolution == resChoices[i], ImVec4(0.75f, 0.52f, 0.12f, 1.0f), ImVec2(rw, 0))) {
                            app.opts.shadowResolution = resChoices[i];
                        }
                    }
                }

                ImGui::Checkbox("Debug Cascade Bounds (G)", &app.opts.debugCascadeBounds);
                ImGui::Checkbox("Debug DDGI Probe Grid (V)", &app.opts.debugProbeGrid);
                if (app.opts.debugProbeGrid) {
                    ImGui::Indent(10.0f);
                    float pw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                    const char* modeLabels[3] = {"SH GI##dbg", "Validity##dbg", "Distance##dbg"};
                    for (int m = 0; m < 3; m++) {
                        if (m > 0) ImGui::SameLine();
                        bool active = static_cast<int>(app.opts.debugProbeMode) == m;
                        if (accentButton(modeLabels[m], active, ImVec4(0.14f, 0.72f, 0.42f, 1.0f), ImVec2(pw, 0))) {
                            app.opts.debugProbeMode = static_cast<DebugProbeMode>(m);
                        }
                    }
                    ImGui::SliderFloat("Probe Size", &app.opts.debugProbeScale, 0.25f, 2.0f, "%.2fx");
                    ImGui::Checkbox("Hide Invalid Probes", &app.opts.debugProbeHideInvalid);
                    ImGui::Unindent(10.0f);
                }

                // Radiance Volume Sub-panel
                if (ImGui::TreeNode("Radiance Volume")) {
                    if (ImGui::Button("Fit Room")) {
                        app.opts.radianceVolume = createDefaultRadianceVolume(app.opts.walls, app.opts.roomScale);
                        markSceneDirty(app);
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("2.5x Out")) {
                        app.opts.radianceVolume.size = app.opts.radianceVolume.size * 2.5f;
                        markSceneDirty(app);
                    }
                    float S = std::max(0.25f, app.opts.roomScale);
                    bool rvChanged = false;
                    rvChanged |= ImGui::SliderFloat3("Origin XYZ", &app.opts.radianceVolume.origin.x, -3.0f * S, 4.0f * S, "%.2f");
                    rvChanged |= ImGui::SliderFloat3("Size WHD", &app.opts.radianceVolume.size.x, 0.25f * S, 12.0f * S, "%.2f");
                    if (rvChanged) markSceneDirty(app);
                    ImGui::TreePop();
                }
            }

            // --- IMAGE-BASED LIGHTING (IBL) ---
            if (ImGui::CollapsingHeader("Image-Based Lighting (IBL)", ImGuiTreeNodeFlags_DefaultOpen)) {
                if (ImGui::Checkbox("Enable IBL", &app.opts.ibl.enabled)) {
                    markSceneDirty(app, true);
                }
                if (app.opts.ibl.enabled) {
                    float iw = (ImGui::GetContentRegionAvail().x - 6.0f) * 0.5f;
                    if (accentButton("Procedural Sky##IBL", app.opts.ibl.preset == IblPreset::Procedural, ImVec4(0.16f, 0.55f, 0.85f, 1.0f), ImVec2(iw, 0))) {
                        app.opts.ibl.preset = IblPreset::Procedural;
                        app.opts.ibl.texId = -1;
                        markSceneDirty(app, true);
                    }
                    const IblPreset presetEnums[4] = {IblPreset::Studio, IblPreset::Cathedral, IblPreset::Neon, IblPreset::Sunset};
                    for (int i = 0; i < 4; i++) {
                        if ((i + 1) % 2 != 0) ImGui::SameLine();
                        const auto& p = kIblTexturePresets[i];
                        bool active = (app.opts.ibl.preset == presetEnums[i] && app.opts.ibl.texId == p.layer);
                        if (accentButton(p.label, active, ImVec4(0.16f, 0.55f, 0.85f, 1.0f), ImVec2(iw, 0))) {
                            app.opts.ibl.preset = presetEnums[i];
                            app.opts.ibl.texId = p.layer;
                            markSceneDirty(app, true);
                        }
                    }
                    if (app.customIblTexId >= 0) {
                        ImGui::SameLine();
                        std::string clabel = (app.customIblName.empty() ? "Custom HDRI" : app.customIblName) + "##CustomIBL";
                        bool active = (app.opts.ibl.preset == IblPreset::Custom && app.opts.ibl.texId == app.customIblTexId);
                        if (accentButton(clabel.c_str(), active, ImVec4(0.16f, 0.55f, 0.85f, 1.0f), ImVec2(iw, 0))) {
                            app.opts.ibl.preset = IblPreset::Custom;
                            app.opts.ibl.texId = app.customIblTexId;
                            markSceneDirty(app, true);
                        }
                    }

                    if (ImGui::Button("Upload Panorama Image##IBL", ImVec2(-1, 0))) {
                        std::string path;
                        if (openImageDialog(app.hwnd, path)) {
                            int32_t newTexId = -1;
                            std::string imgErr;
                            if (loadImageFileToPbrAtlas(app, path, newTexId, imgErr)) {
                                app.customIblTexId = newTexId;
                                app.customIblName = std::filesystem::path(path).filename().string();
                                app.opts.ibl.enabled = true;
                                app.opts.ibl.preset = IblPreset::Custom;
                                app.opts.ibl.texId = newTexId;
                                markSceneDirty(app, true);
                                app.statusBanner = "Loaded IBL: " + app.customIblName;
                                app.statusTimer = 4.0f;
                            } else {
                                app.statusBanner = "IBL Image Error: " + imgErr;
                                app.statusTimer = 5.0f;
                            }
                        }
                    }

                    bool iblDirty = false;
                    iblDirty |= ImGui::SliderFloat("IBL Intensity", &app.opts.ibl.intensity, 0.0f, 3.0f, "%.2f");
                    iblDirty |= ImGui::SliderFloat("IBL Rotation", &app.opts.ibl.rotationDeg, 0.0f, 360.0f, "%.0f deg");
                    iblDirty |= ImGui::SliderFloat("Diffuse Ambient", &app.opts.ibl.diffuseWeight, 0.0f, 1.5f, "%.2f");
                    if (iblDirty) markSceneDirty(app, true);

                    if (ImGui::Checkbox("Show Environment Skybox", &app.opts.ibl.showBackground)) {
                        app.renderer.resetHistory();
                    }
                }
            }

            // --- VOLUMETRIC FOG ---
            if (ImGui::CollapsingHeader("Volumetric Fog")) {
                if (ImGui::Checkbox("Enable Volumetric Fog", &app.opts.volumetric.enabled)) {
                    if (app.opts.volumetric.enabled && app.lights.empty()) {
                        addLightOfType(app, LightType::Spot);
                    }
                }
                if (ImGui::Button("Moody Rays")) {
                    app.opts.volumetric.enabled = true;
                    app.opts.volumetric.density = 0.65f;
                    app.opts.volumetric.anisotropy = 0.72f;
                    app.opts.volumetric.intensity = 2.0f;
                    app.opts.volumetric.maxDistance = 8.0f;
                    if (app.lights.empty()) addLightOfType(app, LightType::Spot);
                }
                ImGui::SameLine();
                if (ImGui::Button("Subtle Haze")) {
                    app.opts.volumetric.enabled = true;
                    app.opts.volumetric.density = 0.22f;
                    app.opts.volumetric.anisotropy = 0.45f;
                    app.opts.volumetric.intensity = 1.0f;
                    app.opts.volumetric.maxDistance = 6.0f;
                    if (app.lights.empty()) addLightOfType(app, LightType::Spot);
                }
                ImGui::SliderFloat("Density", &app.opts.volumetric.density, 0.0f, 3.0f, "%.2f");
                ImGui::SliderFloat("Scatter (g)", &app.opts.volumetric.anisotropy, -0.30f, 0.90f, "%.2f");
                ImGui::SliderFloat("Beam Intensity", &app.opts.volumetric.intensity, 0.2f, 4.0f, "%.2f");
                ImGui::SliderFloat("Max Range", &app.opts.volumetric.maxDistance, 1.0f, 20.0f, "%.1f");
            }

            // --- SCENE SCALE & WORLD ---
            if (ImGui::CollapsingHeader("Scene Scale & World")) {
                const float scales[4] = {1.0f, 2.0f, 4.0f, 8.0f};
                float sw = (ImGui::GetContentRegionAvail().x - 18.0f) * 0.25f;
                for (int i = 0; i < 4; i++) {
                    if (i > 0) ImGui::SameLine();
                    char buf[16];
                    std::snprintf(buf, sizeof(buf), "%.0fx", scales[i]);
                    if (accentButton(buf, std::abs(app.opts.roomScale - scales[i]) < 0.05f, ImVec4(0.12f, 0.48f, 0.75f, 1.0f), ImVec2(sw, 0))) {
                        changeRoomScale(app, scales[i]);
                    }
                }
                float rs = app.opts.roomScale;
                if (ImGui::SliderFloat("Room Scale", &rs, 0.5f, 10.0f, "%.2fx")) {
                    changeRoomScale(app, rs);
                }

                if (ImGui::Checkbox("Show Room Walls (Off = Open World)", &app.opts.showRoom)) {
                    if (app.opts.showRoom) app.activeHouseName.clear();
                    markSceneDirty(app);
                }
                ImGui::SliderFloat("Camera Fly Speed", &app.flySpeed, 0.2f, 5.0f, "%.2f");

                if (app.opts.showRoom && ImGui::TreeNodeEx("Studio Customization", ImGuiTreeNodeFlags_DefaultOpen)) {
                    float cw3 = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                    if (ImGui::Button("+ Wall##Std", ImVec2(cw3, 0))) spawnWallBox(app);
                    ImGui::SameLine();
                    if (accentButton(app.cursorMode == CursorMode::DrawWall ? "Drawing##Std" : "Draw##Std",
                                     app.cursorMode == CursorMode::DrawWall, ImVec4(0.10f, 0.62f, 0.42f, 1.0f), ImVec2(cw3, 0))) {
                        setCursorMode(app, app.cursorMode == CursorMode::DrawWall ? CursorMode::Look : CursorMode::DrawWall);
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Convert All##Std", ImVec2(cw3, 0))) {
                        convertAllStudioSurfaces(app);
                    }
                    if (ImGui::Button("Reset Studio Walls##Std", ImVec2(-1, 0))) {
                        app.opts.walls = RoomWallsState{};
                        app.opts.studioMask = 0u;
                        std::vector<SceneMesh> kept;
                        for (auto& pm : app.meshes) {
                            if (pm.id.rfind("studio-conv-", 0) != 0) kept.push_back(std::move(pm));
                        }
                        if (kept.size() != app.meshes.size()) {
                            app.meshes = std::move(kept);
                            app.selectedMesh = -1;
                            app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
                        }
                        markSceneDirty(app);
                    }

                    struct StudioRow { const char* id; const char* label; uint32_t bit; float* ptr; float mn; float mx; };
                    StudioRow rows[7] = {
                        {"xMin",  "Left X-",  2u, &app.opts.walls.xMin,  -2.0f, 0.35f},
                        {"xMax",  "Right X+", 3u, &app.opts.walls.xMax,   0.65f, 3.0f},
                        {"zMin",  "Back Z-",  4u, &app.opts.walls.zMin,  -2.0f, 0.30f},
                        {"zMax",  "Front Z+", 5u, &app.opts.walls.zMax,   0.70f, 3.0f},
                        {"wallZ", "Arch Z",   6u, &app.opts.walls.wallZ, -0.2f, 1.2f},
                        {"yMin",  "Floor Y-", 0u, &app.opts.walls.yMin,  -1.0f, 0.25f},
                        {"yMax",  "Ceil Y+",  1u, &app.opts.walls.yMax,   0.40f, 2.5f},
                    };
                    bool wChanged = false;
                    for (int i = 0; i < 7; i++) {
                        StudioRow& r = rows[i];
                        bool hidden = (app.opts.studioMask & (1u << r.bit)) != 0u;
                        ImGui::PushID(r.id);
                        if (accentButton(hidden ? "Show" : "Hide", !hidden, ImVec4(0.12f, 0.54f, 0.36f, 1.0f), ImVec2(42.0f, 0))) {
                            app.opts.studioMask ^= (1u << r.bit);
                            markSceneDirty(app);
                        }
                        ImGui::SameLine();
                        ImGui::BeginDisabled(hidden);
                        ImGui::SetNextItemWidth(std::max(80.0f, ImGui::GetContentRegionAvail().x - 46.0f));
                        wChanged |= ImGui::SliderFloat(r.label, r.ptr, r.mn, r.mx, "%.2f");
                        ImGui::SameLine();
                        if (ImGui::Button("Edit", ImVec2(40.0f, 0))) {
                            convertStudioSurface(app, r.id, true);
                        }
                        ImGui::EndDisabled();
                        ImGui::PopID();
                    }
                    if (wChanged) markSceneDirty(app);
                    ImGui::TreePop();
                }
            }

            // --- HOUSE BUILDER (OPEN WORLD) ---
            if (ImGui::CollapsingHeader("House Builder (Open World)", ImGuiTreeNodeFlags_DefaultOpen)) {
                float pw3 = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                if (ImGui::Button("5-Wall House", ImVec2(pw3, 0))) applyHousePreset(app, HousePresetId::Pentagon);
                ImGui::SameLine();
                if (ImGui::Button("L-Shape", ImVec2(pw3, 0))) applyHousePreset(app, HousePresetId::LShape);
                ImGui::SameLine();
                if (ImGui::Button("U-Villa", ImVec2(pw3, 0))) applyHousePreset(app, HousePresetId::Courtyard);

                float fitW = 62.0f;
                float drawW = std::max(80.0f, ImGui::GetContentRegionAvail().x - fitW - 6.0f);
                if (accentButton(
                        app.cursorMode == CursorMode::DrawWall ? "Drawing Walls (Esc)" : "Draw Wall Chain",
                        app.cursorMode == CursorMode::DrawWall,
                        ImVec4(0.10f, 0.62f, 0.42f, 1.0f),
                        ImVec2(drawW, 0))) {
                    if (app.cursorMode == CursorMode::DrawWall) {
                        setCursorMode(app, CursorMode::Look);
                    } else {
                        setCursorMode(app, CursorMode::DrawWall);
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Fit GI##House", ImVec2(fitW, 0))) {
                    fitRadVolumeToHouse(app);
                }

                const char* opNames[3] = {"Solid##WallOp", "Door##WallOp", "Window##WallOp"};
                const WallOpeningType opVals[3] = {WallOpeningType::Solid, WallOpeningType::Door, WallOpeningType::Window};
                for (int i = 0; i < 3; i++) {
                    if (i > 0) ImGui::SameLine();
                    if (accentButton(opNames[i], app.wallOpening == opVals[i], ImVec4(0.10f, 0.56f, 0.38f, 1.0f), ImVec2(pw3, 0))) {
                        app.wallOpening = opVals[i];
                    }
                }

                float S = std::max(0.25f, app.opts.roomScale);
                float hScaled = app.wallHeight * S;
                if (ImGui::SliderFloat("Height##Wall", &hScaled, 0.35f * S, 2.0f * S, "%.2f")) {
                    app.wallHeight = hScaled / S;
                }
                float tScaled = app.wallThick * S;
                if (ImGui::SliderFloat("Thick##Wall", &tScaled, 0.03f * S, 0.25f * S, "%.2f")) {
                    app.wallThick = tScaled / S;
                }

                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("Snap");
                ImGui::SameLine();
                const float snaps[3] = {0.0f, 0.10f, 0.25f};
                const char* snapLabels[3] = {"Free##Sn", "0.1##Sn", "0.25##Sn"};
                for (int i = 0; i < 3; i++) {
                    if (i > 0) ImGui::SameLine();
                    if (accentButton(snapLabels[i], std::abs(app.wallSnap - snaps[i]) < 1e-4f, ImVec4(0.10f, 0.56f, 0.38f, 1.0f), ImVec2(40.0f, 0))) {
                        app.wallSnap = snaps[i];
                    }
                }
                ImGui::SameLine();
                ImGui::ColorEdit3("Color##WallCol", &app.wallColor.x, ImGuiColorEditFlags_NoInputs);

                float hw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                if (ImGui::Button("+ Yard##House", ImVec2(hw, 0))) addHouseGroundYard(app);
                ImGui::SameLine();
                if (ImGui::Button("+ Roof##House", ImVec2(hw, 0))) addRoofOverHouse(app);
                ImGui::SameLine();
                if (ImGui::Button("Clear##House", ImVec2(hw, 0))) clearHouseParts(app);

                // 2D Top-Down Mini Floorplan Preview
                {
                    float mapW = ImGui::GetContentRegionAvail().x;
                    float mapH = 112.0f;
                    ImVec2 pMin = ImGui::GetCursorScreenPos();
                    ImVec2 pMax(pMin.x + mapW, pMin.y + mapH);
                    ImGui::InvisibleButton("##FloorplanPreview", ImVec2(mapW, mapH));
                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    dl->AddRectFilled(pMin, pMax, IM_COL32(10, 12, 18, 235), 4.0f);
                    dl->AddRect(pMin, pMax, IM_COL32(255, 255, 255, 35), 4.0f);
                    dl->PushClipRect(pMin, pMax, true);

                    auto fps = extractWallFootprints(app.meshes);
                    float minX = -1.6f * S, maxX = 1.6f * S, minZ = -1.4f * S, maxZ = 1.4f * S;
                    for (const auto& fp : fps) {
                        minX = std::min({minX, fp.x0, fp.x1});
                        maxX = std::max({maxX, fp.x0, fp.x1});
                        minZ = std::min({minZ, fp.z0, fp.z1});
                        maxZ = std::max({maxZ, fp.z0, fp.z1});
                    }
                    float span = std::max({2.0f * S, maxX - minX, maxZ - minZ}) * 1.25f;
                    float cx = (minX + maxX) * 0.5f;
                    float cz = (minZ + maxZ) * 0.5f;
                    float scalePx = std::min(mapW, mapH) * 0.86f;
                    float midPx = pMin.x + mapW * 0.5f;
                    float midPy = pMin.y + mapH * 0.5f;
                    auto toScreen = [&](float x, float z) -> ImVec2 {
                        return ImVec2(
                            midPx + ((x - cx) / span) * scalePx,
                            midPy + ((z - cz) / span) * scalePx
                        );
                    };

                    dl->AddLine(ImVec2(midPx, pMin.y + 4), ImVec2(midPx, pMax.y - 4), IM_COL32(255, 255, 255, 18));
                    dl->AddLine(ImVec2(pMin.x + 4, midPy), ImVec2(pMax.x - 4, midPy), IM_COL32(255, 255, 255, 18));

                    std::string selId;
                    if (app.selectedMesh >= 0 && static_cast<size_t>(app.selectedMesh) < app.meshes.size()) {
                        selId = app.meshes[static_cast<size_t>(app.selectedMesh)].id;
                    }

                    for (const auto& fp : fps) {
                        if (!fp.isSlab) continue;
                        float lw = std::max(1.5f, (fp.thickness / span) * scalePx);
                        dl->AddLine(toScreen(fp.x0, fp.z0), toScreen(fp.x1, fp.z1), IM_COL32(255, 255, 255, 26), lw);
                    }
                    for (const auto& fp : fps) {
                        if (fp.isSlab) continue;
                        float lw = std::max(1.8f, (fp.thickness / span) * scalePx);
                        ImU32 col = (fp.id == selId)
                            ? IM_COL32(251, 191, 36, 255)
                            : IM_COL32(
                                static_cast<int>(std::pow(clampf(fp.color.x, 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f),
                                static_cast<int>(std::pow(clampf(fp.color.y, 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f),
                                static_cast<int>(std::pow(clampf(fp.color.z, 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f),
                                235
                            );
                        ImVec2 sp0 = toScreen(fp.x0, fp.z0);
                        ImVec2 sp1 = toScreen(fp.x1, fp.z1);
                        dl->AddLine(sp0, sp1, col, lw);

                        float segLen = std::hypot(fp.x1 - fp.x0, fp.z1 - fp.z0);
                        if (fp.opening != WallOpeningType::Solid && segLen >= fp.thickness * 2.4f) {
                            float hx = segLen * 0.5f;
                            float hy = fp.height * 0.5f;
                            float hz = fp.thickness * 0.5f;
                            float rawHalfW = (fp.opening == WallOpeningType::Door)
                                ? std::min(hx * 0.54f, std::max(hx * 0.20f, hy * 0.48f))
                                : std::min(hx * 0.56f, std::max(hx * 0.24f, hy * 0.62f));
                            float ox = std::min(rawHalfW, hx - std::max(0.02f * hy, hz * 0.55f));
                            if (ox > 0.02f * hx) {
                                float frac = ox / hx;
                                float t0 = 0.5f - frac * 0.5f;
                                float t1 = 0.5f + frac * 0.5f;
                                ImVec2 o0(sp0.x + (sp1.x - sp0.x) * t0, sp0.y + (sp1.y - sp0.y) * t0);
                                ImVec2 o1(sp0.x + (sp1.x - sp0.x) * t1, sp0.y + (sp1.y - sp0.y) * t1);
                                dl->AddLine(o0, o1, IM_COL32(10, 12, 18, 255), lw + 1.2f);
                                if (fp.opening == WallOpeningType::Window) {
                                    dl->AddLine(o0, o1, IM_COL32(56, 189, 248, 255), std::max(1.0f, lw * 0.45f));
                                }
                            }
                        }
                    }
                    if (app.cursorMode == CursorMode::DrawWall && app.hasWallChainStart && app.hasWallPreview) {
                        dl->AddLine(
                            toScreen(app.wallChainStart[0], app.wallChainStart[1]),
                            toScreen(app.wallPreviewXZ[0], app.wallPreviewXZ[1]),
                            IM_COL32(52, 211, 153, 255),
                            2.2f
                        );
                    }
                    EffectiveCamBasis cb = getEffectiveCamBasis(app);
                    ImVec2 camPt = toScreen(cb.pos.x, cb.pos.z);
                    ImVec2 camTip = toScreen(cb.pos.x + cb.forward.x * (0.35f * S), cb.pos.z + cb.forward.z * (0.35f * S));
                    dl->AddLine(camPt, camTip, IM_COL32(56, 189, 248, 235), 2.0f);
                    dl->AddCircleFilled(camPt, 3.5f, IM_COL32(34, 211, 238, 255));
                    dl->PopClipRect();
                }
            }

            // --- CURSOR DRAG AXIS ---
            if (app.cursorMode == CursorMode::Move && ImGui::CollapsingHeader("Cursor Drag Axis", ImGuiTreeNodeFlags_DefaultOpen)) {
                float aw = (ImGui::GetContentRegionAvail().x - 18.0f) * 0.25f;
                if (accentButton("View", app.dragAxis == DragAxis::View, ImVec4(0.20f, 0.52f, 0.78f, 1.0f), ImVec2(aw, 0))) app.dragAxis = DragAxis::View;
                ImGui::SameLine();
                if (accentButton("X", app.dragAxis == DragAxis::X, ImVec4(0.75f, 0.22f, 0.22f, 1.0f), ImVec2(aw, 0))) app.dragAxis = DragAxis::X;
                ImGui::SameLine();
                if (accentButton("Y", app.dragAxis == DragAxis::Y, ImVec4(0.20f, 0.65f, 0.32f, 1.0f), ImVec2(aw, 0))) app.dragAxis = DragAxis::Y;
                ImGui::SameLine();
                if (accentButton("Z", app.dragAxis == DragAxis::Z, ImVec4(0.22f, 0.45f, 0.85f, 1.0f), ImVec2(aw, 0))) app.dragAxis = DragAxis::Z;
                ImGui::TextDisabled("LMB drag mesh/light/wall; Scroll adjusts depth.");
            }

            // --- LIGHTS SECTION ---
            if (ImGui::CollapsingHeader("Lights", ImGuiTreeNodeFlags_DefaultOpen)) {
                float lw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                if (ImGui::Button("+Spot", ImVec2(lw, 0))) addLightOfType(app, LightType::Spot);
                ImGui::SameLine();
                if (ImGui::Button("+Point", ImVec2(lw, 0))) addLightOfType(app, LightType::Point);
                ImGui::SameLine();
                if (ImGui::Button("+Dir", ImVec2(lw, 0))) addLightOfType(app, LightType::Directional);

                if (ImGui::Button("+Rect", ImVec2(lw, 0))) addLightOfType(app, LightType::Rect);
                ImGui::SameLine();
                if (ImGui::Button("+Torus", ImVec2(lw, 0))) addLightOfType(app, LightType::Torus);
                ImGui::SameLine();
                if (ImGui::Button("+Tube", ImVec2(lw, 0))) addLightOfType(app, LightType::Tube);

                if (app.lights.empty()) {
                    ImGui::TextDisabled("No user lights yet.");
                } else {
                    if (ImGui::BeginChild("##LightList", ImVec2(0, 110), true)) {
                        for (size_t i = 0; i < app.lights.size(); i++) {
                            SceneLight& l = app.lights[i];
                            ImGui::PushID(static_cast<int>(i));
                            bool en = l.enabled;
                            if (ImGui::Checkbox("##en", &en)) {
                                l.enabled = en;
                                app.renderer.syncLights(app.dev, app.lights);
                                markSceneDirty(app);
                            }
                            ImGui::SameLine();
                            const char* tag = (l.type == LightType::Spot) ? "[SPOT]"
                                : (l.type == LightType::Point) ? "[PT]"
                                : (l.type == LightType::Directional) ? "[DIR]"
                                : (l.type == LightType::Rect) ? "[RECT]"
                                : (l.type == LightType::Torus) ? "[TOR]" : "[TUBE]";
                            char label[128];
                            std::snprintf(label, sizeof(label), "%s %s", tag, l.name.c_str());
                            if (ImGui::Selectable(label, static_cast<int32_t>(i) == app.selectedLight)) {
                                app.selectedLight = static_cast<int32_t>(i);
                                app.selectedMesh = -1;
                            }
                            ImGui::PopID();
                        }
                    }
                    ImGui::EndChild();
                }

                if (app.selectedLight >= 0 && static_cast<size_t>(app.selectedLight) < app.lights.size()) {
                    SceneLight& l = app.lights[static_cast<size_t>(app.selectedLight)];
                    ImGui::Separator();
                    ImGui::TextColored(ImVec4(0.98f, 0.80f, 0.30f, 1.0f), "Selected Light: %s", l.name.c_str());

                    bool dirty = false;
                    if (ImGui::Button("Place at Camera")) {
                        CameraBasis cb = app.cam.basis();
                        float S = std::max(0.25f, app.opts.roomScale);
                        l.pos = app.cam.pos + cb.forward * (0.35f * S);
                        directionToYawPitch(cb.forward, l.yaw, l.pitch);
                        dirty = true;
                    }
                    ImGui::SameLine();
                    if (app.selectedMesh >= 0 && static_cast<size_t>(app.selectedMesh) < app.meshes.size()) {
                        if (ImGui::Button("Aim at Mesh")) {
                            directionToYawPitch(app.meshes[static_cast<size_t>(app.selectedMesh)].pos - l.pos, l.yaw, l.pitch);
                            dirty = true;
                        }
                        ImGui::SameLine();
                    }
                    if (ImGui::Button("Delete Light")) {
                        app.lights.erase(app.lights.begin() + app.selectedLight);
                        app.selectedLight = -1;
                        app.renderer.syncLights(app.dev, app.lights);
                        markSceneDirty(app);
                    } else {
                        dirty |= ImGui::ColorEdit3("Color##L", &l.color.x);
                        dirty |= ImGui::SliderFloat("Intensity##L", &l.intensity, 0.0f, 50.0f, "%.1f");
                        if (l.type != LightType::Directional) {
                            float S = std::max(0.25f, app.opts.roomScale);
                            dirty |= ImGui::SliderFloat("Range##L", &l.range, 0.2f * S, 15.0f * S, "%.2f");
                            dirty |= ImGui::DragFloat3("Position##L", &l.pos.x, 0.01f * S, -10.0f * S, 10.0f * S, "%.2f");
                        }
                        if (l.type == LightType::Spot) {
                            dirty |= ImGui::SliderFloat("Inner Cone##L", &l.innerAngleDeg, 2.0f, 75.0f, "%.1f deg");
                            dirty |= ImGui::SliderFloat("Outer Cone##L", &l.outerAngleDeg, 5.0f, 88.0f, "%.1f deg");
                        } else if (l.type == LightType::Rect) {
                            dirty |= ImGui::SliderFloat("Width##LR", &l.width, 0.05f, 3.0f, "%.2f");
                            dirty |= ImGui::SliderFloat("Height##LR", &l.height, 0.05f, 3.0f, "%.2f");
                            dirty |= ImGui::Checkbox("Two-Sided##LR", &l.twoSided);
                        } else if (l.type == LightType::Torus) {
                            dirty |= ImGui::SliderFloat("Ring Radius##LT", &l.radius, 0.04f, 1.5f, "%.2f");
                            dirty |= ImGui::SliderFloat("Tube Radius##LT", &l.tubeRadius, 0.005f, 0.25f, "%.3f");
                        } else if (l.type == LightType::Tube) {
                            dirty |= ImGui::SliderFloat("Length##LTb", &l.length, 0.05f, 3.0f, "%.2f");
                            dirty |= ImGui::SliderFloat("Tube Radius##LTb", &l.tubeRadius, 0.005f, 0.25f, "%.3f");
                        } else if (l.type == LightType::Point) {
                            dirty |= ImGui::SliderFloat("Orb Radius##LP", &l.tubeRadius, 0.005f, 0.30f, "%.3f");
                        }
                        if (l.type == LightType::Spot || l.type == LightType::Rect) {
                            const bool isRect = (l.type == LightType::Rect);
                            ImGui::TextDisabled(
                                "%s: %s",
                                isRect ? "Emissive Texture (Panel)" : "Projector Map (Gobo)",
                                l.projectorTexId >= 1
                                    ? (l.projectorName.empty() ? "Custom Image" : l.projectorName.c_str())
                                    : "None"
                            );
                            float gw = (ImGui::GetContentRegionAvail().x - 6.0f) * 0.5f;
                            if (accentButton(
                                    isRect ? "None (Plain Panel)##LightTex" : "None (Plain Cone)##LightTex",
                                    l.projectorTexId < 1,
                                    ImVec4(0.75f, 0.52f, 0.12f, 1.0f),
                                    ImVec2(gw, 0))) {
                                l.projectorTexId = -1;
                                l.projectorName.clear();
                                dirty = true;
                            }
                            for (int pIdx = 0; pIdx < 5; pIdx++) {
                                if ((pIdx + 1) % 2 != 0) ImGui::SameLine();
                                const auto& gp = kProjectorPresets[pIdx];
                                if (accentButton(gp.label, l.projectorTexId == gp.layer, ImVec4(0.75f, 0.52f, 0.12f, 1.0f), ImVec2(gw, 0))) {
                                    l.projectorTexId = gp.layer;
                                    l.projectorName = gp.label;
                                    dirty = true;
                                }
                            }
                            if (ImGui::Button(
                                    isRect ? "Upload Texture Image##LightTex" : "Upload Gobo Image##LightTex",
                                    ImVec2(-1, 0))) {
                                std::string path;
                                if (openImageDialog(app.hwnd, path)) {
                                    int32_t newTexId = -1;
                                    std::string imgErr;
                                    if (loadImageFileToPbrAtlas(app, path, newTexId, imgErr)) {
                                        l.projectorTexId = newTexId;
                                        l.projectorName = std::filesystem::path(path).filename().string();
                                        dirty = true;
                                        app.statusBanner = "Loaded Light Texture: " + l.projectorName;
                                        app.statusTimer = 4.0f;
                                    } else {
                                        app.statusBanner = "Texture Error: " + imgErr;
                                        app.statusTimer = 5.0f;
                                    }
                                }
                            }
                        }
                        if (l.type != LightType::Point) {
                            dirty |= ImGui::SliderFloat("Yaw##L", &l.yaw, -kPi, kPi, "%.2f");
                            dirty |= ImGui::SliderFloat("Pitch##L", &l.pitch, -1.56f, 1.56f, "%.2f");
                        }
                        dirty |= ImGui::Checkbox("Show Light Fixture", &l.showFixture);
                        ImGui::SameLine();
                        dirty |= ImGui::Checkbox("Cast Shadows", &l.castShadows);

                        if (dirty) {
                            app.renderer.syncLights(app.dev, app.lights);
                            markSceneDirty(app);
                        }
                    }
                }
            }

            // --- MESHES SECTION ---
            if (ImGui::CollapsingHeader("Meshes", ImGuiTreeNodeFlags_DefaultOpen)) {
                float mw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                if (ImGui::Button("+Skinned", ImVec2(mw, 0))) spawnSkinnedRig(app);
                ImGui::SameLine();
                if (ImGui::Button("+Wall", ImVec2(mw, 0))) spawnWallBox(app);
                ImGui::SameLine();
                if (ImGui::Button("+Torus", ImVec2(mw, 0))) {
                    CameraBasis cb = app.cam.basis();
                    float S = std::max(0.25f, app.opts.roomScale);
                    Vec3 pos = app.cam.pos + cb.forward * (0.5f * S);
                    pos.y = 0.18f * S;
                    spawnParsedMesh(app, createProceduralTorusMesh(), pos, 0.24f * S, {0.85f, 0.62f, 0.25f}, 0.92f, 0.16f);
                }

                if (ImGui::BeginChild("##MeshList", ImVec2(0, 125), true)) {
                    for (size_t i = 0; i < app.meshes.size(); i++) {
                        SceneMesh& m = app.meshes[i];
                        ImGui::PushID(static_cast<int>(i));
                        bool vis = m.visible;
                        if (ImGui::Checkbox("##vis", &vis)) {
                            m.visible = vis;
                            app.renderer.syncSceneMeshes(app.dev, app.meshes, false);
                            markSceneDirty(app);
                        }
                        ImGui::SameLine();
                        std::string badges;
                        if (m.skinRig) badges += "[SKIN] ";
                        if (m.albedoTexIdx >= 0) badges += "[TEX] ";
                        if (m.isEmissive) badges += "[EMIT] ";
                        if (m.isMirror) badges += "[MIR] ";
                        else if (m.metallic > 0.5f) badges += "[MTL] ";
                        if (m.excludeFromRadiance) badges += "[EXCL] ";
                        if (m.isWall) badges += "[WALL] ";
                        std::string row = badges + m.name;
                        if (ImGui::Selectable(row.c_str(), static_cast<int32_t>(i) == app.selectedMesh)) {
                            app.selectedMesh = static_cast<int32_t>(i);
                            app.selectedLight = -1;
                        }
                        ImGui::PopID();
                    }
                }
                ImGui::EndChild();

                if (app.selectedMesh >= 0 && static_cast<size_t>(app.selectedMesh) < app.meshes.size()) {
                    SceneMesh& m = app.meshes[static_cast<size_t>(app.selectedMesh)];
                    ImGui::Separator();
                    ImGui::TextColored(ImVec4(0.28f, 0.85f, 0.98f, 1.0f), "Selected Mesh: %s", m.name.c_str());

                    bool dirty = false;
                    if (ImGui::Button("Delete Mesh")) {
                        app.meshes.erase(app.meshes.begin() + app.selectedMesh);
                        app.selectedMesh = -1;
                        app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
                        markSceneDirty(app);
                    } else {
                        // PBR Material Quick Presets
                        float pw = (ImGui::GetContentRegionAvail().x - 18.0f) * 0.25f;
                        if (ImGui::Button("Diffuse", ImVec2(pw, 0))) {
                            m.isMirror = false; m.metallic = 0.0f; m.roughness = 0.78f; m.clearcoat = 0.0f; dirty = true;
                        }
                        ImGui::SameLine();
                        if (ImGui::Button("Plastic", ImVec2(pw, 0))) {
                            m.isMirror = false; m.metallic = 0.0f; m.roughness = 0.22f; m.clearcoat = 0.8f; dirty = true;
                        }
                        ImGui::SameLine();
                        if (ImGui::Button("Metal", ImVec2(pw, 0))) {
                            m.isMirror = false; m.metallic = 1.0f; m.roughness = 0.18f; m.clearcoat = 0.0f; dirty = true;
                        }
                        ImGui::SameLine();
                        if (ImGui::Button("Mirror", ImVec2(pw, 0))) {
                            m.isMirror = true; m.metallic = 1.0f; m.roughness = 0.04f; m.clearcoat = 0.0f; dirty = true;
                        }

                        dirty |= ImGui::ColorEdit3("Base Color##M", &m.color.x);
                        dirty |= ImGui::Checkbox("Emissive##M", &m.isEmissive);
                        ImGui::SameLine();
                        dirty |= ImGui::Checkbox("Mirror##M", &m.isMirror);
                        dirty |= ImGui::SliderFloat("Metallic##M", &m.metallic, 0.0f, 1.0f, "%.2f");
                        dirty |= ImGui::SliderFloat("Roughness##M", &m.roughness, 0.02f, 1.0f, "%.2f");
                        dirty |= ImGui::SliderFloat("Clearcoat##M", &m.clearcoat, 0.0f, 1.0f, "%.2f");
                        if (m.isEmissive) {
                            dirty |= ImGui::SliderFloat("Emissive Power##M", &m.emissivePower, 0.1f, 30.0f, "%.1f");
                        }

                        if (m.albedoTexIdx >= 0 || m.mrTexIdx >= 0 || m.normalTexIdx >= 0 || m.emissiveTexIdx >= 0) {
                            ImGui::TextColored(
                                ImVec4(0.55f, 0.90f, 0.65f, 1.0f),
                                "Active Maps:%s%s%s%s",
                                m.albedoTexIdx >= 0 ? " Alb" : "",
                                m.mrTexIdx >= 0 ? " M/R" : "",
                                m.normalTexIdx >= 0 ? " Nrm" : "",
                                m.emissiveTexIdx >= 0 ? " Emi" : ""
                            );
                        }

                        // Skinned Skeleton Inspector
                        if (m.skinRig) {
                            const auto& rig = *m.skinRig;
                            ImGui::Separator();
                            ImGui::TextColored(
                                ImVec4(0.70f, 0.78f, 1.0f, 1.0f),
                                "Skeleton (%u joints, %zu verts, %zu capsules)",
                                rig.jointCount, rig.bindPos.size(), rig.capsules.size()
                            );
                            dirty |= ImGui::Checkbox("Capsule Shadows", &m.capsuleShadows);
                            if (m.capsuleShadows) {
                                dirty |= ImGui::SliderFloat("Shadow Softness", &m.capsuleShadowSoftness, 0.25f, 2.5f, "%.2fx");
                            }
                            if (ImGui::Button(m.animPlaying ? "Pause Clip" : "Play Clip")) {
                                m.animPlaying = !m.animPlaying;
                            }
                            if (!rig.clips.empty()) {
                                uint32_t ci = std::min(m.animClipIndex, static_cast<uint32_t>(rig.clips.size() - 1));
                                ImGui::SameLine();
                                if (ImGui::BeginCombo("##ClipSelect", rig.clips[ci].name.c_str())) {
                                    for (uint32_t k = 0; k < static_cast<uint32_t>(rig.clips.size()); k++) {
                                        if (ImGui::Selectable(rig.clips[k].name.c_str(), k == ci)) {
                                            m.animClipIndex = k;
                                            m.animLocalTime = 0.0f;
                                            if (m.bvhData) {
                                                std::vector<Mat4> mats;
                                                evaluateSkinPose(*m.skinRig, m.animLocalTime, m.animClipIndex, mats, m.skinRig->poseJointMeshMatrices);
                                                refitSkinnedMeshBvh(*m.bvhData, *m.skinRig, mats);
                                                app.renderer.queueSkinnedRefit(app.meshes, {static_cast<size_t>(app.selectedMesh)});
                                                markSceneDirty(app, false);
                                            }
                                        }
                                    }
                                    ImGui::EndCombo();
                                }
                                ImGui::SliderFloat("Clip Speed", &m.animSpeed, 0.1f, 3.0f, "%.2fx");
                                float dur = std::max(0.05f, rig.clips[ci].duration);
                                float poseT = std::fmod(m.animLocalTime, dur);
                                if (poseT < 0.0f) poseT += dur;
                                if (ImGui::SliderFloat("Pose Time", &poseT, 0.0f, dur, "%.2fs")) {
                                    m.animLocalTime = poseT;
                                    if (m.bvhData) {
                                        std::vector<Mat4> mats;
                                        evaluateSkinPose(*m.skinRig, m.animLocalTime, m.animClipIndex, mats, m.skinRig->poseJointMeshMatrices);
                                        refitSkinnedMeshBvh(*m.bvhData, *m.skinRig, mats);
                                        app.renderer.queueSkinnedRefit(app.meshes, {static_cast<size_t>(app.selectedMesh)});
                                        markSceneDirty(app, false);
                                    }
                                }
                            }
                        }

                        dirty |= ImGui::Checkbox("Exclude from Radiance GI", &m.excludeFromRadiance);
                        float S = std::max(0.25f, app.opts.roomScale);
                        bool wallDeleted = false;
                        dirty |= ImGui::DragFloat3("Position##M", &m.pos.x, 0.01f * S, -10.0f * S, 10.0f * S, "%.2f");
                        if (m.meshType == MeshType::Box) {
                            dirty |= ImGui::SliderFloat3("Half Dims##M", &m.dims.x, 0.02f * S, 3.0f * S, "%.2f");
                            if (m.isWall) {
                                float cw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                                if (accentButton("Solid##WallSelOp", m.opening == WallOpeningType::Solid, ImVec4(0.32f, 0.34f, 0.40f, 1.0f), ImVec2(cw, 0))) {
                                    carveSelectedWall(app, app.selectedMesh, WallOpeningType::Solid);
                                    dirty = false;
                                }
                                ImGui::SameLine();
                                if (accentButton("Doorway##WallSelOp", m.opening == WallOpeningType::Door, ImVec4(0.10f, 0.56f, 0.38f, 1.0f), ImVec2(cw, 0))) {
                                    carveSelectedWall(app, app.selectedMesh, WallOpeningType::Door);
                                    dirty = false;
                                }
                                ImGui::SameLine();
                                if (accentButton("Window##WallSelOp", m.opening == WallOpeningType::Window, ImVec4(0.08f, 0.48f, 0.72f, 1.0f), ImVec2(cw, 0))) {
                                    carveSelectedWall(app, app.selectedMesh, WallOpeningType::Window);
                                    dirty = false;
                                }
                                if (ImGui::Button("Remove Wall##M", ImVec2(-1, 0))) {
                                    app.meshes.erase(app.meshes.begin() + app.selectedMesh);
                                    app.selectedMesh = -1;
                                    app.renderer.syncSceneMeshes(app.dev, app.meshes, true);
                                    markSceneDirty(app);
                                    dirty = false;
                                    wallDeleted = true;
                                }
                            }
                        } else {
                            dirty |= ImGui::SliderFloat("Scale##M", &m.scale, 0.02f * S, 3.0f * S, "%.2f");
                        }
                        if (!wallDeleted && m.meshType != MeshType::Sphere) {
                            dirty |= ImGui::SliderFloat("Rot Y##M", &m.rotY, -kPi, kPi, "%.2f");
                            if (m.isWall) {
                                const float degs[4] = {-90.0f, -45.0f, 45.0f, 90.0f};
                                const char* degLabels[4] = {"-90 deg", "-45 deg", "+45 deg", "+90 deg"};
                                float rw = (ImGui::GetContentRegionAvail().x - 18.0f) * 0.25f;
                                for (int bi = 0; bi < 4; bi++) {
                                    if (bi > 0) ImGui::SameLine();
                                    if (ImGui::Button(degLabels[bi], ImVec2(rw, 0))) {
                                        m.rotY += degs[bi] * (kPi / 180.0f);
                                        dirty = true;
                                    }
                                }
                            }
                        }

                        if (!wallDeleted && dirty) {
                            app.renderer.syncSceneMeshes(app.dev, app.meshes, false);
                            markSceneDirty(app);
                        }
                    }
                }
            }
        }
        ImGui::End();
    }

    // 5. Bottom Control Bar (centered)
    ImGui::SetNextWindowPos(ImVec2(static_cast<float>(app.winWidth) * 0.5f, static_cast<float>(app.winHeight) - pad), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
    ImGui::SetNextWindowBgAlpha(0.86f);
    if (ImGui::Begin("##BottomBar", nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        for (int s = 0; s < 5; s++) {
            if (s > 0) ImGui::SameLine();
            char sb[16];
            std::snprintf(sb, sizeof(sb), "%d", s + 1);
            if (accentButton(sb, app.scene == s, ImVec4(0.14f, 0.52f, 0.80f, 1.0f), ImVec2(28, 0))) {
                app.scene = s;
                markSceneDirty(app);
            }
        }
        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();
        if (accentButton(app.paused ? "Play (P)" : "Pause (P)", app.paused, ImVec4(0.75f, 0.45f, 0.10f, 1.0f))) {
            app.paused = !app.paused;
        }
        ImGui::SameLine();
        if (ImGui::Button("<-")) {
            app.animTime = std::max(0.0f, app.animTime - 0.5f);
            markSceneDirty(app, false);
        }
        ImGui::SameLine();
        ImGui::Text("t=%.1fs", app.animTime);
        ImGui::SameLine();
        if (ImGui::Button("->")) {
            app.animTime += 0.5f;
            markSceneDirty(app, false);
        }
        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();
        if (accentButton(app.shadertoyCam ? "Cam: Orbit (Tab)" : "Cam: Free-Fly (Tab)", app.shadertoyCam, ImVec4(0.45f, 0.30f, 0.72f, 1.0f))) {
            app.shadertoyCam = !app.shadertoyCam;
            app.renderer.resetHistory();
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset (R)")) {
            app.cam.reset();
            app.renderer.resetHistory();
        }
        ImGui::SameLine();
        if (ImGui::Button("PNG")) {
            char defName[64];
            std::snprintf(defName, sizeof(defName), "providentia-scene-%d.png", app.scene + 1);
            std::string savePath;
            if (savePngDialog(app.hwnd, defName, savePath)) {
                app.screenshotPath = savePath;
                app.screenshotPending = true;
            }
        }
    }
    ImGui::End();
}

LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wParam, lParam)) {
        return TRUE;
    }

    auto* app = reinterpret_cast<AppState*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
    if (!app) return DefWindowProcA(hwnd, msg, wParam, lParam);

    switch (msg) {
        case WM_CLOSE:
            app->running = false;
            PostQuitMessage(0);
            return 0;

        case WM_SIZE: {
            UINT w = LOWORD(lParam);
            UINT h = HIWORD(lParam);
            if (w > 0 && h > 0 && wParam != SIZE_MINIMIZED) {
                app->winWidth = w;
                app->winHeight = h;
                app->resizedPending = true;
            }
            return 0;
        }

        case WM_DROPFILES: {
            HDROP hDrop = reinterpret_cast<HDROP>(wParam);
            UINT count = DragQueryFileA(hDrop, 0xFFFFFFFFu, nullptr, 0);
            for (UINT i = 0; i < count; i++) {
                char buf[MAX_PATH]{};
                if (DragQueryFileA(hDrop, i, buf, MAX_PATH) > 0) {
                    importModelFile(*app, buf);
                }
            }
            DragFinish(hDrop);
            return 0;
        }

        case WM_RBUTTONDOWN:
            if (ImGui::GetIO().WantCaptureMouse) return 0;
            if (app->cursorMode == CursorMode::DrawWall && app->hasWallChainStart) {
                app->hasWallChainOrigin = false;
                app->hasWallChainStart = false;
                return 0;
            }
            app->rmbDown = true;
            GetCursorPos(&app->lastMouse);
            SetCapture(hwnd);
            return 0;

        case WM_RBUTTONUP:
            if (app->rmbDown) {
                app->rmbDown = false;
                ReleaseCapture();
            }
            return 0;

        case WM_LBUTTONDOWN: {
            if (ImGui::GetIO().WantCaptureMouse) return 0;
            float px = static_cast<float>(GET_X_LPARAM(lParam));
            float py = static_cast<float>(GET_Y_LPARAM(lParam));
            EffectiveCamBasis cb = getEffectiveCamBasis(*app);

            if (app->cursorMode == CursorMode::DrawWall) {
                float S = std::max(0.25f, app->opts.roomScale);
                float floorY = app->opts.showRoom ? app->opts.walls.yMin * S : 0.0f;
                float drawH = app->opts.showRoom
                    ? std::max(0.08f * S, (app->opts.walls.yMax - app->opts.walls.yMin) * S)
                    : app->wallHeight * S;
                Vec3 ro, rd;
                screenPixelToRay(cb, px, py, static_cast<float>(app->winWidth), static_cast<float>(app->winHeight), ro, rd);
                if (std::abs(rd.y) > 1e-4f) {
                    float t = (floorY - ro.y) / rd.y;
                    if (t > 0.02f && t < 150.0f * S) {
                        float rawX = ro.x + rd.x * t;
                        float rawZ = ro.z + rd.z * t;
                        std::vector<std::array<float, 2>> extras;
                        if (app->hasWallChainOrigin) extras.push_back(app->wallChainOrigin);
                        if (app->hasWallChainStart) extras.push_back(app->wallChainStart);
                        float sx = rawX, sz = rawZ;
                        snapFloorPoint(rawX, rawZ, app->meshes, extras, app->wallSnap * S, 0.14f * S, sx, sz);

                        if (!app->hasWallChainStart) {
                            app->wallChainOrigin = {sx, sz};
                            app->wallChainStart = {sx, sz};
                            app->hasWallChainOrigin = true;
                            app->hasWallChainStart = true;
                        } else {
                            float segLen = std::hypot(sx - app->wallChainStart[0], sz - app->wallChainStart[1]);
                            if (segLen < 0.04f * S) {
                                app->hasWallChainOrigin = false;
                                app->hasWallChainStart = false;
                            } else {
                                WallSegmentOptions wopts{};
                                wopts.floorY = floorY;
                                wopts.height = drawH;
                                wopts.thickness = app->wallThick * S;
                                wopts.color = {
                                    std::pow(clampf(app->wallColor.x, 0.0f, 1.0f), 2.2f),
                                    std::pow(clampf(app->wallColor.y, 0.0f, 1.0f), 2.2f),
                                    std::pow(clampf(app->wallColor.z, 0.0f, 1.0f), 2.2f),
                                };
                                wopts.roughness = app->opts.showRoom ? 0.9f : 0.78f;
                                wopts.opening = app->wallOpening;
                                wopts.miterExtend = true;
                                int wallNum = 1;
                                for (const auto& m : app->meshes) {
                                    if (m.meshType == MeshType::Box && m.isWall) wallNum++;
                                }
                                std::string prefix = "house-draw-" + std::to_string(app->nextMeshIdx++);
                                std::vector<SceneMesh> parts = buildWallSegmentMeshes(
                                    app->wallChainStart[0], app->wallChainStart[1], sx, sz,
                                    wopts, prefix, "Wall " + std::to_string(wallNum)
                                );
                                if (!parts.empty()) {
                                    int32_t firstAdded = static_cast<int32_t>(app->meshes.size());
                                    for (auto& p : parts) app->meshes.push_back(std::move(p));
                                    app->selectedMesh = firstAdded;
                                    app->selectedLight = -1;
                                    app->renderer.syncSceneMeshes(app->dev, app->meshes, true);
                                    markSceneDirty(*app);
                                }
                                bool closedLoop = app->hasWallChainOrigin &&
                                    std::hypot(sx - app->wallChainOrigin[0], sz - app->wallChainOrigin[1]) < 0.04f * S;
                                if (closedLoop) {
                                    app->hasWallChainOrigin = false;
                                    app->hasWallChainStart = false;
                                } else {
                                    app->wallChainStart = {sx, sz};
                                }
                            }
                        }
                    }
                }
                return 0;
            }

            if (app->cursorMode == CursorMode::Look) {
                // In Look mode, left drag also rotates or picks on click
                Vec3 ro, rd;
                screenPixelToRay(cb, px, py, static_cast<float>(app->winWidth), static_cast<float>(app->winHeight), ro, rd);
                MeshRaycastHit mh = raycastMeshes(app->meshes, ro, rd);
                app->selectedMesh = mh.hit ? mh.meshIndex : -1;
                if (mh.hit) app->selectedLight = -1;
                return 0;
            }

            // Move mode: test 1) Light gizmos -> 2) Meshes -> 3) Room walls
            int32_t lightHit = pickLightGizmo(*app, cb, px, py);
            if (lightHit >= 0) {
                app->selectedLight = lightHit;
                app->selectedMesh = -1;
                SceneLight& l = app->lights[static_cast<size_t>(lightHit)];
                if (l.type != LightType::Directional) {
                    app->drag.kind = DragKind::Light;
                    app->drag.index = lightHit;
                    app->drag.startObjPos = l.pos;
                    app->drag.wheelDist = 0.0f;
                    initDragPlane(*app, cb, l.pos, app->drag.planeNormal);
                    Vec3 ro, rd, hitPt;
                    screenPixelToRay(cb, px, py, static_cast<float>(app->winWidth), static_cast<float>(app->winHeight), ro, rd);
                    if (rayPlaneHit(ro, rd, app->drag.planeOrigin, app->drag.planeNormal, hitPt)) {
                        app->drag.grabOffset = l.pos - hitPt;
                    } else {
                        app->drag.grabOffset = {0, 0, 0};
                    }
                    SetCapture(hwnd);
                }
                return 0;
            }

            Vec3 ro, rd;
            screenPixelToRay(cb, px, py, static_cast<float>(app->winWidth), static_cast<float>(app->winHeight), ro, rd);
            MeshRaycastHit mh = raycastMeshes(app->meshes, ro, rd);
            if (mh.hit) {
                app->selectedMesh = mh.meshIndex;
                app->selectedLight = -1;
                const SceneMesh& m = app->meshes[static_cast<size_t>(mh.meshIndex)];
                app->drag.kind = DragKind::Mesh;
                app->drag.index = mh.meshIndex;
                app->drag.startObjPos = m.pos;
                app->drag.wheelDist = 0.0f;
                initDragPlane(*app, cb, mh.point, app->drag.planeNormal);
                app->drag.grabOffset = m.pos - mh.point;
                SetCapture(hwnd);
                return 0;
            }

            if (app->opts.showRoom) {
                WallRaycastHit wh = raycastRoomWalls(app->opts.walls, app->opts.roomScale, app->scene, ro, rd, app->opts.studioMask);
                if (wh.hit) {
                    app->selectedMesh = -1;
                    app->selectedLight = -1;
                    app->drag.kind = DragKind::Wall;
                    app->drag.wallId = wh.wallId;
                    app->drag.wheelDist = 0.0f;
                    const auto& w = app->opts.walls;
                    DragAxis wallAxis = DragAxis::Z;
                    if (wh.wallId == "left")       { app->drag.startWallVal = w.xMin; wallAxis = DragAxis::X; }
                    else if (wh.wallId == "right") { app->drag.startWallVal = w.xMax; wallAxis = DragAxis::X; }
                    else if (wh.wallId == "floor") { app->drag.startWallVal = w.yMin; wallAxis = DragAxis::Y; }
                    else if (wh.wallId == "ceil")  { app->drag.startWallVal = w.yMax; wallAxis = DragAxis::Y; }
                    else if (wh.wallId == "back")  { app->drag.startWallVal = w.zMin; wallAxis = DragAxis::Z; }
                    else if (wh.wallId == "front") { app->drag.startWallVal = w.zMax; wallAxis = DragAxis::Z; }
                    else                           { app->drag.startWallVal = w.wallZ; wallAxis = DragAxis::Z; }
                    DragAxis savedAxis = app->dragAxis;
                    app->dragAxis = wallAxis;
                    initDragPlane(*app, cb, wh.point, app->drag.planeNormal);
                    app->dragAxis = savedAxis;
                    app->drag.grabOffset = wh.point;
                    SetCapture(hwnd);
                    return 0;
                }
            }

            app->selectedMesh = -1;
            app->selectedLight = -1;
            return 0;
        }

        case WM_LBUTTONUP:
            if (app->drag.kind != DragKind::None) {
                app->drag.kind = DragKind::None;
                ReleaseCapture();
            }
            return 0;

        case WM_MOUSEWHEEL: {
            if (ImGui::GetIO().WantCaptureMouse) return 0;
            short zDelta = GET_WHEEL_DELTA_WPARAM(wParam);
            float steps = static_cast<float>(zDelta) / 120.0f;
            float S = std::max(0.25f, app->opts.roomScale);
            if (app->drag.kind == DragKind::Mesh && app->drag.index >= 0 && static_cast<size_t>(app->drag.index) < app->meshes.size()) {
                EffectiveCamBasis cb = getEffectiveCamBasis(*app);
                float d = steps * 0.08f * S;
                app->drag.wheelDist += d;
                app->meshes[static_cast<size_t>(app->drag.index)].pos = app->meshes[static_cast<size_t>(app->drag.index)].pos + cb.forward * d;
                app->renderer.syncSceneMeshes(app->dev, app->meshes, false);
                markSceneDirty(*app);
            } else if (app->drag.kind == DragKind::Light && app->drag.index >= 0 && static_cast<size_t>(app->drag.index) < app->lights.size()) {
                EffectiveCamBasis cb = getEffectiveCamBasis(*app);
                float d = steps * 0.08f * S;
                app->drag.wheelDist += d;
                app->lights[static_cast<size_t>(app->drag.index)].pos = app->lights[static_cast<size_t>(app->drag.index)].pos + cb.forward * d;
                app->renderer.syncLights(app->dev, app->lights);
                markSceneDirty(*app);
            } else {
                app->flySpeed = clampf(app->flySpeed * std::pow(1.12f, steps), 0.2f, 5.0f);
            }
            return 0;
        }

        case WM_MOUSEMOVE: {
            float px = static_cast<float>(GET_X_LPARAM(lParam));
            float py = static_cast<float>(GET_Y_LPARAM(lParam));

            if (app->rmbDown) {
                POINT cur{};
                GetCursorPos(&cur);
                float dx = static_cast<float>(cur.x - app->lastMouse.x);
                float dy = static_cast<float>(cur.y - app->lastMouse.y);
                if (std::abs(dx) > 0.0f || std::abs(dy) > 0.0f) {
                    app->cam.rotate(dx, dy);
                }
                app->lastMouse = cur;
                return 0;
            }

            EffectiveCamBasis cb = getEffectiveCamBasis(*app);
            if (app->drag.kind != DragKind::None) {
                Vec3 ro, rd, hitPt;
                screenPixelToRay(cb, px, py, static_cast<float>(app->winWidth), static_cast<float>(app->winHeight), ro, rd);
                if (rayPlaneHit(ro, rd, app->drag.planeOrigin, app->drag.planeNormal, hitPt)) {
                    if (app->drag.kind == DragKind::Mesh && app->drag.index >= 0 && static_cast<size_t>(app->drag.index) < app->meshes.size()) {
                        Vec3 rawTarget = hitPt + app->drag.grabOffset;
                        Vec3 delta = constrainDelta(app->dragAxis, rawTarget - app->drag.startObjPos);
                        app->meshes[static_cast<size_t>(app->drag.index)].pos =
                            app->drag.startObjPos + delta + cb.forward * app->drag.wheelDist;
                        app->renderer.syncSceneMeshes(app->dev, app->meshes, false);
                        markSceneDirty(*app);
                    } else if (app->drag.kind == DragKind::Light && app->drag.index >= 0 && static_cast<size_t>(app->drag.index) < app->lights.size()) {
                        Vec3 rawTarget = hitPt + app->drag.grabOffset;
                        Vec3 delta = constrainDelta(app->dragAxis, rawTarget - app->drag.startObjPos);
                        app->lights[static_cast<size_t>(app->drag.index)].pos =
                            app->drag.startObjPos + delta + cb.forward * app->drag.wheelDist;
                        app->renderer.syncLights(app->dev, app->lights);
                        markSceneDirty(*app);
                    } else if (app->drag.kind == DragKind::Wall) {
                        float S = std::max(0.25f, app->opts.roomScale);
                        Vec3 delta = (hitPt - app->drag.grabOffset) / S;
                        auto& w = app->opts.walls;
                        if (app->drag.wallId == "left")       w.xMin = clampf(app->drag.startWallVal + delta.x, -2.0f, 0.35f);
                        else if (app->drag.wallId == "right") w.xMax = clampf(app->drag.startWallVal + delta.x, 0.65f, 3.0f);
                        else if (app->drag.wallId == "floor") w.yMin = clampf(app->drag.startWallVal + delta.y, -1.0f, 0.25f);
                        else if (app->drag.wallId == "ceil")  w.yMax = clampf(app->drag.startWallVal + delta.y, 0.40f, 2.5f);
                        else if (app->drag.wallId == "back")  w.zMin = clampf(app->drag.startWallVal + delta.z, -2.0f, 0.30f);
                        else if (app->drag.wallId == "front") w.zMax = clampf(app->drag.startWallVal + delta.z, 0.70f, 3.0f);
                        else if (app->drag.wallId == "arch")  w.wallZ = clampf(app->drag.startWallVal + delta.z, -0.2f, 1.2f);
                        markSceneDirty(*app);
                    }
                }
                return 0;
            }

            if (app->cursorMode == CursorMode::DrawWall && !ImGui::GetIO().WantCaptureMouse) {
                float S = std::max(0.25f, app->opts.roomScale);
                Vec3 ro, rd;
                screenPixelToRay(cb, px, py, static_cast<float>(app->winWidth), static_cast<float>(app->winHeight), ro, rd);
                app->hasWallPreview = false;
                float floorY = app->opts.showRoom ? app->opts.walls.yMin * S : 0.0f;
                if (std::abs(rd.y) > 1e-4f) {
                    float t = (floorY - ro.y) / rd.y;
                    if (t > 0.02f && t < 150.0f * S) {
                        float rawX = ro.x + rd.x * t;
                        float rawZ = ro.z + rd.z * t;
                        std::vector<std::array<float, 2>> extras;
                        if (app->hasWallChainOrigin) extras.push_back(app->wallChainOrigin);
                        if (app->hasWallChainStart) extras.push_back(app->wallChainStart);
                        float sx = rawX, sz = rawZ;
                        app->wallPreviewSnapped = snapFloorPoint(rawX, rawZ, app->meshes, extras, app->wallSnap * S, 0.14f * S, sx, sz);
                        app->wallPreviewXZ = {sx, sz};
                        app->hasWallPreview = true;
                    }
                }
                app->hoverLight = -1;
                app->hoverMesh = -1;
            } else if (app->cursorMode == CursorMode::Move && !ImGui::GetIO().WantCaptureMouse) {
                app->hoverLight = pickLightGizmo(*app, cb, px, py);
                if (app->hoverLight < 0) {
                    Vec3 ro, rd;
                    screenPixelToRay(cb, px, py, static_cast<float>(app->winWidth), static_cast<float>(app->winHeight), ro, rd);
                    MeshRaycastHit mh = raycastMeshes(app->meshes, ro, rd);
                    app->hoverMesh = mh.hit ? mh.meshIndex : -1;
                } else {
                    app->hoverMesh = -1;
                }
            } else {
                app->hoverLight = -1;
                app->hoverMesh = -1;
            }
            return 0;
        }

        case WM_KEYDOWN: {
            if (ImGui::GetIO().WantCaptureKeyboard) return 0;
            bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
            bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;

            switch (wParam) {
                case '1': case '2': case '3': case '4': case '5':
                    app->scene = static_cast<int>(wParam - '1');
                    markSceneDirty(*app);
                    break;
                case 'P':
                    app->paused = !app->paused;
                    break;
                case VK_TAB:
                    app->shadertoyCam = !app->shadertoyCam;
                    app->renderer.resetHistory();
                    break;
                case 'R':
                    if (shift || ctrl) {
                        app->opts.rasterOnly = !app->opts.rasterOnly;
                        app->renderer.resetHistory();
                    } else {
                        app->cam.reset();
                        app->renderer.resetHistory();
                    }
                    break;
                case 'H':
                    app->hudVisible = !app->hudVisible;
                    break;
                case 'M':
                    setCursorMode(*app, (app->cursorMode == CursorMode::Look) ? CursorMode::Move : CursorMode::Look);
                    break;
                case VK_ESCAPE:
                    if (app->cursorMode == CursorMode::DrawWall) {
                        if (app->hasWallChainStart) {
                            app->hasWallChainOrigin = false;
                            app->hasWallChainStart = false;
                        } else {
                            setCursorMode(*app, CursorMode::Look);
                        }
                    }
                    break;
                case 'B':
                    triggerBake(*app);
                    break;
                case 'G':
                    app->opts.debugCascadeBounds = !app->opts.debugCascadeBounds;
                    break;
                case 'V':
                    app->opts.debugProbeGrid = !app->opts.debugProbeGrid;
                    break;
                case VK_LEFT:
                    app->animTime = std::max(0.0f, app->animTime - 0.5f);
                    markSceneDirty(*app, false);
                    break;
                case VK_RIGHT:
                    app->animTime += 0.5f;
                    markSceneDirty(*app, false);
                    break;
                case VK_F1: app->opts.quality = QualityPreset::Low; app->renderer.invalidateCascades(); break;
                case VK_F2: app->opts.quality = QualityPreset::Medium; app->renderer.invalidateCascades(); break;
                case VK_F3: app->opts.quality = QualityPreset::High; app->renderer.invalidateCascades(); break;
                case VK_F4: app->opts.quality = QualityPreset::Ultra; app->renderer.invalidateCascades(); break;
                case 'O':
                    if (ctrl) {
                        std::string path;
                        if (openModelDialog(hwnd, path)) importModelFile(*app, path);
                    }
                    break;
                case VK_BACK:
                    if (ctrl) resetDefaults(*app);
                    break;
                default:
                    break;
            }
            return 0;
        }
    }

    return DefWindowProcA(hwnd, msg, wParam, lParam);
}

} // namespace dx12

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int nCmdShow) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

    dx12::AppState app;
    app.opts.radianceVolume = dx12::createDefaultRadianceVolume(app.opts.walls, app.opts.roomScale);
    app.meshes = dx12::createDefaultSceneMeshes();

    WNDCLASSEXA wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = dx12::wndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
    wc.lpszClassName = "ProvidentiaDx12Class";
    RegisterClassExA(&wc);

    RECT wr{0, 0, static_cast<LONG>(app.winWidth), static_cast<LONG>(app.winHeight)};
    AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);

    app.hwnd = CreateWindowExA(
        0, wc.lpszClassName, "Providentia V5 - DirectX 12",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
        wr.right - wr.left, wr.bottom - wr.top,
        nullptr, nullptr, hInstance, nullptr
    );
    if (!app.hwnd) {
        MessageBoxA(nullptr, "CreateWindowExA failed.", "Startup Error", MB_ICONERROR);
        CoUninitialize();
        return 1;
    }

    SetWindowLongPtrA(app.hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&app));
    DragAcceptFiles(app.hwnd, TRUE);

    std::string err;
    if (!app.dev.init(app.hwnd, app.winWidth, app.winHeight, err)) {
        MessageBoxA(app.hwnd, err.c_str(), "DirectX 12 Initialization Error", MB_ICONERROR);
        CoUninitialize();
        return 1;
    }

    std::string shadersDir = dx12::findShadersDirectory();
    if (!app.renderer.init(app.dev, shadersDir, err)) {
        MessageBoxA(app.hwnd, err.c_str(), "Shader / Pipeline Initialization Error", MB_ICONERROR);
        app.dev.shutdown();
        CoUninitialize();
        return 1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    dx12::setupImGuiStyle();
    ImGui_ImplWin32_Init(app.hwnd);
    ImGui_ImplDX12_Init(
        app.dev.device(),
        dx12::kFrameCount,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        app.dev.shaderVisibleHeap(),
        app.dev.imguiSrvCpuDesc(),
        app.dev.imguiSrvGpuDesc()
    );

    ShowWindow(app.hwnd, nCmdShow);

    using Clock = std::chrono::high_resolution_clock;
    auto prevTime = Clock::now();
    auto fpsStamp = prevTime;
    int fpsFrames = 0;

    MSG msg{};
    while (app.running) {
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                app.running = false;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        if (!app.running) break;

        if (app.resizedPending) {
            app.resizedPending = false;
            app.dev.resizeSwapchain(app.winWidth, app.winHeight);
        }

        auto now = Clock::now();
        float dt = std::min(0.05f, std::chrono::duration<float>(now - prevTime).count());
        prevTime = now;

        if (app.statusTimer > 0.0f) {
            app.statusTimer = std::max(0.0f, app.statusTimer - dt);
        }

        if (!app.paused) {
            app.animTime += dt;
        }

        // Camera fly movement (disabled if ImGui wants text input)
        if (!ImGui::GetIO().WantCaptureKeyboard) {
            bool ctrlDown = (GetAsyncKeyState(VK_CONTROL) & 0x8000) != 0;
            dx12::InputMoveState mv;
            mv.forward  = (GetAsyncKeyState('W') & 0x8000) != 0;
            mv.backward = (GetAsyncKeyState('S') & 0x8000) != 0 && !ctrlDown;
            mv.left     = (GetAsyncKeyState('A') & 0x8000) != 0;
            mv.right    = (GetAsyncKeyState('D') & 0x8000) != 0;
            mv.up       = (GetAsyncKeyState(VK_SPACE) & 0x8000) != 0 || (GetAsyncKeyState('E') & 0x8000) != 0;
            mv.down     = (GetAsyncKeyState(VK_SHIFT) & 0x8000) != 0 || (GetAsyncKeyState('Q') & 0x8000) != 0;
            app.cam.updateMovement(mv, dt, app.flySpeed);
        }

        // Per-mesh skeletal skinning + O(N) bottom-up BVH refit
        if (!app.paused) {
            std::vector<size_t> skinDirty;
            std::vector<dx12::Mat4> skinMats;
            for (size_t i = 0; i < app.meshes.size(); i++) {
                auto& m = app.meshes[i];
                if (m.skinRig && m.bvhData && m.animPlaying) {
                    m.animLocalTime += dt * m.animSpeed;
                    dx12::evaluateSkinPose(*m.skinRig, m.animLocalTime, m.animClipIndex, skinMats, m.skinRig->poseJointMeshMatrices);
                    dx12::refitSkinnedMeshBvh(*m.bvhData, *m.skinRig, skinMats);
                    skinDirty.push_back(i);
                }
            }
            if (!skinDirty.empty()) {
                app.renderer.queueSkinnedRefit(app.meshes, skinDirty);
                if (app.opts.lightingMode == dx12::LightingMode::Baked) {
                    app.bakeStale = true;
                }
            }
        }

        ID3D12GraphicsCommandList* cmd = app.dev.beginFrame();
        app.renderer.render(
            app.dev, cmd, app.cam, app.winWidth, app.winHeight,
            app.animTime, app.shadertoyCam ? 1.0f : 0.0f,
            app.scene, app.selectedMesh, app.opts
        );
        if (app.opts.pendingBakePasses > 0) {
            app.opts.pendingBakePasses = 0;
            app.bakeStale = false;
        }

        // Capture pure 3D frame before UI if PNG export requested
        bool doCapture = app.screenshotPending;
        if (doCapture) {
            app.dev.recordBackBufferCapture(cmd);
        }

        // Render Dear ImGui HUD, Viewport Reticles/Gizmos & Inspector Drawer over Backbuffer (UNORM view)
        ImGui_ImplDX12_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        dx12::drawViewportOverlays(app);
        dx12::drawImGuiInterface(app);
        ImGui::Render();

        D3D12_CPU_DESCRIPTOR_HANDLE uiRtv = app.dev.currentBackBufferUiRtv();
        cmd->OMSetRenderTargets(1, &uiRtv, FALSE, nullptr);
        ID3D12DescriptorHeap* heaps[] = {app.dev.shaderVisibleHeap()};
        cmd->SetDescriptorHeaps(1, heaps);
        ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), cmd);

        D3D12_RESOURCE_BARRIER bbPresent{};
        bbPresent.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bbPresent.Transition.pResource = app.dev.currentBackBuffer();
        bbPresent.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        bbPresent.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        bbPresent.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
        cmd->ResourceBarrier(1, &bbPresent);

        app.dev.endFrameAndPresent(app.vsync);

        if (doCapture) {
            app.screenshotPending = false;
            std::vector<uint8_t> rgba;
            uint32_t w = 0, h = 0;
            if (app.dev.finishBackBufferCapture(rgba, w, h)) {
                std::string pngErr;
                if (dx12::saveRgbaToPngFile(app.screenshotPath, rgba.data(), w, h, pngErr)) {
                    app.statusBanner = "Saved PNG: " + std::filesystem::path(app.screenshotPath).filename().string();
                    app.statusTimer = 4.0f;
                } else {
                    app.statusBanner = "PNG Save Error: " + pngErr;
                    app.statusTimer = 5.0f;
                }
            }
        }

        fpsFrames++;
        double elapsedFps = std::chrono::duration<double>(now - fpsStamp).count();
        if (elapsedFps >= 0.4) {
            app.fps = static_cast<float>(static_cast<double>(fpsFrames) / elapsedFps);
            app.frameMs = static_cast<float>((elapsedFps * 1000.0) / std::max(1, fpsFrames));
            char title[256];
            std::snprintf(
                title, sizeof(title),
                "Providentia V5 DX12 [%s] | %.0f FPS (%.2f ms) | Scene %d: %s",
                app.dev.adapterName().c_str(),
                app.fps, app.frameMs, app.scene + 1, dx12::kSceneMeta[app.scene].name
            );
            SetWindowTextA(app.hwnd, title);
            fpsFrames = 0;
            fpsStamp = now;
        }
    }

    app.dev.waitForGpu();
    ImGui_ImplDX12_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();

    app.renderer.shutdown();
    app.dev.shutdown();
    CoUninitialize();
    return 0;
}
