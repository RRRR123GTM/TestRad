#pragma once

#include "camera.h"
#include "dx12_device.h"
#include "lights.h"
#include "pbr_textures.h"
#include "scene_meshes.h"
#include "uniforms.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dx12 {

constexpr uint32_t kCascadeLevels = 6;
constexpr uint32_t kAtlasWidth = 1280;
constexpr uint32_t kAtlasHeight = 256;
constexpr uint32_t kGridX = 24;
constexpr uint32_t kGridY = 12;
constexpr uint32_t kGridZ = 24;
constexpr uint32_t kProbeCount = kGridX * kGridY * kGridZ;
constexpr uint32_t kRc3dDataCount = 211968;
constexpr uint32_t kRc3dLocalCount = 110592;
constexpr uint32_t kRc3dLevelCounts[4] = {110592u, 55296u, 27648u, 18432u};
constexpr uint32_t kDefaultShadowRes = 512;
constexpr uint32_t kMaxShadowSlices = 64;

struct alignas(16) ProbeShGpu {
    float shR[4];
    float shG[4];
    float shB[4];
    float info[4];
    float reloc[4];
};
static_assert(sizeof(ProbeShGpu) == 80, "ProbeShGpu must be 80 bytes");

struct alignas(16) ShadowLightGpu {
    uint32_t sliceStart;
    uint32_t sliceCount;
    uint32_t lightType;
    uint32_t pad0;
    float origin[3];
    float pad1;
};
static_assert(sizeof(ShadowLightGpu) == 32, "ShadowLightGpu must be 32 bytes");

struct alignas(16) ShadowSliceGpu {
    float viewProj[16];
    float params[4];     // depth_bias, texel_world_factor, inv_shadow_res, is_ortho
    float dirToLight[4]; // xyz, pad
};
static_assert(sizeof(ShadowSliceGpu) == 96, "ShadowSliceGpu must be 96 bytes");

struct RenderOptions {
    QualityPreset quality = QualityPreset::Medium;
    LightingMode lightingMode = LightingMode::Live;
    GiMethod giMethod = GiMethod::Default;
    uint32_t intervalN = 4;
    uint32_t pendingBakePasses = 0;
    float roomScale = 1.0f;
    bool showRoom = true;
    RoomWallsState walls{};
    RadianceVolumeState radianceVolume{};
    bool debugCascadeBounds = false;
    bool debugProbeGrid = false;
    DebugProbeMode debugProbeMode = DebugProbeMode::ShIrradiance;
    float debugProbeScale = 1.0f;
    bool debugProbeHideInvalid = false;
    bool taaEnabled = true;
    bool softShadows = true;
    bool ssaoEnabled = true;
    float ssaoIntensity = 0.75f;
    bool rasterOnly = false;
    VolumetricState volumetric{};
    IblState ibl{};
    uint32_t shadowResolution = kDefaultShadowRes;
    uint32_t studioMask = 0u;
};

class Renderer {
public:
    bool init(Dx12Device& dev, const std::string& shadersDir, std::string& outError);
    void shutdown();

    void resetHistory() { taaHistoryValid_ = false; }
    void invalidateCascades() { hasInitialCascade_ = false; giAccumCount_ = 0; }

    void syncSceneMeshes(Dx12Device& dev, const std::vector<SceneMesh>& meshes, bool geometryChanged);
    void syncLights(Dx12Device& dev, const std::vector<SceneLight>& lights);
    void queueSkinnedRefit(const std::vector<SceneMesh>& meshes, const std::vector<size_t>& skinnedIndices);
    int32_t registerPbrTexture(const std::vector<uint8_t>& rgba512);
    void syncPbrTextures(Dx12Device& dev);

    // Returns true if cascades ran this frame.
    // Leaves dev.currentBackBuffer() in D3D12_RESOURCE_STATE_RENDER_TARGET for UI/capture.
    bool render(
        Dx12Device& dev,
        ID3D12GraphicsCommandList* cmd,
        const Camera& cam,
        uint32_t width,
        uint32_t height,
        float animTime,
        float cameraMode,
        int scene,
        int32_t selectedMesh,
        const RenderOptions& opts
    );

    uint64_t cascadeTickCount() const { return cascadeTickCount_; }
    uint32_t meshCount() const { return meshCount_; }
    uint32_t lightCount() const { return lightCount_; }
    uint32_t tlasNodeCount() const { return tlasNodeCount_; }
    uint32_t pbrTextureLayers() const { return pbrAtlas_.layers; }

private:
    struct GpuBuffer {
        ComPtr<ID3D12Resource> res;
        D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
        CpuDesc srv{};
        CpuDesc uav{};
        CpuDesc cbv{};
        uint64_t capacityBytes = 0;
    };

    struct GpuTexture {
        ComPtr<ID3D12Resource> res;
        D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
        CpuDesc srv{};
        CpuDesc uav{};
        CpuDesc rtv{};
        CpuDesc dsv{};
        uint32_t width = 0;
        uint32_t height = 0;
    };

    struct GbufferDraw {
        uint32_t meshIndex = 0;
        uint32_t vertexCount = 0;
    };

    bool compileAllShaders(std::string& outError);
    bool createRootSignatures(Dx12Device& dev, std::string& outError);
    bool createPipelines(Dx12Device& dev, std::string& outError);
    bool createStaticResources(Dx12Device& dev, std::string& outError);
    void ensureFrameTargets(Dx12Device& dev, uint32_t width, uint32_t height);
    void ensureShadowSlices(Dx12Device& dev, uint32_t neededSlices, uint32_t shadowRes);

    void createSrvForStructuredBuffer(Dx12Device& dev, GpuBuffer& buf, uint32_t elemCount, uint32_t stride);
    void createUavForStructuredBuffer(Dx12Device& dev, GpuBuffer& buf, uint32_t elemCount, uint32_t stride);

    void rebuildDrawLists(const std::vector<SceneMesh>& meshes);
    void updateTlas(Dx12Device& dev, const std::vector<SceneMesh>& meshes, ID3D12GraphicsCommandList* frameCmd);

    uint32_t buildShadowData(
        int scene,
        float animTime,
        float roomScale,
        bool showRoom,
        const RoomWallsState& walls,
        const RadianceVolumeState& radVol,
        uint32_t shadowRes
    );

    D3D12_GPU_DESCRIPTOR_HANDLE bindSpace0(Dx12Device& dev);
    D3D12_GPU_DESCRIPTOR_HANDLE bindSpace2(Dx12Device& dev);

    std::string shadersDir_;
    ComPtr<ID3DBlob> csCascade_, csProbeGrid_, csWallAtlas_, csProxyAtlas_, csCascade3d_, csCascade3dFinalize_;
    ComPtr<ID3DBlob> vsGbMain_, vsGbBox_, vsGbSphere_, vsGbRoom_, vsGbSwarm_, vsGbFixture_;
    ComPtr<ID3DBlob> fsGbMain_, fsGbBox_, fsGbSphere_, fsGbRoom_, fsGbEmissive_;
    ComPtr<ID3DBlob> vsShMesh_, vsShBox_, vsShSphere_, vsShSwarm_, vsShRoom_, fsShBox_, fsShRoom_;
    ComPtr<ID3DBlob> vsGbufResolve_, fsGbufResolve_;
    ComPtr<ID3DBlob> vsSsao_, fsSsao_;
    ComPtr<ID3DBlob> vsSsaoBlur_, fsSsaoBlurH_, fsSsaoBlurV_;
    ComPtr<ID3DBlob> vsVol_, fsVol_;
    ComPtr<ID3DBlob> vsImage_, fsImage_;
    ComPtr<ID3DBlob> vsTaa_, fsTaa_;

    ComPtr<ID3D12RootSignature> computeRs_;
    ComPtr<ID3D12RootSignature> shadowRs_;
    ComPtr<ID3D12RootSignature> mainGraphicsRs_;

    ComPtr<ID3D12PipelineState> cascadePso_, probeGridPso_, wallAtlasPso_, proxyAtlasPso_, cascade3dPso_, cascade3dFinalizePso_;
    ComPtr<ID3D12PipelineState> gbTriPso_, gbBoxPso_, gbSpherePso_, gbRoomPso_, gbSwarmPso_, gbFixturePso_;
    ComPtr<ID3D12PipelineState> shTriPso_, shBoxPso_, shSpherePso_, shSwarmPso_, shRoomPso_;
    ComPtr<ID3D12PipelineState> gbufResolvePso_, ssaoPso_, ssaoBlurHPso_, ssaoBlurVPso_;
    ComPtr<ID3D12PipelineState> volPso_, imagePso_, taaPso_;

    // Space0 resources
    GpuBuffer uniformBuf_;
    GpuBuffer capsulesBuf_;
    GpuBuffer meshesBuf_;
    GpuBuffer bvhNodesBuf_;
    GpuBuffer trisBuf_;
    GpuBuffer lightsBuf_;
    GpuBuffer tlasNodesBuf_;
    GpuTexture pbrTex_;
    PbrTextureAtlas pbrAtlas_;
    uint32_t uploadedPbrLayers_ = 0;

    // Dummy 1x1 texture SRV and 16-byte UAV for padding unused descriptor slots
    GpuTexture dummyTex2d_;
    GpuBuffer dummyUavBuf_;

    // Radiance Cascades, Probe Grid, Wall Surface Atlas, & 3D Cascades
    GpuTexture cascadeTex_[2][kCascadeLevels];
    GpuBuffer probeGridBuf_[2];
    GpuTexture wallAtlasTex_[2];
    GpuTexture wallCascadePyramids_[kCascadeLevels - 1];
    GpuBuffer wallFacesBuf_;
    GpuTexture proxyAtlasTex_[2];
    GpuTexture proxyCascadePyramids_[kCascadeLevels - 1];
    GpuBuffer proxyFacesBuf_;
    GpuBuffer rc3dDataBuf_;
    GpuBuffer rc3dLocalBuf_;
    WallSurfacePlan wallSurfacePlan_{};
    ProxyBoxPlan proxyBoxPlan_{};

    // Frame targets
    uint32_t rtWidth_ = 0;
    uint32_t rtHeight_ = 0;
    GpuTexture gbNorm_;
    GpuTexture gbUv_;
    GpuTexture gbDepthVal_;
    GpuTexture gbHwDepth_;
    GpuTexture sceneNorm_;
    GpuTexture sceneDepth_;
    GpuTexture ssaoRaw_;
    GpuTexture ssaoTmp_;
    GpuTexture ssaoBlur_;
    GpuTexture volTex_;
    GpuTexture imgHdr_;
    GpuTexture taaHist_[2];

    // Shadow mapping
    GpuBuffer shadowLightsBuf_;
    GpuBuffer shadowSlicesBuf_;
    ComPtr<ID3D12Resource> shadowTex_;
    D3D12_RESOURCE_STATES shadowTexState_ = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    CpuDesc shadowTexSrv_{};
    std::vector<CpuDesc> shadowSliceDsvs_;
    uint32_t shadowLayerCap_ = 0;
    uint32_t shadowRes_ = kDefaultShadowRes;
    static constexpr uint32_t kShadowDsvStartSlot = 1; // slot 0 = gbHwDepth

    std::vector<ShadowLightGpu> shadowLightsScratch_;
    std::vector<ShadowSliceGpu> shadowSlicesScratch_;
    std::vector<Mat4> shadowViewScratch_;

    // Scene state mirrors & skinning pending update
    std::vector<SceneMesh> cachedMeshes_;
    std::vector<SceneLight> cachedLights_;
    std::unordered_map<std::string, MeshOffsets> offsetMap_;
    std::vector<GbufferDraw> gbufferDraws_;
    std::vector<uint32_t> boxIndices_;
    std::vector<uint32_t> sphereIndices_;

    std::vector<size_t> pendingSkinIndices_;
    std::vector<SceneMesh> pendingSkinSnapshot_;
    bool pendingSkinUpload_ = false;

    uint32_t meshCount_ = 0;
    uint32_t lightCount_ = 0;
    uint32_t tlasNodeCount_ = 0;

    uint32_t writeParity_ = 0;
    uint32_t displayParity_ = 0;
    bool hasInitialCascade_ = false;
    uint64_t cascadeTickCount_ = 0;
    uint32_t giAccumCount_ = 0;
    uint32_t prevStudioMask_ = 0u;
    GiMethod prevGiMethod_ = GiMethod::Default;

    uint32_t frameIndex_ = 0;
    uint32_t taaWriteIdx_ = 0;
    bool taaHistoryValid_ = false;
    int prevScene_ = -1;
    PrevCameraState prevCam_{};
    bool hasPrevCam_ = false;
};

} // namespace dx12
