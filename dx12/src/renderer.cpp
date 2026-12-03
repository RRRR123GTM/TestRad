#include "renderer.h"

#include <d3dcompiler.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace dx12 {

namespace {

inline D3D12_HEAP_PROPERTIES defaultHeapProps() {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    return hp;
}

class ShaderIncludeHandler : public ID3DInclude {
public:
    explicit ShaderIncludeHandler(std::string dir) : dir_(std::move(dir)) {}

    HRESULT __stdcall Open(
        D3D_INCLUDE_TYPE /*IncludeType*/,
        LPCSTR pFileName,
        LPCVOID /*pParentData*/,
        LPCVOID* ppData,
        UINT* pBytes
    ) override {
        std::string full = dir_ + "/" + pFileName;
        std::ifstream ifs(full, std::ios::binary | std::ios::ate);
        if (!ifs) return E_FAIL;
        std::streamsize sz = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        char* buf = new char[static_cast<size_t>(sz)];
        if (!ifs.read(buf, sz)) {
            delete[] buf;
            return E_FAIL;
        }
        *ppData = buf;
        *pBytes = static_cast<UINT>(sz);
        return S_OK;
    }

    HRESULT __stdcall Close(LPCVOID pData) override {
        delete[] static_cast<const char*>(pData);
        return S_OK;
    }

private:
    std::string dir_;
};

bool compileHlslFile(
    const std::string& shadersDir,
    const char* fileName,
    const char* entryPoint,
    const char* target,
    ComPtr<ID3DBlob>& outBlob,
    std::string& outError,
    const D3D_SHADER_MACRO* defines = nullptr
) {
    std::string fullPath = shadersDir + "/" + fileName;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, fullPath.c_str(), -1, nullptr, 0);
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, fullPath.c_str(), -1, wpath.data(), wlen);

    UINT flags = D3DCOMPILE_ENABLE_STRICTNESS;
#if defined(_DEBUG)
    flags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
#else
    flags |= D3DCOMPILE_OPTIMIZATION_LEVEL3;
#endif

    ShaderIncludeHandler incl(shadersDir);
    ComPtr<ID3DBlob> errBlob;
    HRESULT hr = D3DCompileFromFile(
        wpath.c_str(),
        defines,
        &incl,
        entryPoint,
        target,
        flags,
        0,
        &outBlob,
        &errBlob
    );
    if (FAILED(hr)) {
        std::string msg = "Shader compile failed: " + std::string(fileName) + " [" + entryPoint + "]";
        if (errBlob && errBlob->GetBufferSize() > 0) {
            msg += "\n";
            msg += std::string(static_cast<const char*>(errBlob->GetBufferPointer()), errBlob->GetBufferSize());
        }
        outError = msg;
        return false;
    }
    return true;
}

D3D12_STATIC_SAMPLER_DESC makeStaticSampler(
    UINT shaderReg,
    UINT regSpace,
    D3D12_FILTER filter,
    D3D12_TEXTURE_ADDRESS_MODE addr,
    D3D12_COMPARISON_FUNC cmp = D3D12_COMPARISON_FUNC_NEVER
) {
    D3D12_STATIC_SAMPLER_DESC s{};
    s.Filter = filter;
    s.AddressU = addr;
    s.AddressV = addr;
    s.AddressW = addr;
    s.MipLODBias = 0.0f;
    s.MaxAnisotropy = 1;
    s.ComparisonFunc = cmp;
    s.BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE;
    s.MinLOD = 0.0f;
    s.MaxLOD = D3D12_FLOAT32_MAX;
    s.ShaderRegister = shaderReg;
    s.RegisterSpace = regSpace;
    s.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    return s;
}

D3D12_GRAPHICS_PIPELINE_STATE_DESC makeBaseGraphicsPsoDesc(ID3D12RootSignature* rs) {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pso{};
    pso.pRootSignature = rs;
    pso.BlendState.AlphaToCoverageEnable = FALSE;
    pso.BlendState.IndependentBlendEnable = FALSE;
    for (int i = 0; i < 8; i++) {
        pso.BlendState.RenderTarget[i].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }
    pso.SampleMask = UINT_MAX;
    pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pso.RasterizerState.FrontCounterClockwise = FALSE;
    pso.RasterizerState.DepthClipEnable = TRUE;
    pso.DepthStencilState.DepthEnable = FALSE;
    pso.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pso.SampleDesc.Count = 1;
    return pso;
}

} // namespace

bool Renderer::init(Dx12Device& dev, const std::string& shadersDir, std::string& outError) {
    shadersDir_ = shadersDir;
    if (!compileAllShaders(outError)) return false;
    if (!createRootSignatures(dev, outError)) return false;
    if (!createPipelines(dev, outError)) return false;
    if (!createStaticResources(dev, outError)) return false;

    std::vector<SceneMesh> defaultMeshes = createDefaultSceneMeshes();
    syncSceneMeshes(dev, defaultMeshes, true);
    syncLights(dev, {});
    return true;
}

void Renderer::shutdown() {
    gbTriPso_.Reset(); gbBoxPso_.Reset(); gbSpherePso_.Reset();
    gbRoomPso_.Reset(); gbSwarmPso_.Reset(); gbFixturePso_.Reset();
    shTriPso_.Reset(); shBoxPso_.Reset(); shSpherePso_.Reset();
    shSwarmPso_.Reset(); shRoomPso_.Reset();
    cascadePso_.Reset(); probeGridPso_.Reset(); wallAtlasPso_.Reset(); proxyAtlasPso_.Reset();
    cascade3dPso_.Reset(); cascade3dFinalizePso_.Reset();
    gbufResolvePso_.Reset(); ssaoPso_.Reset(); ssaoBlurHPso_.Reset(); ssaoBlurVPso_.Reset();
    volPso_.Reset(); imagePso_.Reset(); taaPso_.Reset();
    computeRs_.Reset(); shadowRs_.Reset(); mainGraphicsRs_.Reset();
    wallFacesBuf_.res.Reset();
    proxyFacesBuf_.res.Reset();
    rc3dDataBuf_.res.Reset();
    rc3dLocalBuf_.res.Reset();
    dummyUavBuf_.res.Reset();
    wallAtlasTex_[0].res.Reset();
    wallAtlasTex_[1].res.Reset();
    proxyAtlasTex_[0].res.Reset();
    proxyAtlasTex_[1].res.Reset();
    for (uint32_t i = 0; i < kCascadeLevels - 1; i++) {
        wallCascadePyramids_[i].res.Reset();
        proxyCascadePyramids_[i].res.Reset();
    }
    capsulesBuf_.res.Reset();
}

bool Renderer::compileAllShaders(std::string& outError) {
    struct Entry {
        const char* file;
        const char* entry;
        const char* target;
        ComPtr<ID3DBlob>* dst;
    };
    const Entry list[] = {
        {"cascades.hlsl",    "cascade_main",   "cs_5_1", &csCascade_},
        {"probe_grid.hlsl",  "probe_grid_main","cs_5_1", &csProbeGrid_},
        {"wall_atlas.hlsl",  "wall_atlas_main","cs_5_1", &csWallAtlas_},
        {"proxy_atlas.hlsl", "proxy_atlas_main","cs_5_1",&csProxyAtlas_},

        {"gbuffer.hlsl",     "vs_main",        "vs_5_1", &vsGbMain_},
        {"gbuffer.hlsl",     "vs_box",         "vs_5_1", &vsGbBox_},
        {"gbuffer.hlsl",     "vs_sphere",      "vs_5_1", &vsGbSphere_},
        {"gbuffer.hlsl",     "vs_room",        "vs_5_1", &vsGbRoom_},
        {"gbuffer.hlsl",     "vs_swarm",       "vs_5_1", &vsGbSwarm_},
        {"gbuffer.hlsl",     "vs_fixture",     "vs_5_1", &vsGbFixture_},
        {"gbuffer.hlsl",     "fs_main",        "ps_5_1", &fsGbMain_},
        {"gbuffer.hlsl",     "fs_box",         "ps_5_1", &fsGbBox_},
        {"gbuffer.hlsl",     "fs_sphere",      "ps_5_1", &fsGbSphere_},
        {"gbuffer.hlsl",     "fs_room",        "ps_5_1", &fsGbRoom_},
        {"gbuffer.hlsl",     "fs_emissive",    "ps_5_1", &fsGbEmissive_},

        {"shadow.hlsl",      "vs_shadow_mesh",   "vs_5_1", &vsShMesh_},
        {"shadow.hlsl",      "vs_shadow_box",    "vs_5_1", &vsShBox_},
        {"shadow.hlsl",      "vs_shadow_sphere", "vs_5_1", &vsShSphere_},
        {"shadow.hlsl",      "vs_shadow_swarm",  "vs_5_1", &vsShSwarm_},
        {"shadow.hlsl",      "vs_shadow_room",   "vs_5_1", &vsShRoom_},
        {"shadow.hlsl",      "fs_shadow_box",    "ps_5_1", &fsShBox_},
        {"shadow.hlsl",      "fs_shadow_room",   "ps_5_1", &fsShRoom_},

        {"gbuf_resolve.hlsl","vs_main",        "vs_5_1", &vsGbufResolve_},
        {"gbuf_resolve.hlsl","fs_main",        "ps_5_1", &fsGbufResolve_},

        {"ssao.hlsl",        "vs_main",        "vs_5_1", &vsSsao_},
        {"ssao.hlsl",        "fs_main",        "ps_5_1", &fsSsao_},

        {"ssao_blur.hlsl",   "vs_main",        "vs_5_1", &vsSsaoBlur_},
        {"ssao_blur.hlsl",   "fs_blur_h",      "ps_5_1", &fsSsaoBlurH_},
        {"ssao_blur.hlsl",   "fs_blur_v",      "ps_5_1", &fsSsaoBlurV_},

        {"volumetric.hlsl",  "vs_main",        "vs_5_1", &vsVol_},
        {"volumetric.hlsl",  "fs_main",        "ps_5_1", &fsVol_},

        {"image.hlsl",       "vs_main",        "vs_5_1", &vsImage_},
        {"image.hlsl",       "fs_main",        "ps_5_1", &fsImage_},

        {"taa.hlsl",         "vs_main",        "vs_5_1", &vsTaa_},
        {"taa.hlsl",         "fs_main",        "ps_5_1", &fsTaa_},
    };
    for (const auto& e : list) {
        if (!compileHlslFile(shadersDir_, e.file, e.entry, e.target, *e.dst, outError)) {
            return false;
        }
    }
    if (!compileHlslFile(shadersDir_, "cascades_3d.hlsl", "cascade3d_main", "cs_5_1", csCascade3d_, outError)) {
        return false;
    }
    const D3D_SHADER_MACRO finDefines[] = {{"FINALIZE_PASS", "1"}, {nullptr, nullptr}};
    if (!compileHlslFile(shadersDir_, "cascades_3d.hlsl", "cascade3d_finalize", "cs_5_1", csCascade3dFinalize_, outError, finDefines)) {
        return false;
    }
    return true;
}

bool Renderer::createRootSignatures(Dx12Device& dev, std::string& outError) {
    // Space0 table ranges shared by all root signatures:
    // b0..b1 (space0): UniformsCB, CapsulesCB; t0..t5 (space0): MESHES, BVH_NODES, TRIS, LIGHTS, PBR_TEX, TLAS_NODES
    D3D12_DESCRIPTOR_RANGE space0Ranges[2]{};
    space0Ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
    space0Ranges[0].NumDescriptors = 2;
    space0Ranges[0].BaseShaderRegister = 0;
    space0Ranges[0].RegisterSpace = 0;
    space0Ranges[0].OffsetInDescriptorsFromTableStart = 0;

    space0Ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    space0Ranges[1].NumDescriptors = 6;
    space0Ranges[1].BaseShaderRegister = 0;
    space0Ranges[1].RegisterSpace = 0;
    space0Ranges[1].OffsetInDescriptorsFromTableStart = 2;

    D3D12_STATIC_SAMPLER_DESC samplers[3] = {
        makeStaticSampler(0, 0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP),
        makeStaticSampler(1, 0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
        makeStaticSampler(2, 0, D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_COMPARISON_FUNC_LESS),
    };

    auto serializeAndCreate = [&](const D3D12_ROOT_SIGNATURE_DESC& desc, ComPtr<ID3D12RootSignature>& out) -> bool {
        ComPtr<ID3DBlob> sigBlob, errBlob;
        if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob))) {
            if (errBlob) {
                outError = std::string(static_cast<const char*>(errBlob->GetBufferPointer()), errBlob->GetBufferSize());
            } else {
                outError = "D3D12SerializeRootSignature failed.";
            }
            return false;
        }
        return SUCCEEDED(dev.device()->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&out)));
    };

    // 1. ComputeRS (cascades.hlsl, probe_grid.hlsl, wall_atlas.hlsl, proxy_atlas.hlsl, cascades_3d.hlsl)
    {
        D3D12_DESCRIPTOR_RANGE uavRange{};
        uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        uavRange.NumDescriptors = 2;
        uavRange.BaseShaderRegister = 0;
        uavRange.RegisterSpace = 1;

        D3D12_DESCRIPTOR_RANGE srvSpace1{};
        srvSpace1.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvSpace1.NumDescriptors = 6;
        srvSpace1.BaseShaderRegister = 0;
        srvSpace1.RegisterSpace = 1;

        D3D12_ROOT_PARAMETER params[4]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable = {2, space0Ranges};

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &uavRange};

        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable = {1, &srvSpace1};

        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[3].Constants = {0, 1, 4}; // b0, space1, 4 DWORDs (cascade/pass, wallFaceCount, pad, pad)

        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 4;
        desc.pParameters = params;
        desc.NumStaticSamplers = 3;
        desc.pStaticSamplers = samplers;
        if (!serializeAndCreate(desc, computeRs_)) return false;
    }

    // 2. ShadowRS (shadow.hlsl)
    {
        D3D12_ROOT_PARAMETER params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable = {2, space0Ranges};

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[1].Descriptor = {0, 1}; // b0, space1 (S_VIEW)

        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[2].Constants = {1, 1, 1}; // b1, space1 (U_base_instance)

        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 3;
        desc.pParameters = params;
        desc.NumStaticSamplers = 3;
        desc.pStaticSamplers = samplers;
        if (!serializeAndCreate(desc, shadowRs_)) return false;
    }

    // 3. MainGraphicsRS (gbuffer, gbuf_resolve, ssao, ssao_blur, volumetric, image, taa)
    {
        D3D12_DESCRIPTOR_RANGE srvSpace1{};
        srvSpace1.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvSpace1.NumDescriptors = 9;
        srvSpace1.BaseShaderRegister = 0;
        srvSpace1.RegisterSpace = 1;

        D3D12_DESCRIPTOR_RANGE srvSpace2{};
        srvSpace2.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvSpace2.NumDescriptors = 3;
        srvSpace2.BaseShaderRegister = 0;
        srvSpace2.RegisterSpace = 2;

        D3D12_ROOT_PARAMETER params[4]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable = {2, space0Ranges};

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &srvSpace1};

        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable = {1, &srvSpace2};

        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[3].Constants = {1, 1, 1}; // b1, space1 (U_base_instance)

        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 4;
        desc.pParameters = params;
        desc.NumStaticSamplers = 3;
        desc.pStaticSamplers = samplers;
        if (!serializeAndCreate(desc, mainGraphicsRs_)) return false;
    }

    return true;
}

bool Renderer::createPipelines(Dx12Device& dev, std::string& outError) {
    ID3D12Device* d = dev.device();

    auto makeCompute = [&](ID3DBlob* cs, ComPtr<ID3D12PipelineState>& out) -> bool {
        D3D12_COMPUTE_PIPELINE_STATE_DESC c{};
        c.pRootSignature = computeRs_.Get();
        c.CS = {cs->GetBufferPointer(), cs->GetBufferSize()};
        if (FAILED(d->CreateComputePipelineState(&c, IID_PPV_ARGS(&out)))) {
            outError = "CreateComputePipelineState failed.";
            return false;
        }
        return true;
    };

    if (!makeCompute(csCascade_.Get(), cascadePso_)) return false;
    if (!makeCompute(csProbeGrid_.Get(), probeGridPso_)) return false;
    if (!makeCompute(csWallAtlas_.Get(), wallAtlasPso_)) return false;
    if (!makeCompute(csProxyAtlas_.Get(), proxyAtlasPso_)) return false;
    if (!makeCompute(csCascade3d_.Get(), cascade3dPso_)) return false;
    if (!makeCompute(csCascade3dFinalize_.Get(), cascade3dFinalizePso_)) return false;

    auto makeGb = [&](ID3DBlob* vs, ID3DBlob* ps, ComPtr<ID3D12PipelineState>& out) -> bool {
        auto p = makeBaseGraphicsPsoDesc(mainGraphicsRs_.Get());
        p.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
        p.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
        p.NumRenderTargets = 3;
        p.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
        p.RTVFormats[1] = DXGI_FORMAT_R16G16_FLOAT;
        p.RTVFormats[2] = DXGI_FORMAT_R32_FLOAT;
        p.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        p.DepthStencilState.DepthEnable = TRUE;
        p.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        if (FAILED(d->CreateGraphicsPipelineState(&p, IID_PPV_ARGS(&out)))) {
            outError = "CreateGraphicsPipelineState (GBuffer) failed.";
            return false;
        }
        return true;
    };

    if (!makeGb(vsGbMain_.Get(), fsGbMain_.Get(), gbTriPso_)) return false;
    if (!makeGb(vsGbBox_.Get(), fsGbBox_.Get(), gbBoxPso_)) return false;
    if (!makeGb(vsGbSphere_.Get(), fsGbSphere_.Get(), gbSpherePso_)) return false;
    if (!makeGb(vsGbRoom_.Get(), fsGbRoom_.Get(), gbRoomPso_)) return false;
    if (!makeGb(vsGbSwarm_.Get(), fsGbMain_.Get(), gbSwarmPso_)) return false;
    if (!makeGb(vsGbFixture_.Get(), fsGbEmissive_.Get(), gbFixturePso_)) return false;

    auto makeSh = [&](ID3DBlob* vs, ID3DBlob* ps, ComPtr<ID3D12PipelineState>& out) -> bool {
        auto p = makeBaseGraphicsPsoDesc(shadowRs_.Get());
        p.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
        if (ps) p.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
        p.NumRenderTargets = 0;
        p.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        p.DepthStencilState.DepthEnable = TRUE;
        p.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        p.RasterizerState.DepthBias = 2;
        p.RasterizerState.SlopeScaledDepthBias = 1.5f;
        if (FAILED(d->CreateGraphicsPipelineState(&p, IID_PPV_ARGS(&out)))) {
            outError = "CreateGraphicsPipelineState (Shadow) failed.";
            return false;
        }
        return true;
    };

    if (!makeSh(vsShMesh_.Get(), nullptr, shTriPso_)) return false;
    if (!makeSh(vsShBox_.Get(), fsShBox_.Get(), shBoxPso_)) return false;
    if (!makeSh(vsShSphere_.Get(), nullptr, shSpherePso_)) return false;
    if (!makeSh(vsShSwarm_.Get(), nullptr, shSwarmPso_)) return false;
    if (!makeSh(vsShRoom_.Get(), fsShRoom_.Get(), shRoomPso_)) return false;

    auto makePost = [&](ID3DBlob* vs, ID3DBlob* ps, std::initializer_list<DXGI_FORMAT> rtvs, ComPtr<ID3D12PipelineState>& out) -> bool {
        auto p = makeBaseGraphicsPsoDesc(mainGraphicsRs_.Get());
        p.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
        p.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
        p.NumRenderTargets = static_cast<UINT>(rtvs.size());
        UINT idx = 0;
        for (DXGI_FORMAT fmt : rtvs) p.RTVFormats[idx++] = fmt;
        if (FAILED(d->CreateGraphicsPipelineState(&p, IID_PPV_ARGS(&out)))) {
            outError = "CreateGraphicsPipelineState (Post/Composite) failed.";
            return false;
        }
        return true;
    };

    if (!makePost(vsGbufResolve_.Get(), fsGbufResolve_.Get(), {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT}, gbufResolvePso_)) return false;
    if (!makePost(vsSsao_.Get(), fsSsao_.Get(), {DXGI_FORMAT_R8_UNORM}, ssaoPso_)) return false;
    if (!makePost(vsSsaoBlur_.Get(), fsSsaoBlurH_.Get(), {DXGI_FORMAT_R8_UNORM}, ssaoBlurHPso_)) return false;
    if (!makePost(vsSsaoBlur_.Get(), fsSsaoBlurV_.Get(), {DXGI_FORMAT_R8_UNORM}, ssaoBlurVPso_)) return false;
    if (!makePost(vsVol_.Get(), fsVol_.Get(), {DXGI_FORMAT_R16G16B16A16_FLOAT}, volPso_)) return false;
    if (!makePost(vsImage_.Get(), fsImage_.Get(), {DXGI_FORMAT_R16G16B16A16_FLOAT}, imagePso_)) return false;
    if (!makePost(vsTaa_.Get(), fsTaa_.Get(), {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R16G16B16A16_FLOAT}, taaPso_)) return false;

    return true;
}

void Renderer::createSrvForStructuredBuffer(Dx12Device& dev, GpuBuffer& buf, uint32_t elemCount, uint32_t stride) {
    if (buf.srv.cpu.ptr == 0) buf.srv = dev.allocCpuSrvUavCbv();
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Buffer.NumElements = std::max(1u, elemCount);
    srv.Buffer.StructureByteStride = stride;
    dev.device()->CreateShaderResourceView(buf.res.Get(), &srv, buf.srv.cpu);
}

void Renderer::createUavForStructuredBuffer(Dx12Device& dev, GpuBuffer& buf, uint32_t elemCount, uint32_t stride) {
    if (buf.uav.cpu.ptr == 0) buf.uav = dev.allocCpuSrvUavCbv();
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
    uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uav.Buffer.NumElements = std::max(1u, elemCount);
    uav.Buffer.StructureByteStride = stride;
    dev.device()->CreateUnorderedAccessView(buf.res.Get(), nullptr, &uav, buf.uav.cpu);
}

bool Renderer::createStaticResources(Dx12Device& dev, std::string& outError) {
    ID3D12Device* d = dev.device();

    // 1. UniformsCB default buffer (512B aligned for 272B UniformsData; D3D12 CBV requires 256B multiple)
    uniformBuf_.capacityBytes = 512;
    uniformBuf_.state = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    if (!dev.createDefaultBuffer(512, D3D12_RESOURCE_FLAG_NONE, uniformBuf_.state, uniformBuf_.res, L"UniformsCB")) {
        outError = "Failed creating UniformsCB.";
        return false;
    }
    uniformBuf_.cbv = dev.allocCpuSrvUavCbv();
    D3D12_CONSTANT_BUFFER_VIEW_DESC cbv{};
    cbv.BufferLocation = uniformBuf_.res->GetGPUVirtualAddress();
    cbv.SizeInBytes = 512;
    d->CreateConstantBufferView(&cbv, uniformBuf_.cbv.cpu);

    // 1b. CapsulesCB default buffer (12,544 bytes = 49 * 256B aligned)
    capsulesBuf_.capacityBytes = sizeof(CapsulesBufferData);
    capsulesBuf_.state = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    if (!dev.createDefaultBuffer(sizeof(CapsulesBufferData), D3D12_RESOURCE_FLAG_NONE, capsulesBuf_.state, capsulesBuf_.res, L"CapsulesCB")) {
        outError = "Failed creating CapsulesCB.";
        return false;
    }
    CapsulesBufferData emptyCaps{};
    dev.uploadBufferSync(capsulesBuf_.res.Get(), 0, &emptyCaps, sizeof(CapsulesBufferData), capsulesBuf_.state, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    capsulesBuf_.cbv = dev.allocCpuSrvUavCbv();
    D3D12_CONSTANT_BUFFER_VIEW_DESC capCbv{};
    capCbv.BufferLocation = capsulesBuf_.res->GetGPUVirtualAddress();
    capCbv.SizeInBytes = sizeof(CapsulesBufferData);
    d->CreateConstantBufferView(&capCbv, capsulesBuf_.cbv.cpu);

    // 2. Initial scene structured buffers
    auto initBuf = [&](GpuBuffer& buf, uint64_t bytes, uint32_t elemCount, uint32_t stride, const wchar_t* name) -> bool {
        buf.capacityBytes = bytes;
        buf.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        if (!dev.createDefaultBuffer(bytes, D3D12_RESOURCE_FLAG_NONE, buf.state, buf.res, name)) return false;
        createSrvForStructuredBuffer(dev, buf, elemCount, stride);
        return true;
    };

    if (!initBuf(meshesBuf_, 64ull * sizeof(MeshGpu), 1, sizeof(MeshGpu), L"MeshesBuf") ||
        !initBuf(bvhNodesBuf_, 64ull * sizeof(BvhNodeGpu), 1, sizeof(BvhNodeGpu), L"BvhNodesBuf") ||
        !initBuf(trisBuf_, 64ull * sizeof(TriGpu), 1, sizeof(TriGpu), L"TrisBuf") ||
        !initBuf(lightsBuf_, 32ull * sizeof(LightGpu), 1, sizeof(LightGpu), L"LightsBuf") ||
        !initBuf(tlasNodesBuf_, 64ull * sizeof(BvhNodeGpu), 1, sizeof(BvhNodeGpu), L"TlasNodesBuf") ||
        !initBuf(shadowLightsBuf_, 32ull * sizeof(ShadowLightGpu), 1, sizeof(ShadowLightGpu), L"ShadowLightsBuf") ||
        !initBuf(shadowSlicesBuf_, kMaxShadowSlices * sizeof(ShadowSliceGpu), 1, sizeof(ShadowSliceGpu), L"ShadowSlicesBuf")) {
        outError = "Failed creating structured buffers.";
        return false;
    }

    // 3. PBR_TEX Texture2DArray (512x512 RGBA8)
    pbrAtlas_ = createDefaultPbrTextureAtlas();
    uploadedPbrLayers_ = 0;
    syncPbrTextures(dev);

    // 4. Dummy 1x1 RGBA16F texture for padding unused SRV descriptors
    auto hp = defaultHeapProps();
    {
        D3D12_RESOURCE_DESC dd{};
        dd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        dd.Width = 1;
        dd.Height = 1;
        dd.DepthOrArraySize = 1;
        dd.MipLevels = 1;
        dd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        dd.SampleDesc.Count = 1;
        dummyTex2d_.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &dd, dummyTex2d_.state, nullptr, IID_PPV_ARGS(&dummyTex2d_.res)))) {
            outError = "Failed creating dummy 1x1 texture.";
            return false;
        }
        dummyTex2d_.srv = dev.allocCpuSrvUavCbv();
        D3D12_SHADER_RESOURCE_VIEW_DESC ds{};
        ds.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        ds.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        ds.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        ds.Texture2D.MipLevels = 1;
        d->CreateShaderResourceView(dummyTex2d_.res.Get(), &ds, dummyTex2d_.srv.cpu);
    }

    // 5. Cascade 6x2 individual RGBA16F Texture2Ds (1280x256)
    for (uint32_t parity = 0; parity < 2; parity++) {
        for (uint32_t level = 0; level < kCascadeLevels; level++) {
            GpuTexture& ct = cascadeTex_[parity][level];
            D3D12_RESOURCE_DESC cd{};
            cd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            cd.Width = kAtlasWidth;
            cd.Height = kAtlasHeight;
            cd.DepthOrArraySize = 1;
            cd.MipLevels = 1;
            cd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            cd.SampleDesc.Count = 1;
            cd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            ct.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
            if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &cd, ct.state, nullptr, IID_PPV_ARGS(&ct.res)))) {
                outError = "Failed creating cascade texture.";
                return false;
            }
            ct.srv = dev.allocCpuSrvUavCbv();
            D3D12_SHADER_RESOURCE_VIEW_DESC csrv{};
            csrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            csrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            csrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            csrv.Texture2D.MipLevels = 1;
            d->CreateShaderResourceView(ct.res.Get(), &csrv, ct.srv.cpu);

            ct.uav = dev.allocCpuSrvUavCbv();
            D3D12_UNORDERED_ACCESS_VIEW_DESC cuav{};
            cuav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            cuav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            d->CreateUnorderedAccessView(ct.res.Get(), nullptr, &cuav, ct.uav.cpu);
        }
    }

    // 6. Probe Grid ping-pong RWStructuredBuffers (24x12x24 ProbeShGpu)
    uint64_t pgBytes = static_cast<uint64_t>(kProbeCount) * sizeof(ProbeShGpu);
    std::vector<ProbeShGpu> zeroProbes(kProbeCount);
    for (uint32_t parity = 0; parity < 2; parity++) {
        GpuBuffer& pg = probeGridBuf_[parity];
        pg.capacityBytes = pgBytes;
        pg.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        if (!dev.createDefaultBuffer(pgBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, pg.state, pg.res, L"ProbeGridBuf")) {
            outError = "Failed creating ProbeGrid buffer.";
            return false;
        }
        dev.uploadBufferSync(pg.res.Get(), 0, zeroProbes.data(), pgBytes, pg.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        createSrvForStructuredBuffer(dev, pg, kProbeCount, sizeof(ProbeShGpu));
        createUavForStructuredBuffer(dev, pg, kProbeCount, sizeof(ProbeShGpu));
    }

    // 6b. 2D Surface Radiance Cascades for Custom/Mesh Walls (2048x1536 RGBA16F ping-pong C0 + levels 1..5 pyramid)
    auto initWallAtlasTex = [&](GpuTexture& wa) -> bool {
        D3D12_RESOURCE_DESC wd{};
        wd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        wd.Width = kWallAtlasW;
        wd.Height = kWallAtlasH;
        wd.DepthOrArraySize = 1;
        wd.MipLevels = 1;
        wd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        wd.SampleDesc.Count = 1;
        wd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        wa.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &wd, wa.state, nullptr, IID_PPV_ARGS(&wa.res)))) {
            return false;
        }
        wa.srv = dev.allocCpuSrvUavCbv();
        D3D12_SHADER_RESOURCE_VIEW_DESC wsrv{};
        wsrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        wsrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        wsrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        wsrv.Texture2D.MipLevels = 1;
        d->CreateShaderResourceView(wa.res.Get(), &wsrv, wa.srv.cpu);

        wa.uav = dev.allocCpuSrvUavCbv();
        D3D12_UNORDERED_ACCESS_VIEW_DESC wuav{};
        wuav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        wuav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        d->CreateUnorderedAccessView(wa.res.Get(), nullptr, &wuav, wa.uav.cpu);
        return true;
    };

    for (uint32_t parity = 0; parity < 2; parity++) {
        if (!initWallAtlasTex(wallAtlasTex_[parity])) {
            outError = "Failed creating wall atlas C0 texture.";
            return false;
        }
    }
    for (uint32_t lvl = 0; lvl < kCascadeLevels - 1; lvl++) {
        if (!initWallAtlasTex(wallCascadePyramids_[lvl])) {
            outError = "Failed creating wall cascade pyramid texture.";
            return false;
        }
    }

    {
        uint64_t wfBytes = static_cast<uint64_t>(kMaxWallAtlasSlots) * sizeof(uint32_t);
        std::vector<uint32_t> zeroFaces(kMaxWallAtlasSlots, 0u);
        wallFacesBuf_.capacityBytes = wfBytes;
        wallFacesBuf_.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        if (!dev.createDefaultBuffer(wfBytes, D3D12_RESOURCE_FLAG_NONE, wallFacesBuf_.state, wallFacesBuf_.res, L"WallFacesBuf")) {
            outError = "Failed creating WallFacesBuf.";
            return false;
        }
        dev.uploadBufferSync(wallFacesBuf_.res.Get(), 0, zeroFaces.data(), wfBytes, wallFacesBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        createSrvForStructuredBuffer(dev, wallFacesBuf_, kMaxWallAtlasSlots, sizeof(uint32_t));
    }

    // 6b-2. 2D Surface Radiance Cascades for Static Diffuse Mesh Proxy Boxes (1536x1024 RGBA16F ping-pong C0 + levels 1..5 pyramid)
    auto initProxyAtlasTex = [&](GpuTexture& pa) -> bool {
        D3D12_RESOURCE_DESC pd{};
        pd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        pd.Width = kProxyAtlasW;
        pd.Height = kProxyAtlasH;
        pd.DepthOrArraySize = 1;
        pd.MipLevels = 1;
        pd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        pd.SampleDesc.Count = 1;
        pd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        pa.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &pd, pa.state, nullptr, IID_PPV_ARGS(&pa.res)))) {
            return false;
        }
        pa.srv = dev.allocCpuSrvUavCbv();
        D3D12_SHADER_RESOURCE_VIEW_DESC psrv{};
        psrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        psrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        psrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        psrv.Texture2D.MipLevels = 1;
        d->CreateShaderResourceView(pa.res.Get(), &psrv, pa.srv.cpu);

        pa.uav = dev.allocCpuSrvUavCbv();
        D3D12_UNORDERED_ACCESS_VIEW_DESC puav{};
        puav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        puav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        d->CreateUnorderedAccessView(pa.res.Get(), nullptr, &puav, pa.uav.cpu);
        return true;
    };

    for (uint32_t parity = 0; parity < 2; parity++) {
        if (!initProxyAtlasTex(proxyAtlasTex_[parity])) {
            outError = "Failed creating proxy atlas C0 texture.";
            return false;
        }
    }
    for (uint32_t lvl = 0; lvl < kCascadeLevels - 1; lvl++) {
        if (!initProxyAtlasTex(proxyCascadePyramids_[lvl])) {
            outError = "Failed creating proxy cascade pyramid texture.";
            return false;
        }
    }

    {
        uint64_t pfBytes = static_cast<uint64_t>(kMaxProxySlots) * sizeof(uint32_t);
        std::vector<uint32_t> zeroProxyFaces(kMaxProxySlots, 0u);
        proxyFacesBuf_.capacityBytes = pfBytes;
        proxyFacesBuf_.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        if (!dev.createDefaultBuffer(pfBytes, D3D12_RESOURCE_FLAG_NONE, proxyFacesBuf_.state, proxyFacesBuf_.res, L"ProxyFacesBuf")) {
            outError = "Failed creating ProxyFacesBuf.";
            return false;
        }
        dev.uploadBufferSync(proxyFacesBuf_.res.Get(), 0, zeroProxyFaces.data(), pfBytes, proxyFacesBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        createSrvForStructuredBuffer(dev, proxyFacesBuf_, kMaxProxySlots, sizeof(uint32_t));
    }

    // 6c. 3D Radiance Cascades buffers + dummy 16-byte UAV pad buffer
    {
        dummyUavBuf_.capacityBytes = 16;
        dummyUavBuf_.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        if (!dev.createDefaultBuffer(16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, dummyUavBuf_.state, dummyUavBuf_.res, L"DummyUavBuf")) {
            outError = "Failed creating DummyUavBuf.";
            return false;
        }
        createUavForStructuredBuffer(dev, dummyUavBuf_, 1, 16);

        uint64_t rc3dBytes = static_cast<uint64_t>(kRc3dDataCount) * 16ull;
        rc3dDataBuf_.capacityBytes = rc3dBytes;
        rc3dDataBuf_.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        if (!dev.createDefaultBuffer(rc3dBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, rc3dDataBuf_.state, rc3dDataBuf_.res, L"Rc3dDataBuf")) {
            outError = "Failed creating Rc3dDataBuf.";
            return false;
        }
        createSrvForStructuredBuffer(dev, rc3dDataBuf_, kRc3dDataCount, 16);
        createUavForStructuredBuffer(dev, rc3dDataBuf_, kRc3dDataCount, 16);

        uint64_t rc3dLocalBytes = static_cast<uint64_t>(kRc3dLocalCount) * 16ull;
        rc3dLocalBuf_.capacityBytes = rc3dLocalBytes;
        rc3dLocalBuf_.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        if (!dev.createDefaultBuffer(rc3dLocalBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, rc3dLocalBuf_.state, rc3dLocalBuf_.res, L"Rc3dLocalBuf")) {
            outError = "Failed creating Rc3dLocalBuf.";
            return false;
        }
        createSrvForStructuredBuffer(dev, rc3dLocalBuf_, kRc3dLocalCount, 16);
        createUavForStructuredBuffer(dev, rc3dLocalBuf_, kRc3dLocalCount, 16);
    }

    // 7. Reserve DSV slot 0 for gbHwDepth_ and allocate initial shadow array (8 slices)
    gbHwDepth_.dsv = dev.allocCpuDsv();
    ensureShadowSlices(dev, 8, kDefaultShadowRes);
    return true;
}

void Renderer::ensureFrameTargets(Dx12Device& dev, uint32_t width, uint32_t height) {
    uint32_t w = std::max(1u, width);
    uint32_t h = std::max(1u, height);
    if (rtWidth_ == w && rtHeight_ == h) return;

    dev.waitForGpu();
    rtWidth_ = w;
    rtHeight_ = h;
    taaHistoryValid_ = false;
    taaWriteIdx_ = 0;

    uint32_t hw = std::max(1u, (w + 1u) >> 1);
    uint32_t hh = std::max(1u, (h + 1u) >> 1);
    ID3D12Device* d = dev.device();
    auto hp = defaultHeapProps();

    auto makeRt = [&](GpuTexture& tex, uint32_t tw, uint32_t th, DXGI_FORMAT fmt, const float clearColor[4]) {
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = tw;
        rd.Height = th;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = fmt;
        rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

        D3D12_CLEAR_VALUE cv{};
        cv.Format = fmt;
        std::memcpy(cv.Color, clearColor, sizeof(float) * 4);

        tex.state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        tex.width = tw;
        tex.height = th;
        tex.res.Reset();
        d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, tex.state, &cv, IID_PPV_ARGS(&tex.res));

        if (tex.rtv.cpu.ptr == 0) tex.rtv = dev.allocCpuRtv();
        if (tex.srv.cpu.ptr == 0) tex.srv = dev.allocCpuSrvUavCbv();
        d->CreateRenderTargetView(tex.res.Get(), nullptr, tex.rtv.cpu);

        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = fmt;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        d->CreateShaderResourceView(tex.res.Get(), &srv, tex.srv.cpu);
    };

    const float cZero[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    const float cNeg1[4]  = {-1.0f, 0.0f, 0.0f, 0.0f};
    const float cOne[4]   = {1.0f, 1.0f, 1.0f, 1.0f};

    makeRt(gbNorm_,     w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, cZero);
    makeRt(gbUv_,       w, h, DXGI_FORMAT_R16G16_FLOAT,       cZero);
    makeRt(gbDepthVal_, w, h, DXGI_FORMAT_R32_FLOAT,          cNeg1);
    makeRt(sceneNorm_,  w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, cZero);
    makeRt(sceneDepth_, w, h, DXGI_FORMAT_R32_FLOAT,          cNeg1);
    makeRt(ssaoRaw_,    hw, hh, DXGI_FORMAT_R8_UNORM,         cOne);
    makeRt(ssaoTmp_,    hw, hh, DXGI_FORMAT_R8_UNORM,         cOne);
    makeRt(ssaoBlur_,   hw, hh, DXGI_FORMAT_R8_UNORM,         cOne);
    makeRt(volTex_,     hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT, cZero);
    makeRt(imgHdr_,     w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, cZero);
    makeRt(taaHist_[0], w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, cZero);
    makeRt(taaHist_[1], w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, cZero);

    // Hardware GBuffer Depth
    D3D12_RESOURCE_DESC dd{};
    dd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    dd.Width = w;
    dd.Height = h;
    dd.DepthOrArraySize = 1;
    dd.MipLevels = 1;
    dd.Format = DXGI_FORMAT_D32_FLOAT;
    dd.SampleDesc.Count = 1;
    dd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

    D3D12_CLEAR_VALUE dcv{};
    dcv.Format = DXGI_FORMAT_D32_FLOAT;
    dcv.DepthStencil.Depth = 1.0f;

    gbHwDepth_.state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    gbHwDepth_.res.Reset();
    d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &dd, gbHwDepth_.state, &dcv, IID_PPV_ARGS(&gbHwDepth_.res));
    d->CreateDepthStencilView(gbHwDepth_.res.Get(), nullptr, gbHwDepth_.dsv.cpu);
}

void Renderer::ensureShadowSlices(Dx12Device& dev, uint32_t neededSlices, uint32_t shadowRes) {
    uint32_t res = std::max(256u, std::min(2048u, shadowRes));
    uint32_t needed = std::min(kMaxShadowSlices, std::max(1u, neededSlices));
    if (needed <= shadowLayerCap_ && res == shadowRes_ && shadowTex_) return;

    dev.waitForGpu();
    shadowRes_ = res;
    shadowLayerCap_ = std::min(kMaxShadowSlices, std::max(needed, std::max(6u, ((needed + 5u) / 6u) * 6u)));
    ID3D12Device* d = dev.device();
    auto hp = defaultHeapProps();

    D3D12_RESOURCE_DESC sd{};
    sd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    sd.Width = shadowRes_;
    sd.Height = shadowRes_;
    sd.DepthOrArraySize = static_cast<UINT16>(shadowLayerCap_);
    sd.MipLevels = 1;
    sd.Format = DXGI_FORMAT_R32_TYPELESS;
    sd.SampleDesc.Count = 1;
    sd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

    D3D12_CLEAR_VALUE cv{};
    cv.Format = DXGI_FORMAT_D32_FLOAT;
    cv.DepthStencil.Depth = 1.0f;

    shadowTexState_ = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    shadowTex_.Reset();
    d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &sd, shadowTexState_, &cv, IID_PPV_ARGS(&shadowTex_));

    if (shadowTexSrv_.cpu.ptr == 0) shadowTexSrv_ = dev.allocCpuSrvUavCbv();
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = DXGI_FORMAT_R32_FLOAT;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Texture2DArray.MipLevels = 1;
    srv.Texture2DArray.ArraySize = shadowLayerCap_;
    d->CreateShaderResourceView(shadowTex_.Get(), &srv, shadowTexSrv_.cpu);

    dev.resetCpuDsvFrom(kShadowDsvStartSlot);
    shadowSliceDsvs_.resize(shadowLayerCap_);
    for (uint32_t s = 0; s < shadowLayerCap_; s++) {
        shadowSliceDsvs_[s] = dev.allocCpuDsv();
        D3D12_DEPTH_STENCIL_VIEW_DESC dsv{};
        dsv.Format = DXGI_FORMAT_D32_FLOAT;
        dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        dsv.Texture2DArray.FirstArraySlice = s;
        dsv.Texture2DArray.ArraySize = 1;
        d->CreateDepthStencilView(shadowTex_.Get(), &dsv, shadowSliceDsvs_[s].cpu);
    }
}

void Renderer::rebuildDrawLists(const std::vector<SceneMesh>& meshes) {
    gbufferDraws_.clear();
    boxIndices_.clear();
    sphereIndices_.clear();
    for (uint32_t i = 0; i < static_cast<uint32_t>(meshes.size()); i++) {
        const auto& m = meshes[i];
        if (!m.visible) continue;
        if (m.meshType == MeshType::TriangleBvh && m.bvhData) {
            auto it = offsetMap_.find(m.id);
            if (it != offsetMap_.end() && it->second.triCount > 0) {
                gbufferDraws_.push_back({i, it->second.triCount * 3});
            }
        } else if (m.meshType == MeshType::Box) {
            boxIndices_.push_back(i);
        } else if (m.meshType == MeshType::Sphere) {
            sphereIndices_.push_back(i);
        }
    }
}

void Renderer::updateTlas(Dx12Device& dev, const std::vector<SceneMesh>& meshes, ID3D12GraphicsCommandList* frameCmd) {
    std::vector<BvhNodeGpu> tlas = buildSceneTlas(meshes);
    tlasNodeCount_ = static_cast<uint32_t>(tlas.size());
    if (tlas.empty()) {
        tlas.push_back({});
    }
    uint64_t bytes = tlas.size() * sizeof(BvhNodeGpu);
    if (bytes > tlasNodesBuf_.capacityBytes) {
        dev.waitForGpu();
        uint64_t newCap = std::max(bytes, tlasNodesBuf_.capacityBytes * 2);
        tlasNodesBuf_.capacityBytes = newCap;
        tlasNodesBuf_.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        dev.createDefaultBuffer(newCap, D3D12_RESOURCE_FLAG_NONE, tlasNodesBuf_.state, tlasNodesBuf_.res, L"TlasNodesBuf");
        createSrvForStructuredBuffer(dev, tlasNodesBuf_, static_cast<uint32_t>(newCap / sizeof(BvhNodeGpu)), sizeof(BvhNodeGpu));
    } else {
        createSrvForStructuredBuffer(dev, tlasNodesBuf_, static_cast<uint32_t>(tlas.size()), sizeof(BvhNodeGpu));
    }

    if (frameCmd) {
        UploadAllocation alloc = dev.allocFrameUpload(static_cast<uint32_t>(bytes), 16);
        std::memcpy(alloc.cpuPtr, tlas.data(), bytes);
        Dx12Device::transition(frameCmd, tlasNodesBuf_.res.Get(), tlasNodesBuf_.state, D3D12_RESOURCE_STATE_COPY_DEST);
        frameCmd->CopyBufferRegion(tlasNodesBuf_.res.Get(), 0, alloc.resource, alloc.offset, bytes);
        Dx12Device::transition(frameCmd, tlasNodesBuf_.res.Get(), tlasNodesBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    } else {
        dev.uploadBufferSync(tlasNodesBuf_.res.Get(), 0, tlas.data(), bytes, tlasNodesBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    }
}

void Renderer::syncSceneMeshes(Dx12Device& dev, const std::vector<SceneMesh>& meshes, bool geometryChanged) {
    cachedMeshes_ = meshes;
    meshCount_ = static_cast<uint32_t>(meshes.size());
    giAccumCount_ = 0;

    wallSurfacePlan_ = buildWallSurfacePlan(meshes);
    {
        uint32_t wfCount = static_cast<uint32_t>(wallSurfacePlan_.wallFaces.size());
        uint64_t wfBytes = std::max<uint64_t>(sizeof(uint32_t), static_cast<uint64_t>(wfCount) * sizeof(uint32_t));
        uint32_t dummyZero = 0u;
        const void* wfPtr = wfCount > 0 ? static_cast<const void*>(wallSurfacePlan_.wallFaces.data()) : static_cast<const void*>(&dummyZero);
        dev.uploadBufferSync(wallFacesBuf_.res.Get(), 0, wfPtr, wfBytes, wallFacesBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        createSrvForStructuredBuffer(dev, wallFacesBuf_, std::max(1u, wfCount), sizeof(uint32_t));
    }

    proxyBoxPlan_ = buildProxyBoxPlan(meshes);
    {
        uint32_t pfCount = static_cast<uint32_t>(proxyBoxPlan_.proxyFaces.size());
        uint64_t pfBytes = std::max<uint64_t>(sizeof(uint32_t), static_cast<uint64_t>(pfCount) * sizeof(uint32_t));
        uint32_t dummyZero = 0u;
        const void* pfPtr = pfCount > 0 ? static_cast<const void*>(proxyBoxPlan_.proxyFaces.data()) : static_cast<const void*>(&dummyZero);
        dev.uploadBufferSync(proxyFacesBuf_.res.Get(), 0, pfPtr, pfBytes, proxyFacesBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        createSrvForStructuredBuffer(dev, proxyFacesBuf_, std::max(1u, pfCount), sizeof(uint32_t));
    }

    if (geometryChanged) {
        std::vector<MeshGpu> gpuMeshes;
        std::vector<BvhNodeGpu> gpuNodes;
        std::vector<TriGpu> gpuTris;
        packFullSceneGeometry(meshes, gpuMeshes, gpuNodes, gpuTris, offsetMap_, &wallSurfacePlan_.wallTileBaseByIndex, &proxyBoxPlan_.proxyTileBaseByIndex);

        if (gpuMeshes.empty()) gpuMeshes.push_back({});

        auto ensureAndUpload = [&](GpuBuffer& buf, const void* data, uint64_t bytes, uint32_t count, uint32_t stride, const wchar_t* name) {
            if (bytes > buf.capacityBytes) {
                dev.waitForGpu();
                uint64_t cap = std::max(bytes, buf.capacityBytes * 2);
                buf.capacityBytes = cap;
                buf.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
                dev.createDefaultBuffer(cap, D3D12_RESOURCE_FLAG_NONE, buf.state, buf.res, name);
            }
            dev.uploadBufferSync(buf.res.Get(), 0, data, bytes, buf.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
            createSrvForStructuredBuffer(dev, buf, count, stride);
        };

        ensureAndUpload(meshesBuf_, gpuMeshes.data(), gpuMeshes.size() * sizeof(MeshGpu), static_cast<uint32_t>(gpuMeshes.size()), sizeof(MeshGpu), L"MeshesBuf");
        ensureAndUpload(bvhNodesBuf_, gpuNodes.data(), gpuNodes.size() * sizeof(BvhNodeGpu), static_cast<uint32_t>(gpuNodes.size()), sizeof(BvhNodeGpu), L"BvhNodesBuf");
        ensureAndUpload(trisBuf_, gpuTris.data(), gpuTris.size() * sizeof(TriGpu), static_cast<uint32_t>(gpuTris.size()), sizeof(TriGpu), L"TrisBuf");
    } else {
        std::vector<MeshGpu> gpuMeshes;
        packMeshesMetadataOnly(meshes, offsetMap_, gpuMeshes, &wallSurfacePlan_.wallTileBaseByIndex, &proxyBoxPlan_.proxyTileBaseByIndex);
        if (gpuMeshes.empty()) gpuMeshes.push_back({});
        uint64_t bytes = gpuMeshes.size() * sizeof(MeshGpu);
        dev.uploadBufferSync(meshesBuf_.res.Get(), 0, gpuMeshes.data(), bytes, meshesBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        createSrvForStructuredBuffer(dev, meshesBuf_, static_cast<uint32_t>(gpuMeshes.size()), sizeof(MeshGpu));
    }

    {
        CapsulesBufferData capData;
        packCapsulesBuffer(meshes, capData);
        dev.uploadBufferSync(capsulesBuf_.res.Get(), 0, &capData, sizeof(CapsulesBufferData), capsulesBuf_.state, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    }

    updateTlas(dev, meshes, nullptr);
    rebuildDrawLists(meshes);
    hasInitialCascade_ = false;
}

void Renderer::queueSkinnedRefit(const std::vector<SceneMesh>& meshes, const std::vector<size_t>& skinnedIndices) {
    if (skinnedIndices.empty()) return;
    pendingSkinSnapshot_ = meshes;
    pendingSkinIndices_ = skinnedIndices;
    pendingSkinUpload_ = true;
}

void Renderer::syncLights(Dx12Device& dev, const std::vector<SceneLight>& lights) {
    cachedLights_ = lights;
    lightCount_ = static_cast<uint32_t>(lights.size());
    giAccumCount_ = 0;

    std::vector<LightGpu> gpuLights;
    packLights(lights, gpuLights);
    if (gpuLights.empty()) gpuLights.push_back({});

    uint64_t bytes = gpuLights.size() * sizeof(LightGpu);
    if (bytes > lightsBuf_.capacityBytes) {
        dev.waitForGpu();
        uint64_t cap = std::max(bytes, lightsBuf_.capacityBytes * 2);
        lightsBuf_.capacityBytes = cap;
        lightsBuf_.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        dev.createDefaultBuffer(cap, D3D12_RESOURCE_FLAG_NONE, lightsBuf_.state, lightsBuf_.res, L"LightsBuf");
    }
    dev.uploadBufferSync(lightsBuf_.res.Get(), 0, gpuLights.data(), bytes, lightsBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    createSrvForStructuredBuffer(dev, lightsBuf_, static_cast<uint32_t>(gpuLights.size()), sizeof(LightGpu));
    hasInitialCascade_ = false;
}

int32_t Renderer::registerPbrTexture(const std::vector<uint8_t>& rgba512) {
    return pbrAtlas_.addLayer512(rgba512);
}

void Renderer::syncPbrTextures(Dx12Device& dev) {
    if (uploadedPbrLayers_ == pbrAtlas_.layers && pbrTex_.res) return;
    dev.waitForGpu();

    ID3D12Device* d = dev.device();
    pbrTex_.res.Reset();
    D3D12_RESOURCE_DESC td{};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = pbrAtlas_.width;
    td.Height = pbrAtlas_.height;
    td.DepthOrArraySize = static_cast<UINT16>(pbrAtlas_.layers);
    td.MipLevels = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    pbrTex_.state = D3D12_RESOURCE_STATE_COMMON;
    auto hp = defaultHeapProps();
    if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, pbrTex_.state, nullptr, IID_PPV_ARGS(&pbrTex_.res)))) {
        return;
    }
    dev.uploadTexture2DArraySync(
        pbrTex_.res.Get(), pbrAtlas_.width, pbrAtlas_.height, pbrAtlas_.layers,
        pbrAtlas_.rgbaData.data(), pbrTex_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE
    );
    pbrTex_.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
    if (pbrTex_.srv.cpu.ptr == 0) {
        pbrTex_.srv = dev.allocCpuSrvUavCbv();
    }
    D3D12_SHADER_RESOURCE_VIEW_DESC pbrSrv{};
    pbrSrv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    pbrSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    pbrSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    pbrSrv.Texture2DArray.MipLevels = 1;
    pbrSrv.Texture2DArray.ArraySize = pbrAtlas_.layers;
    d->CreateShaderResourceView(pbrTex_.res.Get(), &pbrSrv, pbrTex_.srv.cpu);

    uploadedPbrLayers_ = pbrAtlas_.layers;
    hasInitialCascade_ = false;
}

uint32_t Renderer::buildShadowData(
    int scene,
    float animTime,
    float roomScale,
    bool showRoom,
    const RoomWallsState& walls,
    const RadianceVolumeState& radVol,
    uint32_t shadowRes
) {
    float S = std::max(0.25f, roomScale);
    float minX = 1e30f, minY = 1e30f, minZ = 1e30f;
    float maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f;

    for (const auto& m : cachedMeshes_) {
        if (!m.visible) continue;
        Vec3 bmin, bmax;
        computeWorldAabb(m, bmin, bmax);
        minX = std::min(minX, bmin.x); minY = std::min(minY, bmin.y); minZ = std::min(minZ, bmin.z);
        maxX = std::max(maxX, bmax.x); maxY = std::max(maxY, bmax.y); maxZ = std::max(maxZ, bmax.z);
    }

    if (showRoom) {
        minX = std::min(minX, walls.xMin * S); minY = std::min(minY, walls.yMin * S); minZ = std::min(minZ, walls.zMin * S);
        maxX = std::max(maxX, walls.xMax * S); maxY = std::max(maxY, walls.yMax * S); maxZ = std::max(maxZ, walls.zMax * S);
    }
    {
        float hx = std::max(0.1f * S, std::abs(radVol.size.x) * 0.5f);
        float hy = std::max(0.1f * S, std::abs(radVol.size.y) * 0.5f);
        float hz = std::max(0.1f * S, std::abs(radVol.size.z) * 0.5f);
        minX = std::min(minX, radVol.origin.x - hx); minY = std::min(minY, radVol.origin.y - hy); minZ = std::min(minZ, radVol.origin.z - hz);
        maxX = std::max(maxX, radVol.origin.x + hx); maxY = std::max(maxY, radVol.origin.y + hy); maxZ = std::max(maxZ, radVol.origin.z + hz);
    }
    if (!std::isfinite(minX)) {
        minX = 0; minY = 0; minZ = 0; maxX = S; maxY = 0.5f * S; maxZ = S;
    }

    Vec3 sceneCenter{(minX + maxX) * 0.5f, (minY + maxY) * 0.5f, (minZ + maxZ) * 0.5f};
    float sceneRadius = std::max(0.8f * S, 0.5f * length3({maxX - minX, maxY - minY, maxZ - minZ}));

    size_t lCount = 1 + cachedLights_.size();
    shadowLightsScratch_.assign(lCount, {});
    shadowSlicesScratch_.resize(kMaxShadowSlices);
    shadowViewScratch_.resize(kMaxShadowSlices);

    uint32_t totalSlices = 0;
    auto writeSliceOrtho = [&](uint32_t sliceIdx, const Vec3& toLight, const Vec3& eye, float halfSpan, float nearZ, float farZ) {
        Vec3 r, u, f;
        makeBasisFromFwd(-toLight, r, u, f);
        Mat4 mat = makeOrthoShadowMat(eye, r, u, f, halfSpan, halfSpan, nearZ, farZ);
        shadowViewScratch_[sliceIdx] = mat;
        ShadowSliceGpu& sd = shadowSlicesScratch_[sliceIdx];
        std::memcpy(sd.viewProj, mat.m.data(), 64);
        sd.params[0] = 0.0006f;
        sd.params[1] = (2.0f * halfSpan) / static_cast<float>(shadowRes);
        sd.params[2] = 1.0f / static_cast<float>(shadowRes);
        sd.params[3] = 1.0f;
        sd.dirToLight[0] = toLight.x;
        sd.dirToLight[1] = toLight.y;
        sd.dirToLight[2] = toLight.z;
        sd.dirToLight[3] = 0.0f;
    };

    auto writeSlicePersp = [&](uint32_t sliceIdx, const Vec3& eye, const Vec3& r, const Vec3& u, const Vec3& f,
                               float fovY, float nearZ, float farZ, float bias, float texelWorldFactor) {
        Mat4 mat = makePerspectiveShadowMat(eye, r, u, f, fovY, nearZ, farZ);
        shadowViewScratch_[sliceIdx] = mat;
        ShadowSliceGpu& sd = shadowSlicesScratch_[sliceIdx];
        std::memcpy(sd.viewProj, mat.m.data(), 64);
        sd.params[0] = bias;
        sd.params[1] = texelWorldFactor;
        sd.params[2] = 1.0f / static_cast<float>(shadowRes);
        sd.params[3] = 0.0f;
        sd.dirToLight[0] = -f.x;
        sd.dirToLight[1] = -f.y;
        sd.dirToLight[2] = -f.z;
        sd.dirToLight[3] = 0.0f;
    };

    // Index 0: Open-World Sun (when room enclosure is hidden)
    if (!showRoom && totalSlices + 1 <= kMaxShadowSlices) {
        float nt = 1.0f + animTime * 0.2f;
        Vec3 toLight = normalize3({-std::sin(nt * 2.4f), 1.0f, -std::cos(nt * 2.4f)});
        float halfSpan = sceneRadius * 1.15f;
        float distBack = halfSpan + 0.5f * S;
        Vec3 eye = sceneCenter + toLight * distBack;
        shadowLightsScratch_[0] = {totalSlices, 1u, 2u, 0u, {eye.x, eye.y, eye.z}, 0.0f};
        writeSliceOrtho(totalSlices, toLight, eye, halfSpan, 0.05f * S, distBack + halfSpan + 0.5f * S);
        totalSlices += 1;
    }

    // Indices 1 .. lights.size()
    for (size_t i = 0; i < cachedLights_.size(); i++) {
        const SceneLight& lt = cachedLights_[i];
        ShadowLightGpu& sl = shadowLightsScratch_[1 + i];
        if (!lt.enabled || lt.intensity <= 0.0f || !lt.castShadows) continue;
        uint32_t typeCode = static_cast<uint32_t>(lt.type);

        if (lt.type == LightType::Directional) {
            if (totalSlices + 1 > kMaxShadowSlices) continue;
            Vec3 ltDir = lightDirection(lt.yaw, lt.pitch);
            Vec3 toLight = -ltDir;
            float halfSpan = sceneRadius * 1.15f;
            float distBack = halfSpan + 0.5f * S;
            Vec3 eye = sceneCenter + toLight * distBack;
            sl = {totalSlices, 1u, typeCode, 0u, {eye.x, eye.y, eye.z}, 0.0f};
            writeSliceOrtho(totalSlices, toLight, eye, halfSpan, 0.05f * S, distBack + halfSpan + 0.5f * S);
            totalSlices += 1;
        } else if (lt.type == LightType::Spot && lt.outerAngleDeg <= 60.0f) {
            if (totalSlices + 1 > kMaxShadowSlices) continue;
            Vec3 ltDir = lightDirection(lt.yaw, lt.pitch);
            Vec3 r, u, f;
            makeBasisFromFwd(ltDir, r, u, f);
            float fovY = std::max(0.2f, ((lt.outerAngleDeg * 2.0f * kPi) / 180.0f) * 1.08f);
            float farZ = std::max(0.15f * S, lt.range * 1.15f);
            float nearZ = std::max(0.01f * S, std::min(0.06f * S, farZ * 0.006f));
            float twf = (2.0f * std::tan(fovY * 0.5f)) / static_cast<float>(shadowRes);
            sl = {totalSlices, 1u, typeCode, 0u, {lt.pos.x, lt.pos.y, lt.pos.z}, 0.0f};
            writeSlicePersp(totalSlices, lt.pos, r, u, f, fovY, nearZ, farZ, 0.0005f, twf);
            totalSlices += 1;
        } else {
            // Omni / Area lights -> 6 cubemap shadow faces
            if (totalSlices + 6 > kMaxShadowSlices) continue;
            float farZ = std::max(0.15f * S, lt.range * 1.15f);
            float nearZ = std::max(0.01f * S, std::min(0.05f * S, farZ * 0.006f));
            float twf = 2.0f / static_cast<float>(shadowRes);
            sl = {totalSlices, 6u, typeCode, 0u, {lt.pos.x, lt.pos.y, lt.pos.z}, 0.0f};
            for (int face = 0; face < 6; face++) {
                writeSlicePersp(
                    totalSlices + static_cast<uint32_t>(face),
                    lt.pos,
                    kCubeFaces[face].r,
                    kCubeFaces[face].u,
                    kCubeFaces[face].f,
                    kPi * 0.5f,
                    nearZ,
                    farZ,
                    0.0008f,
                    twf
                );
            }
            totalSlices += 6;
        }
    }

    return totalSlices;
}

D3D12_GPU_DESCRIPTOR_HANDLE Renderer::bindSpace0(Dx12Device& dev) {
    D3D12_CPU_DESCRIPTOR_HANDLE handles[8] = {
        uniformBuf_.cbv.cpu,
        capsulesBuf_.cbv.cpu,
        meshesBuf_.srv.cpu,
        bvhNodesBuf_.srv.cpu,
        trisBuf_.srv.cpu,
        lightsBuf_.srv.cpu,
        pbrTex_.srv.cpu,
        tlasNodesBuf_.srv.cpu,
    };
    return dev.stageTableForFrame(handles, 8);
}

D3D12_GPU_DESCRIPTOR_HANDLE Renderer::bindSpace2(Dx12Device& dev) {
    D3D12_CPU_DESCRIPTOR_HANDLE handles[3] = {
        shadowLightsBuf_.srv.cpu,
        shadowSlicesBuf_.srv.cpu,
        shadowTexSrv_.cpu,
    };
    return dev.stageTableForFrame(handles, 3);
}

bool Renderer::render(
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
) {
    ensureFrameTargets(dev, width, height);

    if (prevScene_ != scene) {
        taaHistoryValid_ = false;
        giAccumCount_ = 0;
        hasInitialCascade_ = false;
        prevScene_ = scene;
    }
    uint32_t studioMask = opts.studioMask & 0x7fu;
    if (prevStudioMask_ != studioMask) {
        taaHistoryValid_ = false;
        giAccumCount_ = 0;
        hasInitialCascade_ = false;
        prevStudioMask_ = studioMask;
    }

    // 0. Flush queued dynamic skinned mesh BVH updates smoothly via frame upload ring (no stall!)
    if (pendingSkinUpload_) {
        pendingSkinUpload_ = false;
        cachedMeshes_ = pendingSkinSnapshot_;
        for (size_t idx : pendingSkinIndices_) {
            if (idx >= cachedMeshes_.size()) continue;
            const auto& m = cachedMeshes_[idx];
            if (!m.bvhData) continue;
            auto it = offsetMap_.find(m.id);
            if (it == offsetMap_.end()) continue;
            const auto& bvh = *m.bvhData;

            uint32_t triBytes = static_cast<uint32_t>(bvh.tris.size() * sizeof(TriGpu));
            if (triBytes > 0) {
                UploadAllocation up = dev.allocFrameUpload(triBytes, 16);
                std::memcpy(up.cpuPtr, bvh.tris.data(), triBytes);
                Dx12Device::transition(cmd, trisBuf_.res.Get(), trisBuf_.state, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd->CopyBufferRegion(trisBuf_.res.Get(), static_cast<uint64_t>(it->second.triOffset) * sizeof(TriGpu), up.resource, up.offset, triBytes);
            }

            uint32_t nodeBytes = static_cast<uint32_t>(bvh.nodeCount * sizeof(BvhNodeGpu));
            if (nodeBytes > 0) {
                UploadAllocation up = dev.allocFrameUpload(nodeBytes, 16);
                writeOffsetBvhNodes(bvh, it->second.bvhRoot, it->second.triOffset, reinterpret_cast<BvhNodeGpu*>(up.cpuPtr));
                Dx12Device::transition(cmd, bvhNodesBuf_.res.Get(), bvhNodesBuf_.state, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd->CopyBufferRegion(bvhNodesBuf_.res.Get(), static_cast<uint64_t>(it->second.bvhRoot) * sizeof(BvhNodeGpu), up.resource, up.offset, nodeBytes);
            }
        }
        Dx12Device::transition(cmd, trisBuf_.res.Get(), trisBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        Dx12Device::transition(cmd, bvhNodesBuf_.res.Get(), bvhNodesBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);

        std::vector<MeshGpu> gpuMeshes;
        packMeshesMetadataOnly(cachedMeshes_, offsetMap_, gpuMeshes, &wallSurfacePlan_.wallTileBaseByIndex, &proxyBoxPlan_.proxyTileBaseByIndex);
        if (!gpuMeshes.empty()) {
            uint32_t mbBytes = static_cast<uint32_t>(gpuMeshes.size() * sizeof(MeshGpu));
            UploadAllocation up = dev.allocFrameUpload(mbBytes, 16);
            std::memcpy(up.cpuPtr, gpuMeshes.data(), mbBytes);
            Dx12Device::transition(cmd, meshesBuf_.res.Get(), meshesBuf_.state, D3D12_RESOURCE_STATE_COPY_DEST);
            cmd->CopyBufferRegion(meshesBuf_.res.Get(), 0, up.resource, up.offset, mbBytes);
            Dx12Device::transition(cmd, meshesBuf_.res.Get(), meshesBuf_.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        }
        {
            CapsulesBufferData capData;
            packCapsulesBuffer(cachedMeshes_, capData);
            UploadAllocation up = dev.allocFrameUpload(sizeof(CapsulesBufferData), 256);
            std::memcpy(up.cpuPtr, &capData, sizeof(CapsulesBufferData));
            Dx12Device::transition(cmd, capsulesBuf_.res.Get(), capsulesBuf_.state, D3D12_RESOURCE_STATE_COPY_DEST);
            cmd->CopyBufferRegion(capsulesBuf_.res.Get(), 0, up.resource, up.offset, sizeof(CapsulesBufferData));
            Dx12Device::transition(cmd, capsulesBuf_.res.Get(), capsulesBuf_.state, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
        }
        updateTlas(dev, cachedMeshes_, cmd);
    }

    QualityConfig qCfg = getQualityConfig(opts.quality);
    bool taaEnabled = opts.taaEnabled;
    bool softShadows = opts.softShadows;
    bool ssaoEnabled = opts.ssaoEnabled;
    bool rasterOnly = opts.rasterOnly;
    bool volActive = opts.volumetric.enabled && opts.volumetric.density > 1e-4f && lightCount_ > 0;

    int haltonIdx = (frameIndex_ % 16) + 1;
    Vec2 jitter = taaEnabled ? Vec2{halton(haltonIdx, 2) - 0.5f, halton(haltonIdx, 3) - 0.5f} : Vec2{0.0f, 0.0f};
    PrevCameraState prevState = prevCam_;
    prevState.historyValid = hasPrevCam_ && taaHistoryValid_ && taaEnabled;

    if (opts.giMethod != prevGiMethod_) {
        taaHistoryValid_ = false;
        giAccumCount_ = 0;
        hasInitialCascade_ = false;
        prevGiMethod_ = opts.giMethod;
    }

    UniformsData u{};
    packUniforms(
        u, cam, width, height, animTime, cameraMode, frameIndex_, scene,
        meshCount_, selectedMesh, opts.roomScale, lightCount_, opts.showRoom, qCfg.code,
        opts.walls, opts.debugCascadeBounds, opts.radianceVolume,
        prevState.historyValid ? &prevState : nullptr,
        jitter, 0.12f, taaEnabled, softShadows, tlasNodeCount_ > 0,
        opts.volumetric, ssaoEnabled, opts.ssaoIntensity, rasterOnly, opts.ibl,
        opts.debugProbeGrid, opts.debugProbeMode, opts.debugProbeScale, opts.debugProbeHideInvalid,
        studioMask, giAccumCount_, wallSurfacePlan_.wallFaceCount, opts.giMethod
    );

    // Upload UniformsCB into persistent uniformBuf_
    {
        UploadAllocation up = dev.allocFrameUpload(sizeof(UniformsData), 256);
        std::memcpy(up.cpuPtr, &u, sizeof(UniformsData));
        Dx12Device::transition(cmd, uniformBuf_.res.Get(), uniformBuf_.state, D3D12_RESOURCE_STATE_COPY_DEST);
        cmd->CopyBufferRegion(uniformBuf_.res.Get(), 0, up.resource, up.offset, sizeof(UniformsData));
        Dx12Device::transition(cmd, uniformBuf_.res.Get(), uniformBuf_.state, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    }

    // Build and upload Shadow Map Data in Rasterizer-Only mode
    uint32_t shadowRes = std::max(256u, std::min(2048u, opts.shadowResolution));
    uint32_t shadowSliceCount = 0;
    D3D12_GPU_VIRTUAL_ADDRESS shadowViewBaseGpuVa = 0;
    if (rasterOnly) {
        shadowSliceCount = buildShadowData(scene, animTime, opts.roomScale, opts.showRoom, opts.walls, opts.radianceVolume, shadowRes);
        uint32_t slBytes = static_cast<uint32_t>(shadowLightsScratch_.size() * sizeof(ShadowLightGpu));
        if (slBytes > shadowLightsBuf_.capacityBytes) {
            // Re-sync sized buffer safely if user has >31 lights
            dev.waitForGpu();
            shadowLightsBuf_.capacityBytes = slBytes * 2;
            shadowLightsBuf_.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
            dev.createDefaultBuffer(shadowLightsBuf_.capacityBytes, D3D12_RESOURCE_FLAG_NONE, shadowLightsBuf_.state, shadowLightsBuf_.res, L"ShadowLightsBuf");
        }
        {
            UploadAllocation up = dev.allocFrameUpload(slBytes, 16);
            std::memcpy(up.cpuPtr, shadowLightsScratch_.data(), slBytes);
            Dx12Device::transition(cmd, shadowLightsBuf_.res.Get(), shadowLightsBuf_.state, D3D12_RESOURCE_STATE_COPY_DEST);
            cmd->CopyBufferRegion(shadowLightsBuf_.res.Get(), 0, up.resource, up.offset, slBytes);
            Dx12Device::transition(cmd, shadowLightsBuf_.res.Get(), shadowLightsBuf_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            createSrvForStructuredBuffer(dev, shadowLightsBuf_, static_cast<uint32_t>(shadowLightsScratch_.size()), sizeof(ShadowLightGpu));
        }

        if (shadowSliceCount > 0) {
            ensureShadowSlices(dev, shadowSliceCount, shadowRes);
            uint32_t ssBytes = shadowSliceCount * sizeof(ShadowSliceGpu);
            UploadAllocation ssUp = dev.allocFrameUpload(ssBytes, 16);
            std::memcpy(ssUp.cpuPtr, shadowSlicesScratch_.data(), ssBytes);
            Dx12Device::transition(cmd, shadowSlicesBuf_.res.Get(), shadowSlicesBuf_.state, D3D12_RESOURCE_STATE_COPY_DEST);
            cmd->CopyBufferRegion(shadowSlicesBuf_.res.Get(), 0, ssUp.resource, ssUp.offset, ssBytes);
            Dx12Device::transition(cmd, shadowSlicesBuf_.res.Get(), shadowSlicesBuf_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            createSrvForStructuredBuffer(dev, shadowSlicesBuf_, shadowSliceCount, sizeof(ShadowSliceGpu));

            // Dynamic per-slice 256-byte aligned CBV buffer on frame upload ring
            uint32_t svBytes = shadowSliceCount * 256u;
            UploadAllocation svUp = dev.allocFrameUpload(svBytes, 256);
            for (uint32_t s = 0; s < shadowSliceCount; s++) {
                std::memcpy(svUp.cpuPtr + s * 256u, shadowViewScratch_[s].m.data(), 64);
            }
            shadowViewBaseGpuVa = svUp.gpuVa;
        }
    }

    D3D12_GPU_DESCRIPTOR_HANDLE space0Gpu = bindSpace0(dev);
    D3D12_GPU_DESCRIPTOR_HANDLE space2Gpu = bindSpace2(dev);

    // 1. Radiance Cascades + 3D Probe Grid Compute Passes
    uint32_t cascadePassesToRun = 0;
    if (opts.pendingBakePasses > 0) {
        cascadePassesToRun = opts.pendingBakePasses;
    } else if (!hasInitialCascade_) {
        cascadePassesToRun = 1;
    } else if (opts.lightingMode == LightingMode::Live) {
        if (frameIndex_ % qCfg.cascadeStride == 0) cascadePassesToRun = 1;
    } else if (opts.lightingMode == LightingMode::Interval) {
        uint32_t n = std::max(1u, opts.intervalN);
        if (frameIndex_ % n == 0) cascadePassesToRun = 1;
    }

    bool cascadesRan = (cascadePassesToRun > 0);
    if (cascadePassesToRun > 0) {
        cmd->SetComputeRootSignature(computeRs_.Get());
        cmd->SetComputeRootDescriptorTable(0, space0Gpu);

        bool runWallAtlas = wallSurfacePlan_.wallFaceCount > 0;
        bool runProxyAtlas = proxyBoxPlan_.proxyFaceCount > 0;
        bool use3dCascades = (opts.giMethod == GiMethod::Cascades3d);

        for (uint32_t pass = 0; pass < cascadePassesToRun; pass++) {
            uint32_t wp = writeParity_;
            uint32_t rp = 1u - wp;

            if (use3dCascades) {
                GpuBuffer& outPg = probeGridBuf_[wp];
                GpuBuffer& prevPg = probeGridBuf_[rp];
                Dx12Device::transition(cmd, rc3dDataBuf_.res.Get(), rc3dDataBuf_.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                Dx12Device::transition(cmd, rc3dLocalBuf_.res.Get(), rc3dLocalBuf_.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                Dx12Device::transition(cmd, prevPg.res.Get(), prevPg.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                D3D12_CPU_DESCRIPTOR_HANDLE rc3dUavs[2] = {rc3dDataBuf_.uav.cpu, rc3dLocalBuf_.uav.cpu};
                D3D12_CPU_DESCRIPTOR_HANDLE rc3dSrvs[6] = {
                    prevPg.srv.cpu,
                    dummyTex2d_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                };
                cmd->SetPipelineState(cascade3dPso_.Get());
                cmd->SetComputeRootDescriptorTable(1, dev.stageTableForFrame(rc3dUavs, 2));
                cmd->SetComputeRootDescriptorTable(2, dev.stageTableForFrame(rc3dSrvs, 6));
                for (int c = 3; c >= 0; c--) {
                    uint32_t rcConsts[4] = {static_cast<uint32_t>(c), pass, 0u, 0u};
                    cmd->SetComputeRoot32BitConstants(3, 4, rcConsts, 0);
                    cmd->Dispatch(kRc3dLevelCounts[c] / 64u, 1, 1);
                    Dx12Device::uavBarrier(cmd, rc3dDataBuf_.res.Get());
                }
                Dx12Device::uavBarrier(cmd, rc3dLocalBuf_.res.Get());

                Dx12Device::transition(cmd, rc3dDataBuf_.res.Get(), rc3dDataBuf_.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                Dx12Device::transition(cmd, rc3dLocalBuf_.res.Get(), rc3dLocalBuf_.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                Dx12Device::transition(cmd, outPg.res.Get(), outPg.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                D3D12_CPU_DESCRIPTOR_HANDLE finUavs[2] = {outPg.uav.cpu, dummyUavBuf_.uav.cpu};
                D3D12_CPU_DESCRIPTOR_HANDLE finSrvs[6] = {
                    prevPg.srv.cpu,
                    rc3dDataBuf_.srv.cpu,
                    rc3dLocalBuf_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                };
                cmd->SetPipelineState(cascade3dFinalizePso_.Get());
                cmd->SetComputeRootDescriptorTable(1, dev.stageTableForFrame(finUavs, 2));
                cmd->SetComputeRootDescriptorTable(2, dev.stageTableForFrame(finSrvs, 6));
                uint32_t finConsts[4] = {0u, pass, 0u, 0u};
                cmd->SetComputeRoot32BitConstants(3, 4, finConsts, 0);
                cmd->Dispatch((kProbeCount + 63) / 64, 1, 1);

                Dx12Device::uavBarrier(cmd, outPg.res.Get());
                Dx12Device::transition(cmd, outPg.res.Get(), outPg.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
                Dx12Device::transition(cmd, prevPg.res.Get(), prevPg.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
            } else {
                // Cascades c = 5 -> 0 (when enclosure room is active)
                if (opts.showRoom) {
                    cmd->SetPipelineState(cascadePso_.Get());
                    for (int c = static_cast<int>(kCascadeLevels) - 1; c >= 0; c--) {
                        GpuTexture& outC = cascadeTex_[wp][c];
                        Dx12Device::transition(cmd, outC.res.Get(), outC.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                        D3D12_CPU_DESCRIPTOR_HANDLE uavHandles[2] = {outC.uav.cpu, dummyUavBuf_.uav.cpu};
                        D3D12_CPU_DESCRIPTOR_HANDLE parentHandle = (c < static_cast<int>(kCascadeLevels) - 1)
                            ? cascadeTex_[wp][c + 1].srv.cpu
                            : dummyTex2d_.srv.cpu;
                        D3D12_CPU_DESCRIPTOR_HANDLE srvHandles[6] = {
                            parentHandle,
                            cascadeTex_[rp][0].srv.cpu,
                            wallAtlasTex_[rp].srv.cpu,
                            dummyTex2d_.srv.cpu,
                            dummyTex2d_.srv.cpu,
                            dummyTex2d_.srv.cpu,
                        };

                        cmd->SetComputeRootDescriptorTable(1, dev.stageTableForFrame(uavHandles, 2));
                        cmd->SetComputeRootDescriptorTable(2, dev.stageTableForFrame(srvHandles, 6));
                        uint32_t cConsts[4] = {static_cast<uint32_t>(c), 0u, 0u, 0u};
                        cmd->SetComputeRoot32BitConstants(3, 4, cConsts, 0);

                        cmd->Dispatch(kAtlasWidth / 8, kAtlasHeight / 8, 1);

                        Dx12Device::uavBarrier(cmd, outC.res.Get());
                        Dx12Device::transition(cmd, outC.res.Get(), outC.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
                    }
                }

                // 3D SH Probe Grid Dispatch (6912 probes / 64 threads = 108 groups)
                GpuBuffer& outPg = probeGridBuf_[wp];
                GpuBuffer& prevPg = probeGridBuf_[rp];
                Dx12Device::transition(cmd, outPg.res.Get(), outPg.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                Dx12Device::transition(cmd, prevPg.res.Get(), prevPg.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                D3D12_CPU_DESCRIPTOR_HANDLE pgUavs[2] = {outPg.uav.cpu, dummyUavBuf_.uav.cpu};
                D3D12_CPU_DESCRIPTOR_HANDLE pgSrvs[6] = {
                    cascadeTex_[wp][0].srv.cpu,
                    prevPg.srv.cpu,
                    dummyTex2d_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                    dummyTex2d_.srv.cpu,
                };
                cmd->SetPipelineState(probeGridPso_.Get());
                cmd->SetComputeRootDescriptorTable(1, dev.stageTableForFrame(pgUavs, 2));
                cmd->SetComputeRootDescriptorTable(2, dev.stageTableForFrame(pgSrvs, 6));
                uint32_t pgConsts[4] = {pass, 0u, 0u, 0u};
                cmd->SetComputeRoot32BitConstants(3, 4, pgConsts, 0);
                cmd->Dispatch((kProbeCount + 63) / 64, 1, 1);

                Dx12Device::uavBarrier(cmd, outPg.res.Get());
                Dx12Device::transition(cmd, outPg.res.Get(), outPg.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
                Dx12Device::transition(cmd, prevPg.res.Get(), prevPg.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);

                // 2D Surface Radiance Cascades for Custom/Mesh Walls (6 levels: C = 5 -> 0)
                if (runWallAtlas) {
                    GpuTexture& prevWa = wallAtlasTex_[rp];
                    Dx12Device::transition(cmd, prevWa.res.Get(), prevWa.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    cmd->SetPipelineState(wallAtlasPso_.Get());

                    for (int c = static_cast<int>(kCascadeLevels) - 1; c >= 0; c--) {
                        GpuTexture& outWa = (c == 0) ? wallAtlasTex_[wp] : wallCascadePyramids_[c - 1];
                        Dx12Device::transition(cmd, outWa.res.Get(), outWa.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                        D3D12_CPU_DESCRIPTOR_HANDLE waUavs[2] = {outWa.uav.cpu, dummyUavBuf_.uav.cpu};
                        D3D12_CPU_DESCRIPTOR_HANDLE wallParentHandle = (c + 1 < static_cast<int>(kCascadeLevels))
                            ? wallCascadePyramids_[c].srv.cpu
                            : prevWa.srv.cpu;
                        D3D12_CPU_DESCRIPTOR_HANDLE waSrvs[6] = {
                            wallParentHandle,
                            prevWa.srv.cpu,
                            cascadeTex_[wp][0].srv.cpu,
                            outPg.srv.cpu,
                            wallFacesBuf_.srv.cpu,
                            dummyTex2d_.srv.cpu,
                        };

                        cmd->SetComputeRootDescriptorTable(1, dev.stageTableForFrame(waUavs, 2));
                        cmd->SetComputeRootDescriptorTable(2, dev.stageTableForFrame(waSrvs, 6));
                        uint32_t waConsts[4] = {static_cast<uint32_t>(c), wallSurfacePlan_.wallFaceCount, 0u, 0u};
                        cmd->SetComputeRoot32BitConstants(3, 4, waConsts, 0);
                        cmd->Dispatch(kWallAtlasTileSize / 8, kWallAtlasTileSize / 8, wallSurfacePlan_.wallFaceCount);

                        Dx12Device::uavBarrier(cmd, outWa.res.Get());
                        Dx12Device::transition(cmd, outWa.res.Get(), outWa.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
                    }

                    Dx12Device::transition(cmd, prevWa.res.Get(), prevWa.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
                }

                // 2D Surface Radiance Cascades for Static Diffuse Mesh Proxy Boxes (6 levels: C = 5 -> 0, 64x64 per face, zero temporal accumulation)
                if (runProxyAtlas) {
                    GpuTexture& prevPa = proxyAtlasTex_[rp];
                    Dx12Device::transition(cmd, prevPa.res.Get(), prevPa.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    cmd->SetPipelineState(proxyAtlasPso_.Get());

                    for (int c = static_cast<int>(kCascadeLevels) - 1; c >= 0; c--) {
                        GpuTexture& outPa = (c == 0) ? proxyAtlasTex_[wp] : proxyCascadePyramids_[c - 1];
                        Dx12Device::transition(cmd, outPa.res.Get(), outPa.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                        D3D12_CPU_DESCRIPTOR_HANDLE paUavs[2] = {outPa.uav.cpu, dummyUavBuf_.uav.cpu};
                        D3D12_CPU_DESCRIPTOR_HANDLE proxyParentHandle = (c + 1 < static_cast<int>(kCascadeLevels))
                            ? proxyCascadePyramids_[c].srv.cpu
                            : prevPa.srv.cpu;
                        D3D12_CPU_DESCRIPTOR_HANDLE paSrvs[6] = {
                            proxyParentHandle,
                            prevPa.srv.cpu,
                            cascadeTex_[wp][0].srv.cpu,
                            wallAtlasTex_[wp].srv.cpu,
                            outPg.srv.cpu,
                            proxyFacesBuf_.srv.cpu,
                        };

                        cmd->SetComputeRootDescriptorTable(1, dev.stageTableForFrame(paUavs, 2));
                        cmd->SetComputeRootDescriptorTable(2, dev.stageTableForFrame(paSrvs, 6));
                        uint32_t paConsts[4] = {static_cast<uint32_t>(c), proxyBoxPlan_.proxyFaceCount, 0u, 0u};
                        cmd->SetComputeRoot32BitConstants(3, 4, paConsts, 0);
                        cmd->Dispatch(kProxyTileSize / 8, kProxyTileSize / 8, proxyBoxPlan_.proxyFaceCount);

                        Dx12Device::uavBarrier(cmd, outPa.res.Get());
                        Dx12Device::transition(cmd, outPa.res.Get(), outPa.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
                    }

                    Dx12Device::transition(cmd, prevPa.res.Get(), prevPa.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
                }
            }

            displayParity_ = writeParity_;
            writeParity_ = 1u - writeParity_;
            hasInitialCascade_ = true;
            cascadeTickCount_ += 1;
            giAccumCount_ += 1;
        }
    }

    // 2. Hardware Shadow Map Passes (Rasterizer-Only mode)
    if (rasterOnly && shadowSliceCount > 0) {
        Dx12Device::transition(cmd, shadowTex_.Get(), shadowTexState_, D3D12_RESOURCE_STATE_DEPTH_WRITE);

        D3D12_VIEWPORT shVp{0.0f, 0.0f, static_cast<float>(shadowRes_), static_cast<float>(shadowRes_), 0.0f, 1.0f};
        D3D12_RECT shSc{0, 0, static_cast<LONG>(shadowRes_), static_cast<LONG>(shadowRes_)};
        cmd->RSSetViewports(1, &shVp);
        cmd->RSSetScissorRects(1, &shSc);
        cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        cmd->SetGraphicsRootSignature(shadowRs_.Get());
        cmd->SetGraphicsRootDescriptorTable(0, space0Gpu);

        for (uint32_t s = 0; s < shadowSliceCount; s++) {
            D3D12_CPU_DESCRIPTOR_HANDLE dsv = shadowSliceDsvs_[s].cpu;
            cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsv);
            cmd->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
            cmd->SetGraphicsRootConstantBufferView(1, shadowViewBaseGpuVa + static_cast<uint64_t>(s) * 256u);

            if (!gbufferDraws_.empty()) {
                cmd->SetPipelineState(shTriPso_.Get());
                for (const auto& dr : gbufferDraws_) {
                    cmd->SetGraphicsRoot32BitConstant(2, dr.meshIndex, 0);
                    cmd->DrawInstanced(dr.vertexCount, 1, 0, 0);
                }
            }
            if (!boxIndices_.empty()) {
                cmd->SetPipelineState(shBoxPso_.Get());
                for (uint32_t idx : boxIndices_) {
                    cmd->SetGraphicsRoot32BitConstant(2, idx, 0);
                    cmd->DrawInstanced(60, 1, 0, 0);
                }
            }
            if (!sphereIndices_.empty()) {
                cmd->SetPipelineState(shSpherePso_.Get());
                for (uint32_t idx : sphereIndices_) {
                    cmd->SetGraphicsRoot32BitConstant(2, idx, 0);
                    cmd->DrawInstanced(2304, 1, 0, 0);
                }
            }
            if (opts.showRoom) {
                cmd->SetPipelineState(shRoomPso_.Get());
                cmd->SetGraphicsRoot32BitConstant(2, 0, 0);
                cmd->DrawInstanced(432, 1, 0, 0);
            }
            if (scene == 1) {
                cmd->SetPipelineState(shSwarmPso_.Get());
                cmd->SetGraphicsRoot32BitConstant(2, 0, 0);
                cmd->DrawInstanced(1152, 9, 0, 0);
            }
        }

        Dx12Device::transition(cmd, shadowTex_.Get(), shadowTexState_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // 3. Hybrid Primary G-Buffer Pass
    D3D12_VIEWPORT fullVp{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    D3D12_RECT fullSc{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    cmd->RSSetViewports(1, &fullVp);
    cmd->RSSetScissorRects(1, &fullSc);
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    cmd->SetGraphicsRootSignature(mainGraphicsRs_.Get());
    cmd->SetGraphicsRootDescriptorTable(0, space0Gpu);
    cmd->SetGraphicsRootDescriptorTable(2, space2Gpu);

    D3D12_CPU_DESCRIPTOR_HANDLE dummySpace1[9];
    for (int k = 0; k < 9; k++) dummySpace1[k] = dummyTex2d_.srv.cpu;
    D3D12_GPU_DESCRIPTOR_HANDLE dummySpace1Gpu = dev.stageTableForFrame(dummySpace1, 9);
    cmd->SetGraphicsRootDescriptorTable(1, dummySpace1Gpu);

    {
        Dx12Device::transition(cmd, gbNorm_.res.Get(), gbNorm_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        Dx12Device::transition(cmd, gbUv_.res.Get(), gbUv_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        Dx12Device::transition(cmd, gbDepthVal_.res.Get(), gbDepthVal_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        Dx12Device::transition(cmd, gbHwDepth_.res.Get(), gbHwDepth_.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);

        D3D12_CPU_DESCRIPTOR_HANDLE rtvs[3] = {gbNorm_.rtv.cpu, gbUv_.rtv.cpu, gbDepthVal_.rtv.cpu};
        cmd->OMSetRenderTargets(3, rtvs, FALSE, &gbHwDepth_.dsv.cpu);
        const float cZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float cNeg1[4] = {-1.0f, 0.0f, 0.0f, 0.0f};
        cmd->ClearRenderTargetView(rtvs[0], cZero, 0, nullptr);
        cmd->ClearRenderTargetView(rtvs[1], cZero, 0, nullptr);
        cmd->ClearRenderTargetView(rtvs[2], cNeg1, 0, nullptr);
        cmd->ClearDepthStencilView(gbHwDepth_.dsv.cpu, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);

        if (!gbufferDraws_.empty()) {
            cmd->SetPipelineState(gbTriPso_.Get());
            for (const auto& dr : gbufferDraws_) {
                cmd->SetGraphicsRoot32BitConstant(3, dr.meshIndex, 0);
                cmd->DrawInstanced(dr.vertexCount, 1, 0, 0);
            }
        }
        if (rasterOnly) {
            if (!boxIndices_.empty()) {
                cmd->SetPipelineState(gbBoxPso_.Get());
                for (uint32_t idx : boxIndices_) {
                    cmd->SetGraphicsRoot32BitConstant(3, idx, 0);
                    cmd->DrawInstanced(60, 1, 0, 0);
                }
            }
            if (!sphereIndices_.empty()) {
                cmd->SetPipelineState(gbSpherePso_.Get());
                for (uint32_t idx : sphereIndices_) {
                    cmd->SetGraphicsRoot32BitConstant(3, idx, 0);
                    cmd->DrawInstanced(2304, 1, 0, 0);
                }
            }
            if (opts.showRoom) {
                cmd->SetPipelineState(gbRoomPso_.Get());
                cmd->SetGraphicsRoot32BitConstant(3, 0, 0);
                cmd->DrawInstanced(432, 1, 0, 0);
            }
            if (scene == 1) {
                cmd->SetPipelineState(gbSwarmPso_.Get());
                cmd->SetGraphicsRoot32BitConstant(3, 0, 0);
                cmd->DrawInstanced(1152, 9, 0, 0);
            }
            if (lightCount_ > 0) {
                cmd->SetPipelineState(gbFixturePso_.Get());
                cmd->SetGraphicsRoot32BitConstant(3, 0, 0);
                cmd->DrawInstanced(1728, lightCount_, 0, 0);
            }
        }

        Dx12Device::transition(cmd, gbNorm_.res.Get(), gbNorm_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        Dx12Device::transition(cmd, gbUv_.res.Get(), gbUv_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        Dx12Device::transition(cmd, gbDepthVal_.res.Get(), gbDepthVal_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // 4. G-Buffer Resolve Pass (needed when SSAO or Volumetric is active)
    if (ssaoEnabled || volActive) {
        Dx12Device::transition(cmd, sceneNorm_.res.Get(), sceneNorm_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        Dx12Device::transition(cmd, sceneDepth_.res.Get(), sceneDepth_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);

        D3D12_CPU_DESCRIPTOR_HANDLE rtvs[2] = {sceneNorm_.rtv.cpu, sceneDepth_.rtv.cpu};
        cmd->OMSetRenderTargets(2, rtvs, FALSE, nullptr);
        const float cZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float cNeg1[4] = {-1.0f, 0.0f, 0.0f, 0.0f};
        cmd->ClearRenderTargetView(rtvs[0], cZero, 0, nullptr);
        cmd->ClearRenderTargetView(rtvs[1], cNeg1, 0, nullptr);

        D3D12_CPU_DESCRIPTOR_HANDLE srvs[9] = {
            gbNorm_.srv.cpu, gbDepthVal_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu
        };
        cmd->SetPipelineState(gbufResolvePso_.Get());
        cmd->SetGraphicsRootDescriptorTable(1, dev.stageTableForFrame(srvs, 9));
        cmd->DrawInstanced(3, 1, 0, 0);

        Dx12Device::transition(cmd, sceneNorm_.res.Get(), sceneNorm_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        Dx12Device::transition(cmd, sceneDepth_.res.Get(), sceneDepth_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // 5. Half-Res SSAO + Separable Bilateral Blur
    D3D12_VIEWPORT halfVp{0.0f, 0.0f, static_cast<float>(ssaoBlur_.width), static_cast<float>(ssaoBlur_.height), 0.0f, 1.0f};
    D3D12_RECT halfSc{0, 0, static_cast<LONG>(ssaoBlur_.width), static_cast<LONG>(ssaoBlur_.height)};

    if (ssaoEnabled) {
        cmd->RSSetViewports(1, &halfVp);
        cmd->RSSetScissorRects(1, &halfSc);

        // 5a. Raw SSAO
        Dx12Device::transition(cmd, ssaoRaw_.res.Get(), ssaoRaw_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        cmd->OMSetRenderTargets(1, &ssaoRaw_.rtv.cpu, FALSE, nullptr);
        D3D12_CPU_DESCRIPTOR_HANDLE rawSrvs[9] = {
            sceneNorm_.srv.cpu, sceneDepth_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu
        };
        cmd->SetPipelineState(ssaoPso_.Get());
        cmd->SetGraphicsRootDescriptorTable(1, dev.stageTableForFrame(rawSrvs, 9));
        cmd->DrawInstanced(3, 1, 0, 0);
        Dx12Device::transition(cmd, ssaoRaw_.res.Get(), ssaoRaw_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

        // 5b. Horizontal Blur
        Dx12Device::transition(cmd, ssaoTmp_.res.Get(), ssaoTmp_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        cmd->OMSetRenderTargets(1, &ssaoTmp_.rtv.cpu, FALSE, nullptr);
        D3D12_CPU_DESCRIPTOR_HANDLE hSrvs[9] = {
            ssaoRaw_.srv.cpu, sceneNorm_.srv.cpu, sceneDepth_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu
        };
        cmd->SetPipelineState(ssaoBlurHPso_.Get());
        cmd->SetGraphicsRootDescriptorTable(1, dev.stageTableForFrame(hSrvs, 9));
        cmd->DrawInstanced(3, 1, 0, 0);
        Dx12Device::transition(cmd, ssaoTmp_.res.Get(), ssaoTmp_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

        // 5c. Vertical Blur
        Dx12Device::transition(cmd, ssaoBlur_.res.Get(), ssaoBlur_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        cmd->OMSetRenderTargets(1, &ssaoBlur_.rtv.cpu, FALSE, nullptr);
        D3D12_CPU_DESCRIPTOR_HANDLE vSrvs[9] = {
            ssaoTmp_.srv.cpu, sceneNorm_.srv.cpu, sceneDepth_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu
        };
        cmd->SetPipelineState(ssaoBlurVPso_.Get());
        cmd->SetGraphicsRootDescriptorTable(1, dev.stageTableForFrame(vSrvs, 9));
        cmd->DrawInstanced(3, 1, 0, 0);
        Dx12Device::transition(cmd, ssaoBlur_.res.Get(), ssaoBlur_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // 6. Half-Res Volumetric Single-Scattering Pass
    if (volActive) {
        cmd->RSSetViewports(1, &halfVp);
        cmd->RSSetScissorRects(1, &halfSc);

        Dx12Device::transition(cmd, volTex_.res.Get(), volTex_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        cmd->OMSetRenderTargets(1, &volTex_.rtv.cpu, FALSE, nullptr);
        D3D12_CPU_DESCRIPTOR_HANDLE volSrvs[9] = {
            sceneDepth_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu
        };
        cmd->SetPipelineState(volPso_.Get());
        cmd->SetGraphicsRootDescriptorTable(1, dev.stageTableForFrame(volSrvs, 9));
        cmd->DrawInstanced(3, 1, 0, 0);
        Dx12Device::transition(cmd, volTex_.res.Get(), volTex_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // 7. Full-Res HDR Lighting & GI Image Pass
    cmd->RSSetViewports(1, &fullVp);
    cmd->RSSetScissorRects(1, &fullSc);
    {
        Dx12Device::transition(cmd, imgHdr_.res.Get(), imgHdr_.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        cmd->OMSetRenderTargets(1, &imgHdr_.rtv.cpu, FALSE, nullptr);

        D3D12_CPU_DESCRIPTOR_HANDLE imgSrvs[9] = {
            cascadeTex_[displayParity_][0].srv.cpu,
            probeGridBuf_[displayParity_].srv.cpu,
            gbNorm_.srv.cpu,
            gbUv_.srv.cpu,
            gbDepthVal_.srv.cpu,
            ssaoBlur_.srv.cpu,
            volTex_.srv.cpu,
            wallAtlasTex_[displayParity_].srv.cpu,
            proxyAtlasTex_[displayParity_].srv.cpu,
        };
        cmd->SetPipelineState(imagePso_.Get());
        cmd->SetGraphicsRootDescriptorTable(1, dev.stageTableForFrame(imgSrvs, 9));
        cmd->DrawInstanced(3, 1, 0, 0);
        Dx12Device::transition(cmd, imgHdr_.res.Get(), imgHdr_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // 8. TAA + ACES Tonemap + Debug Cascade/Probe Grid Overlay -> Swapchain Backbuffer (SRGB) & History
    {
        uint32_t readHist = 1u - taaWriteIdx_;
        uint32_t writeHist = taaWriteIdx_;

        D3D12_RESOURCE_BARRIER bbIn{};
        bbIn.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bbIn.Transition.pResource = dev.currentBackBuffer();
        bbIn.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        bbIn.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        bbIn.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
        cmd->ResourceBarrier(1, &bbIn);

        Dx12Device::transition(cmd, taaHist_[writeHist].res.Get(), taaHist_[writeHist].state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        Dx12Device::transition(cmd, taaHist_[readHist].res.Get(), taaHist_[readHist].state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

        D3D12_CPU_DESCRIPTOR_HANDLE rtvs[2] = {dev.currentBackBufferRtv(), taaHist_[writeHist].rtv.cpu};
        cmd->OMSetRenderTargets(2, rtvs, FALSE, nullptr);

        D3D12_CPU_DESCRIPTOR_HANDLE taaSrvs[9] = {
            imgHdr_.srv.cpu,
            taaHist_[readHist].srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu, dummyTex2d_.srv.cpu,
            dummyTex2d_.srv.cpu
        };
        cmd->SetPipelineState(taaPso_.Get());
        cmd->SetGraphicsRootDescriptorTable(1, dev.stageTableForFrame(taaSrvs, 9));
        cmd->DrawInstanced(3, 1, 0, 0);

        Dx12Device::transition(cmd, taaHist_[writeHist].res.Get(), taaHist_[writeHist].state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

        // Leave dev.currentBackBuffer() in D3D12_RESOURCE_STATE_RENDER_TARGET so caller can capture PNG / render UI.
        taaWriteIdx_ = 1u - taaWriteIdx_;
        taaHistoryValid_ = true;
    }

    CameraBasis cb = cam.basis();
    prevCam_.pos = cam.pos;
    prevCam_.right = cb.right;
    prevCam_.up = cb.up;
    prevCam_.forward = cb.forward;
    hasPrevCam_ = true;
    frameIndex_++;
    return cascadesRan;
}

} // namespace dx12
