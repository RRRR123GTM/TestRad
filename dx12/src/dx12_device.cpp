#include "dx12_device.h"

#include <algorithm>
#include <cstring>

namespace dx12 {

namespace {

inline D3D12_HEAP_PROPERTIES makeHeapProps(D3D12_HEAP_TYPE type) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = type;
    hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    hp.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    return hp;
}

inline D3D12_RESOURCE_DESC makeBufferDesc(uint64_t sizeBytes, D3D12_RESOURCE_FLAGS flags) {
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = std::max<uint64_t>(256u, sizeBytes);
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    return rd;
}

std::string wideToUtf8(const wchar_t* w) {
    if (!w) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return {};
    std::string out(static_cast<size_t>(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), len, nullptr, nullptr);
    return out;
}

} // namespace

bool Dx12Device::init(HWND hwnd, uint32_t width, uint32_t height, std::string& outError) {
    width_ = std::max(1u, width);
    height_ = std::max(1u, height);

    UINT dxgiFlags = 0;
#if defined(_DEBUG)
    {
        ComPtr<ID3D12Debug> debugCtrl;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debugCtrl)))) {
            debugCtrl->EnableDebugLayer();
            dxgiFlags |= DXGI_CREATE_FACTORY_DEBUG;
        }
    }
#endif

    if (FAILED(CreateDXGIFactory2(dxgiFlags, IID_PPV_ARGS(&factory_)))) {
        outError = "Failed to create DXGI 1.6 factory.";
        return false;
    }

    BOOL tearing = FALSE;
    if (SUCCEEDED(factory_->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing)))) {
        allowTearing_ = (tearing == TRUE);
    }

    ComPtr<IDXGIAdapter1> chosenAdapter;
    DXGI_ADAPTER_DESC1 chosenDesc{};
    for (UINT i = 0;; i++) {
        ComPtr<IDXGIAdapter1> cand;
        if (factory_->EnumAdapterByGpuPreference(
                i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&cand)) == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        DXGI_ADAPTER_DESC1 desc{};
        cand->GetDesc1(&desc);
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        if (SUCCEEDED(D3D12CreateDevice(cand.Get(), D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), nullptr))) {
            chosenAdapter = cand;
            chosenDesc = desc;
            break;
        }
    }

    if (!chosenAdapter) {
        outError = "No DirectX 12 hardware adapter supporting D3D_FEATURE_LEVEL_12_0 found.";
        return false;
    }

    if (FAILED(D3D12CreateDevice(chosenAdapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device_)))) {
        outError = "D3D12CreateDevice failed.";
        return false;
    }

    adapterName_ = wideToUtf8(chosenDesc.Description);
    dedicatedVramMb_ = chosenDesc.DedicatedVideoMemory / (1024ull * 1024ull);

    D3D12_FEATURE_DATA_D3D12_OPTIONS opts{};
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts)))) {
        bindingTier_ = opts.ResourceBindingTier;
    }

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    if (FAILED(device_->CreateCommandQueue(&qd, IID_PPV_ARGS(&cmdQueue_)))) {
        outError = "CreateCommandQueue failed.";
        return false;
    }

    DXGI_SWAP_CHAIN_DESC1 scd{};
    scd.Width = width_;
    scd.Height = height_;
    scd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    scd.SampleDesc.Count = 1;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = kFrameCount;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scd.Flags = allowTearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;

    ComPtr<IDXGISwapChain1> sc1;
    if (FAILED(factory_->CreateSwapChainForHwnd(cmdQueue_.Get(), hwnd, &scd, nullptr, nullptr, &sc1))) {
        outError = "CreateSwapChainForHwnd failed.";
        return false;
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    sc1.As(&swapchain_);
    backBufferIdx_ = swapchain_->GetCurrentBackBufferIndex();

    auto makeHeap = [&](D3D12_DESCRIPTOR_HEAP_TYPE type, UINT num, D3D12_DESCRIPTOR_HEAP_FLAGS flags, ComPtr<ID3D12DescriptorHeap>& out) -> bool {
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = type;
        hd.NumDescriptors = num;
        hd.Flags = flags;
        return SUCCEEDED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&out)));
    };

    if (!makeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 64, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, rtvHeap_) ||
        !makeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 128, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, dsvHeap_) ||
        !makeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1024, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, cpuSrvHeap_) ||
        !makeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kImGuiSrvReserved + kFrameCount * kGpuDescsPerFrame, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, gpuSrvHeap_)) {
        outError = "Failed to create D3D12 descriptor heaps.";
        return false;
    }

    rtvStride_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    dsvStride_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    srvStride_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    // Reserve SRGB & UNORM RTV slots for swapchain backbuffers
    for (uint32_t i = 0; i < kFrameCount; i++) {
        backBufferRtvs_[i] = allocCpuRtv();
        backBufferUiRtvs_[i] = allocCpuRtv();
    }
    createBackBufferViews();

    for (uint32_t i = 0; i < kFrameCount; i++) {
        if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&cmdAllocs_[i])))) {
            outError = "CreateCommandAllocator failed.";
            return false;
        }
        if (!createUploadBuffer(kFrameUploadBytes, frameUploadBuf_[i], &frameUploadMapped_[i], L"FrameUploadRing")) {
            outError = "Failed to create per-frame upload ring buffer.";
            return false;
        }
    }

    if (FAILED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cmdAllocs_[0].Get(), nullptr, IID_PPV_ARGS(&cmdList_)))) {
        outError = "CreateCommandList failed.";
        return false;
    }
    cmdList_->Close();

    if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&copyAlloc_))) ||
        FAILED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, copyAlloc_.Get(), nullptr, IID_PPV_ARGS(&copyList_)))) {
        outError = "Failed to create upload command list.";
        return false;
    }
    copyList_->Close();

    if (FAILED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) {
        outError = "CreateFence failed.";
        return false;
    }
    fenceEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent_) {
        outError = "CreateEvent failed.";
        return false;
    }

    return true;
}

void Dx12Device::shutdown() {
    waitForGpu();
    if (fenceEvent_) {
        CloseHandle(fenceEvent_);
        fenceEvent_ = nullptr;
    }
    captureReadback_.Reset();
    for (uint32_t i = 0; i < kFrameCount; i++) {
        backBuffers_[i].Reset();
        frameUploadBuf_[i].Reset();
        cmdAllocs_[i].Reset();
    }
    cmdList_.Reset();
    copyList_.Reset();
    copyAlloc_.Reset();
    fence_.Reset();
    rtvHeap_.Reset();
    dsvHeap_.Reset();
    cpuSrvHeap_.Reset();
    gpuSrvHeap_.Reset();
    swapchain_.Reset();
    cmdQueue_.Reset();
    device_.Reset();
    factory_.Reset();
}

void Dx12Device::createBackBufferViews() {
    D3D12_RENDER_TARGET_VIEW_DESC srgbDesc{};
    srgbDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    srgbDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;

    D3D12_RENDER_TARGET_VIEW_DESC unormDesc{};
    unormDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    unormDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;

    for (uint32_t i = 0; i < kFrameCount; i++) {
        backBuffers_[i].Reset();
        swapchain_->GetBuffer(i, IID_PPV_ARGS(&backBuffers_[i]));
        device_->CreateRenderTargetView(backBuffers_[i].Get(), &srgbDesc, backBufferRtvs_[i].cpu);
        device_->CreateRenderTargetView(backBuffers_[i].Get(), &unormDesc, backBufferUiRtvs_[i].cpu);
    }
}

void Dx12Device::resizeSwapchain(uint32_t width, uint32_t height) {
    uint32_t w = std::max(1u, width);
    uint32_t h = std::max(1u, height);
    if (w == width_ && h == height_) return;

    waitForGpu();
    captureReadback_.Reset();
    for (uint32_t i = 0; i < kFrameCount; i++) {
        backBuffers_[i].Reset();
    }
    UINT flags = allowTearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    swapchain_->ResizeBuffers(kFrameCount, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, flags);
    width_ = w;
    height_ = h;
    backBufferIdx_ = swapchain_->GetCurrentBackBufferIndex();
    createBackBufferViews();
}

void Dx12Device::waitForGpu() {
    if (!cmdQueue_ || !fence_ || !fenceEvent_) return;
    uint64_t val = ++fenceCounter_;
    cmdQueue_->Signal(fence_.Get(), val);
    if (fence_->GetCompletedValue() < val) {
        fence_->SetEventOnCompletion(val, fenceEvent_);
        WaitForSingleObject(fenceEvent_, INFINITE);
    }
    for (uint32_t i = 0; i < kFrameCount; i++) {
        frameFenceValues_[i] = val;
    }
}

ID3D12GraphicsCommandList* Dx12Device::beginFrame() {
    frameIdx_ = (frameIdx_ + 1) % kFrameCount;
    uint64_t completed = fence_->GetCompletedValue();
    if (completed < frameFenceValues_[frameIdx_]) {
        fence_->SetEventOnCompletion(frameFenceValues_[frameIdx_], fenceEvent_);
        WaitForSingleObject(fenceEvent_, INFINITE);
    }

    gpuSrvFrameCursors_[frameIdx_] = 0;
    frameUploadCursor_[frameIdx_] = 0;

    cmdAllocs_[frameIdx_]->Reset();
    cmdList_->Reset(cmdAllocs_[frameIdx_].Get(), nullptr);

    ID3D12DescriptorHeap* heaps[] = {gpuSrvHeap_.Get()};
    cmdList_->SetDescriptorHeaps(1, heaps);
    backBufferIdx_ = swapchain_->GetCurrentBackBufferIndex();
    return cmdList_.Get();
}

void Dx12Device::endFrameAndPresent(bool vsync) {
    cmdList_->Close();
    ID3D12CommandList* lists[] = {cmdList_.Get()};
    cmdQueue_->ExecuteCommandLists(1, lists);

    UINT syncInterval = vsync ? 1 : 0;
    UINT presentFlags = (!vsync && allowTearing_) ? DXGI_PRESENT_ALLOW_TEARING : 0;
    swapchain_->Present(syncInterval, presentFlags);

    uint64_t val = ++fenceCounter_;
    cmdQueue_->Signal(fence_.Get(), val);
    frameFenceValues_[frameIdx_] = val;
}

bool Dx12Device::recordBackBufferCapture(ID3D12GraphicsCommandList* cmd) {
    captureW_ = width_;
    captureH_ = height_;
    captureRowPitch_ = (captureW_ * 4u + 255u) & ~255u;
    uint64_t totalBytes = static_cast<uint64_t>(captureRowPitch_) * captureH_;

    captureReadback_.Reset();
    auto hp = makeHeapProps(D3D12_HEAP_TYPE_READBACK);
    auto rd = makeBufferDesc(totalBytes, D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&captureReadback_)))) {
        return false;
    }

    D3D12_RESOURCE_BARRIER toSrc{};
    toSrc.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    toSrc.Transition.pResource = currentBackBuffer();
    toSrc.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    toSrc.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    toSrc.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    cmd->ResourceBarrier(1, &toSrc);

    D3D12_TEXTURE_COPY_LOCATION srcLoc{};
    srcLoc.pResource = currentBackBuffer();
    srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    srcLoc.SubresourceIndex = 0;

    D3D12_TEXTURE_COPY_LOCATION dstLoc{};
    dstLoc.pResource = captureReadback_.Get();
    dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dstLoc.PlacedFootprint.Offset = 0;
    dstLoc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    dstLoc.PlacedFootprint.Footprint.Width = captureW_;
    dstLoc.PlacedFootprint.Footprint.Height = captureH_;
    dstLoc.PlacedFootprint.Footprint.Depth = 1;
    dstLoc.PlacedFootprint.Footprint.RowPitch = captureRowPitch_;
    cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);

    D3D12_RESOURCE_BARRIER toRt = toSrc;
    toRt.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    toRt.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    cmd->ResourceBarrier(1, &toRt);
    return true;
}

bool Dx12Device::finishBackBufferCapture(std::vector<uint8_t>& outRgba, uint32_t& outW, uint32_t& outH) {
    if (!captureReadback_ || captureW_ == 0 || captureH_ == 0) return false;
    waitForGpu();

    uint64_t totalBytes = static_cast<uint64_t>(captureRowPitch_) * captureH_;
    D3D12_RANGE range{0, static_cast<SIZE_T>(totalBytes)};
    uint8_t* mapped = nullptr;
    if (FAILED(captureReadback_->Map(0, &range, reinterpret_cast<void**>(&mapped)))) {
        captureReadback_.Reset();
        return false;
    }

    outW = captureW_;
    outH = captureH_;
    outRgba.resize(static_cast<size_t>(captureW_) * captureH_ * 4u);
    for (uint32_t y = 0; y < captureH_; y++) {
        const uint8_t* srcRow = mapped + static_cast<size_t>(y) * captureRowPitch_;
        uint8_t* dstRow = outRgba.data() + static_cast<size_t>(y) * captureW_ * 4u;
        std::memcpy(dstRow, srcRow, static_cast<size_t>(captureW_) * 4u);
        for (uint32_t x = 0; x < captureW_; x++) {
            dstRow[x * 4u + 3u] = 255u;
        }
    }

    D3D12_RANGE emptyRange{0, 0};
    captureReadback_->Unmap(0, &emptyRange);
    captureReadback_.Reset();
    return true;
}

CpuDesc Dx12Device::allocCpuSrvUavCbv() {
    CpuDesc out;
    out.index = cpuSrvCursor_++;
    out.cpu = cpuSrvHeap_->GetCPUDescriptorHandleForHeapStart();
    out.cpu.ptr += static_cast<SIZE_T>(out.index) * srvStride_;
    return out;
}

CpuDesc Dx12Device::allocCpuRtv() {
    CpuDesc out;
    out.index = rtvCursor_++;
    out.cpu = rtvHeap_->GetCPUDescriptorHandleForHeapStart();
    out.cpu.ptr += static_cast<SIZE_T>(out.index) * rtvStride_;
    return out;
}

CpuDesc Dx12Device::allocCpuDsv() {
    CpuDesc out;
    out.index = dsvCursor_++;
    out.cpu = dsvHeap_->GetCPUDescriptorHandleForHeapStart();
    out.cpu.ptr += static_cast<SIZE_T>(out.index) * dsvStride_;
    return out;
}

void Dx12Device::resetCpuDsvFrom(uint32_t startIndex) {
    dsvCursor_ = startIndex;
}

D3D12_CPU_DESCRIPTOR_HANDLE Dx12Device::imguiSrvCpuDesc() const {
    return gpuSrvHeap_->GetCPUDescriptorHandleForHeapStart();
}

D3D12_GPU_DESCRIPTOR_HANDLE Dx12Device::imguiSrvGpuDesc() const {
    return gpuSrvHeap_->GetGPUDescriptorHandleForHeapStart();
}

D3D12_GPU_DESCRIPTOR_HANDLE Dx12Device::stageTableForFrame(const D3D12_CPU_DESCRIPTOR_HANDLE* srcHandles, uint32_t count) {
    uint32_t baseSlot = kImGuiSrvReserved + frameIdx_ * kGpuDescsPerFrame + gpuSrvFrameCursors_[frameIdx_];
    gpuSrvFrameCursors_[frameIdx_] += count;

    D3D12_CPU_DESCRIPTOR_HANDLE dstCpu = gpuSrvHeap_->GetCPUDescriptorHandleForHeapStart();
    dstCpu.ptr += static_cast<SIZE_T>(baseSlot) * srvStride_;
    D3D12_GPU_DESCRIPTOR_HANDLE dstGpu = gpuSrvHeap_->GetGPUDescriptorHandleForHeapStart();
    dstGpu.ptr += static_cast<UINT64>(baseSlot) * srvStride_;

    for (uint32_t i = 0; i < count; i++) {
        D3D12_CPU_DESCRIPTOR_HANDLE curDst{dstCpu.ptr + static_cast<SIZE_T>(i) * srvStride_};
        device_->CopyDescriptorsSimple(1, curDst, srcHandles[i], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    return dstGpu;
}

UploadAllocation Dx12Device::allocFrameUpload(uint32_t sizeBytes, uint32_t alignment) {
    uint32_t mask = alignment - 1;
    uint32_t offset = (frameUploadCursor_[frameIdx_] + mask) & ~mask;
    if (offset + sizeBytes > kFrameUploadBytes) {
        offset = 0;
    }
    frameUploadCursor_[frameIdx_] = offset + sizeBytes;

    UploadAllocation alloc;
    alloc.cpuPtr = frameUploadMapped_[frameIdx_] + offset;
    alloc.gpuVa = frameUploadBuf_[frameIdx_]->GetGPUVirtualAddress() + offset;
    alloc.resource = frameUploadBuf_[frameIdx_].Get();
    alloc.offset = offset;
    return alloc;
}

bool Dx12Device::createDefaultBuffer(
    uint64_t sizeBytes,
    D3D12_RESOURCE_FLAGS flags,
    D3D12_RESOURCE_STATES initialState,
    ComPtr<ID3D12Resource>& outRes,
    const wchar_t* debugName
) {
    auto hp = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    auto rd = makeBufferDesc(sizeBytes, flags);
    if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initialState, nullptr, IID_PPV_ARGS(&outRes)))) {
        return false;
    }
    if (debugName) outRes->SetName(debugName);
    return true;
}

bool Dx12Device::createUploadBuffer(
    uint64_t sizeBytes,
    ComPtr<ID3D12Resource>& outRes,
    uint8_t** outMapped,
    const wchar_t* debugName
) {
    auto hp = makeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
    auto rd = makeBufferDesc(sizeBytes, D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&outRes)))) {
        return false;
    }
    if (debugName) outRes->SetName(debugName);
    if (outMapped) {
        D3D12_RANGE readRange{0, 0};
        outRes->Map(0, &readRange, reinterpret_cast<void**>(outMapped));
    }
    return true;
}

bool Dx12Device::uploadBufferSync(
    ID3D12Resource* dstBuffer,
    uint64_t dstOffset,
    const void* data,
    uint64_t sizeBytes,
    D3D12_RESOURCE_STATES stateBefore,
    D3D12_RESOURCE_STATES stateAfter
) {
    if (sizeBytes == 0 || !data) return true;
    waitForGpu();

    ComPtr<ID3D12Resource> staging;
    uint8_t* mapped = nullptr;
    if (!createUploadBuffer(sizeBytes, staging, &mapped, L"StagingBuf")) return false;
    std::memcpy(mapped, data, static_cast<size_t>(sizeBytes));
    staging->Unmap(0, nullptr);

    copyAlloc_->Reset();
    copyList_->Reset(copyAlloc_.Get(), nullptr);

    D3D12_RESOURCE_STATES s = stateBefore;
    transition(copyList_.Get(), dstBuffer, s, D3D12_RESOURCE_STATE_COPY_DEST);
    copyList_->CopyBufferRegion(dstBuffer, dstOffset, staging.Get(), 0, sizeBytes);
    transition(copyList_.Get(), dstBuffer, s, stateAfter);

    copyList_->Close();
    ID3D12CommandList* lists[] = {copyList_.Get()};
    cmdQueue_->ExecuteCommandLists(1, lists);
    waitForGpu();
    return true;
}

bool Dx12Device::uploadTexture2DArraySync(
    ID3D12Resource* dstTex,
    uint32_t width,
    uint32_t height,
    uint32_t arraySize,
    const uint8_t* rgbaData,
    D3D12_RESOURCE_STATES stateBefore,
    D3D12_RESOURCE_STATES stateAfter
) {
    waitForGpu();

    uint32_t unalignedRow = width * 4;
    uint32_t alignedRow = (unalignedRow + 255u) & ~255u;
    uint64_t sliceBytes = static_cast<uint64_t>(alignedRow) * height;
    uint64_t totalBytes = sliceBytes * arraySize;

    ComPtr<ID3D12Resource> staging;
    uint8_t* mapped = nullptr;
    if (!createUploadBuffer(totalBytes, staging, &mapped, L"StagingTexArray")) return false;

    for (uint32_t layer = 0; layer < arraySize; layer++) {
        const uint8_t* srcLayer = rgbaData + static_cast<size_t>(layer) * width * height * 4;
        uint8_t* dstLayer = mapped + static_cast<size_t>(layer) * sliceBytes;
        for (uint32_t y = 0; y < height; y++) {
            std::memcpy(dstLayer + static_cast<size_t>(y) * alignedRow, srcLayer + static_cast<size_t>(y) * unalignedRow, unalignedRow);
        }
    }
    staging->Unmap(0, nullptr);

    copyAlloc_->Reset();
    copyList_->Reset(copyAlloc_.Get(), nullptr);

    D3D12_RESOURCE_STATES s = stateBefore;
    transition(copyList_.Get(), dstTex, s, D3D12_RESOURCE_STATE_COPY_DEST);

    for (uint32_t layer = 0; layer < arraySize; layer++) {
        D3D12_TEXTURE_COPY_LOCATION dstLoc{};
        dstLoc.pResource = dstTex;
        dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dstLoc.SubresourceIndex = layer;

        D3D12_TEXTURE_COPY_LOCATION srcLoc{};
        srcLoc.pResource = staging.Get();
        srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        srcLoc.PlacedFootprint.Offset = static_cast<uint64_t>(layer) * sliceBytes;
        srcLoc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        srcLoc.PlacedFootprint.Footprint.Width = width;
        srcLoc.PlacedFootprint.Footprint.Height = height;
        srcLoc.PlacedFootprint.Footprint.Depth = 1;
        srcLoc.PlacedFootprint.Footprint.RowPitch = alignedRow;

        copyList_->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    }

    transition(copyList_.Get(), dstTex, s, stateAfter);
    copyList_->Close();
    ID3D12CommandList* lists[] = {copyList_.Get()};
    cmdQueue_->ExecuteCommandLists(1, lists);
    waitForGpu();
    return true;
}

void Dx12Device::transition(
    ID3D12GraphicsCommandList* cmd,
    ID3D12Resource* res,
    D3D12_RESOURCE_STATES& trackedState,
    D3D12_RESOURCE_STATES nextState
) {
    if (!res || trackedState == nextState) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = trackedState;
    b.Transition.StateAfter = nextState;
    cmd->ResourceBarrier(1, &b);
    trackedState = nextState;
}

void Dx12Device::uavBarrier(ID3D12GraphicsCommandList* cmd, ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cmd->ResourceBarrier(1, &b);
}

} // namespace dx12
