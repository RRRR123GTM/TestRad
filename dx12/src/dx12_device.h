#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <string>
#include <vector>

namespace dx12 {

using Microsoft::WRL::ComPtr;

constexpr uint32_t kFrameCount = 2;
constexpr uint32_t kImGuiSrvReserved = 16;

struct CpuDesc {
    D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
    uint32_t index = 0;
};

struct GpuTableHandle {
    D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu{};
};

struct UploadAllocation {
    uint8_t* cpuPtr = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS gpuVa = 0;
    ID3D12Resource* resource = nullptr;
    uint64_t offset = 0;
};

class Dx12Device {
public:
    bool init(HWND hwnd, uint32_t width, uint32_t height, std::string& outError);
    void shutdown();

    void resizeSwapchain(uint32_t width, uint32_t height);
    void waitForGpu();

    ID3D12GraphicsCommandList* beginFrame();
    void endFrameAndPresent(bool vsync);

    // Captures currentBackBuffer() right after scene rendering into a readback buffer.
    // Assumes currentBackBuffer() is in D3D12_RESOURCE_STATE_RENDER_TARGET on entry and restores it to RENDER_TARGET.
    bool recordBackBufferCapture(ID3D12GraphicsCommandList* cmd);
    bool finishBackBufferCapture(std::vector<uint8_t>& outRgba, uint32_t& outW, uint32_t& outH);

    // Descriptor allocation
    CpuDesc allocCpuSrvUavCbv();
    CpuDesc allocCpuRtv();
    CpuDesc allocCpuDsv();
    void resetCpuDsvFrom(uint32_t startIndex);

    // Persistent Dear ImGui font descriptor slot in shader-visible gpuSrvHeap_
    D3D12_CPU_DESCRIPTOR_HANDLE imguiSrvCpuDesc() const;
    D3D12_GPU_DESCRIPTOR_HANDLE imguiSrvGpuDesc() const;

    // Allocates `count` contiguous shader-visible descriptors for the current frame and copies from staging CPU handles.
    D3D12_GPU_DESCRIPTOR_HANDLE stageTableForFrame(const D3D12_CPU_DESCRIPTOR_HANDLE* srcHandles, uint32_t count);

    // Per-frame linear upload memory (valid for the duration of the GPU frame)
    UploadAllocation allocFrameUpload(uint32_t sizeBytes, uint32_t alignment = 256);

    bool createDefaultBuffer(
        uint64_t sizeBytes,
        D3D12_RESOURCE_FLAGS flags,
        D3D12_RESOURCE_STATES initialState,
        ComPtr<ID3D12Resource>& outRes,
        const wchar_t* debugName = nullptr
    );

    bool createUploadBuffer(
        uint64_t sizeBytes,
        ComPtr<ID3D12Resource>& outRes,
        uint8_t** outMapped = nullptr,
        const wchar_t* debugName = nullptr
    );

    bool uploadBufferSync(
        ID3D12Resource* dstBuffer,
        uint64_t dstOffset,
        const void* data,
        uint64_t sizeBytes,
        D3D12_RESOURCE_STATES stateBefore,
        D3D12_RESOURCE_STATES stateAfter
    );

    bool uploadTexture2DArraySync(
        ID3D12Resource* dstTex,
        uint32_t width,
        uint32_t height,
        uint32_t arraySize,
        const uint8_t* rgbaData,
        D3D12_RESOURCE_STATES stateBefore,
        D3D12_RESOURCE_STATES stateAfter
    );

    static void transition(
        ID3D12GraphicsCommandList* cmd,
        ID3D12Resource* res,
        D3D12_RESOURCE_STATES& trackedState,
        D3D12_RESOURCE_STATES nextState
    );

    static void uavBarrier(ID3D12GraphicsCommandList* cmd, ID3D12Resource* res);

    ID3D12Device* device() const { return device_.Get(); }
    ID3D12CommandQueue* queue() const { return cmdQueue_.Get(); }
    ID3D12DescriptorHeap* shaderVisibleHeap() const { return gpuSrvHeap_.Get(); }
    ID3D12Resource* currentBackBuffer() const { return backBuffers_[backBufferIdx_].Get(); }
    D3D12_CPU_DESCRIPTOR_HANDLE currentBackBufferRtv() const { return backBufferRtvs_[backBufferIdx_].cpu; }
    D3D12_CPU_DESCRIPTOR_HANDLE currentBackBufferUiRtv() const { return backBufferUiRtvs_[backBufferIdx_].cpu; }
    uint32_t frameIndex() const { return frameIdx_; }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    const std::string& adapterName() const { return adapterName_; }
    uint64_t dedicatedVramMb() const { return dedicatedVramMb_; }
    D3D12_RESOURCE_BINDING_TIER resourceBindingTier() const { return bindingTier_; }

private:
    void createBackBufferViews();

    ComPtr<IDXGIFactory6> factory_;
    ComPtr<ID3D12Device> device_;
    ComPtr<ID3D12CommandQueue> cmdQueue_;
    ComPtr<IDXGISwapChain4> swapchain_;

    ComPtr<ID3D12CommandAllocator> cmdAllocs_[kFrameCount];
    ComPtr<ID3D12GraphicsCommandList> cmdList_;
    ComPtr<ID3D12CommandAllocator> copyAlloc_;
    ComPtr<ID3D12GraphicsCommandList> copyList_;

    ComPtr<ID3D12Fence> fence_;
    HANDLE fenceEvent_ = nullptr;
    uint64_t fenceCounter_ = 0;
    uint64_t frameFenceValues_[kFrameCount]{};

    ComPtr<ID3D12Resource> backBuffers_[kFrameCount];
    CpuDesc backBufferRtvs_[kFrameCount]{};
    CpuDesc backBufferUiRtvs_[kFrameCount]{};

    ComPtr<ID3D12Resource> captureReadback_;
    uint32_t captureRowPitch_ = 0;
    uint32_t captureW_ = 0;
    uint32_t captureH_ = 0;

    ComPtr<ID3D12DescriptorHeap> rtvHeap_;
    ComPtr<ID3D12DescriptorHeap> dsvHeap_;
    ComPtr<ID3D12DescriptorHeap> cpuSrvHeap_;
    ComPtr<ID3D12DescriptorHeap> gpuSrvHeap_;

    uint32_t rtvStride_ = 0;
    uint32_t dsvStride_ = 0;
    uint32_t srvStride_ = 0;

    uint32_t rtvCursor_ = 0;
    uint32_t dsvCursor_ = 0;
    uint32_t cpuSrvCursor_ = 0;
    uint32_t gpuSrvFrameCursors_[kFrameCount]{};
    static constexpr uint32_t kGpuDescsPerFrame = 2048;

    ComPtr<ID3D12Resource> frameUploadBuf_[kFrameCount];
    uint8_t* frameUploadMapped_[kFrameCount]{};
    uint32_t frameUploadCursor_[kFrameCount]{};
    static constexpr uint32_t kFrameUploadBytes = 16u * 1024u * 1024u;

    uint32_t width_ = 1280;
    uint32_t height_ = 720;
    uint32_t frameIdx_ = 0;
    uint32_t backBufferIdx_ = 0;
    bool allowTearing_ = false;
    std::string adapterName_ = "Unknown GPU";
    uint64_t dedicatedVramMb_ = 0;
    D3D12_RESOURCE_BINDING_TIER bindingTier_ = D3D12_RESOURCE_BINDING_TIER_1;
};

} // namespace dx12
