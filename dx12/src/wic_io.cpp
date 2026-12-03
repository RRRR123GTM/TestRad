#include "wic_io.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstring>

namespace dx12 {

using Microsoft::WRL::ComPtr;

namespace {

ComPtr<IWICImagingFactory> createWicFactory() {
    ComPtr<IWICImagingFactory> factory;
    HRESULT hr = CoCreateInstance(
        CLSID_WICImagingFactory,
        nullptr,
        CLSCTX_INPROC_SERVER,
        IID_PPV_ARGS(&factory)
    );
    if (FAILED(hr)) {
        CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        CoCreateInstance(
            CLSID_WICImagingFactory,
            nullptr,
            CLSCTX_INPROC_SERVER,
            IID_PPV_ARGS(&factory)
        );
    }
    return factory;
}

std::wstring utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (len <= 1) return {};
    std::wstring out(static_cast<size_t>(len - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), len);
    return out;
}

} // namespace

bool decodeImageToRgba(
    const uint8_t* encodedBytes,
    size_t encodedSize,
    uint32_t targetSize,
    std::vector<uint8_t>& outRgba
) {
    if (!encodedBytes || encodedSize == 0 || targetSize == 0) return false;
    ComPtr<IWICImagingFactory> factory = createWicFactory();
    if (!factory) return false;

    ComPtr<IWICStream> stream;
    if (FAILED(factory->CreateStream(&stream))) return false;
    if (FAILED(stream->InitializeFromMemory(
            const_cast<BYTE*>(reinterpret_cast<const BYTE*>(encodedBytes)),
            static_cast<DWORD>(encodedSize)))) {
        return false;
    }

    ComPtr<IWICBitmapDecoder> decoder;
    if (FAILED(factory->CreateDecoderFromStream(
            stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand, &decoder))) {
        return false;
    }

    ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(decoder->GetFrame(0, &frame))) return false;

    UINT srcW = 0, srcH = 0;
    frame->GetSize(&srcW, &srcH);
    if (srcW == 0 || srcH == 0) return false;

    ComPtr<IWICBitmapSource> source = frame;
    if (srcW != targetSize || srcH != targetSize) {
        ComPtr<IWICBitmapScaler> scaler;
        if (FAILED(factory->CreateBitmapScaler(&scaler))) return false;
        if (FAILED(scaler->Initialize(
                source.Get(), targetSize, targetSize, WICBitmapInterpolationModeFant))) {
            return false;
        }
        source = scaler;
    }

    ComPtr<IWICFormatConverter> converter;
    if (FAILED(factory->CreateFormatConverter(&converter))) return false;
    if (FAILED(converter->Initialize(
            source.Get(),
            GUID_WICPixelFormat32bppRGBA,
            WICBitmapDitherTypeNone,
            nullptr,
            0.0,
            WICBitmapPaletteTypeCustom))) {
        return false;
    }

    UINT stride = targetSize * 4u;
    outRgba.resize(static_cast<size_t>(stride) * targetSize);
    if (FAILED(converter->CopyPixels(
            nullptr, stride, static_cast<UINT>(outRgba.size()), outRgba.data()))) {
        outRgba.clear();
        return false;
    }
    return true;
}

bool saveRgbaToPngFile(
    const std::string& filePath,
    const uint8_t* rgbaData,
    uint32_t width,
    uint32_t height,
    std::string& outError
) {
    if (!rgbaData || width == 0 || height == 0) {
        outError = "Empty image buffer.";
        return false;
    }
    ComPtr<IWICImagingFactory> factory = createWicFactory();
    if (!factory) {
        outError = "Failed to initialize Windows Imaging Component.";
        return false;
    }

    std::wstring wpath = utf8ToWide(filePath);
    if (wpath.empty()) {
        outError = "Invalid PNG file path.";
        return false;
    }

    ComPtr<IWICStream> stream;
    if (FAILED(factory->CreateStream(&stream))) {
        outError = "WIC CreateStream failed.";
        return false;
    }
    if (FAILED(stream->InitializeFromFilename(wpath.c_str(), GENERIC_WRITE))) {
        outError = "Failed to open output PNG file for writing: " + filePath;
        return false;
    }

    ComPtr<IWICBitmapEncoder> encoder;
    if (FAILED(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder))) {
        outError = "WIC CreateEncoder (PNG) failed.";
        return false;
    }
    if (FAILED(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache))) {
        outError = "WIC encoder Initialize failed.";
        return false;
    }

    ComPtr<IWICBitmapFrameEncode> frame;
    if (FAILED(encoder->CreateNewFrame(&frame, nullptr))) {
        outError = "WIC CreateNewFrame failed.";
        return false;
    }
    if (FAILED(frame->Initialize(nullptr))) {
        outError = "WIC frame Initialize failed.";
        return false;
    }
    if (FAILED(frame->SetSize(width, height))) {
        outError = "WIC frame SetSize failed.";
        return false;
    }

    WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppRGBA;
    if (FAILED(frame->SetPixelFormat(&fmt))) {
        outError = "WIC frame SetPixelFormat failed.";
        return false;
    }

    UINT rowPitch = width * 4u;
    if (IsEqualGUID(fmt, GUID_WICPixelFormat32bppRGBA)) {
        if (FAILED(frame->WritePixels(height, rowPitch, rowPitch * height, const_cast<BYTE*>(rgbaData)))) {
            outError = "WIC WritePixels failed.";
            return false;
        }
    } else {
        // Fallback BGRA conversion if encoder chose 32bppBGRA
        std::vector<uint8_t> bgra(static_cast<size_t>(rowPitch) * height);
        for (size_t i = 0; i < static_cast<size_t>(width) * height; i++) {
            bgra[i * 4 + 0] = rgbaData[i * 4 + 2];
            bgra[i * 4 + 1] = rgbaData[i * 4 + 1];
            bgra[i * 4 + 2] = rgbaData[i * 4 + 0];
            bgra[i * 4 + 3] = rgbaData[i * 4 + 3];
        }
        if (FAILED(frame->WritePixels(height, rowPitch, static_cast<UINT>(bgra.size()), bgra.data()))) {
            outError = "WIC WritePixels (BGRA fallback) failed.";
            return false;
        }
    }

    if (FAILED(frame->Commit()) || FAILED(encoder->Commit())) {
        outError = "WIC Commit PNG failed.";
        return false;
    }
    return true;
}

} // namespace dx12
