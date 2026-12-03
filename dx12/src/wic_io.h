#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace dx12 {

bool decodeImageToRgba(
    const uint8_t* encodedBytes,
    size_t encodedSize,
    uint32_t targetSize,
    std::vector<uint8_t>& outRgba
);

bool saveRgbaToPngFile(
    const std::string& filePath,
    const uint8_t* rgbaData,
    uint32_t width,
    uint32_t height,
    std::string& outError
);

} // namespace dx12
