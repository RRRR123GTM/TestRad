#pragma once

#include <cstdint>
#include <vector>

namespace dx12 {

constexpr uint32_t kPbrTexSize = 512;
constexpr uint32_t kBuiltinPbrLayerCount = 10; // 0 = white, 1..5 = gobos, 6..9 = IBL maps

struct BuiltinPbrPreset {
    const char* id;
    const char* label;
    int32_t layer;
};

inline constexpr BuiltinPbrPreset kProjectorPresets[5] = {
    {"disturb", "Disturb (Caustics)", 1},
    {"stained", "Stained Window", 2},
    {"mandala", "Rose Mandala", 3},
    {"blinds", "Venetian Blinds", 4},
    {"reticle", "Sci-Fi Reticle", 5},
};

inline constexpr BuiltinPbrPreset kIblTexturePresets[4] = {
    {"studio", "Studio Softbox", 6},
    {"cathedral", "Cathedral Sunbeams", 7},
    {"neon", "Cyber Neon", 8},
    {"sunset", "Golden Sunset", 9},
};

struct PbrTextureAtlas {
    uint32_t width = kPbrTexSize;
    uint32_t height = kPbrTexSize;
    uint32_t layers = 1;
    std::vector<uint8_t> rgbaData; // layers * width * height * 4

    int32_t addLayer512(const std::vector<uint8_t>& rgba512);
};

PbrTextureAtlas createDefaultPbrTextureAtlas();

} // namespace dx12
