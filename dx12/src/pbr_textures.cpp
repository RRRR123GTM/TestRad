#include "pbr_textures.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace dx12 {

namespace {

constexpr float kPbrPi = 3.14159265359f;

uint8_t clampByte(float v) {
    float c = std::max(0.0f, std::min(1.0f, v));
    return static_cast<uint8_t>(std::lround(c * 255.0f));
}

float smoothstepf(float e0, float e1, float x) {
    float denom = std::max(1e-6f, e1 - e0);
    float t = std::max(0.0f, std::min(1.0f, (x - e0) / denom));
    return t * t * (3.0f - 2.0f * t);
}

std::vector<uint8_t> generateProceduralLayer(uint32_t layerIdx) {
    const uint32_t S = kPbrTexSize;
    std::vector<uint8_t> out(static_cast<size_t>(S) * S * 4u, 255u);

    for (uint32_t y = 0; y < S; y++) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(S);
        for (uint32_t x = 0; x < S; x++) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(S);
            size_t idx = (static_cast<size_t>(y) * S + x) * 4u;
            float r = 1.0f;
            float g = 1.0f;
            float b = 1.0f;

            if (layerIdx == 1) {
                float cx = u - 0.5f;
                float cy = v - 0.5f;
                float rad = std::hypot(cx, cy) * 2.0f;
                float ang = std::atan2(cy, cx);
                float mask = 1.0f - smoothstepf(0.72f, 1.0f, rad);
                float wx = u * 9.0f + std::sin(v * 11.0f + ang * 2.0f) * 0.85f;
                float wy = v * 9.0f + std::cos(u * 10.0f - rad * 4.0f) * 0.85f;
                float n1 = std::sin(wx + std::cos(wy * 1.4f)) * 0.5f + 0.5f;
                float n2 = std::cos(wy * 1.3f - std::sin(wx * 1.2f)) * 0.5f + 0.5f;
                float caustic = std::pow(0.5f + 0.5f * std::sin((n1 - n2) * 9.5f + rad * 5.0f), 2.2f);
                float swirl = 0.5f + 0.5f * std::cos(ang * 4.0f + rad * 8.0f);
                r = (0.18f + 0.85f * caustic + 0.35f * swirl * n1) * mask;
                g = (0.12f + 0.78f * n2 + 0.65f * caustic) * mask;
                b = (0.35f + 0.85f * (1.0f - n1) + 0.45f * caustic) * mask;
            } else if (layerIdx == 2) {
                float cx = (u - 0.5f) * 2.0f;
                float cy = (v - 0.5f) * 2.0f;
                float rad = std::hypot(cx, cy);
                float ang = std::atan2(cy, cx);
                float mask = 1.0f - smoothstepf(0.84f, 0.98f, rad);
                float angNorm = ((ang + kPbrPi) / (2.0f * kPbrPi)) * 12.0f;
                int sector = static_cast<int>(std::floor(angNorm));
                int ring = static_cast<int>(std::floor(rad * 4.0f));
                float angCell = std::abs(std::fmod(angNorm, 1.0f) - 0.5f);
                float radCell = std::abs(std::fmod(rad * 4.0f, 1.0f) - 0.5f);
                float lead = smoothstepf(0.04f, 0.09f, angCell * std::max(0.25f, rad)) *
                             smoothstepf(0.05f, 0.11f, radCell);
                int pal = (sector + ring * 2) % 4;
                if (pal == 0) { r = 0.96f; g = 0.16f; b = 0.18f; }
                else if (pal == 1) { r = 0.15f; g = 0.48f; b = 0.98f; }
                else if (pal == 2) { r = 0.98f; g = 0.76f; b = 0.14f; }
                else { r = 0.14f; g = 0.86f; b = 0.52f; }
                float mullion = rad < 0.22f ? 1.0f : lead;
                r *= mask * mullion;
                g *= mask * mullion;
                b *= mask * mullion;
            } else if (layerIdx == 3) {
                float cx = (u - 0.5f) * 2.0f;
                float cy = (v - 0.5f) * 2.0f;
                float rad = std::hypot(cx, cy);
                float ang = std::atan2(cy, cx);
                float mask = 1.0f - smoothstepf(0.76f, 0.98f, rad);
                float p1 = std::pow(0.5f + 0.5f * std::cos(ang * 8.0f + rad * 7.0f), 1.6f);
                float p2 = std::pow(0.5f + 0.5f * std::sin(ang * 16.0f - rad * 11.0f), 2.0f);
                float rings = 0.5f + 0.5f * std::cos(rad * 22.0f);
                float pat = std::max(p1 * rings, p2 * 0.85f);
                r = (0.35f + 0.65f * pat) * mask;
                g = (0.18f + 0.78f * p1 * (1.0f - 0.35f * rad)) * mask;
                b = (0.42f + 0.58f * p2) * mask;
            } else if (layerIdx == 4) {
                float cx = (u - 0.5f) * 2.0f;
                float cy = (v - 0.5f) * 2.0f;
                float rad = std::hypot(cx, cy);
                float mask = 1.0f - smoothstepf(0.84f, 0.99f, rad);
                float coord = u * 0.35f + v * 0.94f;
                float frac = std::fmod(coord * 11.0f, 1.0f);
                float slat = smoothstepf(0.32f, 0.40f, frac) * (1.0f - smoothstepf(0.84f, 0.92f, frac));
                float warm = 0.92f + 0.08f * (1.0f - v);
                r = slat * 1.0f * warm * mask;
                g = slat * 0.95f * warm * mask;
                b = slat * 0.86f * mask;
            } else if (layerIdx == 5) {
                float cx = (u - 0.5f) * 2.0f;
                float cy = (v - 0.5f) * 2.0f;
                float rad = std::hypot(cx, cy);
                float ang = std::atan2(cy, cx);
                float mask = 1.0f - smoothstepf(0.85f, 0.99f, rad);
                float r1 = 1.0f - smoothstepf(0.0f, 0.035f, std::abs(rad - 0.34f));
                float r2 = 1.0f - smoothstepf(0.0f, 0.03f, std::abs(rad - 0.64f));
                float r3 = 1.0f - smoothstepf(0.0f, 0.04f, std::abs(rad - 0.82f));
                float ticks = (rad > 0.38f && rad < 0.78f) ? smoothstepf(0.82f, 0.95f, std::cos(ang * 24.0f)) : 0.0f;
                float cross = ((std::abs(cx) < 0.018f || std::abs(cy) < 0.018f) && rad > 0.14f && rad < 0.82f) ? 0.7f : 0.0f;
                float cyan = std::max(r1, std::max(r3, cross));
                float amber = std::max(r2, ticks);
                r = (0.04f + 0.12f * cyan + 1.0f * amber) * mask;
                g = (0.08f + 0.95f * cyan + 0.55f * amber) * mask;
                b = (0.12f + 1.0f * cyan + 0.1f * amber) * mask;
            } else if (layerIdx == 6) {
                float theta = u * kPbrPi * 2.0f;
                float phi = v * kPbrPi;
                float dx = std::cos(theta) * std::sin(phi);
                float dy = std::cos(phi);
                float dz = std::sin(theta) * std::sin(phi);
                float floorFade = smoothstepf(0.08f, -0.35f, dy);
                r = 0.07f - floorFade * 0.04f;
                g = 0.075f - floorFade * 0.04f;
                b = 0.085f - floorFade * 0.045f;
                float topBox = smoothstepf(0.55f, 0.88f, dy) * (1.0f - std::min(1.0f, std::abs(dx) * 1.4f));
                float keyDot = std::max(0.0f, dx * 0.72f + dy * 0.45f + dz * 0.52f);
                float keyPanel = smoothstepf(0.86f, 0.94f, keyDot);
                float rimDot = std::max(0.0f, -dx * 0.82f + dy * 0.25f - dz * 0.51f);
                float rimPanel = smoothstepf(0.89f, 0.96f, rimDot);
                r += topBox * 0.88f + keyPanel * 0.98f + rimPanel * 0.22f;
                g += topBox * 0.85f + keyPanel * 0.88f + rimPanel * 0.72f;
                b += topBox * 0.82f + keyPanel * 0.74f + rimPanel * 0.98f;
            } else if (layerIdx == 7) {
                float theta = u * kPbrPi * 2.0f;
                float phi = v * kPbrPi;
                float dx = std::cos(theta) * std::sin(phi);
                float dy = std::cos(phi);
                float dz = std::sin(theta) * std::sin(phi);
                float sky = smoothstepf(-0.1f, 0.8f, dy);
                r = 0.06f + 0.10f * sky;
                g = 0.07f + 0.13f * sky;
                b = 0.10f + 0.22f * sky;
                float arches = std::pow(std::max(0.0f, std::cos(theta * 3.0f)), 6.0f) *
                               smoothstepf(0.05f, 0.35f, dy) * smoothstepf(0.75f, 0.35f, dy);
                float sunDot = std::max(0.0f, dx * 0.55f + dy * 0.52f + dz * 0.65f);
                float sun = std::pow(sunDot, 24.0f) * 1.4f + smoothstepf(0.96f, 0.995f, sunDot);
                r += arches * 0.85f + sun * 1.0f;
                g += arches * 0.68f + sun * 0.82f;
                b += arches * 0.42f + sun * 0.48f;
            } else if (layerIdx == 8) {
                float theta = u * kPbrPi * 2.0f;
                float phi = v * kPbrPi;
                float dy = std::cos(phi);
                float horizon = std::exp(-std::abs(dy) * 7.0f);
                r = 0.04f + 0.09f * horizon;
                g = 0.03f + 0.05f * horizon;
                b = 0.11f + 0.18f * horizon;
                float s1 = smoothstepf(0.86f, 0.97f, std::sin(theta * 2.0f + 0.4f)) * smoothstepf(0.55f, 0.05f, std::abs(dy - 0.12f));
                float s2 = smoothstepf(0.88f, 0.97f, std::cos(theta * 3.0f - 0.8f)) * smoothstepf(0.45f, 0.04f, std::abs(dy + 0.05f));
                float ring = smoothstepf(0.18f, 0.02f, std::abs(dy - 0.58f));
                r += s1 * 0.98f + s2 * 0.12f + ring * 0.95f;
                g += s1 * 0.16f + s2 * 0.92f + ring * 0.65f;
                b += s1 * 0.78f + s2 * 0.98f + ring * 0.25f;
            } else if (layerIdx == 9) {
                float theta = u * kPbrPi * 2.0f;
                float phi = v * kPbrPi;
                float dx = std::cos(theta) * std::sin(phi);
                float dy = std::cos(phi);
                float dz = std::sin(theta) * std::sin(phi);
                if (dy >= 0.0f) {
                    float h = std::pow(1.0f - dy, 2.4f);
                    r = 0.10f + 0.82f * h;
                    g = 0.22f + 0.45f * h;
                    b = 0.58f - 0.28f * h;
                } else {
                    float gnd = smoothstepf(0.0f, -0.5f, dy);
                    r = 0.22f - 0.16f * gnd;
                    g = 0.15f - 0.10f * gnd;
                    b = 0.12f - 0.08f * gnd;
                }
                float sunDot = std::max(0.0f, dx * 0.72f + dy * 0.24f + dz * 0.65f);
                float sun = std::pow(sunDot, 36.0f) + smoothstepf(0.985f, 0.997f, sunDot);
                r += sun * 1.0f;
                g += sun * 0.78f;
                b += sun * 0.42f;
            }

            out[idx + 0] = clampByte(r);
            out[idx + 1] = clampByte(g);
            out[idx + 2] = clampByte(b);
            out[idx + 3] = 255u;
        }
    }
    return out;
}

} // namespace

int32_t PbrTextureAtlas::addLayer512(const std::vector<uint8_t>& rgba512) {
    const size_t layerBytes = static_cast<size_t>(width) * height * 4u;
    if (rgba512.size() != layerBytes) return -1;
    uint32_t newLayerIdx = layers;
    layers += 1;
    rgbaData.resize(static_cast<size_t>(layers) * layerBytes);
    std::memcpy(rgbaData.data() + static_cast<size_t>(newLayerIdx) * layerBytes, rgba512.data(), layerBytes);
    return static_cast<int32_t>(newLayerIdx);
}

PbrTextureAtlas createDefaultPbrTextureAtlas() {
    PbrTextureAtlas atlas;
    atlas.width = kPbrTexSize;
    atlas.height = kPbrTexSize;
    atlas.layers = 1;
    atlas.rgbaData.assign(static_cast<size_t>(kPbrTexSize) * kPbrTexSize * 4u, 255u);
    for (uint32_t i = 1; i < kBuiltinPbrLayerCount; i++) {
        atlas.addLayer512(generateProceduralLayer(i));
    }
    return atlas;
}

} // namespace dx12
