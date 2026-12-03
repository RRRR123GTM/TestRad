#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace dx12 {

constexpr float kPi = 3.14159265358979323846f;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
};

struct Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

using Quat = Vec4;

// Column-major 4x4 matrix matching WGSL mat4x4<f32> and HLSL #pragma pack_matrix(column_major).
struct Mat4 {
    std::array<float, 16> m{};

    static Mat4 identity() {
        Mat4 r{};
        r.m = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        };
        return r;
    }
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(const Vec3& a) { return {-a.x, -a.y, -a.z}; }
inline Vec3 operator*(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(float s, const Vec3& a) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator/(const Vec3& a, float s) { return {a.x / s, a.y / s, a.z / s}; }

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline float dot3(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline float length3(const Vec3& a) {
    return std::sqrt(dot3(a, a));
}

inline Vec3 normalize3(const Vec3& a) {
    float len = length3(a);
    if (len > 1e-8f) {
        return a * (1.0f / len);
    }
    return {0.0f, 1.0f, 0.0f};
}

inline Vec3 min3(const Vec3& a, const Vec3& b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

inline Vec3 max3(const Vec3& a, const Vec3& b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

inline Vec3 lerp3(const Vec3& a, const Vec3& b, float t) {
    return {
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t
    };
}

inline Vec3 rotYVec(const Vec3& v, float angle) {
    float c = std::cos(angle);
    float s = std::sin(angle);
    return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
}

inline Vec3 lightDirection(float yaw, float pitch) {
    float cp = std::cos(pitch);
    return normalize3({
        std::sin(yaw) * cp,
        std::sin(pitch),
        std::cos(yaw) * cp
    });
}

inline void directionToYawPitch(const Vec3& dir, float& outYaw, float& outPitch) {
    Vec3 d = normalize3(dir);
    outPitch = std::asin(clampf(d.y, -0.9999f, 0.9999f));
    outYaw = std::atan2(d.x, d.z);
}

inline float srgbToLinear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline Vec3 hexToLinearRgb(uint32_t hex) {
    float r = static_cast<float>((hex >> 16) & 0xffu) / 255.0f;
    float g = static_cast<float>((hex >> 8) & 0xffu) / 255.0f;
    float b = static_cast<float>(hex & 0xffu) / 255.0f;
    return {srgbToLinear(r), srgbToLinear(g), srgbToLinear(b)};
}

inline void makeBasisFromFwd(const Vec3& fwd, Vec3& outR, Vec3& outU, Vec3& outF) {
    outF = normalize3(fwd);
    Vec3 worldUp = (std::abs(outF.y) > 0.99f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    outR = normalize3(cross3(worldUp, outF));
    outU = cross3(outF, outR);
}

// Column-major perspective shadow matrix mapping camera space to NDC [-1,1]x[-1,1]x[0,1].
inline Mat4 makePerspectiveShadowMat(
    const Vec3& eye,
    const Vec3& r,
    const Vec3& u,
    const Vec3& f,
    float fovYRad,
    float nearZ,
    float farZ
) {
    float s = 1.0f / std::tan(fovYRad * 0.5f);
    float invNF = 1.0f / (farZ - nearZ);
    float tx = -dot3(r, eye);
    float ty = -dot3(u, eye);
    float tz = -dot3(f, eye);

    Mat4 out{};
    out.m[0] = r.x * s;
    out.m[1] = u.x * s;
    out.m[2] = f.x * farZ * invNF;
    out.m[3] = f.x;

    out.m[4] = r.y * s;
    out.m[5] = u.y * s;
    out.m[6] = f.y * farZ * invNF;
    out.m[7] = f.y;

    out.m[8] = r.z * s;
    out.m[9] = u.z * s;
    out.m[10] = f.z * farZ * invNF;
    out.m[11] = f.z;

    out.m[12] = tx * s;
    out.m[13] = ty * s;
    out.m[14] = (tz - nearZ) * farZ * invNF;
    out.m[15] = tz;
    return out;
}

inline Mat4 makeOrthoShadowMat(
    const Vec3& eye,
    const Vec3& r,
    const Vec3& u,
    const Vec3& f,
    float halfW,
    float halfH,
    float nearZ,
    float farZ
) {
    float sx = 1.0f / halfW;
    float sy = 1.0f / halfH;
    float sz = 1.0f / (farZ - nearZ);
    float tx = -dot3(r, eye);
    float ty = -dot3(u, eye);
    float tz = -dot3(f, eye);

    Mat4 out{};
    out.m[0] = r.x * sx;
    out.m[1] = u.x * sy;
    out.m[2] = f.x * sz;
    out.m[3] = 0.0f;

    out.m[4] = r.y * sx;
    out.m[5] = u.y * sy;
    out.m[6] = f.y * sz;
    out.m[7] = 0.0f;

    out.m[8] = r.z * sx;
    out.m[9] = u.z * sy;
    out.m[10] = f.z * sz;
    out.m[11] = 0.0f;

    out.m[12] = tx * sx;
    out.m[13] = ty * sy;
    out.m[14] = (tz - nearZ) * sz;
    out.m[15] = 1.0f;
    return out;
}

struct CubeFaceBasis {
    Vec3 r;
    Vec3 u;
    Vec3 f;
};

inline constexpr CubeFaceBasis kCubeFaces[6] = {
    {{0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}},   // +X
    {{0.0f, 0.0f, 1.0f},  {0.0f, 1.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}},  // -X
    {{1.0f, 0.0f, 0.0f},  {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}},  // +Y
    {{1.0f, 0.0f, 0.0f},  {0.0f, 0.0f, 1.0f},  {0.0f, -1.0f, 0.0f}}, // -Y
    {{1.0f, 0.0f, 0.0f},  {0.0f, 1.0f, 0.0f},  {0.0f, 0.0f, 1.0f}},  // +Z
    {{-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},  {0.0f, 0.0f, -1.0f}}  // -Z
};

inline float halton(int index, int base) {
    float f = 1.0f;
    float r = 0.0f;
    int i = index;
    while (i > 0) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

} // namespace dx12
