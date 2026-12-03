#include "camera.h"

#include <algorithm>
#include <cmath>

namespace dx12 {

CameraBasis Camera::basis() const {
    float cy = std::cos(yaw);
    float sy = std::sin(yaw);
    float cp = std::cos(pitch);
    float sp = std::sin(pitch);

    Vec3 forward = normalize3({sy * cp, sp, cy * cp});
    Vec3 right = normalize3(cross3({0.0f, 1.0f, 0.0f}, forward));
    Vec3 up = cross3(forward, right);
    return {right, up, forward};
}

void Camera::rotate(float dx, float dy) {
    yaw -= dx * sensitivity;
    pitch = clampf(pitch - dy * sensitivity, -1.5f, 1.5f);
}

void Camera::updateMovement(const InputMoveState& move, float dt, float speedScale) {
    CameraBasis b = basis();
    Vec3 delta{0.0f, 0.0f, 0.0f};
    if (move.forward)  delta = delta + b.forward;
    if (move.backward) delta = delta - b.forward;
    if (move.right)    delta = delta + b.right;
    if (move.left)     delta = delta - b.right;
    if (move.up)       delta.y += 1.0f;
    if (move.down)     delta.y -= 1.0f;

    float len = length3(delta);
    if (len > 1e-4f) {
        float dist = (speed * std::max(0.05f, speedScale) * dt) / len;
        pos = pos + delta * dist;
    }
}

void Camera::rayFromPixel(float px, float py, float width, float height, Vec3& outOrigin, Vec3& outDir) const {
    CameraBasis b = basis();
    float w = std::max(1.0f, width);
    float h = std::max(1.0f, height);
    float aspect = w / h;
    float ndcX = ((px / w) * 2.0f - 1.0f) * aspect;
    float ndcY = 1.0f - (py / h) * 2.0f;
    outOrigin = pos;
    outDir = normalize3(b.right * ndcX + b.up * ndcY + b.forward);
}

} // namespace dx12
