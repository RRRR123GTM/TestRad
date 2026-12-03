#pragma once

#include "dx12_math.h"

namespace dx12 {

struct CameraBasis {
    Vec3 right;
    Vec3 up;
    Vec3 forward;
};

struct InputMoveState {
    bool forward = false;
    bool backward = false;
    bool left = false;
    bool right = false;
    bool up = false;
    bool down = false;
};

class Camera {
public:
    Vec3 pos{0.5f, 0.2f, 0.8f};
    float yaw = 2.674f;
    float pitch = -0.133f;
    float speed = 1.6f;
    float sensitivity = 0.0022f;

    void reset() {
        pos = {0.5f, 0.2f, 0.8f};
        yaw = 2.674f;
        pitch = -0.133f;
    }

    CameraBasis basis() const;
    void rotate(float dx, float dy);
    void updateMovement(const InputMoveState& move, float dt, float speedScale = 1.0f);
    void rayFromPixel(float px, float py, float width, float height, Vec3& outOrigin, Vec3& outDir) const;
};

} // namespace dx12
