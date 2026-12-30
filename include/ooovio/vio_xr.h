#pragma once

#include "CoreMinimal.h"
#include "ooovio/uuid7.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>

namespace ooovio {

enum class EVioXREye : uint8_t {
    Left = 0,
    Right = 1
};

enum class EVioXRHand : uint8_t {
    Left = 0,
    Right = 1
};

struct FVioXRPose {
    FVector position = FVector::ZeroVector;
    FQuat orientation = FQuat::Identity;
    FVector linear_velocity = FVector::ZeroVector;
    FVector angular_velocity = FVector::ZeroVector;
    bool valid = true;
};

struct FVioXRFovTangents {
    // Tangent of half-angles: left_tan < 0, right_tan > 0, down_tan < 0, up_tan > 0
    float left_tan = -1.0f;
    float right_tan = 1.0f;
    float up_tan = 1.0f;
    float down_tan = -1.0f;
};

struct FVioXRControllerState {
    Uuid7 device_id = Uuid7::New();
    EVioXRHand hand = EVioXRHand::Left;
    FVioXRPose pose;
    float trigger = 0.0f;
    float grip = 0.0f;
    FVector2D thumbstick = FVector2D::ZeroVector;
    uint32_t button_mask = 0;
};

struct FVioXRHapticImpulse {
    Uuid7 impulse_id = Uuid7::New();
    EVioXRHand hand = EVioXRHand::Left;
    float amplitude = 0.5f;         // [0, 1]
    float frequency_hz = 160.0f;
    float duration_seconds = 0.1f;
    float elapsed_seconds = 0.0f;
};

struct FVioXRMat4 {
    std::array<float, 16> m = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    float& At(int col, int row) { return m[static_cast<size_t>(col * 4 + row)]; }
    float At(int col, int row) const { return m[static_cast<size_t>(col * 4 + row)]; }
};

class FVioXRSystem {
public:
    Uuid7 session_id = Uuid7::New();

    FVioXRSystem();

    static FVioXRSystem& Get();

    bool Initialize(float ipd_meters = 0.064f, float world_to_meters = 100.0f);
    void Shutdown();

    bool IsInitialized() const;
    bool IsStereoEnabled() const;
    void SetStereoEnabled(bool enabled);

    void SetInterpupillaryDistanceMeters(float ipd_meters);
    float GetInterpupillaryDistanceMeters() const;

    void SetWorldToMetersScale(float scale_cm_per_m);
    float GetWorldToMetersScale() const;

    void SetTrackingOrigin(const FTransform& origin);
    FTransform GetTrackingOrigin() const;

    void SetEyeFovTangents(EVioXREye eye, const FVioXRFovTangents& fov);
    FVioXRFovTangents GetEyeFovTangents(EVioXREye eye) const;

    // 6-DOF Head Pose
    void UpdateHeadPose(const FVioXRPose& pose);
    FVioXRPose GetHeadPose() const;
    void ResetOrientationAndPosition(float yaw_deg = 0.0f);

    // Stereo Eye Transforms & Asymmetric Frustum Projection Matrices (column-major)
    FTransform GetEyeViewTransform(EVioXREye eye) const;
    FVioXRMat4 GetStereoProjectionMatrix(EVioXREye eye,
                                         float near_z_cm = 10.0f,
                                         float far_z_cm = 100000.0f,
                                         bool reverse_z = true) const;

    // Motion Controllers (6-DOF poses + inputs)
    void UpdateControllerPose(EVioXRHand hand, const FVioXRPose& pose);
    void UpdateControllerInputs(EVioXRHand hand,
                                float trigger,
                                float grip,
                                const FVector2D& thumbstick,
                                uint32_t button_mask);
    FVioXRControllerState GetControllerState(EVioXRHand hand) const;

    // Haptic Impulse Queue
    Uuid7 EnqueueHapticImpulse(EVioXRHand hand,
                               float amplitude,
                               float frequency_hz,
                               float duration_seconds);
    size_t GetPendingHapticCount(EVioXRHand hand) const;
    bool PopNextHapticImpulse(EVioXRHand hand, FVioXRHapticImpulse& out_impulse);
    void TickHaptics(float dt);

private:
    static size_t EyeIdx(EVioXREye eye) { return eye == EVioXREye::Left ? 0u : 1u; }
    static size_t HandIdx(EVioXRHand hand) { return hand == EVioXRHand::Left ? 0u : 1u; }

    mutable std::mutex mutex_;
    bool initialized_ = false;
    bool stereo_enabled_ = false;
    float ipd_meters_ = 0.064f;
    float world_to_meters_ = 100.0f;
    FTransform tracking_origin_ = FTransform::Identity;
    FVector position_offset_ = FVector::ZeroVector;
    FQuat yaw_offset_ = FQuat::Identity;

    FVioXRPose head_pose_{};
    std::array<FVioXRFovTangents, 2> eye_fov_{};
    std::array<FVioXRControllerState, 2> controllers_{};
    std::array<std::deque<FVioXRHapticImpulse>, 2> haptic_queues_{};
};

} // namespace ooovio
