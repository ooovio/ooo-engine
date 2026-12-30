#include "ooovio/vio_xr.h"

#include <algorithm>
#include <cmath>

namespace ooovio {

FVioXRSystem::FVioXRSystem() {
    // Realistic asymmetric stereo frustum defaults (wider temporal than nasal FOV)
    eye_fov_[0] = FVioXRFovTangents{-1.12f, 0.92f, 1.02f, -1.06f}; // Left eye
    eye_fov_[1] = FVioXRFovTangents{-0.92f, 1.12f, 1.02f, -1.06f}; // Right eye
    controllers_[0].hand = EVioXRHand::Left;
    controllers_[1].hand = EVioXRHand::Right;
}

FVioXRSystem& FVioXRSystem::Get() {
    static FVioXRSystem instance;
    return instance;
}

bool FVioXRSystem::Initialize(float ipd_meters, float world_to_meters) {
    std::lock_guard<std::mutex> lk(mutex_);
    session_id = Uuid7::New();
    ipd_meters_ = FMath::Clamp(ipd_meters, 0.045f, 0.085f);
    world_to_meters_ = std::max(1.0f, world_to_meters);
    initialized_ = true;
    stereo_enabled_ = true;
    return true;
}

void FVioXRSystem::Shutdown() {
    std::lock_guard<std::mutex> lk(mutex_);
    initialized_ = false;
    stereo_enabled_ = false;
    haptic_queues_[0].clear();
    haptic_queues_[1].clear();
}

bool FVioXRSystem::IsInitialized() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return initialized_;
}

bool FVioXRSystem::IsStereoEnabled() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return initialized_ && stereo_enabled_;
}

void FVioXRSystem::SetStereoEnabled(bool enabled) {
    std::lock_guard<std::mutex> lk(mutex_);
    stereo_enabled_ = enabled;
}

void FVioXRSystem::SetInterpupillaryDistanceMeters(float ipd_meters) {
    std::lock_guard<std::mutex> lk(mutex_);
    ipd_meters_ = FMath::Clamp(ipd_meters, 0.045f, 0.085f);
}

float FVioXRSystem::GetInterpupillaryDistanceMeters() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return ipd_meters_;
}

void FVioXRSystem::SetWorldToMetersScale(float scale_cm_per_m) {
    std::lock_guard<std::mutex> lk(mutex_);
    world_to_meters_ = std::max(1.0f, scale_cm_per_m);
}

float FVioXRSystem::GetWorldToMetersScale() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return world_to_meters_;
}

void FVioXRSystem::SetTrackingOrigin(const FTransform& origin) {
    std::lock_guard<std::mutex> lk(mutex_);
    tracking_origin_ = origin;
}

FTransform FVioXRSystem::GetTrackingOrigin() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return tracking_origin_;
}

void FVioXRSystem::SetEyeFovTangents(EVioXREye eye, const FVioXRFovTangents& fov) {
    std::lock_guard<std::mutex> lk(mutex_);
    eye_fov_[EyeIdx(eye)] = fov;
}

FVioXRFovTangents FVioXRSystem::GetEyeFovTangents(EVioXREye eye) const {
    std::lock_guard<std::mutex> lk(mutex_);
    return eye_fov_[EyeIdx(eye)];
}

void FVioXRSystem::UpdateHeadPose(const FVioXRPose& pose) {
    std::lock_guard<std::mutex> lk(mutex_);
    head_pose_ = pose;
    head_pose_.orientation = head_pose_.orientation.GetNormalized();
}

FVioXRPose FVioXRSystem::GetHeadPose() const {
    std::lock_guard<std::mutex> lk(mutex_);
    FVioXRPose out = head_pose_;
    const FVector rel_pos = out.position - position_offset_;
    out.position = yaw_offset_.RotateVector(rel_pos);
    out.orientation = (yaw_offset_ * out.orientation).GetNormalized();
    return out;
}

void FVioXRSystem::ResetOrientationAndPosition(float yaw_deg) {
    std::lock_guard<std::mutex> lk(mutex_);
    position_offset_ = head_pose_.position;
    const FRotator cur_rot = head_pose_.orientation.Rotator();
    const double delta_yaw = static_cast<double>(yaw_deg) - cur_rot.Yaw;
    yaw_offset_ = FRotator(0.0, delta_yaw, 0.0).Quaternion().GetNormalized();
}

FTransform FVioXRSystem::GetEyeViewTransform(EVioXREye eye) const {
    std::lock_guard<std::mutex> lk(mutex_);
    const FVector recentered_pos = yaw_offset_.RotateVector(head_pose_.position - position_offset_);
    const FQuat recentered_rot = (yaw_offset_ * head_pose_.orientation).GetNormalized();

    // Engine coordinates: +X forward, +Y right, +Z up
    const double half_ipd_cm = 0.5 * static_cast<double>(ipd_meters_) * static_cast<double>(world_to_meters_);
    const double side_sign = (eye == EVioXREye::Right) ? 1.0 : -1.0;
    const FVector right_axis = recentered_rot.RotateVector(FVector::RightVector);
    const FVector eye_local_pos = recentered_pos + right_axis * (side_sign * half_ipd_cm);

    const FTransform head_eye(recentered_rot, eye_local_pos, FVector::OneVector);
    FTransform world_eye;
    world_eye.Rotation = (tracking_origin_.Rotation * head_eye.Rotation).GetNormalized();
    world_eye.Translation = tracking_origin_.TransformPosition(head_eye.Translation);
    world_eye.Scale3D = FVector::OneVector;
    return world_eye;
}

FVioXRMat4 FVioXRSystem::GetStereoProjectionMatrix(EVioXREye eye,
                                                   float near_z_cm,
                                                   float far_z_cm,
                                                   bool reverse_z) const {
    std::lock_guard<std::mutex> lk(mutex_);
    const FVioXRFovTangents& f = eye_fov_[EyeIdx(eye)];

    const float l = f.left_tan;
    const float r = f.right_tan;
    const float b = f.down_tan;
    const float t = f.up_tan;
    const float inv_rl = 1.0f / std::max(1e-5f, r - l);
    const float inv_tb = 1.0f / std::max(1e-5f, t - b);
    const float zn = std::max(0.1f, near_z_cm);
    const float zf = std::max(zn + 1.0f, far_z_cm);

    FVioXRMat4 mat{};
    mat.m.fill(0.0f);

    // Off-center asymmetric perspective projection (0..1 clip Z, +Z forward in view space)
    mat.At(0, 0) = 2.0f * inv_rl;
    mat.At(1, 1) = 2.0f * inv_tb;
    mat.At(2, 0) = -(r + l) * inv_rl;
    mat.At(2, 1) = -(t + b) * inv_tb;
    mat.At(2, 3) = 1.0f;

    if (reverse_z) {
        // Maps z = zn -> 1.0, z = zf -> 0.0
        const float denom = zf - zn;
        mat.At(2, 2) = -zn / denom;
        mat.At(3, 2) = (zf * zn) / denom;
    } else {
        // Maps z = zn -> 0.0, z = zf -> 1.0
        const float denom = zf - zn;
        mat.At(2, 2) = zf / denom;
        mat.At(3, 2) = -(zf * zn) / denom;
    }
    return mat;
}

void FVioXRSystem::UpdateControllerPose(EVioXRHand hand, const FVioXRPose& pose) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto& c = controllers_[HandIdx(hand)];
    c.hand = hand;
    c.pose = pose;
    c.pose.orientation = c.pose.orientation.GetNormalized();
}

void FVioXRSystem::UpdateControllerInputs(EVioXRHand hand,
                                          float trigger,
                                          float grip,
                                          const FVector2D& thumbstick,
                                          uint32_t button_mask) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto& c = controllers_[HandIdx(hand)];
    c.hand = hand;
    c.trigger = FMath::Clamp(trigger, 0.0f, 1.0f);
    c.grip = FMath::Clamp(grip, 0.0f, 1.0f);
    c.thumbstick = thumbstick;
    c.button_mask = button_mask;
}

FVioXRControllerState FVioXRSystem::GetControllerState(EVioXRHand hand) const {
    std::lock_guard<std::mutex> lk(mutex_);
    return controllers_[HandIdx(hand)];
}

Uuid7 FVioXRSystem::EnqueueHapticImpulse(EVioXRHand hand,
                                         float amplitude,
                                         float frequency_hz,
                                         float duration_seconds) {
    std::lock_guard<std::mutex> lk(mutex_);
    FVioXRHapticImpulse imp;
    imp.impulse_id = Uuid7::New();
    imp.hand = hand;
    imp.amplitude = FMath::Clamp(amplitude, 0.0f, 1.0f);
    imp.frequency_hz = std::max(1.0f, frequency_hz);
    imp.duration_seconds = std::max(0.0f, duration_seconds);
    imp.elapsed_seconds = 0.0f;
    const Uuid7 id = imp.impulse_id;
    haptic_queues_[HandIdx(hand)].push_back(imp);
    return id;
}

size_t FVioXRSystem::GetPendingHapticCount(EVioXRHand hand) const {
    std::lock_guard<std::mutex> lk(mutex_);
    return haptic_queues_[HandIdx(hand)].size();
}

bool FVioXRSystem::PopNextHapticImpulse(EVioXRHand hand, FVioXRHapticImpulse& out_impulse) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto& q = haptic_queues_[HandIdx(hand)];
    if (q.empty()) return false;
    out_impulse = q.front();
    q.pop_front();
    return true;
}

void FVioXRSystem::TickHaptics(float dt) {
    if (dt <= 0.0f) return;
    std::lock_guard<std::mutex> lk(mutex_);
    for (auto& q : haptic_queues_) {
        for (auto it = q.begin(); it != q.end();) {
            it->elapsed_seconds += dt;
            if (it->elapsed_seconds >= it->duration_seconds) {
                it = q.erase(it);
            } else {
                ++it;
            }
        }
    }
}

} // namespace ooovio
