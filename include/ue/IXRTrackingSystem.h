#pragma once

#include "CoreMinimal.h"
#include "ooo/vio_xr.h"

enum class EXRTrackedDeviceType : uint8 {
    HeadMountedDisplay = 0,
    Controller = 1,
    TrackingReference = 2,
    Other = 3,
    Invalid = 254,
    Any = 255
};

namespace EHMDTrackingOrigin {
enum Type : uint8 {
    Floor = 0,
    Eye = 1,
    Stage = 2
};
} // namespace EHMDTrackingOrigin

struct FXRDeviceId {
    ooo::Uuid7 DeviceId = ooo::Uuid7::Nil();
    int32 DeviceIndex = 0;
};

class IXRTrackingSystem {
public:
    explicit IXRTrackingSystem(ooo::FVioXRSystem* InBackend = &ooo::FVioXRSystem::Get())
        : Backend_(InBackend) {}

    virtual ~IXRTrackingSystem() = default;

    static IXRTrackingSystem* GetDefault() {
        static IXRTrackingSystem DefaultSystem(&ooo::FVioXRSystem::Get());
        return &DefaultSystem;
    }

    virtual FName GetSystemName() const { return FName(TEXT("VioXR")); }

    virtual bool IsHeadTrackingAllowed() const {
        return Backend_ && Backend_->IsInitialized();
    }

    virtual bool GetCurrentPose(int32 DeviceId, FQuat& CurrentOrientation, FVector& CurrentPosition) {
        if (!Backend_) return false;
        if (DeviceId == 0) {
            auto pose = Backend_->GetHeadPose();
            CurrentOrientation = pose.orientation;
            CurrentPosition = pose.position;
            return pose.valid;
        }
        auto hand = (DeviceId == 1) ? ooo::EVioXRHand::Left : ooo::EVioXRHand::Right;
        auto ctrl = Backend_->GetControllerState(hand);
        CurrentOrientation = ctrl.pose.orientation;
        CurrentPosition = ctrl.pose.position;
        return ctrl.pose.valid;
    }

    virtual void ResetOrientationAndPosition(float Yaw = 0.0f) {
        if (Backend_) Backend_->ResetOrientationAndPosition(Yaw);
    }

    virtual float GetWorldToMetersScale() const {
        return Backend_ ? Backend_->GetWorldToMetersScale() : 100.0f;
    }

    virtual ooo::FVioXRSystem* GetBackend() const { return Backend_; }

private:
    ooo::FVioXRSystem* Backend_ = nullptr;
};
