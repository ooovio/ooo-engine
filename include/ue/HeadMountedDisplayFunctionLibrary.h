#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "IXRTrackingSystem.h"

class UHeadMountedDisplayFunctionLibrary : public UBlueprintFunctionLibrary {
    OOOVIO_DECLARE_CLASS(UHeadMountedDisplayFunctionLibrary, UBlueprintFunctionLibrary, HeadMountedDisplay)
public:
    static bool IsHeadMountedDisplayEnabled() {
        return ooovio::FVioXRSystem::Get().IsStereoEnabled();
    }

    static bool EnableHMD(bool bEnable) {
        auto& xr = ooovio::FVioXRSystem::Get();
        if (bEnable && !xr.IsInitialized()) {
            xr.Initialize();
        }
        xr.SetStereoEnabled(bEnable);
        return xr.IsStereoEnabled();
    }

    static FName GetHMDDeviceName() {
        return IXRTrackingSystem::GetDefault()->GetSystemName();
    }

    static void GetOrientationAndPosition(FRotator& DeviceRotation, FVector& DevicePosition) {
        auto pose = ooovio::FVioXRSystem::Get().GetHeadPose();
        DeviceRotation = pose.orientation.Rotator();
        DevicePosition = pose.position;
    }

    static void ResetOrientationAndPosition(float Yaw = 0.0f) {
        ooovio::FVioXRSystem::Get().ResetOrientationAndPosition(Yaw);
    }

    static void SetWorldToMetersScale(UObject* WorldContext, float NewScale = 100.0f) {
        (void)WorldContext;
        ooovio::FVioXRSystem::Get().SetWorldToMetersScale(NewScale);
    }

    static float GetWorldToMetersScale(UObject* WorldContext) {
        (void)WorldContext;
        return ooovio::FVioXRSystem::Get().GetWorldToMetersScale();
    }

    static void SetInterpupillaryDistance(float NewIPD) {
        ooovio::FVioXRSystem::Get().SetInterpupillaryDistanceMeters(NewIPD);
    }

    static float GetInterpupillaryDistance() {
        return ooovio::FVioXRSystem::Get().GetInterpupillaryDistanceMeters();
    }
};
