#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "IXRTrackingSystem.h"

class UHeadMountedDisplayFunctionLibrary : public UBlueprintFunctionLibrary {
    OOO_DECLARE_CLASS(UHeadMountedDisplayFunctionLibrary, UBlueprintFunctionLibrary, HeadMountedDisplay)
public:
    static bool IsHeadMountedDisplayEnabled() {
        return ooo::FVioXRSystem::Get().IsStereoEnabled();
    }

    static bool EnableHMD(bool bEnable) {
        auto& xr = ooo::FVioXRSystem::Get();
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
        auto pose = ooo::FVioXRSystem::Get().GetHeadPose();
        DeviceRotation = pose.orientation.Rotator();
        DevicePosition = pose.position;
    }

    static void ResetOrientationAndPosition(float Yaw = 0.0f) {
        ooo::FVioXRSystem::Get().ResetOrientationAndPosition(Yaw);
    }

    static void SetWorldToMetersScale(UObject* WorldContext, float NewScale = 100.0f) {
        (void)WorldContext;
        ooo::FVioXRSystem::Get().SetWorldToMetersScale(NewScale);
    }

    static float GetWorldToMetersScale(UObject* WorldContext) {
        (void)WorldContext;
        return ooo::FVioXRSystem::Get().GetWorldToMetersScale();
    }

    static void SetInterpupillaryDistance(float NewIPD) {
        ooo::FVioXRSystem::Get().SetInterpupillaryDistanceMeters(NewIPD);
    }

    static float GetInterpupillaryDistance() {
        return ooo::FVioXRSystem::Get().GetInterpupillaryDistanceMeters();
    }
};
