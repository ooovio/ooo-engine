#pragma once

#include "Components/PointLightComponent.h"

class USpotLightComponent : public UPointLightComponent {
    OOOVIO_DECLARE_CLASS(USpotLightComponent, UPointLightComponent, Engine)
public:
    float InnerConeAngle = 22.f;
    float OuterConeAngle = 44.f;

    void SetInnerConeAngle(float NewAngle) {
        InnerConeAngle = FMath::Clamp(NewAngle, 0.f, 89.f);
        if (InnerConeAngle > OuterConeAngle) {
            OuterConeAngle = InnerConeAngle;
        }
        MarkRenderStateDirty();
    }

    void SetOuterConeAngle(float NewAngle) {
        OuterConeAngle = FMath::Clamp(NewAngle, 0.f, 89.f);
        if (OuterConeAngle < InnerConeAngle) {
            InnerConeAngle = OuterConeAngle;
        }
        MarkRenderStateDirty();
    }
};
