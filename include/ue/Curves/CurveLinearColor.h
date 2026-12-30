#pragma once

#include "Curves/CurveFloat.h"

class UCurveLinearColor : public UObject {
    OOOVIO_DECLARE_CLASS(UCurveLinearColor, UObject, Engine)
public:
    FRichCurve FloatCurves[4]; // R, G, B, A

    FLinearColor GetLinearColorValue(float InTime) const {
        return FLinearColor(
            FloatCurves[0].Eval(InTime, 0.0f),
            FloatCurves[1].Eval(InTime, 0.0f),
            FloatCurves[2].Eval(InTime, 0.0f),
            FloatCurves[3].Eval(InTime, 1.0f));
    }

    FLinearColor GetClampedLinearColorValue(float InTime) const {
        FLinearColor C = GetLinearColorValue(InTime);
        C.R = FMath::Clamp(C.R, 0.0f, 1.0f);
        C.G = FMath::Clamp(C.G, 0.0f, 1.0f);
        C.B = FMath::Clamp(C.B, 0.0f, 1.0f);
        C.A = FMath::Clamp(C.A, 0.0f, 1.0f);
        return C;
    }
};
