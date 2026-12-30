#pragma once

#include "Curves/CurveFloat.h"

class UCurveVector : public UObject {
    OOOVIO_DECLARE_CLASS(UCurveVector, UObject, Engine)
public:
    FRichCurve FloatCurves[3]; // X, Y, Z

    FVector GetVectorValue(float InTime) const {
        return FVector(
            static_cast<double>(FloatCurves[0].Eval(InTime, 0.0f)),
            static_cast<double>(FloatCurves[1].Eval(InTime, 0.0f)),
            static_cast<double>(FloatCurves[2].Eval(InTime, 0.0f)));
    }
};
