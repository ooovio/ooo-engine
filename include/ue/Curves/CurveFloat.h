#pragma once

#include "CoreMinimal.h"

enum ERichCurveInterpMode : uint8 {
    RCIM_Linear = 0,
    RCIM_Constant = 1,
    RCIM_Cubic = 2,
    RCIM_None = 3
};

struct FRichCurveKey {
    float Time = 0.0f;
    float Value = 0.0f;
    float ArriveTangent = 0.0f;
    float LeaveTangent = 0.0f;
    ERichCurveInterpMode InterpMode = RCIM_Linear;

    FRichCurveKey() = default;
    FRichCurveKey(float InTime, float InValue, float InArrive = 0.0f, float InLeave = 0.0f,
                  ERichCurveInterpMode InMode = RCIM_Linear)
        : Time(InTime), Value(InValue), ArriveTangent(InArrive), LeaveTangent(InLeave), InterpMode(InMode) {}

    static void _ooovio_apply_struct_props(FRichCurveKey& Dst,
                                           const std::unordered_map<std::string, ::ooovio::FReflectedPropValue>& Props) {
        if (auto it = Props.find("Time"); it != Props.end()) ::ooovio::AssignReflectedField(Dst.Time, it->second);
        if (auto it = Props.find("Value"); it != Props.end()) ::ooovio::AssignReflectedField(Dst.Value, it->second);
        if (auto it = Props.find("ArriveTangent"); it != Props.end()) ::ooovio::AssignReflectedField(Dst.ArriveTangent, it->second);
        if (auto it = Props.find("LeaveTangent"); it != Props.end()) ::ooovio::AssignReflectedField(Dst.LeaveTangent, it->second);
    }
};

struct FRichCurve {
    TArray<FRichCurveKey> Keys;
    float DefaultValue = 0.0f;

    static void _ooovio_apply_struct_props(FRichCurve& Dst,
                                           const std::unordered_map<std::string, ::ooovio::FReflectedPropValue>& Props) {
        if (auto it = Props.find("DefaultValue"); it != Props.end()) {
            ::ooovio::AssignReflectedField(Dst.DefaultValue, it->second);
        }
        if (auto it = Props.find("Keys"); it != Props.end() && it->second.kind == ::ooovio::EReflectedValueKind::Array) {
            Dst.Keys.Empty();
            for (const auto& elem : it->second.array_val) {
                if (elem.kind == ::ooovio::EReflectedValueKind::Map) {
                    FRichCurveKey K;
                    FRichCurveKey::_ooovio_apply_struct_props(K, elem.map_val);
                    Dst.AddKey(K.Time, K.Value, K.InterpMode);
                }
            }
        }
    }

    int32 GetNumKeys() const { return Keys.Num(); }
    void Reset() { Keys.Empty(); }

    void AddKey(float InTime, float InValue, ERichCurveInterpMode InMode = RCIM_Linear) {
        FRichCurveKey Key(InTime, InValue, 0.0f, 0.0f, InMode);
        int32 InsertIdx = Keys.Num();
        for (int32 i = 0; i < Keys.Num(); ++i) {
            if (Keys[i].Time > InTime) {
                InsertIdx = i;
                break;
            }
        }
        Keys.Insert(Key, InsertIdx);
    }

    void UpdateOrAddKey(float InTime, float InValue) {
        for (int32 i = 0; i < Keys.Num(); ++i) {
            if (FMath::IsNearlyEqual(static_cast<double>(Keys[i].Time), static_cast<double>(InTime), 1.e-5)) {
                Keys[i].Value = InValue;
                return;
            }
        }
        AddKey(InTime, InValue);
    }

    void GetTimeRange(float& MinTime, float& MaxTime) const {
        if (Keys.IsEmpty()) {
            MinTime = 0.0f;
            MaxTime = 0.0f;
            return;
        }
        MinTime = Keys[0].Time;
        MaxTime = Keys[Keys.Num() - 1].Time;
    }

    void GetValueRange(float& MinValue, float& MaxValue) const {
        if (Keys.IsEmpty()) {
            MinValue = 0.0f;
            MaxValue = 0.0f;
            return;
        }
        MinValue = MaxValue = Keys[0].Value;
        for (int32 i = 1; i < Keys.Num(); ++i) {
            MinValue = FMath::Min(MinValue, Keys[i].Value);
            MaxValue = FMath::Max(MaxValue, Keys[i].Value);
        }
    }

    float Eval(float InTime, float InDefaultValue = 0.0f) const {
        const int32 NumKeys = Keys.Num();
        if (NumKeys == 0) return InDefaultValue;
        if (NumKeys == 1 || InTime <= Keys[0].Time) return Keys[0].Value;
        if (InTime >= Keys[NumKeys - 1].Time) return Keys[NumKeys - 1].Value;

        // Binary search for segment [Lo, Lo + 1] containing InTime
        int32 Lo = 0;
        int32 Hi = NumKeys - 1;
        while (Lo + 1 < Hi) {
            int32 Mid = Lo + (Hi - Lo) / 2;
            if (Keys[Mid].Time <= InTime) Lo = Mid;
            else Hi = Mid;
        }

        const FRichCurveKey& K0 = Keys[Lo];
        const FRichCurveKey& K1 = Keys[Lo + 1];
        const float Diff = K1.Time - K0.Time;
        if (Diff <= 1.e-7f) return K0.Value;

        const float Alpha = (InTime - K0.Time) / Diff;
        switch (K0.InterpMode) {
            case RCIM_Constant:
                return K0.Value;
            case RCIM_Cubic: {
                const float Alpha2 = Alpha * Alpha;
                const float Alpha3 = Alpha2 * Alpha;
                const float H00 = 2.0f * Alpha3 - 3.0f * Alpha2 + 1.0f;
                const float H10 = Alpha3 - 2.0f * Alpha2 + Alpha;
                const float H01 = -2.0f * Alpha3 + 3.0f * Alpha2;
                const float H11 = Alpha3 - Alpha2;
                return H00 * K0.Value + H10 * Diff * K0.LeaveTangent +
                       H01 * K1.Value + H11 * Diff * K1.ArriveTangent;
            }
            case RCIM_Linear:
            default:
                return K0.Value + (K1.Value - K0.Value) * Alpha;
        }
    }
};

class UCurveBase : public UObject {
    OOOVIO_DECLARE_CLASS(UCurveBase, UObject, Engine)
public:
    virtual void GetTimeRange(float& MinTime, float& MaxTime) const {
        MinTime = 0.0f;
        MaxTime = 0.0f;
    }
    virtual void GetValueRange(float& MinValue, float& MaxValue) const {
        MinValue = 0.0f;
        MaxValue = 0.0f;
    }
};

class UCurveFloat : public UCurveBase {
    OOOVIO_DECLARE_CLASS(UCurveFloat, UCurveBase, Engine)
public:
    FRichCurve FloatCurve;

    float GetFloatValue(float InTime) const {
        return FloatCurve.Eval(InTime);
    }

    virtual void GetTimeRange(float& MinTime, float& MaxTime) const override {
        FloatCurve.GetTimeRange(MinTime, MaxTime);
    }

    virtual void GetValueRange(float& MinValue, float& MaxValue) const override {
        FloatCurve.GetValueRange(MinValue, MaxValue);
    }
};

struct FRuntimeFloatCurve {
    FRichCurve EditorCurveData;
    UCurveFloat* ExternalCurve = nullptr;

    const FRichCurve* GetRichCurveConst() const {
        return ExternalCurve ? &ExternalCurve->FloatCurve : &EditorCurveData;
    }
    FRichCurve* GetRichCurve() {
        return ExternalCurve ? &ExternalCurve->FloatCurve : &EditorCurveData;
    }

    static void _ooovio_apply_struct_props(FRuntimeFloatCurve& Dst,
                                           const std::unordered_map<std::string, ::ooovio::FReflectedPropValue>& Props) {
        if (auto it = Props.find("EditorCurveData"); it != Props.end() && it->second.kind == ::ooovio::EReflectedValueKind::Map) {
            FRichCurve::_ooovio_apply_struct_props(Dst.EditorCurveData, it->second.map_val);
        }
        if (auto it = Props.find("ExternalCurve"); it != Props.end()) {
            ::ooovio::AssignReflectedField(Dst.ExternalCurve, it->second);
        }
    }
};
