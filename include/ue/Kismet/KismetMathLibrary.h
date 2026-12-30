#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include <cmath>
#include <cstdint>

namespace EEasingFunc {
enum Type : uint8 {
    Linear = 0,
    Step = 1,
    SinusoidalIn = 2,
    SinusoidalOut = 3,
    SinusoidalInOut = 4,
    EaseIn = 5,
    EaseOut = 6,
    EaseInOut = 7,
    ExpoIn = 8,
    ExpoOut = 9,
    ExpoInOut = 10,
    CircularIn = 11,
    CircularOut = 12,
    CircularInOut = 13
};
} // namespace EEasingFunc

class UKismetMathLibrary : public UBlueprintFunctionLibrary {
    OOOVIO_DECLARE_CLASS(UKismetMathLibrary, UBlueprintFunctionLibrary, Engine)
public:
    static double Abs(double A) { return FMath::Abs(A); }
    static float Abs(float A) { return FMath::Abs(A); }
    static int32 Abs_Int(int32 A) { return FMath::Abs(A); }

    static double FClamp(double Value, double Min, double Max) { return FMath::Clamp(Value, Min, Max); }
    static int32 Clamp(int32 Value, int32 Min, int32 Max) { return FMath::Clamp(Value, Min, Max); }
    static double FMin(double A, double B) { return FMath::Min(A, B); }
    static double FMax(double A, double B) { return FMath::Max(A, B); }
    static int32 Min(int32 A, int32 B) { return FMath::Min(A, B); }
    static int32 Max(int32 A, int32 B) { return FMath::Max(A, B); }

    static double Lerp(double A, double B, double Alpha) { return FMath::Lerp(A, B, Alpha); }
    static FVector VLerp(const FVector& A, const FVector& B, float Alpha) {
        return A + (B - A) * static_cast<double>(Alpha);
    }
    static FRotator RLerp(const FRotator& A, const FRotator& B, float Alpha, bool bShortestPath = false) {
        if (bShortestPath) {
            FQuat QA = A.Quaternion();
            FQuat QB = B.Quaternion();
            return FQuat::Slerp(QA, QB, static_cast<double>(Alpha)).Rotator();
        }
        return A + (B - A) * static_cast<double>(Alpha);
    }

    static double SafeDivide(double A, double B) {
        return FMath::IsNearlyZero(B) ? 0.0 : (A / B);
    }

    static double NormalizeToRange(double Value, double RangeMin, double RangeMax) {
        if (FMath::IsNearlyEqual(RangeMin, RangeMax)) {
            return Value < RangeMin ? 0.0 : 1.0;
        }
        return (Value - RangeMin) / (RangeMax - RangeMin);
    }

    static double MapRangeUnclamped(double Value, double InRangeA, double InRangeB, double OutRangeA, double OutRangeB) {
        return Lerp(OutRangeA, OutRangeB, NormalizeToRange(Value, InRangeA, InRangeB));
    }

    static double MapRangeClamped(double Value, double InRangeA, double InRangeB, double OutRangeA, double OutRangeB) {
        double Pct = FMath::Clamp(NormalizeToRange(Value, InRangeA, InRangeB), 0.0, 1.0);
        return Lerp(OutRangeA, OutRangeB, Pct);
    }

    static double Ease(double A, double B, double Alpha, EEasingFunc::Type EasingFunc,
                       double BlendExp = 2.0, int32 Steps = 2) {
        const double T = FMath::Clamp(Alpha, 0.0, 1.0);
        double ModifiedAlpha = T;
        switch (EasingFunc) {
            case EEasingFunc::Linear:
                ModifiedAlpha = T;
                break;
            case EEasingFunc::Step: {
                const int32 S = FMath::Max(1, Steps);
                ModifiedAlpha = std::floor(T * static_cast<double>(S)) / static_cast<double>(S);
                break;
            }
            case EEasingFunc::SinusoidalIn:
                ModifiedAlpha = 1.0 - std::cos(T * PI * 0.5);
                break;
            case EEasingFunc::SinusoidalOut:
                ModifiedAlpha = std::sin(T * PI * 0.5);
                break;
            case EEasingFunc::SinusoidalInOut:
                ModifiedAlpha = -0.5 * (std::cos(PI * T) - 1.0);
                break;
            case EEasingFunc::EaseIn:
                ModifiedAlpha = std::pow(T, BlendExp);
                break;
            case EEasingFunc::EaseOut:
                ModifiedAlpha = 1.0 - std::pow(1.0 - T, BlendExp);
                break;
            case EEasingFunc::EaseInOut:
                ModifiedAlpha = (T < 0.5)
                    ? (0.5 * std::pow(2.0 * T, BlendExp))
                    : (1.0 - 0.5 * std::pow(2.0 * (1.0 - T), BlendExp));
                break;
            case EEasingFunc::ExpoIn:
                ModifiedAlpha = (T == 0.0) ? 0.0 : std::pow(2.0, 10.0 * (T - 1.0));
                break;
            case EEasingFunc::ExpoOut:
                ModifiedAlpha = (T == 1.0) ? 1.0 : (1.0 - std::pow(2.0, -10.0 * T));
                break;
            case EEasingFunc::ExpoInOut:
                if (T == 0.0 || T == 1.0) {
                    ModifiedAlpha = T;
                } else if (T < 0.5) {
                    ModifiedAlpha = 0.5 * std::pow(2.0, 20.0 * T - 10.0);
                } else {
                    ModifiedAlpha = 1.0 - 0.5 * std::pow(2.0, -20.0 * T + 10.0);
                }
                break;
            case EEasingFunc::CircularIn:
                ModifiedAlpha = 1.0 - std::sqrt(FMath::Max(0.0, 1.0 - T * T));
                break;
            case EEasingFunc::CircularOut:
                ModifiedAlpha = std::sqrt(FMath::Max(0.0, 1.0 - (T - 1.0) * (T - 1.0)));
                break;
            case EEasingFunc::CircularInOut:
                ModifiedAlpha = (T < 0.5)
                    ? (0.5 * (1.0 - std::sqrt(FMath::Max(0.0, 1.0 - 4.0 * T * T))))
                    : (0.5 * (std::sqrt(FMath::Max(0.0, 1.0 - 4.0 * (T - 1.0) * (T - 1.0))) + 1.0));
                break;
        }
        return Lerp(A, B, ModifiedAlpha);
    }

    static double FInterpTo(double Current, double Target, double DeltaTime, double InterpSpeed) {
        if (InterpSpeed <= 0.0) return Target;
        const double Dist = Target - Current;
        if (Dist * Dist < SMALL_NUMBER) return Target;
        const double DeltaMove = Dist * FMath::Clamp(DeltaTime * InterpSpeed, 0.0, 1.0);
        return Current + DeltaMove;
    }

    static FVector VInterpTo(const FVector& Current, const FVector& Target, double DeltaTime, double InterpSpeed) {
        if (InterpSpeed <= 0.0) return Target;
        const FVector Dist = Target - Current;
        if (Dist.SizeSquared() < SMALL_NUMBER) return Target;
        const FVector DeltaMove = Dist * FMath::Clamp(DeltaTime * InterpSpeed, 0.0, 1.0);
        return Current + DeltaMove;
    }

    static FRotator RInterpTo(const FRotator& Current, const FRotator& Target, double DeltaTime, double InterpSpeed) {
        if (InterpSpeed <= 0.0) return Target;
        FRotator Delta = NormalizedDeltaRotator(Target, Current);
        const double Alpha = FMath::Clamp(DeltaTime * InterpSpeed, 0.0, 1.0);
        return (Current + Delta * Alpha).GetNormalized();
    }

    static FRotator NormalizedDeltaRotator(const FRotator& A, const FRotator& B) {
        return FRotator(FMath::FindDeltaAngleDegrees(B.Pitch, A.Pitch),
                        FMath::FindDeltaAngleDegrees(B.Yaw, A.Yaw),
                        FMath::FindDeltaAngleDegrees(B.Roll, A.Roll));
    }

    static FRotator FindLookAtRotation(const FVector& Start, const FVector& Target) {
        return (Target - Start).GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector).Rotation();
    }

    static FRotator MakeRotFromX(const FVector& X) { return X.Rotation(); }
    static FRotator MakeRotFromXY(const FVector& X, const FVector& Y) { return FRotationMatrix::MakeFromXY(X, Y).Rotator(); }
    static FRotator MakeRotFromXZ(const FVector& X, const FVector& Z) { return FRotationMatrix::MakeFromXZ(X, Z).Rotator(); }
    static FRotator MakeRotFromYX(const FVector& Y, const FVector& X) { return FRotationMatrix::MakeFromYX(Y, X).Rotator(); }
    static FRotator MakeRotFromZX(const FVector& Z, const FVector& X) { return FRotationMatrix::MakeFromZX(Z, X).Rotator(); }

    static FVector GetForwardVector(const FRotator& InRot) { return InRot.RotateVector(FVector::ForwardVector); }
    static FVector GetRightVector(const FRotator& InRot) { return InRot.RotateVector(FVector::RightVector); }
    static FVector GetUpVector(const FRotator& InRot) { return InRot.RotateVector(FVector::UpVector); }

    static double Vector_Distance(const FVector& V1, const FVector& V2) { return FVector::Distance(V1, V2); }
    static double Vector_DistanceSquared(const FVector& V1, const FVector& V2) { return FVector::DistSquared(V1, V2); }
    static double Dot_VectorVector(const FVector& A, const FVector& B) { return FVector::DotProduct(A, B); }
    static FVector Cross_VectorVector(const FVector& A, const FVector& B) { return FVector::CrossProduct(A, B); }
    static FVector Normal(const FVector& A, float Tolerance = 0.0001f) { return A.GetSafeNormal(static_cast<double>(Tolerance)); }

    static bool NearlyEqual_FloatFloat(double A, double B, double ErrorTolerance = 1.e-6) {
        return FMath::IsNearlyEqual(A, B, ErrorTolerance);
    }

    static double DegSin(double A) { return std::sin(FMath::DegreesToRadians(A)); }
    static double DegCos(double A) { return std::cos(FMath::DegreesToRadians(A)); }
    static double DegAtan2(double Y, double X) { return FMath::RadiansToDegrees(std::atan2(Y, X)); }

    static double RandomFloat() {
        return static_cast<double>(NextRng() & 0xFFFFFFFFULL) / static_cast<double>(0x100000000ULL);
    }

    static double RandomFloatInRange(double MinVal, double MaxVal) {
        return MinVal + (MaxVal - MinVal) * RandomFloat();
    }

    static int32 RandomInteger(int32 MaxVal) {
        if (MaxVal <= 0) return 0;
        return static_cast<int32>(NextRng() % static_cast<uint64_t>(MaxVal));
    }

    static int32 RandomIntegerInRange(int32 MinVal, int32 MaxVal) {
        if (MaxVal <= MinVal) return MinVal;
        return MinVal + RandomInteger(MaxVal - MinVal + 1);
    }

    static bool RandomBool() { return (NextRng() & 1ULL) != 0ULL; }
    static bool RandomBoolWithWeight(float Weight) { return RandomFloat() < static_cast<double>(Weight); }

    static FVector RandomUnitVector() {
        const double Z = RandomFloatInRange(-1.0, 1.0);
        const double Angle = RandomFloatInRange(0.0, 2.0 * PI);
        const double R = std::sqrt(FMath::Max(0.0, 1.0 - Z * Z));
        return FVector(R * std::cos(Angle), R * std::sin(Angle), Z);
    }

private:
    static uint64_t NextRng() {
        static thread_local uint64_t State = 0x9E3779B97F4A7C15ULL;
        State ^= State >> 12;
        State ^= State << 25;
        State ^= State >> 27;
        return State * 0x2545F4914F6CDD1DULL;
    }
};
