#pragma once

#include "CoreMinimal.h"
#include "UObject/Object.h"
#include "UObject/Interface.h"

#include <chrono>
#include <ctime>

struct FIntPoint {
    int32 X = 0;
    int32 Y = 0;

    FIntPoint() = default;
    FIntPoint(int32 InX, int32 InY) : X(InX), Y(InY) {}

    bool operator==(const FIntPoint& O) const { return X == O.X && Y == O.Y; }
    bool operator!=(const FIntPoint& O) const { return !(*this == O); }
    FIntPoint operator+(const FIntPoint& O) const { return {X + O.X, Y + O.Y}; }
    FIntPoint operator-(const FIntPoint& O) const { return {X - O.X, Y - O.Y}; }
};

struct FIntVector {
    int32 X = 0;
    int32 Y = 0;
    int32 Z = 0;

    FIntVector() = default;
    FIntVector(int32 InX, int32 InY, int32 InZ) : X(InX), Y(InY), Z(InZ) {}

    bool operator==(const FIntVector& O) const { return X == O.X && Y == O.Y && Z == O.Z; }
    bool operator!=(const FIntVector& O) const { return !(*this == O); }
};

struct FVector4 {
    double X = 0.0, Y = 0.0, Z = 0.0, W = 0.0;

    FVector4() = default;
    FVector4(double InX, double InY, double InZ, double InW = 1.0)
        : X(InX), Y(InY), Z(InZ), W(InW) {}
    explicit FVector4(const FVector& V, double InW = 1.0)
        : X(V.X), Y(V.Y), Z(V.Z), W(InW) {}
};

struct FPlane : public FVector {
    double W = 0.0;

    FPlane() = default;
    FPlane(double InX, double InY, double InZ, double InW)
        : FVector(InX, InY, InZ), W(InW) {}
    FPlane(const FVector& InBase, const FVector& InNormal)
        : FVector(InNormal), W(FVector::DotProduct(InBase, InNormal)) {}

    double PlaneDot(const FVector& P) const {
        return X * P.X + Y * P.Y + Z * P.Z - W;
    }
};

struct FBox2D {
    FVector2D Min = FVector2D::ZeroVector;
    FVector2D Max = FVector2D::ZeroVector;
    uint8 bIsValid = 0;

    FBox2D() = default;
    FBox2D(const FVector2D& InMin, const FVector2D& InMax) : Min(InMin), Max(InMax), bIsValid(1) {}
    FVector2D GetCenter() const { return (Min + Max) * 0.5; }
    FVector2D GetSize() const { return Max - Min; }
};

struct FTimespan {
    int64 Ticks = 0; // 100-nanosecond ticks

    FTimespan() = default;
    explicit FTimespan(int64 InTicks) : Ticks(InTicks) {}
    double GetTotalSeconds() const { return static_cast<double>(Ticks) / 1e7; }
    double GetTotalMilliseconds() const { return static_cast<double>(Ticks) / 1e4; }
    static FTimespan FromSeconds(double Seconds) { return FTimespan(static_cast<int64>(Seconds * 1e7)); }
};

struct FDateTime {
    int64 Ticks = 0;

    FDateTime() = default;
    explicit FDateTime(int64 InTicks) : Ticks(InTicks) {}

    static FDateTime UtcNow() {
        auto now = std::chrono::system_clock::now().time_since_epoch();
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
        return FDateTime(ns / 100);
    }
    static FDateTime Now() { return UtcNow(); }
    int64 GetTicks() const { return Ticks; }
    FTimespan operator-(const FDateTime& Other) const { return FTimespan(Ticks - Other.Ticks); }
    bool operator==(const FDateTime& O) const { return Ticks == O.Ticks; }
    bool operator!=(const FDateTime& O) const { return Ticks != O.Ticks; }
    bool operator<(const FDateTime& O) const { return Ticks < O.Ticks; }
};
