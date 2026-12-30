#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"

#include <mutex>
#include <vector>

namespace ooovio_debug_draw {

enum class EPrimitiveType : uint8 {
    Line, Point, Arrow, Box, Sphere, Circle, Capsule, Cylinder, Cone, String
};

struct FDebugPrimitive {
    EPrimitiveType Type = EPrimitiveType::Line;
    FVector A = FVector::ZeroVector;
    FVector B = FVector::ZeroVector;
    FQuat Rotation = FQuat::Identity;
    float Radius = 0.0f;
    float HalfHeight = 0.0f;
    FColor Color = FColor::White;
    float LifeTime = -1.0f;
    bool bPersistent = false;
    FString Text;
};

struct FDebugDrawStore {
    std::mutex Mutex;
    std::vector<FDebugPrimitive> Primitives;

    static FDebugDrawStore& Get() {
        static FDebugDrawStore Instance;
        return Instance;
    }

    void Push(FDebugPrimitive Prim) {
        std::lock_guard<std::mutex> Lock(Mutex);
        if (Primitives.size() >= 4096) Primitives.clear();
        Primitives.push_back(std::move(Prim));
    }

    void Flush() {
        std::lock_guard<std::mutex> Lock(Mutex);
        Primitives.clear();
    }
};

} // namespace ooovio_debug_draw

inline void DrawDebugLine(const UWorld* InWorld, const FVector& LineStart, const FVector& LineEnd,
                          const FColor& Color, bool bPersistentLines = false, float LifeTime = -1.f,
                          uint8 DepthPriority = 0, float Thickness = 0.f) {
    if (!InWorld) return;
    (void)DepthPriority; (void)Thickness;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Line;
    P.A = LineStart; P.B = LineEnd; P.Color = Color;
    P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugPoint(const UWorld* InWorld, const FVector& Position, float Size,
                           const FColor& PointColor, bool bPersistentLines = false, float LifeTime = -1.f,
                           uint8 DepthPriority = 0) {
    if (!InWorld) return;
    (void)DepthPriority;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Point;
    P.A = Position; P.Radius = Size; P.Color = PointColor;
    P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugDirectionalArrow(const UWorld* InWorld, const FVector& LineStart, const FVector& LineEnd,
                                      float ArrowSize, const FColor& Color, bool bPersistentLines = false,
                                      float LifeTime = -1.f, uint8 DepthPriority = 0, float Thickness = 0.f) {
    if (!InWorld) return;
    (void)DepthPriority; (void)Thickness;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Arrow;
    P.A = LineStart; P.B = LineEnd; P.Radius = ArrowSize; P.Color = Color;
    P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugBox(const UWorld* InWorld, const FVector& Center, const FVector& Extent,
                         const FColor& Color, bool bPersistentLines = false, float LifeTime = -1.f,
                         uint8 DepthPriority = 0, float Thickness = 0.f) {
    if (!InWorld) return;
    (void)DepthPriority; (void)Thickness;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Box;
    P.A = Center; P.B = Extent; P.Color = Color;
    P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugBox(const UWorld* InWorld, const FVector& Center, const FVector& Extent,
                         const FQuat& Rotation, const FColor& Color, bool bPersistentLines = false,
                         float LifeTime = -1.f, uint8 DepthPriority = 0, float Thickness = 0.f) {
    if (!InWorld) return;
    (void)DepthPriority; (void)Thickness;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Box;
    P.A = Center; P.B = Extent; P.Rotation = Rotation; P.Color = Color;
    P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugSphere(const UWorld* InWorld, const FVector& Center, float Radius, int32 Segments,
                            const FColor& Color, bool bPersistentLines = false, float LifeTime = -1.f,
                            uint8 DepthPriority = 0, float Thickness = 0.f) {
    if (!InWorld) return;
    (void)Segments; (void)DepthPriority; (void)Thickness;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Sphere;
    P.A = Center; P.Radius = Radius; P.Color = Color;
    P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugCircle(const UWorld* InWorld, const FVector& Center, float Radius, int32 Segments,
                            const FColor& Color, bool bPersistentLines = false, float LifeTime = -1.f,
                            uint8 DepthPriority = 0, float Thickness = 0.f,
                            const FVector& YAxis = FVector(0.0, 1.0, 0.0),
                            const FVector& ZAxis = FVector(0.0, 0.0, 1.0),
                            bool bDrawAxis = true) {
    if (!InWorld) return;
    (void)Segments; (void)DepthPriority; (void)Thickness; (void)YAxis; (void)ZAxis; (void)bDrawAxis;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Circle;
    P.A = Center; P.Radius = Radius; P.Color = Color;
    P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugCircle(const UWorld* InWorld, const FMatrix& TransformMatrix, float Radius,
                            int32 Segments, const FColor& Color, bool bPersistentLines = false,
                            float LifeTime = -1.f, uint8 DepthPriority = 0, float Thickness = 0.f,
                            bool bDrawAxis = true) {
    if (!InWorld) return;
    FVector Origin(TransformMatrix.M[3][0], TransformMatrix.M[3][1], TransformMatrix.M[3][2]);
    DrawDebugCircle(InWorld, Origin, Radius, Segments, Color, bPersistentLines, LifeTime, DepthPriority, Thickness,
                    FVector(0.0, 1.0, 0.0), FVector(0.0, 0.0, 1.0), bDrawAxis);
}

inline void DrawDebugCapsule(const UWorld* InWorld, const FVector& Center, float HalfHeight, float Radius,
                             const FQuat& Rotation, const FColor& Color, bool bPersistentLines = false,
                             float LifeTime = -1.f, uint8 DepthPriority = 0, float Thickness = 0.f) {
    if (!InWorld) return;
    (void)DepthPriority; (void)Thickness;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Capsule;
    P.A = Center; P.Radius = Radius; P.HalfHeight = HalfHeight; P.Rotation = Rotation;
    P.Color = Color; P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugCylinder(const UWorld* InWorld, const FVector& Start, const FVector& End, float Radius,
                              int32 Segments, const FColor& Color, bool bPersistentLines = false,
                              float LifeTime = -1.f, uint8 DepthPriority = 0, float Thickness = 0.f) {
    if (!InWorld) return;
    (void)Segments; (void)DepthPriority; (void)Thickness;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Cylinder;
    P.A = Start; P.B = End; P.Radius = Radius; P.Color = Color;
    P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugCone(const UWorld* InWorld, const FVector& Origin, const FVector& Direction,
                          float Length, float AngleWidth, float AngleHeight, int32 NumSides,
                          const FColor& Color, bool bPersistentLines = false, float LifeTime = -1.f,
                          uint8 DepthPriority = 0, float Thickness = 0.f) {
    if (!InWorld) return;
    (void)AngleWidth; (void)AngleHeight; (void)NumSides; (void)DepthPriority; (void)Thickness;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::Cone;
    P.A = Origin; P.B = Origin + Direction * static_cast<double>(Length);
    P.Color = Color; P.bPersistent = bPersistentLines; P.LifeTime = LifeTime;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void DrawDebugString(const UWorld* InWorld, const FVector& TextLocation, const FString& Text,
                            AActor* TestBaseActor = nullptr, const FColor& TextColor = FColor::White,
                            float Duration = -1.f, bool bDrawShadow = false, float FontScale = 1.f) {
    if (!InWorld) return;
    (void)TestBaseActor; (void)bDrawShadow; (void)FontScale;
    ooovio_debug_draw::FDebugPrimitive P;
    P.Type = ooovio_debug_draw::EPrimitiveType::String;
    P.A = TextLocation; P.Text = Text; P.Color = TextColor; P.LifeTime = Duration;
    ooovio_debug_draw::FDebugDrawStore::Get().Push(std::move(P));
}

inline void FlushPersistentDebugLines(const UWorld* InWorld) {
    (void)InWorld;
    ooovio_debug_draw::FDebugDrawStore::Get().Flush();
}
