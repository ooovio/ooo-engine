#pragma once

#include "Engine/World.h"

struct FProcMeshTangent {
    FVector TangentX = FVector::ForwardVector;
    bool bFlipTangentY = false;

    FProcMeshTangent() = default;
    FProcMeshTangent(const FVector& InTangentX, bool bInFlipTangentY)
        : TangentX(InTangentX), bFlipTangentY(bInFlipTangentY) {}
    FProcMeshTangent(double X, double Y, double Z)
        : TangentX(X, Y, Z), bFlipTangentY(false) {}
};

struct FProcMeshVertex {
    FVector Position = FVector::ZeroVector;
    FVector Normal = FVector::UpVector;
    FProcMeshTangent Tangent;
    FColor Color = FColor::White;
    FVector2D UV0 = FVector2D::ZeroVector;
};

struct FProcMeshSection {
    TArray<FProcMeshVertex> ProcVertexBuffer;
    TArray<uint32> ProcIndexBuffer;
    TArray<FVector3f> CollisionPositions;
    std::vector<uint8_t> CompressedGpuBlob;
    FBox SectionLocalBox;
    uint32 CachedVertexCount = 0;
    uint32 CachedIndexCount = 0;
    uint32 CompressedVertexCount = 0;
    uint32 CompressedIndexCount = 0;
    bool bEnableCollision = false;
    bool bSectionVisible = true;
    bool bAllowCpuVertexRelease = true;
};

class UProceduralMeshComponent : public UPrimitiveComponent {
    OOOVIO_DECLARE_CLASS(UProceduralMeshComponent, UPrimitiveComponent, Engine)
public:
    TArray<FProcMeshSection> ProcMeshSections;
    uint64 GeometryRevision = 0;

    UProceduralMeshComponent() { PrimitiveKind = EPrimitiveKind::ProceduralMesh; }

    int32 GetNumSections() const { return ProcMeshSections.Num(); }

    FProcMeshSection* GetProcMeshSection(int32 SectionIndex) {
        return ProcMeshSections.IsValidIndex(SectionIndex) ? &ProcMeshSections[SectionIndex] : nullptr;
    }
    const FProcMeshSection* GetProcMeshSection(int32 SectionIndex) const {
        return ProcMeshSections.IsValidIndex(SectionIndex) ? &ProcMeshSections[SectionIndex] : nullptr;
    }

    virtual void GetMeshId(FString& OutMeshId) {
        OutMeshId = FString::Printf(TEXT("ProcMesh_%s_%d"), ObjectId.ToString().c_str(), GetNumSections());
    }

    void CreateMeshSection(int32 SectionIndex,
                           const TArray<FVector>& Vertices,
                           const TArray<int32>& Triangles,
                           const TArray<FVector>& Normals,
                           const TArray<FVector2D>& UV0,
                           const TArray<FColor>& VertexColors,
                           const TArray<FProcMeshTangent>& Tangents,
                           bool bCreateCollision);

    void UpdateMeshSection(int32 SectionIndex,
                           const TArray<FVector>& Vertices,
                           const TArray<FVector>& Normals,
                           const TArray<FVector2D>& UV0,
                           const TArray<FColor>& VertexColors,
                           const TArray<FProcMeshTangent>& Tangents);

    void ClearMeshSection(int32 SectionIndex);
    void ClearAllMeshSections();

    virtual void UpdateBounds() override;
    virtual void SyncCollisionBody() override;
};
