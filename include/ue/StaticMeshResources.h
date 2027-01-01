#pragma once

#include "CoreMinimal.h"
#include "Rendering/ColorVertexBuffer.h"

struct FMeshSectionRange {
    uint32 MaterialIndex = 0;
    uint32 FirstIndex = 0;
    uint32 IndexCount = 0;
};

struct FStaticMeshVertexBuffers {
    FColorVertexBuffer ColorVertexBuffer;
};

struct FStaticMeshLODResources {
    FStaticMeshVertexBuffers VertexBuffers;
    TArray<FVector3f> Positions;
    TArray<FVector3f> Normals;
    TArray<FVector3f> Tangents;
    TArray<FVector2f> UVs;
    TArray<uint32> Indices;
    TArray<int32> TriangleMaterialSlots;
    TArray<FMeshSectionRange> Sections;
    uint32 CachedVertexCount = 0;
    uint32 CachedIndexCount = 0;
    bool bRenderCpuBuffersReleased = false;

    int32 GetNumVertices() const { return Positions.Num() > 0 ? Positions.Num() : static_cast<int32>(CachedVertexCount); }
    int32 GetNumTriangles() const { return Indices.Num() >= 3 ? (Indices.Num() / 3) : static_cast<int32>(CachedIndexCount / 3); }
    bool HasCompleteRenderCpuBuffers() const {
        return !bRenderCpuBuffersReleased && !Positions.IsEmpty() && Indices.Num() >= 3;
    }

    uint64_t ReleaseRenderCpuBuffers(bool bReleasePositionsAndIndices) {
        uint64_t freed_bytes = 0u;
        if (Positions.Num() > 0) CachedVertexCount = static_cast<uint32>(Positions.Num());
        if (Indices.Num() > 0) CachedIndexCount = static_cast<uint32>(Indices.Num());
        freed_bytes += static_cast<uint64_t>(Normals.Num()) * sizeof(FVector3f);
        freed_bytes += static_cast<uint64_t>(Tangents.Num()) * sizeof(FVector3f);
        freed_bytes += static_cast<uint64_t>(UVs.Num()) * sizeof(FVector2f);
        freed_bytes += static_cast<uint64_t>(VertexBuffers.ColorVertexBuffer.Colors.Num()) * sizeof(FColor);
        Normals.Empty(); Normals.Shrink();
        Tangents.Empty(); Tangents.Shrink();
        UVs.Empty(); UVs.Shrink();
        VertexBuffers.ColorVertexBuffer.Colors.Empty();
        VertexBuffers.ColorVertexBuffer.Colors.Shrink();
        if (bReleasePositionsAndIndices) {
            freed_bytes += static_cast<uint64_t>(Positions.Num()) * sizeof(FVector3f);
            freed_bytes += static_cast<uint64_t>(Indices.Num()) * sizeof(uint32);
            Positions.Empty(); Positions.Shrink();
            Indices.Empty(); Indices.Shrink();
        }
        bRenderCpuBuffersReleased = true;
        return freed_bytes;
    }
};

class FStaticMeshRenderData {
public:
    TArray<FStaticMeshLODResources> LODResources;
    FBox Bounds;
};
