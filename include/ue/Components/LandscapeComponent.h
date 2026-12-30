#pragma once

#include "ProceduralMeshComponent.h"
#include "ooovio/uuid7.h"

#include <vector>

struct FLandscapeChunk {
    ooovio::Uuid7 ChunkId;
    int32 SectionIndex = INDEX_NONE;
    int32 StartX = 0;
    int32 StartY = 0;
    int32 CellsX = 0;
    int32 CellsY = 0;
    int32 CurrentStride = 1;
    FBox LocalBounds;

    FLandscapeChunk() : ChunkId(ooovio::Uuid7::New()) {}
};

class ULandscapeComponent : public UProceduralMeshComponent {
    OOOVIO_DECLARE_CLASS(ULandscapeComponent, UProceduralMeshComponent, Engine)
public:
    ooovio::Uuid7 LandscapeId;

    ULandscapeComponent() : LandscapeId(ooovio::Uuid7::New()) {}

    void CreateFromHeightmap(int32 InSizeX,
                             int32 InSizeY,
                             double InGridSpacingCm,
                             double InHeightScaleCm,
                             const std::vector<float>& InHeights,
                             int32 ChunkSize = 32,
                             bool bEnableCollision = true);

    void RebuildLodForCamera(const FVector& CameraWorldPos, double LodDistanceCm = 8000.0);

    double SampleHeightAtWorld(double WorldX, double WorldY) const;

    int32 GetSizeX() const { return SizeX_; }
    int32 GetSizeY() const { return SizeY_; }
    double GetGridSpacingCm() const { return GridSpacingCm_; }
    double GetHeightScaleCm() const { return HeightScaleCm_; }
    int32 GetChunkSize() const { return ChunkSize_; }
    int32 GetChunkCount() const { return static_cast<int32>(Chunks_.size()); }
    int32 GetChunkStride(int32 ChunkIndex) const;
    const FLandscapeChunk* GetChunk(int32 ChunkIndex) const;
    int32 GetTotalTriangleCount() const;

    virtual void GetMeshId(FString& OutMeshId) override {
        OutMeshId = FString::Printf(TEXT("Landscape_%s_%dx%d"),
                                    LandscapeId.ToString().c_str(), SizeX_, SizeY_);
    }

private:
    void BuildChunkSection(FLandscapeChunk& Chunk, int32 Stride);
    FVector ComputeVertexNormal(int32 gx, int32 gy) const;
    double SampleHeightGrid(int32 gx, int32 gy) const;

    int32 SizeX_ = 0;
    int32 SizeY_ = 0;
    double GridSpacingCm_ = 100.0;
    double HeightScaleCm_ = 1.0;
    int32 ChunkSize_ = 32;
    bool bEnableCollision_ = true;
    std::vector<float> Heights_;
    std::vector<FLandscapeChunk> Chunks_;
};
