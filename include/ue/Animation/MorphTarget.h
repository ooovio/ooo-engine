#pragma once

#include "CoreMinimal.h"

struct FMorphTargetDelta {
    FVector3f PositionDelta{};
    FVector3f TangentZDelta{};
    uint32 SourceIdx = 0;
};

struct FMorphTargetLODModel {
    TArray<FMorphTargetDelta> Vertices;
    int32 NumBaseMeshVerts = 0;
    uint32 CachedDeltaCount = 0;
};

class UMorphTarget : public UObject {
    OOOVIO_DECLARE_CLASS(UMorphTarget, UObject, Engine)
public:
    TArray<FMorphTargetLODModel> MorphLODModels;

    const TArray<FMorphTargetLODModel>& GetMorphLODModels() const { return MorphLODModels; }
    bool HasDataForLOD(int32 LODIndex) const {
        return MorphLODModels.IsValidIndex(LODIndex) &&
               (!MorphLODModels[LODIndex].Vertices.IsEmpty() || MorphLODModels[LODIndex].CachedDeltaCount > 0u);
    }
};
