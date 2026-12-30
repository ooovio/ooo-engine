#pragma once

#include "Components/InstancedStaticMeshComponent.h"

class UHierarchicalInstancedStaticMeshComponent : public UInstancedStaticMeshComponent {
    OOOVIO_DECLARE_CLASS(UHierarchicalInstancedStaticMeshComponent, UInstancedStaticMeshComponent, Engine)
public:
    int32 DesiredInstancesPerLeaf = 16;
    bool bAutoRebuildTreeOnInstanceChanges = true;
    int32 OcclusionLayerNumNodes = 0;

    UHierarchicalInstancedStaticMeshComponent() = default;

    void BuildTreeIfOutdated(bool bAsync = false, bool bForceUpdate = false) {
        (void)bAsync;
        (void)bForceUpdate;
        UpdateBounds();
        const int32 count = GetInstanceCount();
        const int32 leafSize = FMath::Max(1, DesiredInstancesPerLeaf);
        OcclusionLayerNumNodes = count > 0 ? (count + leafSize - 1) / leafSize : 0;
    }
};
