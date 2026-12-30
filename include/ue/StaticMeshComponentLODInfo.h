#pragma once

#include "CoreMinimal.h"
#include "Rendering/ColorVertexBuffer.h"

struct FStaticMeshComponentLODInfo {
    FColorVertexBuffer* OverrideVertexColors = nullptr;

    FStaticMeshComponentLODInfo() = default;
    ~FStaticMeshComponentLODInfo() {
        delete OverrideVertexColors;
        OverrideVertexColors = nullptr;
    }
    FStaticMeshComponentLODInfo(const FStaticMeshComponentLODInfo&) = delete;
    FStaticMeshComponentLODInfo& operator=(const FStaticMeshComponentLODInfo&) = delete;
    FStaticMeshComponentLODInfo(FStaticMeshComponentLODInfo&& O) noexcept
        : OverrideVertexColors(O.OverrideVertexColors) {
        O.OverrideVertexColors = nullptr;
    }
    FStaticMeshComponentLODInfo& operator=(FStaticMeshComponentLODInfo&& O) noexcept {
        if (this != &O) {
            delete OverrideVertexColors;
            OverrideVertexColors = O.OverrideVertexColors;
            O.OverrideVertexColors = nullptr;
        }
        return *this;
    }
};
