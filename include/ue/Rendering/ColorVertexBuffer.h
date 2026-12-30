#pragma once

#include "CoreMinimal.h"
#include "RenderResource.h"

class FColorVertexBuffer : public FRenderResource {
public:
    TArray<FColor> Colors;

    uint32 GetNumVertices() const { return static_cast<uint32>(Colors.Num()); }

    void InitFromSingleColor(const FColor& Color, uint32 NumVertices) {
        Colors.Init(Color, static_cast<int32>(NumVertices));
    }

    void InitFromColorArray(const TArray<FColor>& InColors) {
        Colors = InColors;
    }

    FColor& VertexColor(uint32 VertexIndex) { return Colors[static_cast<int32>(VertexIndex)]; }
    const FColor& VertexColor(uint32 VertexIndex) const { return Colors[static_cast<int32>(VertexIndex)]; }
};
