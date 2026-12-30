#pragma once

#include "CoreMinimal.h"

class UFont : public UObject {
    OOOVIO_DECLARE_CLASS(UFont, UObject, Engine)
public:
    float GlyphWidth = 10.f;
    float GlyphHeight = 18.f;
};
