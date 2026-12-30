#pragma once

#include "CoreMinimal.h"
#include "Engine/Font.h"

struct FCanvasRectItem {
    float X = 0.f, Y = 0.f, W = 0.f, H = 0.f;
    FLinearColor Color = FLinearColor::White;
};

struct FCanvasTextItem {
    FString Text;
    float X = 0.f, Y = 0.f;
    float Scale = 1.f;
    FLinearColor Color = FLinearColor::White;
};

class UCanvas : public UObject {
    OOOVIO_DECLARE_CLASS(UCanvas, UObject, Engine)
public:
    int32 SizeX = 1280;
    int32 SizeY = 720;

    std::vector<FCanvasRectItem> Rects;
    std::vector<FCanvasTextItem> Texts;

    void ResetDrawList() {
        Rects.clear();
        Texts.clear();
    }
};
