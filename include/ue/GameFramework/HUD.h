#pragma once

#include "Engine/World.h"
#include "Engine/Canvas.h"
#include "Engine/Font.h"

class AHUD : public AActor {
    OOOVIO_DECLARE_CLASS(AHUD, AActor, Engine)
public:
    APlayerController* PlayerOwner = nullptr;
    UCanvas* Canvas = nullptr;

    APlayerController* GetOwningPlayerController() const { return PlayerOwner; }
    virtual void DrawHUD() {}

    void DrawRect(const FLinearColor& RectColor, float ScreenX, float ScreenY, float ScreenW, float ScreenH) {
        if (Canvas) Canvas->Rects.push_back({ScreenX, ScreenY, ScreenW, ScreenH, RectColor});
    }

    void DrawText(const FString& Text, const FLinearColor& TextColor, float ScreenX, float ScreenY,
                  UFont* Font = nullptr, float Scale = 1.f, bool bScalePosition = false) {
        (void)Font; (void)bScalePosition;
        if (Canvas) Canvas->Texts.push_back({Text, ScreenX, ScreenY, Scale, TextColor});
    }

    void GetTextSize(const FString& Text, float& OutWidth, float& OutHeight, UFont* Font = nullptr, float Scale = 1.f) const {
        float gw = Font ? Font->GlyphWidth : 10.f;
        float gh = Font ? Font->GlyphHeight : 18.f;
        OutWidth = static_cast<float>(Text.Len()) * gw * Scale;
        OutHeight = gh * Scale;
    }
};
