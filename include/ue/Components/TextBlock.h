#pragma once

#include "Blueprint/UserWidget.h"

class UTextBlock : public UWidget {
    OOOVIO_DECLARE_CLASS(UTextBlock, UWidget, UMG)
public:
    std::shared_ptr<FVioTextBlock> VioText;
    FString TextString;
    FSlateColor ColorAndOpacity = FSlateColor(FLinearColor::White);
    float MinDesiredWidth = 0.0f;
    bool bSimpleTextMode = false;

    UTextBlock() {
        VioText = std::make_shared<FVioTextBlock>();
        BackingWidget = VioText;
    }

    std::shared_ptr<FVioTextBlock> GetVioText() const { return VioText; }

    void SetText(const FString& InText) {
        TextString = InText;
        if (VioText) {
            VioText->SetText(InText);
        }
    }

    void SetText(const TCHAR* InText) {
        SetText(FString(InText ? InText : TEXT("")));
    }

    template <typename TTextLike>
        requires (!std::is_same_v<std::decay_t<TTextLike>, FString> &&
                  requires(const TTextLike& T) { { T.ToString() } -> std::convertible_to<FString>; })
    void SetText(const TTextLike& InText) {
        SetText(FString(InText.ToString()));
    }

    const FString& GetTextString() const { return TextString; }

    void SetColorAndOpacity(const FSlateColor& InColorAndOpacity) {
        ColorAndOpacity = InColorAndOpacity;
        if (VioText) {
            VioText->ColorAndOpacity = InColorAndOpacity.GetSpecifiedColor();
        }
    }

    void SetColorAndOpacity(const FLinearColor& InColor) {
        SetColorAndOpacity(FSlateColor(InColor));
    }

    void SetOpacity(float InOpacity) {
        ColorAndOpacity.SpecifiedColor.A = InOpacity;
        if (VioText) {
            VioText->ColorAndOpacity.A = InOpacity;
        }
    }

    void SetMinDesiredWidth(float InMinDesiredWidth) {
        MinDesiredWidth = InMinDesiredWidth;
        if (VioText) {
            VioText->MinDesiredWidth = InMinDesiredWidth;
        }
    }

    void SetFontScale(float InFontScale) {
        if (VioText) {
            VioText->FontScale = InFontScale;
        }
    }
};
