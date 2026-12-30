#pragma once

#include "CoreMinimal.h"

struct FScreenshotRequest {
    static void RequestScreenshot(const FString& InFilename, bool bShowUI, bool bAddUniqueSuffix);
    static bool HasPendingRequest();
    static bool IsScreenshotRequested() { return HasPendingRequest(); }
    static FString ConsumePendingRequest();
};
