#pragma once

#include "CoreMinimal.h"

class FShaderPipelineCache {
public:
    enum class EBatchMode : uint8 {
        Background = 0,
        Fast = 1,
        Precompile = 2
    };

    static uint32 NumPrecompilesRemaining() { return 0u; }
    static bool IsPrecompiling() { return false; }
    static void SetBatchMode(EBatchMode Mode) { (void)Mode; }
    static void PauseBatching() {}
    static void ResumeBatching() {}
    static bool OpenPipelineFileCache(const FString& Name, int32 Platform = 0) {
        (void)Name;
        (void)Platform;
        return true;
    }
    static void ClosePipelineFileCache() {}
};
