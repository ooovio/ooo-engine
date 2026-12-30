#pragma once

#include "CoreMinimal.h"

struct FFileHelper {
    enum class EEncodingOptions : uint8 {
        AutoDetect = 0,
        ForceAnsi,
        ForceUnicode,
        ForceUTF8,
        ForceUTF8WithoutBOM
    };

    static bool LoadFileToArray(TArray<uint8>& Result, const TCHAR* Filename);
    static bool LoadFileToString(FString& Result, const TCHAR* Filename);
    static bool SaveStringToFile(const FString& String, const TCHAR* Filename,
                                 EEncodingOptions EncodingOptions = EEncodingOptions::AutoDetect);
    static bool SaveArrayToFile(const TArray<uint8>& Array, const TCHAR* Filename);
};
