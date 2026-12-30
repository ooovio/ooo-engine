#pragma once

#include "CoreMinimal.h"

struct FCommandLine {
    static const TCHAR* Get();
    static void Set(const TCHAR* NewCmdLine);
    static void SetFromArgv(int argc, char** argv);
};

struct FParse {
    static bool Param(const TCHAR* Stream, const TCHAR* Match);
    static bool Value(const TCHAR* Stream, const TCHAR* Match, FString& Value, bool bShouldStopOnSeparator = true);
    static bool Value(const TCHAR* Stream, const TCHAR* Match, int32& Value);
    static bool Value(const TCHAR* Stream, const TCHAR* Match, uint32& Value);
    static bool Value(const TCHAR* Stream, const TCHAR* Match, float& Value);
    static bool Value(const TCHAR* Stream, const TCHAR* Match, double& Value);
};
