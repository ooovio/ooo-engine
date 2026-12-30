#pragma once

#include "CoreMinimal.h"

struct FPaths {
    static FString ProjectDir();
    static FString ProjectContentDir();
    static FString ProjectSavedDir();
    static FString ProjectConfigDir();
    static FString EngineDir();

    static void SetProjectDir(const FString& InDir);
    static void SetEngineDir(const FString& InDir);

    static bool FileExists(const FString& InPath);
    static bool DirectoryExists(const FString& InPath);
    static bool CollapseRelativeDirectories(FString& InPath);
    static FString ConvertRelativePathToFull(const FString& InPath);
    static FString GetPath(const FString& InPath);
    static FString GetCleanFilename(const FString& InPath);
    static FString GetBaseFilename(const FString& InPath, bool bRemovePath = true);
    static FString GetExtension(const FString& InPath, bool bIncludeDot = false);
};
