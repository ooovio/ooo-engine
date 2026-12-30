#pragma once

#include "CoreMinimal.h"
#include "ooovio/vio_media.h"

class UMediaSource : public UObject {
    OOOVIO_DECLARE_CLASS(UMediaSource, UObject, MediaAssets)
public:
    FString SourceUrl;

    virtual FString GetUrl() const { return SourceUrl; }
};

class UFileMediaSource : public UMediaSource {
    OOOVIO_DECLARE_CLASS(UFileMediaSource, UMediaSource, MediaAssets)
public:
    FString FilePath;

    void SetFilePath(const FString& Path) {
        FilePath = Path;
        SourceUrl = Path;
    }

    virtual FString GetUrl() const override { return FilePath.IsEmpty() ? SourceUrl : FilePath; }
};

using UMediaPlayer = UVioMediaPlayer;
