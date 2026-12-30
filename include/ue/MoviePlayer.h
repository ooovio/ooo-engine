#pragma once

#include "CoreMinimal.h"

class SWidget;

enum EMoviePlaybackType : uint8 {
    MT_Normal = 0,
    MT_Looped = 1,
    MT_LoadingLoop = 2,
    MT_MAX = 3
};

struct FLoadingScreenAttributes {
    float MinimumLoadingScreenDisplayTime = -1.0f;
    bool bAutoCompleteWhenLoadingCompletes = true;
    bool bMoviesAreSkippable = true;
    bool bWaitForManualStop = false;
    bool bAllowInEarlyStartup = false;
    bool bAllowEngineTick = false;
    EMoviePlaybackType PlaybackType = MT_Normal;
    TArray<FString> MoviePaths;
    TSharedPtr<SWidget> WidgetLoadingScreen;

    static TSharedPtr<SWidget> NewTestLoadingScreenWidget() {
        return TSharedPtr<SWidget>(nullptr);
    }
};

class IGameMoviePlayer {
public:
    virtual ~IGameMoviePlayer() = default;
    virtual void SetupLoadingScreen(const FLoadingScreenAttributes& InLoadingScreenAttributes) = 0;
    virtual bool PlayMovie() { return false; }
    virtual void StopMovie() {}
    virtual bool IsLoadingFinished() const { return true; }
    virtual bool IsMovieCurrentlyPlaying() const { return false; }
    virtual bool IsStartupMoviePlaying() const { return false; }
    virtual void WaitForMovieToFinish(bool bAllowEngineTick = false) { (void)bAllowEngineTick; }
    virtual const FLoadingScreenAttributes& GetLoadingScreenAttributes() const = 0;
};

class FDefaultGameMoviePlayer : public IGameMoviePlayer {
public:
    virtual void SetupLoadingScreen(const FLoadingScreenAttributes& InLoadingScreenAttributes) override {
        ActiveAttributes = InLoadingScreenAttributes;
    }
    virtual const FLoadingScreenAttributes& GetLoadingScreenAttributes() const override {
        return ActiveAttributes;
    }

private:
    FLoadingScreenAttributes ActiveAttributes;
};

inline IGameMoviePlayer* GetMoviePlayer() {
    static FDefaultGameMoviePlayer Instance;
    return &Instance;
}

inline bool IsMoviePlayerEnabled() {
    return true;
}
