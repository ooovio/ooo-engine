#pragma once

#include "Engine/World.h"

class AGameModeBase : public AActor {
    OOOVIO_DECLARE_CLASS(AGameModeBase, AActor, Engine)
public:
    UClass* HUDClass = nullptr;
    UClass* DefaultPawnClass = nullptr;
    UClass* GameStateClass = nullptr;
    UClass* PlayerStateClass = nullptr;
    UClass* PlayerControllerClass = nullptr;
    FString OptionsString;

    AGameModeBase() = default;
    explicit AGameModeBase(const FObjectInitializer&) {}

    virtual void InitGame(const FString& MapName, const FString& Options, FString& ErrorMessage) {
        (void)MapName; (void)ErrorMessage;
        OptionsString = Options;
    }
    virtual void StartPlay() { BeginPlay(); }
    virtual void HandleStartingNewPlayer(APlayerController* NewPlayer) {
        HandleStartingNewPlayer_Implementation(NewPlayer);
    }
    virtual void HandleStartingNewPlayer_Implementation(APlayerController* NewPlayer) {
        (void)NewPlayer;
    }
    virtual void RestartPlayer(AController* NewPlayer) { (void)NewPlayer; }
    virtual AActor* FindPlayerStart(AController* Player, const FString& IncomingName = TEXT("")) {
        (void)Player; (void)IncomingName;
        return nullptr;
    }
};

class AGameMode : public AGameModeBase {
    OOOVIO_DECLARE_CLASS(AGameMode, AGameModeBase, Engine)
public:
    FName MatchState = FName(TEXT("InProgress"));

    AGameMode() = default;
    explicit AGameMode(const FObjectInitializer& InInit) : AGameModeBase(InInit) {}

    virtual bool IsMatchInProgress() const { return true; }
    virtual void StartMatch() { MatchState = FName(TEXT("InProgress")); }
    virtual void EndMatch() { MatchState = FName(TEXT("WaitingPostMatch")); }
};
