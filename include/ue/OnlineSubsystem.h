#pragma once

#include "CoreMinimal.h"
#include "Interfaces/OnlineIdentityInterface.h"
#include "Interfaces/OnlineSessionInterface.h"
#include "Interfaces/OnlineLeaderboardsInterface.h"
#include "ooovio/vio_online.h"

class IOnlineSubsystem {
public:
    explicit IOnlineSubsystem(ooovio::FVioOnlineSubsystem* InBackend = &ooovio::FVioOnlineSubsystem::Get())
        : Backend_(InBackend)
        , Identity_(MakeShared<IOnlineIdentity>(InBackend))
        , Session_(MakeShared<IOnlineSession>(InBackend))
        , Leaderboards_(MakeShared<IOnlineLeaderboards>(InBackend)) {}

    static IOnlineSubsystem* Get(FName SubsystemName = NAME_None) {
        (void)SubsystemName;
        static IOnlineSubsystem DefaultInstance(&ooovio::FVioOnlineSubsystem::Get());
        return &DefaultInstance;
    }

    ooovio::Uuid7 GetSubsystemId() const {
        return Backend_ ? Backend_->subsystem_id : ooovio::Uuid7::Nil();
    }

    IOnlineIdentityPtr GetIdentityInterface() const { return Identity_; }
    IOnlineSessionPtr GetSessionInterface() const { return Session_; }
    IOnlineLeaderboardsPtr GetLeaderboardsInterface() const { return Leaderboards_; }

    bool UnlockAchievement(const ooovio::Uuid7& PlayerId, const ooovio::Uuid7& AchievementId, float Progress = 100.0f) {
        return Backend_ && Backend_->UnlockAchievement(PlayerId, AchievementId, Progress);
    }

private:
    ooovio::FVioOnlineSubsystem* Backend_ = nullptr;
    IOnlineIdentityPtr Identity_;
    IOnlineSessionPtr Session_;
    IOnlineLeaderboardsPtr Leaderboards_;
};
