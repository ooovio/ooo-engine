#pragma once

#include "CoreMinimal.h"
#include "Interfaces/OnlineIdentityInterface.h"
#include "ooo/vio_online.h"

struct FOnlineLeaderboardWrite {
    ooo::Uuid7 BoardId = ooo::Uuid7::Nil();
    int64 Score = 0;
    bool bKeepHighest = true;
};

struct FOnlineLeaderboardRead {
    ooo::Uuid7 BoardId = ooo::Uuid7::Nil();
    TArray<ooo::FVioLeaderboardEntry> Rows;
};

class IOnlineLeaderboards {
public:
    explicit IOnlineLeaderboards(ooo::FVioOnlineSubsystem* InBackend = &ooo::FVioOnlineSubsystem::Get())
        : Backend_(InBackend) {}

    ooo::Uuid7 CreateLeaderboard(const FString& Label = FString()) {
        return Backend_ ? Backend_->CreateLeaderboard(Label.Std()) : ooo::Uuid7::Nil();
    }

    bool WriteLeaderboards(const ooo::Uuid7& PlayerId, const FOnlineLeaderboardWrite& WriteObject) {
        return Backend_ && Backend_->WriteLeaderboardScore(
            WriteObject.BoardId, PlayerId, WriteObject.Score, WriteObject.bKeepHighest);
    }

    bool ReadLeaderboards(const TSharedPtr<FOnlineLeaderboardRead>& ReadObject, int32 MaxEntries = 100) {
        if (!Backend_ || !ReadObject.IsValid()) return false;
        auto entries = Backend_->ReadLeaderboard(
            ReadObject->BoardId, static_cast<size_t>(FMath::Max(0, MaxEntries)));
        ReadObject->Rows.Empty();
        for (auto& e : entries) {
            ReadObject->Rows.Add(std::move(e));
        }
        return true;
    }

private:
    ooo::FVioOnlineSubsystem* Backend_ = nullptr;
};

using IOnlineLeaderboardsPtr = TSharedPtr<IOnlineLeaderboards>;
