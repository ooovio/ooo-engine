#pragma once

#include "CoreMinimal.h"
#include "Interfaces/OnlineIdentityInterface.h"
#include "ooovio/vio_online.h"

struct FOnlineLeaderboardWrite {
    ooovio::Uuid7 BoardId = ooovio::Uuid7::Nil();
    int64 Score = 0;
    bool bKeepHighest = true;
};

struct FOnlineLeaderboardRead {
    ooovio::Uuid7 BoardId = ooovio::Uuid7::Nil();
    TArray<ooovio::FVioLeaderboardEntry> Rows;
};

class IOnlineLeaderboards {
public:
    explicit IOnlineLeaderboards(ooovio::FVioOnlineSubsystem* InBackend = &ooovio::FVioOnlineSubsystem::Get())
        : Backend_(InBackend) {}

    ooovio::Uuid7 CreateLeaderboard(const FString& Label = FString()) {
        return Backend_ ? Backend_->CreateLeaderboard(Label.Std()) : ooovio::Uuid7::Nil();
    }

    bool WriteLeaderboards(const ooovio::Uuid7& PlayerId, const FOnlineLeaderboardWrite& WriteObject) {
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
    ooovio::FVioOnlineSubsystem* Backend_ = nullptr;
};

using IOnlineLeaderboardsPtr = TSharedPtr<IOnlineLeaderboards>;
