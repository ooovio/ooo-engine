#pragma once

#include "CoreMinimal.h"
#include "Interfaces/OnlineIdentityInterface.h"
#include "ooovio/vio_online.h"

namespace EOnJoinSessionCompleteResult {
enum Type : uint8 {
    Success = 0,
    SessionIsFull = 1,
    SessionDoesNotExist = 2,
    CouldNotRetrieveAddress = 3,
    AlreadyInSession = 4,
    UnknownError = 5
};
} // namespace EOnJoinSessionCompleteResult

struct FOnlineSessionSettings {
    int32 NumPublicConnections = 8;
    int32 NumPrivateConnections = 0;
    bool bShouldAdvertise = true;
    bool bAllowJoinInProgress = true;
    bool bIsLANMatch = true;
    FString MapName;
    FString GameMode;
};

struct FOnlineSessionSearchResult {
    ooovio::FVioOnlineSession Session;
    int32 PingInMs = 5;

    bool IsValid() const { return Session.session_id.IsValid(); }
    FString GetSessionIdStr() const { return FString(Session.session_id.ToString()); }
};

struct FOnlineSessionSearch {
    int32 MaxSearchResults = 32;
    bool bIsLanQuery = false;
    FString RequiredMap;
    FString RequiredGameMode;
    TArray<FOnlineSessionSearchResult> SearchResults;
};

class IOnlineSession {
public:
    explicit IOnlineSession(ooovio::FVioOnlineSubsystem* InBackend = &ooovio::FVioOnlineSubsystem::Get())
        : Backend_(InBackend) {}

    ooovio::Uuid7 CreateSession(const ooovio::Uuid7& HostingPlayerId,
                                const FOnlineSessionSettings& NewSessionSettings,
                                const FString& HostAddress = TEXT("127.0.0.1:7777")) {
        if (!Backend_) return ooovio::Uuid7::Nil();
        ooovio::FVioSessionSettings s;
        s.max_public_connections = static_cast<uint32_t>(FMath::Max(0, NewSessionSettings.NumPublicConnections));
        s.max_private_connections = static_cast<uint32_t>(FMath::Max(0, NewSessionSettings.NumPrivateConnections));
        s.should_advertise = NewSessionSettings.bShouldAdvertise;
        s.allow_join_in_progress = NewSessionSettings.bAllowJoinInProgress;
        s.is_lan_match = NewSessionSettings.bIsLANMatch;
        s.map_name = NewSessionSettings.MapName.Std();
        s.game_mode = NewSessionSettings.GameMode.Std();
        return Backend_->CreateSession(HostingPlayerId, s, HostAddress.Std());
    }

    bool FindSessions(const TSharedPtr<FOnlineSessionSearch>& SearchSettings) {
        if (!Backend_ || !SearchSettings.IsValid()) return false;
        ooovio::FVioSessionSearchQuery q;
        q.max_results = static_cast<uint32_t>(FMath::Max(0, SearchSettings->MaxSearchResults));
        q.lan_only = SearchSettings->bIsLanQuery;
        q.required_map = SearchSettings->RequiredMap.Std();
        q.required_game_mode = SearchSettings->RequiredGameMode.Std();
        auto found = Backend_->FindSessions(q);
        SearchSettings->SearchResults.Empty();
        for (const auto& sess : found) {
            FOnlineSessionSearchResult r;
            r.Session = sess;
            r.PingInMs = static_cast<int32>(sess.ping_ms);
            SearchSettings->SearchResults.Add(std::move(r));
        }
        return true;
    }

    bool JoinSession(const ooovio::Uuid7& SessionId, const ooovio::Uuid7& PlayerId) {
        return Backend_ && Backend_->JoinSession(SessionId, PlayerId);
    }

    bool StartSession(const ooovio::Uuid7& SessionId) {
        return Backend_ && Backend_->StartSession(SessionId);
    }

    bool EndSession(const ooovio::Uuid7& SessionId) {
        return Backend_ && Backend_->EndSession(SessionId);
    }

    bool DestroySession(const ooovio::Uuid7& SessionId) {
        return Backend_ && Backend_->DestroySession(SessionId);
    }

    bool GetResolvedConnectString(const ooovio::Uuid7& SessionId, FString& ConnectInfo) const {
        if (!Backend_) return false;
        ooovio::FVioOnlineSession s;
        if (!Backend_->FindSession(SessionId, s)) return false;
        ConnectInfo = FString(s.host_address);
        return true;
    }

private:
    ooovio::FVioOnlineSubsystem* Backend_ = nullptr;
};

using IOnlineSessionPtr = TSharedPtr<IOnlineSession>;
