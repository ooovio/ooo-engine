#pragma once

#include "CoreMinimal.h"
#include "ooovio/vio_online.h"

#include <memory>

namespace ELoginStatus {
enum Type : uint8 {
    NotLoggedIn = 0,
    UsingLocalProfile = 1,
    LoggedIn = 2
};
} // namespace ELoginStatus

struct FUniqueNetId {
    ooovio::Uuid7 Id = ooovio::Uuid7::New();

    FUniqueNetId() = default;
    explicit FUniqueNetId(const ooovio::Uuid7& InId) : Id(InId) {}

    bool IsValid() const { return Id.IsValid(); }
    FString ToString() const { return FString(Id.ToString()); }
    bool operator==(const FUniqueNetId& Other) const { return Id == Other.Id; }
    bool operator!=(const FUniqueNetId& Other) const { return Id != Other.Id; }
};

using FUniqueNetIdPtr = TSharedPtr<const FUniqueNetId>;
using FUniqueNetIdRef = TSharedPtr<const FUniqueNetId>;

struct FOnlineAccountCredentials {
    FString Type;
    FString Id;
    FString Token;
};

class IOnlineIdentity {
public:
    explicit IOnlineIdentity(ooovio::FVioOnlineSubsystem* InBackend = &ooovio::FVioOnlineSubsystem::Get())
        : Backend_(InBackend) {}

    bool Login(int32 LocalUserNum, const FOnlineAccountCredentials& AccountCredentials) {
        if (!Backend_) return false;
        ooovio::Uuid7 uid = Backend_->Login(AccountCredentials.Id.Std(), AccountCredentials.Token.Std());
        if (!uid.IsValid()) return false;
        LocalUsers_[LocalUserNum] = uid;
        return true;
    }

    bool Logout(int32 LocalUserNum) {
        if (!Backend_) return false;
        auto it = LocalUsers_.find(LocalUserNum);
        if (it == LocalUsers_.end()) return false;
        return Backend_->Logout(it->second);
    }

    ELoginStatus::Type GetLoginStatus(int32 LocalUserNum) const {
        if (!Backend_) return ELoginStatus::NotLoggedIn;
        auto it = LocalUsers_.find(LocalUserNum);
        if (it == LocalUsers_.end()) return ELoginStatus::NotLoggedIn;
        return Backend_->IsLoggedIn(it->second) ? ELoginStatus::LoggedIn : ELoginStatus::NotLoggedIn;
    }

    FUniqueNetIdPtr GetUniquePlayerId(int32 LocalUserNum) const {
        auto it = LocalUsers_.find(LocalUserNum);
        if (it == LocalUsers_.end()) return nullptr;
        return MakeShared<const FUniqueNetId>(it->second);
    }

    FString GetPlayerNickname(int32 LocalUserNum) const {
        if (!Backend_) return FString();
        auto it = LocalUsers_.find(LocalUserNum);
        if (it == LocalUsers_.end()) return FString();
        ooovio::FVioOnlineUser user;
        if (!Backend_->FindUser(it->second, user)) return FString();
        return FString(user.display_name);
    }

private:
    ooovio::FVioOnlineSubsystem* Backend_ = nullptr;
    std::unordered_map<int32, ooovio::Uuid7> LocalUsers_;
};

using IOnlineIdentityPtr = TSharedPtr<IOnlineIdentity>;
