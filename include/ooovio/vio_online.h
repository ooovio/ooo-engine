#pragma once

#include "ooovio/uuid7.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooovio {

struct FVioOnlineUser {
    Uuid7 user_id = Uuid7::New();
    std::string display_name;
    std::string auth_token;
    bool logged_in = false;
};

struct FVioSessionSettings {
    uint32_t max_public_connections = 8;
    uint32_t max_private_connections = 0;
    bool is_lan_match = true;
    bool allow_join_in_progress = true;
    bool should_advertise = true;
    std::string map_name;
    std::string game_mode;
    std::unordered_map<std::string, std::string> custom_properties;
};

struct FVioOnlineSession {
    Uuid7 session_id = Uuid7::New();
    Uuid7 owner_user_id = Uuid7::Nil();
    std::string host_address = "127.0.0.1:7777";
    FVioSessionSettings settings;
    std::vector<Uuid7> registered_players;
    uint32_t ping_ms = 5;
    bool started = false;
};

struct FVioSessionSearchQuery {
    uint32_t max_results = 32;
    bool lan_only = false;
    std::string required_map;
    std::string required_game_mode;
};

struct FVioLeaderboardEntry {
    Uuid7 entry_id = Uuid7::New();
    Uuid7 board_id = Uuid7::Nil();
    Uuid7 user_id = Uuid7::Nil();
    int64_t score = 0;
    uint32_t rank = 0;
    uint64_t updated_ms = 0;
};

struct FVioAchievementRecord {
    Uuid7 achievement_id = Uuid7::Nil();
    Uuid7 user_id = Uuid7::Nil();
    float progress = 0.0f; // 0..100
    bool unlocked = false;
};

class FVioOnlineSubsystem {
public:
    Uuid7 subsystem_id = Uuid7::New();

    static FVioOnlineSubsystem& Get();

    // Identity
    Uuid7 Login(const std::string& display_name,
                const std::string& auth_token = "",
                const Uuid7& explicit_user_id = Uuid7::Nil());
    bool Logout(const Uuid7& user_id);
    bool FindUser(const Uuid7& user_id, FVioOnlineUser& out_user) const;
    bool IsLoggedIn(const Uuid7& user_id) const;

    // Sessions (UUIDv7-keyed)
    Uuid7 CreateSession(const Uuid7& owner_user_id,
                        const FVioSessionSettings& settings,
                        const std::string& host_address = "127.0.0.1:7777");
    std::vector<FVioOnlineSession> FindSessions(const FVioSessionSearchQuery& query = {}) const;
    bool JoinSession(const Uuid7& session_id, const Uuid7& user_id);
    bool LeaveSession(const Uuid7& session_id, const Uuid7& user_id);
    bool StartSession(const Uuid7& session_id);
    bool EndSession(const Uuid7& session_id);
    bool DestroySession(const Uuid7& session_id);
    bool FindSession(const Uuid7& session_id, FVioOnlineSession& out_session) const;
    size_t GetSessionCount() const;

    // Leaderboards (UUIDv7-keyed)
    Uuid7 CreateLeaderboard(const std::string& debug_label = "");
    bool WriteLeaderboardScore(const Uuid7& board_id,
                               const Uuid7& user_id,
                               int64_t score,
                               bool keep_highest = true);
    std::vector<FVioLeaderboardEntry> ReadLeaderboard(const Uuid7& board_id,
                                                      size_t max_entries = 100) const;

    // Achievements (UUIDv7-keyed)
    bool UnlockAchievement(const Uuid7& user_id,
                           const Uuid7& achievement_id,
                           float progress = 100.0f);
    bool IsAchievementUnlocked(const Uuid7& user_id, const Uuid7& achievement_id) const;
    float GetAchievementProgress(const Uuid7& user_id, const Uuid7& achievement_id) const;

    void Reset();

private:
    struct LeaderboardTable {
        Uuid7 board_id;
        std::string debug_label;
        std::unordered_map<Uuid7, FVioLeaderboardEntry> entries_by_user;
    };

    mutable std::mutex mutex_;
    std::unordered_map<Uuid7, FVioOnlineUser> users_;
    std::unordered_map<Uuid7, FVioOnlineSession> sessions_;
    std::unordered_map<Uuid7, LeaderboardTable> leaderboards_;
    std::unordered_map<Uuid7, std::unordered_map<Uuid7, FVioAchievementRecord>> achievements_;
};

} // namespace ooovio
