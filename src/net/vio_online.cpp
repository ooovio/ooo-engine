#include "ooovio/vio_online.h"

#include <algorithm>
#include <chrono>

namespace ooovio {

namespace {

uint64_t NowEpochMs() {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

} // namespace

FVioOnlineSubsystem& FVioOnlineSubsystem::Get() {
    static FVioOnlineSubsystem instance;
    return instance;
}

Uuid7 FVioOnlineSubsystem::Login(const std::string& display_name,
                                 const std::string& auth_token,
                                 const Uuid7& explicit_user_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    const Uuid7 uid = explicit_user_id.IsValid() ? explicit_user_id : Uuid7::New();
    FVioOnlineUser& user = users_[uid];
    user.user_id = uid;
    user.display_name = display_name;
    user.auth_token = auth_token;
    user.logged_in = true;
    return uid;
}

bool FVioOnlineSubsystem::Logout(const Uuid7& user_id) {
    if (!user_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = users_.find(user_id);
    if (it == users_.end() || !it->second.logged_in) return false;
    it->second.logged_in = false;
    return true;
}

bool FVioOnlineSubsystem::FindUser(const Uuid7& user_id, FVioOnlineUser& out_user) const {
    if (!user_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = users_.find(user_id);
    if (it == users_.end()) return false;
    out_user = it->second;
    return true;
}

bool FVioOnlineSubsystem::IsLoggedIn(const Uuid7& user_id) const {
    if (!user_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = users_.find(user_id);
    return it != users_.end() && it->second.logged_in;
}

Uuid7 FVioOnlineSubsystem::CreateSession(const Uuid7& owner_user_id,
                                         const FVioSessionSettings& settings,
                                         const std::string& host_address) {
    if (!owner_user_id.IsValid()) return Uuid7::Nil();
    std::lock_guard<std::mutex> lk(mutex_);
    FVioOnlineSession session;
    session.session_id = Uuid7::New();
    session.owner_user_id = owner_user_id;
    session.host_address = host_address.empty() ? "127.0.0.1:7777" : host_address;
    session.settings = settings;
    session.registered_players.push_back(owner_user_id);
    const Uuid7 sid = session.session_id;
    sessions_.emplace(sid, std::move(session));
    return sid;
}

std::vector<FVioOnlineSession> FVioOnlineSubsystem::FindSessions(const FVioSessionSearchQuery& query) const {
    std::lock_guard<std::mutex> lk(mutex_);
    std::vector<FVioOnlineSession> out;
    out.reserve(sessions_.size());
    for (const auto& kv : sessions_) {
        const FVioOnlineSession& s = kv.second;
        if (!s.settings.should_advertise) continue;
        if (query.lan_only && !s.settings.is_lan_match) continue;
        if (!query.required_map.empty() && s.settings.map_name != query.required_map) continue;
        if (!query.required_game_mode.empty() && s.settings.game_mode != query.required_game_mode) continue;
        out.push_back(s);
        if (query.max_results > 0 && out.size() >= query.max_results) break;
    }
    std::sort(out.begin(), out.end(), [](const FVioOnlineSession& a, const FVioOnlineSession& b) {
        return a.session_id < b.session_id;
    });
    return out;
}

bool FVioOnlineSubsystem::JoinSession(const Uuid7& session_id, const Uuid7& user_id) {
    if (!session_id.IsValid() || !user_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) return false;
    FVioOnlineSession& s = it->second;
    if (s.started && !s.settings.allow_join_in_progress) return false;
    if (std::find(s.registered_players.begin(), s.registered_players.end(), user_id) != s.registered_players.end()) {
        return true;
    }
    const uint32_t capacity = s.settings.max_public_connections + s.settings.max_private_connections;
    if (capacity > 0 && s.registered_players.size() >= capacity) return false;
    s.registered_players.push_back(user_id);
    return true;
}

bool FVioOnlineSubsystem::LeaveSession(const Uuid7& session_id, const Uuid7& user_id) {
    if (!session_id.IsValid() || !user_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) return false;
    auto& players = it->second.registered_players;
    auto pit = std::find(players.begin(), players.end(), user_id);
    if (pit == players.end()) return false;
    players.erase(pit);
    return true;
}

bool FVioOnlineSubsystem::StartSession(const Uuid7& session_id) {
    if (!session_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) return false;
    it->second.started = true;
    return true;
}

bool FVioOnlineSubsystem::EndSession(const Uuid7& session_id) {
    if (!session_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) return false;
    it->second.started = false;
    return true;
}

bool FVioOnlineSubsystem::DestroySession(const Uuid7& session_id) {
    if (!session_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    return sessions_.erase(session_id) > 0;
}

bool FVioOnlineSubsystem::FindSession(const Uuid7& session_id, FVioOnlineSession& out_session) const {
    if (!session_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) return false;
    out_session = it->second;
    return true;
}

size_t FVioOnlineSubsystem::GetSessionCount() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return sessions_.size();
}

Uuid7 FVioOnlineSubsystem::CreateLeaderboard(const std::string& debug_label) {
    std::lock_guard<std::mutex> lk(mutex_);
    LeaderboardTable tbl;
    tbl.board_id = Uuid7::New();
    tbl.debug_label = debug_label;
    const Uuid7 bid = tbl.board_id;
    leaderboards_.emplace(bid, std::move(tbl));
    return bid;
}

bool FVioOnlineSubsystem::WriteLeaderboardScore(const Uuid7& board_id,
                                                const Uuid7& user_id,
                                                int64_t score,
                                                bool keep_highest) {
    if (!board_id.IsValid() || !user_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    LeaderboardTable& tbl = leaderboards_[board_id];
    if (!tbl.board_id.IsValid()) tbl.board_id = board_id;

    auto it = tbl.entries_by_user.find(user_id);
    if (it != tbl.entries_by_user.end()) {
        if (!keep_highest || score > it->second.score) {
            it->second.score = score;
            it->second.updated_ms = NowEpochMs();
        }
        return true;
    }

    FVioLeaderboardEntry entry;
    entry.entry_id = Uuid7::New();
    entry.board_id = board_id;
    entry.user_id = user_id;
    entry.score = score;
    entry.updated_ms = NowEpochMs();
    tbl.entries_by_user.emplace(user_id, std::move(entry));
    return true;
}

std::vector<FVioLeaderboardEntry> FVioOnlineSubsystem::ReadLeaderboard(const Uuid7& board_id,
                                                                       size_t max_entries) const {
    std::vector<FVioLeaderboardEntry> out;
    if (!board_id.IsValid()) return out;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = leaderboards_.find(board_id);
    if (it == leaderboards_.end()) return out;

    out.reserve(it->second.entries_by_user.size());
    for (const auto& kv : it->second.entries_by_user) {
        out.push_back(kv.second);
    }
    std::sort(out.begin(), out.end(), [](const FVioLeaderboardEntry& a, const FVioLeaderboardEntry& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.entry_id < b.entry_id;
    });
    if (max_entries > 0 && out.size() > max_entries) {
        out.resize(max_entries);
    }
    for (size_t i = 0; i < out.size(); ++i) {
        out[i].rank = static_cast<uint32_t>(i + 1);
    }
    return out;
}

bool FVioOnlineSubsystem::UnlockAchievement(const Uuid7& user_id,
                                            const Uuid7& achievement_id,
                                            float progress) {
    if (!user_id.IsValid() || !achievement_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    float clamped = progress < 0.0f ? 0.0f : (progress > 100.0f ? 100.0f : progress);
    FVioAchievementRecord& rec = achievements_[user_id][achievement_id];
    rec.user_id = user_id;
    rec.achievement_id = achievement_id;
    if (clamped > rec.progress) rec.progress = clamped;
    if (rec.progress >= 100.0f) rec.unlocked = true;
    return true;
}

bool FVioOnlineSubsystem::IsAchievementUnlocked(const Uuid7& user_id,
                                                const Uuid7& achievement_id) const {
    if (!user_id.IsValid() || !achievement_id.IsValid()) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto uit = achievements_.find(user_id);
    if (uit == achievements_.end()) return false;
    auto ait = uit->second.find(achievement_id);
    return ait != uit->second.end() && ait->second.unlocked;
}

float FVioOnlineSubsystem::GetAchievementProgress(const Uuid7& user_id,
                                                  const Uuid7& achievement_id) const {
    if (!user_id.IsValid() || !achievement_id.IsValid()) return 0.0f;
    std::lock_guard<std::mutex> lk(mutex_);
    auto uit = achievements_.find(user_id);
    if (uit == achievements_.end()) return 0.0f;
    auto ait = uit->second.find(achievement_id);
    return ait != uit->second.end() ? ait->second.progress : 0.0f;
}

void FVioOnlineSubsystem::Reset() {
    std::lock_guard<std::mutex> lk(mutex_);
    users_.clear();
    sessions_.clear();
    leaderboards_.clear();
    achievements_.clear();
}

} // namespace ooovio
