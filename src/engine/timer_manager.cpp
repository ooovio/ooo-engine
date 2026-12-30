#include "TimerManager.h"

#include <vector>

void FTimerManager::SetTimer(FTimerHandle& OutHandle, std::function<void()> Callback,
                             float InRate, bool bInLoop, float InFirstDelay) {
    if (OutHandle.IsValid()) Timers.erase(OutHandle.TimerId);
    if (!Callback) {
        OutHandle.Invalidate();
        return;
    }
    ooovio::Uuid7 id = ooovio::Uuid7::New();
    OutHandle.TimerId = id;

    TimerEntry e;
    e.Id = id;
    e.Callback = std::move(Callback);
    e.Rate = InRate > 0.f ? InRate : 0.f;
    e.Remaining = (InFirstDelay >= 0.f) ? InFirstDelay : e.Rate;
    e.bLoop = bInLoop && e.Rate > 0.f;
    e.bPaused = false;
    e.bNextTickOnly = (e.Rate <= 0.f && InFirstDelay <= 0.f);
    Timers[id] = std::move(e);
}

FTimerHandle FTimerManager::SetTimerForNextTick(std::function<void()> Callback) {
    FTimerHandle h;
    SetTimer(h, std::move(Callback), 0.f, false, 0.f);
    return h;
}

void FTimerManager::ClearTimer(FTimerHandle& Handle) {
    if (Handle.IsValid()) {
        Timers.erase(Handle.TimerId);
        Handle.Invalidate();
    }
}

void FTimerManager::ClearAllTimers() { Timers.clear(); }

void FTimerManager::PauseTimer(const FTimerHandle& Handle) {
    auto it = Timers.find(Handle.TimerId);
    if (it != Timers.end()) it->second.bPaused = true;
}

void FTimerManager::UnPauseTimer(const FTimerHandle& Handle) {
    auto it = Timers.find(Handle.TimerId);
    if (it != Timers.end()) it->second.bPaused = false;
}

bool FTimerManager::IsTimerActive(const FTimerHandle& Handle) const {
    auto it = Timers.find(Handle.TimerId);
    return it != Timers.end() && !it->second.bPaused;
}

bool FTimerManager::IsTimerPaused(const FTimerHandle& Handle) const {
    auto it = Timers.find(Handle.TimerId);
    return it != Timers.end() && it->second.bPaused;
}

float FTimerManager::GetTimerRemaining(const FTimerHandle& Handle) const {
    auto it = Timers.find(Handle.TimerId);
    return it != Timers.end() ? it->second.Remaining : -1.f;
}

float FTimerManager::GetTimerElapsed(const FTimerHandle& Handle) const {
    auto it = Timers.find(Handle.TimerId);
    if (it == Timers.end()) return -1.f;
    return FMath::Max(0.f, it->second.Rate - it->second.Remaining);
}

void FTimerManager::Tick(float DeltaTime) {
    std::vector<ooovio::Uuid7> ids;
    ids.reserve(Timers.size());
    for (const auto& kv : Timers) ids.push_back(kv.first);

    for (const auto& id : ids) {
        auto it = Timers.find(id);
        if (it == Timers.end() || it->second.bPaused) continue;

        auto& t = it->second;
        if (t.bNextTickOnly) {
            auto cb = std::move(t.Callback);
            Timers.erase(it);
            if (cb) cb();
            continue;
        }

        t.Remaining -= DeltaTime;
        if (t.Remaining <= 0.f) {
            auto cb = t.Callback;
            if (t.bLoop) {
                while (t.Remaining <= 0.f) t.Remaining += t.Rate;
            } else {
                Timers.erase(it);
            }
            if (cb) cb();
        }
    }
}
