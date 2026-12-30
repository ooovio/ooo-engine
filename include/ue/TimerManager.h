#pragma once

#include "CoreMinimal.h"
#include "Delegates/Delegate.h"

#include <functional>
#include <unordered_map>

DECLARE_DELEGATE(FTimerDelegate);

struct FTimerHandle {
    ooovio::Uuid7 TimerId;

    bool IsValid() const { return TimerId.IsValid(); }
    void Invalidate() { TimerId = ooovio::Uuid7::Nil(); }
    bool operator==(const FTimerHandle& O) const { return TimerId == O.TimerId; }
    bool operator!=(const FTimerHandle& O) const { return TimerId != O.TimerId; }
};

class FTimerManager {
public:
    void SetTimer(FTimerHandle& OutHandle, std::function<void()> Callback,
                  float InRate, bool bInLoop = false, float InFirstDelay = -1.f);

    void SetTimer(FTimerHandle& OutHandle, const FTimerDelegate& InDelegate,
                  float InRate, bool bInLoop = false, float InFirstDelay = -1.f) {
        SetTimer(OutHandle, [Del = InDelegate]() { Del.ExecuteIfBound(); }, InRate, bInLoop, InFirstDelay);
    }

    template <typename ObjType>
    void SetTimer(FTimerHandle& OutHandle, ObjType* Obj, void (ObjType::*Method)(),
                  float InRate, bool bInLoop = false, float InFirstDelay = -1.f) {
        ooovio::Uuid7 oid = Obj ? Obj->GetObjectId() : ooovio::Uuid7::Nil();
        SetTimer(OutHandle, [Obj, Method, oid]() {
            if (oid.IsValid() && !IsValid(ooovio::ObjectRegistry::Get().FindObjectById(oid))) return;
            (Obj->*Method)();
        }, InRate, bInLoop, InFirstDelay);
    }

    FTimerHandle SetTimerForNextTick(std::function<void()> Callback);
    FTimerHandle SetTimerForNextTick(const FTimerDelegate& InDelegate) {
        return SetTimerForNextTick([Del = InDelegate]() { Del.ExecuteIfBound(); });
    }
    template <typename ObjType>
    FTimerHandle SetTimerForNextTick(ObjType* Obj, void (ObjType::*Method)()) {
        ooovio::Uuid7 oid = Obj ? Obj->GetObjectId() : ooovio::Uuid7::Nil();
        return SetTimerForNextTick([Obj, Method, oid]() {
            if (oid.IsValid() && !IsValid(ooovio::ObjectRegistry::Get().FindObjectById(oid))) return;
            (Obj->*Method)();
        });
    }

    void ClearTimer(FTimerHandle& Handle);
    void ClearAllTimers();
    void ClearAllTimersForObject(const void* Object) { (void)Object; }
    void PauseTimer(const FTimerHandle& Handle);
    void UnPauseTimer(const FTimerHandle& Handle);
    bool IsTimerActive(const FTimerHandle& Handle) const;
    bool IsTimerPaused(const FTimerHandle& Handle) const;
    float GetTimerRemaining(const FTimerHandle& Handle) const;
    float GetTimerElapsed(const FTimerHandle& Handle) const;

    void Tick(float DeltaTime);

private:
    struct TimerEntry {
        ooovio::Uuid7 Id;
        std::function<void()> Callback;
        float Rate = 0.f;
        float Remaining = 0.f;
        bool bLoop = false;
        bool bPaused = false;
        bool bNextTickOnly = false;
    };

    std::unordered_map<ooovio::Uuid7, TimerEntry> Timers;
};
