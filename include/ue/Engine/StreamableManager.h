#pragma once

#include "CoreMinimal.h"
#include "Delegates/Delegate.h"
#include "Engine/DataTable.h"

#include <atomic>
#include <functional>
#include <memory>
#include <tuple>
#include <utility>

// FStreamableDelegate is defined in Delegates/Delegate.h (with variadic CreateUObject/CreateRaw/CreateLambda/CreateStatic)
#ifndef OOOVIO_FSTREAMABLEHANDLE_SECTION
#define OOOVIO_FSTREAMABLEHANDLE_SECTION 1
#endif

struct FStreamableHandle {
    ooovio::Uuid7 HandleId;
    TArray<UObject*> LoadedAssets;
    FStreamableDelegate CompleteDelegate;
    std::atomic<bool> bCompleted{false};
    bool bCanceled = false;
    bool bReleased = false;

    FStreamableHandle() : HandleId(ooovio::Uuid7::New()) {}

    bool HasLoadCompleted() const { return bCompleted.load(); }
    bool IsLoadingInProgress() const { return !bCompleted.load() && !bCanceled && !bReleased; }
    bool IsActive() const { return !bCanceled && !bReleased; }
    bool WasCanceled() const { return bCanceled; }

    UObject* GetLoadedAsset() const {
        return LoadedAssets.Num() > 0 ? LoadedAssets[0] : nullptr;
    }

    void GetLoadedAssets(TArray<UObject*>& OutAssets) const {
        OutAssets.Empty();
        for (UObject* Obj : LoadedAssets) {
            if (Obj) OutAssets.Add(Obj);
        }
    }

    void WaitUntilComplete(float TimeoutSeconds = 0.0f) {
        (void)TimeoutSeconds;
        bCompleted.store(true);
    }

    void BindCompleteDelegate(FStreamableDelegate NewDelegate) {
        CompleteDelegate = std::move(NewDelegate);
        if (HasLoadCompleted() && !bCanceled) {
            CompleteDelegate.ExecuteIfBound();
        }
    }

    void ReleaseHandle() {
        if (bReleased) return;
        bReleased = true;
        LoadedAssets.Empty();
    }

    void CancelHandle() {
        bCanceled = true;
        CompleteDelegate.Unbind();
        ReleaseHandle();
    }
};

class FStreamableManager {
public:
    UObject* LoadSynchronous(const FSoftObjectPath& Target, bool bManageActiveHandle = false) {
        (void)bManageActiveHandle;
        if (Target.PathString.IsEmpty()) return nullptr;
        return LoadObject<UObject>(nullptr, *Target.PathString);
    }

    UObject* LoadSynchronous(const FString& TargetPath, bool bManageActiveHandle = false) {
        (void)bManageActiveHandle;
        if (TargetPath.IsEmpty()) return nullptr;
        return LoadObject<UObject>(nullptr, *TargetPath);
    }

    template <typename T>
    T* LoadSynchronous(const TSoftObjectPtr<T>& Target, bool bManageActiveHandle = false) {
        (void)bManageActiveHandle;
        TSoftObjectPtr<T> Copy = Target;
        return Copy.LoadSynchronous();
    }

    TSharedPtr<FStreamableHandle> RequestSyncLoad(const TArray<FSoftObjectPath>& TargetsToStream, bool bManageActiveHandle = false) {
        (void)bManageActiveHandle;
        auto Handle = MakeShared<FStreamableHandle>();
        for (const FSoftObjectPath& Path : TargetsToStream) {
            if (UObject* Obj = LoadSynchronous(Path, false)) {
                Handle->LoadedAssets.Add(Obj);
            }
        }
        Handle->bCompleted.store(true);
        return Handle;
    }

    TSharedPtr<FStreamableHandle> RequestSyncLoad(const FSoftObjectPath& TargetToStream, bool bManageActiveHandle = false) {
        TArray<FSoftObjectPath> Targets;
        Targets.Add(TargetToStream);
        return RequestSyncLoad(Targets, bManageActiveHandle);
    }

    TSharedPtr<FStreamableHandle> RequestAsyncLoad(const TArray<FSoftObjectPath>& TargetsToStream,
                                                   FStreamableDelegate DelegateToCall = FStreamableDelegate(),
                                                   int32 Priority = 0,
                                                   bool bManageActiveHandle = false) {
        (void)Priority;
        auto Handle = RequestSyncLoad(TargetsToStream, bManageActiveHandle);
        Handle->CompleteDelegate = std::move(DelegateToCall);
        Handle->CompleteDelegate.ExecuteIfBound();
        return Handle;
    }

    TSharedPtr<FStreamableHandle> RequestAsyncLoad(const FSoftObjectPath& TargetToStream,
                                                   FStreamableDelegate DelegateToCall = FStreamableDelegate(),
                                                   int32 Priority = 0,
                                                   bool bManageActiveHandle = false) {
        TArray<FSoftObjectPath> Targets;
        Targets.Add(TargetToStream);
        return RequestAsyncLoad(Targets, std::move(DelegateToCall), Priority, bManageActiveHandle);
    }
};
