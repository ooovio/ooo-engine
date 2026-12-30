#pragma once

#include "CoreMinimal.h"
#include <unordered_map>

class FSubsystemCollection;
using FSubsystemCollectionBase = FSubsystemCollection;

class USubsystem : public UObject {
    OOOVIO_DECLARE_CLASS(USubsystem, UObject, Engine)
public:
    virtual bool ShouldCreateSubsystem(UObject* Outer) const { (void)Outer; return true; }
    virtual void Initialize() {}
    virtual void Initialize(FSubsystemCollectionBase& Collection) { (void)Collection; Initialize(); }
    virtual void Deinitialize() {}
};

class UEngineSubsystem : public USubsystem {
    OOOVIO_DECLARE_CLASS(UEngineSubsystem, USubsystem, Engine)
};

class UGameInstanceSubsystem : public USubsystem {
    OOOVIO_DECLARE_CLASS(UGameInstanceSubsystem, USubsystem, Engine)
public:
    UGameInstance* GetGameInstance() const;
};

class UWorldSubsystem : public USubsystem {
    OOOVIO_DECLARE_CLASS(UWorldSubsystem, USubsystem, Engine)
public:
    class UWorld* WorldPrivate = nullptr;
    class UWorld* GetWorld() const { return WorldPrivate; }
    virtual class UWorld* GetWorldInternal() const override { return WorldPrivate; }
    virtual void OnWorldBeginPlay(UWorld& InWorld) { (void)InWorld; }
};

class FSubsystemCollection {
public:
    ~FSubsystemCollection() { DeinitializeAll(); }

    template <typename T>
    T* InitializeDependency() { return nullptr; }

    template <typename T>
    T* GetOrCreateSubsystem(UObject* Outer) {
        UClass* cls = T::StaticClass();
        auto it = Subsystems.find(cls->ClassId);
        if (it != Subsystems.end()) return Cast<T>(it->second);
        T* sub = NewObject<T>(Outer);
        sub->AddToRoot();
        Subsystems[cls->ClassId] = sub;
        static_cast<USubsystem*>(sub)->Initialize(*this);
        return sub;
    }

    template <typename T>
    T* GetSubsystem() const {
        UClass* cls = T::StaticClass();
        auto it = Subsystems.find(cls->ClassId);
        return it != Subsystems.end() ? Cast<T>(it->second) : nullptr;
    }

    void RegisterSubsystem(const ooovio::Uuid7& ClassId, USubsystem* Sub) {
        Subsystems[ClassId] = Sub;
    }

    template <typename Fn>
    void ForEachSubsystem(Fn&& fn) const {
        std::vector<USubsystem*> snap;
        snap.reserve(Subsystems.size());
        for (const auto& kv : Subsystems) {
            if (kv.second) snap.push_back(kv.second);
        }
        for (USubsystem* s : snap) {
            fn(s);
        }
    }

    void DeinitializeAll() {
        for (auto& kv : Subsystems) {
            if (kv.second) {
                kv.second->Deinitialize();
                kv.second->RemoveFromRoot();
            }
        }
        Subsystems.clear();
    }

private:
    std::unordered_map<ooovio::Uuid7, USubsystem*> Subsystems;
};
