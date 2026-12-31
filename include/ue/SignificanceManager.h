#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <type_traits>
#include <unordered_map>

class USignificanceManager : public UObject {
    OOOVIO_DECLARE_CLASS(USignificanceManager, UObject, SignificanceManager)
public:
    enum class EPostSignificanceType : uint8 {
        None = 0,
        Concurrent = 1,
        Sequential = 2
    };

    struct FManagedObjectInfo;

    using FManagedObjectSignificanceFunction = std::function<float(FManagedObjectInfo*, const FTransform&)>;
    using FManagedObjectPostSignificanceFunction = std::function<void(FManagedObjectInfo*, float, float, bool)>;

    struct FManagedObjectInfo {
        UObject* Object = nullptr;
        FName Tag = NAME_None;
        float Significance = 1.0f;
        EPostSignificanceType Type = EPostSignificanceType::None;
        FManagedObjectSignificanceFunction SignificanceFunction;
        FManagedObjectPostSignificanceFunction PostSignificanceFunction;

        FManagedObjectInfo() = default;
        FManagedObjectInfo(UObject* InObject,
                           FName InTag,
                           FManagedObjectSignificanceFunction InSigFn,
                           EPostSignificanceType InType = EPostSignificanceType::None,
                           FManagedObjectPostSignificanceFunction InPostFn = nullptr)
            : Object(InObject),
              Tag(InTag),
              Significance(1.0f),
              Type(InType),
              SignificanceFunction(std::move(InSigFn)),
              PostSignificanceFunction(std::move(InPostFn)) {}

        virtual ~FManagedObjectInfo() = default;

        UObject* GetObject() const { return Object; }
        FName GetTag() const { return Tag; }
        float GetSignificance() const { return Significance; }
        EPostSignificanceType GetType() const { return Type; }
    };

    static USignificanceManager* Get(const UWorld* World) {
        if (!World) return nullptr;
        auto& Map = GetWorldManagers();
        const ooovio::Uuid7 WorldId = World->GetObjectId();
        auto It = Map.find(WorldId);
        if (It != Map.end() && IsValid(It->second)) {
            return It->second;
        }
        USignificanceManager* Manager = NewObject<USignificanceManager>(const_cast<UWorld*>(World));
        Manager->AddToRoot();
        Map[WorldId] = Manager;
        return Manager;
    }

    template <typename T>
    static T* Get(const UWorld* World) {
        return Cast<T>(Get(World));
    }

    virtual void RegisterObject(UObject* Object,
                                FName Tag,
                                FManagedObjectSignificanceFunction SignificanceFunction,
                                EPostSignificanceType InPostSignificanceType = EPostSignificanceType::None,
                                FManagedObjectPostSignificanceFunction InPostSignificanceFunction = nullptr) {
        if (!Object) return;
        const ooovio::Uuid7 ObjId = Object->GetObjectId();
        if (ObjId.IsValid() && ManagedObjectsById_.find(ObjId) != ManagedObjectsById_.end()) {
            UnregisterObject(Object);
        }

        auto Info = std::make_shared<FManagedObjectInfo>(
            Object, Tag, std::move(SignificanceFunction), InPostSignificanceType, std::move(InPostSignificanceFunction));
        FManagedObjectInfo* RawPtr = Info.get();
        ManagedObjectsById_[ObjId] = std::move(Info);
        ManagedObjectsByTag_[Tag].Add(RawPtr);
    }

    virtual void UnregisterObject(UObject* Object) {
        if (!Object) return;
        const ooovio::Uuid7 ObjId = Object->GetObjectId();
        auto It = ManagedObjectsById_.find(ObjId);
        if (It == ManagedObjectsById_.end()) return;

        FManagedObjectInfo* RawPtr = It->second.get();
        if (RawPtr->Type != EPostSignificanceType::None && RawPtr->PostSignificanceFunction) {
            RawPtr->PostSignificanceFunction(RawPtr, RawPtr->Significance, 0.0f, true);
        }

        auto TagIt = ManagedObjectsByTag_.find(RawPtr->Tag);
        if (TagIt != ManagedObjectsByTag_.end()) {
            auto& Arr = TagIt->second;
            int32 Idx = Arr.Find(RawPtr);
            if (Idx != INDEX_NONE) Arr.RemoveAt(Idx);
        }
        ManagedObjectsById_.erase(It);
    }

    void UnregisterAll(FName Tag) {
        auto TagIt = ManagedObjectsByTag_.find(Tag);
        if (TagIt == ManagedObjectsByTag_.end()) return;
        TArray<FManagedObjectInfo*> Copy = TagIt->second;
        for (FManagedObjectInfo* Info : Copy) {
            if (Info && Info->Object) UnregisterObject(Info->Object);
        }
        ManagedObjectsByTag_.erase(Tag);
    }

    virtual void Update(TArrayView<const FTransform> InViewpoints) {
        for (auto& Kv : ManagedObjectsByTag_) {
            TArray<FManagedObjectInfo*>& List = Kv.second;
            for (FManagedObjectInfo* Info : List) {
                if (!Info || !IsValid(Info->Object) || !Info->SignificanceFunction) continue;

                const float OldSig = Info->Significance;
                float BestSig = -std::numeric_limits<float>::max();
                if (InViewpoints.IsEmpty()) {
                    BestSig = Info->SignificanceFunction(Info, FTransform::Identity);
                } else {
                    for (int32 i = 0; i < InViewpoints.Num(); ++i) {
                        const float Sig = Info->SignificanceFunction(Info, InViewpoints[i]);
                        if (Sig > BestSig) BestSig = Sig;
                    }
                }
                Info->Significance = BestSig;

                if (Info->Type == EPostSignificanceType::Concurrent && Info->PostSignificanceFunction) {
                    Info->PostSignificanceFunction(Info, OldSig, BestSig, false);
                }
            }

            List.Sort([](const FManagedObjectInfo* A, const FManagedObjectInfo* B) {
                return A->Significance > B->Significance;
            });

            for (FManagedObjectInfo* Info : List) {
                if (!Info) continue;
                if (Info->Type == EPostSignificanceType::Sequential && Info->PostSignificanceFunction) {
                    Info->PostSignificanceFunction(Info, Info->Significance, Info->Significance, false);
                }
            }
        }
    }

    const TArray<FManagedObjectInfo*>& GetManagedObjects(FName Tag) const {
        static const TArray<FManagedObjectInfo*> EmptyArray;
        auto It = ManagedObjectsByTag_.find(Tag);
        return (It != ManagedObjectsByTag_.end()) ? It->second : EmptyArray;
    }

    FManagedObjectInfo* GetManagedObject(UObject* Object) const {
        if (!Object) return nullptr;
        auto It = ManagedObjectsById_.find(Object->GetObjectId());
        return (It != ManagedObjectsById_.end()) ? It->second.get() : nullptr;
    }

    float GetSignificance(UObject* Object) const {
        if (const FManagedObjectInfo* Info = GetManagedObject(Object)) {
            return Info->Significance;
        }
        return 0.0f;
    }

    bool QuerySignificance(UObject* Object, float& OutSignificance) const {
        if (const FManagedObjectInfo* Info = GetManagedObject(Object)) {
            OutSignificance = Info->Significance;
            return true;
        }
        return false;
    }

private:
    static std::unordered_map<ooovio::Uuid7, USignificanceManager*>& GetWorldManagers() {
        static std::unordered_map<ooovio::Uuid7, USignificanceManager*> Managers;
        return Managers;
    }

    std::unordered_map<ooovio::Uuid7, std::shared_ptr<FManagedObjectInfo>> ManagedObjectsById_;
    std::unordered_map<FName, TArray<FManagedObjectInfo*>> ManagedObjectsByTag_;
};
