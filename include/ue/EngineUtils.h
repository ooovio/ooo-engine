#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"

template <typename ActorType = AActor>
class TActorIterator {
public:
    explicit TActorIterator(const UWorld* InWorld, TSubclassOf<ActorType> InClass = ActorType::StaticClass())
        : World(InWorld), ActorClass(InClass.Get() ? InClass.Get() : ActorType::StaticClass()), Index(0) {
        AdvanceToValid();
    }

    explicit operator bool() const {
        return World != nullptr && Index < World->Actors.Num();
    }

    ActorType* operator*() const {
        return Cast<ActorType>(World->Actors[Index]);
    }

    ActorType* operator->() const {
        return Cast<ActorType>(World->Actors[Index]);
    }

    TActorIterator& operator++() {
        ++Index;
        AdvanceToValid();
        return *this;
    }

    bool operator==(const TActorIterator& Other) const {
        return World == Other.World && Index == Other.Index;
    }
    bool operator!=(const TActorIterator& Other) const {
        return !(*this == Other);
    }

private:
    void AdvanceToValid() {
        if (!World) return;
        while (Index < World->Actors.Num()) {
            AActor* Candidate = World->Actors[Index];
            if (IsValid(Candidate) && Candidate->IsA(ActorClass) && Cast<ActorType>(Candidate) != nullptr) {
                return;
            }
            ++Index;
        }
    }

    const UWorld* World = nullptr;
    UClass* ActorClass = nullptr;
    int32 Index = 0;

    template <typename T> friend class TActorRange;
};

using FActorIterator = TActorIterator<AActor>;

template <typename ActorType = AActor>
class TActorRange {
public:
    explicit TActorRange(const UWorld* InWorld, TSubclassOf<ActorType> InClass = ActorType::StaticClass())
        : World(InWorld), ActorClass(InClass.Get() ? InClass.Get() : ActorType::StaticClass()) {}

    class FRangeIterator {
    public:
        FRangeIterator(const UWorld* InWorld, UClass* InClass, int32 InIndex)
            : World(InWorld), ActorClass(InClass), Index(InIndex) {
            AdvanceToValid();
        }

        ActorType* operator*() const { return Cast<ActorType>(World->Actors[Index]); }
        FRangeIterator& operator++() {
            ++Index;
            AdvanceToValid();
            return *this;
        }
        bool operator==(const FRangeIterator& O) const { return Index == O.Index; }
        bool operator!=(const FRangeIterator& O) const { return Index != O.Index; }

    private:
        void AdvanceToValid() {
            if (!World) return;
            while (Index < World->Actors.Num()) {
                AActor* Candidate = World->Actors[Index];
                if (IsValid(Candidate) && Candidate->IsA(ActorClass) && Cast<ActorType>(Candidate) != nullptr) {
                    return;
                }
                ++Index;
            }
        }

        const UWorld* World = nullptr;
        UClass* ActorClass = nullptr;
        int32 Index = 0;
    };

    FRangeIterator begin() const {
        return FRangeIterator(World, ActorClass, 0);
    }

    FRangeIterator end() const {
        return FRangeIterator(World, ActorClass, World ? World->Actors.Num() : 0);
    }

private:
    const UWorld* World = nullptr;
    UClass* ActorClass = nullptr;
};
