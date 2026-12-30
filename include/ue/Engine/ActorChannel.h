#pragma once

#include "Engine/World.h"

struct FReplicationFlags {
    uint32 bNetOwner : 1;
    uint32 bNetInitial : 1;
    uint32 bNetSimulated : 1;
    uint32 bRepPhysics : 1;
    uint32 bReplay : 1;

    FReplicationFlags()
        : bNetOwner(0),
          bNetInitial(0),
          bNetSimulated(0),
          bRepPhysics(0),
          bReplay(0) {}
};

class FOutBunch : public FArchive {
public:
    TArray<uint8> Buffer;

    virtual void Serialize(void* V, int64 Length) override {
        if (!V || Length <= 0) return;
        const uint8* Bytes = static_cast<const uint8*>(V);
        for (int64 i = 0; i < Length; ++i) {
            Buffer.Add(Bytes[i]);
        }
    }

    virtual bool IsLoading() const override { return false; }
    virtual int64 TotalSize() override { return static_cast<int64>(Buffer.Num()); }
    virtual int64 Tell() override { return static_cast<int64>(Buffer.Num()); }
};

class UChannel : public UObject {
    OOOVIO_DECLARE_CLASS(UChannel, UObject, Engine)
public:
    int32 ChIndex = INDEX_NONE;
    bool bBroken = false;
    bool bClosed = false;

    virtual void Close() { bClosed = true; }
    bool IsClosing() const { return bClosed; }
};

class UActorChannel : public UChannel {
    OOOVIO_DECLARE_CLASS(UActorChannel, UChannel, Engine)
public:
    AActor* Actor = nullptr;
    TArray<UObject*> ReplicatedSubObjects;

    AActor* GetActor() const { return Actor; }
    void SetChannelActor(AActor* InActor) { Actor = InActor; }

    bool ReplicateSubobject(UObject* Obj, FOutBunch& Bunch, const FReplicationFlags& RepFlags) {
        (void)Bunch;
        (void)RepFlags;
        if (!IsValid(Obj)) return false;
        ReplicatedSubObjects.AddUnique(Obj);
        return false;
    }

    template <typename T>
    bool ReplicateSubobjectList(TArray<T*>& ObjList, FOutBunch& Bunch, const FReplicationFlags& RepFlags) {
        bool bWroteSomething = false;
        for (T* Obj : ObjList) {
            bWroteSomething |= ReplicateSubobject(Obj, Bunch, RepFlags);
        }
        return bWroteSomething;
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        Super::AddReferencedObjects(Collector);
        if (Actor) Collector.AddReferencedObject(Actor);
        for (UObject* Obj : ReplicatedSubObjects) {
            if (Obj) Collector.AddReferencedObject(Obj);
        }
    }
};
