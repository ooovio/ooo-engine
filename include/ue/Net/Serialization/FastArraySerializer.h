#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"

#ifndef GENERATED_USTRUCT_BODY
#define GENERATED_USTRUCT_BODY(...) GENERATED_BODY(__VA_ARGS__)
#endif

#ifndef OOOVIO_NET_DELTA_SERIALIZE_INFO_DEFINED
#define OOOVIO_NET_DELTA_SERIALIZE_INFO_DEFINED
struct FNetDeltaSerializeInfo {
    FArchive* Reader = nullptr;
    FArchive* Writer = nullptr;
    void* Map = nullptr;
    void* OldState = nullptr;
    void* NewState = nullptr;
    bool bIsInitializingBaseFromDefault = false;
    bool bUpdateUnmappedObjects = false;
    bool bOutHasMoreUnmapped = false;
    bool bCalledPreNetReceive = false;
    bool bGuidListsChanged = false;
    bool bInternalAck = false;
};
#endif

enum class EFastArraySerializerDeltaFlags : uint8 {
    None = 0,
    HasBeenSerialized = 1 << 0,
    HasDeltaBeenRequested = 1 << 1,
    IsUsingDeltaSerialization = 1 << 2
};

inline constexpr EFastArraySerializerDeltaFlags operator|(EFastArraySerializerDeltaFlags A,
                                                          EFastArraySerializerDeltaFlags B) {
    return static_cast<EFastArraySerializerDeltaFlags>(static_cast<uint8>(A) | static_cast<uint8>(B));
}

inline constexpr EFastArraySerializerDeltaFlags operator&(EFastArraySerializerDeltaFlags A,
                                                          EFastArraySerializerDeltaFlags B) {
    return static_cast<EFastArraySerializerDeltaFlags>(static_cast<uint8>(A) & static_cast<uint8>(B));
}

inline EFastArraySerializerDeltaFlags& operator|=(EFastArraySerializerDeltaFlags& A,
                                                  EFastArraySerializerDeltaFlags B) {
    A = A | B;
    return A;
}

struct FFastArraySerializer;

struct FFastArraySerializerItem {
    int32 ReplicationID = INDEX_NONE;
    int32 ReplicationKey = INDEX_NONE;
    int32 MostRecentArrayReplicationKey = INDEX_NONE;

    FFastArraySerializerItem() = default;

    FFastArraySerializerItem(const FFastArraySerializerItem& InItem) {
        (void)InItem;
        ReplicationID = INDEX_NONE;
        ReplicationKey = INDEX_NONE;
        MostRecentArrayReplicationKey = INDEX_NONE;
    }

    FFastArraySerializerItem& operator=(const FFastArraySerializerItem& InItem) {
        (void)InItem;
        return *this;
    }

    FFastArraySerializerItem(FFastArraySerializerItem&&) noexcept = default;
    FFastArraySerializerItem& operator=(FFastArraySerializerItem&&) noexcept = default;

    void PreReplicatedRemove(const FFastArraySerializer& InArraySerializer) { (void)InArraySerializer; }
    void PostReplicatedAdd(const FFastArraySerializer& InArraySerializer) { (void)InArraySerializer; }
    void PostReplicatedChange(const FFastArraySerializer& InArraySerializer) { (void)InArraySerializer; }
    FString GetDebugString() const { return FString(); }
};

struct FFastArraySerializerDeltaSerializeParams {
    FNetDeltaSerializeInfo* DeltaParms = nullptr;
    bool bWrite = false;
    int32 BaseReplicationKey = INDEX_NONE;
};

struct FFastArraySerializer {
    int32 IDCounter = 0;
    int32 ArrayReplicationKey = 0;
    TMap<int32, int32> ItemMap;
    EFastArraySerializerDeltaFlags DeltaFlags = EFastArraySerializerDeltaFlags::None;

    FFastArraySerializer() = default;
    virtual ~FFastArraySerializer() = default;

    void MarkItemDirty(FFastArraySerializerItem& Item) {
        if (Item.ReplicationID == INDEX_NONE) {
            Item.ReplicationID = ++IDCounter;
            if (IDCounter == INDEX_NONE) {
                Item.ReplicationID = ++IDCounter;
            }
        }
        Item.ReplicationKey = (Item.ReplicationKey == INDEX_NONE) ? 0 : (Item.ReplicationKey + 1);
        MarkArrayDirty();
        Item.MostRecentArrayReplicationKey = ArrayReplicationKey;
    }

    void MarkArrayDirty() {
        ++ArrayReplicationKey;
        if (ArrayReplicationKey == INDEX_NONE) {
            ArrayReplicationKey = 0;
        }
    }

    void IncrementArrayReplicationKey() {
        MarkArrayDirty();
    }

    template <typename Type, typename SerializerType>
    static bool FastArrayDeltaSerialize(TArray<Type>& Items,
                                        FNetDeltaSerializeInfo& DeltaParms,
                                        SerializerType& ArraySerializer) {
        (void)DeltaParms;
        ArraySerializer.DeltaFlags |= EFastArraySerializerDeltaFlags::HasBeenSerialized;
        ArraySerializer.ItemMap.Reset();
        for (int32 Idx = 0; Idx < Items.Num(); ++Idx) {
            Type& Item = Items[Idx];
            if (Item.ReplicationID == INDEX_NONE) {
                ArraySerializer.MarkItemDirty(Item);
            }
            ArraySerializer.ItemMap.Add(Item.ReplicationID, Idx);
        }
        return true;
    }

    template <typename Type, typename SerializerType>
    static bool FastArrayDeltaSerialize(TArray<Type>& Items,
                                        FFastArraySerializerDeltaSerializeParams& Params,
                                        SerializerType& ArraySerializer) {
        if (Params.DeltaParms) {
            return FastArrayDeltaSerialize<Type, SerializerType>(Items, *Params.DeltaParms, ArraySerializer);
        }
        FNetDeltaSerializeInfo DefaultParms;
        return FastArrayDeltaSerialize<Type, SerializerType>(Items, DefaultParms, ArraySerializer);
    }
};
