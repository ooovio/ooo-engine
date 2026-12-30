#pragma once

#include "CoreMinimal.h"

#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef WITH_PUSH_MODEL
#define WITH_PUSH_MODEL 1
#endif

namespace ooovio::net {

struct DirtyPropertyRecord {
    FName PropertyName = NAME_None;
    int32 ArrayIndex = 0;
};

class PushModelDirtyTracker {
public:
    static PushModelDirtyTracker& Get() {
        static PushModelDirtyTracker Instance;
        return Instance;
    }

    void MarkDirty(const ooovio::Uuid7& ObjectId, FName PropertyName, int32 ArrayIndex = 0) {
        if (!ObjectId.IsValid()) return;
        std::lock_guard<std::mutex> Lock(Mutex_);
        auto& List = DirtyByObject_[ObjectId];
        for (const DirtyPropertyRecord& Rec : List) {
            if (Rec.PropertyName == PropertyName && Rec.ArrayIndex == ArrayIndex) {
                return;
            }
        }
        List.push_back(DirtyPropertyRecord{PropertyName, ArrayIndex});
    }

    bool IsDirty(const ooovio::Uuid7& ObjectId, FName PropertyName, int32 ArrayIndex = 0) const {
        if (!ObjectId.IsValid()) return false;
        std::lock_guard<std::mutex> Lock(Mutex_);
        auto It = DirtyByObject_.find(ObjectId);
        if (It == DirtyByObject_.end()) return false;
        for (const DirtyPropertyRecord& Rec : It->second) {
            if (Rec.PropertyName == PropertyName && Rec.ArrayIndex == ArrayIndex) {
                return true;
            }
        }
        return false;
    }

    std::vector<DirtyPropertyRecord> ConsumeDirtyProperties(const ooovio::Uuid7& ObjectId) {
        std::vector<DirtyPropertyRecord> Out;
        if (!ObjectId.IsValid()) return Out;
        std::lock_guard<std::mutex> Lock(Mutex_);
        auto It = DirtyByObject_.find(ObjectId);
        if (It != DirtyByObject_.end()) {
            Out = std::move(It->second);
            DirtyByObject_.erase(It);
        }
        return Out;
    }

    void Clear() {
        std::lock_guard<std::mutex> Lock(Mutex_);
        DirtyByObject_.clear();
    }

private:
    mutable std::mutex Mutex_;
    std::unordered_map<ooovio::Uuid7, std::vector<DirtyPropertyRecord>> DirtyByObject_;
};

inline void MarkPropertyDirty(const UObject* Object, FName PropertyName, int32 ArrayIndex = 0) {
    if (!Object) return;
    PushModelDirtyTracker::Get().MarkDirty(Object->GetObjectId(), PropertyName, ArrayIndex);
}

} // namespace ooovio::net

#define MARK_PROPERTY_DIRTY_FROM_NAME(ClassName, PropertyName, Object) \
    do { \
        static_cast<void>(sizeof(decltype(std::declval<const ClassName&>().PropertyName))); \
        ::ooovio::net::MarkPropertyDirty((Object), FName(TEXT(#PropertyName)), 0); \
    } while (0)

#define MARK_PROPERTY_DIRTY_FROM_NAME_STATIC_ARRAY_INDEX(ClassName, PropertyName, RepIndex, Object) \
    do { \
        static_cast<void>(sizeof(decltype(std::declval<const ClassName&>().PropertyName))); \
        ::ooovio::net::MarkPropertyDirty((Object), FName(TEXT(#PropertyName)), static_cast<int32>(RepIndex)); \
    } while (0)

#define MARK_PROPERTY_DIRTY(Object, PropertyName) \
    do { \
        if (const auto* _VioDirtyObj = (Object)) { \
            static_cast<void>(sizeof(decltype(_VioDirtyObj->PropertyName))); \
            ::ooovio::net::MarkPropertyDirty(_VioDirtyObj, FName(TEXT(#PropertyName)), 0); \
        } \
    } while (0)

#define MARK_PROPERTY_DIRTY_STATIC_ARRAY_INDEX(Object, PropertyName, RepIndex) \
    do { \
        if (const auto* _VioDirtyObj = (Object)) { \
            static_cast<void>(sizeof(decltype(_VioDirtyObj->PropertyName))); \
            ::ooovio::net::MarkPropertyDirty(_VioDirtyObj, FName(TEXT(#PropertyName)), static_cast<int32>(RepIndex)); \
        } \
    } while (0)
