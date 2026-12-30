#pragma once

#include "CoreMinimal.h"

#include <memory>

struct FStateTreeExecutionContext;

struct FStateTreePropertyRef {
    ooovio::Uuid7 RefId;
    int32 RefAccessIndex = INDEX_NONE;

    FStateTreePropertyRef() : RefId(ooovio::Uuid7::New()) {}
};

template <typename T>
struct TStateTreePropertyRef : public FStateTreePropertyRef {
    T* BoundPtr = nullptr;
    mutable std::shared_ptr<T> FallbackStorage;

    TStateTreePropertyRef() = default;
    explicit TStateTreePropertyRef(T* InBoundPtr) : BoundPtr(InBoundPtr) {}

    void Bind(T* InBoundPtr) {
        BoundPtr = InBoundPtr;
    }

    bool IsValid() const {
        return BoundPtr != nullptr || static_cast<bool>(FallbackStorage);
    }

    T* GetMutablePtr(const FStateTreeExecutionContext& Context) const {
        (void)Context;
        if (BoundPtr) {
            return BoundPtr;
        }
        if (!FallbackStorage) {
            FallbackStorage = std::make_shared<T>();
        }
        return FallbackStorage.get();
    }

    const T* GetPtr(const FStateTreeExecutionContext& Context) const {
        return GetMutablePtr(Context);
    }

    T& GetMutable(const FStateTreeExecutionContext& Context) const {
        return *GetMutablePtr(Context);
    }

    const T& Get(const FStateTreeExecutionContext& Context) const {
        return *GetPtr(Context);
    }
};
