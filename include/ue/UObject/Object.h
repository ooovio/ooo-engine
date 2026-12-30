#pragma once

#include "CoreMinimal.h"

// Strong rooted smart pointer for UObject subclasses
template <typename T>
class TStrongObjectPtr {
public:
    TStrongObjectPtr() = default;
    TStrongObjectPtr(std::nullptr_t) : Ptr(nullptr) {}
    explicit TStrongObjectPtr(T* InPtr) : Ptr(InPtr) {
        if (Ptr) Ptr->AddToRoot();
    }
    TStrongObjectPtr(const TStrongObjectPtr& Other) : Ptr(Other.Ptr) {
        if (Ptr) Ptr->AddToRoot();
    }
    TStrongObjectPtr(TStrongObjectPtr&& Other) noexcept : Ptr(Other.Ptr) {
        Other.Ptr = nullptr;
    }
    ~TStrongObjectPtr() { Reset(); }

    TStrongObjectPtr& operator=(const TStrongObjectPtr& Other) {
        if (this != &Other) Reset(Other.Ptr);
        return *this;
    }
    TStrongObjectPtr& operator=(TStrongObjectPtr&& Other) noexcept {
        if (this != &Other) {
            Reset();
            Ptr = Other.Ptr;
            Other.Ptr = nullptr;
        }
        return *this;
    }
    TStrongObjectPtr& operator=(T* InPtr) {
        Reset(InPtr);
        return *this;
    }

    void Reset(T* NewPtr = nullptr) {
        if (Ptr == NewPtr) return;
        if (Ptr && ::IsValid(Ptr)) Ptr->RemoveFromRoot();
        Ptr = NewPtr;
        if (Ptr) Ptr->AddToRoot();
    }

    T* Get() const { return Ptr; }
    T* operator->() const { return Ptr; }
    T& operator*() const { return *Ptr; }
    bool IsValid() const { return Ptr != nullptr && ::IsValid(Ptr); }
    explicit operator bool() const { return IsValid(); }

    bool operator==(const TStrongObjectPtr& O) const { return Ptr == O.Ptr; }
    bool operator!=(const TStrongObjectPtr& O) const { return Ptr != O.Ptr; }

private:
    T* Ptr = nullptr;
};
