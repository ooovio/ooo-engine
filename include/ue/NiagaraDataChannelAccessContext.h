#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"

#include <memory>

struct FNDCAccessContextBase {
    ooovio::Uuid7 ContextId;

    FNDCAccessContextBase() : ContextId(ooovio::Uuid7::New()) {}
    virtual ~FNDCAccessContextBase() = default;
};

struct FNDCAccessContextLegacy : public FNDCAccessContextBase {
    USceneComponent* OwningComponent = nullptr;
    FVector Location = FVector::ZeroVector;
    bool bOverrideLocation = false;
    bool bOverrideSystemToSpawn = false;
};

struct FNDCAccessContextInst {
    std::shared_ptr<FNDCAccessContextBase> Context;

    FNDCAccessContextInst() = default;
    explicit FNDCAccessContextInst(std::shared_ptr<FNDCAccessContextBase> InContext)
        : Context(std::move(InContext)) {}

    template <typename T>
    static FNDCAccessContextInst Make() {
        return FNDCAccessContextInst(std::make_shared<T>());
    }

    bool IsValid() const { return Context != nullptr; }

    template <typename T>
    T* Get() {
        return dynamic_cast<T*>(Context.get());
    }

    template <typename T>
    const T* Get() const {
        return dynamic_cast<const T*>(Context.get());
    }

    template <typename T>
    T& GetChecked() {
        T* Ptr = Get<T>();
        if (!Ptr) {
            auto Created = std::make_shared<T>();
            Ptr = Created.get();
            Context = std::move(Created);
        }
        return *Ptr;
    }
};
