#pragma once

#include "CoreMinimal.h"
#include "StateTreeTaskBase.h"

struct FStateTreeExternalDataHandle {
    int32 Index = INDEX_NONE;

    bool IsValid() const { return Index != INDEX_NONE; }
};

struct FStateTreeLinker {
    int32 NextHandleIndex = 0;

    template <typename T>
    void LinkExternalData(FStateTreeExternalDataHandle& Handle) {
        Handle.Index = NextHandleIndex++;
    }

    template <typename T>
    void LinkInstanceDataProperty(T& Property) {
        (void)Property;
    }
};
