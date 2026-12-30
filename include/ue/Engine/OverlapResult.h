#pragma once

#include "CoreMinimal.h"

class AActor;
class UPrimitiveComponent;

struct FOverlapResult {
    AActor* OverlapObjectHandle = nullptr;
    TWeakObjectPtr<UPrimitiveComponent> Component;
    int32 ItemIndex = INDEX_NONE;
    bool bBlockingHit = false;

    AActor* GetActor() const { return OverlapObjectHandle; }
    UPrimitiveComponent* GetComponent() const { return Component.Get(); }
    int32 GetItemIndex() const { return ItemIndex; }
};
