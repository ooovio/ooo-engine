#pragma once

#include "CoreMinimal.h"

class FRenderResource {
public:
    virtual ~FRenderResource() = default;
    virtual void InitResource() { bInitialized = true; }
    virtual void ReleaseResource() { bInitialized = false; }
    bool IsInitialized() const { return bInitialized; }
protected:
    bool bInitialized = false;
};

inline void BeginInitResource(FRenderResource* Resource) {
    if (Resource) Resource->InitResource();
}
inline void BeginReleaseResource(FRenderResource* Resource) {
    if (Resource) Resource->ReleaseResource();
}
