#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "NiagaraComponent.h"

#ifndef OOOVIO_EATTACHLOCATION_DEFINED
#define OOOVIO_EATTACHLOCATION_DEFINED
namespace EAttachLocation {
enum Type : uint8 {
    KeepRelativeOffset = 0,
    KeepWorldPosition = 1,
    SnapToTarget = 2,
    SnapToTargetIncludingScale = 3
};
} // namespace EAttachLocation
#endif

class UNiagaraFunctionLibrary : public UBlueprintFunctionLibrary {
    OOOVIO_DECLARE_CLASS(UNiagaraFunctionLibrary, UBlueprintFunctionLibrary, Niagara)
public:
    static UNiagaraComponent* SpawnSystemAtLocation(const UObject* WorldContextObject,
                                                    UNiagaraSystem* SystemTemplate,
                                                    FVector Location,
                                                    FRotator Rotation = FRotator::ZeroRotator,
                                                    FVector Scale = FVector::OneVector,
                                                    bool bAutoDestroy = true,
                                                    bool bAutoActivate = true,
                                                    ENCPoolMethod PoolingMethod = ENCPoolMethod::None,
                                                    bool bPreCullCheck = true) {
        (void)bPreCullCheck;
        UWorld* World = ResolveWorld(WorldContextObject);
        UNiagaraComponent* Comp = NewObject<UNiagaraComponent>(World);
        Comp->SetAsset(SystemTemplate);
        Comp->SetAutoDestroy(bAutoDestroy);
        Comp->SetAutoActivate(bAutoActivate);
        Comp->PoolingMethod = PoolingMethod;
        Comp->SetWorldTransform(FTransform(Rotation, Location, Scale));
        if (World) {
            World->RegisterPrimitive(Comp);
        }
        if (bAutoActivate) {
            Comp->Activate(true);
        }
        return Comp;
    }

    static UNiagaraComponent* SpawnSystemAttached(UNiagaraSystem* SystemTemplate,
                                                  USceneComponent* AttachToComponent,
                                                  FName AttachPointName,
                                                  FVector Location,
                                                  FRotator Rotation,
                                                  EAttachLocation::Type LocationType,
                                                  bool bAutoDestroy,
                                                  bool bAutoActivate = true,
                                                  ENCPoolMethod PoolingMethod = ENCPoolMethod::None,
                                                  bool bPreCullCheck = true) {
        return SpawnSystemAttached(SystemTemplate, AttachToComponent, AttachPointName,
                                   Location, Rotation, FVector::OneVector, LocationType,
                                   bAutoDestroy, PoolingMethod, bAutoActivate, bPreCullCheck);
    }

    static UNiagaraComponent* SpawnSystemAttached(UNiagaraSystem* SystemTemplate,
                                                  USceneComponent* AttachToComponent,
                                                  FName AttachPointName,
                                                  FVector Location,
                                                  FRotator Rotation,
                                                  FVector Scale,
                                                  EAttachLocation::Type LocationType,
                                                  bool bAutoDestroy,
                                                  ENCPoolMethod PoolingMethod = ENCPoolMethod::None,
                                                  bool bAutoActivate = true,
                                                  bool bPreCullCheck = true) {
        (void)bPreCullCheck;
        UWorld* World = AttachToComponent ? AttachToComponent->GetWorld() : nullptr;
        UNiagaraComponent* Comp = NewObject<UNiagaraComponent>(World ? static_cast<UObject*>(World) : static_cast<UObject*>(AttachToComponent));
        Comp->SetAsset(SystemTemplate);
        Comp->SetAutoDestroy(bAutoDestroy);
        Comp->SetAutoActivate(bAutoActivate);
        Comp->PoolingMethod = PoolingMethod;
        if (AttachToComponent) {
            Comp->SetupAttachment(AttachToComponent, AttachPointName);
            if (LocationType == EAttachLocation::KeepWorldPosition) {
                Comp->SetWorldTransform(FTransform(Rotation, Location, Scale));
            } else if (LocationType == EAttachLocation::SnapToTarget || LocationType == EAttachLocation::SnapToTargetIncludingScale) {
                Comp->SetRelativeTransform(FTransform::Identity);
            } else {
                Comp->SetRelativeTransform(FTransform(Rotation, Location, Scale));
            }
        } else {
            Comp->SetWorldTransform(FTransform(Rotation, Location, Scale));
        }
        if (World) {
            World->RegisterPrimitive(Comp);
        }
        if (bAutoActivate) {
            Comp->Activate(true);
        }
        return Comp;
    }

private:
    static UWorld* ResolveWorld(const UObject* WorldContextObject) {
        if (!WorldContextObject) return nullptr;
        if (const UWorld* W = Cast<UWorld>(WorldContextObject)) {
            return const_cast<UWorld*>(W);
        }
        if (const AActor* Actor = Cast<AActor>(WorldContextObject)) {
            return Actor->GetWorld();
        }
        if (const UActorComponent* Comp = Cast<UActorComponent>(WorldContextObject)) {
            return Comp->GetWorld();
        }
        return nullptr;
    }
};
