#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "ooovio/vio_ai_ext.h"

#ifndef OOOVIO_UAISENSE_DEFINED
#define OOOVIO_UAISENSE_DEFINED
class UAISense : public UObject {
    OOOVIO_DECLARE_CLASS(UAISense, UObject, AIModule)
public:
    bool bAutoRegisterAllPawnsAsSources = false;
};
#endif

struct FAIDamageEvent {
    float Amount = 0.0f;
    FVector Location = FVector::ZeroVector;
    FVector HitLocation = FVector::ZeroVector;
    AActor* DamagedActor = nullptr;
    AActor* Instigator = nullptr;
    FName Tag = NAME_None;

    FAIDamageEvent() = default;
    FAIDamageEvent(AActor* InDamagedActor, AActor* InInstigator, float InDamageAmount,
                   const FVector& InEventLocation, const FVector& InHitLocation = FVector::ZeroVector,
                   FName InTag = NAME_None)
        : Amount(InDamageAmount),
          Location(InEventLocation),
          HitLocation(InHitLocation),
          DamagedActor(InDamagedActor),
          Instigator(InInstigator),
          Tag(InTag) {}
};

class UAISense_Damage : public UAISense {
    OOOVIO_DECLARE_CLASS(UAISense_Damage, UAISense, AIModule)
public:
    static void ReportDamageEvent(UObject* WorldContextObject,
                                  AActor* DamagedActor,
                                  AActor* Instigator,
                                  float DamageAmount,
                                  FVector EventLocation,
                                  FVector HitLocation,
                                  FName Tag = NAME_None) {
        (void)EventLocation;
        (void)Tag;
        UWorld* World = nullptr;
        for (UObject* Cur = WorldContextObject; Cur != nullptr && !World; Cur = Cur->GetOuter()) {
            if (UWorld* W = Cast<UWorld>(Cur)) {
                World = W;
            } else if (AActor* A = Cast<AActor>(Cur)) {
                World = A->GetWorld();
            } else if (UActorComponent* C = Cast<UActorComponent>(Cur)) {
                World = C->GetWorld();
            }
        }
        if (!World && DamagedActor) {
            World = DamagedActor->GetWorld();
        }
        if (!World) {
            return;
        }
        const ooovio::Uuid7 VictimId = DamagedActor ? DamagedActor->GetObjectId() : ooovio::Uuid7::Nil();
        const ooovio::Uuid7 InstigatorId = Instigator ? Instigator->GetObjectId() : ooovio::Uuid7::Nil();
        World->GetAIPerception().ReportDamageEvent(VictimId, InstigatorId, DamageAmount, HitLocation);
    }
};
