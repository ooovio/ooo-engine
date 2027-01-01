#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"

#include <unordered_set>

enum ERadialImpulseFalloff : uint8 {
    RIF_Constant = 0,
    RIF_Linear = 1,
    RIF_MAX = 2
};

class URadialForceComponent : public USceneComponent {
    OOO_DECLARE_CLASS(URadialForceComponent, USceneComponent, Engine)
public:
    float Radius = 200.0f;
    ERadialImpulseFalloff Falloff = RIF_Constant;
    float ImpulseStrength = 1000.0f;
    bool bImpulseVelChange = false;
    bool bIgnoreOwningActor = false;
    float ForceStrength = 10.0f;
    float DestructibleDamage = 0.0f;
    bool bAutoActivate = true;
    bool bIsActive = true;
    uint32 AffectedChannelsMask =
        (1u << static_cast<uint32>(ECC_Pawn)) |
        (1u << static_cast<uint32>(ECC_PhysicsBody)) |
        (1u << static_cast<uint32>(ECC_Vehicle)) |
        (1u << static_cast<uint32>(ECC_Destructible));

    void SetAutoActivate(bool bNewAutoActivate) {
        bAutoActivate = bNewAutoActivate;
        if (!bAutoActivate) bIsActive = false;
    }

    void Activate(bool bReset = false) override {
        (void)bReset;
        bIsActive = true;
    }

    void Deactivate() override {
        bIsActive = false;
    }

    bool IsActive() const { return bIsActive; }

    void AddCollisionChannelToAffect(ECollisionChannel Channel) {
        const uint32 Bit = static_cast<uint32>(Channel);
        if (Bit < 32u) AffectedChannelsMask |= (1u << Bit);
    }

    void RemoveCollisionChannelToAffect(ECollisionChannel Channel) {
        const uint32 Bit = static_cast<uint32>(Channel);
        if (Bit < 32u) AffectedChannelsMask &= ~(1u << Bit);
    }

    template <typename TObjectType>
    void AddObjectTypeToAffect(TObjectType ObjectType) {
        const uint32 Bit = static_cast<uint32>(ObjectType);
        if (Bit < 32u) AffectedChannelsMask |= (1u << Bit);
    }

    template <typename TObjectType>
    void RemoveObjectTypeToAffect(TObjectType ObjectType) {
        const uint32 Bit = static_cast<uint32>(ObjectType);
        if (Bit < 32u) AffectedChannelsMask &= ~(1u << Bit);
    }

    void FireImpulse() {
        ApplyRadialEffect(ImpulseStrength, true);
    }

    using USceneComponent::TickComponent;
    virtual void TickComponent(float DeltaTime) {
        (void)DeltaTime;
        if (!bIsActive || FMath::IsNearlyZero(static_cast<double>(ForceStrength))) return;
        ApplyRadialEffect(ForceStrength, false);
    }

private:
    void ApplyRadialEffect(float Strength, bool bAsImpulse) {
        UWorld* World = GetWorld();
        if (!World || Radius <= 0.0f || FMath::IsNearlyZero(static_cast<double>(Strength))) return;

        const FVector Origin = GetComponentLocation();
        const double RadiusD = static_cast<double>(Radius);
        const double RadiusSq = RadiusD * RadiusD;

        std::unordered_set<ooo::Uuid7> ProcessedBodies;
        AActor* OwnerActor = GetOwner();

        for (UPrimitiveComponent* Prim : World->PrimitiveComponents) {
            if (!IsValid(Prim)) continue;
            if (bIgnoreOwningActor && OwnerActor && Prim->GetOwner() == OwnerActor) continue;

            if (Prim->CollisionBodyId.IsValid() &&
                ProcessedBodies.find(Prim->CollisionBodyId) == ProcessedBodies.end()) {
                ooo::VioRigidBody* Body = World->PhysicsSim.FindBody(Prim->CollisionBodyId);
                if (Body && Body->type == ooo::VioBodyType::Dynamic) {
                    const FVector Delta = Body->position - Origin;
                    const double DistSq = Delta.SizeSquared();
                    if (DistSq <= RadiusSq) {
                        const double Dist = std::sqrt(DistSq);
                        double Scale = 1.0;
                        if (Falloff == RIF_Linear && RadiusD > SMALL_NUMBER) {
                            Scale = FMath::Clamp(1.0 - (Dist / RadiusD), 0.0, 1.0);
                        }
                        const FVector Dir = (Dist > SMALL_NUMBER) ? (Delta / Dist) : FVector::UpVector;
                        double Magnitude = static_cast<double>(Strength) * Scale;
                        if (bAsImpulse && bImpulseVelChange) {
                            Magnitude *= Body->mass;
                        }
                        if (bAsImpulse) {
                            World->PhysicsSim.AddImpulse(Prim->CollisionBodyId, Dir * Magnitude);
                        } else {
                            World->PhysicsSim.AddForce(Prim->CollisionBodyId, Dir * Magnitude);
                        }
                        ProcessedBodies.insert(Prim->CollisionBodyId);
                        continue;
                    }
                }
            }

            // Also affect simulating articulated ragdolls / skeletal physics primitives within Radius
            if (bAsImpulse && Prim->bSimulatePhysics) {
                const FVector Delta = Prim->GetComponentLocation() - Origin;
                const double DistSq = Delta.SizeSquared();
                if (DistSq <= RadiusSq) {
                    const double Dist = std::sqrt(DistSq);
                    double Scale = (Falloff == RIF_Linear && RadiusD > SMALL_NUMBER)
                        ? FMath::Clamp(1.0 - (Dist / RadiusD), 0.0, 1.0) : 1.0;
                    const FVector Dir = (Dist > SMALL_NUMBER) ? (Delta / Dist) : FVector::UpVector;
                    Prim->AddImpulseAtLocation(Dir * (static_cast<double>(Strength) * Scale),
                                               Prim->GetComponentLocation(), NAME_None);
                }
            }
        }

        // Propagate blast wave into Voronoi destructibles, articulated rigid bodies/debris, and XPBD cloth
        World->ApplyRadialExplosionEffects(Origin, Radius, Strength, DestructibleDamage,
                                           bAsImpulse, Falloff == RIF_Linear, bImpulseVelChange,
                                           bIgnoreOwningActor ? OwnerActor : nullptr);
    }
};
