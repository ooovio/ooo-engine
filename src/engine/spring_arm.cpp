#include "Components/SpringArmComponent.h"

#include <algorithm>
#include <cmath>

FTransform USpringArmComponent::GetSocketTransform() const {
    const FTransform ArmWorldXf = GetComponentTransform();
    const FQuat ArmRot = ArmWorldXf.GetRotation();
    if (!bHasUpdatedArmLocation) {
        const FVector ArmOrigin = ArmWorldXf.GetLocation() + TargetOffset;
        const FVector Forward = ArmRot.RotateVector(FVector::ForwardVector);
        const FVector DesiredLoc =
            ArmOrigin - Forward * static_cast<double>(TargetArmLength) + ArmRot.RotateVector(SocketOffset);
        return FTransform(ArmRot, DesiredLoc, FVector::OneVector);
    }
    return FTransform(ArmRot, ArmWorldXf.TransformPosition(RelativeSocketLocation), FVector::OneVector);
}

void USpringArmComponent::UpdateDesiredArmLocation(UWorld* World, float DeltaSeconds) {
    if (!World) {
        World = GetWorld();
    }

    const FTransform ArmWorldXf = GetComponentTransform();
    const FQuat ArmRot = ArmWorldXf.GetRotation();
    const FVector Forward = ArmRot.RotateVector(FVector::ForwardVector);

    FVector ArmOrigin = ArmWorldXf.GetLocation() + TargetOffset;
    if (bEnableCameraLag) {
        if (bHasPreviousArmOrigin && DeltaSeconds > 0.f && CameraLagSpeed > 0.f) {
            const double Alpha =
                1.0 - std::exp(-static_cast<double>(CameraLagSpeed) * static_cast<double>(DeltaSeconds));
            ArmOrigin = FMath::Lerp(PreviousArmOrigin, ArmOrigin, Alpha);
        }
    }
    PreviousArmOrigin = ArmOrigin;
    bHasPreviousArmOrigin = true;

    const FVector DesiredLoc =
        ArmOrigin - Forward * static_cast<double>(TargetArmLength) + ArmRot.RotateVector(SocketOffset);

    FVector ResultLoc = DesiredLoc;

    if (bDoCollisionTest && World && TargetArmLength != 0.f) {
        FCollisionQueryParams QueryParams(SCENE_QUERY_STAT(SpringArm), false, GetOwner());
        const FVector TraceDelta = DesiredLoc - ArmOrigin;
        const double TraceLen = TraceDelta.Size();

        if (TraceLen > KINDA_SMALL_NUMBER) {
            const FVector TraceDir = TraceDelta / TraceLen;
            double BestDist = TraceLen;
            bool bHit = false;

            if (ProbeSize > 0.f) {
                FHitResult SweepHit;
                if (World->SweepSingleByChannel(SweepHit,
                                                ArmOrigin,
                                                DesiredLoc,
                                                FQuat::Identity,
                                                ProbeChannel,
                                                FCollisionShape::MakeSphere(ProbeSize),
                                                QueryParams) &&
                    SweepHit.bBlockingHit) {
                    const double SweepDist = SweepHit.bStartPenetrating
                                                 ? 0.0
                                                 : FVector::Distance(ArmOrigin, SweepHit.Location);
                    if (SweepDist < BestDist) {
                        BestDist = SweepDist;
                        bHit = true;
                    }
                }
            }

            // Secondary exact ray trace guarantees thin walls are never stepped over on long arms.
            FHitResult LineHit;
            if (World->LineTraceSingleByChannel(LineHit, ArmOrigin, DesiredLoc, ProbeChannel, QueryParams) &&
                LineHit.bBlockingHit) {
                const double Pullback = std::max(0.0, static_cast<double>(ProbeSize));
                const double SafeDist = std::max(0.0, static_cast<double>(LineHit.Distance) - Pullback);
                if (SafeDist < BestDist) {
                    BestDist = SafeDist;
                    bHit = true;
                }
            }

            if (bHit) {
                ResultLoc = ArmOrigin + TraceDir * BestDist;
            }
        }
    }

    RelativeSocketLocation = ArmWorldXf.InverseTransformPosition(ResultLoc);
    bHasUpdatedArmLocation = true;

    for (USceneComponent* Child : AttachChildren) {
        if (Child) {
            Child->SetRelativeLocation(RelativeSocketLocation);
        }
    }
}
