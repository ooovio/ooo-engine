#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "AI/NavigationSystem.h"
#include "ooovio/vio_ai_ext.h"
#include "EnvironmentQuery/EnvQuery.h"
#include "EnvironmentQuery/EnvQueryTypes.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

struct FEnvQueryRequest;

class UEnvQueryManager : public UWorldSubsystem {
    OOOVIO_DECLARE_CLASS(UEnvQueryManager, UWorldSubsystem, AIModule)
public:
    int32 NextQueryID = 1;

    static UWorld* ResolveWorld(UObject* WorldContextObject) {
        for (UObject* Cur = WorldContextObject; Cur != nullptr; Cur = Cur->GetOuter()) {
            if (UWorld* W = Cast<UWorld>(Cur)) {
                return W;
            }
            if (AActor* A = Cast<AActor>(Cur)) {
                return A->GetWorld();
            }
            if (UActorComponent* C = Cast<UActorComponent>(Cur)) {
                return C->GetWorld();
            }
        }
        return nullptr;
    }

    static UEnvQueryManager* GetCurrent(UWorld* World) {
        return World ? World->GetSubsystem<UEnvQueryManager>() : nullptr;
    }

    static UEnvQueryManager* GetCurrent(UObject* WorldContextObject) {
        return GetCurrent(ResolveWorld(WorldContextObject));
    }

    inline int32 RunQuery(const FEnvQueryRequest& Request,
                          EEnvQueryRunMode::Type RunMode,
                          const FQueryFinishedSignature& FinishDelegate);
};

struct FEnvQueryRequest {
    const UEnvQuery* QueryTemplate = nullptr;
    UObject* Owner = nullptr;
    UWorld* World = nullptr;
    TMap<FName, float> NamedParams;

    FEnvQueryRequest() = default;

    explicit FEnvQueryRequest(const UEnvQuery* Query, UObject* RequestOwner = nullptr)
        : QueryTemplate(Query),
          Owner(RequestOwner),
          World(UEnvQueryManager::ResolveWorld(RequestOwner)) {}

    FEnvQueryRequest& SetFloatParam(FName ParamName, float Value) {
        NamedParams.Add(ParamName, Value);
        return *this;
    }

    FEnvQueryRequest& SetIntParam(FName ParamName, int32 Value) {
        NamedParams.Add(ParamName, static_cast<float>(Value));
        return *this;
    }

    FEnvQueryRequest& SetBoolParam(FName ParamName, bool Value) {
        NamedParams.Add(ParamName, Value ? 1.0f : 0.0f);
        return *this;
    }

    int32 Execute(EEnvQueryRunMode::Type Mode, const FQueryFinishedSignature& FinishDelegate) const {
        UWorld* ResolvedWorld = World ? World : UEnvQueryManager::ResolveWorld(Owner);
        if (UEnvQueryManager* Manager = UEnvQueryManager::GetCurrent(ResolvedWorld)) {
            return Manager->RunQuery(*this, Mode, FinishDelegate);
        }
        if (!QueryTemplate) {
            return INDEX_NONE;
        }
        TSharedPtr<FEnvQueryResult> Result = MakeShared<FEnvQueryResult>();
        Result->Owner = Owner;
        Result->QueryID = 1;
        Result->Status = EEnvQueryStatus::Failed;

        FEQSQuerySpec Spec = QueryTemplate->QuerySpec;
        if (AActor* OwnerActor = Cast<AActor>(Owner)) {
            Spec.origin = OwnerActor->GetActorLocation();
        }
        std::vector<FEQSCandidate> Ranked;
        UVioEQS::RunQuery(ResolvedWorld, nullptr, Spec, Ranked);
        if (!Ranked.empty()) {
            Result->Status = EEnvQueryStatus::Success;
            for (const FEQSCandidate& Cand : Ranked) {
                Result->ItemLocations.Add(Cand.Location);
                Result->ItemScores.Add(Cand.Score);
                if (Mode == EEnvQueryRunMode::SingleResult) {
                    break;
                }
            }
        }
        FinishDelegate.ExecuteIfBound(Result);
        return Result->QueryID;
    }

    template <class UserClass>
    int32 Execute(EEnvQueryRunMode::Type Mode,
                  UserClass* InObj,
                  void (UserClass::*InMethod)(TSharedPtr<FEnvQueryResult>)) const {
        return Execute(Mode, FQueryFinishedSignature::CreateUObject(InObj, InMethod));
    }

    template <class UserClass>
    int32 Execute(EEnvQueryRunMode::Type Mode,
                  const UserClass* InObj,
                  void (UserClass::*InMethod)(TSharedPtr<FEnvQueryResult>) const) const {
        return Execute(Mode, FQueryFinishedSignature::CreateUObject(InObj, InMethod));
    }
};

inline int32 UEnvQueryManager::RunQuery(const FEnvQueryRequest& Request,
                                        EEnvQueryRunMode::Type RunMode,
                                        const FQueryFinishedSignature& FinishDelegate) {
    if (!Request.QueryTemplate) {
        return INDEX_NONE;
    }

    const int32 AssignedID = NextQueryID++;
    UWorld* QueryWorld = Request.World ? Request.World : GetWorld();
    UNavigationSystemV1* NavSys = UNavigationSystemV1::GetCurrent(QueryWorld);

    FEQSQuerySpec Spec = Request.QueryTemplate->QuerySpec;
    if (QueryWorld && QueryWorld->FirstPlayerController && QueryWorld->FirstPlayerController->GetPawn()) {
        Spec.origin = QueryWorld->FirstPlayerController->GetPawn()->GetActorLocation();
    } else if (AActor* OwnerActor = Cast<AActor>(Request.Owner)) {
        Spec.origin = OwnerActor->GetActorLocation();
    }

    std::vector<FEQSCandidate> Ranked;
    UVioEQS::RunQuery(QueryWorld, NavSys, Spec, Ranked);

    // Floor-projected navigable spawn ring around origin when an empty binary EQS asset yields no nav candidates
    if (Ranked.empty()) {
        static constexpr int kRingPoints = 16;
        static constexpr double kRadii[3] = {700.0, 1000.0, 1350.0};
        FVector forward_dir(1.0, 0.0, 0.0);
        if (QueryWorld && QueryWorld->FirstPlayerController && QueryWorld->FirstPlayerController->GetPawn()) {
            forward_dir = QueryWorld->FirstPlayerController->GetPawn()->GetActorForwardVector();
            forward_dir.Z = 0.0;
            forward_dir = forward_dir.GetSafeNormal();
            if (forward_dir.IsNearlyZero()) forward_dir = FVector(1.0, 0.0, 0.0);
        }
        for (double radius : kRadii) {
            for (int i = 0; i < kRingPoints; ++i) {
                const double ang = (static_cast<double>(i) / static_cast<double>(kRingPoints)) * 6.283185307179586;
                const FVector radial(std::cos(ang), std::sin(ang), 0.0);
                FVector cand_pos = Spec.origin + radial * radius;
                bool has_floor = (QueryWorld == nullptr);
                bool clear_above = true;
                if (QueryWorld) {
                    FHitResult hit;
                    if (QueryWorld->LineTraceSingleByChannel(hit,
                                                             cand_pos + FVector(0.0, 0.0, 350.0),
                                                             cand_pos - FVector(0.0, 0.0, 450.0),
                                                             ECC_WorldStatic)) {
                        // Reject hits on tall roofs/walls (> 160 cm above player origin)
                        if (hit.ImpactPoint.Z <= Spec.origin.Z + 160.0) {
                            cand_pos.Z = hit.ImpactPoint.Z + 92.0;
                            has_floor = true;
                            FHitResult head_hit;
                            if (QueryWorld->LineTraceSingleByChannel(head_hit,
                                                                     cand_pos,
                                                                     cand_pos + FVector(0.0, 0.0, 150.0),
                                                                     ECC_WorldStatic)) {
                                clear_above = false;
                            }
                        }
                    }
                }
                if (has_floor && clear_above) {
                    FEQSCandidate c;
                    c.Location = cand_pos;
                    // Prefer arena floor points within the player's forward hemisphere and mid-range
                    const float fwd_bias = static_cast<float>(FVector::DotProduct(radial, forward_dir)) * 0.35f + 0.65f;
                    const float dist_bias = (radius <= 1050.0) ? 1.0f : 0.85f;
                    c.Score = fwd_bias * dist_bias;
                    Ranked.push_back(c);
                }
            }
        }
        std::sort(Ranked.begin(), Ranked.end(), [](const FEQSCandidate& a, const FEQSCandidate& b) {
            return a.Score > b.Score;
        });
    }

    TSharedPtr<FEnvQueryResult> Result = MakeShared<FEnvQueryResult>();
    Result->Owner = Request.Owner;
    Result->QueryID = AssignedID;

    if (Ranked.empty()) {
        Result->Status = EEnvQueryStatus::Failed;
    } else {
        Result->Status = EEnvQueryStatus::Success;
        switch (RunMode) {
            case EEnvQueryRunMode::SingleResult: {
                Result->ItemLocations.Add(Ranked[0].Location);
                Result->ItemScores.Add(Ranked[0].Score);
                break;
            }
            case EEnvQueryRunMode::RandomBest5Pct: {
                const size_t Pool = std::max<size_t>(1, Ranked.size() / 20);
                const size_t Pick = static_cast<size_t>(std::rand()) % Pool;
                Result->ItemLocations.Add(Ranked[Pick].Location);
                Result->ItemScores.Add(Ranked[Pick].Score);
                break;
            }
            case EEnvQueryRunMode::RandomBest25Pct: {
                const size_t Pool = std::max<size_t>(1, Ranked.size() / 4);
                const size_t Pick = static_cast<size_t>(std::rand()) % Pool;
                Result->ItemLocations.Add(Ranked[Pick].Location);
                Result->ItemScores.Add(Ranked[Pick].Score);
                break;
            }
            case EEnvQueryRunMode::AllMatching:
            default: {
                Result->ItemLocations.Reserve(static_cast<int32>(Ranked.size()));
                Result->ItemScores.Reserve(static_cast<int32>(Ranked.size()));
                for (const FEQSCandidate& Cand : Ranked) {
                    Result->ItemLocations.Add(Cand.Location);
                    Result->ItemScores.Add(Cand.Score);
                }
                break;
            }
        }
    }

    FinishDelegate.ExecuteIfBound(Result);
    return AssignedID;
}
