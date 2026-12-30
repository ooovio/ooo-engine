#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "Engine/DataTable.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "ooovio/telemetry.h"

#include <sstream>

namespace ooovio {
bool ProjectWorldPointToViewport(const APlayerController* pc,
                                 const FVector& world_pos,
                                 FVector2D& out_screen);
} // namespace ooovio

class UGameplayStatics : public UObject {
    OOOVIO_DECLARE_CLASS(UGameplayStatics, UObject, Engine)
public:
    static APlayerController* GetPlayerController(const UWorld* World, int32 PlayerIndex = 0) {
        (void)PlayerIndex;
        return World ? World->GetFirstPlayerController() : nullptr;
    }

    static void GetAllActorsOfClass(const UWorld* World, UClass* ActorClass, TArray<AActor*>& OutActors) {
        OutActors.Empty();
        if (!World || !ActorClass) return;
        for (AActor* a : World->Actors) {
            if (IsValid(a) && a->IsA(ActorClass)) OutActors.Add(a);
        }
    }

    static USaveGame* CreateSaveGameObject(UClass* SaveGameClass) {
        return SaveGameClass ? Cast<USaveGame>(NewObject<USaveGame>(nullptr, SaveGameClass)) : NewObject<USaveGame>();
    }

    static bool SaveGameToSlot(USaveGame* SaveGameObject, const FString& SlotName, int32 UserIndex = 0) {
        if (!SaveGameObject || SlotName.IsEmpty()) return false;
        FString path = FPaths::ProjectSavedDir() / TEXT("SaveGames") / FString::Printf(TEXT("%s_%d.sav.json"), *SlotName, UserIndex);
        std::ostringstream oss;
        oss << "{\"strings\":{";
        bool first = true;
        for (const auto& kv : SaveGameObject->StringFields) {
            if (!first) oss << ",";
            first = false;
            oss << "\"" << ooovio::Telemetry::EscapeJson(kv.first.Std()) << "\":\""
                << ooovio::Telemetry::EscapeJson(kv.second.Std()) << "\"";
        }
        oss << "},\"numbers\":{";
        first = true;
        for (const auto& kv : SaveGameObject->NumberFields) {
            if (!first) oss << ",";
            first = false;
            oss << "\"" << ooovio::Telemetry::EscapeJson(kv.first.Std()) << "\":" << kv.second;
        }
        oss << "},\"ints\":{";
        first = true;
        for (const auto& kv : SaveGameObject->IntFields) {
            if (!first) oss << ",";
            first = false;
            oss << "\"" << ooovio::Telemetry::EscapeJson(kv.first.Std()) << "\":" << kv.second;
        }
        oss << "}}";
        return FFileHelper::SaveStringToFile(FString(oss.str()), *path);
    }

    static USaveGame* LoadGameFromSlot(const FString& SlotName, int32 UserIndex = 0) {
        FString path = FPaths::ProjectSavedDir() / TEXT("SaveGames") / FString::Printf(TEXT("%s_%d.sav.json"), *SlotName, UserIndex);
        FString txt;
        if (!FFileHelper::LoadFileToString(txt, *path)) return nullptr;
        TSharedPtr<FJsonObject> root;
        if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), root) || !root) return nullptr;
        auto* sg = NewObject<USaveGame>();
        if (auto s = root->GetObjectField(TEXT("strings"))) {
            for (const auto& kv : s->Values) sg->StringFields.Add(kv.first, kv.second->AsString());
        }
        if (auto n = root->GetObjectField(TEXT("numbers"))) {
            for (const auto& kv : n->Values) sg->NumberFields.Add(kv.first, kv.second->AsNumber());
        }
        if (auto iv = root->GetObjectField(TEXT("ints"))) {
            for (const auto& kv : iv->Values) sg->IntFields.Add(kv.first, static_cast<int64>(kv.second->AsNumber()));
        }
        return sg;
    }

    static bool DoesSaveGameExist(const FString& SlotName, int32 UserIndex = 0) {
        FString path = FPaths::ProjectSavedDir() / TEXT("SaveGames") / FString::Printf(TEXT("%s_%d.sav.json"), *SlotName, UserIndex);
        return FPaths::FileExists(path);
    }

    static bool DeleteGameInSlot(const FString& SlotName, int32 UserIndex = 0) {
        FString path = FPaths::ProjectSavedDir() / TEXT("SaveGames") / FString::Printf(TEXT("%s_%d.sav.json"), *SlotName, UserIndex);
        return std::remove(path.Std().c_str()) == 0;
    }

    static APlayerController* GetPlayerController(const UObject* WorldContextObject, int32 PlayerIndex = 0) {
        UWorld* W = WorldContextObject ? WorldContextObject->GetWorld() : nullptr;
        return GetPlayerController(static_cast<const UWorld*>(W), PlayerIndex);
    }

    static APawn* GetPlayerPawn(const UObject* WorldContextObject, int32 PlayerIndex = 0) {
        APlayerController* PC = GetPlayerController(WorldContextObject, PlayerIndex);
        return PC ? PC->GetPawn() : nullptr;
    }

    static AGameModeBase* GetGameMode(const UObject* WorldContextObject) {
        UWorld* W = WorldContextObject ? WorldContextObject->GetWorld() : nullptr;
        return W ? W->GetAuthGameMode() : nullptr;
    }

    static AGameStateBase* GetGameState(const UObject* WorldContextObject) {
        UWorld* W = WorldContextObject ? WorldContextObject->GetWorld() : nullptr;
        return W ? W->GetGameState() : nullptr;
    }

    static UGameInstance* GetGameInstance(const UObject* WorldContextObject) {
        UWorld* W = WorldContextObject ? WorldContextObject->GetWorld() : nullptr;
        return W ? W->GetGameInstance() : nullptr;
    }

    static bool SetGamePaused(const UObject* WorldContextObject, bool bPaused) {
        (void)WorldContextObject; (void)bPaused;
        return true;
    }

    static bool ProjectWorldToScreen(APlayerController const* Player, const FVector& WorldPosition,
                                     FVector2D& ScreenPosition, bool bPlayerViewportRelative = false) {
        (void)bPlayerViewportRelative;
        return ::ooovio::ProjectWorldPointToViewport(Player, WorldPosition, ScreenPosition);
    }

    static FString ParseOption(const FString& Options, const FString& Key) {
        FString Needle = Key + TEXT("=");
        int32 idx = Options.Find(Needle, ESearchCase::IgnoreCase);
        if (idx == INDEX_NONE) return {};
        FString rest = Options.Mid(idx + Needle.Len());
        int32 q = rest.Find(TEXT("?"));
        return (q == INDEX_NONE) ? rest : rest.Left(q);
    }

    static void PlaySoundAtLocation(const UObject* WorldContextObject, USoundBase* Sound, FVector Location,
                                    float VolumeMultiplier = 1.f, float PitchMultiplier = 1.f, float StartTime = 0.f,
                                    void* AttenuationSettings = nullptr, void* ConcurrencySettings = nullptr,
                                    const AActor* OwningActor = nullptr);

    static void PlaySoundAtLocation(const UObject* WorldContextObject, USoundBase* Sound, FVector Location,
                                    FRotator Rotation, float VolumeMultiplier = 1.f, float PitchMultiplier = 1.f,
                                    float StartTime = 0.f, void* AttenuationSettings = nullptr,
                                    void* ConcurrencySettings = nullptr, const AActor* OwningActor = nullptr) {
        (void)Rotation;
        PlaySoundAtLocation(WorldContextObject, Sound, Location, VolumeMultiplier, PitchMultiplier, StartTime,
                            AttenuationSettings, ConcurrencySettings, OwningActor);
    }

    static void PlaySound2D(const UObject* WorldContextObject, USoundBase* Sound,
                            float VolumeMultiplier = 1.f, float PitchMultiplier = 1.f, float StartTime = 0.f);

    static UAudioComponent* SpawnSoundAttached(USoundBase* Sound, USceneComponent* AttachToComponent,
                                               FName AttachPointName = NAME_None, FVector Location = FVector::ZeroVector,
                                               int32 LocationType = 0, bool bStopWhenAttachedToDestroyed = false,
                                               float VolumeMultiplier = 1.f, float PitchMultiplier = 1.f, float StartTime = 0.f);

    static void PlayWorldCameraShake(const UObject* WorldContextObject, UClass* Shake, FVector Epicenter,
                                     float InnerRadius, float OuterRadius, float Falloff = 1.f, bool bOrientShakeTowardsEpicenter = false) {
        (void)WorldContextObject; (void)Shake; (void)Epicenter; (void)InnerRadius;
        (void)OuterRadius; (void)Falloff; (void)bOrientShakeTowardsEpicenter;
    }

    static bool SuggestProjectileVelocity_MovingTarget(const UObject* WorldContextObject, FVector& OutLaunchVelocity,
                                                       const FVector& ProjectileStartLocation, const AActor* TargetActor,
                                                       const FVector& TargetLocationOffset = FVector::ZeroVector,
                                                       double GravityZOverride = 0.0, double TimeToTarget = 1.0,
                                                       int32 DrawDebugType = 0, float DrawDebugTime = 0.f, bool bDrawDebug = false) {
        (void)WorldContextObject; (void)DrawDebugType; (void)DrawDebugTime; (void)bDrawDebug;
        if (!TargetActor || TimeToTarget <= 1e-4) return false;
        FVector TargetPos = TargetActor->GetActorLocation() + TargetLocationOffset;
        double g = (GravityZOverride != 0.0) ? GravityZOverride : -980.0;
        FVector Delta = TargetPos - ProjectileStartLocation;
        OutLaunchVelocity = FVector(Delta.X / TimeToTarget, Delta.Y / TimeToTarget,
                                    (Delta.Z - 0.5 * g * TimeToTarget * TimeToTarget) / TimeToTarget);
        return true;
    }

    static void OpenLevel(const UObject* WorldContextObject, FName LevelName, bool bAbsolute = true, FString Options = TEXT("")) {
        (void)WorldContextObject; (void)LevelName; (void)bAbsolute; (void)Options;
    }
};
