#pragma once

#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"
#include "ue/Engine/World.h"
#include "ue/Subsystems/Subsystem.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// 1. Streaming Data Layers & HLOD Runtime
// ============================================================================

enum class EVioDataLayerState : uint8 {
    Unloaded = 0,
    Loaded = 1,
    Activated = 2
};

struct FVioDataLayer {
    ooovio::Uuid7 LayerId;
    FString Label;
    EVioDataLayerState State = EVioDataLayerState::Unloaded;
    std::unordered_set<ooovio::Uuid7> ActorIds;
    std::vector<AActor*> Actors;
};

struct FVioHLODProxy {
    ooovio::Uuid7 ProxyId = ooovio::Uuid7::New();
    FVector CellCenter = FVector::ZeroVector;
    double SwapDistanceCm = 10000.0;
    AActor* ProxyActor = nullptr;
    std::vector<AActor*> DetailActors;
    bool bShowingProxy = false;
};

class FVioDataLayerManager {
public:
    ooovio::Uuid7 CreateDataLayer(const FString& Label);
    bool AddActorToLayer(const ooovio::Uuid7& LayerId, AActor* Actor);
    bool RemoveActorFromLayer(const ooovio::Uuid7& LayerId, AActor* Actor);
    bool SetDataLayerState(const ooovio::Uuid7& LayerId, EVioDataLayerState NewState);
    EVioDataLayerState GetDataLayerState(const ooovio::Uuid7& LayerId) const;
    bool HasDataLayer(const ooovio::Uuid7& LayerId) const;
    size_t GetLayerActorCount(const ooovio::Uuid7& LayerId) const;

    ooovio::Uuid7 RegisterHLODProxy(const FVioHLODProxy& Proxy);
    bool UnregisterHLODProxy(const ooovio::Uuid7& ProxyId);
    const FVioHLODProxy* FindHLODProxy(const ooovio::Uuid7& ProxyId) const;
    void UpdateHLOD(const FVector& ViewerPos);

private:
    void SetActorActiveState(AActor* Actor, bool bActive);

    std::unordered_map<ooovio::Uuid7, FVioDataLayer> Layers_;
    std::unordered_map<ooovio::Uuid7, FVioHLODProxy> HLODProxies_;
    std::unordered_map<ooovio::Uuid7, ECollisionEnabled::Type> SavedCollisionStates_;
};

// ============================================================================
// 2. Asset Manager & Async Streaming
// ============================================================================

struct FVioPrimaryAssetId {
    ooovio::Uuid7 AssetId = ooovio::Uuid7::New();
    FName AssetType = NAME_None;
    FName AssetName = NAME_None;

    bool operator==(const FVioPrimaryAssetId& Other) const { return AssetId == Other.AssetId; }
    bool operator!=(const FVioPrimaryAssetId& Other) const { return AssetId != Other.AssetId; }
};

struct FVioStreamableHandle {
    ooovio::Uuid7 HandleId = ooovio::Uuid7::New();
    std::atomic<bool> bLoaded{false};
    int32 RefCount = 0;
    std::vector<ooovio::Uuid7> AssetIds;
    bool bReleased = false;
};

class UVioAssetManager : public UObject {
    OOOVIO_DECLARE_CLASS(UVioAssetManager, UObject, VioFramework)
public:
    UVioAssetManager();
    virtual ~UVioAssetManager() override;

    ooovio::Uuid7 RegisterAsset(const FVioPrimaryAssetId& PrimaryId, std::function<UObject*()> LoaderFn);
    UObject* LoadAssetSync(const ooovio::Uuid7& AssetId);
    UObject* GetLoadedAsset(const ooovio::Uuid7& AssetId) const;
    int32 GetAssetRefCount(const ooovio::Uuid7& AssetId) const;
    bool IsAssetLoaded(const ooovio::Uuid7& AssetId) const;

    std::shared_ptr<FVioStreamableHandle> LoadBundleAsync(
        const std::vector<ooovio::Uuid7>& AssetIds,
        std::function<void(std::shared_ptr<FVioStreamableHandle>)> OnComplete = nullptr);

    void ReleaseHandle(std::shared_ptr<FVioStreamableHandle> Handle);
    void WaitForAllAsyncLoads();

private:
    struct FAssetRecord {
        FVioPrimaryAssetId PrimaryId;
        std::function<UObject*()> LoaderFn;
        UObject* LoadedObject = nullptr;
        int32 RefCount = 0;
    };

    struct FAsyncRequest {
        std::shared_ptr<FVioStreamableHandle> Handle;
        std::function<void(std::shared_ptr<FVioStreamableHandle>)> OnComplete;
    };

    void EnsureWorkerStartedLocked();
    void WorkerLoop();

    mutable std::mutex Mutex_;
    std::unordered_map<ooovio::Uuid7, FAssetRecord> Assets_;
    std::unordered_map<ooovio::Uuid7, std::shared_ptr<FVioStreamableHandle>> ActiveHandles_;

    std::mutex QueueMutex_;
    std::condition_variable QueueCv_;
    std::condition_variable IdleCv_;
    std::queue<FAsyncRequest> Queue_;
    size_t InFlightCount_ = 0;
    bool bStopping_ = false;
    bool bWorkerStarted_ = false;
    std::thread WorkerThread_;
};

// ============================================================================
// 3. Modular Game Feature Plugins
// ============================================================================

enum class EVioGameFeatureState : uint8 {
    Registered = 0,
    Loaded = 1,
    Active = 2
};

struct FVioGameFeatureSpec {
    ooovio::Uuid7 FeatureId = ooovio::Uuid7::New();
    FString DisplayName;
    std::function<void(UWorld*)> OnActivate;
    std::function<void(UWorld*)> OnDeactivate;
};

class UVioGameFeatureSubsystem : public UWorldSubsystem {
    OOOVIO_DECLARE_CLASS(UVioGameFeatureSubsystem, UWorldSubsystem, VioFramework)
public:
    ooovio::Uuid7 RegisterFeature(const FVioGameFeatureSpec& Spec);
    bool LoadFeature(const ooovio::Uuid7& FeatureId);
    bool ActivateFeature(const ooovio::Uuid7& FeatureId, UWorld* World = nullptr);
    bool DeactivateFeature(const ooovio::Uuid7& FeatureId, UWorld* World = nullptr);
    EVioGameFeatureState GetFeatureState(const ooovio::Uuid7& FeatureId) const;
    bool HasFeature(const ooovio::Uuid7& FeatureId) const;
    size_t GetActiveFeatureCount() const;

private:
    struct FFeatureEntry {
        FVioGameFeatureSpec Spec;
        EVioGameFeatureState State = EVioGameFeatureState::Registered;
    };

    std::unordered_map<ooovio::Uuid7, FFeatureEntry> Features_;
};

// ============================================================================
// 4. Localization
// ============================================================================

struct FVioText {
    ooovio::Uuid7 TableId;
    ooovio::Uuid7 KeyId;
    FString SourceFallback;
};

class UVioLocalizationManager : public UObject {
    OOOVIO_DECLARE_CLASS(UVioLocalizationManager, UObject, VioFramework)
public:
    ooovio::Uuid7 RegisterStringTable(const FString& CultureCode);
    bool AddEntry(const ooovio::Uuid7& TableId,
                  const FString& CultureCode,
                  const ooovio::Uuid7& KeyId,
                  const FString& LocalizedText);

    void SetActiveCulture(const FString& CultureCode);
    FString GetActiveCulture() const { return ActiveCulture_; }

    FString Resolve(const FVioText& Text) const;
    static FString Format(const FString& Pattern, const std::vector<FString>& Args);

private:
    struct FStringTable {
        ooovio::Uuid7 TableId;
        // CultureCode (normalized lowercase) -> (KeyId -> LocalizedText)
        std::unordered_map<std::string, std::unordered_map<ooovio::Uuid7, FString>> EntriesByCulture;
    };

    static std::string NormalizeCulture(const FString& CultureCode);

    FString ActiveCulture_ = FString(TEXT("en"));
    std::unordered_map<ooovio::Uuid7, FStringTable> Tables_;
};

// ============================================================================
// 5. Compressed Integrity-Verified SaveGame
// ============================================================================

class UVioSaveGame : public UObject {
    OOOVIO_DECLARE_CLASS(UVioSaveGame, UObject, VioFramework)
public:
    FString SaveSlotName;
    int32 UserIndex = 0;
    TMap<FName, FString> StringData;
    TMap<FName, double> NumberData;
    std::vector<uint8_t> CustomBlob;
};

enum class EVioSaveFailureStage : uint8_t {
    None = 0,
    Write,
    FlushSync,
    Close,
    Validate,
    Replace
};

struct FVioSaveOptions {
    // When true, calls _commit (Windows) or fsync (POSIX) on the temp file
    // (and best-effort directory fsync on POSIX) before atomic replacement.
    bool bSyncToDisk = true;
    // When true, copies any existing slot file to "<slot>.sav.bak" before commit.
    bool bKeepBackup = false;
};

class UVioSaveGameSystem : public UObject {
    OOOVIO_DECLARE_CLASS(UVioSaveGameSystem, UObject, VioFramework)
public:
    static constexpr uint64_t kMaxSaveFileBytes = 64ull * 1024ull * 1024ull;
    static constexpr uint64_t kMaxSaveRawBytes = 128ull * 1024ull * 1024ull;
    static constexpr uint32_t kMaxSaveEntryCount = 1000000u;

    // Writes to a sibling temp file, flushes/syncs, closes, validates digest from disk,
    // optionally backs up prior save, and atomically replaces the destination slot.
    static bool SaveGameToSlot(const UVioSaveGame* SaveObj,
                               const std::string& Directory,
                               const std::string& SlotName);

    static bool SaveGameToSlot(const UVioSaveGame* SaveObj,
                               const std::string& Directory,
                               const std::string& SlotName,
                               const FVioSaveOptions& Options);

    static UVioSaveGame* LoadGameFromSlot(const std::string& Directory,
                                          const std::string& SlotName,
                                          UClass* ExpectedClass = nullptr);

    static bool DoesSaveGameExist(const std::string& Directory, const std::string& SlotName);
    static bool DeleteGameInSlot(const std::string& Directory, const std::string& SlotName);
    static std::vector<std::string> ListSaveSlots(const std::string& Directory);

    static std::string GetSlotFilePath(const std::string& Directory, const std::string& SlotName);

    static void SetFailureInjectionStageForTesting(EVioSaveFailureStage Stage);
};

// ============================================================================
// 6. Camera Shakes & Modifiers
// ============================================================================

struct FVioOscillator {
    float Amplitude = 0.f;
    float FrequencyHz = 0.f;
    float PhaseOffset = 0.f;
};

class UCameraShakeBase : public UObject {
    OOOVIO_DECLARE_CLASS(UCameraShakeBase, UObject, VioFramework)
public:
    FVioOscillator LocOsc[3]{};
    FVioOscillator RotOsc[3]{};
    FVioOscillator FovOsc{};
    float PerlinStrength = 0.f;
    float Duration = 1.f;
    float BlendInTime = 0.1f;
    float BlendOutTime = 0.25f;
    float Scale = 1.f;
};

struct FVioCameraModifierResult {
    FVector LocationOffset = FVector::ZeroVector;
    FRotator RotationOffset = FRotator::ZeroRotator;
    float FovOffset = 0.f;
    float FadeAlpha = 0.f;
    FLinearColor FadeColor = FLinearColor::Black;
};

class UVioCameraModifierStack : public UObject {
    OOOVIO_DECLARE_CLASS(UVioCameraModifierStack, UObject, VioFramework)
public:
    float TraumaDecayPerSec = 1.5f;
    FVector TraumaMaxLocationOffset = FVector(12.0, 12.0, 12.0);
    FRotator TraumaMaxRotationOffset = FRotator(4.0, 4.0, 6.0);

    ooovio::Uuid7 StartCameraShake(UCameraShakeBase* Shake, float Scale = 1.f);
    bool StopCameraShake(const ooovio::Uuid7& ShakeInstanceId, bool bImmediate = true);
    void StopAllCameraShakes(bool bImmediate = true);

    void AddTrauma(float Amount);
    float GetTrauma() const { return Trauma_; }

    void StartCameraFade(float FromAlpha,
                         float ToAlpha,
                         float Duration,
                         FLinearColor Color = FLinearColor::Black,
                         bool bHoldWhenFinished = false);
    void StopCameraFade();

    void Tick(float Dt);
    FVioCameraModifierResult Evaluate() const;
    size_t GetActiveShakeCount() const { return ActiveShakes_.size(); }

private:
    struct FActiveShake {
        ooovio::Uuid7 InstanceId;
        UCameraShakeBase* Shake = nullptr;
        float InstanceScale = 1.f;
        float Elapsed = 0.f;
        uint32_t Seed = 0;
        bool bStopping = false;
        float StopElapsed = 0.f;
        float StopBlendOut = 0.f;
    };

    struct FFadeState {
        bool bActive = false;
        float FromAlpha = 0.f;
        float ToAlpha = 0.f;
        float Duration = 0.f;
        float Elapsed = 0.f;
        float CurrentAlpha = 0.f;
        FLinearColor Color = FLinearColor::Black;
        bool bHoldWhenFinished = false;
    };

    static float SampleOscillator(const FVioOscillator& Osc, float Time);
    static float SamplePerlin1D(float X, uint32_t Seed);
    static float ComputeShakeEnvelope(const FActiveShake& Active);

    std::vector<FActiveShake> ActiveShakes_;
    float Trauma_ = 0.f;
    float TraumaTime_ = 0.f;
    FFadeState Fade_{};
};
