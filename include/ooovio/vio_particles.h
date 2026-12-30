#pragma once

#include "Engine/World.h"
#include "ooovio/uuid7.h"

#include <cstdint>
#include <vector>

class UStaticMesh;
class UMaterialInterface;
namespace ooovio { class IRHIDevice; }

enum class EVioParticleRenderMode : uint8 {
    Sprite = 0,
    Ribbon = 1,
    Mesh   = 2
};

class UVioParticleEmitter : public UObject {
    OOOVIO_DECLARE_CLASS(UVioParticleEmitter, UObject, VioParticles)
public:
    ooovio::Uuid7 EmitterId;

    int32 MaxParticles = 1024;
    float SpawnRate = 60.0f;            // particles per second
    int32 BurstCount = 0;               // particles spawned in burst
    float BurstTime = 0.0f;             // seconds after activation to trigger burst
    float MinLifetime = 1.0f;
    float MaxLifetime = 2.0f;

    FVector SpawnBoxExtent = FVector::ZeroVector;
    FVector InitialVelocityMin = FVector(0.0, 0.0, 100.0);
    FVector InitialVelocityMax = FVector(0.0, 0.0, 200.0);

    FVector Gravity = FVector(0.0, 0.0, -980.0); // cm/s^2
    float Drag = 0.0f;                           // linear damping (1/s)
    float CurlTurbulenceStrength = 0.0f;         // cm/s^2
    float CurlTurbulenceFrequency = 0.01f;       // 1/cm

    float StartSize = 16.0f;
    float EndSize = 4.0f;
    FLinearColor StartColor = FLinearColor(1.0f, 0.85f, 0.35f, 1.0f);
    FLinearColor EndColor   = FLinearColor(1.0f, 0.20f, 0.05f, 0.0f);

    bool bLocalSpace = false;
    bool bLooping = true;

    EVioParticleRenderMode RenderMode = EVioParticleRenderMode::Sprite;
    float RibbonWidth = 14.0f;
    float SpawnPerUnit = 0.0f;       // distance-based emission (particles per cm traveled)
    bool bScaleSizeBySpeed = false;
    UStaticMesh* MeshAsset = nullptr;
    std::string MeshAssetPath;
    float MeshScale = 1.0f;

    UMaterialInterface* Material = nullptr;
    std::string MaterialPath;
    bool bSoftParticles = true;
    float SoftParticleFadeDistance = 45.0f; // cm
    int32 SubImageCols = 1;
    int32 SubImageRows = 1;

    UVioParticleEmitter() : EmitterId(ooovio::Uuid7::New()) {}
};

class UVioParticleSystem : public UObject {
    OOOVIO_DECLARE_CLASS(UVioParticleSystem, UObject, VioParticles)
public:
    ooovio::Uuid7 SystemId;
    TArray<UVioParticleEmitter*> Emitters;

    UVioParticleSystem() : SystemId(ooovio::Uuid7::New()) {}

    void AddEmitter(UVioParticleEmitter* Emitter) {
        if (Emitter) Emitters.Add(Emitter);
    }
    int32 GetNumEmitters() const { return Emitters.Num(); }
};

// Pre-allocated contiguous Structure-of-Arrays (SoA) particle storage (zero per-tick heap allocations)
struct FVioParticlePoolSoA {
    int32 Capacity = 0;
    int32 ActiveCount = 0;

    std::vector<float> PosX, PosY, PosZ;
    std::vector<float> VelX, VelY, VelZ;
    std::vector<float> Age, Lifetime;
    std::vector<float> Size;
    std::vector<float> ColorR, ColorG, ColorB, ColorA;

    void Allocate(int32 InCapacity);
    void Clear() { ActiveCount = 0; }
    void KillSwapRemove(int32 Index);
};

struct FVioEmitterInstance {
    ooovio::Uuid7 InstanceId;
    UVioParticleEmitter* Emitter = nullptr;
    FVioParticlePoolSoA Pool;
    float SpawnAccumulator = 0.0f;
    float ElapsedTime = 0.0f;
    bool bBurstFired = false;
    FVector LastWorldOrigin = FVector::ZeroVector;
    bool bHasLastWorldOrigin = false;
    uint64_t RngState = 0x9E3779B97F4A7C15ULL;

    FVioEmitterInstance() : InstanceId(ooovio::Uuid7::New()) {}
};

class UVioParticleComponent : public UPrimitiveComponent {
    OOOVIO_DECLARE_CLASS(UVioParticleComponent, UPrimitiveComponent, VioParticles)
public:
    UVioParticleSystem* Asset = nullptr;
    bool bAutoActivate = true;
    bool bIsActive = true;
    bool bUseGpuSimulation = true;
    uint64 GeometryRevision = 0;
    uint64 LastGpuSimulatedCount = 0;

    UVioParticleComponent();

    void SetAsset(UVioParticleSystem* InAsset);
    UVioParticleSystem* GetAsset() const { return Asset; }

    void Activate(bool bReset = false) override;
    void Deactivate() override;
    void ResetSystem();
    bool IsActive() const { return bIsActive; }

    void SpawnBurst(int32 EmitterIndex, int32 Count);
    void TickParticles(float dt);
    bool TickParticlesGPU(ooovio::IRHIDevice* device, float dt);

    int32 GetActiveParticleCount() const;
    int32 GetPoolCapacity(int32 EmitterIndex = 0) const;
    const FVioParticlePoolSoA* GetEmitterPool(int32 EmitterIndex = 0) const;

    void BuildBillboardGeometry(const FVector& camRight, const FVector& camUp,
                                std::vector<FVector3f>& outPos,
                                std::vector<FColor>& outCol,
                                std::vector<uint32>& outIdx) const;

    void BuildRibbonGeometry(const FVector& camPos,
                             std::vector<FVector3f>& outPos,
                             std::vector<FColor>& outCol,
                             std::vector<uint32>& outIdx) const;

    void CollectMeshInstances(std::vector<std::pair<UStaticMesh*, std::vector<FTransform>>>& outBatches) const;

private:
    void RebuildInstances();
    void SpawnParticlesIntoInstance(FVioEmitterInstance& Inst, int32 Count, const FVector& WorldOrigin);

    std::vector<FVioEmitterInstance> Instances_;
};
