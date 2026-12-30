#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_cloth_fracture.h"
#include "ooovio/vio_joints.h"
#include "ue/CoreMinimal.h"
#include "ue/Engine/World.h"
#include "ue/ProceduralMeshComponent.h"

#include <cstdint>
#include <vector>

// ============================================================================
// Physical Material & Surface Properties
// ============================================================================

enum class EVioSurfaceType : uint8 {
    Default  = 0,
    Concrete = 1,
    Wood     = 2,
    Metal    = 3,
    Grass    = 4,
    Sand     = 5,
    Water    = 6,
    Ice      = 7,
    Flesh    = 8,
    Glass    = 9,
    Foliage  = 10
};

class UPhysicalMaterial : public UObject {
    OOOVIO_DECLARE_CLASS(UPhysicalMaterial, UObject, Engine)
public:
    ooovio::Uuid7 MaterialId;
    float Friction = 0.7f;
    float StaticFriction = 0.8f;
    float Restitution = 0.3f;
    float DensityKgM3 = 1000.0f;
    EVioSurfaceType SurfaceType = EVioSurfaceType::Default;

    UPhysicalMaterial() : MaterialId(ooovio::Uuid7::New()) {}

    static float CombineFriction(const UPhysicalMaterial* A, const UPhysicalMaterial* B);
    static float CombineRestitution(const UPhysicalMaterial* A, const UPhysicalMaterial* B);
};

// ============================================================================
// Procedural Mesh Cloth Component (XPBD Cloth -> Renderable Mesh Section 0)
// ============================================================================

class UVioClothComponent : public UProceduralMeshComponent {
    OOOVIO_DECLARE_CLASS(UVioClothComponent, UProceduralMeshComponent, Engine)
public:
    ooovio::Uuid7 ClothComponentId;
    ooovio::FVioClothSim Sim;

    UVioClothComponent() : ClothComponentId(ooovio::Uuid7::New()) {}

    void InitClothGrid(int Nx, int Ny, double SpacingCm, bool bPinTopRow = true);
    void SetWind(const FVector& Wind);
    void SetPin(size_t Index, bool bPinned);
    ooovio::Uuid7 AddSphereCollider(const FVector& Center, double Radius);
    ooovio::Uuid7 AddCapsuleCollider(const FVector& P0, const FVector& P1, double Radius);
    void TickCloth(float Dt, UWorld* World = nullptr);
    void SyncMeshSectionFromSim();

    virtual void GetMeshId(FString& OutMeshId) override {
        OutMeshId = FString::Printf(TEXT("VioCloth_%s_%dx%d"),
                                    ClothComponentId.ToString().c_str(),
                                    Sim.GridWidth(), Sim.GridHeight());
    }

private:
    void ComputeSmoothNormalsAndTangents(const std::vector<FVector>& WorldPositions,
                                         const FTransform& ComponentXf,
                                         TArray<FVector>& OutLocalPositions,
                                         TArray<FVector>& OutLocalNormals,
                                         TArray<FProcMeshTangent>& OutTangents) const;

    TArray<FVector2D> CachedUVs_;
    TArray<FColor> CachedColors_;
};

// ============================================================================
// Voronoi Fractured Destructible Component (Articulated Rigid-Body Debris)
// ============================================================================

struct FVioDestructibleChunkState {
    ooovio::Uuid7 ChunkId;
    ooovio::FVioFractureChunk LocalChunk;
    ooovio::Uuid7 RigidBodyId;
    bool bDetached = false;
    bool bExpired = false;
    float AccumulatedDamage = 0.f;
    float DebrisAge = 0.f;
    FTransform CurrentLocalTransform = FTransform::Identity;
    std::vector<size_t> NeighborChunkIndices;

    // Rest-pose faceted render buffers for crisp debris transform updates
    TArray<FVector> RestVertices;
    TArray<FVector> RestNormals;
    TArray<FVector2D> RestUVs;
    TArray<FColor> RestColors;
    TArray<FProcMeshTangent> RestTangents;

    FVioDestructibleChunkState() : ChunkId(ooovio::Uuid7::New()) {}
};

class UVioDestructibleComponent : public UProceduralMeshComponent {
    OOOVIO_DECLARE_CLASS(UVioDestructibleComponent, UProceduralMeshComponent, Engine)
public:
    ooovio::Uuid7 DestructibleId;
    std::vector<FVioDestructibleChunkState> Chunks;
    float DamageThreshold = 50.0f;
    float DebrisLifetimeSeconds = 12.0f;
    float ChunkDensity = 0.002f; // kg / cm^3

    UVioDestructibleComponent() : DestructibleId(ooovio::Uuid7::New()) {}

    void BuildFracturedBox(const FVector& HalfExtentsCm,
                           int NumCells,
                           uint32_t Seed = 1337u,
                           UMaterialInterface* Material = nullptr);

    void ApplyPointDamage(const FVector& WorldPos,
                          float Damage,
                          float ImpulseStrength,
                          UWorld* World);

    void ApplyRadialDamage(const FVector& Origin,
                           float RadiusCm,
                           float BaseDamage,
                           float ImpulseStrength,
                           UWorld* World);

    void TickDestructible(float Dt, UWorld* World);

    int32 GetDetachedChunkCount() const;
    int32 GetTotalChunkCount() const { return static_cast<int32>(Chunks.size()); }

    FVioDestructibleChunkState* FindChunkById(const ooovio::Uuid7& Id);
    const FVioDestructibleChunkState* FindChunkById(const ooovio::Uuid7& Id) const;

    virtual void GetMeshId(FString& OutMeshId) override {
        OutMeshId = FString::Printf(TEXT("VioDestructible_%s_%d"),
                                    DestructibleId.ToString().c_str(),
                                    GetTotalChunkCount());
    }

private:
    void DetachChunk(size_t ChunkIndex,
                     const FVector& ImpulseWorld,
                     const FVector& ImpulsePointWorld,
                     bool bApplyAtCenter,
                     UWorld* World);
};

// ============================================================================
// Gerstner Wave + 2D Shallow-Water Ripple Water Body Component
// ============================================================================

struct FVioGerstnerWave {
    ooovio::Uuid7 WaveId;
    FVector2D Direction = FVector2D(1.0, 0.0);
    float AmplitudeCm = 12.0f;
    float WavelengthCm = 600.0f;
    float Steepness = 0.35f;
    float Speed = 1.0f;

    FVioGerstnerWave() : WaveId(ooovio::Uuid7::New()) {}
    FVioGerstnerWave(const FVector2D& InDir,
                     float InAmpCm,
                     float InWavelengthCm,
                     float InSteepness,
                     float InSpeed = 1.0f)
        : WaveId(ooovio::Uuid7::New()),
          Direction(InDir),
          AmplitudeCm(InAmpCm),
          WavelengthCm(InWavelengthCm),
          Steepness(InSteepness),
          Speed(InSpeed) {}
};

class UVioWaterBodyComponent : public UProceduralMeshComponent {
    OOOVIO_DECLARE_CLASS(UVioWaterBodyComponent, UProceduralMeshComponent, Engine)
public:
    ooovio::Uuid7 WaterBodyId;
    TArray<FVioGerstnerWave> Waves;

    int32 GridNx = 0;
    int32 GridNy = 0;
    float CellSizeCm = 100.0f;
    std::vector<float> PrevHeight;
    std::vector<float> CurrHeight;
    float WaveSpeedCmPerSec = 180.0f;
    float RippleDamping = 0.85f;
    float MaxRippleAmplitudeCm = 150.0f;
    double WaveTime = 0.0;

    UVioWaterBodyComponent();

    void InitWaterSurface(int Nx, int Ny, float InCellSizeCm);
    void AddSplashImpulse(const FVector& WorldPos, float RadiusCm, float StrengthCm);
    void SampleWaterHeightAndNormal(const FVector& WorldXY,
                                    double& OutHeightZ,
                                    FVector& OutNormal) const;
    void TickWater(float Dt);

    virtual void GetMeshId(FString& OutMeshId) override {
        OutMeshId = FString::Printf(TEXT("VioWater_%s_%dx%d"),
                                    WaterBodyId.ToString().c_str(),
                                    GridNx, GridNy);
    }

private:
    void EvaluateGerstnerLocal(double LocalX,
                               double LocalY,
                               FVector& OutDisplacement,
                               FVector& OutNormal) const;
    double SampleRippleLocalBilinear(double LocalX, double LocalY) const;
    double EvaluateTotalLocalHeight(double LocalX, double LocalY) const;
    void RebuildWaterMesh(bool bCreateSection);

    std::vector<float> NextHeight_;
    TArray<FVector2D> CachedUVs_;
    TArray<FColor> CachedColors_;
    TArray<int32> CachedTriangles_;
};

// ============================================================================
// Pontoon-Based Archimedes Buoyancy Component
// ============================================================================

struct FVioBuoyancyPontoon {
    ooovio::Uuid7 PontoonId;
    FVector LocalOffset = FVector::ZeroVector;
    float RadiusCm = 40.f;
    float BuoyancyCoefficient = 1.0f;

    FVioBuoyancyPontoon() : PontoonId(ooovio::Uuid7::New()) {}
    FVioBuoyancyPontoon(const FVector& InOffset,
                        float InRadiusCm = 40.f,
                        float InCoeff = 1.0f)
        : PontoonId(ooovio::Uuid7::New()),
          LocalOffset(InOffset),
          RadiusCm(InRadiusCm),
          BuoyancyCoefficient(InCoeff) {}
};

class UVioBuoyancyComponent : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UVioBuoyancyComponent, UActorComponent, Engine)
public:
    ooovio::Uuid7 BuoyancyId;
    TArray<FVioBuoyancyPontoon> Pontoons;
    float WaterDensity = 1.0f; // g / cm^3 (1.0 = fresh water = 1000 kg / m^3)
    float LinearDrag = 1.8f;
    float AngularDrag = 1.2f;
    float GravityZ = -980.0f;
    float Mass = 100.0f;

    FVector Velocity = FVector::ZeroVector;
    FVector AngularVelocity = FVector::ZeroVector;
    ooovio::Uuid7 LinkedRigidBodyId;

    UVioBuoyancyComponent() : BuoyancyId(ooovio::Uuid7::New()) {}

    ooovio::Uuid7 AddPontoon(const FVector& LocalOffset,
                             float RadiusCm = 40.f,
                             float BuoyancyCoefficient = 1.0f);
    FVioBuoyancyPontoon* FindPontoonById(const ooovio::Uuid7& Id);
    const FVioBuoyancyPontoon* FindPontoonById(const ooovio::Uuid7& Id) const;

    void TickBuoyancy(float Dt,
                      const UVioWaterBodyComponent* WaterBody,
                      UWorld* World = nullptr);
};
