#pragma once

#include "CoreMinimal.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "ooovio/job_system.h"
#include "ooovio/uuid7.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

// ============================================================================
// Archetype SoA Mass ECS (FVioMassEntityManager)
// ============================================================================

struct FMassArchetypeMask {
    static constexpr uint32_t None      = 0u;
    static constexpr uint32_t Transform = 1u << 0;
    static constexpr uint32_t Velocity  = 1u << 1;
    static constexpr uint32_t Avoidance = 1u << 2;
    static constexpr uint32_t Goal      = 1u << 3;
    static constexpr uint32_t LOD       = 1u << 4;
    static constexpr uint32_t Custom    = 1u << 5;
};

struct FMassChunk {
    static constexpr uint32_t kCapacity = 256;

    ooovio::Uuid7 ChunkId;
    uint32_t ArchetypeMask = 0;
    uint32_t Count = 0;

    // Contiguous Structure-of-Arrays (SoA) columns
    std::vector<ooovio::Uuid7> EntityIds;

    // Transform fragment
    std::vector<float> PosX;
    std::vector<float> PosY;
    std::vector<float> PosZ;
    std::vector<float> Yaw;
    std::vector<float> Scale;

    // Velocity fragment
    std::vector<float> VelX;
    std::vector<float> VelY;
    std::vector<float> VelZ;

    // Avoidance fragment
    std::vector<float> Radius;
    std::vector<float> MaxSpeed;

    // Goal fragment
    std::vector<float> GoalX;
    std::vector<float> GoalY;
    std::vector<float> GoalZ;

    // LOD & Custom fragments
    std::vector<uint8_t> LodLevel;
    std::vector<uint32_t> TagMask;
    std::vector<float> CustomValue;

    explicit FMassChunk(uint32_t InArchetypeMask = 0);

    bool IsFull() const { return Count >= kCapacity; }
    bool IsEmpty() const { return Count == 0; }
    uint32_t PushDefault(const ooovio::Uuid7& EntityId);
    ooovio::Uuid7 SwapRemoveRow(uint32_t RowIndex);
};

struct FMassEntityHandle {
    ooovio::Uuid7 EntityId;
    uint32_t ArchetypeIndex = 0;
    uint32_t ChunkIndex = 0;
    uint32_t RowIndex = 0;

    bool IsValid() const { return EntityId.IsValid(); }
};

class FVioMassEntityManager {
public:
    ooovio::Uuid7 ManagerId;

    FVioMassEntityManager() : ManagerId(ooovio::Uuid7::New()) {}

    void SpawnEntities(size_t Count,
                       uint32_t ArchetypeMask,
                       std::vector<ooovio::Uuid7>* OutIds = nullptr);

    bool DestroyEntity(const ooovio::Uuid7& EntityId);

    bool GetEntityHandle(const ooovio::Uuid7& EntityId, FMassEntityHandle& OutHandle) const;
    bool HasEntity(const ooovio::Uuid7& EntityId) const;

    bool SetEntityTransform(const ooovio::Uuid7& EntityId,
                            const FVector& Pos,
                            float Yaw = 0.0f,
                            float Scale = 1.0f);
    bool GetEntityTransform(const ooovio::Uuid7& EntityId,
                            FVector& OutPos,
                            float* OutYaw = nullptr,
                            float* OutScale = nullptr) const;

    bool SetEntityVelocity(const ooovio::Uuid7& EntityId, const FVector& Vel);
    bool GetEntityVelocity(const ooovio::Uuid7& EntityId, FVector& OutVel) const;

    bool SetEntityGoal(const ooovio::Uuid7& EntityId, const FVector& Goal);
    bool SetEntityAvoidance(const ooovio::Uuid7& EntityId, float RadiusCm, float MaxSpeedCmS);
    bool SetEntityTagMask(const ooovio::Uuid7& EntityId, uint32_t TagMask);

    void RebuildSpatialHash(float CellSizeCm);
    void QueryRadius(const FVector& Center,
                     float RadiusCm,
                     std::vector<ooovio::Uuid7>& OutIds) const;

    void AddProcessor(const ooovio::Uuid7& ProcessorId,
                      uint32_t RequiredMask,
                      std::function<void(FMassChunk&, float Dt)> Fn);
    bool RemoveProcessor(const ooovio::Uuid7& ProcessorId);

    void Tick(float Dt);

    ooovio::Uuid7 AddDefaultMovementProcessor();
    ooovio::Uuid7 AddDefaultAvoidanceProcessor(float CellSizeCm = 200.0f);

    void SyncToInstancedMesh(UInstancedStaticMeshComponent* ISM, uint32_t ArchetypeMask) const;

    size_t GetEntityCount() const { return EntityLookup_.size(); }
    size_t GetArchetypeCount() const { return Archetypes_.size(); }
    size_t GetChunkCount(uint32_t ArchetypeIndex) const;
    FMassChunk* GetChunk(uint32_t ArchetypeIndex, uint32_t ChunkIndex);
    const FMassChunk* GetChunk(uint32_t ArchetypeIndex, uint32_t ChunkIndex) const;

    void ForEachChunk(uint32_t RequiredMask, const std::function<void(FMassChunk&)>& Fn);

private:
    struct FArchetype {
        ooovio::Uuid7 ArchetypeId;
        uint32_t Mask = 0;
        std::vector<FMassChunk> Chunks;

        explicit FArchetype(uint32_t InMask)
            : ArchetypeId(ooovio::Uuid7::New()), Mask(InMask) {}
    };

    struct FProcessorEntry {
        ooovio::Uuid7 ProcessorId;
        uint32_t RequiredMask = 0;
        std::function<void(FMassChunk&, float)> Fn;
        std::function<void()> PreTickFn;
    };

    struct FSpatialEntry {
        ooovio::Uuid7 EntityId;
        float X = 0.0f;
        float Y = 0.0f;
        float Z = 0.0f;
        float Radius = 40.0f;
    };

    static int64_t PackCellKey(int32_t CX, int32_t CY);
    uint32_t GetOrCreateArchetype(uint32_t ArchetypeMask);

    std::vector<FArchetype> Archetypes_;
    std::unordered_map<uint32_t, uint32_t> MaskToArchetypeIndex_;
    std::unordered_map<ooovio::Uuid7, FMassEntityHandle> EntityLookup_;
    std::vector<FProcessorEntry> Processors_;

    float SpatialCellSizeCm_ = 200.0f;
    std::unordered_map<int64_t, std::vector<FSpatialEntry>> SpatialGrid_;
};
