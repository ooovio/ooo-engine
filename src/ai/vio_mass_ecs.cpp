#include "ooovio/vio_mass_ecs.h"

#include <algorithm>
#include <cmath>

// ============================================================================
// FMassChunk
// ============================================================================

FMassChunk::FMassChunk(uint32_t InArchetypeMask)
    : ChunkId(ooovio::Uuid7::New()), ArchetypeMask(InArchetypeMask), Count(0) {
    EntityIds.reserve(kCapacity);
    PosX.reserve(kCapacity);
    PosY.reserve(kCapacity);
    PosZ.reserve(kCapacity);
    Yaw.reserve(kCapacity);
    Scale.reserve(kCapacity);
    VelX.reserve(kCapacity);
    VelY.reserve(kCapacity);
    VelZ.reserve(kCapacity);
    Radius.reserve(kCapacity);
    MaxSpeed.reserve(kCapacity);
    GoalX.reserve(kCapacity);
    GoalY.reserve(kCapacity);
    GoalZ.reserve(kCapacity);
    LodLevel.reserve(kCapacity);
    TagMask.reserve(kCapacity);
    CustomValue.reserve(kCapacity);
}

uint32_t FMassChunk::PushDefault(const ooovio::Uuid7& EntityId) {
    const uint32_t row = Count;
    EntityIds.push_back(EntityId);
    PosX.push_back(0.0f);
    PosY.push_back(0.0f);
    PosZ.push_back(0.0f);
    Yaw.push_back(0.0f);
    Scale.push_back(1.0f);
    VelX.push_back(0.0f);
    VelY.push_back(0.0f);
    VelZ.push_back(0.0f);
    Radius.push_back(40.0f);
    MaxSpeed.push_back(300.0f);
    GoalX.push_back(0.0f);
    GoalY.push_back(0.0f);
    GoalZ.push_back(0.0f);
    LodLevel.push_back(0u);
    TagMask.push_back(0u);
    CustomValue.push_back(0.0f);
    ++Count;
    return row;
}

ooovio::Uuid7 FMassChunk::SwapRemoveRow(uint32_t RowIndex) {
    if (Count == 0 || RowIndex >= Count) {
        return ooovio::Uuid7::Nil();
    }
    const uint32_t last = Count - 1;
    ooovio::Uuid7 moved_id = ooovio::Uuid7::Nil();

    if (RowIndex != last) {
        moved_id = EntityIds[last];
        EntityIds[RowIndex] = EntityIds[last];
        PosX[RowIndex] = PosX[last];
        PosY[RowIndex] = PosY[last];
        PosZ[RowIndex] = PosZ[last];
        Yaw[RowIndex] = Yaw[last];
        Scale[RowIndex] = Scale[last];
        VelX[RowIndex] = VelX[last];
        VelY[RowIndex] = VelY[last];
        VelZ[RowIndex] = VelZ[last];
        Radius[RowIndex] = Radius[last];
        MaxSpeed[RowIndex] = MaxSpeed[last];
        GoalX[RowIndex] = GoalX[last];
        GoalY[RowIndex] = GoalY[last];
        GoalZ[RowIndex] = GoalZ[last];
        LodLevel[RowIndex] = LodLevel[last];
        TagMask[RowIndex] = TagMask[last];
        CustomValue[RowIndex] = CustomValue[last];
    }

    EntityIds.pop_back();
    PosX.pop_back();
    PosY.pop_back();
    PosZ.pop_back();
    Yaw.pop_back();
    Scale.pop_back();
    VelX.pop_back();
    VelY.pop_back();
    VelZ.pop_back();
    Radius.pop_back();
    MaxSpeed.pop_back();
    GoalX.pop_back();
    GoalY.pop_back();
    GoalZ.pop_back();
    LodLevel.pop_back();
    TagMask.pop_back();
    CustomValue.pop_back();
    --Count;

    return moved_id;
}

// ============================================================================
// FVioMassEntityManager
// ============================================================================

int64_t FVioMassEntityManager::PackCellKey(int32_t CX, int32_t CY) {
    return (static_cast<int64_t>(CX) << 32) | static_cast<int64_t>(static_cast<uint32_t>(CY));
}

uint32_t FVioMassEntityManager::GetOrCreateArchetype(uint32_t ArchetypeMask) {
    auto it = MaskToArchetypeIndex_.find(ArchetypeMask);
    if (it != MaskToArchetypeIndex_.end()) {
        return it->second;
    }
    const uint32_t idx = static_cast<uint32_t>(Archetypes_.size());
    Archetypes_.emplace_back(ArchetypeMask);
    MaskToArchetypeIndex_[ArchetypeMask] = idx;
    return idx;
}

void FVioMassEntityManager::SpawnEntities(size_t Count,
                                          uint32_t ArchetypeMask,
                                          std::vector<ooovio::Uuid7>* OutIds) {
    if (Count == 0) return;

    const uint32_t arch_idx = GetOrCreateArchetype(ArchetypeMask);
    FArchetype& arch = Archetypes_[arch_idx];

    if (OutIds) {
        OutIds->reserve(OutIds->size() + Count);
    }
    EntityLookup_.reserve(EntityLookup_.size() + Count);

    size_t remaining = Count;
    uint32_t search_chunk = 0;

    while (remaining > 0) {
        // Find an existing non-full chunk
        while (search_chunk < arch.Chunks.size() && arch.Chunks[search_chunk].IsFull()) {
            ++search_chunk;
        }
        if (search_chunk == arch.Chunks.size()) {
            arch.Chunks.emplace_back(ArchetypeMask);
        }

        FMassChunk& chunk = arch.Chunks[search_chunk];
        const size_t free_slots = static_cast<size_t>(FMassChunk::kCapacity - chunk.Count);
        const size_t batch = std::min(remaining, free_slots);

        for (size_t i = 0; i < batch; ++i) {
            const ooovio::Uuid7 id = ooovio::Uuid7::New();
            const uint32_t row = chunk.PushDefault(id);

            FMassEntityHandle handle;
            handle.EntityId = id;
            handle.ArchetypeIndex = arch_idx;
            handle.ChunkIndex = search_chunk;
            handle.RowIndex = row;
            EntityLookup_[id] = handle;

            if (OutIds) {
                OutIds->push_back(id);
            }
        }

        remaining -= batch;
    }
}

bool FVioMassEntityManager::DestroyEntity(const ooovio::Uuid7& EntityId) {
    auto it = EntityLookup_.find(EntityId);
    if (it == EntityLookup_.end()) {
        return false;
    }

    const FMassEntityHandle handle = it->second;
    FMassChunk& chunk = Archetypes_[handle.ArchetypeIndex].Chunks[handle.ChunkIndex];
    const ooovio::Uuid7 moved_id = chunk.SwapRemoveRow(handle.RowIndex);

    EntityLookup_.erase(it);
    if (moved_id.IsValid()) {
        auto mit = EntityLookup_.find(moved_id);
        if (mit != EntityLookup_.end()) {
            mit->second.RowIndex = handle.RowIndex;
        }
    }
    return true;
}

bool FVioMassEntityManager::GetEntityHandle(const ooovio::Uuid7& EntityId, FMassEntityHandle& OutHandle) const {
    auto it = EntityLookup_.find(EntityId);
    if (it == EntityLookup_.end()) return false;
    OutHandle = it->second;
    return true;
}

bool FVioMassEntityManager::HasEntity(const ooovio::Uuid7& EntityId) const {
    return EntityLookup_.find(EntityId) != EntityLookup_.end();
}

bool FVioMassEntityManager::SetEntityTransform(const ooovio::Uuid7& EntityId,
                                               const FVector& Pos,
                                               float Yaw,
                                               float Scale) {
    auto it = EntityLookup_.find(EntityId);
    if (it == EntityLookup_.end()) return false;
    const auto& h = it->second;
    FMassChunk& c = Archetypes_[h.ArchetypeIndex].Chunks[h.ChunkIndex];
    c.PosX[h.RowIndex] = static_cast<float>(Pos.X);
    c.PosY[h.RowIndex] = static_cast<float>(Pos.Y);
    c.PosZ[h.RowIndex] = static_cast<float>(Pos.Z);
    c.Yaw[h.RowIndex] = Yaw;
    c.Scale[h.RowIndex] = Scale;
    return true;
}

bool FVioMassEntityManager::GetEntityTransform(const ooovio::Uuid7& EntityId,
                                               FVector& OutPos,
                                               float* OutYaw,
                                               float* OutScale) const {
    auto it = EntityLookup_.find(EntityId);
    if (it == EntityLookup_.end()) return false;
    const auto& h = it->second;
    const FMassChunk& c = Archetypes_[h.ArchetypeIndex].Chunks[h.ChunkIndex];
    OutPos = FVector(c.PosX[h.RowIndex], c.PosY[h.RowIndex], c.PosZ[h.RowIndex]);
    if (OutYaw) *OutYaw = c.Yaw[h.RowIndex];
    if (OutScale) *OutScale = c.Scale[h.RowIndex];
    return true;
}

bool FVioMassEntityManager::SetEntityVelocity(const ooovio::Uuid7& EntityId, const FVector& Vel) {
    auto it = EntityLookup_.find(EntityId);
    if (it == EntityLookup_.end()) return false;
    const auto& h = it->second;
    FMassChunk& c = Archetypes_[h.ArchetypeIndex].Chunks[h.ChunkIndex];
    c.VelX[h.RowIndex] = static_cast<float>(Vel.X);
    c.VelY[h.RowIndex] = static_cast<float>(Vel.Y);
    c.VelZ[h.RowIndex] = static_cast<float>(Vel.Z);
    return true;
}

bool FVioMassEntityManager::GetEntityVelocity(const ooovio::Uuid7& EntityId, FVector& OutVel) const {
    auto it = EntityLookup_.find(EntityId);
    if (it == EntityLookup_.end()) return false;
    const auto& h = it->second;
    const FMassChunk& c = Archetypes_[h.ArchetypeIndex].Chunks[h.ChunkIndex];
    OutVel = FVector(c.VelX[h.RowIndex], c.VelY[h.RowIndex], c.VelZ[h.RowIndex]);
    return true;
}

bool FVioMassEntityManager::SetEntityGoal(const ooovio::Uuid7& EntityId, const FVector& Goal) {
    auto it = EntityLookup_.find(EntityId);
    if (it == EntityLookup_.end()) return false;
    const auto& h = it->second;
    FMassChunk& c = Archetypes_[h.ArchetypeIndex].Chunks[h.ChunkIndex];
    c.GoalX[h.RowIndex] = static_cast<float>(Goal.X);
    c.GoalY[h.RowIndex] = static_cast<float>(Goal.Y);
    c.GoalZ[h.RowIndex] = static_cast<float>(Goal.Z);
    return true;
}

bool FVioMassEntityManager::SetEntityAvoidance(const ooovio::Uuid7& EntityId,
                                               float RadiusCm,
                                               float MaxSpeedCmS) {
    auto it = EntityLookup_.find(EntityId);
    if (it == EntityLookup_.end()) return false;
    const auto& h = it->second;
    FMassChunk& c = Archetypes_[h.ArchetypeIndex].Chunks[h.ChunkIndex];
    c.Radius[h.RowIndex] = RadiusCm;
    c.MaxSpeed[h.RowIndex] = MaxSpeedCmS;
    return true;
}

bool FVioMassEntityManager::SetEntityTagMask(const ooovio::Uuid7& EntityId, uint32_t TagMask) {
    auto it = EntityLookup_.find(EntityId);
    if (it == EntityLookup_.end()) return false;
    const auto& h = it->second;
    FMassChunk& c = Archetypes_[h.ArchetypeIndex].Chunks[h.ChunkIndex];
    c.TagMask[h.RowIndex] = TagMask;
    return true;
}

void FVioMassEntityManager::RebuildSpatialHash(float CellSizeCm) {
    SpatialCellSizeCm_ = std::max(1.0f, CellSizeCm);
    SpatialGrid_.clear();

    const float inv_cell = 1.0f / SpatialCellSizeCm_;
    for (const auto& arch : Archetypes_) {
        if ((arch.Mask & FMassArchetypeMask::Transform) == 0u) {
            continue;
        }
        for (const auto& chunk : arch.Chunks) {
            for (uint32_t i = 0; i < chunk.Count; ++i) {
                const float x = chunk.PosX[i];
                const float y = chunk.PosY[i];
                const float z = chunk.PosZ[i];
                const int32_t cx = static_cast<int32_t>(std::floor(x * inv_cell));
                const int32_t cy = static_cast<int32_t>(std::floor(y * inv_cell));
                SpatialGrid_[PackCellKey(cx, cy)].push_back(
                    FSpatialEntry{chunk.EntityIds[i], x, y, z, chunk.Radius[i]});
            }
        }
    }
}

void FVioMassEntityManager::QueryRadius(const FVector& Center,
                                        float RadiusCm,
                                        std::vector<ooovio::Uuid7>& OutIds) const {
    OutIds.clear();
    if (RadiusCm < 0.0f || SpatialGrid_.empty()) {
        return;
    }

    const float inv_cell = 1.0f / std::max(1.0f, SpatialCellSizeCm_);
    const float cx_f = static_cast<float>(Center.X);
    const float cy_f = static_cast<float>(Center.Y);
    const float cz_f = static_cast<float>(Center.Z);
    const float r2 = RadiusCm * RadiusCm;

    const int32_t min_cx = static_cast<int32_t>(std::floor((cx_f - RadiusCm) * inv_cell));
    const int32_t max_cx = static_cast<int32_t>(std::floor((cx_f + RadiusCm) * inv_cell));
    const int32_t min_cy = static_cast<int32_t>(std::floor((cy_f - RadiusCm) * inv_cell));
    const int32_t max_cy = static_cast<int32_t>(std::floor((cy_f + RadiusCm) * inv_cell));

    for (int32_t cy = min_cy; cy <= max_cy; ++cy) {
        for (int32_t cx = min_cx; cx <= max_cx; ++cx) {
            auto it = SpatialGrid_.find(PackCellKey(cx, cy));
            if (it == SpatialGrid_.end()) continue;
            for (const auto& entry : it->second) {
                const float dx = entry.X - cx_f;
                const float dy = entry.Y - cy_f;
                const float dz = entry.Z - cz_f;
                if (dx * dx + dy * dy + dz * dz <= r2) {
                    OutIds.push_back(entry.EntityId);
                }
            }
        }
    }
}

void FVioMassEntityManager::AddProcessor(const ooovio::Uuid7& ProcessorId,
                                         uint32_t RequiredMask,
                                         std::function<void(FMassChunk&, float Dt)> Fn) {
    FProcessorEntry entry;
    entry.ProcessorId = ProcessorId.IsValid() ? ProcessorId : ooovio::Uuid7::New();
    entry.RequiredMask = RequiredMask;
    entry.Fn = std::move(Fn);
    Processors_.push_back(std::move(entry));
}

bool FVioMassEntityManager::RemoveProcessor(const ooovio::Uuid7& ProcessorId) {
    auto it = std::remove_if(Processors_.begin(), Processors_.end(), [&](const FProcessorEntry& p) {
        return p.ProcessorId == ProcessorId;
    });
    if (it == Processors_.end()) return false;
    Processors_.erase(it, Processors_.end());
    return true;
}

void FVioMassEntityManager::Tick(float Dt) {
    if (Dt <= 0.0f) return;

    std::vector<FMassChunk*> matching_chunks;
    for (const auto& proc : Processors_) {
        if (proc.PreTickFn) {
            proc.PreTickFn();
        }
        if (!proc.Fn) continue;

        matching_chunks.clear();
        for (auto& arch : Archetypes_) {
            if ((arch.Mask & proc.RequiredMask) != proc.RequiredMask) {
                continue;
            }
            for (auto& chunk : arch.Chunks) {
                if (!chunk.IsEmpty()) {
                    matching_chunks.push_back(&chunk);
                }
            }
        }

        if (matching_chunks.empty()) {
            continue;
        }

        ooovio::JobSystem::Get().ParallelFor(
            matching_chunks.size(),
            1,
            [&](size_t begin, size_t end) {
                for (size_t idx = begin; idx < end; ++idx) {
                    proc.Fn(*matching_chunks[idx], Dt);
                }
            });
    }
}

ooovio::Uuid7 FVioMassEntityManager::AddDefaultMovementProcessor() {
    const ooovio::Uuid7 proc_id = ooovio::Uuid7::New();
    AddProcessor(
        proc_id,
        FMassArchetypeMask::Transform | FMassArchetypeMask::Velocity,
        [](FMassChunk& chunk, float dt) {
            const bool has_goal = (chunk.ArchetypeMask & FMassArchetypeMask::Goal) != 0u;
            const bool has_avoid = (chunk.ArchetypeMask & FMassArchetypeMask::Avoidance) != 0u;
            constexpr float kRadToDeg = static_cast<float>(180.0 / PI);

            for (uint32_t i = 0; i < chunk.Count; ++i) {
                if (has_goal) {
                    const float gx = chunk.GoalX[i] - chunk.PosX[i];
                    const float gy = chunk.GoalY[i] - chunk.PosY[i];
                    const float gz = chunk.GoalZ[i] - chunk.PosZ[i];
                    const float dist_sq = gx * gx + gy * gy + gz * gz;
                    if (dist_sq > 25.0f) {
                        const float dist = std::sqrt(dist_sq);
                        const float speed = has_avoid ? std::max(0.0f, chunk.MaxSpeed[i]) : 300.0f;
                        const float inv = speed / dist;
                        chunk.VelX[i] = gx * inv;
                        chunk.VelY[i] = gy * inv;
                        chunk.VelZ[i] = gz * inv;
                    } else {
                        chunk.VelX[i] = 0.0f;
                        chunk.VelY[i] = 0.0f;
                        chunk.VelZ[i] = 0.0f;
                    }
                } else if (has_avoid && chunk.MaxSpeed[i] > 0.0f) {
                    const float vx = chunk.VelX[i];
                    const float vy = chunk.VelY[i];
                    const float vz = chunk.VelZ[i];
                    const float sp2 = vx * vx + vy * vy + vz * vz;
                    const float ms = chunk.MaxSpeed[i];
                    if (sp2 > ms * ms) {
                        const float scale = ms / std::sqrt(sp2);
                        chunk.VelX[i] *= scale;
                        chunk.VelY[i] *= scale;
                        chunk.VelZ[i] *= scale;
                    }
                }

                chunk.PosX[i] += chunk.VelX[i] * dt;
                chunk.PosY[i] += chunk.VelY[i] * dt;
                chunk.PosZ[i] += chunk.VelZ[i] * dt;

                const float speed2d_sq = chunk.VelX[i] * chunk.VelX[i] + chunk.VelY[i] * chunk.VelY[i];
                if (speed2d_sq > 1e-4f) {
                    chunk.Yaw[i] = std::atan2(chunk.VelY[i], chunk.VelX[i]) * kRadToDeg;
                }
            }
        });
    return proc_id;
}

ooovio::Uuid7 FVioMassEntityManager::AddDefaultAvoidanceProcessor(float CellSizeCm) {
    const ooovio::Uuid7 proc_id = ooovio::Uuid7::New();
    const float cell_size = std::max(10.0f, CellSizeCm);

    FProcessorEntry entry;
    entry.ProcessorId = proc_id;
    entry.RequiredMask = FMassArchetypeMask::Transform | FMassArchetypeMask::Velocity | FMassArchetypeMask::Avoidance;
    entry.PreTickFn = [this, cell_size]() {
        this->RebuildSpatialHash(cell_size);
    };
    entry.Fn = [this](FMassChunk& chunk, float dt) {
        const float inv_cell = 1.0f / std::max(1.0f, SpatialCellSizeCm_);
        for (uint32_t i = 0; i < chunk.Count; ++i) {
            const ooovio::Uuid7 self_id = chunk.EntityIds[i];
            const float px = chunk.PosX[i];
            const float py = chunk.PosY[i];
            const float r_i = std::max(1.0f, chunk.Radius[i]);
            const float search_r = r_i * 3.0f;

            const int32_t min_cx = static_cast<int32_t>(std::floor((px - search_r) * inv_cell));
            const int32_t max_cx = static_cast<int32_t>(std::floor((px + search_r) * inv_cell));
            const int32_t min_cy = static_cast<int32_t>(std::floor((py - search_r) * inv_cell));
            const int32_t max_cy = static_cast<int32_t>(std::floor((py + search_r) * inv_cell));

            float push_x = 0.0f;
            float push_y = 0.0f;

            for (int32_t cy = min_cy; cy <= max_cy; ++cy) {
                for (int32_t cx = min_cx; cx <= max_cx; ++cx) {
                    auto it = SpatialGrid_.find(PackCellKey(cx, cy));
                    if (it == SpatialGrid_.end()) continue;
                    for (const auto& nb : it->second) {
                        if (nb.EntityId == self_id) continue;
                        const float dx = px - nb.X;
                        const float dy = py - nb.Y;
                        const float min_sep = r_i + std::max(1.0f, nb.Radius);
                        const float d2 = dx * dx + dy * dy;
                        if (d2 < min_sep * min_sep) {
                            const float dist = std::sqrt(std::max(d2, 1e-4f));
                            const float overlap = (min_sep - dist) / min_sep;
                            const float inv_d = 1.0f / dist;
                            push_x += dx * inv_d * overlap;
                            push_y += dy * inv_d * overlap;
                        }
                    }
                }
            }

            if (push_x != 0.0f || push_y != 0.0f) {
                const float max_speed = std::max(1.0f, chunk.MaxSpeed[i]);
                const float gain = max_speed * 2.0f * std::min(1.0f, dt * 10.0f);
                chunk.VelX[i] += push_x * gain;
                chunk.VelY[i] += push_y * gain;

                const float sp2 = chunk.VelX[i] * chunk.VelX[i] + chunk.VelY[i] * chunk.VelY[i];
                if (sp2 > max_speed * max_speed) {
                    const float scale = max_speed / std::sqrt(sp2);
                    chunk.VelX[i] *= scale;
                    chunk.VelY[i] *= scale;
                }
            }
        }
    };

    Processors_.push_back(std::move(entry));
    return proc_id;
}

void FVioMassEntityManager::SyncToInstancedMesh(UInstancedStaticMeshComponent* ISM,
                                                uint32_t ArchetypeMask) const {
    if (!ISM) return;

    const uint32_t required = ArchetypeMask | FMassArchetypeMask::Transform;
    size_t total = 0;
    for (const auto& arch : Archetypes_) {
        if ((arch.Mask & required) != required) continue;
        for (const auto& chunk : arch.Chunks) {
            total += chunk.Count;
        }
    }

    ISM->PerInstanceTransforms.Empty();
    ISM->PerInstanceIds.Empty();
    ISM->PerInstanceTransforms.Reserve(static_cast<int32>(total));
    ISM->PerInstanceIds.Reserve(static_cast<int32>(total));

    const FTransform comp_xf = ISM->GetComponentTransform();
    const bool comp_is_identity =
        comp_xf.Translation.IsZero() &&
        comp_xf.Scale3D.Equals(FVector::OneVector, 1e-6) &&
        std::fabs(comp_xf.Rotation.X) <= 1e-6 &&
        std::fabs(comp_xf.Rotation.Y) <= 1e-6 &&
        std::fabs(comp_xf.Rotation.Z) <= 1e-6 &&
        std::fabs(std::fabs(comp_xf.Rotation.W) - 1.0) <= 1e-6;

    for (const auto& arch : Archetypes_) {
        if ((arch.Mask & required) != required) continue;
        for (const auto& chunk : arch.Chunks) {
            for (uint32_t i = 0; i < chunk.Count; ++i) {
                const FQuat rot(FRotator(0.0, static_cast<double>(chunk.Yaw[i]), 0.0));
                const FVector loc(static_cast<double>(chunk.PosX[i]),
                                  static_cast<double>(chunk.PosY[i]),
                                  static_cast<double>(chunk.PosZ[i]));
                const double s = static_cast<double>(chunk.Scale[i]);
                const FTransform world_xf(rot, loc, FVector(s, s, s));

                ISM->PerInstanceTransforms.Add(comp_is_identity ? world_xf : world_xf.GetRelativeTransform(comp_xf));
                ISM->PerInstanceIds.Add(chunk.EntityIds[i]);
            }
        }
    }

    ISM->UpdateBounds();
    ISM->MarkRenderStateDirty();
}

size_t FVioMassEntityManager::GetChunkCount(uint32_t ArchetypeIndex) const {
    if (ArchetypeIndex >= Archetypes_.size()) return 0;
    return Archetypes_[ArchetypeIndex].Chunks.size();
}

FMassChunk* FVioMassEntityManager::GetChunk(uint32_t ArchetypeIndex, uint32_t ChunkIndex) {
    if (ArchetypeIndex >= Archetypes_.size()) return nullptr;
    auto& chunks = Archetypes_[ArchetypeIndex].Chunks;
    if (ChunkIndex >= chunks.size()) return nullptr;
    return &chunks[ChunkIndex];
}

const FMassChunk* FVioMassEntityManager::GetChunk(uint32_t ArchetypeIndex, uint32_t ChunkIndex) const {
    if (ArchetypeIndex >= Archetypes_.size()) return nullptr;
    const auto& chunks = Archetypes_[ArchetypeIndex].Chunks;
    if (ChunkIndex >= chunks.size()) return nullptr;
    return &chunks[ChunkIndex];
}

void FVioMassEntityManager::ForEachChunk(uint32_t RequiredMask, const std::function<void(FMassChunk&)>& Fn) {
    if (!Fn) return;
    for (auto& arch : Archetypes_) {
        if ((arch.Mask & RequiredMask) != RequiredMask) continue;
        for (auto& chunk : arch.Chunks) {
            if (!chunk.IsEmpty()) {
                Fn(chunk);
            }
        }
    }
}
