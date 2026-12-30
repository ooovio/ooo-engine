#include "ooovio/vio_particles.h"
#include "ooovio/rhi.h"
#include "ue/Engine/StaticMesh.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace {

inline uint64_t XorShift64(uint64_t& state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

inline float RandUnit01(uint64_t& state) {
    return static_cast<float>((XorShift64(state) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

inline float RandRange(uint64_t& state, float lo, float hi) {
    return lo + (hi - lo) * RandUnit01(state);
}

// Divergence-free analytic 3D curl noise from trigonometric vector potential
inline void ComputeCurlTurbulence(float x, float y, float z, float freq, float time,
                                  float& outFx, float& outFy, float& outFz) {
    const float fx = x * freq;
    const float fy = y * freq;
    const float fz = z * freq;
    const float t = time * 1.7f;

    // Vector potential psi = (sin(fy+t) + cos(fz-t), sin(fz+t) + cos(fx-t), sin(fx+t) + cos(fy-t))
    // curl(psi) = (dpsi_z/dy - dpsi_y/dz, dpsi_x/dz - dpsi_z/dx, dpsi_y/dx - dpsi_x/dy)
    const float dpsi_z_dy = -std::sin(fy - t);
    const float dpsi_y_dz =  std::cos(fz + t);

    const float dpsi_x_dz = -std::sin(fz - t);
    const float dpsi_z_dx =  std::cos(fx + t);

    const float dpsi_y_dx = -std::sin(fx - t);
    const float dpsi_x_dy =  std::cos(fy + t);

    outFx = dpsi_z_dy - dpsi_y_dz;
    outFy = dpsi_x_dz - dpsi_z_dx;
    outFz = dpsi_y_dx - dpsi_x_dy;
}

inline uint8 FloatToByte(float v) {
    return static_cast<uint8>(FMath::Clamp(std::round(FMath::Clamp(v, 0.0f, 1.0f) * 255.0f), 0.0f, 255.0f));
}

} // namespace

// ============================================================================
// FVioParticlePoolSoA
// ============================================================================
void FVioParticlePoolSoA::Allocate(int32 InCapacity) {
    Capacity = std::max(0, InCapacity);
    ActiveCount = 0;
    const size_t n = static_cast<size_t>(Capacity);
    PosX.assign(n, 0.0f);
    PosY.assign(n, 0.0f);
    PosZ.assign(n, 0.0f);
    VelX.assign(n, 0.0f);
    VelY.assign(n, 0.0f);
    VelZ.assign(n, 0.0f);
    Age.assign(n, 0.0f);
    Lifetime.assign(n, 1.0f);
    Size.assign(n, 1.0f);
    ColorR.assign(n, 1.0f);
    ColorG.assign(n, 1.0f);
    ColorB.assign(n, 1.0f);
    ColorA.assign(n, 1.0f);
}

void FVioParticlePoolSoA::KillSwapRemove(int32 Index) {
    if (Index < 0 || Index >= ActiveCount) return;
    const int32 last = ActiveCount - 1;
    if (Index != last) {
        const size_t dst = static_cast<size_t>(Index);
        const size_t src = static_cast<size_t>(last);
        PosX[dst] = PosX[src];
        PosY[dst] = PosY[src];
        PosZ[dst] = PosZ[src];
        VelX[dst] = VelX[src];
        VelY[dst] = VelY[src];
        VelZ[dst] = VelZ[src];
        Age[dst] = Age[src];
        Lifetime[dst] = Lifetime[src];
        Size[dst] = Size[src];
        ColorR[dst] = ColorR[src];
        ColorG[dst] = ColorG[src];
        ColorB[dst] = ColorB[src];
        ColorA[dst] = ColorA[src];
    }
    --ActiveCount;
}

// ============================================================================
// UVioParticleComponent
// ============================================================================
UVioParticleComponent::UVioParticleComponent() {
    PrimitiveKind = EPrimitiveKind::ParticleSystem;
    CollisionEnabled = ECollisionEnabled::NoCollision;
    bCastShadow = false;
}

void UVioParticleComponent::SetAsset(UVioParticleSystem* InAsset) {
    Asset = InAsset;
    RebuildInstances();
    if (bAutoActivate) {
        bIsActive = true;
    }
    MarkRenderStateDirty();
}

void UVioParticleComponent::RebuildInstances() {
    Instances_.clear();
    if (!Asset) return;
    Instances_.reserve(static_cast<size_t>(Asset->Emitters.Num()));
    for (int32 i = 0; i < Asset->Emitters.Num(); ++i) {
        UVioParticleEmitter* em = Asset->Emitters[i];
        if (!em) continue;
        FVioEmitterInstance inst;
        inst.Emitter = em;
        inst.Pool.Allocate(std::max(1, em->MaxParticles));
        inst.RngState = em->EmitterId.Hash() ^ (static_cast<uint64_t>(i + 1) * 0x9E3779B97F4A7C15ULL);
        if (inst.RngState == 0) inst.RngState = 0x123456789ABCDEF0ULL;
        Instances_.push_back(std::move(inst));
    }
}

void UVioParticleComponent::Activate(bool bReset) {
    if (bReset) {
        ResetSystem();
    } else if (Asset && Instances_.empty()) {
        RebuildInstances();
    }
    bIsActive = true;
}

void UVioParticleComponent::Deactivate() {
    bIsActive = false;
}

void UVioParticleComponent::ResetSystem() {
    if (Asset && Instances_.size() != static_cast<size_t>(Asset->Emitters.Num())) {
        RebuildInstances();
    } else {
        for (auto& inst : Instances_) {
            inst.Pool.Clear();
            inst.SpawnAccumulator = 0.0f;
            inst.ElapsedTime = 0.0f;
            inst.bBurstFired = false;
            inst.bHasLastWorldOrigin = false;
        }
    }
    GeometryRevision++;
    MarkRenderStateDirty();
}

void UVioParticleComponent::SpawnParticlesIntoInstance(FVioEmitterInstance& Inst, int32 Count, const FVector& WorldOrigin) {
    if (!Inst.Emitter || Count <= 0) return;
    const UVioParticleEmitter& em = *Inst.Emitter;
    FVioParticlePoolSoA& pool = Inst.Pool;

    const int32 free_slots = pool.Capacity - pool.ActiveCount;
    const int32 to_spawn = std::min(Count, free_slots);
    if (to_spawn <= 0) return;

    const float origin_x = em.bLocalSpace ? 0.0f : static_cast<float>(WorldOrigin.X);
    const float origin_y = em.bLocalSpace ? 0.0f : static_cast<float>(WorldOrigin.Y);
    const float origin_z = em.bLocalSpace ? 0.0f : static_cast<float>(WorldOrigin.Z);

    const float ext_x = static_cast<float>(em.SpawnBoxExtent.X);
    const float ext_y = static_cast<float>(em.SpawnBoxExtent.Y);
    const float ext_z = static_cast<float>(em.SpawnBoxExtent.Z);

    const float vx_min = static_cast<float>(em.InitialVelocityMin.X);
    const float vy_min = static_cast<float>(em.InitialVelocityMin.Y);
    const float vz_min = static_cast<float>(em.InitialVelocityMin.Z);
    const float vx_max = static_cast<float>(em.InitialVelocityMax.X);
    const float vy_max = static_cast<float>(em.InitialVelocityMax.Y);
    const float vz_max = static_cast<float>(em.InitialVelocityMax.Z);

    const float min_life = std::max(1e-4f, em.MinLifetime);
    const float max_life = std::max(min_life, em.MaxLifetime);

    for (int32 k = 0; k < to_spawn; ++k) {
        const size_t idx = static_cast<size_t>(pool.ActiveCount++);
        pool.PosX[idx] = origin_x + RandRange(Inst.RngState, -ext_x, ext_x);
        pool.PosY[idx] = origin_y + RandRange(Inst.RngState, -ext_y, ext_y);
        pool.PosZ[idx] = origin_z + RandRange(Inst.RngState, -ext_z, ext_z);

        pool.VelX[idx] = RandRange(Inst.RngState, vx_min, vx_max);
        pool.VelY[idx] = RandRange(Inst.RngState, vy_min, vy_max);
        pool.VelZ[idx] = RandRange(Inst.RngState, vz_min, vz_max);

        pool.Age[idx] = 0.0f;
        pool.Lifetime[idx] = RandRange(Inst.RngState, min_life, max_life);
        pool.Size[idx] = em.StartSize;

        pool.ColorR[idx] = em.StartColor.R;
        pool.ColorG[idx] = em.StartColor.G;
        pool.ColorB[idx] = em.StartColor.B;
        pool.ColorA[idx] = em.StartColor.A;
    }
}

void UVioParticleComponent::SpawnBurst(int32 EmitterIndex, int32 Count) {
    if (EmitterIndex < 0 || static_cast<size_t>(EmitterIndex) >= Instances_.size()) return;
    SpawnParticlesIntoInstance(Instances_[static_cast<size_t>(EmitterIndex)], Count, GetComponentLocation());
    GeometryRevision++;
    MarkRenderStateDirty();
}

void UVioParticleComponent::TickParticles(float dt) {
    if (dt <= 0.0f || Instances_.empty()) return;

    const FVector world_origin = GetComponentLocation();

    for (auto& inst : Instances_) {
        if (!inst.Emitter) continue;
        const UVioParticleEmitter& em = *inst.Emitter;
        FVioParticlePoolSoA& pool = inst.Pool;

        inst.ElapsedTime += dt;

        // 1. Update existing particles in contiguous SoA layout (zero allocations)
        const float gx = static_cast<float>(em.Gravity.X);
        const float gy = static_cast<float>(em.Gravity.Y);
        const float gz = static_cast<float>(em.Gravity.Z);
        const float drag_factor = (em.Drag > 0.0f) ? std::max(0.0f, 1.0f - em.Drag * dt) : 1.0f;
        const bool use_curl = std::fabs(em.CurlTurbulenceStrength) > 1e-6f;
        const float curl_str = em.CurlTurbulenceStrength;
        const float curl_freq = em.CurlTurbulenceFrequency;

        int32 i = 0;
        while (i < pool.ActiveCount) {
            const size_t idx = static_cast<size_t>(i);
            const float new_age = pool.Age[idx] + dt;
            if (new_age >= pool.Lifetime[idx]) {
                pool.KillSwapRemove(i);
                continue;
            }
            pool.Age[idx] = new_age;

            float ax = gx;
            float ay = gy;
            float az = gz;
            if (use_curl) {
                float cx = 0.0f, cy = 0.0f, cz = 0.0f;
                ComputeCurlTurbulence(pool.PosX[idx], pool.PosY[idx], pool.PosZ[idx],
                                      curl_freq, inst.ElapsedTime, cx, cy, cz);
                ax += cx * curl_str;
                ay += cy * curl_str;
                az += cz * curl_str;
            }

            const float vx = (pool.VelX[idx] + ax * dt) * drag_factor;
            const float vy = (pool.VelY[idx] + ay * dt) * drag_factor;
            const float vz = (pool.VelZ[idx] + az * dt) * drag_factor;

            pool.VelX[idx] = vx;
            pool.VelY[idx] = vy;
            pool.VelZ[idx] = vz;

            pool.PosX[idx] += vx * dt;
            pool.PosY[idx] += vy * dt;
            pool.PosZ[idx] += vz * dt;

            const float alpha = FMath::Clamp(new_age / pool.Lifetime[idx], 0.0f, 1.0f);
            float base_sz = em.StartSize + (em.EndSize - em.StartSize) * alpha;
            if (em.bScaleSizeBySpeed) {
                const float spd = std::sqrt(vx * vx + vy * vy + vz * vz);
                base_sz *= std::clamp(0.75f + spd * 0.002f, 0.75f, 2.5f);
            }
            pool.Size[idx] = base_sz;
            pool.ColorR[idx] = em.StartColor.R + (em.EndColor.R - em.StartColor.R) * alpha;
            pool.ColorG[idx] = em.StartColor.G + (em.EndColor.G - em.StartColor.G) * alpha;
            pool.ColorB[idx] = em.StartColor.B + (em.EndColor.B - em.StartColor.B) * alpha;
            pool.ColorA[idx] = em.StartColor.A + (em.EndColor.A - em.StartColor.A) * alpha;

            ++i;
        }

        // 2. Spawn new particles (burst + rate + SpawnPerUnit distance trail) into recycled slots
        if (bIsActive) {
            if (!inst.bBurstFired && em.BurstCount > 0 && inst.ElapsedTime >= em.BurstTime) {
                SpawnParticlesIntoInstance(inst, em.BurstCount, world_origin);
                inst.bBurstFired = true;
            }
            if (em.SpawnRate > 0.0f) {
                inst.SpawnAccumulator += em.SpawnRate * dt;
                const int32 spawn_n = static_cast<int32>(std::floor(inst.SpawnAccumulator));
                if (spawn_n > 0) {
                    inst.SpawnAccumulator -= static_cast<float>(spawn_n);
                    SpawnParticlesIntoInstance(inst, spawn_n, world_origin);
                }
            }
            if (em.SpawnPerUnit > 0.0f) {
                if (inst.bHasLastWorldOrigin) {
                    const FVector delta = world_origin - inst.LastWorldOrigin;
                    const double dist = delta.Size();
                    if (dist > 0.5 && dist < 2500.0) {
                        const int32 unit_n = std::min<int32>(32, static_cast<int32>(std::floor(dist * static_cast<double>(em.SpawnPerUnit))));
                        for (int32 k = 0; k < unit_n; ++k) {
                            const double t = static_cast<double>(k + 1) / static_cast<double>(unit_n);
                            SpawnParticlesIntoInstance(inst, 1, inst.LastWorldOrigin + delta * t);
                        }
                    }
                } else {
                    SpawnParticlesIntoInstance(inst, 1, world_origin);
                }
                inst.LastWorldOrigin = world_origin;
                inst.bHasLastWorldOrigin = true;
            }
        }
    }

    GeometryRevision++;
    MarkRenderStateDirty();
}

bool UVioParticleComponent::TickParticlesGPU(ooovio::IRHIDevice* device, float dt) {
    if (!device || dt <= 0.0f || Instances_.empty()) return false;
    const FVector world_origin = GetComponentLocation();
    uint64 total_gpu = 0;
    bool any_ok = false;

    for (auto& inst : Instances_) {
        if (!inst.Emitter) continue;
        const UVioParticleEmitter& em = *inst.Emitter;
        FVioParticlePoolSoA& pool = inst.Pool;
        inst.ElapsedTime += dt;

        // 1. Spawn new rate/burst/distance particles on CPU into SoA pool
        if (bIsActive) {
            if (!inst.bBurstFired && em.BurstCount > 0 && inst.ElapsedTime >= em.BurstTime) {
                SpawnParticlesIntoInstance(inst, em.BurstCount, world_origin);
                inst.bBurstFired = true;
            }
            if (em.bLooping || inst.ElapsedTime <= em.MaxLifetime) {
                if (em.SpawnRate > 0.0f) {
                    inst.SpawnAccumulator += em.SpawnRate * dt;
                    const int32 to_spawn = static_cast<int32>(inst.SpawnAccumulator);
                    if (to_spawn > 0) {
                        inst.SpawnAccumulator -= static_cast<float>(to_spawn);
                        SpawnParticlesIntoInstance(inst, to_spawn, world_origin);
                    }
                }
                if (em.SpawnPerUnit > 0.0f) {
                    if (inst.bHasLastWorldOrigin) {
                        const double dist_cm = FVector::Distance(world_origin, inst.LastWorldOrigin);
                        if (dist_cm > 0.01) {
                            inst.SpawnAccumulator += static_cast<float>(dist_cm) * em.SpawnPerUnit;
                            const int32 to_spawn = static_cast<int32>(inst.SpawnAccumulator);
                            if (to_spawn > 0) {
                                inst.SpawnAccumulator -= static_cast<float>(to_spawn);
                                SpawnParticlesIntoInstance(inst, to_spawn, world_origin);
                            }
                        }
                    }
                    inst.LastWorldOrigin = world_origin;
                    inst.bHasLastWorldOrigin = true;
                }
            }
        }

        if (pool.ActiveCount <= 0) continue;
        const uint32_t n = static_cast<uint32_t>(pool.ActiveCount);
        std::vector<ooovio::GpuParticleState> states(n);
        for (uint32_t i = 0; i < n; ++i) {
            auto& gp = states[i];
            gp.pos_age[0] = pool.PosX[i]; gp.pos_age[1] = pool.PosY[i]; gp.pos_age[2] = pool.PosZ[i]; gp.pos_age[3] = pool.Age[i];
            gp.vel_life[0] = pool.VelX[i]; gp.vel_life[1] = pool.VelY[i]; gp.vel_life[2] = pool.VelZ[i]; gp.vel_life[3] = pool.Lifetime[i];
            gp.color[0] = pool.ColorR[i]; gp.color[1] = pool.ColorG[i]; gp.color[2] = pool.ColorB[i]; gp.color[3] = pool.ColorA[i];
            gp.size_flags[0] = pool.Size[i]; gp.size_flags[1] = em.StartSize; gp.size_flags[2] = em.EndSize; gp.size_flags[3] = 0.0f;
        }
        ooovio::GpuParticleSimParams sp{};
        sp.gravity_dt[0] = static_cast<float>(em.Gravity.X);
        sp.gravity_dt[1] = static_cast<float>(em.Gravity.Y);
        sp.gravity_dt[2] = static_cast<float>(em.Gravity.Z);
        sp.gravity_dt[3] = dt;
        sp.drag_curl[0] = em.Drag;
        sp.drag_curl[1] = em.CurlTurbulenceStrength;
        sp.drag_curl[2] = em.CurlTurbulenceFrequency;
        sp.drag_curl[3] = inst.ElapsedTime;
        sp.start_color[0] = em.StartColor.R; sp.start_color[1] = em.StartColor.G;
        sp.start_color[2] = em.StartColor.B; sp.start_color[3] = em.StartColor.A;
        sp.end_color[0] = em.EndColor.R; sp.end_color[1] = em.EndColor.G;
        sp.end_color[2] = em.EndColor.B; sp.end_color[3] = em.EndColor.A;
        sp.count = n;

        if (!device->SimulateGpuParticles(sp, states)) continue;
        any_ok = true;
        total_gpu += n;

        // Unpack living particles back into contiguous SoA pool (compact dead slots)
        int32 write_idx = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& gp = states[i];
            if (gp.vel_life[3] <= 0.0f || gp.pos_age[3] >= gp.vel_life[3]) continue;
            const size_t w = static_cast<size_t>(write_idx++);
            pool.PosX[w] = gp.pos_age[0]; pool.PosY[w] = gp.pos_age[1]; pool.PosZ[w] = gp.pos_age[2]; pool.Age[w] = gp.pos_age[3];
            pool.VelX[w] = gp.vel_life[0]; pool.VelY[w] = gp.vel_life[1]; pool.VelZ[w] = gp.vel_life[2]; pool.Lifetime[w] = gp.vel_life[3];
            pool.ColorR[w] = gp.color[0]; pool.ColorG[w] = gp.color[1]; pool.ColorB[w] = gp.color[2]; pool.ColorA[w] = gp.color[3];
            pool.Size[w] = gp.size_flags[0];
        }
        pool.ActiveCount = write_idx;
    }

    if (any_ok) {
        LastGpuSimulatedCount = total_gpu;
        GeometryRevision++;
        MarkRenderStateDirty();
    }
    return any_ok;
}

int32 UVioParticleComponent::GetActiveParticleCount() const {
    int32 total = 0;
    for (const auto& inst : Instances_) {
        total += inst.Pool.ActiveCount;
    }
    return total;
}

int32 UVioParticleComponent::GetPoolCapacity(int32 EmitterIndex) const {
    if (EmitterIndex < 0 || static_cast<size_t>(EmitterIndex) >= Instances_.size()) return 0;
    return Instances_[static_cast<size_t>(EmitterIndex)].Pool.Capacity;
}

const FVioParticlePoolSoA* UVioParticleComponent::GetEmitterPool(int32 EmitterIndex) const {
    if (EmitterIndex < 0 || static_cast<size_t>(EmitterIndex) >= Instances_.size()) return nullptr;
    return &Instances_[static_cast<size_t>(EmitterIndex)].Pool;
}

void UVioParticleComponent::BuildBillboardGeometry(const FVector& camRight, const FVector& camUp,
                                               std::vector<FVector3f>& outPos,
                                               std::vector<FColor>& outCol,
                                               std::vector<uint32>& outIdx) const {
    outPos.clear();
    outCol.clear();
    outIdx.clear();

    const int32 total_active = GetActiveParticleCount();
    if (total_active <= 0) return;

    const FVector r_unit = camRight.GetSafeNormal(SMALL_NUMBER, FVector::RightVector);
    const FVector u_unit = camUp.GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
    const float rx = static_cast<float>(r_unit.X);
    const float ry = static_cast<float>(r_unit.Y);
    const float rz = static_cast<float>(r_unit.Z);
    const float ux = static_cast<float>(u_unit.X);
    const float uy = static_cast<float>(u_unit.Y);
    const float uz = static_cast<float>(u_unit.Z);

    outPos.reserve(static_cast<size_t>(total_active) * 4);
    outCol.reserve(static_cast<size_t>(total_active) * 4);
    outIdx.reserve(static_cast<size_t>(total_active) * 6);

    const FTransform comp_xf = GetComponentTransform();

    for (const auto& inst : Instances_) {
        if (!inst.Emitter || inst.Pool.ActiveCount <= 0) continue;
        if (inst.Emitter->RenderMode != EVioParticleRenderMode::Sprite) continue;
        const bool local_space = inst.Emitter->bLocalSpace;
        const FVioParticlePoolSoA& pool = inst.Pool;

        for (int32 i = 0; i < pool.ActiveCount; ++i) {
            const size_t idx = static_cast<size_t>(i);
            float px = pool.PosX[idx];
            float py = pool.PosY[idx];
            float pz = pool.PosZ[idx];
            if (local_space) {
                FVector wp = comp_xf.TransformPosition(FVector(px, py, pz));
                px = static_cast<float>(wp.X);
                py = static_cast<float>(wp.Y);
                pz = static_cast<float>(wp.Z);
            }

            const float hs = pool.Size[idx] * 0.5f;
            const float hrx = rx * hs, hry = ry * hs, hrz = rz * hs;
            const float hux = ux * hs, huy = uy * hs, huz = uz * hs;

            const uint32 base = static_cast<uint32>(outPos.size());
            outPos.emplace_back(px - hrx - hux, py - hry - huy, pz - hrz - huz);
            outPos.emplace_back(px + hrx - hux, py + hry - huy, pz + hrz - huz);
            outPos.emplace_back(px + hrx + hux, py + hry + huy, pz + hrz + huz);
            outPos.emplace_back(px - hrx + hux, py - hry + huy, pz - hrz + huz);

            const FColor col(FloatToByte(pool.ColorR[idx]),
                             FloatToByte(pool.ColorG[idx]),
                             FloatToByte(pool.ColorB[idx]),
                             FloatToByte(pool.ColorA[idx]));
            outCol.push_back(col);
            outCol.push_back(col);
            outCol.push_back(col);
            outCol.push_back(col);

            outIdx.push_back(base + 0);
            outIdx.push_back(base + 1);
            outIdx.push_back(base + 2);
            outIdx.push_back(base + 0);
            outIdx.push_back(base + 2);
            outIdx.push_back(base + 3);
        }
    }
}

void UVioParticleComponent::BuildRibbonGeometry(const FVector& camPos,
                                                std::vector<FVector3f>& outPos,
                                                std::vector<FColor>& outCol,
                                                std::vector<uint32>& outIdx) const {
    outPos.clear();
    outCol.clear();
    outIdx.clear();
    const FTransform comp_xf = GetComponentTransform();

    for (const auto& inst : Instances_) {
        if (!inst.Emitter || inst.Emitter->RenderMode != EVioParticleRenderMode::Ribbon) continue;
        const FVioParticlePoolSoA& pool = inst.Pool;
        if (pool.ActiveCount < 2) continue;

        // Sort ribbon nodes youngest -> oldest to form a continuous trail from emitter head to tail
        std::vector<int32> order(static_cast<size_t>(pool.ActiveCount));
        for (int32 i = 0; i < pool.ActiveCount; ++i) order[static_cast<size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](int32 a, int32 b) {
            return pool.Age[static_cast<size_t>(a)] < pool.Age[static_cast<size_t>(b)];
        });

        std::vector<FVector> pts(order.size());
        const bool local_space = inst.Emitter->bLocalSpace;
        for (size_t k = 0; k < order.size(); ++k) {
            const size_t idx = static_cast<size_t>(order[k]);
            FVector p(pool.PosX[idx], pool.PosY[idx], pool.PosZ[idx]);
            if (local_space) p = comp_xf.TransformPosition(p);
            pts[k] = p;
        }

        const uint32 base_vert = static_cast<uint32>(outPos.size());
        const float base_width = std::max(1.0f, inst.Emitter->RibbonWidth);
        for (size_t k = 0; k < pts.size(); ++k) {
            const size_t idx = static_cast<size_t>(order[k]);
            FVector tan = (k + 1 < pts.size()) ? (pts[k] - pts[k + 1]) : (pts[k - 1] - pts[k]);
            if (tan.SizeSquared() < 1e-6) tan = FVector::ForwardVector;
            else tan.Normalize();

            FVector to_cam = (camPos - pts[k]).GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
            FVector side = FVector::CrossProduct(to_cam, tan);
            if (side.SizeSquared() < 1e-6) side = FVector::CrossProduct(FVector::UpVector, tan);
            if (side.SizeSquared() < 1e-6) side = FVector::RightVector;
            else side.Normalize();

            const float frac = static_cast<float>(k) / static_cast<float>(std::max<size_t>(1u, pts.size() - 1u));
            const float taper = std::max(0.08f, 1.0f - frac * 0.85f);
            const float half_w = 0.5f * std::max(base_width, pool.Size[idx]) * taper;

            const FVector p0 = pts[k] - side * half_w;
            const FVector p1 = pts[k] + side * half_w;
            outPos.emplace_back(static_cast<float>(p0.X), static_cast<float>(p0.Y), static_cast<float>(p0.Z));
            outPos.emplace_back(static_cast<float>(p1.X), static_cast<float>(p1.Y), static_cast<float>(p1.Z));

            const float a_fade = pool.ColorA[idx] * (1.0f - frac * 0.90f);
            const FColor col(FloatToByte(pool.ColorR[idx]),
                             FloatToByte(pool.ColorG[idx]),
                             FloatToByte(pool.ColorB[idx]),
                             FloatToByte(a_fade));
            outCol.push_back(col);
            outCol.push_back(col);

            if (k + 1 < pts.size()) {
                const uint32 v0 = base_vert + static_cast<uint32>(k * 2u);
                outIdx.push_back(v0 + 0u);
                outIdx.push_back(v0 + 1u);
                outIdx.push_back(v0 + 2u);
                outIdx.push_back(v0 + 1u);
                outIdx.push_back(v0 + 3u);
                outIdx.push_back(v0 + 2u);
            }
        }
    }
}

void UVioParticleComponent::CollectMeshInstances(
    std::vector<std::pair<UStaticMesh*, std::vector<FTransform>>>& outBatches) const {
    outBatches.clear();
    const FTransform comp_xf = GetComponentTransform();
    std::unordered_map<UStaticMesh*, size_t> mesh_to_batch;

    for (const auto& inst : Instances_) {
        if (!inst.Emitter || inst.Emitter->RenderMode != EVioParticleRenderMode::Mesh) continue;
        UStaticMesh* mesh = inst.Emitter->MeshAsset;
        if (!mesh || inst.Pool.ActiveCount <= 0) continue;

        auto [it, ins] = mesh_to_batch.emplace(mesh, outBatches.size());
        if (ins) outBatches.emplace_back(mesh, std::vector<FTransform>{});
        auto& xfs = outBatches[it->second].second;
        const bool local_space = inst.Emitter->bLocalSpace;
        const float mscale = std::max(0.01f, inst.Emitter->MeshScale);
        const FVioParticlePoolSoA& pool = inst.Pool;

        for (int32 i = 0; i < pool.ActiveCount; ++i) {
            const size_t idx = static_cast<size_t>(i);
            FVector pos(pool.PosX[idx], pool.PosY[idx], pool.PosZ[idx]);
            FVector vel(pool.VelX[idx], pool.VelY[idx], pool.VelZ[idx]);
            if (local_space) {
                pos = comp_xf.TransformPosition(pos);
                vel = comp_xf.GetRotation().RotateVector(vel);
            }
            FQuat rot = FQuat::Identity;
            if (vel.SizeSquared() > 1.0) {
                FVector fwd = vel.GetSafeNormal();
                const double yaw = std::atan2(fwd.Y, fwd.X) * (180.0 / PI);
                const double pitch = std::asin(std::clamp(fwd.Z, -1.0, 1.0)) * (180.0 / PI);
                rot = FRotator(pitch, yaw, 0.0).Quaternion();
            }
            const double s = std::max(0.05, static_cast<double>(pool.Size[idx] * mscale) / 24.0);
            xfs.emplace_back(rot, pos, FVector(s, s, s));
        }
    }
}
