#include "ooo/vio_sim_ext.h"
#include "ooo/vio_anim_ext.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

// ============================================================================
// UPhysicalMaterial
// ============================================================================

float UPhysicalMaterial::CombineFriction(const UPhysicalMaterial* A, const UPhysicalMaterial* B) {
    constexpr float kDefaultFriction = 0.7f;
    if (!A && !B) return kDefaultFriction;
    if (A && !B) return std::max(0.0f, A->Friction);
    if (!A && B) return std::max(0.0f, B->Friction);
    const float fa = std::max(0.0f, A->Friction);
    const float fb = std::max(0.0f, B->Friction);
    return std::sqrt(fa * fb);
}

float UPhysicalMaterial::CombineRestitution(const UPhysicalMaterial* A, const UPhysicalMaterial* B) {
    constexpr float kDefaultRestitution = 0.3f;
    if (!A && !B) return kDefaultRestitution;
    if (A && !B) return FMath::Clamp(A->Restitution, 0.0f, 1.0f);
    if (!A && B) return FMath::Clamp(B->Restitution, 0.0f, 1.0f);
    return std::max(FMath::Clamp(A->Restitution, 0.0f, 1.0f),
                    FMath::Clamp(B->Restitution, 0.0f, 1.0f));
}

// ============================================================================
// UVioClothComponent
// ============================================================================

void UVioClothComponent::ComputeSmoothNormalsAndTangents(const std::vector<FVector>& WorldPositions,
                                                         const FTransform& ComponentXf,
                                                         TArray<FVector>& OutLocalPositions,
                                                         TArray<FVector>& OutLocalNormals,
                                                         TArray<FProcMeshTangent>& OutTangents) const {
    const size_t n = WorldPositions.size();
    OutLocalPositions.SetNum(static_cast<int32>(n));
    OutLocalNormals.SetNum(static_cast<int32>(n));
    OutTangents.SetNum(static_cast<int32>(n));

    for (size_t i = 0; i < n; ++i) {
        OutLocalPositions[static_cast<int32>(i)] = ComponentXf.InverseTransformPosition(WorldPositions[i]);
    }

    // Area-weighted smooth vertex normals from triangle cross products (|cross| = 2 * area)
    std::vector<FVector> accumNormals(n, FVector::ZeroVector);
    const auto& tris = Sim.TriangleIndices();
    for (size_t t = 0; t + 2 < tris.size(); t += 3) {
        const uint32_t i0 = tris[t];
        const uint32_t i1 = tris[t + 1];
        const uint32_t i2 = tris[t + 2];
        if (i0 >= n || i1 >= n || i2 >= n) continue;
        const FVector& p0 = OutLocalPositions[static_cast<int32>(i0)];
        const FVector& p1 = OutLocalPositions[static_cast<int32>(i1)];
        const FVector& p2 = OutLocalPositions[static_cast<int32>(i2)];
        const FVector faceCross = FVector::CrossProduct(p1 - p0, p2 - p0);
        accumNormals[i0] += faceCross;
        accumNormals[i1] += faceCross;
        accumNormals[i2] += faceCross;
    }

    const int nx = Sim.GridWidth();
    const int ny = Sim.GridHeight();
    for (size_t i = 0; i < n; ++i) {
        FVector normal = accumNormals[i].GetSafeNormal(1e-8, FVector::UpVector);
        OutLocalNormals[static_cast<int32>(i)] = normal;

        FVector tanDir = FVector::ForwardVector;
        if (nx >= 2 && ny >= 2) {
            const int ix = static_cast<int>(i) % nx;
            const int iy = static_cast<int>(i) / nx;
            const int ixL = std::max(0, ix - 1);
            const int ixR = std::min(nx - 1, ix + 1);
            const FVector dp = OutLocalPositions[iy * nx + ixR] - OutLocalPositions[iy * nx + ixL];
            // Gram-Schmidt orthogonalize tangent against vertex normal
            FVector ortho = dp - normal * FVector::DotProduct(dp, normal);
            tanDir = ortho.GetSafeNormal(1e-8, FVector::ForwardVector);
        }
        OutTangents[static_cast<int32>(i)] = FProcMeshTangent(tanDir, false);
    }
}

void UVioClothComponent::InitClothGrid(int Nx, int Ny, double SpacingCm, bool bPinTopRow) {
    const int clampedNx = std::max(2, Nx);
    const int clampedNy = std::max(2, Ny);
    const FTransform compXf = GetComponentTransform();

    Sim.CreateGrid(clampedNx, clampedNy, SpacingCm, compXf.GetLocation(), bPinTopRow);

    const size_t count = Sim.ParticleCount();
    CachedUVs_.SetNum(static_cast<int32>(count));
    CachedColors_.SetNum(static_cast<int32>(count));

    const double invW = 1.0 / static_cast<double>(std::max(1, clampedNx - 1));
    const double invH = 1.0 / static_cast<double>(std::max(1, clampedNy - 1));
    for (int iy = 0; iy < clampedNy; ++iy) {
        for (int ix = 0; ix < clampedNx; ++ix) {
            const int32 idx = iy * clampedNx + ix;
            CachedUVs_[idx] = FVector2D(static_cast<double>(ix) * invW,
                                        static_cast<double>(iy) * invH);
            CachedColors_[idx] = FColor::White;
        }
    }

    const auto& rawTris = Sim.TriangleIndices();
    TArray<int32> triangles;
    triangles.Reserve(static_cast<int32>(rawTris.size()));
    for (uint32_t idx : rawTris) {
        triangles.Add(static_cast<int32>(idx));
    }

    TArray<FVector> localVerts;
    TArray<FVector> localNormals;
    TArray<FProcMeshTangent> tangents;
    ComputeSmoothNormalsAndTangents(Sim.Positions(), compXf, localVerts, localNormals, tangents);

    CreateMeshSection(0, localVerts, triangles, localNormals, CachedUVs_, CachedColors_, tangents, false);
    bGpuStatePendingSync = false;
    PendingGpuSyncFn = nullptr;
    Sim.ClearOnBeforeCpuRead();
    ++CpuStateRevision;
    ++SimStepRevision;
    LastMeshSyncRevision = SimStepRevision;
    RefreshConservativeBoundsFromCpu();
}

void UVioClothComponent::SetWind(const FVector& Wind) {
    Sim.SetWind(Wind);
}

void UVioClothComponent::SetPin(size_t Index, bool bPinned) {
    SyncFromGpuIfNeeded();
    Sim.SetPin(Index, bPinned);
    ++CpuStateRevision;
    RefreshConservativeBoundsFromCpu();
}

ooo::Uuid7 UVioClothComponent::AddSphereCollider(const FVector& Center, double Radius) {
    return Sim.AddSphereCollider(Center, Radius);
}

ooo::Uuid7 UVioClothComponent::AddCapsuleCollider(const FVector& P0, const FVector& P1, double Radius) {
    return Sim.AddCapsuleCollider(P0, P1, Radius);
}

void UVioClothComponent::SyncMeshSectionFromSim() {
    SyncFromGpuIfNeeded();
    if (Sim.ParticleCount() == 0) return;

    TArray<FVector> localVerts;
    TArray<FVector> localNormals;
    TArray<FProcMeshTangent> tangents;
    ComputeSmoothNormalsAndTangents(Sim.RawPositionsNoSync(), GetComponentTransform(),
                                    localVerts, localNormals, tangents);

    UpdateMeshSection(0, localVerts, localNormals, CachedUVs_, CachedColors_, tangents);
    ++GeometryRevision;
    LastMeshSyncRevision = SimStepRevision;
    RefreshConservativeBoundsFromCpu();
}

void UVioClothComponent::RefreshConservativeBoundsFromCpu() {
    const auto& pts = Sim.RawPositionsNoSync();
    const auto& vels = Sim.RawVelocitiesNoSync();
    const auto& inv_m = Sim.InvMasses();
    ConservativeWorldBox_ = FBox();
    PinnedAnchorWorldBox_ = FBox();
    HasPinnedParticles_ = false;
    MaxPinnedReachCm_ = 0.0;
    PendingMaxSpeedCmS_ = 0.0;

    std::vector<FVector> pinned_pts;
    for (size_t i = 0; i < pts.size(); ++i) {
        ConservativeWorldBox_ += pts[i];
        if (i < vels.size()) {
            PendingMaxSpeedCmS_ = std::max(PendingMaxSpeedCmS_, vels[i].Size());
        }
        if (i < inv_m.size() && inv_m[i] <= 0.0) {
            HasPinnedParticles_ = true;
            PinnedAnchorWorldBox_ += pts[i];
            pinned_pts.push_back(pts[i]);
        }
    }
    if (HasPinnedParticles_ && !pinned_pts.empty()) {
        // Upper bound on graph stretch reach from any pinned anchor
        double max_reach = 0.0;
        for (const FVector& p : pts) {
            double best_d2 = 1e30;
            for (const FVector& a : pinned_pts) {
                const double d2 = (p - a).SizeSquared();
                if (d2 < best_d2) best_d2 = d2;
            }
            max_reach = std::max(max_reach, std::sqrt(best_d2));
        }
        // Account for grid diagonal + structural sag + collision offset
        const double diag = ConservativeWorldBox_.IsValid ? (ConservativeWorldBox_.Max - ConservativeWorldBox_.Min).Size() : 0.0;
        MaxPinnedReachCm_ = std::max(max_reach, diag) * 1.35 + Sim.ClothThickness + 8.0;
    }
}

void UVioClothComponent::ExpandConservativeBoundsForGpuStep(float Dt) {
    if (Dt <= 0.0f) return;
    if (!ConservativeWorldBox_.IsValid) {
        RefreshConservativeBoundsFromCpu();
        if (!ConservativeWorldBox_.IsValid) return;
    }
    const double dt = static_cast<double>(std::min(Dt, 0.1f));
    const FVector wind = Sim.GetWind();
    const double a_max = Sim.Gravity.Size() + wind.Size() * 1.65 + Sim.TurbulenceStrength * 2.0;
    PendingMaxSpeedCmS_ = std::min(PendingMaxSpeedCmS_ + a_max * dt, 5000.0);
    const double disp = PendingMaxSpeedCmS_ * dt + 0.5 * a_max * dt * dt + 1.0;

    ConservativeWorldBox_.Min -= FVector(disp, disp, disp);
    ConservativeWorldBox_.Max += FVector(disp, disp, disp);

    if (HasPinnedParticles_ && PinnedAnchorWorldBox_.IsValid) {
        const FVector pad(MaxPinnedReachCm_, MaxPinnedReachCm_, MaxPinnedReachCm_);
        FBox cap_box(PinnedAnchorWorldBox_.Min - pad, PinnedAnchorWorldBox_.Max + pad);
        for (const auto& sc : Sim.SphereColliders()) {
            const double sr = sc.radius + Sim.ClothThickness + 2.0;
            const FBox sbox(sc.center - FVector(sr, sr, sr), sc.center + FVector(sr, sr, sr));
            if (cap_box.Min.X <= sbox.Max.X && cap_box.Max.X >= sbox.Min.X &&
                cap_box.Min.Y <= sbox.Max.Y && cap_box.Max.Y >= sbox.Min.Y &&
                cap_box.Min.Z <= sbox.Max.Z && cap_box.Max.Z >= sbox.Min.Z) {
                cap_box += sbox;
            }
        }
        ConservativeWorldBox_.Min.X = std::max(ConservativeWorldBox_.Min.X, cap_box.Min.X);
        ConservativeWorldBox_.Min.Y = std::max(ConservativeWorldBox_.Min.Y, cap_box.Min.Y);
        ConservativeWorldBox_.Min.Z = std::max(ConservativeWorldBox_.Min.Z, cap_box.Min.Z);
        ConservativeWorldBox_.Max.X = std::min(ConservativeWorldBox_.Max.X, cap_box.Max.X);
        ConservativeWorldBox_.Max.Y = std::min(ConservativeWorldBox_.Max.Y, cap_box.Max.Y);
        ConservativeWorldBox_.Max.Z = std::min(ConservativeWorldBox_.Max.Z, cap_box.Max.Z);
    }
}

FBoxSphereBounds UVioClothComponent::GetConservativeBoundsNoGpuSync() const {
    if (ConservativeWorldBox_.IsValid) {
        return FBoxSphereBounds(ConservativeWorldBox_);
    }
    if (bBoundsValid && Bounds.SphereRadius > 0.0) {
        return Bounds;
    }
    return FBoxSphereBounds(GetComponentLocation(), FVector(100.0, 100.0, 100.0), 174.0);
}

void UVioClothComponent::UpdateBounds() {
    if (Sim.ParticleCount() > 0) {
        const auto& pts = Sim.Positions();
        FBox box;
        for (const FVector& p : pts) {
            box += p;
        }
        if (box.IsValid) {
            Bounds = FBoxSphereBounds(box);
            bBoundsValid = true;
            RefreshConservativeBoundsFromCpu();
            return;
        }
    }
    UProceduralMeshComponent::UpdateBounds();
}

void UVioClothComponent::TickCloth(float Dt, UWorld* World) {
    if (Dt <= 0.0f || Sim.ParticleCount() == 0) return;

    SyncFromGpuIfNeeded();
    Sim.Step(static_cast<double>(Dt), World ? &World->Collision : nullptr, 2);
    ++CpuStateRevision;
    ++SimStepRevision;
    SyncMeshSectionFromSim();
}

// ============================================================================
// UVioDestructibleComponent
// ============================================================================

namespace {

static FBox ComputeLocalChunkBounds(const ooo::FVioFractureChunk& Chunk) {
    FBox box;
    for (const FVector& v : Chunk.vertices) {
        box += v;
    }
    return box;
}

static bool BoxesOverlapWithTolerance(const FBox& A, const FBox& B, double Tol) {
    if (!A.IsValid || !B.IsValid) return false;
    return (A.Min.X <= B.Max.X + Tol && A.Max.X >= B.Min.X - Tol) &&
           (A.Min.Y <= B.Max.Y + Tol && A.Max.Y >= B.Min.Y - Tol) &&
           (A.Min.Z <= B.Max.Z + Tol && A.Max.Z >= B.Min.Z - Tol);
}

static FVector2D ProjectPlanarUV(const FVector& Pos, const FVector& Normal, double InvScale) {
    const double ax = std::fabs(Normal.X);
    const double ay = std::fabs(Normal.Y);
    const double az = std::fabs(Normal.Z);
    if (az >= ax && az >= ay) {
        return FVector2D(Pos.X * InvScale, Pos.Y * InvScale);
    }
    if (ax >= ay) {
        return FVector2D(Pos.Y * InvScale, Pos.Z * InvScale);
    }
    return FVector2D(Pos.X * InvScale, Pos.Z * InvScale);
}

static double DistanceToBox(const FBox& Box, const FVector& Pt) {
    if (!Box.IsValid) return std::numeric_limits<double>::max();
    const double dx = std::max({Box.Min.X - Pt.X, 0.0, Pt.X - Box.Max.X});
    const double dy = std::max({Box.Min.Y - Pt.Y, 0.0, Pt.Y - Box.Max.Y});
    const double dz = std::max({Box.Min.Z - Pt.Z, 0.0, Pt.Z - Box.Max.Z});
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

void UVioDestructibleComponent::BuildFracturedBox(const FVector& HalfExtentsCm,
                                                  int NumCells,
                                                  uint32_t Seed,
                                                  UMaterialInterface* Material) {
    ClearAllMeshSections();
    Chunks.clear();

    const int cells = std::max(1, NumCells);
    std::vector<ooo::FVioFractureChunk> rawChunks = ooo::VioFractureBox(HalfExtentsCm, cells, Seed);
    if (rawChunks.empty()) return;

    const double maxExtent = std::max({std::fabs(HalfExtentsCm.X),
                                       std::fabs(HalfExtentsCm.Y),
                                       std::fabs(HalfExtentsCm.Z), 1.0});
    const double uvInvScale = 0.5 / maxExtent;

    Chunks.resize(rawChunks.size());
    std::vector<FBox> chunkBoxes(rawChunks.size());

    for (size_t i = 0; i < rawChunks.size(); ++i) {
        FVioDestructibleChunkState& st = Chunks[i];
        st.LocalChunk = std::move(rawChunks[i]);
        st.ChunkId = st.LocalChunk.chunk_id.IsValid() ? st.LocalChunk.chunk_id : ooo::Uuid7::New();
        st.RigidBodyId = ooo::Uuid7::Nil();
        st.bDetached = false;
        st.bExpired = false;
        st.AccumulatedDamage = 0.0f;
        st.DebrisAge = 0.0f;
        st.CurrentLocalTransform = FTransform::Identity;

        chunkBoxes[i] = ComputeLocalChunkBounds(st.LocalChunk);

        // Build faceted per-triangle mesh section for crisp fractured faces
        const auto& verts = st.LocalChunk.vertices;
        const auto& inds = st.LocalChunk.indices;
        const size_t numTris = inds.size() / 3;
        const int32 outVertCount = static_cast<int32>(numTris * 3);

        st.RestVertices.Reserve(outVertCount);
        st.RestNormals.Reserve(outVertCount);
        st.RestUVs.Reserve(outVertCount);
        st.RestColors.Reserve(outVertCount);
        st.RestTangents.Reserve(outVertCount);

        TArray<int32> sectionTris;
        sectionTris.Reserve(outVertCount);

        for (size_t t = 0; t + 2 < inds.size(); t += 3) {
            const uint32_t i0 = inds[t];
            const uint32_t i1 = inds[t + 1];
            const uint32_t i2 = inds[t + 2];
            if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;

            const FVector& p0 = verts[i0];
            const FVector& p1 = verts[i1];
            const FVector& p2 = verts[i2];
            const FVector faceN = FVector::CrossProduct(p1 - p0, p2 - p0).GetSafeNormal(1e-8, FVector::UpVector);
            const FVector tanDir = (p1 - p0).GetSafeNormal(1e-8, FVector::ForwardVector);
            const FProcMeshTangent tangent(tanDir, false);

            const int32 baseIdx = st.RestVertices.Num();
            st.RestVertices.Add(p0);
            st.RestVertices.Add(p1);
            st.RestVertices.Add(p2);

            st.RestNormals.Add(faceN);
            st.RestNormals.Add(faceN);
            st.RestNormals.Add(faceN);

            st.RestUVs.Add(ProjectPlanarUV(p0, faceN, uvInvScale));
            st.RestUVs.Add(ProjectPlanarUV(p1, faceN, uvInvScale));
            st.RestUVs.Add(ProjectPlanarUV(p2, faceN, uvInvScale));

            st.RestColors.Add(FColor::White);
            st.RestColors.Add(FColor::White);
            st.RestColors.Add(FColor::White);

            st.RestTangents.Add(tangent);
            st.RestTangents.Add(tangent);
            st.RestTangents.Add(tangent);

            sectionTris.Add(baseIdx);
            sectionTris.Add(baseIdx + 1);
            sectionTris.Add(baseIdx + 2);
        }

        CreateMeshSection(static_cast<int32>(i),
                          st.RestVertices,
                          sectionTris,
                          st.RestNormals,
                          st.RestUVs,
                          st.RestColors,
                          st.RestTangents,
                          true);
        if (Material) {
            SetMaterial(static_cast<int32>(i), Material);
        }
    }

    // Build symmetric chunk adjacency graph via AABB contact/overlap within tolerance
    constexpr double kAdjacencyTolCm = 1.0;
    for (size_t i = 0; i < Chunks.size(); ++i) {
        for (size_t j = i + 1; j < Chunks.size(); ++j) {
            if (BoxesOverlapWithTolerance(chunkBoxes[i], chunkBoxes[j], kAdjacencyTolCm)) {
                Chunks[i].NeighborChunkIndices.push_back(j);
                Chunks[j].NeighborChunkIndices.push_back(i);
            }
        }
    }
}

void UVioDestructibleComponent::DetachChunk(size_t ChunkIndex,
                                            const FVector& ImpulseWorld,
                                            const FVector& ImpulsePointWorld,
                                            bool bApplyAtCenter,
                                            UWorld* World) {
    if (ChunkIndex >= Chunks.size()) return;
    FVioDestructibleChunkState& chunk = Chunks[ChunkIndex];
    if (chunk.bDetached) return;

    chunk.bDetached = true;
    chunk.DebrisAge = 0.0f;

    if (!World) return;

    const FTransform compXf = GetComponentTransform();
    const FVector scale3d = compXf.GetScale3D();
    const FVector worldCentroid = compXf.TransformPosition(chunk.LocalChunk.centroid);

    // Construct centroid-centered local vertices for rigid body convex hull
    std::vector<FVector> relVerts;
    relVerts.reserve(chunk.LocalChunk.vertices.size());
    FBox relBox;
    for (const FVector& v : chunk.LocalChunk.vertices) {
        const FVector rv = (v - chunk.LocalChunk.centroid) * scale3d;
        relVerts.push_back(rv);
        relBox += rv;
    }

    ooo::FVioArticulatedBody body;
    body.type = ooo::VioBodyType::Dynamic;
    body.position = worldCentroid;
    body.rotation = compXf.GetRotation().GetNormalized();

    const double scaleVolume = std::max(std::fabs(scale3d.X * scale3d.Y * scale3d.Z), 1e-6);
    const double effectiveVol = std::max(chunk.LocalChunk.volume * scaleVolume, 1.0);
    body.mass = std::max(0.1, effectiveVol * static_cast<double>(std::max(ChunkDensity, 1e-6f)));
    body.restitution = 0.25;
    body.friction = 0.6;
    body.linear_damping = 0.03;
    body.angular_damping = 0.06;

    ooo::FVioConvexHull centeredHull = ooo::MakeConvexHullFromPoints(relVerts);
    if (centeredHull.vertices.size() >= 4 && centeredHull.volume > 1e-4) {
        body.shape = ooo::FVioColliderShape::MakeConvexHull(centeredHull);
    } else {
        FVector ext = relBox.IsValid ? relBox.GetExtent() : FVector(5.0, 5.0, 5.0);
        ext.X = std::max(ext.X, 1.0);
        ext.Y = std::max(ext.Y, 1.0);
        ext.Z = std::max(ext.Z, 1.0);
        body.shape = ooo::FVioColliderShape::MakeBox(ext);
    }

    auto& phys = World->GetArticulatedPhysics();
    chunk.RigidBodyId = phys.AddBody(body);

    if (!ImpulseWorld.IsNearlyZero(1e-6)) {
        phys.ApplyImpulse(chunk.RigidBodyId, ImpulseWorld, ImpulsePointWorld, bApplyAtCenter);
    }

    // Spatialized fracture debris impact audio
    TriggerSpatialSoundNotify(worldCentroid, 175.0f, 0.08f, 0.5f, 2200.0f);
}

void UVioDestructibleComponent::ApplyPointDamage(const FVector& WorldPos,
                                                 float Damage,
                                                 float ImpulseStrength,
                                                 UWorld* World) {
    if (Damage <= 0.0f || Chunks.empty()) return;

    const FTransform compXf = GetComponentTransform();
    const FVector localPos = compXf.InverseTransformPosition(WorldPos);

    // Locate closest intact chunk to hit position
    size_t bestIdx = Chunks.size();
    double bestMetric = std::numeric_limits<double>::max();
    for (size_t i = 0; i < Chunks.size(); ++i) {
        if (Chunks[i].bDetached) continue;
        const FBox box = ComputeLocalChunkBounds(Chunks[i].LocalChunk);
        const double boxDist = DistanceToBox(box, localPos);
        const double centroidDist = (Chunks[i].LocalChunk.centroid - localPos).Size();
        const double metric = boxDist * 1000.0 + centroidDist;
        if (metric < bestMetric) {
            bestMetric = metric;
            bestIdx = i;
        }
    }

    if (bestIdx >= Chunks.size()) return;

    // Apply direct damage to hit chunk + attenuated strain to adjacent chunks
    Chunks[bestIdx].AccumulatedDamage += Damage;
    constexpr float kNeighborPropagationFactor = 0.35f;
    for (size_t nb : Chunks[bestIdx].NeighborChunkIndices) {
        if (nb < Chunks.size() && !Chunks[nb].bDetached) {
            Chunks[nb].AccumulatedDamage += Damage * kNeighborPropagationFactor;
        }
    }

    // Detach any chunk crossing DamageThreshold
    for (size_t i = 0; i < Chunks.size(); ++i) {
        if (!Chunks[i].bDetached && Chunks[i].AccumulatedDamage >= DamageThreshold) {
            const FVector worldCentroid = compXf.TransformPosition(Chunks[i].LocalChunk.centroid);
            FVector impulseDir = (worldCentroid - WorldPos).GetSafeNormal(1e-6, FVector::UpVector);
            const double scale = (i == bestIdx) ? 1.0 : 0.6;
            const FVector impulse = impulseDir * (static_cast<double>(ImpulseStrength) * scale);
            DetachChunk(i, impulse, WorldPos, false, World);
        }
    }
}

void UVioDestructibleComponent::ApplyRadialDamage(const FVector& Origin,
                                                  float RadiusCm,
                                                  float BaseDamage,
                                                  float ImpulseStrength,
                                                  UWorld* World) {
    if (BaseDamage <= 0.0f || RadiusCm <= 0.0f || Chunks.empty()) return;

    const FTransform compXf = GetComponentTransform();
    const double radius = static_cast<double>(RadiusCm);

    std::vector<float> directDmg(Chunks.size(), 0.0f);
    std::vector<float> neighborDmg(Chunks.size(), 0.0f);
    std::vector<double> worldDists(Chunks.size(), radius);

    for (size_t i = 0; i < Chunks.size(); ++i) {
        if (Chunks[i].bDetached) continue;
        const FVector worldCentroid = compXf.TransformPosition(Chunks[i].LocalChunk.centroid);
        const double dist = (worldCentroid - Origin).Size();
        worldDists[i] = dist;
        if (dist < radius) {
            const float falloff = static_cast<float>(FMath::Clamp(1.0 - (dist / radius), 0.0, 1.0));
            const float dmg = BaseDamage * falloff;
            directDmg[i] = dmg;
            constexpr float kRadialNeighborFactor = 0.25f;
            for (size_t nb : Chunks[i].NeighborChunkIndices) {
                if (nb < Chunks.size() && !Chunks[nb].bDetached) {
                    neighborDmg[nb] += dmg * kRadialNeighborFactor;
                }
            }
        }
    }

    for (size_t i = 0; i < Chunks.size(); ++i) {
        if (Chunks[i].bDetached) continue;
        const float total = directDmg[i] + neighborDmg[i];
        if (total <= 0.0f) continue;
        Chunks[i].AccumulatedDamage += total;
    }

    for (size_t i = 0; i < Chunks.size(); ++i) {
        if (!Chunks[i].bDetached && Chunks[i].AccumulatedDamage >= DamageThreshold) {
            const FVector worldCentroid = compXf.TransformPosition(Chunks[i].LocalChunk.centroid);
            FVector dir = (worldCentroid - Origin).GetSafeNormal(1e-6, FVector::UpVector);
            const double falloff = FMath::Clamp(1.0 - (worldDists[i] / std::max(radius, 1.0)), 0.2, 1.0);
            const FVector impulse = dir * (static_cast<double>(ImpulseStrength) * falloff);
            DetachChunk(i, impulse, worldCentroid, true, World);
        }
    }
}

void UVioDestructibleComponent::TickDestructible(float Dt, UWorld* World) {
    if (Dt < 0.0f || Chunks.empty()) return;

    const FTransform compXf = GetComponentTransform();
    const FQuat invCompRot = compXf.GetRotation().Inverse();
    bool bAnyExpired = false;

    for (size_t i = 0; i < Chunks.size(); ++i) {
        FVioDestructibleChunkState& chunk = Chunks[i];
        if (!chunk.bDetached || chunk.bExpired) continue;

        chunk.DebrisAge += Dt;
        if (DebrisLifetimeSeconds > 0.0f && chunk.DebrisAge >= DebrisLifetimeSeconds) {
            chunk.bExpired = true;
            if (FProcMeshSection* sec = GetProcMeshSection(static_cast<int32>(i))) {
                sec->bSectionVisible = false;
                sec->bEnableCollision = false;
            }
            if (World && chunk.RigidBodyId.IsValid()) {
                World->GetArticulatedPhysics().RemoveBody(chunk.RigidBodyId);
                chunk.RigidBodyId = ooo::Uuid7::Nil();
            }
            bAnyExpired = true;
            continue;
        }

        if (!World || !chunk.RigidBodyId.IsValid()) continue;

        const ooo::FVioArticulatedBody* body = World->GetArticulatedPhysics().FindBody(chunk.RigidBodyId);
        if (!body) continue;

        const FVector localBodyPos = compXf.InverseTransformPosition(body->position);
        const FQuat localBodyRot = (invCompRot * body->rotation).GetNormalized();
        const FVector centroid = chunk.LocalChunk.centroid;

        chunk.CurrentLocalTransform = FTransform(localBodyRot,
                                                 localBodyPos - localBodyRot.RotateVector(centroid),
                                                 FVector::OneVector);

        const int32 vCount = chunk.RestVertices.Num();
        TArray<FVector> transformedVerts;
        TArray<FVector> transformedNormals;
        TArray<FProcMeshTangent> transformedTangents;
        transformedVerts.SetNum(vCount);
        transformedNormals.SetNum(vCount);
        transformedTangents.SetNum(vCount);

        for (int32 v = 0; v < vCount; ++v) {
            transformedVerts[v] = localBodyPos + localBodyRot.RotateVector(chunk.RestVertices[v] - centroid);
            transformedNormals[v] = localBodyRot.RotateVector(chunk.RestNormals[v]).GetSafeNormal(1e-8, FVector::UpVector);
            transformedTangents[v] = FProcMeshTangent(
                localBodyRot.RotateVector(chunk.RestTangents[v].TangentX).GetSafeNormal(1e-8, FVector::ForwardVector),
                chunk.RestTangents[v].bFlipTangentY);
        }

        UpdateMeshSection(static_cast<int32>(i),
                          transformedVerts,
                          transformedNormals,
                          chunk.RestUVs,
                          chunk.RestColors,
                          transformedTangents);
    }

    if (bAnyExpired) {
        GeometryRevision++;
        UpdateBounds();
        MarkRenderStateDirty();
    }
}

int32 UVioDestructibleComponent::GetDetachedChunkCount() const {
    int32 count = 0;
    for (const auto& c : Chunks) {
        if (c.bDetached) ++count;
    }
    return count;
}

FVioDestructibleChunkState* UVioDestructibleComponent::FindChunkById(const ooo::Uuid7& Id) {
    if (!Id.IsValid()) return nullptr;
    for (auto& c : Chunks) {
        if (c.ChunkId == Id) return &c;
    }
    return nullptr;
}

const FVioDestructibleChunkState* UVioDestructibleComponent::FindChunkById(const ooo::Uuid7& Id) const {
    if (!Id.IsValid()) return nullptr;
    for (const auto& c : Chunks) {
        if (c.ChunkId == Id) return &c;
    }
    return nullptr;
}

// ============================================================================
// UVioWaterBodyComponent
// ============================================================================

UVioWaterBodyComponent::UVioWaterBodyComponent()
    : WaterBodyId(ooo::Uuid7::New()) {
    // 4 default multi-directional ocean/lake Gerstner waves
    Waves.Add(FVioGerstnerWave(FVector2D(1.0, 0.2),   14.0f, 950.0f, 0.35f, 1.0f));
    Waves.Add(FVioGerstnerWave(FVector2D(0.3, 1.0),    9.0f, 620.0f, 0.30f, 1.1f));
    Waves.Add(FVioGerstnerWave(FVector2D(-0.7, 0.7),   5.5f, 340.0f, 0.25f, 1.25f));
    Waves.Add(FVioGerstnerWave(FVector2D(0.8, -0.6),   2.8f, 175.0f, 0.20f, 1.4f));
}

void UVioWaterBodyComponent::InitWaterSurface(int Nx, int Ny, float InCellSizeCm) {
    GridNx = std::max(2, Nx);
    GridNy = std::max(2, Ny);
    CellSizeCm = std::max(1.0f, InCellSizeCm);
    WaveTime = 0.0;

    // Reset to 4 default realistic Gerstner waves
    Waves.Empty();
    Waves.Add(FVioGerstnerWave(FVector2D(1.0, 0.2),   14.0f, 950.0f, 0.35f, 1.0f));
    Waves.Add(FVioGerstnerWave(FVector2D(0.3, 1.0),    9.0f, 620.0f, 0.30f, 1.1f));
    Waves.Add(FVioGerstnerWave(FVector2D(-0.7, 0.7),   5.5f, 340.0f, 0.25f, 1.25f));
    Waves.Add(FVioGerstnerWave(FVector2D(0.8, -0.6),   2.8f, 175.0f, 0.20f, 1.4f));

    const size_t total = static_cast<size_t>(GridNx) * static_cast<size_t>(GridNy);
    PrevHeight.assign(total, 0.0f);
    CurrHeight.assign(total, 0.0f);
    NextHeight_.assign(total, 0.0f);

    CachedUVs_.SetNum(static_cast<int32>(total));
    CachedColors_.SetNum(static_cast<int32>(total));
    const double invW = 1.0 / static_cast<double>(std::max(1, GridNx - 1));
    const double invH = 1.0 / static_cast<double>(std::max(1, GridNy - 1));
    for (int32 iy = 0; iy < GridNy; ++iy) {
        for (int32 ix = 0; ix < GridNx; ++ix) {
            const int32 idx = iy * GridNx + ix;
            CachedUVs_[idx] = FVector2D(static_cast<double>(ix) * invW,
                                        static_cast<double>(iy) * invH);
            CachedColors_[idx] = FColor(40, 145, 195, 220);
        }
    }

    CachedTriangles_.Reset((GridNx - 1) * (GridNy - 1) * 6);
    for (int32 iy = 0; iy < GridNy - 1; ++iy) {
        for (int32 ix = 0; ix < GridNx - 1; ++ix) {
            const int32 v00 = iy * GridNx + ix;
            const int32 v10 = iy * GridNx + (ix + 1);
            const int32 v11 = (iy + 1) * GridNx + (ix + 1);
            const int32 v01 = (iy + 1) * GridNx + ix;
            CachedTriangles_.Add(v00);
            CachedTriangles_.Add(v10);
            CachedTriangles_.Add(v11);
            CachedTriangles_.Add(v00);
            CachedTriangles_.Add(v11);
            CachedTriangles_.Add(v01);
        }
    }

    RebuildWaterMesh(true);
}

void UVioWaterBodyComponent::EvaluateGerstnerLocal(double LocalX,
                                                   double LocalY,
                                                   FVector& OutDisplacement,
                                                   FVector& OutNormal) const {
    OutDisplacement = FVector::ZeroVector;
    FVector dPdx(1.0, 0.0, 0.0);
    FVector dPdy(0.0, 1.0, 0.0);

    const int32 numWaves = Waves.Num();
    if (numWaves <= 0) {
        OutNormal = FVector::UpVector;
        return;
    }

    const double invWaveCount = 1.0 / static_cast<double>(numWaves);
    for (int32 i = 0; i < numWaves; ++i) {
        const FVioGerstnerWave& w = Waves[i];
        const double amp = static_cast<double>(w.AmplitudeCm);
        if (std::fabs(amp) <= 1e-8) continue;

        const double dirLen = w.Direction.Size();
        const double dx = (dirLen > 1e-8) ? (w.Direction.X / dirLen) : 1.0;
        const double dy = (dirLen > 1e-8) ? (w.Direction.Y / dirLen) : 0.0;

        const double wavelength = std::max(static_cast<double>(w.WavelengthCm), 1.0);
        const double k = (2.0 * PI) / wavelength;
        const double omega = std::sqrt(980.0 * k) * static_cast<double>(w.Speed);
        const double steepness = FMath::Clamp(static_cast<double>(w.Steepness), 0.0, 0.95);

        // Normalized steepness keeps sum(Q_i * k_i * A_i) <= 1 so wave crests never loop
        const double qa = steepness * invWaveCount / k;
        const double qka = steepness * invWaveCount;
        const double ka = k * amp;

        const double phase = k * (dx * LocalX + dy * LocalY) - omega * WaveTime;
        const double s = std::sin(phase);
        const double c = std::cos(phase);

        OutDisplacement.X += qa * dx * c;
        OutDisplacement.Y += qa * dy * c;
        OutDisplacement.Z += amp * s;

        dPdx.X -= qka * dx * dx * s;
        dPdx.Y -= qka * dx * dy * s;
        dPdx.Z += ka * dx * c;

        dPdy.X -= qka * dx * dy * s;
        dPdy.Y -= qka * dy * dy * s;
        dPdy.Z += ka * dy * c;
    }

    OutNormal = FVector::CrossProduct(dPdx, dPdy).GetSafeNormal(1e-8, FVector::UpVector);
    if (OutNormal.Z < 0.0) OutNormal = -OutNormal;
}

double UVioWaterBodyComponent::SampleRippleLocalBilinear(double LocalX, double LocalY) const {
    if (GridNx < 2 || GridNy < 2 || CurrHeight.size() < static_cast<size_t>(GridNx) * static_cast<size_t>(GridNy)) {
        return 0.0;
    }

    const double cell = static_cast<double>(CellSizeCm);
    const double originX = -0.5 * static_cast<double>(GridNx - 1) * cell;
    const double originY = -0.5 * static_cast<double>(GridNy - 1) * cell;

    const double gx = (LocalX - originX) / cell;
    const double gy = (LocalY - originY) / cell;
    if (gx < 0.0 || gy < 0.0 || gx > static_cast<double>(GridNx - 1) || gy > static_cast<double>(GridNy - 1)) {
        return 0.0;
    }

    const int32 x0 = FMath::Clamp(static_cast<int32>(std::floor(gx)), 0, GridNx - 2);
    const int32 y0 = FMath::Clamp(static_cast<int32>(std::floor(gy)), 0, GridNy - 2);
    const int32 x1 = x0 + 1;
    const int32 y1 = y0 + 1;

    const double fx = FMath::Clamp(gx - static_cast<double>(x0), 0.0, 1.0);
    const double fy = FMath::Clamp(gy - static_cast<double>(y0), 0.0, 1.0);

    const double h00 = static_cast<double>(CurrHeight[static_cast<size_t>(y0 * GridNx + x0)]);
    const double h10 = static_cast<double>(CurrHeight[static_cast<size_t>(y0 * GridNx + x1)]);
    const double h01 = static_cast<double>(CurrHeight[static_cast<size_t>(y1 * GridNx + x0)]);
    const double h11 = static_cast<double>(CurrHeight[static_cast<size_t>(y1 * GridNx + x1)]);

    const double hx0 = h00 + (h10 - h00) * fx;
    const double hx1 = h01 + (h11 - h01) * fx;
    return hx0 + (hx1 - hx0) * fy;
}

double UVioWaterBodyComponent::EvaluateTotalLocalHeight(double LocalX, double LocalY) const {
    FVector disp;
    FVector unusedN;
    EvaluateGerstnerLocal(LocalX, LocalY, disp, unusedN);
    return disp.Z + SampleRippleLocalBilinear(LocalX, LocalY);
}

void UVioWaterBodyComponent::AddSplashImpulse(const FVector& WorldPos, float RadiusCm, float StrengthCm) {
    if (GridNx < 3 || GridNy < 3 || RadiusCm <= 0.0f || CurrHeight.empty()) return;

    const FVector localPos = GetComponentTransform().InverseTransformPosition(WorldPos);
    const double cell = static_cast<double>(CellSizeCm);
    const double originX = -0.5 * static_cast<double>(GridNx - 1) * cell;
    const double originY = -0.5 * static_cast<double>(GridNy - 1) * cell;

    const double r = std::max(static_cast<double>(RadiusCm), 1.0);
    const double sigma = std::max(r * 0.45, 1.0);
    const double invTwoSigma2 = 0.5 / (sigma * sigma);
    const double cutoff2 = (r * 1.5) * (r * 1.5);

    const int32 minIx = FMath::Clamp(static_cast<int32>(std::floor((localPos.X - r * 1.5 - originX) / cell)), 1, GridNx - 2);
    const int32 maxIx = FMath::Clamp(static_cast<int32>(std::ceil((localPos.X + r * 1.5 - originX) / cell)), 1, GridNx - 2);
    const int32 minIy = FMath::Clamp(static_cast<int32>(std::floor((localPos.Y - r * 1.5 - originY) / cell)), 1, GridNy - 2);
    const int32 maxIy = FMath::Clamp(static_cast<int32>(std::ceil((localPos.Y + r * 1.5 - originY) / cell)), 1, GridNy - 2);

    for (int32 iy = minIy; iy <= maxIy; ++iy) {
        const double py = originY + static_cast<double>(iy) * cell;
        const double dy = py - localPos.Y;
        for (int32 ix = minIx; ix <= maxIx; ++ix) {
            const double px = originX + static_cast<double>(ix) * cell;
            const double dx = px - localPos.X;
            const double d2 = dx * dx + dy * dy;
            if (d2 > cutoff2) continue;

            const double weight = std::exp(-d2 * invTwoSigma2);
            const size_t idx = static_cast<size_t>(iy * GridNx + ix);
            const float updated = CurrHeight[idx] + static_cast<float>(static_cast<double>(StrengthCm) * weight);
            CurrHeight[idx] = FMath::Clamp(updated, -MaxRippleAmplitudeCm, MaxRippleAmplitudeCm);
        }
    }
}

void UVioWaterBodyComponent::SampleWaterHeightAndNormal(const FVector& WorldXY,
                                                        double& OutHeightZ,
                                                        FVector& OutNormal) const {
    const FTransform compXf = GetComponentTransform();
    const FVector localP = compXf.InverseTransformPosition(WorldXY);

    const double hCenter = EvaluateTotalLocalHeight(localP.X, localP.Y);
    const double eps = std::max(1.0, 0.25 * static_cast<double>(CellSizeCm));
    const double dhdx = (EvaluateTotalLocalHeight(localP.X + eps, localP.Y) -
                         EvaluateTotalLocalHeight(localP.X - eps, localP.Y)) / (2.0 * eps);
    const double dhdy = (EvaluateTotalLocalHeight(localP.X, localP.Y + eps) -
                         EvaluateTotalLocalHeight(localP.X, localP.Y - eps)) / (2.0 * eps);

    const FVector localNormal = FVector(-dhdx, -dhdy, 1.0).GetSafeNormal(1e-8, FVector::UpVector);
    const FVector worldSurface = compXf.TransformPosition(FVector(localP.X, localP.Y, hCenter));

    OutHeightZ = worldSurface.Z;
    OutNormal = compXf.GetRotation().RotateVector(localNormal).GetSafeNormal(1e-8, FVector::UpVector);
}

void UVioWaterBodyComponent::RebuildWaterMesh(bool bCreateSection) {
    if (GridNx < 2 || GridNy < 2) return;

    const int32 total = GridNx * GridNy;
    const double cell = static_cast<double>(CellSizeCm);
    const double originX = -0.5 * static_cast<double>(GridNx - 1) * cell;
    const double originY = -0.5 * static_cast<double>(GridNy - 1) * cell;

    TArray<FVector> verts;
    TArray<FVector> normals;
    TArray<FProcMeshTangent> tangents;
    verts.SetNum(total);
    normals.SetNum(total);
    tangents.SetNum(total);

    for (int32 iy = 0; iy < GridNy; ++iy) {
        const double py = originY + static_cast<double>(iy) * cell;
        for (int32 ix = 0; ix < GridNx; ++ix) {
            const double px = originX + static_cast<double>(ix) * cell;
            const int32 idx = iy * GridNx + ix;

            FVector gDisp;
            FVector gNorm;
            EvaluateGerstnerLocal(px, py, gDisp, gNorm);

            const double rippleZ = (static_cast<size_t>(idx) < CurrHeight.size())
                ? static_cast<double>(CurrHeight[static_cast<size_t>(idx)])
                : 0.0;

            verts[idx] = FVector(px + gDisp.X, py + gDisp.Y, gDisp.Z + rippleZ);

            // Combine Gerstner analytical normal with finite-difference ripple slope
            double rSlopeX = 0.0;
            double rSlopeY = 0.0;
            if (!CurrHeight.empty()) {
                const int32 ixL = std::max(0, ix - 1);
                const int32 ixR = std::min(GridNx - 1, ix + 1);
                const int32 iyD = std::max(0, iy - 1);
                const int32 iyU = std::min(GridNy - 1, iy + 1);
                const double dxSpan = std::max(1, ixR - ixL) * cell;
                const double dySpan = std::max(1, iyU - iyD) * cell;
                rSlopeX = (static_cast<double>(CurrHeight[static_cast<size_t>(iy * GridNx + ixR)]) -
                           static_cast<double>(CurrHeight[static_cast<size_t>(iy * GridNx + ixL)])) / dxSpan;
                rSlopeY = (static_cast<double>(CurrHeight[static_cast<size_t>(iyU * GridNx + ix)]) -
                           static_cast<double>(CurrHeight[static_cast<size_t>(iyD * GridNx + ix)])) / dySpan;
            }

            FVector combinedN = FVector(gNorm.X - rSlopeX * gNorm.Z,
                                        gNorm.Y - rSlopeY * gNorm.Z,
                                        gNorm.Z).GetSafeNormal(1e-8, FVector::UpVector);
            normals[idx] = combinedN;

            FVector tanX = (FVector::ForwardVector - combinedN * combinedN.X).GetSafeNormal(1e-8, FVector::ForwardVector);
            tangents[idx] = FProcMeshTangent(tanX, false);
        }
    }

    if (bCreateSection) {
        CreateMeshSection(0, verts, CachedTriangles_, normals, CachedUVs_, CachedColors_, tangents, false);
    } else {
        UpdateMeshSection(0, verts, normals, CachedUVs_, CachedColors_, tangents);
    }
}

void UVioWaterBodyComponent::TickWater(float Dt) {
    if (Dt <= 0.0f) return;

    WaveTime += static_cast<double>(Dt);

    // Advance damped 2D shallow-water wave PDE with CFL stability substepping
    if (GridNx >= 3 && GridNy >= 3 && CurrHeight.size() == static_cast<size_t>(GridNx) * static_cast<size_t>(GridNy)) {
        const float dx = std::max(CellSizeCm, 1.0f);
        const float c = std::max(WaveSpeedCmPerSec, 0.0f);
        const float maxCourant = 0.42f;
        const float rawCourant = (c * Dt) / dx;
        const int32 substeps = FMath::Clamp(static_cast<int32>(std::ceil(rawCourant / maxCourant)), 1, 16);
        const float subDt = Dt / static_cast<float>(substeps);

        const float alpha = FMath::Clamp((c * subDt / dx) * (c * subDt / dx), 0.0f, 0.22f);
        const float damp = std::exp(-std::max(0.0f, RippleDamping) * subDt);

        if (NextHeight_.size() != CurrHeight.size()) {
            NextHeight_.assign(CurrHeight.size(), 0.0f);
        }

        for (int32 step = 0; step < substeps; ++step) {
            std::fill(NextHeight_.begin(), NextHeight_.end(), 0.0f);
            for (int32 iy = 1; iy < GridNy - 1; ++iy) {
                for (int32 ix = 1; ix < GridNx - 1; ++ix) {
                    const size_t idx = static_cast<size_t>(iy * GridNx + ix);
                    const float h = CurrHeight[idx];
                    const float lap = CurrHeight[idx - 1] + CurrHeight[idx + 1] +
                                      CurrHeight[idx - static_cast<size_t>(GridNx)] +
                                      CurrHeight[idx + static_cast<size_t>(GridNx)] -
                                      4.0f * h;
                    float hNext = (2.0f * h - PrevHeight[idx] + alpha * lap) * damp;
                    if (!std::isfinite(hNext)) hNext = 0.0f;
                    NextHeight_[idx] = FMath::Clamp(hNext, -MaxRippleAmplitudeCm, MaxRippleAmplitudeCm);
                }
            }
            PrevHeight.swap(CurrHeight);
            CurrHeight.swap(NextHeight_);
        }
    }

    if (GridNx >= 2 && GridNy >= 2) {
        RebuildWaterMesh(false);
    }
}

// ============================================================================
// UVioBuoyancyComponent
// ============================================================================

ooo::Uuid7 UVioBuoyancyComponent::AddPontoon(const FVector& LocalOffset,
                                                float RadiusCm,
                                                float BuoyancyCoefficient) {
    FVioBuoyancyPontoon p(LocalOffset, RadiusCm, BuoyancyCoefficient);
    const ooo::Uuid7 id = p.PontoonId;
    Pontoons.Add(std::move(p));
    return id;
}

FVioBuoyancyPontoon* UVioBuoyancyComponent::FindPontoonById(const ooo::Uuid7& Id) {
    if (!Id.IsValid()) return nullptr;
    for (int32 i = 0; i < Pontoons.Num(); ++i) {
        if (Pontoons[i].PontoonId == Id) return &Pontoons[i];
    }
    return nullptr;
}

const FVioBuoyancyPontoon* UVioBuoyancyComponent::FindPontoonById(const ooo::Uuid7& Id) const {
    if (!Id.IsValid()) return nullptr;
    for (int32 i = 0; i < Pontoons.Num(); ++i) {
        if (Pontoons[i].PontoonId == Id) return &Pontoons[i];
    }
    return nullptr;
}

void UVioBuoyancyComponent::TickBuoyancy(float Dt,
                                         const UVioWaterBodyComponent* WaterBody,
                                         UWorld* World) {
    if (Dt <= 0.0f || !WaterBody) return;

    const double dt = static_cast<double>(Dt);

    ooo::FVioArticulatedBody* linkedBody = nullptr;
    if (World && LinkedRigidBodyId.IsValid()) {
        linkedBody = World->GetArticulatedPhysics().FindBody(LinkedRigidBodyId);
    }

    AActor* owner = GetOwner();
    if (!linkedBody && (!owner || !owner->GetRootComponent())) {
        return;
    }

    FVector pos = FVector::ZeroVector;
    FQuat rot = FQuat::Identity;
    FVector vel = Velocity;
    FVector angVel = AngularVelocity;
    double effMass = std::max(0.1, static_cast<double>(Mass));

    if (linkedBody) {
        pos = linkedBody->position;
        rot = linkedBody->rotation.GetNormalized();
        vel = linkedBody->linear_velocity;
        angVel = linkedBody->angular_velocity;
        effMass = std::max(0.1, linkedBody->mass);
    } else {
        pos = owner->GetActorLocation();
        rot = owner->GetRootComponent()->GetComponentQuat().GetNormalized();
    }

    // Use a single default center pontoon if user has not configured explicit pontoons
    FVioBuoyancyPontoon fallbackPontoon(FVector::ZeroVector, 40.0f, 1.0f);
    const int32 numPontoons = Pontoons.IsEmpty() ? 1 : Pontoons.Num();
    const double rhoKgPerCm3 = std::max(0.0, static_cast<double>(WaterDensity)) * 0.001;
    const double gAbs = std::fabs(static_cast<double>(GravityZ));
    const double massPerPontoon = effMass / static_cast<double>(numPontoons);

    FVector totalBuoyAndDragForce = FVector::ZeroVector;
    FVector totalTorque = FVector::ZeroVector;
    double submergedSum = 0.0;
    double approxInertia = effMass * 1000.0;

    for (int32 i = 0; i < numPontoons; ++i) {
        const FVioBuoyancyPontoon& p = Pontoons.IsEmpty() ? fallbackPontoon : Pontoons[i];
        const double radius = std::max(static_cast<double>(p.RadiusCm), 1.0);
        const FVector r = rot.RotateVector(p.LocalOffset);
        const FVector worldPontoonPos = pos + r;

        approxInertia += massPerPontoon * (r.SizeSquared() + 0.4 * radius * radius);

        double waterZ = 0.0;
        FVector waterNormal = FVector::UpVector;
        WaterBody->SampleWaterHeightAndNormal(worldPontoonPos, waterZ, waterNormal);

        const double depth = waterZ - worldPontoonPos.Z;
        const double submerged = FMath::Clamp((depth + radius) / (2.0 * radius), 0.0, 1.0);
        submergedSum += submerged;

        if (submerged <= 0.0) continue;

        // Exact Archimedes displaced sphere volume * water density * g
        const double sphereVolCm3 = (4.0 / 3.0) * PI * radius * radius * radius;
        const double buoyMag = sphereVolCm3 * rhoKgPerCm3 * gAbs * submerged *
                               std::max(0.0, static_cast<double>(p.BuoyancyCoefficient));
        const FVector buoyForce(0.0, 0.0, buoyMag);

        // Local pontoon velocity + clamped linear/quadratic hydrodynamic drag
        const FVector localVel = vel + FVector::CrossProduct(angVel, r);
        const double speed = localVel.Size();
        const double rawDragRate = static_cast<double>(std::max(0.0f, LinearDrag)) * submerged * (1.0 + 0.005 * speed);
        const double clampedDragRate = std::min(rawDragRate, 0.85 / std::max(dt, 1e-4));
        const FVector dragForce = -localVel * (massPerPontoon * clampedDragRate);

        const FVector pontoonForce = buoyForce + dragForce;
        totalBuoyAndDragForce += pontoonForce;
        totalTorque += FVector::CrossProduct(r, pontoonForce);
    }

    const double avgSubmerged = submergedSum / static_cast<double>(numPontoons);

    if (linkedBody) {
        // Apply Archimedes force + hydrodynamic drag + torque to the articulated rigid body
        auto& phys = World->GetArticulatedPhysics();
        phys.ApplyForce(LinkedRigidBodyId, totalBuoyAndDragForce);

        const double angDragRate = static_cast<double>(std::max(0.0f, AngularDrag)) * avgSubmerged;
        FVector angDragTorque = -angVel * (approxInertia * std::min(angDragRate, 0.85 / std::max(dt, 1e-4)));
        phys.ApplyTorque(LinkedRigidBodyId, totalTorque + angDragTorque);

        Velocity = linkedBody->linear_velocity;
        AngularVelocity = linkedBody->angular_velocity;
        if (owner && owner->GetRootComponent()) {
            owner->SetActorLocationAndRotation(linkedBody->position, linkedBody->rotation);
        }
    } else {
        // Direct semi-implicit Euler integration on the owning actor
        const FVector netForce = totalBuoyAndDragForce + FVector(0.0, 0.0, effMass * static_cast<double>(GravityZ));
        Velocity += (netForce / effMass) * dt;
        AngularVelocity += (totalTorque / std::max(approxInertia, 1.0)) * dt;

        const double angDamp = std::exp(-static_cast<double>(std::max(0.0f, AngularDrag)) * (0.05 + avgSubmerged) * dt);
        AngularVelocity *= angDamp;

        pos += Velocity * dt;
        const double omegaLen = AngularVelocity.Size();
        if (omegaLen > 1e-8) {
            const double angle = std::min(omegaLen * dt, 0.5);
            const FQuat dq(AngularVelocity / omegaLen, angle);
            rot = (dq * rot).GetNormalized();
        }

        owner->SetActorLocationAndRotation(pos, rot);
    }
}

void UWorld::ApplyRadialExplosionEffects(const FVector& Origin,
                                         float RadiusCm,
                                         float Strength,
                                         float DestructibleDamage,
                                         bool bAsImpulse,
                                         bool bLinearFalloff,
                                         bool bVelChange,
                                         AActor* IgnoreOwner) {
    if (RadiusCm <= 0.0f) return;
    const double radius = static_cast<double>(RadiusCm);
    const double radiusSq = radius * radius;

    // 1. Blast pre-existing dynamic articulated bodies (debris, crates, physics hulls, ragdolls)
    if (!FMath::IsNearlyZero(static_cast<double>(Strength))) {
        auto& phys = GetArticulatedPhysics();
        std::vector<ooo::Uuid7> bodyIds;
        bodyIds.reserve(phys.BodyCount());
        for (const auto& [bid, body] : phys.Bodies()) {
            if (body.type == ooo::VioBodyType::Dynamic) {
                bodyIds.push_back(bid);
            }
        }
        for (const ooo::Uuid7& bid : bodyIds) {
            const ooo::FVioArticulatedBody* body = phys.FindBody(bid);
            if (!body || body->type != ooo::VioBodyType::Dynamic) continue;
            const FVector delta = body->position - Origin;
            const double d2 = delta.SizeSquared();
            if (d2 > radiusSq) continue;
            const double d = std::sqrt(std::max(d2, 0.0));
            const double scale = bLinearFalloff ? FMath::Clamp(1.0 - d / radius, 0.0, 1.0) : 1.0;
            const FVector dir = (d > 1e-5) ? (delta / d) : FVector::UpVector;
            double mag = static_cast<double>(Strength) * scale;
            if (bAsImpulse && bVelChange) mag *= body->mass;
            if (bAsImpulse) {
                phys.ApplyImpulse(bid, dir * mag, body->position, true);
            } else {
                phys.ApplyForce(bid, dir * mag);
            }
        }
    }

    // 2. Fracture intact Voronoi destructibles and blast cloth meshes within radius
    for (UPrimitiveComponent* prim : PrimitiveComponents) {
        if (!IsValid(prim)) continue;
        if (IgnoreOwner && prim->GetOwner() == IgnoreOwner) continue;

        if (bAsImpulse && DestructibleDamage > 0.0f) {
            if (auto* dest = Cast<UVioDestructibleComponent>(prim)) {
                dest->ApplyRadialDamage(Origin, RadiusCm, DestructibleDamage, Strength, this);
            }
        }
        if (bAsImpulse && !FMath::IsNearlyZero(static_cast<double>(Strength))) {
            if (auto* cloth = Cast<UVioClothComponent>(prim)) {
                const FVector localOrigin = cloth->GetComponentTransform().InverseTransformPosition(Origin);
                cloth->Sim.ApplyRadialImpulse(localOrigin, radius, static_cast<double>(Strength), bLinearFalloff);
            }
        }
    }
}
