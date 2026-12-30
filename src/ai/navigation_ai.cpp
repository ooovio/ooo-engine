#include "ue/AI/NavigationSystem.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/BrainComponent.h"
#include "ue/BehaviorTree/BehaviorTreeTypes.h"
#include "ue/GameFramework/Character.h"
#include "ue/ProceduralMeshComponent.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/uasset_data_decoders.h"
#include "ooovio/vio_dynamic_mesh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_set>

// ============================================================================
// UNavigationSystemV1 — Multi-Level Layered Polygon NavMesh + Dynamic Obstacles
// ============================================================================
void UNavigationSystemV1::BuildColumnSpans(UWorld* World, int32 GX, int32 GY) {
    FNavColumn& col = ColumnAt(GX, GY);
    col.Spans.clear();
    if (!World) return;

    static const std::unordered_set<const void*> kNoIgnored;
    const uint32_t channel_bit = (1u << static_cast<uint32_t>(ECC_WorldStatic));

    const double cx = Config.BoundsMin.X + (static_cast<double>(GX) + 0.5) * Config.CellSize;
    const double cy = Config.BoundsMin.Y + (static_cast<double>(GY) + 0.5) * Config.CellSize;

    const double clearance_bottom = Config.MaxStepHeight * 0.5 + 5.0;
    const double clearance_height = std::max(10.0, Config.AgentHeight - clearance_bottom);
    const double clearance_half_z = clearance_height * 0.5;
    ooovio::CollisionShapeDesc clear_shape;
    clear_shape.kind = ooovio::CollisionShapeKind::Box;
    clear_shape.extent = FVector(Config.AgentRadius, Config.AgentRadius, clearance_half_z);

    // Iterative downward ray-marching to discover all stacked walkable surfaces (bridges, overpasses, floors)
    struct RawHit {
        double z = 0.0;
        double normal_z = 0.0;
    };
    std::vector<RawHit> hits;
    double cur_z = Config.BoundsMax.Z;
    for (int iter = 0; iter < 16 && cur_z > Config.BoundsMin.Z + 1.0; ++iter) {
        ooovio::BVHRayHit hit;
        if (!World->Collision.LineTraceSingle(FVector(cx, cy, cur_z),
                                              FVector(cx, cy, Config.BoundsMin.Z),
                                              channel_bit, kNoIgnored, kNoIgnored, hit)) {
            break;
        }
        hits.push_back({hit.impact_point.Z, hit.impact_normal.Z});
        cur_z = hit.impact_point.Z - 4.0;
    }

    // Also sample walkable top surfaces of runtime UVioDynamicMeshComponent & UProceduralMeshComponent islands
    auto rayTriVertical = [&](const FVector& v0, const FVector& v1, const FVector& v2) {
        const double min_x = std::min({v0.X, v1.X, v2.X});
        const double max_x = std::max({v0.X, v1.X, v2.X});
        if (cx < min_x || cx > max_x) return;
        const double min_y = std::min({v0.Y, v1.Y, v2.Y});
        const double max_y = std::max({v0.Y, v1.Y, v2.Y});
        if (cy < min_y || cy > max_y) return;
        const double det = (v1.Y - v2.Y) * (v0.X - v2.X) + (v2.X - v1.X) * (v0.Y - v2.Y);
        if (std::fabs(det) < 1e-6) return;
        const double l0 = ((v1.Y - v2.Y) * (cx - v2.X) + (v2.X - v1.X) * (cy - v2.Y)) / det;
        const double l1 = ((v2.Y - v0.Y) * (cx - v2.X) + (v0.X - v2.X) * (cy - v2.Y)) / det;
        const double l2 = 1.0 - l0 - l1;
        if (l0 < -1e-4 || l1 < -1e-4 || l2 < -1e-4) return;
        const double z = l0 * v0.Z + l1 * v1.Z + l2 * v2.Z;
        if (z < Config.BoundsMin.Z || z > Config.BoundsMax.Z) return;
        const FVector n = FVector::CrossProduct(v1 - v0, v2 - v0).GetSafeNormal();
        const double nz = std::fabs(n.Z);
        if (nz >= Config.MaxWalkableSlopeCos) {
            hits.push_back({z, nz});
        }
    };
    for (UPrimitiveComponent* pc : World->PrimitiveComponents) {
        if (!pc) continue;
        if (auto* dm = Cast<UVioDynamicMeshComponent>(pc)) {
            const FTransform xf = dm->GetComponentTransform();
            const int32 nt = dm->Triangles.Num() / 3;
            for (int32 t = 0; t < nt; ++t) {
                const int32 i0 = dm->Triangles[t * 3 + 0];
                const int32 i1 = dm->Triangles[t * 3 + 1];
                const int32 i2 = dm->Triangles[t * 3 + 2];
                if (dm->Positions.IsValidIndex(i0) &&
                    dm->Positions.IsValidIndex(i1) &&
                    dm->Positions.IsValidIndex(i2)) {
                    rayTriVertical(xf.TransformPosition(dm->Positions[i0]),
                                   xf.TransformPosition(dm->Positions[i1]),
                                   xf.TransformPosition(dm->Positions[i2]));
                }
            }
        } else if (auto* pm = Cast<UProceduralMeshComponent>(pc)) {
            const FTransform xf = pm->GetComponentTransform();
            for (int32 si = 0; si < pm->GetNumSections(); ++si) {
                const FProcMeshSection* sec = pm->GetProcMeshSection(si);
                if (!sec) continue;
                const int32 nt = sec->ProcIndexBuffer.Num() / 3;
                for (int32 t = 0; t < nt; ++t) {
                    const int32 i0 = sec->ProcIndexBuffer[t * 3 + 0];
                    const int32 i1 = sec->ProcIndexBuffer[t * 3 + 1];
                    const int32 i2 = sec->ProcIndexBuffer[t * 3 + 2];
                    if (sec->ProcVertexBuffer.IsValidIndex(i0) &&
                        sec->ProcVertexBuffer.IsValidIndex(i1) &&
                        sec->ProcVertexBuffer.IsValidIndex(i2)) {
                        rayTriVertical(xf.TransformPosition(sec->ProcVertexBuffer[i0].Position),
                                       xf.TransformPosition(sec->ProcVertexBuffer[i1].Position),
                                       xf.TransformPosition(sec->ProcVertexBuffer[i2].Position));
                    }
                }
            }
        }
    }
    if (hits.size() > 1u) {
        std::sort(hits.begin(), hits.end(), [](const RawHit& a, const RawHit& b) { return a.z > b.z; });
    }

    // Evaluate each hit from top to bottom, checking vertical headroom against the lowest surface strictly above
    for (size_t hi = 0; hi < hits.size(); ++hi) {
        if (hits[hi].normal_z < Config.MaxWalkableSlopeCos) continue;
        const double floor_z = hits[hi].z;
        double ceiling_z = Config.BoundsMax.Z;
        if (hi > 0) {
            ceiling_z = hits[hi - 1].z;
        }
        // Require sufficient vertical headroom under any ceiling/bridge above
        if (ceiling_z - floor_z < Config.AgentHeight) continue;

        // Obstacle clearance box check above the walkable surface
        const FVector clear_center(cx, cy, floor_z + clearance_bottom + clearance_half_z);
        if (World->Collision.OverlapBlockingTest(clear_center, FQuat::Identity, clear_shape,
                                                 channel_bit, kNoIgnored, kNoIgnored)) {
            continue;
        }

        bool duplicate = false;
        for (const auto& existing : col.Spans) {
            if (std::fabs(existing.FloorZ - floor_z) < 10.0) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;

        FNavSpan sp;
        sp.FloorZ = floor_z;
        sp.CeilingZ = ceiling_z;
        sp.AreaFlags = 1;
        sp.AreaCost = 1.0f;
        col.Spans.push_back(sp);
    }

    std::sort(col.Spans.begin(), col.Spans.end(),
              [](const FNavSpan& a, const FNavSpan& b) { return a.FloorZ < b.FloorZ; });
}

void UNavigationSystemV1::ApplyDynamicObstaclesToColumns(int32 MinGX, int32 MaxGX, int32 MinGY, int32 MaxGY) {
    for (int32 gy = MinGY; gy <= MaxGY; ++gy) {
        const double cy = Config.BoundsMin.Y + (static_cast<double>(gy) + 0.5) * Config.CellSize;
        for (int32 gx = MinGX; gx <= MaxGX; ++gx) {
            const double cx = Config.BoundsMin.X + (static_cast<double>(gx) + 0.5) * Config.CellSize;
            FNavColumn& col = ColumnAt(gx, gy);
            for (auto& sp : col.Spans) {
                sp.AreaFlags = 1;
                sp.AreaCost = 1.0f;
                for (const auto& obs : DynamicObstacles_) {
                    if (!obs.Bounds.IsValid) continue;
                    const double pad = Config.AgentRadius * 0.5;
                    if (cx >= obs.Bounds.Min.X - pad && cx <= obs.Bounds.Max.X + pad &&
                        cy >= obs.Bounds.Min.Y - pad && cy <= obs.Bounds.Max.Y + pad &&
                        sp.FloorZ + Config.AgentHeight >= obs.Bounds.Min.Z &&
                        sp.FloorZ <= obs.Bounds.Max.Z) {
                        if (obs.bBlocksPath) {
                            sp.AreaFlags = 0;
                            break;
                        } else {
                            sp.AreaCost = std::max(sp.AreaCost, obs.CostMultiplier);
                        }
                    }
                }
            }
        }
    }
}

void UNavigationSystemV1::RebuildPolygonsAndRegions() {
    Polygons_.clear();
    if (!IsBuilt()) return;

    // 1. Flood-fill connected height-compatible walkable spans into RegionIds
    for (auto& col : Columns_) {
        for (auto& sp : col.Spans) { sp.RegionId = 0; sp.PolyId = 0; }
    }
    uint32 next_region = 1;
    struct SpanCoord { int32 gx, gy, si; };
    static constexpr int32 kOrtho[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    for (int32 gy = 0; gy < GridHeight_; ++gy) {
        for (int32 gx = 0; gx < GridWidth_; ++gx) {
            auto& col = ColumnAt(gx, gy);
            for (int32 si = 0; si < static_cast<int32>(col.Spans.size()); ++si) {
                auto& sp = col.Spans[static_cast<size_t>(si)];
                if (sp.AreaFlags == 0 || sp.RegionId != 0) continue;
                const uint32 rid = next_region++;
                sp.RegionId = rid;
                std::queue<SpanCoord> q;
                q.push({gx, gy, si});
                while (!q.empty()) {
                    SpanCoord c = q.front();
                    q.pop();
                    for (const auto& d : kOrtho) {
                        const int32 nx = c.gx + d[0];
                        const int32 ny = c.gy + d[1];
                        if (!IsValidCell(nx, ny)) continue;
                        auto& ncol = ColumnAt(nx, ny);
                        for (int32 nsi = 0; nsi < static_cast<int32>(ncol.Spans.size()); ++nsi) {
                            auto& nsp = ncol.Spans[static_cast<size_t>(nsi)];
                            if (nsp.AreaFlags == 0 || nsp.RegionId != 0) continue;
                            if (CanStepBetweenSpans(c.gx, c.gy, c.si, nx, ny, nsi)) {
                                nsp.RegionId = rid;
                                q.push({nx, ny, nsi});
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Greedy maximal rectangular convex polygon merging per region (Recast-style tile polygons)
    uint32 next_poly = 1;
    for (int32 gy = 0; gy < GridHeight_; ++gy) {
        for (int32 gx = 0; gx < GridWidth_; ++gx) {
            auto& col = ColumnAt(gx, gy);
            for (int32 si = 0; si < static_cast<int32>(col.Spans.size()); ++si) {
                auto& sp = col.Spans[static_cast<size_t>(si)];
                if (sp.AreaFlags == 0 || sp.PolyId != 0) continue;
                const uint32 rid = sp.RegionId;
                const double base_z = sp.FloorZ;

                // Expand X while spans match region & height tolerance
                int32 max_x = gx;
                while (max_x + 1 < GridWidth_) {
                    int32 nsi = FindMatchingSpanIndex(max_x + 1, gy, base_z, Config.MaxStepHeight);
                    if (nsi < 0) break;
                    const auto& nsp = ColumnAt(max_x + 1, gy).Spans[static_cast<size_t>(nsi)];
                    if (nsp.AreaFlags == 0 || nsp.RegionId != rid || nsp.PolyId != 0) break;
                    ++max_x;
                }
                // Expand Y across [gx..max_x]
                int32 max_y = gy;
                while (max_y + 1 < GridHeight_) {
                    bool row_ok = true;
                    for (int32 tx = gx; tx <= max_x; ++tx) {
                        int32 nsi = FindMatchingSpanIndex(tx, max_y + 1, base_z, Config.MaxStepHeight);
                        if (nsi < 0) { row_ok = false; break; }
                        const auto& nsp = ColumnAt(tx, max_y + 1).Spans[static_cast<size_t>(nsi)];
                        if (nsp.AreaFlags == 0 || nsp.RegionId != rid || nsp.PolyId != 0) { row_ok = false; break; }
                    }
                    if (!row_ok) break;
                    ++max_y;
                }

                const uint32 pid = next_poly++;
                double z_sum = 0.0;
                int32 z_cnt = 0;
                for (int32 ty = gy; ty <= max_y; ++ty) {
                    for (int32 tx = gx; tx <= max_x; ++tx) {
                        int32 nsi = FindMatchingSpanIndex(tx, ty, base_z, Config.MaxStepHeight);
                        if (nsi >= 0) {
                            auto& nsp = ColumnAt(tx, ty).Spans[static_cast<size_t>(nsi)];
                            nsp.PolyId = pid;
                            z_sum += nsp.FloorZ;
                            ++z_cnt;
                        }
                    }
                }
                FNavPolygon poly;
                poly.PolyId = pid;
                poly.RegionId = rid;
                poly.MinGX = gx;
                poly.MinGY = gy;
                poly.MaxGX = max_x;
                poly.MaxGY = max_y;
                poly.AvgZ = (z_cnt > 0) ? (z_sum / static_cast<double>(z_cnt)) : base_z;
                poly.Center = FVector(
                    Config.BoundsMin.X + (static_cast<double>(gx + max_x + 1) * 0.5) * Config.CellSize,
                    Config.BoundsMin.Y + (static_cast<double>(gy + max_y + 1) * 0.5) * Config.CellSize,
                    poly.AvgZ);
                Polygons_.push_back(std::move(poly));
            }
        }
    }

    // 3. Populate polygon adjacency graph across shared height-compatible border spans
    for (int32 gy = 0; gy < GridHeight_; ++gy) {
        for (int32 gx = 0; gx < GridWidth_; ++gx) {
            const auto& col = ColumnAt(gx, gy);
            for (int32 si = 0; si < static_cast<int32>(col.Spans.size()); ++si) {
                const auto& sp = col.Spans[static_cast<size_t>(si)];
                if (sp.PolyId == 0) continue;
                for (const auto& d : kOrtho) {
                    const int32 nx = gx + d[0];
                    const int32 ny = gy + d[1];
                    if (!IsValidCell(nx, ny)) continue;
                    const auto& ncol = ColumnAt(nx, ny);
                    for (int32 nsi = 0; nsi < static_cast<int32>(ncol.Spans.size()); ++nsi) {
                        const auto& nsp = ncol.Spans[static_cast<size_t>(nsi)];
                        if (nsp.PolyId == 0 || nsp.PolyId == sp.PolyId) continue;
                        if (CanStepBetweenSpans(gx, gy, si, nx, ny, nsi)) {
                            auto& nbrs = Polygons_[sp.PolyId - 1].Neighbors;
                            if (std::find(nbrs.begin(), nbrs.end(), nsp.PolyId) == nbrs.end()) {
                                nbrs.push_back(nsp.PolyId);
                            }
                        }
                    }
                }
            }
        }
    }
}

void UNavigationSystemV1::BuildNavMesh(UWorld* World, const FNavMeshConfig& InConfig) {
    Config = InConfig;
    Config.CellSize = std::max(5.0, Config.CellSize);
    Config.AgentRadius = std::max(1.0, Config.AgentRadius);
    Config.AgentHeight = std::max(Config.MaxStepHeight + 10.0, Config.AgentHeight);

    const double span_x = std::max(Config.CellSize, Config.BoundsMax.X - Config.BoundsMin.X);
    const double span_y = std::max(Config.CellSize, Config.BoundsMax.Y - Config.BoundsMin.Y);
    GridWidth_ = std::max(1, static_cast<int32>(std::ceil(span_x / Config.CellSize)));
    GridHeight_ = std::max(1, static_cast<int32>(std::ceil(span_y / Config.CellSize)));

    Columns_.assign(static_cast<size_t>(GridWidth_ * GridHeight_), FNavColumn{});
    bBuilt_ = true;

    if (!World) return;

    for (int32 gy = 0; gy < GridHeight_; ++gy) {
        for (int32 gx = 0; gx < GridWidth_; ++gx) {
            BuildColumnSpans(World, gx, gy);
        }
    }
    if (!DynamicObstacles_.empty()) {
        ApplyDynamicObstaclesToColumns(0, GridWidth_ - 1, 0, GridHeight_ - 1);
    }
    RebuildPolygonsAndRegions();
}

void UNavigationSystemV1::RebuildNavMeshRegion(UWorld* World, const FBox& DirtyBounds) {
    if (!World || !IsBuilt() || !DirtyBounds.IsValid) return;

    int32 min_gx = FMath::Clamp(static_cast<int32>(std::floor((DirtyBounds.Min.X - Config.BoundsMin.X) / Config.CellSize)) - 1, 0, GridWidth_ - 1);
    int32 max_gx = FMath::Clamp(static_cast<int32>(std::floor((DirtyBounds.Max.X - Config.BoundsMin.X) / Config.CellSize)) + 1, 0, GridWidth_ - 1);
    int32 min_gy = FMath::Clamp(static_cast<int32>(std::floor((DirtyBounds.Min.Y - Config.BoundsMin.Y) / Config.CellSize)) - 1, 0, GridHeight_ - 1);
    int32 max_gy = FMath::Clamp(static_cast<int32>(std::floor((DirtyBounds.Max.Y - Config.BoundsMin.Y) / Config.CellSize)) + 1, 0, GridHeight_ - 1);

    for (int32 gy = min_gy; gy <= max_gy; ++gy) {
        for (int32 gx = min_gx; gx <= max_gx; ++gx) {
            BuildColumnSpans(World, gx, gy);
        }
    }
    ApplyDynamicObstaclesToColumns(min_gx, max_gx, min_gy, max_gy);
    RebuildPolygonsAndRegions();
}

ooovio::Uuid7 UNavigationSystemV1::AddDynamicObstacle(const FBox& Bounds, bool bBlocksPath, float CostMultiplier) {
    FNavDynamicObstacle obs;
    obs.ObstacleId = ooovio::Uuid7::New();
    obs.Bounds = Bounds;
    obs.bBlocksPath = bBlocksPath;
    obs.CostMultiplier = std::max(1.0f, CostMultiplier);
    DynamicObstacles_.push_back(obs);
    if (IsBuilt()) {
        ApplyDynamicObstaclesToColumns(0, GridWidth_ - 1, 0, GridHeight_ - 1);
        RebuildPolygonsAndRegions();
    }
    return obs.ObstacleId;
}

bool UNavigationSystemV1::UpdateDynamicObstacle(const ooovio::Uuid7& ObstacleId, const FBox& NewBounds) {
    for (auto& obs : DynamicObstacles_) {
        if (obs.ObstacleId == ObstacleId) {
            obs.Bounds = NewBounds;
            if (IsBuilt()) {
                ApplyDynamicObstaclesToColumns(0, GridWidth_ - 1, 0, GridHeight_ - 1);
                RebuildPolygonsAndRegions();
            }
            return true;
        }
    }
    return false;
}

bool UNavigationSystemV1::RemoveDynamicObstacle(const ooovio::Uuid7& ObstacleId) {
    for (auto it = DynamicObstacles_.begin(); it != DynamicObstacles_.end(); ++it) {
        if (it->ObstacleId == ObstacleId) {
            DynamicObstacles_.erase(it);
            if (IsBuilt()) {
                ApplyDynamicObstaclesToColumns(0, GridWidth_ - 1, 0, GridHeight_ - 1);
                RebuildPolygonsAndRegions();
            }
            return true;
        }
    }
    return false;
}

ooovio::Uuid7 UNavigationSystemV1::AddNavLink(const FVector& Start, const FVector& End,
                                              bool bBidirectional, double TraversalCost) {
    FNavOffMeshLink link;
    link.LinkId = ooovio::Uuid7::New();
    link.Start = Start;
    link.End = End;
    link.bBidirectional = bBidirectional;
    link.TraversalCost = std::max(1.0, TraversalCost);
    OffMeshLinks_.push_back(link);
    return link.LinkId;
}

bool UNavigationSystemV1::RemoveNavLink(const ooovio::Uuid7& LinkId) {
    for (auto it = OffMeshLinks_.begin(); it != OffMeshLinks_.end(); ++it) {
        if (it->LinkId == LinkId) {
            OffMeshLinks_.erase(it);
            return true;
        }
    }
    return false;
}

bool UNavigationSystemV1::WorldToGrid(const FVector& WorldPos, int32& OutGX, int32& OutGY) const {
    if (!IsBuilt()) return false;
    OutGX = static_cast<int32>(std::floor((WorldPos.X - Config.BoundsMin.X) / Config.CellSize));
    OutGY = static_cast<int32>(std::floor((WorldPos.Y - Config.BoundsMin.Y) / Config.CellSize));
    return IsValidCell(OutGX, OutGY);
}

FVector UNavigationSystemV1::SpanToWorld(int32 GX, int32 GY, double FloorZ) const {
    const double cx = Config.BoundsMin.X + (static_cast<double>(GX) + 0.5) * Config.CellSize;
    const double cy = Config.BoundsMin.Y + (static_cast<double>(GY) + 0.5) * Config.CellSize;
    return FVector(cx, cy, FloorZ);
}

int32 UNavigationSystemV1::FindMatchingSpanIndex(int32 GX, int32 GY, double TargetZ, double MaxVerticalDiff) const {
    if (!IsValidCell(GX, GY)) return INDEX_NONE;
    const auto& spans = ColumnAt(GX, GY).Spans;
    int32 best = INDEX_NONE;
    double best_dz = MaxVerticalDiff + 1e-3;
    for (int32 i = 0; i < static_cast<int32>(spans.size()); ++i) {
        if (spans[static_cast<size_t>(i)].AreaFlags == 0) continue;
        const double dz = std::fabs(spans[static_cast<size_t>(i)].FloorZ - TargetZ);
        if (dz <= best_dz) {
            best_dz = dz;
            best = i;
        }
    }
    return best;
}

bool UNavigationSystemV1::IsPointWalkable(const FVector& WorldPoint, double* OutHeightZ) const {
    int32 gx = 0, gy = 0;
    if (!WorldToGrid(WorldPoint, gx, gy)) return false;
    const auto& spans = ColumnAt(gx, gy).Spans;
    int32 best = INDEX_NONE;
    double best_dz = std::numeric_limits<double>::max();
    for (int32 i = 0; i < static_cast<int32>(spans.size()); ++i) {
        if (spans[static_cast<size_t>(i)].AreaFlags == 0) continue;
        double dz = std::fabs(spans[static_cast<size_t>(i)].FloorZ - WorldPoint.Z);
        if (dz < best_dz) { best_dz = dz; best = i; }
    }
    if (best < 0) return false;
    if (OutHeightZ) *OutHeightZ = spans[static_cast<size_t>(best)].FloorZ;
    return true;
}

int32 UNavigationSystemV1::GetLayerCountAt(const FVector& WorldPoint) const {
    int32 gx = 0, gy = 0;
    if (!WorldToGrid(WorldPoint, gx, gy)) return 0;
    int32 cnt = 0;
    for (const auto& sp : ColumnAt(gx, gy).Spans) {
        if (sp.AreaFlags != 0) ++cnt;
    }
    return cnt;
}

int32 UNavigationSystemV1::GetTotalSpanCount() const {
    int32 total = 0;
    for (const auto& col : Columns_) {
        for (const auto& sp : col.Spans) {
            if (sp.AreaFlags != 0) ++total;
        }
    }
    return total;
}

int32 UNavigationSystemV1::GetWalkableCellCount() const {
    int32 count = 0;
    for (const auto& col : Columns_) {
        for (const auto& sp : col.Spans) {
            if (sp.AreaFlags != 0) { ++count; break; }
        }
    }
    return count;
}

bool UNavigationSystemV1::FindNearestWalkableSpan(const FVector& WorldPos, int32 MaxSearchRadius,
                                                  int32& OutGX, int32& OutGY, int32& OutSpanIdx) const {
    if (!IsBuilt()) return false;
    int32 raw_x = static_cast<int32>(std::floor((WorldPos.X - Config.BoundsMin.X) / Config.CellSize));
    int32 raw_y = static_cast<int32>(std::floor((WorldPos.Y - Config.BoundsMin.Y) / Config.CellSize));
    const int32 clamped_x = FMath::Clamp(raw_x, 0, GridWidth_ - 1);
    const int32 clamped_y = FMath::Clamp(raw_y, 0, GridHeight_ - 1);

    auto pickBestInCol = [&](int32 x, int32 y, double& out_score) -> int32 {
        const auto& spans = ColumnAt(x, y).Spans;
        int32 best_si = INDEX_NONE;
        double best_sc = std::numeric_limits<double>::max();
        for (int32 si = 0; si < static_cast<int32>(spans.size()); ++si) {
            if (spans[static_cast<size_t>(si)].AreaFlags == 0) continue;
            const FVector sp_pos = SpanToWorld(x, y, spans[static_cast<size_t>(si)].FloorZ);
            const double dx = sp_pos.X - WorldPos.X;
            const double dy = sp_pos.Y - WorldPos.Y;
            const double dz = sp_pos.Z - WorldPos.Z;
            const double sc = dx * dx + dy * dy + dz * dz * 4.0; // prioritize layer Z match
            if (sc < best_sc) { best_sc = sc; best_si = si; }
        }
        out_score = best_sc;
        return best_si;
    };

    double best_score = std::numeric_limits<double>::max();
    int32 best_x = 0, best_y = 0, best_si = INDEX_NONE;

    for (int32 r = 0; r <= MaxSearchRadius; ++r) {
        for (int32 dy = -r; dy <= r; ++dy) {
            for (int32 dx = -r; dx <= r; ++dx) {
                if (r > 0 && std::abs(dx) != r && std::abs(dy) != r) continue;
                int32 nx = clamped_x + dx;
                int32 ny = clamped_y + dy;
                if (!IsValidCell(nx, ny)) continue;
                double sc = 0.0;
                int32 si = pickBestInCol(nx, ny, sc);
                if (si >= 0 && sc < best_score) {
                    best_score = sc;
                    best_x = nx; best_y = ny; best_si = si;
                }
            }
        }
        if (best_si >= 0 && best_score < Config.CellSize * Config.CellSize * 4.0) break;
    }

    if (best_si < 0) return false;
    OutGX = best_x; OutGY = best_y; OutSpanIdx = best_si;
    return true;
}

bool UNavigationSystemV1::CanStepBetweenSpans(int32 AX, int32 AY, int32 ASpan,
                                              int32 BX, int32 BY, int32 BSpan) const {
    if (!IsValidCell(AX, AY) || !IsValidCell(BX, BY)) return false;
    const auto& col_a = ColumnAt(AX, AY);
    const auto& col_b = ColumnAt(BX, BY);
    if (ASpan < 0 || ASpan >= static_cast<int32>(col_a.Spans.size())) return false;
    if (BSpan < 0 || BSpan >= static_cast<int32>(col_b.Spans.size())) return false;
    const auto& a = col_a.Spans[static_cast<size_t>(ASpan)];
    const auto& b = col_b.Spans[static_cast<size_t>(BSpan)];
    if (a.AreaFlags == 0 || b.AreaFlags == 0) return false;
    if (std::fabs(a.FloorZ - b.FloorZ) > Config.MaxStepHeight) return false;
    const double portal_floor = std::max(a.FloorZ, b.FloorZ);
    const double portal_ceil = std::min(a.CeilingZ, b.CeilingZ);
    if (portal_ceil - portal_floor < Config.AgentHeight) return false;

    const int32 dx = BX - AX;
    const int32 dy = BY - AY;
    if (dx != 0 && dy != 0) {
        const double mid_z = 0.5 * (a.FloorZ + b.FloorZ);
        if (FindMatchingSpanIndex(AX + dx, AY, mid_z, Config.MaxStepHeight) < 0) return false;
        if (FindMatchingSpanIndex(AX, AY + dy, mid_z, Config.MaxStepHeight) < 0) return false;
    }
    return true;
}

bool UNavigationSystemV1::HasClearLineOfSight(UWorld* World, const FVector& A, const FVector& B) const {
    const FVector delta(B.X - A.X, B.Y - A.Y, 0.0);
    const double dist2d = delta.Size();
    if (dist2d < 1e-3) return std::fabs(B.Z - A.Z) <= Config.MaxStepHeight;

    const FVector dir2d = delta / dist2d;
    const FVector perp(-dir2d.Y, dir2d.X, 0.0);

    const double step = std::max(5.0, Config.CellSize * 0.25);
    const int32 num_steps = std::max(2, static_cast<int32>(std::ceil(dist2d / step)));
    double prev_z = A.Z;

    for (int32 i = 0; i <= num_steps; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(num_steps);
        const double exp_z = A.Z + (B.Z - A.Z) * t;
        const FVector p(A.X + delta.X * t, A.Y + delta.Y * t, exp_z);

        int32 gx = 0, gy = 0;
        if (!WorldToGrid(p, gx, gy)) return false;
        int32 si = FindMatchingSpanIndex(gx, gy, exp_z, Config.MaxStepHeight);
        if (si < 0) return false;
        const auto& sp = ColumnAt(gx, gy).Spans[static_cast<size_t>(si)];
        if (std::fabs(sp.FloorZ - prev_z) > Config.MaxStepHeight) return false;
        prev_z = sp.FloorZ;

        const double side_off = Config.AgentRadius * 0.5;
        int32 lx = 0, ly = 0, rx = 0, ry = 0;
        if (!WorldToGrid(p + perp * side_off, lx, ly) ||
            FindMatchingSpanIndex(lx, ly, sp.FloorZ, Config.MaxStepHeight) < 0) return false;
        if (!WorldToGrid(p - perp * side_off, rx, ry) ||
            FindMatchingSpanIndex(rx, ry, sp.FloorZ, Config.MaxStepHeight) < 0) return false;
    }

    if (World) {
        static const std::unordered_set<const void*> kNoIgnored;
        const uint32_t channel_bit = (1u << static_cast<uint32_t>(ECC_WorldStatic));
        const double waist_z = Config.MaxStepHeight + 25.0;
        const double offsets[3] = {0.0, Config.AgentRadius * 0.9, -Config.AgentRadius * 0.9};
        for (double off : offsets) {
            const FVector r0 = A + perp * off + FVector(0.0, 0.0, waist_z);
            const FVector r1 = B + perp * off + FVector(0.0, 0.0, waist_z);
            if (World->Collision.LineTraceTest(r0, r1, channel_bit, kNoIgnored, kNoIgnored)) {
                return false;
            }
        }
    }
    return true;
}

bool UNavigationSystemV1::FindPathToLocationSynchronously(UWorld* World,
                                                          const FVector& Start,
                                                          const FVector& End,
                                                          TArray<FVector>& OutPoints) {
    OutPoints.Empty();
    if (!World) return false;

    if (!IsBuilt()) {
        FNavMeshConfig auto_cfg = Config;
        const double pad = 1000.0;
        auto_cfg.BoundsMin = FVector(FMath::Min(Start.X, End.X) - pad,
                                     FMath::Min(Start.Y, End.Y) - pad,
                                     FMath::Min(Start.Z, End.Z) - 500.0);
        auto_cfg.BoundsMax = FVector(FMath::Max(Start.X, End.X) + pad,
                                     FMath::Max(Start.Y, End.Y) + pad,
                                     FMath::Max(Start.Z, End.Z) + 1000.0);
        BuildNavMesh(World, auto_cfg);
    }

    int32 sx = 0, sy = 0, ssi = 0, ex = 0, ey = 0, esi = 0;
    if (!FindNearestWalkableSpan(Start, 8, sx, sy, ssi)) return false;
    if (!FindNearestWalkableSpan(End, 8, ex, ey, esi)) return false;

    const double start_z = ColumnAt(sx, sy).Spans[static_cast<size_t>(ssi)].FloorZ;
    const double end_z = ColumnAt(ex, ey).Spans[static_cast<size_t>(esi)].FloorZ;

    if (sx == ex && sy == ey && ssi == esi) {
        OutPoints.Add(FVector(Start.X, Start.Y, start_z));
        OutPoints.Add(FVector(End.X, End.Y, end_z));
        return true;
    }

    // Build flat node table across all walkable spans in all layers
    const int32 total_cols = GridWidth_ * GridHeight_;
    std::vector<int32> col_base(static_cast<size_t>(total_cols + 1), 0);
    for (int32 ci = 0; ci < total_cols; ++ci) {
        col_base[static_cast<size_t>(ci + 1)] = col_base[static_cast<size_t>(ci)] +
            static_cast<int32>(Columns_[static_cast<size_t>(ci)].Spans.size());
    }
    const int32 total_nodes = col_base[static_cast<size_t>(total_cols)];
    if (total_nodes <= 0) return false;

    auto nodeId = [&](int32 gx, int32 gy, int32 si) -> int32 {
        return col_base[static_cast<size_t>(gy * GridWidth_ + gx)] + si;
    };
    struct NodeInfo { int32 gx, gy, si; };
    std::vector<NodeInfo> nodes(static_cast<size_t>(total_nodes));
    for (int32 gy = 0; gy < GridHeight_; ++gy) {
        for (int32 gx = 0; gx < GridWidth_; ++gx) {
            const int32 cnt = static_cast<int32>(ColumnAt(gx, gy).Spans.size());
            const int32 base = col_base[static_cast<size_t>(gy * GridWidth_ + gx)];
            for (int32 si = 0; si < cnt; ++si) {
                nodes[static_cast<size_t>(base + si)] = {gx, gy, si};
            }
        }
    }

    const int32 start_node = nodeId(sx, sy, ssi);
    const int32 goal_node = nodeId(ex, ey, esi);
    const FVector goal_world = SpanToWorld(ex, ey, end_z);

    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> g_score(static_cast<size_t>(total_nodes), kInf);
    std::vector<int32> parent(static_cast<size_t>(total_nodes), INDEX_NONE);
    std::vector<uint8> closed(static_cast<size_t>(total_nodes), 0u);

    struct OpenNode {
        double f;
        int32 idx;
        bool operator>(const OpenNode& o) const { return f > o.f; }
    };
    std::priority_queue<OpenNode, std::vector<OpenNode>, std::greater<OpenNode>> open_set;

    auto heuristic = [&](int32 nid) -> double {
        const auto& ni = nodes[static_cast<size_t>(nid)];
        const double z = ColumnAt(ni.gx, ni.gy).Spans[static_cast<size_t>(ni.si)].FloorZ;
        return FVector::Distance(SpanToWorld(ni.gx, ni.gy, z), goal_world);
    };

    g_score[static_cast<size_t>(start_node)] = 0.0;
    open_set.push({heuristic(start_node), start_node});

    static constexpr int32 kDirs[8][2] = {
        { 1,  0}, {-1,  0}, { 0,  1}, { 0, -1},
        { 1,  1}, { 1, -1}, {-1,  1}, {-1, -1}
    };

    // Index off-mesh NavLinks onto nearest 3D layered spans
    std::vector<std::vector<std::pair<int32, double>>> link_edges;
    if (!OffMeshLinks_.empty()) {
        link_edges.resize(static_cast<size_t>(total_nodes));
        for (const auto& link : OffMeshLinks_) {
            int32 ax = 0, ay = 0, asi = 0, bx = 0, by = 0, bsi = 0;
            if (FindNearestWalkableSpan(link.Start, 4, ax, ay, asi) &&
                FindNearestWalkableSpan(link.End, 4, bx, by, bsi)) {
                int32 a_node = nodeId(ax, ay, asi);
                int32 b_node = nodeId(bx, by, bsi);
                link_edges[static_cast<size_t>(a_node)].push_back({b_node, link.TraversalCost});
                if (link.bBidirectional) {
                    link_edges[static_cast<size_t>(b_node)].push_back({a_node, link.TraversalCost});
                }
            }
        }
    }

    bool found = false;
    while (!open_set.empty()) {
        const OpenNode cur = open_set.top();
        open_set.pop();

        if (cur.idx == goal_node) { found = true; break; }
        if (closed[static_cast<size_t>(cur.idx)]) continue;
        closed[static_cast<size_t>(cur.idx)] = 1u;

        const auto& cni = nodes[static_cast<size_t>(cur.idx)];
        const auto& csp = ColumnAt(cni.gx, cni.gy).Spans[static_cast<size_t>(cni.si)];
        const double cur_g = g_score[static_cast<size_t>(cur.idx)];

        for (const auto& d : kDirs) {
            const int32 nx = cni.gx + d[0];
            const int32 ny = cni.gy + d[1];
            if (!IsValidCell(nx, ny)) continue;
            const auto& ncol = ColumnAt(nx, ny);
            for (int32 nsi = 0; nsi < static_cast<int32>(ncol.Spans.size()); ++nsi) {
                if (!CanStepBetweenSpans(cni.gx, cni.gy, cni.si, nx, ny, nsi)) continue;
                const int32 nidx = nodeId(nx, ny, nsi);
                if (closed[static_cast<size_t>(nidx)]) continue;

                const double step_dist = (d[0] != 0 && d[1] != 0)
                    ? (Config.CellSize * 1.4142135623730951)
                    : Config.CellSize;
                const auto& nsp = ncol.Spans[static_cast<size_t>(nsi)];
                const double dz = nsp.FloorZ - csp.FloorZ;
                const double move_cost = std::sqrt(step_dist * step_dist + dz * dz) * static_cast<double>(nsp.AreaCost);
                const double tentative_g = cur_g + move_cost;
                if (tentative_g < g_score[static_cast<size_t>(nidx)]) {
                    g_score[static_cast<size_t>(nidx)] = tentative_g;
                    parent[static_cast<size_t>(nidx)] = cur.idx;
                    open_set.push({tentative_g + heuristic(nidx), nidx});
                }
            }
        }

        if (!link_edges.empty()) {
            for (const auto& edge : link_edges[static_cast<size_t>(cur.idx)]) {
                const int32 nidx = edge.first;
                if (closed[static_cast<size_t>(nidx)]) continue;
                const double tentative_g = cur_g + edge.second;
                if (tentative_g < g_score[static_cast<size_t>(nidx)]) {
                    g_score[static_cast<size_t>(nidx)] = tentative_g;
                    parent[static_cast<size_t>(nidx)] = cur.idx;
                    open_set.push({tentative_g + heuristic(nidx), nidx});
                }
            }
        }
    }

    if (!found) return false;

    std::vector<FVector> raw_pts;
    for (int32 cur = goal_node; cur != INDEX_NONE; cur = parent[static_cast<size_t>(cur)]) {
        const auto& ni = nodes[static_cast<size_t>(cur)];
        raw_pts.push_back(SpanToWorld(ni.gx, ni.gy, ColumnAt(ni.gx, ni.gy).Spans[static_cast<size_t>(ni.si)].FloorZ));
        if (cur == start_node) break;
    }
    std::reverse(raw_pts.begin(), raw_pts.end());
    if (raw_pts.empty()) return false;

    raw_pts.front() = FVector(Start.X, Start.Y, start_z);
    raw_pts.back() = FVector(End.X, End.Y, end_z);

    // 3D Z-aware string-pulling / funnel line-of-sight smoothing
    OutPoints.Add(raw_pts.front());
    size_t anchor = 0;
    const size_t n = raw_pts.size();
    while (anchor + 1 < n) {
        size_t best_next = anchor + 1;
        for (size_t cand = n - 1; cand > anchor + 1; --cand) {
            if (HasClearLineOfSight(World, raw_pts[anchor], raw_pts[cand])) {
                best_next = cand;
                break;
            }
        }
        OutPoints.Add(raw_pts[best_next]);
        anchor = best_next;
    }

    return OutPoints.Num() >= 2;
}

// ============================================================================
// UBlackboardComponent
// ============================================================================
bool UBlackboardComponent::GetValueAsBool(FName Key, bool DefaultValue) const {
    auto it = Values_.find(Key);
    if (it != Values_.end()) {
        if (const auto* p = std::get_if<bool>(&it->second)) return *p;
    }
    return DefaultValue;
}

int32 UBlackboardComponent::GetValueAsInt(FName Key, int32 DefaultValue) const {
    auto it = Values_.find(Key);
    if (it != Values_.end()) {
        if (const auto* p = std::get_if<int32>(&it->second)) return *p;
    }
    return DefaultValue;
}

float UBlackboardComponent::GetValueAsFloat(FName Key, float DefaultValue) const {
    auto it = Values_.find(Key);
    if (it != Values_.end()) {
        if (const auto* p = std::get_if<float>(&it->second)) return *p;
    }
    return DefaultValue;
}

FString UBlackboardComponent::GetValueAsString(FName Key, const FString& DefaultValue) const {
    auto it = Values_.find(Key);
    if (it != Values_.end()) {
        if (const auto* p = std::get_if<FString>(&it->second)) return *p;
    }
    return DefaultValue;
}

FVector UBlackboardComponent::GetValueAsVector(FName Key, const FVector& DefaultValue) const {
    auto it = Values_.find(Key);
    if (it != Values_.end()) {
        if (const auto* p = std::get_if<FVector>(&it->second)) return *p;
    }
    return DefaultValue;
}

UObject* UBlackboardComponent::GetValueAsObject(FName Key) const {
    auto it = Values_.find(Key);
    if (it != Values_.end()) {
        if (const auto* p = std::get_if<UObject*>(&it->second)) return *p;
    }
    return nullptr;
}

// ============================================================================
// Behavior Tree Nodes & UBehaviorTree
// ============================================================================
EBTNodeResult BTSelector::Execute(FBTExecutionContext& Context) {
    for (int32 i = ActiveChildIndex; i < Children.Num(); ++i) {
        if (!Children[i]) continue;
        EBTNodeResult res = Children[i]->Execute(Context);
        if (res == EBTNodeResult::InProgress) {
            ActiveChildIndex = i;
            return EBTNodeResult::InProgress;
        }
        if (res == EBTNodeResult::Succeeded) {
            ActiveChildIndex = 0;
            return EBTNodeResult::Succeeded;
        }
    }
    ActiveChildIndex = 0;
    return EBTNodeResult::Failed;
}

void BTSelector::Reset() {
    ActiveChildIndex = 0;
    for (auto& c : Children) {
        if (c) c->Reset();
    }
}

EBTNodeResult BTSequence::Execute(FBTExecutionContext& Context) {
    for (int32 i = ActiveChildIndex; i < Children.Num(); ++i) {
        if (!Children[i]) continue;
        EBTNodeResult res = Children[i]->Execute(Context);
        if (res == EBTNodeResult::InProgress) {
            ActiveChildIndex = i;
            return EBTNodeResult::InProgress;
        }
        if (res == EBTNodeResult::Failed) {
            ActiveChildIndex = 0;
            return EBTNodeResult::Failed;
        }
    }
    ActiveChildIndex = 0;
    return EBTNodeResult::Succeeded;
}

void BTSequence::Reset() {
    ActiveChildIndex = 0;
    for (auto& c : Children) {
        if (c) c->Reset();
    }
}

std::shared_ptr<BTDecorator> BTDecorator::MakeBlackboardBoolCheck(FName Key, bool bExpectedValue,
                                                                  std::shared_ptr<BTNode> InChild) {
    return std::make_shared<BTDecorator>(
        FString::Printf(TEXT("CheckBB_%s"), *Key.ToString()),
        [Key, bExpectedValue](const FBTExecutionContext& Ctx) -> bool {
            if (!Ctx.Blackboard) return false;
            return Ctx.Blackboard->GetValueAsBool(Key, false) == bExpectedValue;
        },
        std::move(InChild),
        false);
}

EBTNodeResult BTDecorator::Execute(FBTExecutionContext& Context) {
    bool pass = Condition ? Condition(Context) : true;
    if (bInvertCondition) pass = !pass;
    if (!pass || !Child) {
        if (Child) Child->Reset();
        return EBTNodeResult::Failed;
    }
    return Child->Execute(Context);
}

void BTDecorator::Reset() {
    if (Child) Child->Reset();
}

EBTNodeResult BTTask::Execute(FBTExecutionContext& Context) {
    if (!TaskFn) return EBTNodeResult::Failed;
    return TaskFn(Context);
}

namespace {
thread_local UBTTask_BlueprintBase* g_active_bp_bt_task = nullptr;
} // namespace

UBTTask_BlueprintBase* UBTTask_BlueprintBase::GetActiveTask() {
    return g_active_bp_bt_task;
}

void UBTTask_BlueprintBase::FinishExecute(bool bSuccess) {
    bFinished = true;
    bLastSuccess = bSuccess;
}

EBTNodeResult UBTTask_BlueprintBase::Execute(FBTExecutionContext& Context) {
    if (!BlueprintAsset) return EBTNodeResult::Failed;
    ooovio::RegisterBlueprintRuntimeNatives();

    AAIController* aic = Context.OwnerController;
    APawn* pawn = aic ? aic->GetPawn() : nullptr;
    UObject* vm_ctx = aic ? static_cast<UObject*>(aic) : static_cast<UObject*>(pawn);

    UBTTask_BlueprintBase* prev_active = g_active_bp_bt_task;
    g_active_bp_bt_task = this;

    if (!bExecuting) {
        bExecuting = true;
        bFinished = false;
        bLastSuccess = false;
        auto it = BlueprintAsset->functions.find(ExecuteFuncName);
        if (it == BlueprintAsset->functions.end()) {
            g_active_bp_bt_task = prev_active;
            bExecuting = false;
            return EBTNodeResult::Failed;
        }
        std::vector<ooovio::FVioScriptValue> args = {
            ooovio::FVioScriptValue::MakeObject(aic),
            ooovio::FVioScriptValue::MakeObject(pawn)
        };
        it->second.ExecuteOnVM(vm_ctx, nullptr, args);
    } else {
        auto it = BlueprintAsset->functions.find(TickFuncName);
        if (it != BlueprintAsset->functions.end()) {
            ++TickExecCount;
            std::vector<ooovio::FVioScriptValue> args = {
                ooovio::FVioScriptValue::MakeObject(aic),
                ooovio::FVioScriptValue::MakeObject(pawn),
                ooovio::FVioScriptValue::MakeDouble(static_cast<double>(Context.DeltaSeconds))
            };
            it->second.ExecuteOnVM(vm_ctx, nullptr, args);
        }
    }

    g_active_bp_bt_task = prev_active;

    if (bFinished) {
        const EBTNodeResult res = bLastSuccess ? EBTNodeResult::Succeeded : EBTNodeResult::Failed;
        bExecuting = false;
        bFinished = false;
        return res;
    }
    return EBTNodeResult::InProgress;
}

void UBTTask_BlueprintBase::Reset() {
    bExecuting = false;
    bFinished = false;
    bLastSuccess = false;
}

EBTNodeResult UBTService_BlueprintBase::Execute(FBTExecutionContext& Context) {
    if (BlueprintAsset) {
        ElapsedSinceTick += std::max(0.0f, Context.DeltaSeconds);
        const float interval = std::max(0.001f, IntervalSeconds);
        if (bTickOnFirstExecute || ElapsedSinceTick >= interval) {
            bTickOnFirstExecute = false;
            if (ElapsedSinceTick >= interval) ElapsedSinceTick = std::fmod(ElapsedSinceTick, interval);
            auto it = BlueprintAsset->functions.find(TickFuncName);
            if (it != BlueprintAsset->functions.end()) {
                ooovio::RegisterBlueprintRuntimeNatives();
                AAIController* aic = Context.OwnerController;
                APawn* pawn = aic ? aic->GetPawn() : nullptr;
                UObject* vm_ctx = aic ? static_cast<UObject*>(aic) : static_cast<UObject*>(pawn);
                std::vector<ooovio::FVioScriptValue> args = {
                    ooovio::FVioScriptValue::MakeObject(aic),
                    ooovio::FVioScriptValue::MakeObject(pawn),
                    ooovio::FVioScriptValue::MakeDouble(static_cast<double>(Context.DeltaSeconds))
                };
                it->second.ExecuteOnVM(vm_ctx, nullptr, args);
                ++ServiceTickCount;
            }
        }
    }
    return Child ? Child->Execute(Context) : EBTNodeResult(EBTNodeResult::Succeeded);
}

void UBTService_BlueprintBase::Reset() {
    ElapsedSinceTick = 0.0f;
    bTickOnFirstExecute = true;
    if (Child) Child->Reset();
}

EBTNodeResult UBehaviorTree::TickTree(FBTExecutionContext& Context) {
    if (!RootNode) return EBTNodeResult::Failed;
    return RootNode->Execute(Context);
}

EBTNodeResult UBehaviorTree::TickTree(AAIController* Controller, UBlackboardComponent* Blackboard, float DeltaSeconds) {
    FBTExecutionContext ctx;
    ctx.OwnerController = Controller;
    ctx.Blackboard = Blackboard;
    ctx.World = Controller ? Controller->GetWorld() : nullptr;
    ctx.DeltaSeconds = DeltaSeconds;
    return TickTree(ctx);
}

void UBehaviorTree::ResetTree() {
    if (RootNode) RootNode->Reset();
}

// ============================================================================
// AAIController
// ============================================================================
AAIController::AAIController() {
    PrimaryActorTick.bCanEverTick = true;
    PrimaryActorTick.bStartWithTickEnabled = true;

    Blackboard = NewObject<UBlackboardComponent>(this, FName(TEXT("BlackboardComponent")));
    Blackboard->OwnerPrivate = this;
    OwnedComponents.Add(Blackboard);

    BrainComponent = NewObject<UBehaviorTreeComponent>(this, FName(TEXT("BrainComponent")));
    BrainComponent->OwnerPrivate = this;
    BrainComponent->SetAIOwner(this);
    BrainComponent->CacheBlackboardComponent(Blackboard);
    OwnedComponents.Add(BrainComponent);
}

bool AAIController::MoveToLocation(const FVector& Dest, float InAcceptanceRadius) {
    UWorld* W = GetWorld();
    if (!W) return false;

    UNavigationSystemV1* NavSys = UNavigationSystemV1::GetCurrent(W);
    if (!NavSys) return false;

    const FVector start = PawnPrivate ? PawnPrivate->GetActorLocation() : GetActorLocation();
    TArray<FVector> path;
    if (!NavSys->FindPathToLocationSynchronously(W, start, Dest, path) || path.IsEmpty()) {
        bIsMoving = false;
        CurrentPath.Empty();
        return false;
    }

    CurrentPath = std::move(path);
    CurrentPathIndex = (CurrentPath.Num() > 1) ? 1 : 0;
    AcceptanceRadius = std::max(1.0f, InAcceptanceRadius);
    bIsMoving = true;
    return true;
}

void AAIController::StopMovement() {
    bIsMoving = false;
    CurrentPath.Empty();
    CurrentPathIndex = 0;
}

bool AAIController::RunBehaviorTree(UBehaviorTree* BTAsset) {
    if (!BTAsset) return false;
    ActiveBehaviorTree = BTAsset;
    ActiveBehaviorTree->ResetTree();
    return true;
}

void AAIController::StopBehaviorTree() {
    if (ActiveBehaviorTree) {
        ActiveBehaviorTree->ResetTree();
        ActiveBehaviorTree = nullptr;
    }
}

void AAIController::Tick(float DeltaSeconds) {
    AController::Tick(DeltaSeconds);
    if (DeltaSeconds <= 0.0f) return;

    if (ActiveBehaviorTree) {
        LastTreeResult = ActiveBehaviorTree->TickTree(this, Blackboard, DeltaSeconds);
    }

    if (bIsMoving && PawnPrivate) {
        if (!CurrentPath.IsValidIndex(CurrentPathIndex)) {
            bIsMoving = false;
            return;
        }

        const FVector cur_pos = PawnPrivate->GetActorLocation();
        const FVector target = CurrentPath[CurrentPathIndex];
        FVector delta(target.X - cur_pos.X, target.Y - cur_pos.Y, 0.0);
        double dist2d = delta.Size();

        while (dist2d <= static_cast<double>(AcceptanceRadius)) {
            ++CurrentPathIndex;
            if (!CurrentPath.IsValidIndex(CurrentPathIndex)) {
                bIsMoving = false;
                return;
            }
            const FVector next_t = CurrentPath[CurrentPathIndex];
            delta = FVector(next_t.X - cur_pos.X, next_t.Y - cur_pos.Y, 0.0);
            dist2d = delta.Size();
        }

        const FVector dir = delta / dist2d;
        ControlRotation = dir.Rotation();

        if (auto* ch = Cast<ACharacter>(PawnPrivate)) {
            ch->AddMovementInput(dir, 1.0f);
        } else {
            const double step = std::min(dist2d, static_cast<double>(MoveSpeed) * static_cast<double>(DeltaSeconds));
            FVector next_pos = cur_pos + dir * step;
            next_pos.Z = target.Z;
            PawnPrivate->SetActorLocation(next_pos);
            PawnPrivate->SetActorRotation(ControlRotation);
        }
    }
}

namespace ooovio {

UBehaviorTree* LoadBehaviorTreeFromUAsset(UObject* outer, const std::string& asset_path) {
    std::string disk = ResolveContentPackagePathToDisk(asset_path, ".uasset");
    if (disk.empty()) disk = asset_path;
    FVioDecodedBehaviorTree decoded;
    if (!ExtractUAssetBehaviorTree(disk, decoded) || decoded.nodes.empty()) return nullptr;

    // Resolve Blueprint task package paths from the .uasset import table (e.g. BTT_Work_C -> /Game/.../BTT_Work)
    std::unordered_map<std::string, std::string> class_to_pkg;
    ParsedUAsset parsed;
    if (LoadUAssetFile(disk, parsed, false, nullptr)) {
        for (const auto& imp : parsed.imports) {
            if (!imp.object_name.empty() && imp.outer_index < 0) {
                int32_t oi = -imp.outer_index - 1;
                if (oi >= 0 && static_cast<size_t>(oi) < parsed.imports.size()) {
                    const std::string& pkg = parsed.imports[static_cast<size_t>(oi)].object_name;
                    if (!pkg.empty() && pkg[0] == '/') class_to_pkg[imp.object_name] = pkg;
                }
            }
        }
    }

    auto* bt = NewObject<UBehaviorTree>(outer, FName(decoded.tree_name.empty() ? TEXT("BT_Asset") : decoded.tree_name.c_str()));
    if (!bt) return nullptr;

    auto root_seq = std::make_shared<BTSequence>(FString(decoded.tree_name.empty() ? "Root" : decoded.tree_name));
    for (const auto& dn : decoded.nodes) {
        if (dn.kind != EVioBTNodeKind::Task) continue;
        if (dn.node_class.find("MoveTo") != std::string::npos) {
            auto issued = std::make_shared<bool>(false);
            root_seq->AddChild(std::make_shared<BTTask>(FString(dn.node_name), [issued](FBTExecutionContext& ctx) -> EBTNodeResult {
                if (!ctx.OwnerController || !ctx.OwnerController->GetPawn()) return EBTNodeResult::Failed;
                FVector goal = FVector::ZeroVector;
                bool has_goal = false;
                if (ctx.Blackboard) {
                    const FName keys[] = {FName(TEXT("Target")), FName(TEXT("TargetLocation")), FName(TEXT("NearestResource")), FName(TEXT("TownHall"))};
                    for (const FName& kn : keys) {
                        if (UObject* obj = ctx.Blackboard->GetValueAsObject(kn)) {
                            if (auto* act = Cast<AActor>(obj)) { goal = act->GetActorLocation(); has_goal = true; break; }
                        }
                        if (ctx.Blackboard->HasKey(kn)) {
                            FVector v = ctx.Blackboard->GetValueAsVector(kn, FVector::ZeroVector);
                            if (!v.IsNearlyZero()) { goal = v; has_goal = true; break; }
                        }
                    }
                }
                if (!has_goal) return EBTNodeResult::Failed;
                const FVector cur = ctx.OwnerController->GetPawn()->GetActorLocation();
                if (FVector::Dist2D(cur, goal) <= 60.0) {
                    *issued = false;
                    return EBTNodeResult::Succeeded;
                }
                if (!*issued) {
                    *issued = true;
                    ctx.OwnerController->MoveToLocation(goal, 60.0f);
                }
                return EBTNodeResult::InProgress;
            }));
        } else if (dn.node_class.find("Wait") != std::string::npos) {
            auto accum = std::make_shared<float>(0.0f);
            root_seq->AddChild(std::make_shared<BTTask>(FString(dn.node_name), [accum](FBTExecutionContext& ctx) -> EBTNodeResult {
                *accum += std::max(0.0f, ctx.DeltaSeconds);
                if (*accum >= 0.25f) { *accum = 0.0f; return EBTNodeResult::Succeeded; }
                return EBTNodeResult::InProgress;
            }));
        } else {
            auto pit = class_to_pkg.find(dn.node_class);
            if (pit != class_to_pkg.end()) {
                std::string bp_disk = ResolveContentPackagePathToDisk(pit->second, ".uasset");
                if (!bp_disk.empty()) {
                    if (auto bp = LoadBlueprintAssetRuntime(bp_disk)) {
                        auto btt = std::make_shared<UBTTask_BlueprintBase>(FString(dn.node_name));
                        btt->BlueprintAsset = bp;
                        if (!bp->functions.count("ReceiveExecuteAI") && bp->functions.count("ReceiveExecute")) {
                            btt->ExecuteFuncName = "ReceiveExecute";
                        }
                        root_seq->AddChild(btt);
                        continue;
                    }
                }
            }
            root_seq->AddChild(std::make_shared<BTTask>(FString(dn.node_name), [](FBTExecutionContext&) {
                return EBTNodeResult::Succeeded;
            }));
        }
    }
    bt->SetRootNode(root_seq);
    return bt;
}

} // namespace ooovio
