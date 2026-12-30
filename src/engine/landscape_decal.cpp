#include "Components/DecalComponent.h"
#include "Components/LandscapeComponent.h"

#include <algorithm>
#include <cmath>

// ============================================================================
// UDecalComponent
// ============================================================================

void UDecalComponent::SetDecalMaterial(UMaterialInterface* NewDecalMaterial) {
    DecalMaterial = NewDecalMaterial;
    MarkRenderStateDirty();
}

void UDecalComponent::SetDecalSize(const FVector& NewSize) {
    DecalSize = FVector(FMath::Max(0.01, std::fabs(NewSize.X)),
                        FMath::Max(0.01, std::fabs(NewSize.Y)),
                        FMath::Max(0.01, std::fabs(NewSize.Z)));
    UpdateBounds();
    MarkRenderStateDirty();
}

FBox UDecalComponent::GetDecalWorldBounds() const {
    const FTransform xf = GetComponentTransform();
    const double xs[2] = {-DecalSize.X, DecalSize.X};
    const double ys[2] = {-DecalSize.Y, DecalSize.Y};
    const double zs[2] = {-DecalSize.Z, DecalSize.Z};

    FBox world_box;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                world_box += xf.TransformPosition(FVector(xs[ix], ys[iy], zs[iz]));
            }
        }
    }
    return world_box;
}

FTransform UDecalComponent::GetWorldToDecalTransform() const {
    return GetComponentTransform().Inverse();
}

bool UDecalComponent::ProjectWorldPointToDecalUV(const FVector& WorldPoint,
                                                 FVector2D& OutUV,
                                                 double& OutNormalizedDepth) const {
    if (DecalSize.X <= 1e-6 || DecalSize.Y <= 1e-6 || DecalSize.Z <= 1e-6) {
        return false;
    }
    const FVector local = GetWorldToDecalTransform().TransformPosition(WorldPoint);
    const double nx = local.X / DecalSize.X;
    const double ny = local.Y / DecalSize.Y;
    const double nz = local.Z / DecalSize.Z;

    if (std::fabs(nx) > 1.0 || std::fabs(ny) > 1.0 || std::fabs(nz) > 1.0) {
        return false;
    }
    OutUV = FVector2D(ny * 0.5 + 0.5, nz * 0.5 + 0.5);
    OutNormalizedDepth = nx;
    return true;
}

void UDecalComponent::UpdateBounds() {
    const FBox world_box = GetDecalWorldBounds();
    Bounds = FBoxSphereBounds(world_box);
    bBoundsValid = world_box.IsValid != 0;
}

void UDecalComponent::AddReferencedObjects(FReferenceCollector& Collector) {
    USceneComponent::AddReferencedObjects(Collector);
    if (DecalMaterial) Collector.AddReferencedObject(DecalMaterial);
}

// ============================================================================
// ULandscapeComponent
// ============================================================================

namespace {

double DistancePointToWorldBox(const FVector& point, const FBox& local_box, const FTransform& xf) {
    if (!local_box.IsValid) return 0.0;
    const double xs[2] = {local_box.Min.X, local_box.Max.X};
    const double ys[2] = {local_box.Min.Y, local_box.Max.Y};
    const double zs[2] = {local_box.Min.Z, local_box.Max.Z};
    FBox wb;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                wb += xf.TransformPosition(FVector(xs[ix], ys[iy], zs[iz]));
            }
        }
    }
    const double cx = FMath::Clamp(point.X, wb.Min.X, wb.Max.X);
    const double cy = FMath::Clamp(point.Y, wb.Min.Y, wb.Max.Y);
    const double cz = FMath::Clamp(point.Z, wb.Min.Z, wb.Max.Z);
    return FVector::Distance(point, FVector(cx, cy, cz));
}

} // namespace

double ULandscapeComponent::SampleHeightGrid(int32 gx, int32 gy) const {
    if (SizeX_ <= 0 || SizeY_ <= 0 || Heights_.empty()) return 0.0;
    const int32 x = FMath::Clamp(gx, 0, SizeX_ - 1);
    const int32 y = FMath::Clamp(gy, 0, SizeY_ - 1);
    return static_cast<double>(Heights_[static_cast<size_t>(y * SizeX_ + x)]) * HeightScaleCm_;
}

FVector ULandscapeComponent::ComputeVertexNormal(int32 gx, int32 gy) const {
    const int32 xm = FMath::Max(0, gx - 1);
    const int32 xp = FMath::Min(SizeX_ - 1, gx + 1);
    const int32 ym = FMath::Max(0, gy - 1);
    const int32 yp = FMath::Min(SizeY_ - 1, gy + 1);

    const double dx = std::max(1e-4, static_cast<double>(xp - xm) * GridSpacingCm_);
    const double dy = std::max(1e-4, static_cast<double>(yp - ym) * GridSpacingCm_);

    const double dh_dx = (SampleHeightGrid(xp, gy) - SampleHeightGrid(xm, gy)) / dx;
    const double dh_dy = (SampleHeightGrid(gx, yp) - SampleHeightGrid(gx, ym)) / dy;

    return FVector(-dh_dx, -dh_dy, 1.0).GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
}

void ULandscapeComponent::BuildChunkSection(FLandscapeChunk& Chunk, int32 Stride) {
    const int32 stride = std::max(1, Stride);
    const int32 end_x = Chunk.StartX + Chunk.CellsX;
    const int32 end_y = Chunk.StartY + Chunk.CellsY;

    std::vector<int32> xs;
    for (int32 x = Chunk.StartX; x < end_x; x += stride) {
        xs.push_back(x);
    }
    xs.push_back(end_x);

    std::vector<int32> ys;
    for (int32 y = Chunk.StartY; y < end_y; y += stride) {
        ys.push_back(y);
    }
    ys.push_back(end_y);

    const int32 nx = static_cast<int32>(xs.size());
    const int32 ny = static_cast<int32>(ys.size());
    const int32 vert_count = nx * ny;
    const int32 tri_index_count = (nx - 1) * (ny - 1) * 6;

    TArray<FVector> vertices;
    TArray<FVector> normals;
    TArray<FVector2D> uvs;
    TArray<FColor> colors;
    TArray<FProcMeshTangent> tangents;
    TArray<int32> triangles;

    vertices.Reserve(vert_count);
    normals.Reserve(vert_count);
    uvs.Reserve(vert_count);
    colors.Reserve(vert_count);
    tangents.Reserve(vert_count);
    triangles.Reserve(tri_index_count);

    const double inv_span_x = (SizeX_ > 1) ? (1.0 / static_cast<double>(SizeX_ - 1)) : 1.0;
    const double inv_span_y = (SizeY_ > 1) ? (1.0 / static_cast<double>(SizeY_ - 1)) : 1.0;

    FBox chunk_box;
    for (int32 iy = 0; iy < ny; ++iy) {
        const int32 gy = ys[static_cast<size_t>(iy)];
        for (int32 ix = 0; ix < nx; ++ix) {
            const int32 gx = xs[static_cast<size_t>(ix)];
            const double hz = SampleHeightGrid(gx, gy);
            const FVector pos(static_cast<double>(gx) * GridSpacingCm_,
                              static_cast<double>(gy) * GridSpacingCm_,
                              hz);
            const FVector nrm = ComputeVertexNormal(gx, gy);
            const FVector tan = FVector::CrossProduct(FVector::RightVector, nrm)
                .GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);

            vertices.Add(pos);
            normals.Add(nrm);
            uvs.Add(FVector2D(static_cast<double>(gx) * inv_span_x,
                              static_cast<double>(gy) * inv_span_y));
            colors.Add(FColor::White);
            tangents.Add(FProcMeshTangent(tan, false));
            chunk_box += pos;
        }
    }

    for (int32 iy = 0; iy < ny - 1; ++iy) {
        for (int32 ix = 0; ix < nx - 1; ++ix) {
            const int32 i00 = iy * nx + ix;
            const int32 i10 = iy * nx + (ix + 1);
            const int32 i01 = (iy + 1) * nx + ix;
            const int32 i11 = (iy + 1) * nx + (ix + 1);

            // Counter-clockwise +Z outward winding
            triangles.Add(i00);
            triangles.Add(i10);
            triangles.Add(i11);

            triangles.Add(i00);
            triangles.Add(i11);
            triangles.Add(i01);
        }
    }

    Chunk.CurrentStride = stride;
    Chunk.LocalBounds = chunk_box;

    // Defer BVH rebuild until all chunks finish building
    CreateMeshSection(Chunk.SectionIndex, vertices, triangles, normals, uvs, colors, tangents, false);
    if (FProcMeshSection* sec = GetProcMeshSection(Chunk.SectionIndex)) {
        sec->bEnableCollision = bEnableCollision_;
        sec->bAllowCpuVertexRelease = false;
    }
}

void ULandscapeComponent::CreateFromHeightmap(int32 InSizeX,
                                              int32 InSizeY,
                                              double InGridSpacingCm,
                                              double InHeightScaleCm,
                                              const std::vector<float>& InHeights,
                                              int32 ChunkSize,
                                              bool bEnableCollision) {
    ClearAllMeshSections();
    Chunks_.clear();
    Heights_.clear();
    SizeX_ = 0;
    SizeY_ = 0;

    if (InSizeX < 2 || InSizeY < 2) return;
    const size_t required = static_cast<size_t>(InSizeX) * static_cast<size_t>(InSizeY);
    if (InHeights.size() < required) return;

    SizeX_ = InSizeX;
    SizeY_ = InSizeY;
    GridSpacingCm_ = FMath::Max(1.0, InGridSpacingCm);
    HeightScaleCm_ = InHeightScaleCm;
    ChunkSize_ = FMath::Max(2, ChunkSize);
    bEnableCollision_ = bEnableCollision;
    Heights_.assign(InHeights.begin(), InHeights.begin() + static_cast<std::ptrdiff_t>(required));

    const int32 total_cells_x = SizeX_ - 1;
    const int32 total_cells_y = SizeY_ - 1;
    int32 section_idx = 0;

    for (int32 cy = 0; cy < total_cells_y; cy += ChunkSize_) {
        const int32 cells_y = std::min(ChunkSize_, total_cells_y - cy);
        for (int32 cx = 0; cx < total_cells_x; cx += ChunkSize_) {
            const int32 cells_x = std::min(ChunkSize_, total_cells_x - cx);
            FLandscapeChunk chunk;
            chunk.SectionIndex = section_idx++;
            chunk.StartX = cx;
            chunk.StartY = cy;
            chunk.CellsX = cells_x;
            chunk.CellsY = cells_y;
            chunk.CurrentStride = 1;
            Chunks_.push_back(std::move(chunk));
        }
    }

    for (FLandscapeChunk& chunk : Chunks_) {
        BuildChunkSection(chunk, 1);
    }

    UpdateBounds();
    MarkRenderStateDirty();
    if (bEnableCollision_) {
        SyncCollisionBody();
    }
}

void ULandscapeComponent::RebuildLodForCamera(const FVector& CameraWorldPos, double LodDistanceCm) {
    if (Chunks_.empty()) return;
    const double lod_dist = std::max(1.0, LodDistanceCm);
    const FTransform xf = GetComponentTransform();
    bool any_changed = false;

    for (FLandscapeChunk& chunk : Chunks_) {
        const double dist = DistancePointToWorldBox(CameraWorldPos, chunk.LocalBounds, xf);
        int32 target_stride = 1;
        if (dist >= lod_dist * 2.0) {
            target_stride = 4;
        } else if (dist >= lod_dist) {
            target_stride = 2;
        }

        // Keep at least one quad per chunk
        const int32 max_stride = std::max(1, std::min(chunk.CellsX, chunk.CellsY));
        target_stride = std::min(target_stride, max_stride);

        if (target_stride != chunk.CurrentStride) {
            BuildChunkSection(chunk, target_stride);
            any_changed = true;
        }
    }

    if (any_changed) {
        UpdateBounds();
        MarkRenderStateDirty();
        if (bEnableCollision_) {
            SyncCollisionBody();
        }
    }
}

double ULandscapeComponent::SampleHeightAtWorld(double WorldX, double WorldY) const {
    if (SizeX_ < 2 || SizeY_ < 2 || Heights_.empty()) return 0.0;

    const FTransform xf = GetComponentTransform();
    const FVector local = xf.InverseTransformPosition(FVector(WorldX, WorldY, xf.GetLocation().Z));

    const double gx = FMath::Clamp(local.X / GridSpacingCm_, 0.0, static_cast<double>(SizeX_ - 1));
    const double gy = FMath::Clamp(local.Y / GridSpacingCm_, 0.0, static_cast<double>(SizeY_ - 1));

    const int32 x0 = static_cast<int32>(std::floor(gx));
    const int32 y0 = static_cast<int32>(std::floor(gy));
    const int32 x1 = std::min(x0 + 1, SizeX_ - 1);
    const int32 y1 = std::min(y0 + 1, SizeY_ - 1);

    const double fx = gx - static_cast<double>(x0);
    const double fy = gy - static_cast<double>(y0);

    const double h00 = SampleHeightGrid(x0, y0);
    const double h10 = SampleHeightGrid(x1, y0);
    const double h01 = SampleHeightGrid(x0, y1);
    const double h11 = SampleHeightGrid(x1, y1);

    const double h0 = h00 + (h10 - h00) * fx;
    const double h1 = h01 + (h11 - h01) * fx;
    const double local_z = h0 + (h1 - h0) * fy;

    return xf.TransformPosition(FVector(local.X, local.Y, local_z)).Z;
}

int32 ULandscapeComponent::GetChunkStride(int32 ChunkIndex) const {
    if (ChunkIndex < 0 || static_cast<size_t>(ChunkIndex) >= Chunks_.size()) return 0;
    return Chunks_[static_cast<size_t>(ChunkIndex)].CurrentStride;
}

const FLandscapeChunk* ULandscapeComponent::GetChunk(int32 ChunkIndex) const {
    if (ChunkIndex < 0 || static_cast<size_t>(ChunkIndex) >= Chunks_.size()) return nullptr;
    return &Chunks_[static_cast<size_t>(ChunkIndex)];
}

int32 ULandscapeComponent::GetTotalTriangleCount() const {
    int32 total = 0;
    for (const FProcMeshSection& sec : ProcMeshSections) {
        total += sec.ProcIndexBuffer.Num() / 3;
    }
    return total;
}
