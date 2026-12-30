#include "ooovio/vio_pcg.h"
#include "ooovio/vio_script_arm64_jit.h"
#include "ooovio/vio_script_x64_jit.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace {

inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline uint32_t HashCoords32(int32_t x, int32_t y, uint32_t seed) {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) |
                 static_cast<uint64_t>(static_cast<uint32_t>(y));
    h ^= static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ull;
    return static_cast<uint32_t>(SplitMix64(h) & 0xFFFFFFFFull);
}

struct DeterministicRng {
    uint64_t state;
    explicit DeterministicRng(uint64_t seed) : state(SplitMix64(seed)) {}

    uint64_t NextU64() {
        state = SplitMix64(state);
        return state;
    }

    double NextUnit() {
        return static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double Range(double lo, double hi) {
        if (lo > hi) std::swap(lo, hi);
        return lo + (hi - lo) * NextUnit();
    }
};

inline double PerlinFade(double t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

inline double PerlinGrad3(int hash, double x, double y, double z) {
    const int h = hash & 15;
    const double u = (h < 8) ? x : y;
    const double v = (h < 4) ? y : ((h == 12 || h == 14) ? x : z);
    return (((h & 1) == 0) ? u : -u) + (((h & 2) == 0) ? v : -v);
}

std::array<uint8_t, 512> BuildPerlinPerm(uint32_t seed) {
    std::array<uint8_t, 256> p{};
    for (int i = 0; i < 256; ++i) p[static_cast<size_t>(i)] = static_cast<uint8_t>(i);
    DeterministicRng rng(seed);
    for (int i = 255; i > 0; --i) {
        const size_t j = static_cast<size_t>(rng.NextU64() % static_cast<uint64_t>(i + 1));
        std::swap(p[static_cast<size_t>(i)], p[j]);
    }
    std::array<uint8_t, 512> perm{};
    for (int i = 0; i < 512; ++i) {
        perm[static_cast<size_t>(i)] = p[static_cast<size_t>(i & 255)];
    }
    return perm;
}

double SamplePerlin3DWithPerm(double x, double y, double z, const std::array<uint8_t, 512>& perm) {
    const int xi = static_cast<int>(std::floor(x)) & 255;
    const int yi = static_cast<int>(std::floor(y)) & 255;
    const int zi = static_cast<int>(std::floor(z)) & 255;

    const double xf = x - std::floor(x);
    const double yf = y - std::floor(y);
    const double zf = z - std::floor(z);

    const double u = PerlinFade(xf);
    const double v = PerlinFade(yf);
    const double w = PerlinFade(zf);

    const int a  = perm[static_cast<size_t>(xi)] + yi;
    const int aa = perm[static_cast<size_t>(a)] + zi;
    const int ab = perm[static_cast<size_t>(a + 1)] + zi;
    const int b  = perm[static_cast<size_t>(xi + 1)] + yi;
    const int ba = perm[static_cast<size_t>(b)] + zi;
    const int bb = perm[static_cast<size_t>(b + 1)] + zi;

    const double x1 = FMath::Lerp(PerlinGrad3(perm[static_cast<size_t>(aa)], xf, yf, zf),
                                  PerlinGrad3(perm[static_cast<size_t>(ba)], xf - 1.0, yf, zf), u);
    const double x2 = FMath::Lerp(PerlinGrad3(perm[static_cast<size_t>(ab)], xf, yf - 1.0, zf),
                                  PerlinGrad3(perm[static_cast<size_t>(bb)], xf - 1.0, yf - 1.0, zf), u);
    const double y1 = FMath::Lerp(x1, x2, v);

    const double x3 = FMath::Lerp(PerlinGrad3(perm[static_cast<size_t>(aa + 1)], xf, yf, zf - 1.0),
                                  PerlinGrad3(perm[static_cast<size_t>(ba + 1)], xf - 1.0, yf, zf - 1.0), u);
    const double x4 = FMath::Lerp(PerlinGrad3(perm[static_cast<size_t>(ab + 1)], xf, yf - 1.0, zf - 1.0),
                                  PerlinGrad3(perm[static_cast<size_t>(bb + 1)], xf - 1.0, yf - 1.0, zf - 1.0), u);
    const double y2 = FMath::Lerp(x3, x4, v);

    return FMath::Lerp(y1, y2, w);
}

FVector CatmullRom(const FVector& p0, const FVector& p1, const FVector& p2, const FVector& p3, double t) {
    const double t2 = t * t;
    const double t3 = t2 * t;
    return (p1 * 2.0 +
            (p2 - p0) * t +
            (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2 +
            (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * t3) * 0.5;
}

struct CellCoord3 {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;

    bool operator==(const CellCoord3& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct CellCoord3Hash {
    size_t operator()(const CellCoord3& c) const noexcept {
        uint64_t h = static_cast<uint64_t>(c.x) * 73856093ull;
        h ^= static_cast<uint64_t>(c.y) * 19349663ull;
        h ^= static_cast<uint64_t>(c.z) * 83492791ull;
        return static_cast<size_t>(SplitMix64(h));
    }
};

std::vector<FVioPCGPoint> EvalSurfaceSampler(const FVioPCGNode& node, UWorld* world) {
    std::vector<FVioPCGPoint> out;
    if (!world) return out;

    const double minX = std::min(node.BoundsMin.X, node.BoundsMax.X);
    const double maxX = std::max(node.BoundsMin.X, node.BoundsMax.X);
    const double minY = std::min(node.BoundsMin.Y, node.BoundsMax.Y);
    const double maxY = std::max(node.BoundsMin.Y, node.BoundsMax.Y);
    const double minZ = std::min(node.BoundsMin.Z, node.BoundsMax.Z);
    const double maxZ = std::max(node.BoundsMin.Z, node.BoundsMax.Z);

    if (maxX <= minX && maxY <= minY) return out;

    const double spacing = std::max(1.0, node.GridSpacingCm);
    const int32 countX = std::max<int32>(1, static_cast<int32>(std::floor((maxX - minX) / spacing)) + 1);
    const int32 countY = std::max<int32>(1, static_cast<int32>(std::floor((maxY - minY) / spacing)) + 1);
    const double jitterClamped = static_cast<double>(FMath::Clamp(node.JitterRatio, 0.f, 1.f));
    const double maxSlopeRad = FMath::DegreesToRadians(static_cast<double>(FMath::Clamp(node.MaxSlopeDegrees, 0.f, 180.f)));
    const uint32_t channelBit = (1u << static_cast<uint32_t>(node.TraceChannel));
    const double halfExt = spacing * 0.5;
    const std::unordered_set<const void*> emptyIgnored;

    out.reserve(static_cast<size_t>(countX) * static_cast<size_t>(countY));

    for (int32 iy = 0; iy < countY; ++iy) {
        for (int32 ix = 0; ix < countX; ++ix) {
            const uint32_t cellSeed = HashCoords32(ix, iy, node.Seed);
            DeterministicRng rng(cellSeed);

            double x = minX + static_cast<double>(ix) * spacing;
            double y = minY + static_cast<double>(iy) * spacing;
            if (jitterClamped > 0.0) {
                x += (rng.NextUnit() - 0.5) * spacing * jitterClamped;
                y += (rng.NextUnit() - 0.5) * spacing * jitterClamped;
                x = FMath::Clamp(x, minX, maxX);
                y = FMath::Clamp(y, minY, maxY);
            }

            const FVector traceStart(x, y, maxZ + 10.0);
            const FVector traceEnd(x, y, minZ - 10.0);
            ooovio::BVHRayHit hit;
            if (!world->Collision.LineTraceSingle(traceStart, traceEnd, channelBit, emptyIgnored, emptyIgnored, hit)) {
                continue;
            }
            if (hit.impact_point.Z < minZ - 1e-3 || hit.impact_point.Z > maxZ + 1e-3) {
                continue;
            }

            FVector normal = hit.impact_normal.GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
            if (normal.Z < 0.0) normal = -normal;
            const double cosSlope = FMath::Clamp(FVector::DotProduct(normal, FVector::UpVector), -1.0, 1.0);
            const double slopeRad = std::acos(cosSlope);
            if (slopeRad > maxSlopeRad + 1e-6) {
                continue;
            }

            FVioPCGPoint pt;
            pt.Transform.Translation = hit.impact_point;
            pt.Transform.Rotation = node.bAlignToSurfaceNormal
                ? FQuat::FindBetweenNormals(FVector::UpVector, normal)
                : FQuat::Identity;
            pt.Transform.Scale3D = FVector::OneVector;
            pt.BoundsMin = FVector(-halfExt, -halfExt, -halfExt);
            pt.BoundsMax = FVector(halfExt, halfExt, halfExt);
            pt.Density = 1.f;
            pt.Steepness = 0.5f;
            pt.Color = FLinearColor::White;
            pt.Seed = cellSeed;
            out.push_back(pt);
        }
    }
    return out;
}

std::vector<FVioPCGPoint> EvalSplineSampler(const FVioPCGNode& node) {
    std::vector<FVioPCGPoint> out;
    const size_t n = node.ControlPoints.size();
    if (n < 2) return out;

    const double spacing = std::max(1.0, node.SampleSpacingCm);
    const size_t numSegments = node.bClosedLoop ? n : (n - 1);
    constexpr int kSubsteps = 16;

    std::vector<FVector> densePts;
    densePts.reserve(numSegments * static_cast<size_t>(kSubsteps) + 1);

    auto getCtrl = [&](int64_t idx) -> const FVector& {
        if (node.bClosedLoop) {
            int64_t m = idx % static_cast<int64_t>(n);
            if (m < 0) m += static_cast<int64_t>(n);
            return node.ControlPoints[static_cast<size_t>(m)];
        }
        int64_t clamped = std::clamp<int64_t>(idx, 0, static_cast<int64_t>(n) - 1);
        return node.ControlPoints[static_cast<size_t>(clamped)];
    };

    for (size_t seg = 0; seg < numSegments; ++seg) {
        const FVector& p0 = getCtrl(static_cast<int64_t>(seg) - 1);
        const FVector& p1 = getCtrl(static_cast<int64_t>(seg));
        const FVector& p2 = getCtrl(static_cast<int64_t>(seg) + 1);
        const FVector& p3 = getCtrl(static_cast<int64_t>(seg) + 2);
        const int steps = (seg + 1 == numSegments) ? (kSubsteps + 1) : kSubsteps;
        for (int s = 0; s < steps; ++s) {
            const double t = static_cast<double>(s) / static_cast<double>(kSubsteps);
            densePts.push_back(CatmullRom(p0, p1, p2, p3, t));
        }
    }

    std::vector<double> cumLen(densePts.size(), 0.0);
    for (size_t i = 1; i < densePts.size(); ++i) {
        cumLen[i] = cumLen[i - 1] + FVector::Distance(densePts[i - 1], densePts[i]);
    }

    const double totalLen = cumLen.back();
    if (totalLen <= SMALL_NUMBER) {
        FVioPCGPoint pt;
        pt.Transform.Translation = densePts.front();
        pt.Seed = HashCoords32(0, 0, node.Seed);
        out.push_back(pt);
        return out;
    }

    const double halfExt = spacing * 0.5;
    size_t cursor = 0;
    int32 sampleIndex = 0;
    for (double dist = 0.0; dist <= totalLen + 1e-6; dist += spacing, ++sampleIndex) {
        if (node.bClosedLoop && dist >= totalLen - 1e-6 && sampleIndex > 0) {
            break;
        }
        const double clampedDist = std::min(dist, totalLen);
        while (cursor + 1 < cumLen.size() && cumLen[cursor + 1] < clampedDist) {
            ++cursor;
        }
        const size_t nextIdx = std::min(cursor + 1, densePts.size() - 1);
        const double segLen = cumLen[nextIdx] - cumLen[cursor];
        const double alpha = (segLen > SMALL_NUMBER) ? ((clampedDist - cumLen[cursor]) / segLen) : 0.0;
        const FVector pos = FMath::Lerp(densePts[cursor], densePts[nextIdx], alpha);

        FVector tangent = (densePts[nextIdx] - densePts[cursor]).GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
        if (tangent.IsNearlyZero() && cursor > 0) {
            tangent = (densePts[cursor] - densePts[cursor - 1]).GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
        }

        FVioPCGPoint pt;
        pt.Transform.Translation = pos;
        if (node.bAlignToTangent) {
            FVector upRef = (std::fabs(FVector::DotProduct(tangent, FVector::UpVector)) > 0.99)
                ? FVector::RightVector
                : FVector::UpVector;
            pt.Transform.Rotation = FRotationMatrix::MakeFromXZ(tangent, upRef).ToQuat();
        }
        pt.BoundsMin = FVector(-halfExt, -halfExt, -halfExt);
        pt.BoundsMax = FVector(halfExt, halfExt, halfExt);
        pt.Density = 1.f;
        pt.Seed = HashCoords32(sampleIndex, 1, node.Seed);
        out.push_back(pt);
    }

    return out;
}

std::vector<FVioPCGPoint> EvalDensityNoise(const FVioPCGNode& node, const std::vector<FVioPCGPoint>& inPts) {
    std::vector<FVioPCGPoint> out = inPts;
    const int32 octaves = std::max<int32>(1, node.Octaves);
    const double scale = (node.NoiseScale > 0.0) ? node.NoiseScale : 0.005;
    const float persistence = FMath::Clamp(node.Persistence, 0.01f, 1.f);
    const float lacunarity = std::max(1.f, node.Lacunarity);

    // Precompute per-octave permutation tables once for speed
    std::vector<std::array<uint8_t, 512>> perms;
    perms.reserve(static_cast<size_t>(octaves));
    for (int32 o = 0; o < octaves; ++o) {
        perms.push_back(BuildPerlinPerm(node.Seed + static_cast<uint32_t>(o) * 0x9E3779B9u));
    }

    for (FVioPCGPoint& pt : out) {
        double freq = scale;
        double amp = 1.0;
        double sum = 0.0;
        double norm = 0.0;
        const FVector& p = pt.Transform.Translation;
        for (int32 o = 0; o < octaves; ++o) {
            sum += SamplePerlin3DWithPerm(p.X * freq, p.Y * freq, p.Z * freq, perms[static_cast<size_t>(o)]) * amp;
            norm += amp;
            amp *= static_cast<double>(persistence);
            freq *= static_cast<double>(lacunarity);
        }
        const float n01 = FMath::Clamp(static_cast<float>(0.5 * (sum / std::max(1e-9, norm)) + 0.5), 0.f, 1.f);
        pt.Density = node.bMultiplyExistingDensity
            ? FMath::Clamp(pt.Density * n01, 0.f, 1.f)
            : n01;
    }
    return out;
}

std::vector<FVioPCGPoint> EvalDensityFilter(const FVioPCGNode& node, const std::vector<FVioPCGPoint>& inPts) {
    std::vector<FVioPCGPoint> out;
    out.reserve(inPts.size());
    const float lo = std::min(node.MinDensity, node.MaxDensity);
    const float hi = std::max(node.MinDensity, node.MaxDensity);
    for (const FVioPCGPoint& pt : inPts) {
        const bool inRange = (pt.Density >= lo && pt.Density <= hi);
        if (node.bInvertFilter ? !inRange : inRange) {
            out.push_back(pt);
        }
    }
    return out;
}

std::vector<FVioPCGPoint> EvalBoundsModifier(const FVioPCGNode& node, const std::vector<FVioPCGPoint>& inPts) {
    std::vector<FVioPCGPoint> out = inPts;
    const bool hasExplicit = (!node.BoundsMin.IsZero() || !node.BoundsMax.IsZero());
    for (FVioPCGPoint& pt : out) {
        FVector bmin = hasExplicit ? (node.BoundsMin * node.BoundsScale) : (pt.BoundsMin * node.BoundsScale);
        FVector bmax = hasExplicit ? (node.BoundsMax * node.BoundsScale) : (pt.BoundsMax * node.BoundsScale);
        pt.BoundsMin = FVector(std::min(bmin.X, bmax.X), std::min(bmin.Y, bmax.Y), std::min(bmin.Z, bmax.Z));
        pt.BoundsMax = FVector(std::max(bmin.X, bmax.X), std::max(bmin.Y, bmax.Y), std::max(bmin.Z, bmax.Z));
    }
    return out;
}

bool IsPointInsideBox(const FVector& p, const FBox& box) {
    if (!box.IsValid) return false;
    return p.X >= box.Min.X && p.X <= box.Max.X &&
           p.Y >= box.Min.Y && p.Y <= box.Max.Y &&
           p.Z >= box.Min.Z && p.Z <= box.Max.Z;
}

std::vector<FVioPCGPoint> EvalDifference(const FVioPCGNode& node,
                                         const std::vector<FVioPCGPoint>& pin0,
                                         const std::vector<FVioPCGPoint>& pin1) {
    std::vector<FVioPCGPoint> out;
    out.reserve(pin0.size());

    for (const FVioPCGPoint& pt : pin0) {
        const FVector& pos = pt.Transform.Translation;
        bool excluded = false;

        for (const FBox& box : node.ExclusionBoxes) {
            if (IsPointInsideBox(pos, box)) {
                excluded = true;
                break;
            }
        }
        if (excluded) continue;

        for (const auto& sph : node.ExclusionSpheres) {
            const double r = sph.second;
            if (r > 0.0 && FVector::DistSquared(pos, sph.first) <= r * r) {
                excluded = true;
                break;
            }
        }
        if (excluded) continue;

        for (const FVioPCGPoint& diffPt : pin1) {
            const FVector local = diffPt.Transform.InverseTransformPosition(pos);
            if (local.X >= diffPt.BoundsMin.X && local.X <= diffPt.BoundsMax.X &&
                local.Y >= diffPt.BoundsMin.Y && local.Y <= diffPt.BoundsMax.Y &&
                local.Z >= diffPt.BoundsMin.Z && local.Z <= diffPt.BoundsMax.Z) {
                excluded = true;
                break;
            }
        }
        if (!excluded) {
            out.push_back(pt);
        }
    }
    return out;
}

std::vector<FVioPCGPoint> EvalTransformPoints(const FVioPCGNode& node, const std::vector<FVioPCGPoint>& inPts) {
    std::vector<FVioPCGPoint> out = inPts;
    for (size_t i = 0; i < out.size(); ++i) {
        FVioPCGPoint& pt = out[i];
        const uint64_t combinedSeed =
            (static_cast<uint64_t>(node.Seed) << 32) ^
            static_cast<uint64_t>(pt.Seed) ^
            (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull);
        DeterministicRng rng(combinedSeed);

        const FVector offset(
            rng.Range(node.OffsetMin.X, node.OffsetMax.X),
            rng.Range(node.OffsetMin.Y, node.OffsetMax.Y),
            rng.Range(node.OffsetMin.Z, node.OffsetMax.Z));
        const FRotator rot(
            rng.Range(node.RotationMin.Pitch, node.RotationMax.Pitch),
            rng.Range(node.RotationMin.Yaw, node.RotationMax.Yaw),
            rng.Range(node.RotationMin.Roll, node.RotationMax.Roll));

        FVector scale;
        if (node.bUniformScale) {
            const double s = rng.Range(node.ScaleMin.X, node.ScaleMax.X);
            scale = FVector(s, s, s);
        } else {
            scale = FVector(
                rng.Range(node.ScaleMin.X, node.ScaleMax.X),
                rng.Range(node.ScaleMin.Y, node.ScaleMax.Y),
                rng.Range(node.ScaleMin.Z, node.ScaleMax.Z));
        }

        pt.Transform.Translation += offset;
        pt.Transform.Rotation = (pt.Transform.Rotation * rot.Quaternion()).GetNormalized();
        pt.Transform.Scale3D *= scale;
    }
    return out;
}

std::vector<FVioPCGPoint> EvalSelfPruning(const FVioPCGNode& node, const std::vector<FVioPCGPoint>& inPts) {
    if (inPts.size() <= 1 || node.MinDistanceCm <= 0.0) {
        return inPts;
    }

    // Sort indices descending by Density (tie-break by Seed then original index)
    std::vector<size_t> order(inPts.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (inPts[a].Density != inPts[b].Density) {
            return inPts[a].Density > inPts[b].Density;
        }
        if (inPts[a].Seed != inPts[b].Seed) {
            return inPts[a].Seed > inPts[b].Seed;
        }
        return a < b;
    });

    const double minDist = node.MinDistanceCm;
    const double minDistSq = minDist * minDist;
    const double invCell = 1.0 / std::max(1e-3, minDist);

    std::unordered_map<CellCoord3, std::vector<size_t>, CellCoord3Hash> grid;
    grid.reserve(inPts.size());

    std::vector<FVioPCGPoint> kept;
    kept.reserve(inPts.size());

    for (size_t idx : order) {
        const FVector& pos = inPts[idx].Transform.Translation;
        const CellCoord3 cell{
            static_cast<int64_t>(std::floor(pos.X * invCell)),
            static_cast<int64_t>(std::floor(pos.Y * invCell)),
            static_cast<int64_t>(std::floor(pos.Z * invCell))
        };

        bool tooClose = false;
        for (int64_t dz = -1; dz <= 1 && !tooClose; ++dz) {
            for (int64_t dy = -1; dy <= 1 && !tooClose; ++dy) {
                for (int64_t dx = -1; dx <= 1 && !tooClose; ++dx) {
                    const CellCoord3 neighbor{cell.x + dx, cell.y + dy, cell.z + dz};
                    auto it = grid.find(neighbor);
                    if (it == grid.end()) continue;
                    for (size_t keptIdx : it->second) {
                        if (FVector::DistSquared(pos, kept[keptIdx].Transform.Translation) < minDistSq) {
                            tooClose = true;
                            break;
                        }
                    }
                }
            }
        }

        if (!tooClose) {
            const size_t newKeptIdx = kept.size();
            kept.push_back(inPts[idx]);
            grid[cell].push_back(newKeptIdx);
        }
    }

    return kept;
}

std::vector<FVioPCGPoint> EvalStaticMeshSpawner(const FVioPCGNode& node,
                                                const std::vector<FVioPCGPoint>& inPts,
                                                UWorld* world,
                                                std::vector<UInstancedStaticMeshComponent*>* outSpawnedISMs) {
    if (world && !inPts.empty()) {
        AActor* hostActor = world->SpawnActor<AActor>();
        auto* root = NewObject<USceneComponent>(hostActor);
        hostActor->SetRootComponent(root);
        root->RegisterComponent();

        auto* ism = NewObject<UInstancedStaticMeshComponent>(hostActor);
        ism->SetupAttachment(root);
        if (node.Mesh) {
            ism->SetStaticMesh(node.Mesh);
        }
        if (node.OverrideMaterial) {
            ism->SetMaterial(0, node.OverrideMaterial);
        }
        ism->RegisterComponent();

        for (const FVioPCGPoint& pt : inPts) {
            ism->AddInstance(pt.Transform, true);
        }

        if (outSpawnedISMs) {
            outSpawnedISMs->push_back(ism);
        }
    }
    return inPts;
}

std::vector<FVioPCGPoint> EvalDensityNoiseJit(const FVioPCGNode& node,
                                              const std::vector<FVioPCGPoint>& inPts,
                                              const ooovio::FVioArm64JitBlock& kernel) {
    std::vector<FVioPCGPoint> out = inPts;
    const size_t n = out.size();
    std::vector<ooovio::FVioSimdVec4> positions(n);
    std::vector<float> densities(n);
    for (size_t i = 0; i < n; ++i) {
        const FVector& p = out[i].Transform.Translation;
        positions[i] = {static_cast<float>(p.X), static_cast<float>(p.Y), static_cast<float>(p.Z), 0.f};
        densities[i] = out[i].Density;
    }

    ooovio::FVioPcgJitParams params{};
    params.scale = static_cast<float>((node.NoiseScale > 0.0) ? node.NoiseScale : 0.005);
    params.persistence = FMath::Clamp(node.Persistence, 0.01f, 1.f);
    params.seed = node.Seed;
    params.octaves = static_cast<uint32_t>(std::max<int32>(1, node.Octaves));
    params.multiply_existing = node.bMultiplyExistingDensity ? 1u : 0u;

    if (!ooovio::FVioArm64JitCompiler::ExecutePcgHashNoiseBatch(
            kernel, positions.data(), densities.data(), n, &params)) {
        return EvalDensityNoise(node, inPts);
    }

    for (size_t i = 0; i < n; ++i) {
        out[i].Density = densities[i];
    }
    return out;
}

std::vector<FVioPCGPoint> EvalDensityFilterJit(const FVioPCGNode& node,
                                               const std::vector<FVioPCGPoint>& inPts,
                                               const ooovio::FVioArm64JitBlock& kernel) {
    const size_t n = inPts.size();
    std::vector<ooovio::FVioSimdVec4> inPos(n);
    std::vector<float> inDens(n);
    std::vector<ooovio::FVioSimdVec4> outPos(n);
    std::vector<uint8_t> outKeep(n, 0u);
    for (size_t i = 0; i < n; ++i) {
        const FVector& p = inPts[i].Transform.Translation;
        inPos[i] = {static_cast<float>(p.X), static_cast<float>(p.Y), static_cast<float>(p.Z), 0.f};
        inDens[i] = inPts[i].Density;
    }

    ooovio::FVioPcgJitParams params{};
    params.min_density = std::min(node.MinDensity, node.MaxDensity);
    params.max_density = std::max(node.MinDensity, node.MaxDensity);
    params.invert_filter = node.bInvertFilter ? 1u : 0u;

    size_t keptCount = 0u;
    if (!ooovio::FVioArm64JitCompiler::ExecutePcgTransformFilterBatch(
            kernel, inPos.data(), inDens.data(), outPos.data(), outKeep.data(), n, &params, &keptCount)) {
        return EvalDensityFilter(node, inPts);
    }

    std::vector<FVioPCGPoint> out;
    out.reserve(keptCount);
    for (size_t i = 0; i < n; ++i) {
        if (outKeep[i] != 0u) {
            out.push_back(inPts[i]);
        }
    }
    return out;
}

std::vector<FVioPCGPoint> EvalTransformPointsJit(const FVioPCGNode& node,
                                                 const std::vector<FVioPCGPoint>& inPts,
                                                 const ooovio::FVioArm64JitBlock& kernel) {
    std::vector<FVioPCGPoint> out = inPts;
    const size_t n = out.size();
    std::vector<ooovio::FVioSimdVec4> inPos(n);
    std::vector<float> inDens(n);
    std::vector<ooovio::FVioSimdVec4> outPos(n);
    std::vector<uint8_t> outKeep(n, 0u);
    for (size_t i = 0; i < n; ++i) {
        const FVector& p = out[i].Transform.Translation;
        inPos[i] = {static_cast<float>(p.X), static_cast<float>(p.Y), static_cast<float>(p.Z), 0.f};
        inDens[i] = out[i].Density;
    }

    const double offLoX = std::min(node.OffsetMin.X, node.OffsetMax.X);
    const double offHiX = std::max(node.OffsetMin.X, node.OffsetMax.X);
    const double offLoY = std::min(node.OffsetMin.Y, node.OffsetMax.Y);
    const double offHiY = std::max(node.OffsetMin.Y, node.OffsetMax.Y);
    const double offLoZ = std::min(node.OffsetMin.Z, node.OffsetMax.Z);
    const double offHiZ = std::max(node.OffsetMin.Z, node.OffsetMax.Z);

    ooovio::FVioPcgJitParams params{};
    params.min_density = -1.0e30f;
    params.max_density = 1.0e30f;
    params.invert_filter = 0u;
    params.offset_xyz[0] = static_cast<float>(offLoX);
    params.offset_xyz[1] = static_cast<float>(offLoY);
    params.offset_xyz[2] = static_cast<float>(offLoZ);
    params.offset_xyz[3] = 0.f;
    params.scale_xyz[0] = 1.f;
    params.scale_xyz[1] = 1.f;
    params.scale_xyz[2] = 1.f;
    params.scale_xyz[3] = 1.f;

    size_t keptCount = 0u;
    if (!ooovio::FVioArm64JitCompiler::ExecutePcgTransformFilterBatch(
            kernel, inPos.data(), inDens.data(), outPos.data(), outKeep.data(), n, &params, &keptCount)) {
        return EvalTransformPoints(node, inPts);
    }

    const bool hasOffsetRange = (offHiX > offLoX) || (offHiY > offLoY) || (offHiZ > offLoZ);
    const bool hasRotation =
        (node.RotationMin.Pitch != 0.0 || node.RotationMin.Yaw != 0.0 || node.RotationMin.Roll != 0.0 ||
         node.RotationMax.Pitch != 0.0 || node.RotationMax.Yaw != 0.0 || node.RotationMax.Roll != 0.0);
    const bool hasScale = (node.ScaleMin != FVector::OneVector) || (node.ScaleMax != FVector::OneVector);

    for (size_t i = 0; i < n; ++i) {
        FVioPCGPoint& pt = out[i];
        pt.Transform.Translation = FVector(
            static_cast<double>(outPos[i].x),
            static_cast<double>(outPos[i].y),
            static_cast<double>(outPos[i].z));

        if (hasOffsetRange || hasRotation || hasScale) {
            const uint64_t combinedSeed =
                (static_cast<uint64_t>(node.Seed) << 32) ^
                static_cast<uint64_t>(pt.Seed) ^
                (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull);
            DeterministicRng rng(combinedSeed);

            const double dx = rng.Range(0.0, offHiX - offLoX);
            const double dy = rng.Range(0.0, offHiY - offLoY);
            const double dz = rng.Range(0.0, offHiZ - offLoZ);
            if (hasOffsetRange) {
                pt.Transform.Translation += FVector(dx, dy, dz);
            }

            const FRotator rot(
                rng.Range(node.RotationMin.Pitch, node.RotationMax.Pitch),
                rng.Range(node.RotationMin.Yaw, node.RotationMax.Yaw),
                rng.Range(node.RotationMin.Roll, node.RotationMax.Roll));
            if (hasRotation) {
                pt.Transform.Rotation = (pt.Transform.Rotation * rot.Quaternion()).GetNormalized();
            }

            if (hasScale) {
                FVector scale;
                if (node.bUniformScale) {
                    const double s = rng.Range(node.ScaleMin.X, node.ScaleMax.X);
                    scale = FVector(s, s, s);
                } else {
                    scale = FVector(
                        rng.Range(node.ScaleMin.X, node.ScaleMax.X),
                        rng.Range(node.ScaleMin.Y, node.ScaleMax.Y),
                        rng.Range(node.ScaleMin.Z, node.ScaleMax.Z));
                }
                pt.Transform.Scale3D *= scale;
            }
        }
    }
    return out;
}

const std::shared_ptr<ooovio::FVioArm64JitBlock>& GetCachedPcgNoiseKernel() {
    static const std::shared_ptr<ooovio::FVioArm64JitBlock> kKernel =
        ooovio::FVioArm64JitCompiler::CompilePcgKernel(ooovio::EVioPcgJitKernelOp::PcgHashNoiseBatch);
    return kKernel;
}

const std::shared_ptr<ooovio::FVioArm64JitBlock>& GetCachedPcgFilterTransformKernel() {
    static const std::shared_ptr<ooovio::FVioArm64JitBlock> kKernel =
        ooovio::FVioArm64JitCompiler::CompilePcgKernel(
            ooovio::EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch);
    return kKernel;
}

const std::shared_ptr<ooovio::FVioX64JitBlock>& GetCachedX64PcgNoiseKernel() {
    static const std::shared_ptr<ooovio::FVioX64JitBlock> kKernel =
        ooovio::FVioX64JitCompiler::CompilePcgKernel(ooovio::EVioPcgJitKernelOp::PcgHashNoiseBatch);
    return kKernel;
}

const std::shared_ptr<ooovio::FVioX64JitBlock>& GetCachedX64PcgFilterTransformKernel() {
    static const std::shared_ptr<ooovio::FVioX64JitBlock> kKernel =
        ooovio::FVioX64JitCompiler::CompilePcgKernel(
            ooovio::EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch);
    return kKernel;
}

std::vector<FVioPCGPoint> EvalDensityNoiseX64Jit(const FVioPCGNode& node,
                                                 const std::vector<FVioPCGPoint>& inPts,
                                                 const ooovio::FVioX64JitBlock& kernel) {
    std::vector<FVioPCGPoint> out = inPts;
    const size_t n = out.size();
    std::vector<ooovio::FVioSimdVec4> positions(n);
    std::vector<float> densities(n);
    for (size_t i = 0; i < n; ++i) {
        const FVector& p = out[i].Transform.Translation;
        positions[i] = {static_cast<float>(p.X), static_cast<float>(p.Y), static_cast<float>(p.Z), 0.f};
        densities[i] = out[i].Density;
    }
    ooovio::FVioPcgJitParams params{};
    params.scale = static_cast<float>((node.NoiseScale > 0.0) ? node.NoiseScale : 0.005);
    params.persistence = FMath::Clamp(node.Persistence, 0.01f, 1.f);
    params.seed = node.Seed;
    params.octaves = static_cast<uint32_t>(std::max<int32>(1, node.Octaves));
    params.multiply_existing = node.bMultiplyExistingDensity ? 1u : 0u;
    if (!ooovio::FVioX64JitCompiler::ExecutePcgHashNoiseBatch(
            kernel, positions.data(), densities.data(), n, &params)) {
        return EvalDensityNoise(node, inPts);
    }
    for (size_t i = 0; i < n; ++i) out[i].Density = densities[i];
    return out;
}

std::vector<FVioPCGPoint> EvalDensityFilterX64Jit(const FVioPCGNode& node,
                                                  const std::vector<FVioPCGPoint>& inPts,
                                                  const ooovio::FVioX64JitBlock& kernel) {
    const size_t n = inPts.size();
    std::vector<ooovio::FVioSimdVec4> inPos(n), outPos(n);
    std::vector<float> inDens(n);
    std::vector<uint8_t> outKeep(n, 0u);
    for (size_t i = 0; i < n; ++i) {
        const FVector& p = inPts[i].Transform.Translation;
        inPos[i] = {static_cast<float>(p.X), static_cast<float>(p.Y), static_cast<float>(p.Z), 0.f};
        inDens[i] = inPts[i].Density;
    }
    ooovio::FVioPcgJitParams params{};
    params.min_density = std::min(node.MinDensity, node.MaxDensity);
    params.max_density = std::max(node.MinDensity, node.MaxDensity);
    params.invert_filter = node.bInvertFilter ? 1u : 0u;
    size_t keptCount = 0u;
    if (!ooovio::FVioX64JitCompiler::ExecutePcgTransformFilterBatch(
            kernel, inPos.data(), inDens.data(), outPos.data(), outKeep.data(), n, &params, &keptCount)) {
        return EvalDensityFilter(node, inPts);
    }
    std::vector<FVioPCGPoint> out;
    out.reserve(keptCount);
    for (size_t i = 0; i < n; ++i) {
        if (outKeep[i] != 0u) out.push_back(inPts[i]);
    }
    return out;
}

} // namespace

// ============================================================================
// UVioPCGGraph
// ============================================================================

double UVioPCGGraph::SamplePerlin3D(double X, double Y, double Z, uint32_t Seed) {
    const auto perm = BuildPerlinPerm(Seed);
    return SamplePerlin3DWithPerm(X, Y, Z, perm);
}

float UVioPCGGraph::SamplePerlinFbm01(const FVector& Pos, double Scale, int32 Octaves,
                                      float Persistence, float Lacunarity, uint32_t Seed) {
    const int32 octs = std::max<int32>(1, Octaves);
    const double baseFreq = (Scale > 0.0) ? Scale : 0.005;
    const double pers = static_cast<double>(FMath::Clamp(Persistence, 0.01f, 1.f));
    const double lac = static_cast<double>(std::max(1.f, Lacunarity));

    double freq = baseFreq;
    double amp = 1.0;
    double sum = 0.0;
    double norm = 0.0;
    for (int32 o = 0; o < octs; ++o) {
        sum += SamplePerlin3D(Pos.X * freq, Pos.Y * freq, Pos.Z * freq,
                              Seed + static_cast<uint32_t>(o) * 0x9E3779B9u) * amp;
        norm += amp;
        amp *= pers;
        freq *= lac;
    }
    return FMath::Clamp(static_cast<float>(0.5 * (sum / std::max(1e-9, norm)) + 0.5), 0.f, 1.f);
}

bool UVioPCGGraph::BenchmarkJitVsScalar(size_t point_count,
                                        double& out_jit_ms,
                                        double& out_scalar_ms,
                                        double& out_compile_ms) {
    out_jit_ms = 0.0;
    out_scalar_ms = 0.0;
    out_compile_ms = 0.0;
    const bool useArm64 = ooovio::FVioArm64JitCompiler::IsSupportedOnHost();
    const bool useX64 = !useArm64 && ooovio::FVioX64JitCompiler::IsSupportedOnHost();
    if (point_count == 0u || (!useArm64 && !useX64)) {
        return false;
    }

    // Build deterministic point cloud for both paths
    std::vector<FVioPCGPoint> scalarPts(point_count);
    std::vector<ooovio::FVioSimdVec4> jitPos(point_count);
    std::vector<float> jitDens(point_count, 1.0f);
    for (size_t i = 0; i < point_count; ++i) {
        const float px = static_cast<float>((i % 256u) * 50u) - 6400.0f;
        const float py = static_cast<float>((i / 256u) * 50u) - 6400.0f;
        const float pz = static_cast<float>(((i * 17u) % 64u) * 10u);
        jitPos[i] = {px, py, pz, 0.f};
        scalarPts[i].Transform.Translation = FVector(px, py, pz);
        scalarPts[i].Density = 1.0f;
        scalarPts[i].Seed = HashCoords32(static_cast<int32_t>(i & 0xFFFFu),
                                         static_cast<int32_t>(i >> 16), 1337u);
    }

    ooovio::FVioPcgJitParams params{};
    params.scale = 0.005f;
    params.persistence = 0.5f;
    params.min_density = 0.25f;
    params.max_density = 1.0f;
    params.offset_xyz[0] = 10.f;
    params.offset_xyz[1] = -5.f;
    params.offset_xyz[2] = 2.5f;
    params.offset_xyz[3] = 0.f;
    params.scale_xyz[0] = 1.f;
    params.scale_xyz[1] = 1.f;
    params.scale_xyz[2] = 1.f;
    params.scale_xyz[3] = 1.f;
    params.seed = 1337u;
    params.octaves = 3u;
    params.multiply_existing = 1u;
    params.invert_filter = 0u;

    std::vector<ooovio::FVioSimdVec4> jitOutPos(point_count);
    std::vector<uint8_t> jitKeep(point_count, 0u);
    size_t jitKept = 0u;
    std::vector<float> jitDensVerify(point_count, 1.0f);

    if (useArm64) {
        const auto tComp0 = std::chrono::steady_clock::now();
        auto noiseBlk = ooovio::FVioArm64JitCompiler::CompilePcgKernel(
            ooovio::EVioPcgJitKernelOp::PcgHashNoiseBatch);
        auto filterBlk = ooovio::FVioArm64JitCompiler::CompilePcgKernel(
            ooovio::EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch);
        out_compile_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tComp0).count();
        if (!noiseBlk || !filterBlk) return false;

        const auto tJit0 = std::chrono::steady_clock::now();
        if (!ooovio::FVioArm64JitCompiler::ExecutePcgHashNoiseBatch(
                *noiseBlk, jitPos.data(), jitDens.data(), point_count, &params)) return false;
        if (!ooovio::FVioArm64JitCompiler::ExecutePcgTransformFilterBatch(
                *filterBlk, jitPos.data(), jitDens.data(), jitOutPos.data(),
                jitKeep.data(), point_count, &params, &jitKept)) return false;
        out_jit_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tJit0).count();

        if (!ooovio::FVioArm64JitCompiler::ExecutePcgHashNoiseBatch(
                *noiseBlk, jitPos.data(), jitDensVerify.data(), point_count, &params)) return false;
    } else {
        const auto tComp0 = std::chrono::steady_clock::now();
        auto noiseBlk = ooovio::FVioX64JitCompiler::CompilePcgKernel(
            ooovio::EVioPcgJitKernelOp::PcgHashNoiseBatch);
        auto filterBlk = ooovio::FVioX64JitCompiler::CompilePcgKernel(
            ooovio::EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch);
        out_compile_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tComp0).count();
        if (!noiseBlk || !filterBlk) return false;

        const auto tJit0 = std::chrono::steady_clock::now();
        if (!ooovio::FVioX64JitCompiler::ExecutePcgHashNoiseBatch(
                *noiseBlk, jitPos.data(), jitDens.data(), point_count, &params)) return false;
        if (!ooovio::FVioX64JitCompiler::ExecutePcgTransformFilterBatch(
                *filterBlk, jitPos.data(), jitDens.data(), jitOutPos.data(),
                jitKeep.data(), point_count, &params, &jitKept)) return false;
        out_jit_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tJit0).count();

        if (!ooovio::FVioX64JitCompiler::ExecutePcgHashNoiseBatch(
                *noiseBlk, jitPos.data(), jitDensVerify.data(), point_count, &params)) return false;
    }
    for (size_t i = 0; i < point_count; ++i) {
        if (!std::isfinite(jitDens[i]) || jitDens[i] < 0.0f || jitDens[i] > 1.0f) {
            return false;
        }
        if (jitDens[i] != jitDensVerify[i]) {
            return false;
        }
    }

    // Benchmark scalar CPU path on the same point count
    FVioPCGNode noiseNode;
    noiseNode.Type = EVioPCGNodeType::DensityNoise;
    noiseNode.NoiseScale = 0.005;
    noiseNode.Octaves = 3;
    noiseNode.Persistence = 0.5f;
    noiseNode.Seed = 1337u;
    noiseNode.bMultiplyExistingDensity = true;

    FVioPCGNode filterNode;
    filterNode.Type = EVioPCGNodeType::DensityFilter;
    filterNode.MinDensity = 0.25f;
    filterNode.MaxDensity = 1.0f;
    filterNode.bInvertFilter = false;

    FVioPCGNode xformNode;
    xformNode.Type = EVioPCGNodeType::TransformPoints;
    xformNode.OffsetMin = FVector(10.0, -5.0, 2.5);
    xformNode.OffsetMax = FVector(10.0, -5.0, 2.5);

    const auto tScalar0 = std::chrono::steady_clock::now();
    std::vector<FVioPCGPoint> sNoised = EvalDensityNoise(noiseNode, scalarPts);
    std::vector<FVioPCGPoint> sFiltered = EvalDensityFilter(filterNode, sNoised);
    std::vector<FVioPCGPoint> sTransformed = EvalTransformPoints(xformNode, sFiltered);
    out_scalar_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tScalar0).count();

    for (const FVioPCGPoint& pt : sTransformed) {
        if (!std::isfinite(pt.Density) || pt.Density < 0.0f || pt.Density > 1.0f) {
            return false;
        }
    }
    return true;
}

ooovio::Uuid7 UVioPCGGraph::AddNode(const FVioPCGNode& Node) {
    FVioPCGNode copy = Node;
    if (copy.NodeId.IsNil()) {
        copy.NodeId = ooovio::Uuid7::New();
    }
    const ooovio::Uuid7 id = copy.NodeId;
    if (Nodes_.find(id) == Nodes_.end()) {
        NodeOrder_.push_back(id);
    }
    Nodes_[id] = std::move(copy);
    return id;
}

FVioPCGNode* UVioPCGGraph::FindNode(const ooovio::Uuid7& NodeId) {
    auto it = Nodes_.find(NodeId);
    return it != Nodes_.end() ? &it->second : nullptr;
}

const FVioPCGNode* UVioPCGGraph::FindNode(const ooovio::Uuid7& NodeId) const {
    auto it = Nodes_.find(NodeId);
    return it != Nodes_.end() ? &it->second : nullptr;
}

bool UVioPCGGraph::RemoveNode(const ooovio::Uuid7& NodeId) {
    if (Nodes_.erase(NodeId) == 0) return false;
    NodeOrder_.erase(std::remove(NodeOrder_.begin(), NodeOrder_.end(), NodeId), NodeOrder_.end());
    Edges_.erase(std::remove_if(Edges_.begin(), Edges_.end(), [&](const FVioPCGEdge& e) {
        return e.FromId == NodeId || e.ToId == NodeId;
    }), Edges_.end());
    return true;
}

bool UVioPCGGraph::Connect(const ooovio::Uuid7& FromId, const ooovio::Uuid7& ToId, int32 Pin) {
    if (FromId.IsNil() || ToId.IsNil() || FromId == ToId) return false;
    if (Nodes_.find(FromId) == Nodes_.end() || Nodes_.find(ToId) == Nodes_.end()) return false;
    for (const auto& e : Edges_) {
        if (e.FromId == FromId && e.ToId == ToId && e.Pin == Pin) {
            return true;
        }
    }
    Edges_.push_back({FromId, ToId, Pin});
    return true;
}

void UVioPCGGraph::Clear() {
    NodeOrder_.clear();
    Nodes_.clear();
    Edges_.clear();
}

bool UVioPCGGraph::Execute(UWorld* World,
                           std::vector<FVioPCGPoint>& OutFinalPoints,
                           std::vector<UInstancedStaticMeshComponent*>* OutSpawnedISMs) const {
    const auto evalStart = std::chrono::steady_clock::now();
    LastJitPointsProcessed = 0u;
    LastEvalTimeMs = 0.0;

    OutFinalPoints.clear();
    if (Nodes_.empty()) {
        LastEvalTimeMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - evalStart).count();
        return true;
    }

    std::unordered_map<ooovio::Uuid7, size_t> inDegree;
    std::unordered_map<ooovio::Uuid7, size_t> outDegree;
    std::unordered_map<ooovio::Uuid7, std::vector<ooovio::Uuid7>> outgoing;
    std::unordered_map<ooovio::Uuid7, std::vector<FVioPCGEdge>> incoming;

    for (const auto& id : NodeOrder_) {
        inDegree[id] = 0;
        outDegree[id] = 0;
    }

    for (const auto& edge : Edges_) {
        if (Nodes_.find(edge.FromId) == Nodes_.end() || Nodes_.find(edge.ToId) == Nodes_.end()) {
            continue;
        }
        outgoing[edge.FromId].push_back(edge.ToId);
        incoming[edge.ToId].push_back(edge);
        ++inDegree[edge.ToId];
        ++outDegree[edge.FromId];
    }

    // Kahn's topological sort preserving deterministic insertion order
    std::queue<ooovio::Uuid7> ready;
    for (const auto& id : NodeOrder_) {
        if (inDegree[id] == 0) {
            ready.push(id);
        }
    }

    std::vector<ooovio::Uuid7> topoOrder;
    topoOrder.reserve(Nodes_.size());

    while (!ready.empty()) {
        const ooovio::Uuid7 cur = ready.front();
        ready.pop();
        topoOrder.push_back(cur);

        auto it = outgoing.find(cur);
        if (it != outgoing.end()) {
            for (const auto& nextId : it->second) {
                auto degIt = inDegree.find(nextId);
                if (degIt != inDegree.end() && degIt->second > 0) {
                    --degIt->second;
                    if (degIt->second == 0) {
                        ready.push(nextId);
                    }
                }
            }
        }
    }

    if (topoOrder.size() != Nodes_.size()) {
        // Cycle detected
        LastEvalTimeMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - evalStart).count();
        return false;
    }

    const bool useJit = bUseArm64Jit && ooovio::FVioArm64JitCompiler::IsSupportedOnHost();
    const bool useX64Jit = bUseArm64Jit && !useJit && ooovio::FVioX64JitCompiler::IsSupportedOnHost();

    std::unordered_map<ooovio::Uuid7, std::vector<FVioPCGPoint>> nodeOutputs;
    nodeOutputs.reserve(Nodes_.size());

    for (const auto& nodeId : topoOrder) {
        const FVioPCGNode& node = Nodes_.at(nodeId);

        std::vector<FVioPCGPoint> pin0;
        std::vector<FVioPCGPoint> pin1;
        auto inIt = incoming.find(nodeId);
        if (inIt != incoming.end()) {
            for (const auto& edge : inIt->second) {
                auto srcIt = nodeOutputs.find(edge.FromId);
                if (srcIt == nodeOutputs.end()) continue;
                std::vector<FVioPCGPoint>& target = (edge.Pin == 1) ? pin1 : pin0;
                target.insert(target.end(), srcIt->second.begin(), srcIt->second.end());
            }
        }

        std::vector<FVioPCGPoint> result;
        switch (node.Type) {
            case EVioPCGNodeType::SurfaceSampler:
                result = EvalSurfaceSampler(node, World);
                break;
            case EVioPCGNodeType::SplineSampler:
                result = EvalSplineSampler(node);
                break;
            case EVioPCGNodeType::DensityNoise:
                if (useJit && pin0.size() >= 64u) {
                    const auto& kernel = GetCachedPcgNoiseKernel();
                    if (kernel && kernel->code_ptr != nullptr) {
                        result = EvalDensityNoiseJit(node, pin0, *kernel);
                        LastJitPointsProcessed += pin0.size();
                        break;
                    }
                } else if (useX64Jit && pin0.size() >= 64u) {
                    const auto& kernel = GetCachedX64PcgNoiseKernel();
                    if (kernel && kernel->code_ptr != nullptr) {
                        result = EvalDensityNoiseX64Jit(node, pin0, *kernel);
                        LastJitPointsProcessed += pin0.size();
                        break;
                    }
                }
                result = EvalDensityNoise(node, pin0);
                break;
            case EVioPCGNodeType::DensityFilter:
                if (useJit && pin0.size() >= 64u) {
                    const auto& kernel = GetCachedPcgFilterTransformKernel();
                    if (kernel && kernel->code_ptr != nullptr) {
                        result = EvalDensityFilterJit(node, pin0, *kernel);
                        LastJitPointsProcessed += pin0.size();
                        break;
                    }
                } else if (useX64Jit && pin0.size() >= 64u) {
                    const auto& kernel = GetCachedX64PcgFilterTransformKernel();
                    if (kernel && kernel->code_ptr != nullptr) {
                        result = EvalDensityFilterX64Jit(node, pin0, *kernel);
                        LastJitPointsProcessed += pin0.size();
                        break;
                    }
                }
                result = EvalDensityFilter(node, pin0);
                break;
            case EVioPCGNodeType::BoundsModifier:
                result = EvalBoundsModifier(node, pin0);
                break;
            case EVioPCGNodeType::Difference:
                result = EvalDifference(node, pin0, pin1);
                break;
            case EVioPCGNodeType::TransformPoints:
                if (useJit && pin0.size() >= 64u) {
                    const auto& kernel = GetCachedPcgFilterTransformKernel();
                    if (kernel && kernel->code_ptr != nullptr) {
                        result = EvalTransformPointsJit(node, pin0, *kernel);
                        LastJitPointsProcessed += pin0.size();
                        break;
                    }
                }
                result = EvalTransformPoints(node, pin0);
                break;
            case EVioPCGNodeType::SelfPruning:
                result = EvalSelfPruning(node, pin0);
                break;
            case EVioPCGNodeType::StaticMeshSpawner:
                result = EvalStaticMeshSpawner(node, pin0, World, OutSpawnedISMs);
                break;
        }

        nodeOutputs.emplace(nodeId, std::move(result));
    }

    for (const auto& nodeId : topoOrder) {
        if (outDegree[nodeId] == 0) {
            const auto& pts = nodeOutputs[nodeId];
            OutFinalPoints.insert(OutFinalPoints.end(), pts.begin(), pts.end());
        }
    }

    LastEvalTimeMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - evalStart).count();
    return true;
}

// ============================================================================
// UVioPCGComponent
// ============================================================================

bool UVioPCGComponent::Generate(UWorld* World) {
    Cleanup();
    if (!Graph) return false;
    UWorld* targetWorld = World ? World : GetWorld();

    std::vector<UInstancedStaticMeshComponent*> spawned;
    const bool ok = Graph->Execute(targetWorld, LastPoints, &spawned);
    if (!ok) {
        LastPoints.clear();
        LastPointCount = 0;
        return false;
    }

    LastPointCount = LastPoints.size();
    for (UInstancedStaticMeshComponent* ism : spawned) {
        if (ism) {
            SpawnedISMs.Add(ism);
        }
    }
    return true;
}

void UVioPCGComponent::Cleanup() {
    for (UInstancedStaticMeshComponent* ism : SpawnedISMs) {
        if (ism) {
            ism->ClearInstances();
            ism->UnregisterComponent();
        }
    }
    SpawnedISMs.Empty();
    LastPoints.clear();
    LastPointCount = 0;
}

void UVioPCGComponent::AddReferencedObjects(FReferenceCollector& Collector) {
    UActorComponent::AddReferencedObjects(Collector);
    if (Graph) Collector.AddReferencedObject(Graph);
    for (UInstancedStaticMeshComponent* ism : SpawnedISMs) {
        if (ism) Collector.AddReferencedObject(ism);
    }
}
