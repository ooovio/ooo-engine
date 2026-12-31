#include "ooovio/vio_dynamic_mesh.h"
#include "ue/Hash/Blake3.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace {

constexpr double kTwoPi = 6.28318530717958647692;

static inline float Fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

static inline float LerpF(float a, float b, float t) {
    return a + t * (b - a);
}

static inline uint32_t Hash2D(int32_t ix, int32_t iy) {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u + static_cast<uint32_t>(iy) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

static inline float Grad2D(int32_t ix, int32_t iy, float dx, float dy) {
    uint32_t h = Hash2D(ix, iy) & 7u;
    static constexpr float kDirs[8][2] = {
        { 1.0f,  0.0f}, {-1.0f,  0.0f}, { 0.0f,  1.0f}, { 0.0f, -1.0f},
        { 0.70710678f,  0.70710678f}, {-0.70710678f,  0.70710678f},
        { 0.70710678f, -0.70710678f}, {-0.70710678f, -0.70710678f}
    };
    return kDirs[h][0] * dx + kDirs[h][1] * dy;
}

static float Perlin2D(float x, float y) {
    int32_t x0 = static_cast<int32_t>(std::floor(x));
    int32_t y0 = static_cast<int32_t>(std::floor(y));
    float fx = x - static_cast<float>(x0);
    float fy = y - static_cast<float>(y0);
    float u = Fade(fx);
    float v = Fade(fy);

    float n00 = Grad2D(x0,     y0,     fx,        fy);
    float n10 = Grad2D(x0 + 1, y0,     fx - 1.0f, fy);
    float n01 = Grad2D(x0,     y0 + 1, fx,        fy - 1.0f);
    float n11 = Grad2D(x0 + 1, y0 + 1, fx - 1.0f, fy - 1.0f);

    return LerpF(LerpF(n00, n10, u), LerpF(n01, n11, u), v);
}

static FVector TransformNormal(const FTransform& xf, const FVector& n) {
    return xf.GetRotation().RotateVector(n).GetSafeNormal();
}

static inline double SmoothStepD(double e0, double e1, double x) {
    const double span = e1 - e0;
    const double t = (std::fabs(span) > 1e-12) ? std::clamp((x - e0) / span, 0.0, 1.0) : (x >= e1 ? 1.0 : 0.0);
    return t * t * (3.0 - 2.0 * t);
}

static inline FColor ComputeStylizedIslandVertexColor(double z_cm, double normal_z, double wx, double wy) {
    // Warm golden sand near waterline (Z < 35 cm), lush meadow grass on plateau (Z >= 35 cm, N.Z >= 0.72),
    // mossy coastal cliff rock on steeper slopes (N.Z < 0.72).
    const double n_macro = static_cast<double>(Perlin2D(static_cast<float>(wx * 0.0022), static_cast<float>(wy * 0.0022)));
    const double n_micro = static_cast<double>(Perlin2D(static_cast<float>(wx * 0.0085 + 7.1), static_cast<float>(wy * 0.0085 - 3.9)));
    const double meadow_var = (n_macro * 0.65 + n_micro * 0.35);

    // Subtle underwater wet-sand darkening below -15 cm while keeping Z in [0, 35) warm golden sand (228, 206, 148)
    const double wet_t = SmoothStepD(-55.0, -8.0, z_cm);
    const double sand_r = 194.0 + (228.0 - 194.0) * wet_t;
    const double sand_g = 174.0 + (206.0 - 174.0) * wet_t;
    const double sand_b = 122.0 + (148.0 - 122.0) * wet_t;

    // Lush vibrant meadow grass centered on (108, 178, 76) with subtle painterly variation
    const double grass_r = std::clamp(108.0 + meadow_var * 8.0, 92.0, 126.0);
    const double grass_g = std::clamp(178.0 + meadow_var * 9.0, 162.0, 196.0);
    const double grass_b = std::clamp(76.0  + meadow_var * 6.0, 62.0, 92.0);

    // Mossy coastal cliff rock centered on (138, 132, 118)
    const double rock_r = std::clamp(138.0 + n_micro * 6.0, 124.0, 152.0);
    const double rock_g = std::clamp(132.0 + n_micro * 6.0, 118.0, 146.0);
    const double rock_b = std::clamp(118.0 + n_micro * 5.0, 106.0, 132.0);

    const double grass_w = SmoothStepD(28.0, 40.0, z_cm);
    double r = sand_r + (grass_r - sand_r) * grass_w;
    double g = sand_g + (grass_g - sand_g) * grass_w;
    double b = sand_b + (grass_b - sand_b) * grass_w;

    const double cliff_w = 1.0 - SmoothStepD(0.64, 0.75, std::fabs(normal_z));
    r = r + (rock_r - r) * cliff_w;
    g = g + (rock_g - g) * cliff_w;
    b = b + (rock_b - b) * cliff_w;

    return FColor(static_cast<uint8>(std::clamp(std::lround(r), 0L, 255L)),
                  static_cast<uint8>(std::clamp(std::lround(g), 0L, 255L)),
                  static_cast<uint8>(std::clamp(std::lround(b), 0L, 255L)),
                  255u);
}

static bool HasIslandScaleXY(const TArray<FVector>& positions) {
    if (positions.Num() < 12) return false;
    double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
    for (int32 i = 0; i < positions.Num(); ++i) {
        min_x = std::min(min_x, positions[i].X);
        max_x = std::max(max_x, positions[i].X);
        min_y = std::min(min_y, positions[i].Y);
        max_y = std::max(max_y, positions[i].Y);
    }
    return std::max(max_x - min_x, max_y - min_y) > 200.0;
}

} // namespace

void UVioDynamicMeshComponent::ClearDynamicMesh() {
    Positions.Empty();
    Triangles.Empty();
    Normals.Empty();
    UVs.Empty();
    Colors.Empty();
    bIslandWelded = false;
    PrimitiveAppendCount = 0;
    WeldedGridSize = 0;
    WeldedMinX = 0.0;
    WeldedMinY = 0.0;
    WeldedStepX = 0.0;
    WeldedStepY = 0.0;
    ClearAllMeshSections();
}

int32 UVioDynamicMeshComponent::AppendBox(const FVector& HalfExtents,
                                          const FTransform& Transform,
                                          const FColor& VertexColor,
                                          int32 OriginMode) {
    const double hx = std::max(0.5, std::fabs(HalfExtents.X));
    const double hy = std::max(0.5, std::fabs(HalfExtents.Y));
    const double hz = std::max(0.5, std::fabs(HalfExtents.Z));
    // UE5 EGeometryScriptPrimitiveOriginMode: 0=Center, 1=Base, 2=Top
    const double z_off = (OriginMode == 1) ? hz : (OriginMode == 2 ? -hz : 0.0);

    struct FaceDesc {
        FVector n;
        FVector p[4];
    };
    const FaceDesc faces[6] = {
        {FVector( 0,  0,  1), {FVector(-hx, -hy,  hz + z_off), FVector( hx, -hy,  hz + z_off), FVector( hx,  hy,  hz + z_off), FVector(-hx,  hy,  hz + z_off)}},
        {FVector( 0,  0, -1), {FVector(-hx,  hy, -hz + z_off), FVector( hx,  hy, -hz + z_off), FVector( hx, -hy, -hz + z_off), FVector(-hx, -hy, -hz + z_off)}},
        {FVector( 1,  0,  0), {FVector( hx, -hy, -hz + z_off), FVector( hx,  hy, -hz + z_off), FVector( hx,  hy,  hz + z_off), FVector( hx, -hy,  hz + z_off)}},
        {FVector(-1,  0,  0), {FVector(-hx,  hy, -hz + z_off), FVector(-hx, -hy, -hz + z_off), FVector(-hx, -hy,  hz + z_off), FVector(-hx,  hy,  hz + z_off)}},
        {FVector( 0,  1,  0), {FVector( hx,  hy, -hz + z_off), FVector(-hx,  hy, -hz + z_off), FVector(-hx,  hy,  hz + z_off), FVector( hx,  hy,  hz + z_off)}},
        {FVector( 0, -1,  0), {FVector(-hx, -hy, -hz + z_off), FVector( hx, -hy, -hz + z_off), FVector( hx, -hy,  hz + z_off), FVector(-hx, -hy,  hz + z_off)}}
    };
    static const FVector2D kUVs[4] = {
        FVector2D(0.0, 0.0), FVector2D(1.0, 0.0), FVector2D(1.0, 1.0), FVector2D(0.0, 1.0)
    };

    const int32 start_tri = Triangles.Num() / 3;
    for (const auto& f : faces) {
        const int32 base = Positions.Num();
        const FVector wn = TransformNormal(Transform, f.n);
        for (int i = 0; i < 4; ++i) {
            Positions.Add(Transform.TransformPosition(f.p[i]));
            Normals.Add(wn);
            UVs.Add(kUVs[i]);
            Colors.Add(VertexColor);
        }
        Triangles.Add(base + 0); Triangles.Add(base + 1); Triangles.Add(base + 2);
        Triangles.Add(base + 0); Triangles.Add(base + 2); Triangles.Add(base + 3);
    }

    bIslandWelded = false;
    WeldedGridSize = 0;
    ++PrimitiveAppendCount;
    if (bAutoCommitOnEdit) CommitToRenderMesh(true);
    return (Triangles.Num() / 3) - start_tri;
}

int32 UVioDynamicMeshComponent::AppendCylinder(float Radius,
                                               float Height,
                                               int32 RadialSteps,
                                               const FTransform& Transform,
                                               const FColor& VertexColor) {
    const double r = std::max(0.5, static_cast<double>(std::fabs(Radius)));
    const double h = std::max(0.5, static_cast<double>(std::fabs(Height)));
    const double hz = h * 0.5;
    const int32 segs = std::clamp(RadialSteps, 3, 128);
    const int32 start_tri = Triangles.Num() / 3;

    // Side ring vertices (bottom + top)
    const int32 side_base = Positions.Num();
    for (int32 i = 0; i <= segs; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(segs);
        const double ang = u * kTwoPi;
        const double cx = std::cos(ang);
        const double sy = std::sin(ang);
        const FVector n = TransformNormal(Transform, FVector(cx, sy, 0.0));

        Positions.Add(Transform.TransformPosition(FVector(r * cx, r * sy, -hz)));
        Normals.Add(n);
        UVs.Add(FVector2D(u, 0.0));
        Colors.Add(VertexColor);

        Positions.Add(Transform.TransformPosition(FVector(r * cx, r * sy, hz)));
        Normals.Add(n);
        UVs.Add(FVector2D(u, 1.0));
        Colors.Add(VertexColor);
    }
    for (int32 i = 0; i < segs; ++i) {
        int32 b0 = side_base + i * 2;
        int32 t0 = b0 + 1;
        int32 b1 = b0 + 2;
        int32 t1 = b0 + 3;
        Triangles.Add(b0); Triangles.Add(b1); Triangles.Add(t1);
        Triangles.Add(b0); Triangles.Add(t1); Triangles.Add(t0);
    }

    // Top cap
    const FVector top_n = TransformNormal(Transform, FVector(0.0, 0.0, 1.0));
    const int32 top_center = Positions.Num();
    Positions.Add(Transform.TransformPosition(FVector(0.0, 0.0, hz)));
    Normals.Add(top_n);
    UVs.Add(FVector2D(0.5, 0.5));
    Colors.Add(VertexColor);
    for (int32 i = 0; i <= segs; ++i) {
        const double ang = (static_cast<double>(i) / static_cast<double>(segs)) * kTwoPi;
        const double cx = std::cos(ang), sy = std::sin(ang);
        Positions.Add(Transform.TransformPosition(FVector(r * cx, r * sy, hz)));
        Normals.Add(top_n);
        UVs.Add(FVector2D(0.5 + 0.5 * cx, 0.5 + 0.5 * sy));
        Colors.Add(VertexColor);
    }
    for (int32 i = 0; i < segs; ++i) {
        Triangles.Add(top_center);
        Triangles.Add(top_center + 1 + i);
        Triangles.Add(top_center + 2 + i);
    }

    // Bottom cap
    const FVector bot_n = TransformNormal(Transform, FVector(0.0, 0.0, -1.0));
    const int32 bot_center = Positions.Num();
    Positions.Add(Transform.TransformPosition(FVector(0.0, 0.0, -hz)));
    Normals.Add(bot_n);
    UVs.Add(FVector2D(0.5, 0.5));
    Colors.Add(VertexColor);
    for (int32 i = 0; i <= segs; ++i) {
        const double ang = (static_cast<double>(i) / static_cast<double>(segs)) * kTwoPi;
        const double cx = std::cos(ang), sy = std::sin(ang);
        Positions.Add(Transform.TransformPosition(FVector(r * cx, r * sy, -hz)));
        Normals.Add(bot_n);
        UVs.Add(FVector2D(0.5 + 0.5 * cx, 0.5 + 0.5 * sy));
        Colors.Add(VertexColor);
    }
    for (int32 i = 0; i < segs; ++i) {
        Triangles.Add(bot_center);
        Triangles.Add(bot_center + 2 + i);
        Triangles.Add(bot_center + 1 + i);
    }

    bIslandWelded = false;
    WeldedGridSize = 0;
    ++PrimitiveAppendCount;
    if (bAutoCommitOnEdit) CommitToRenderMesh(true);
    return (Triangles.Num() / 3) - start_tri;
}

int32 UVioDynamicMeshComponent::AppendDisc(float Radius,
                                           int32 RadialSteps,
                                           const FTransform& Transform,
                                           const FColor& VertexColor) {
    const double r = std::max(0.5, static_cast<double>(std::fabs(Radius)));
    const int32 segs = std::clamp(RadialSteps, 3, 128);
    const int32 start_tri = Triangles.Num() / 3;
    const FVector n = TransformNormal(Transform, FVector(0.0, 0.0, 1.0));

    const int32 center = Positions.Num();
    Positions.Add(Transform.TransformPosition(FVector::ZeroVector));
    Normals.Add(n);
    UVs.Add(FVector2D(0.5, 0.5));
    Colors.Add(VertexColor);

    for (int32 i = 0; i <= segs; ++i) {
        const double ang = (static_cast<double>(i) / static_cast<double>(segs)) * kTwoPi;
        const double cx = std::cos(ang), sy = std::sin(ang);
        Positions.Add(Transform.TransformPosition(FVector(r * cx, r * sy, 0.0)));
        Normals.Add(n);
        UVs.Add(FVector2D(0.5 + 0.5 * cx, 0.5 + 0.5 * sy));
        Colors.Add(VertexColor);
    }
    for (int32 i = 0; i < segs; ++i) {
        Triangles.Add(center);
        Triangles.Add(center + 1 + i);
        Triangles.Add(center + 2 + i);
    }

    bIslandWelded = false;
    WeldedGridSize = 0;
    ++PrimitiveAppendCount;
    if (bAutoCommitOnEdit) CommitToRenderMesh(true);
    return (Triangles.Num() / 3) - start_tri;
}

int32 UVioDynamicMeshComponent::AppendCone(float BaseRadius,
                                           float TopRadius,
                                           float Height,
                                           int32 RadialSteps,
                                           const FTransform& Transform,
                                           const FColor& VertexColor,
                                           int32 OriginMode,
                                           int32 HeightSteps) {
    const double rb = std::max(0.5, static_cast<double>(std::fabs(BaseRadius)));
    const double rt = std::max(0.0, static_cast<double>(std::fabs(TopRadius)));
    const double h = std::max(1.0, static_cast<double>(std::fabs(Height)));
    // UE5 EGeometryScriptPrimitiveOriginMode: 0=Center, 1=Base, 2=Top
    const double z0 = (OriginMode == 0) ? (-0.5 * h) : (OriginMode == 2 ? -h : 0.0);
    const int32 segs = std::clamp(RadialSteps, 3, 128);
    const int32 hsteps = std::clamp(HeightSteps, 1, 16);
    const int32 start_tri = Triangles.Num() / 3;
    const int32 side_base = Positions.Num();

    for (int32 hs = 0; hs <= hsteps; ++hs) {
        const double tv = static_cast<double>(hs) / static_cast<double>(hsteps);
        const double r = rb + (rt - rb) * tv;
        const double z = z0 + h * tv;
        for (int32 i = 0; i <= segs; ++i) {
            const double u = static_cast<double>(i) / static_cast<double>(segs);
            const double ang = u * kTwoPi;
            const double cx = std::cos(ang);
            const double sy = std::sin(ang);
            const FVector n = TransformNormal(Transform, FVector(cx, sy, (rb - rt) / h).GetSafeNormal());
            Positions.Add(Transform.TransformPosition(FVector(r * cx, r * sy, z)));
            Normals.Add(n);
            UVs.Add(FVector2D(u, tv));
            Colors.Add(VertexColor);
        }
    }
    const int32 stride = segs + 1;
    for (int32 hs = 0; hs < hsteps; ++hs) {
        for (int32 i = 0; i < segs; ++i) {
            int32 b0 = side_base + hs * stride + i;
            int32 b1 = b0 + 1;
            int32 t0 = side_base + (hs + 1) * stride + i;
            int32 t1 = t0 + 1;
            Triangles.Add(b0); Triangles.Add(b1); Triangles.Add(t1);
            Triangles.Add(b0); Triangles.Add(t1); Triangles.Add(t0);
        }
    }
    if (rt > 0.5) {
        const FVector top_n = TransformNormal(Transform, FVector(0.0, 0.0, 1.0));
        const int32 tc = Positions.Num();
        Positions.Add(Transform.TransformPosition(FVector(0.0, 0.0, z0 + h)));
        Normals.Add(top_n);
        UVs.Add(FVector2D(0.5, 0.5));
        Colors.Add(VertexColor);
        for (int32 i = 0; i <= segs; ++i) {
            const double ang = (static_cast<double>(i) / static_cast<double>(segs)) * kTwoPi;
            const double cx = std::cos(ang), sy = std::sin(ang);
            Positions.Add(Transform.TransformPosition(FVector(rt * cx, rt * sy, z0 + h)));
            Normals.Add(top_n);
            UVs.Add(FVector2D(0.5 + 0.5 * cx, 0.5 + 0.5 * sy));
            Colors.Add(VertexColor);
        }
        for (int32 i = 0; i < segs; ++i) {
            Triangles.Add(tc);
            Triangles.Add(tc + 1 + i);
            Triangles.Add(tc + 2 + i);
        }
    }
    bIslandWelded = false;
    WeldedGridSize = 0;
    ++PrimitiveAppendCount;
    if (bAutoCommitOnEdit) CommitToRenderMesh(true);
    return (Triangles.Num() / 3) - start_tri;
}

void UVioDynamicMeshComponent::ApplySubdivision(int32 Levels) {
    const int32 lvls = std::clamp(Levels, 1, 3);
    for (int32 lv = 0; lv < lvls; ++lv) {
        const int32 ntris = Triangles.Num() / 3;
        if (ntris <= 0 || ntris > 65536) break;
        std::unordered_map<uint64_t, int32> edge_mid;
        edge_mid.reserve(static_cast<size_t>(ntris) * 3u);
        auto getMid = [&](int32 a, int32 b) -> int32 {
            uint64_t lo = static_cast<uint64_t>(std::min(a, b));
            uint64_t hi = static_cast<uint64_t>(std::max(a, b));
            uint64_t key = (lo << 32u) | hi;
            auto it = edge_mid.find(key);
            if (it != edge_mid.end()) return it->second;
            const int32 idx = Positions.Num();
            const FVector mp = (Positions[a] + Positions[b]) * 0.5;
            const FVector mn = (Normals.IsValidIndex(a) && Normals.IsValidIndex(b))
                ? (Normals[a] + Normals[b]).GetSafeNormal() : FVector::UpVector;
            const FVector2D muv = (UVs.IsValidIndex(a) && UVs.IsValidIndex(b))
                ? (UVs[a] + UVs[b]) * 0.5 : FVector2D::ZeroVector;
            const FColor mc = (Colors.IsValidIndex(a) && Colors.IsValidIndex(b))
                ? FColor(static_cast<uint8>((int(Colors[a].R) + int(Colors[b].R)) / 2),
                         static_cast<uint8>((int(Colors[a].G) + int(Colors[b].G)) / 2),
                         static_cast<uint8>((int(Colors[a].B) + int(Colors[b].B)) / 2),
                         static_cast<uint8>((int(Colors[a].A) + int(Colors[b].A)) / 2))
                : FColor::White;
            Positions.Add(mp);
            Normals.Add(mn);
            UVs.Add(muv);
            Colors.Add(mc);
            edge_mid.emplace(key, idx);
            return idx;
        };
        TArray<int32> next_tris;
        next_tris.Reserve(Triangles.Num() * 4);
        for (int32 t = 0; t + 2 < Triangles.Num(); t += 3) {
            const int32 i0 = Triangles[t], i1 = Triangles[t + 1], i2 = Triangles[t + 2];
            if (!Positions.IsValidIndex(i0) || !Positions.IsValidIndex(i1) || !Positions.IsValidIndex(i2)) continue;
            const int32 m01 = getMid(i0, i1);
            const int32 m12 = getMid(i1, i2);
            const int32 m20 = getMid(i2, i0);
            next_tris.Add(i0);  next_tris.Add(m01); next_tris.Add(m20);
            next_tris.Add(m01); next_tris.Add(i1);  next_tris.Add(m12);
            next_tris.Add(m20); next_tris.Add(m12); next_tris.Add(i2);
            next_tris.Add(m01); next_tris.Add(m12); next_tris.Add(m20);
        }
        Triangles = std::move(next_tris);
    }
    ComputeSmoothNormals();
    if (bAutoCommitOnEdit) CommitToRenderMesh(true);
}

void UVioDynamicMeshComponent::ApplyPlaneCut(const FVector& PlaneOrigin, const FVector& PlaneNormal, bool bFillHole) {
    const FVector nrm = PlaneNormal.SizeSquared() > 1e-8 ? PlaneNormal.GetSafeNormal() : FVector::UpVector;
    if (Positions.Num() < 3 || Triangles.Num() < 3) return;

    auto signedDist = [&](const FVector& p) -> double {
        return FVector::DotProduct(p - PlaneOrigin, nrm);
    };
    auto interpVert = [&](int32 a, int32 b, double da, double db) -> int32 {
        const double denom = da - db;
        const double t = (std::fabs(denom) > 1e-9) ? std::clamp(da / denom, 0.0, 1.0) : 0.5;
        const int32 idx = Positions.Num();
        Positions.Add(FMath::Lerp(Positions[a], Positions[b], t));
        Normals.Add((Normals.IsValidIndex(a) && Normals.IsValidIndex(b))
            ? FMath::Lerp(Normals[a], Normals[b], t).GetSafeNormal() : nrm);
        UVs.Add((UVs.IsValidIndex(a) && UVs.IsValidIndex(b))
            ? FMath::Lerp(UVs[a], UVs[b], t) : FVector2D::ZeroVector);
        Colors.Add(Colors.IsValidIndex(a) ? Colors[a] : FColor::White);
        return idx;
    };

    TArray<int32> out_tris;
    out_tris.Reserve(Triangles.Num());
    std::vector<int32> cut_verts;
    for (int32 t = 0; t + 2 < Triangles.Num(); t += 3) {
        int32 idx[3] = {Triangles[t], Triangles[t + 1], Triangles[t + 2]};
        if (!Positions.IsValidIndex(idx[0]) || !Positions.IsValidIndex(idx[1]) || !Positions.IsValidIndex(idx[2])) continue;
        double d[3] = {signedDist(Positions[idx[0]]), signedDist(Positions[idx[1]]), signedDist(Positions[idx[2]])};
        int inside[3], outside[3];
        int nin = 0, nout = 0;
        for (int k = 0; k < 3; ++k) {
            // UE GeometryScript ApplyMeshPlaneCut removes the +Normal half-space and keeps d <= 0
            if (d[k] <= 1e-4) inside[nin++] = k;
            else outside[nout++] = k;
        }
        if (nin == 3) {
            out_tris.Add(idx[0]); out_tris.Add(idx[1]); out_tris.Add(idx[2]);
        } else if (nin == 1) {
            int a = inside[0], b = (a + 1) % 3, c = (a + 2) % 3;
            int ab = interpVert(idx[a], idx[b], d[a], d[b]);
            int ac = interpVert(idx[a], idx[c], d[a], d[c]);
            out_tris.Add(idx[a]); out_tris.Add(ab); out_tris.Add(ac);
            cut_verts.push_back(ab); cut_verts.push_back(ac);
        } else if (nin == 2) {
            int o = outside[0], a = (o + 1) % 3, b = (o + 2) % 3;
            int oa = interpVert(idx[a], idx[o], d[a], d[o]);
            int ob = interpVert(idx[b], idx[o], d[b], d[o]);
            out_tris.Add(idx[a]); out_tris.Add(idx[b]); out_tris.Add(ob);
            out_tris.Add(idx[a]); out_tris.Add(ob); out_tris.Add(oa);
            cut_verts.push_back(oa); cut_verts.push_back(ob);
        }
    }

    // Optional cap fan for planar plateau/seabed cuts when enough boundary segments exist
    if (bFillHole && cut_verts.size() >= 6u) {
        FVector centroid = FVector::ZeroVector;
        for (int32 vi : cut_verts) centroid += Positions[vi];
        centroid = centroid / static_cast<double>(cut_verts.size());
        const int32 cidx = Positions.Num();
        Positions.Add(centroid);
        Normals.Add(-nrm);
        UVs.Add(FVector2D(0.5, 0.5));
        Colors.Add(FColor(92, 168, 72, 255));
        for (size_t k = 0; k + 1 < cut_verts.size(); k += 2) {
            out_tris.Add(cidx);
            out_tris.Add(cut_verts[k + 1]);
            out_tris.Add(cut_verts[k]);
        }
    }

    if (out_tris.Num() >= std::max(3, Triangles.Num() / 5)) {
        Triangles = std::move(out_tris);
        bIslandWelded = false;
        WeldedGridSize = 0;
        if (!bIslandWelded && PrimitiveAppendCount >= 2 && HasIslandScaleXY(Positions)) {
            WeldAndRemeshIsland();
            return;
        }
        ComputeSmoothNormals();
        if (bAutoCommitOnEdit) CommitToRenderMesh(true);
    }
}

void UVioDynamicMeshComponent::ApplyPlanarUVProjection(const FTransform& PlaneTransform, float Scale) {
    const double inv_s = 1.0 / std::max(1.0, static_cast<double>(std::fabs(Scale)));
    UVs.Empty();
    UVs.Reserve(Positions.Num());
    const FVector orig = PlaneTransform.GetLocation();
    const FQuat inv_q = PlaneTransform.GetRotation().Inverse();
    for (int32 i = 0; i < Positions.Num(); ++i) {
        const FVector lp = inv_q.RotateVector(Positions[i] - orig);
        UVs.Add(FVector2D(lp.X * inv_s, lp.Y * inv_s));
    }
    if (bAutoCommitOnEdit && Triangles.Num() >= 3) CommitToRenderMesh(true);
}

void UVioDynamicMeshComponent::WeldAndRemeshIsland() {
    if (Positions.Num() < 3 || Triangles.Num() < 3) return;

    double min_x = 1e30, max_x = -1e30;
    double min_y = 1e30, max_y = -1e30;
    double min_z = 1e30, max_z = -1e30;
    for (int32 i = 0; i < Positions.Num(); ++i) {
        const FVector& p = Positions[i];
        min_x = std::min(min_x, p.X);
        max_x = std::max(max_x, p.X);
        min_y = std::min(min_y, p.Y);
        max_y = std::max(max_y, p.Y);
        min_z = std::min(min_z, p.Z);
        max_z = std::max(max_z, p.Z);
    }
    if (std::max(max_x - min_x, max_y - min_y) < 1.0) return;

    constexpr int32 kGrid = 48;
    const double kSkirtMarginCm = std::max(220.0, 0.08 * std::max(max_x - min_x, max_y - min_y));
    constexpr double kSeabedZ = -60.0;

    const double gx_min = min_x - kSkirtMarginCm;
    const double gx_max = max_x + kSkirtMarginCm;
    const double gy_min = min_y - kSkirtMarginCm;
    const double gy_max = max_y + kSkirtMarginCm;
    const double span_x = std::max(1.0, gx_max - gx_min);
    const double span_y = std::max(1.0, gy_max - gy_min);
    const double step_x = span_x / static_cast<double>(kGrid - 1);
    const double step_y = span_y / static_cast<double>(kGrid - 1);
    const double inv_step_x = 1.0 / step_x;
    const double inv_step_y = 1.0 / step_y;

    const size_t ncells = static_cast<size_t>(kGrid * kGrid);
    std::vector<uint8_t> has_hit(ncells, 0u);
    std::vector<double> raw_top_z(ncells, -1e30);

    // 1. Sample union of existing primitive upper heights on the 48x48 lattice via exact 2D XY triangle coverage
    for (int32 t = 0; t + 2 < Triangles.Num(); t += 3) {
        const int32 i0 = Triangles[t];
        const int32 i1 = Triangles[t + 1];
        const int32 i2 = Triangles[t + 2];
        if (!Positions.IsValidIndex(i0) || !Positions.IsValidIndex(i1) || !Positions.IsValidIndex(i2)) continue;
        const FVector& p0 = Positions[i0];
        const FVector& p1 = Positions[i1];
        const FVector& p2 = Positions[i2];
        if (std::max({p0.Z, p1.Z, p2.Z}) < -15.0) continue;

        const double denom = (p1.X - p0.X) * (p2.Y - p0.Y) - (p2.X - p0.X) * (p1.Y - p0.Y);
        if (std::fabs(denom) < 1e-6) continue;
        const double inv_denom = 1.0 / denom;

        const double tx0 = std::min({p0.X, p1.X, p2.X});
        const double tx1 = std::max({p0.X, p1.X, p2.X});
        const double ty0 = std::min({p0.Y, p1.Y, p2.Y});
        const double ty1 = std::max({p0.Y, p1.Y, p2.Y});

        const int32 ix0 = std::clamp(static_cast<int32>(std::floor((tx0 - gx_min) * inv_step_x)), 0, kGrid - 1);
        const int32 ix1 = std::clamp(static_cast<int32>(std::ceil((tx1 - gx_min) * inv_step_x)),  0, kGrid - 1);
        const int32 iy0 = std::clamp(static_cast<int32>(std::floor((ty0 - gy_min) * inv_step_y)), 0, kGrid - 1);
        const int32 iy1 = std::clamp(static_cast<int32>(std::ceil((ty1 - gy_min) * inv_step_y)),  0, kGrid - 1);

        for (int32 iy = iy0; iy <= iy1; ++iy) {
            const double ly = gy_min + static_cast<double>(iy) * step_y;
            for (int32 ix = ix0; ix <= ix1; ++ix) {
                const double lx = gx_min + static_cast<double>(ix) * step_x;
                const double w1 = ((lx - p0.X) * (p2.Y - p0.Y) - (p2.X - p0.X) * (ly - p0.Y)) * inv_denom;
                const double w2 = ((p1.X - p0.X) * (ly - p0.Y) - (lx - p0.X) * (p1.Y - p0.Y)) * inv_denom;
                const double w0 = 1.0 - w1 - w2;
                if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4) {
                    const double z = w0 * p0.Z + w1 * p1.Z + w2 * p2.Z;
                    const size_t cidx = static_cast<size_t>(iy * kGrid + ix);
                    has_hit[cidx] = 1u;
                    if (z > raw_top_z[cidx]) raw_top_z[cidx] = z;
                }
            }
        }
    }

    // Fallback vertex stamping if input primitives were very thin relative to lattice spacing
    int32 hit_count = 0;
    for (uint8_t h : has_hit) hit_count += static_cast<int32>(h);
    if (hit_count < 4) {
        for (int32 i = 0; i < Positions.Num(); ++i) {
            const int32 ix = std::clamp(static_cast<int32>(std::llround((Positions[i].X - gx_min) * inv_step_x)), 1, kGrid - 2);
            const int32 iy = std::clamp(static_cast<int32>(std::llround((Positions[i].Y - gy_min) * inv_step_y)), 1, kGrid - 2);
            const size_t cidx = static_cast<size_t>(iy * kGrid + ix);
            has_hit[cidx] = 1u;
            if (Positions[i].Z > raw_top_z[cidx]) raw_top_z[cidx] = Positions[i].Z;
        }
    }

    // Close isolated 1-cell interior pinholes between overlapping primitives
    {
        std::vector<uint8_t> filled = has_hit;
        std::vector<double> filled_z = raw_top_z;
        for (int32 iy = 1; iy < kGrid - 1; ++iy) {
            for (int32 ix = 1; ix < kGrid - 1; ++ix) {
                const size_t cidx = static_cast<size_t>(iy * kGrid + ix);
                if (has_hit[cidx]) continue;
                int32 nb = 0;
                double sum_z = 0.0;
                const size_t nbs[4] = {
                    static_cast<size_t>(iy * kGrid + (ix - 1)),
                    static_cast<size_t>(iy * kGrid + (ix + 1)),
                    static_cast<size_t>((iy - 1) * kGrid + ix),
                    static_cast<size_t>((iy + 1) * kGrid + ix)
                };
                for (size_t ni : nbs) {
                    if (has_hit[ni]) { ++nb; sum_z += raw_top_z[ni]; }
                }
                if (nb >= 3) {
                    filled[cidx] = 1u;
                    filled_z[cidx] = sum_z / static_cast<double>(nb);
                }
            }
        }
        has_hit = std::move(filled);
        raw_top_z = std::move(filled_z);
    }

    // Keep outer perimeter guaranteed outside so the coastal skirt always dips smoothly to seabed
    for (int32 i = 0; i < kGrid; ++i) {
        has_hit[static_cast<size_t>(i)] = 0u;
        has_hit[static_cast<size_t>((kGrid - 1) * kGrid + i)] = 0u;
        has_hit[static_cast<size_t>(i * kGrid)] = 0u;
        has_hit[static_cast<size_t>(i * kGrid + (kGrid - 1))] = 0u;
    }

    // If an axis-aligned box or oversized uniform disc filled >55% of the lattice, sculpt a natural organic multi-lobe coastline
    {
        int32 filled_now = 0;
        for (uint8_t h : has_hit) filled_now += static_cast<int32>(h);
        if (filled_now > static_cast<int32>(ncells * 55u / 100u)) {
            const double cx = 0.5 * (min_x + max_x);
            const double cy = 0.5 * (min_y + max_y);
            const double rx = std::max(100.0, 0.44 * (max_x - min_x));
            const double ry = std::max(100.0, 0.44 * (max_y - min_y));
            for (int32 iy = 0; iy < kGrid; ++iy) {
                const double ly = gy_min + static_cast<double>(iy) * step_y;
                for (int32 ix = 0; ix < kGrid; ++ix) {
                    const double lx = gx_min + static_cast<double>(ix) * step_x;
                    const double dx = (lx - cx) / rx;
                    const double dy = (ly - cy) / ry;
                    const double ang = std::atan2(dy, dx);
                    const double lobe = 0.90 + 0.08 * std::sin(ang * 3.0 + 0.4) + 0.05 * std::cos(ang * 5.0 - 0.8);
                    if (std::hypot(dx, dy) > lobe) {
                        has_hit[static_cast<size_t>(iy * kGrid + ix)] = 0u;
                    }
                }
            }
        }
    }

    // 2. Compute exact 2D signed distance field (in cm) from the union footprint boundary
    struct BoundaryPt { double x; double y; };
    std::vector<BoundaryPt> boundary_pts;
    boundary_pts.reserve(512u);
    for (int32 iy = 0; iy < kGrid; ++iy) {
        const double ly = gy_min + static_cast<double>(iy) * step_y;
        for (int32 ix = 0; ix < kGrid; ++ix) {
            const uint8_t cur = has_hit[static_cast<size_t>(iy * kGrid + ix)];
            bool is_edge = false;
            if (ix > 0         && has_hit[static_cast<size_t>(iy * kGrid + (ix - 1))] != cur) is_edge = true;
            if (ix < kGrid - 1 && has_hit[static_cast<size_t>(iy * kGrid + (ix + 1))] != cur) is_edge = true;
            if (iy > 0         && has_hit[static_cast<size_t>((iy - 1) * kGrid + ix)] != cur) is_edge = true;
            if (iy < kGrid - 1 && has_hit[static_cast<size_t>((iy + 1) * kGrid + ix)] != cur) is_edge = true;
            if (is_edge) {
                boundary_pts.push_back({gx_min + static_cast<double>(ix) * step_x, ly});
            }
        }
    }

    std::vector<double> sdf(ncells, kSkirtMarginCm);
    if (!boundary_pts.empty()) {
        for (int32 iy = 0; iy < kGrid; ++iy) {
            const double ly = gy_min + static_cast<double>(iy) * step_y;
            for (int32 ix = 0; ix < kGrid; ++ix) {
                const double lx = gx_min + static_cast<double>(ix) * step_x;
                double min_d2 = 1e30;
                for (const auto& bp : boundary_pts) {
                    const double dx = lx - bp.x;
                    const double dy = ly - bp.y;
                    const double d2 = dx * dx + dy * dy;
                    if (d2 < min_d2) min_d2 = d2;
                }
                const double d = std::sqrt(min_d2);
                const size_t cidx = static_cast<size_t>(iy * kGrid + ix);
                sdf[cidx] = has_hit[cidx] ? -d : d;
            }
        }
    }

    // 3. Determine stylized plateau elevation (~100 to +140 cm) and preserve interior terrace relief
    std::vector<double> hit_zs;
    hit_zs.reserve(ncells);
    for (size_t i = 0; i < ncells; ++i) {
        if (has_hit[i] && raw_top_z[i] > -1e20) hit_zs.push_back(raw_top_z[i]);
    }
    double ref_min_z = min_z;
    double ref_top_z = max_z;
    if (!hit_zs.empty()) {
        std::sort(hit_zs.begin(), hit_zs.end());
        ref_min_z = hit_zs.front();
        ref_top_z = hit_zs[static_cast<size_t>(hit_zs.size() * 85u / 100u)];
    }
    const double plateau_z = std::clamp(ref_top_z, 108.0, 138.0);
    const double rel_span = std::max(1.0, ref_top_z - ref_min_z);

    // 4. Sculpt stylized terraced island heightfield:
    //    Z = -60 cm seabed -> Z = 0 cm golden sandy beach -> mossy coastal cliff -> Z = plateau_z grassy plateau
    const double coast_scale = std::clamp(std::max(span_x, span_y) / 3200.0, 1.0, 2.6);
    std::vector<double> heights(ncells, kSeabedZ);
    for (int32 iy = 0; iy < kGrid; ++iy) {
        const double ly = gy_min + static_cast<double>(iy) * step_y;
        const double edge_v = std::min(static_cast<double>(iy), static_cast<double>(kGrid - 1 - iy)) / 4.0;
        for (int32 ix = 0; ix < kGrid; ++ix) {
            const double lx = gx_min + static_cast<double>(ix) * step_x;
            const double edge_u = std::min(static_cast<double>(ix), static_cast<double>(kGrid - 1 - ix)) / 4.0;
            const double border_fade = SmoothStepD(0.0, 1.0, std::min(edge_u, edge_v));

            const size_t cidx = static_cast<size_t>(iy * kGrid + ix);
            const double coast_wiggle = static_cast<double>(
                Perlin2D(static_cast<float>(lx * 0.0014 + 3.1), static_cast<float>(ly * 0.0014 - 1.7))) * (38.0 * coast_scale);
            const double d_eff = sdf[cidx] + coast_wiggle * border_fade;

            // Local plateau relief preserves overlapping higher cones as gentle stylized terraces
            double local_plateau = plateau_z;
            if (has_hit[cidx] && raw_top_z[cidx] > -1e20 && (ref_top_z - ref_min_z) > 12.0) {
                const double rel_h = std::clamp((raw_top_z[cidx] - ref_min_z) / rel_span, 0.0, 1.0);
                local_plateau = plateau_z * (0.86 + 0.14 * rel_h);
            }

            // Terraced coastal profile:
            //   d_eff <= -95*s cm: grassy plateau (~+108..+138 cm)
            //   -95*s .. +25*s cm: coastal cliff slope dropping to upper beach (+20 cm)
            //   +25*s .. +185*s cm: gentle sandy beach dipping across Z = 0 cm waterline down to Z = -60 cm seabed
            const double plateau_mask = 1.0 - SmoothStepD(-95.0 * coast_scale, 25.0 * coast_scale, d_eff);
            const double beach_mask   = 1.0 - SmoothStepD(25.0 * coast_scale, 185.0 * coast_scale, d_eff);
            const double beach_z = kSeabedZ + (20.0 - kSeabedZ) * beach_mask;
            double h = beach_z + (local_plateau - beach_z) * plateau_mask;

            // Gentle organic undulation across the plateau & upper beach
            const double undul =
                static_cast<double>(Perlin2D(static_cast<float>(lx * 0.0019 + 7.3), static_cast<float>(ly * 0.0019 + 2.9))) * 8.5 +
                static_cast<double>(Perlin2D(static_cast<float>(lx * 0.0055 - 4.1), static_cast<float>(ly * 0.0055 + 9.2))) * 2.8;
            h += undul * plateau_mask * border_fade;

            // Force outer rim cleanly to seabed Z = -60 cm
            heights[cidx] = kSeabedZ + (h - kSeabedZ) * border_fade;
        }
    }

    // 5. Two light interior Laplacian passes eliminate any raster stair-stepping while preserving cliff crispness
    std::vector<double> tmp_h = heights;
    for (int pass = 0; pass < 2; ++pass) {
        for (int32 iy = 1; iy < kGrid - 1; ++iy) {
            for (int32 ix = 1; ix < kGrid - 1; ++ix) {
                const size_t cidx = static_cast<size_t>(iy * kGrid + ix);
                const double avg = 0.25 * (
                    heights[static_cast<size_t>(iy * kGrid + (ix - 1))] +
                    heights[static_cast<size_t>(iy * kGrid + (ix + 1))] +
                    heights[static_cast<size_t>((iy - 1) * kGrid + ix)] +
                    heights[static_cast<size_t>((iy + 1) * kGrid + ix)]);
                tmp_h[cidx] = heights[cidx] + (avg - heights[cidx]) * 0.30;
            }
        }
        heights.swap(tmp_h);
    }

    // 6. Emit watertight indexed 48x48 lattice mesh (zero degenerate or self-intersecting faces)
    Positions.Empty();
    Triangles.Empty();
    Normals.Empty();
    UVs.Empty();
    Colors.Empty();

    Positions.Reserve(kGrid * kGrid);
    UVs.Reserve(kGrid * kGrid);
    Colors.Reserve(kGrid * kGrid);
    Triangles.Reserve((kGrid - 1) * (kGrid - 1) * 6);

    for (int32 iy = 0; iy < kGrid; ++iy) {
        const double ly = gy_min + static_cast<double>(iy) * step_y;
        const double v_uv = static_cast<double>(iy) / static_cast<double>(kGrid - 1);
        for (int32 ix = 0; ix < kGrid; ++ix) {
            const double lx = gx_min + static_cast<double>(ix) * step_x;
            const double u_uv = static_cast<double>(ix) / static_cast<double>(kGrid - 1);
            const double hz = heights[static_cast<size_t>(iy * kGrid + ix)];
            Positions.Add(FVector(lx, ly, hz));
            UVs.Add(FVector2D(u_uv, v_uv));
            Colors.Add(FColor::White);
        }
    }

    for (int32 iy = 0; iy < kGrid - 1; ++iy) {
        for (int32 ix = 0; ix < kGrid - 1; ++ix) {
            const int32 i00 = iy * kGrid + ix;
            const int32 i10 = i00 + 1;
            const int32 i01 = i00 + kGrid;
            const int32 i11 = i01 + 1;
            const double diag_a = std::fabs(Positions[i00].Z - Positions[i11].Z);
            const double diag_b = std::fabs(Positions[i10].Z - Positions[i01].Z);
            if (diag_a <= diag_b) {
                Triangles.Add(i00); Triangles.Add(i10); Triangles.Add(i11);
                Triangles.Add(i00); Triangles.Add(i11); Triangles.Add(i01);
            } else {
                Triangles.Add(i00); Triangles.Add(i10); Triangles.Add(i01);
                Triangles.Add(i10); Triangles.Add(i11); Triangles.Add(i01);
            }
        }
    }

    ComputeSmoothNormals();

    // 7. Apply rich elevation + slope vertex colors
    Colors.SetNum(Positions.Num());
    for (int32 i = 0; i < Positions.Num(); ++i) {
        const double nz = Normals.IsValidIndex(i) ? Normals[i].Z : 1.0;
        Colors[i] = ComputeStylizedIslandVertexColor(Positions[i].Z, nz, Positions[i].X, Positions[i].Y);
    }

    bIslandWelded = true;
    WeldedGridSize = kGrid;
    WeldedMinX = gx_min;
    WeldedMinY = gy_min;
    WeldedStepX = step_x;
    WeldedStepY = step_y;

    CommitToRenderMesh(true);
}

bool UVioDynamicMeshComponent::SampleSurfaceAtXY(double LocalX,
                                                 double LocalY,
                                                 double& OutLocalZ,
                                                 FVector& OutLocalNormal) const {
    if (Positions.Num() < 3 || Triangles.Num() < 3) return false;

    auto computeUpwardNormal = [](const FVector& a, const FVector& b, const FVector& c) -> FVector {
        FVector n = FVector::CrossProduct(b - a, c - a);
        const double len2 = n.SizeSquared();
        if (len2 <= 1e-12) return FVector::UpVector;
        n = n / std::sqrt(len2);
        if (n.Z < 0.0) n = -n;
        return n;
    };

    // Fast O(1) exact triangle interpolation on welded lattice island
    if (bIslandWelded && WeldedGridSize >= 2 &&
        WeldedStepX > 1e-6 && WeldedStepY > 1e-6 &&
        Positions.Num() == WeldedGridSize * WeldedGridSize) {
        const double fx = (LocalX - WeldedMinX) / WeldedStepX;
        const double fy = (LocalY - WeldedMinY) / WeldedStepY;
        if (fx >= -1e-4 && fx <= static_cast<double>(WeldedGridSize - 1) + 1e-4 &&
            fy >= -1e-4 && fy <= static_cast<double>(WeldedGridSize - 1) + 1e-4) {
            const int32 ix = std::clamp(static_cast<int32>(std::floor(fx)), 0, WeldedGridSize - 2);
            const int32 iy = std::clamp(static_cast<int32>(std::floor(fy)), 0, WeldedGridSize - 2);
            const double u = std::clamp(fx - static_cast<double>(ix), 0.0, 1.0);
            const double v = std::clamp(fy - static_cast<double>(iy), 0.0, 1.0);
            const int32 i00 = iy * WeldedGridSize + ix;
            const int32 i10 = i00 + 1;
            const int32 i01 = i00 + WeldedGridSize;
            const int32 i11 = i01 + 1;
            const double z00 = Positions[i00].Z;
            const double z10 = Positions[i10].Z;
            const double z01 = Positions[i01].Z;
            const double z11 = Positions[i11].Z;
            if (std::fabs(z00 - z11) <= std::fabs(z10 - z01)) {
                // Split along i00-i11: (i00, i10, i11) for u >= v, (i00, i11, i01) for u < v
                if (u >= v) {
                    OutLocalZ = z00 + u * (z10 - z00) + v * (z11 - z10);
                    OutLocalNormal = computeUpwardNormal(Positions[i00], Positions[i10], Positions[i11]);
                } else {
                    OutLocalZ = z00 + u * (z11 - z01) + v * (z01 - z00);
                    OutLocalNormal = computeUpwardNormal(Positions[i00], Positions[i11], Positions[i01]);
                }
            } else {
                // Split along i10-i01: (i00, i10, i01) for u + v <= 1, (i10, i11, i01) for u + v > 1
                if (u + v <= 1.0) {
                    OutLocalZ = z00 + u * (z10 - z00) + v * (z01 - z00);
                    OutLocalNormal = computeUpwardNormal(Positions[i00], Positions[i10], Positions[i01]);
                } else {
                    OutLocalZ = z11 + (1.0 - u) * (z01 - z11) + (1.0 - v) * (z10 - z11);
                    OutLocalNormal = computeUpwardNormal(Positions[i10], Positions[i11], Positions[i01]);
                }
            }
            return true;
        }
        return false;
    }

    // General triangle scan fallback for arbitrary dynamic meshes
    bool found = false;
    double best_z = -1e30;
    FVector best_n = FVector::UpVector;
    for (int32 t = 0; t + 2 < Triangles.Num(); t += 3) {
        const int32 i0 = Triangles[t], i1 = Triangles[t + 1], i2 = Triangles[t + 2];
        if (!Positions.IsValidIndex(i0) || !Positions.IsValidIndex(i1) || !Positions.IsValidIndex(i2)) continue;
        const FVector& p0 = Positions[i0];
        const FVector& p1 = Positions[i1];
        const FVector& p2 = Positions[i2];
        if (std::max({p0.Z, p1.Z, p2.Z}) < -15.0) continue;
        const double denom = (p1.X - p0.X) * (p2.Y - p0.Y) - (p2.X - p0.X) * (p1.Y - p0.Y);
        if (std::fabs(denom) < 1e-6) continue;
        const double inv_denom = 1.0 / denom;
        const double w1 = ((LocalX - p0.X) * (p2.Y - p0.Y) - (p2.X - p0.X) * (LocalY - p0.Y)) * inv_denom;
        const double w2 = ((p1.X - p0.X) * (LocalY - p0.Y) - (LocalX - p0.X) * (p1.Y - p0.Y)) * inv_denom;
        const double w0 = 1.0 - w1 - w2;
        if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4) {
            const double z = w0 * p0.Z + w1 * p1.Z + w2 * p2.Z;
            if (!found || z > best_z) {
                best_z = z;
                best_n = computeUpwardNormal(p0, p1, p2);
                found = true;
            }
        }
    }
    if (found) {
        OutLocalZ = best_z;
        OutLocalNormal = best_n;
    }
    return found;
}

bool UVioDynamicMeshComponent::SampleSurfaceHeightAtXY(double LocalX, double LocalY, double& OutLocalZ) const {
    FVector unused_normal = FVector::UpVector;
    return SampleSurfaceAtXY(LocalX, LocalY, OutLocalZ, unused_normal);
}

EVioIslandElevationBand UVioDynamicMeshComponent::ClassifyIslandElevationBand(double LocalZ, double NormalZ) {
    if (LocalZ < 0.0) return EVioIslandElevationBand::Water;
    if (LocalZ < 32.0) return EVioIslandElevationBand::Beach;
    if (LocalZ < 88.0 || NormalZ < 0.88) return EVioIslandElevationBand::CoastalSlope;
    if (LocalZ < 118.0) return EVioIslandElevationBand::MeadowPlateau;
    return EVioIslandElevationBand::HighlandRidge;
}

std::vector<FVioScatterPlacement> UVioDynamicMeshComponent::GenerateElevationBandScatter(
    const FVioIslandScatterConfig& Config) const {
    std::vector<FVioScatterPlacement> out;
    if (Positions.Num() < 3 || Triangles.Num() < 3) return out;

    double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
    if (bIslandWelded && WeldedGridSize >= 2 && WeldedStepX > 1e-6 && WeldedStepY > 1e-6) {
        min_x = WeldedMinX;
        max_x = WeldedMinX + static_cast<double>(WeldedGridSize - 1) * WeldedStepX;
        min_y = WeldedMinY;
        max_y = WeldedMinY + static_cast<double>(WeldedGridSize - 1) * WeldedStepY;
    } else {
        for (int32 i = 0; i < Positions.Num(); ++i) {
            min_x = std::min(min_x, Positions[i].X);
            max_x = std::max(max_x, Positions[i].X);
            min_y = std::min(min_y, Positions[i].Y);
            max_y = std::max(max_y, Positions[i].Y);
        }
    }
    const double span_x = max_x - min_x;
    const double span_y = max_y - min_y;
    if (span_x <= 1e-3 || span_y <= 1e-3) return out;

    // Cross-platform deterministic SplitMix64 PRNG (identical across macOS/Linux/Windows)
    uint64_t rng_state = (Config.seed != 0ULL) ? Config.seed : 0x9E3779B97F4A7C15ULL;
    auto nextU64 = [&]() -> uint64_t {
        rng_state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = rng_state;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    };
    auto nextUnit = [&]() -> double {
        return static_cast<double>(nextU64() >> 11u) * (1.0 / 9007199254740992.0);
    };

    auto spacingForKind = [&](EVioCropoutScatterKind kind) -> double {
        switch (kind) {
            case EVioCropoutScatterKind::BuildingPad: return std::max(20.0, Config.min_spacing_building_cm);
            case EVioCropoutScatterKind::Tree:        return std::max(20.0, Config.min_spacing_tree_cm);
            case EVioCropoutScatterKind::Stone:       return std::max(20.0, Config.min_spacing_stone_cm);
            case EVioCropoutScatterKind::Bush:        return std::max(20.0, Config.min_spacing_bush_cm);
        }
        return 140.0;
    };

    auto fitsBandAndSlope = [&](EVioCropoutScatterKind kind, double z, double nz, EVioIslandElevationBand band) -> bool {
        if (z < Config.water_margin_z_cm) return false;
        switch (kind) {
            case EVioCropoutScatterKind::BuildingPad:
                return z >= 88.0 && nz >= 0.94 &&
                       (band == EVioIslandElevationBand::MeadowPlateau || band == EVioIslandElevationBand::HighlandRidge);
            case EVioCropoutScatterKind::Tree:
                return z >= 86.0 && nz >= 0.86 &&
                       (band == EVioIslandElevationBand::MeadowPlateau || band == EVioIslandElevationBand::HighlandRidge);
            case EVioCropoutScatterKind::Stone:
                return z >= std::max(Config.water_margin_z_cm, 14.0) && nz >= 0.62 &&
                       (band == EVioIslandElevationBand::CoastalSlope ||
                        band == EVioIslandElevationBand::HighlandRidge ||
                        (band == EVioIslandElevationBand::Beach && z >= 14.0));
            case EVioCropoutScatterKind::Bush:
                return z >= std::max(Config.water_margin_z_cm, 20.0) && nz >= 0.80 &&
                       ((band == EVioIslandElevationBand::MeadowPlateau && z < 114.0) ||
                        band == EVioIslandElevationBand::CoastalSlope ||
                        band == EVioIslandElevationBand::Beach);
        }
        return false;
    };

    const double tc_clear_r2 = std::max(0.0, Config.town_center_clear_radius_cm) *
                               std::max(0.0, Config.town_center_clear_radius_cm);

    auto hasClearance = [&](double x, double y, EVioCropoutScatterKind kind) -> bool {
        const double tdx = x - Config.town_center_local_xy.X;
        const double tdy = y - Config.town_center_local_xy.Y;
        if (tdx * tdx + tdy * tdy < tc_clear_r2) return false;

        const double my_sp = spacingForKind(kind);
        for (const auto& existing : out) {
            const double ex_sp = spacingForKind(existing.kind);
            double req_sp = 0.0;
            if (existing.kind == EVioCropoutScatterKind::BuildingPad || kind == EVioCropoutScatterKind::BuildingPad) {
                req_sp = std::max(my_sp, ex_sp);
            } else if (existing.kind == kind) {
                req_sp = my_sp;
            } else {
                req_sp = 0.5 * (my_sp + ex_sp);
            }
            const double dx = x - existing.local_position.X;
            const double dy = y - existing.local_position.Y;
            if (dx * dx + dy * dy < req_sp * req_sp) return false;
        }
        return true;
    };

    struct ScatterPass {
        EVioCropoutScatterKind kind;
        int32 target_count;
        double scale_min;
        double scale_max;
    };
    const ScatterPass passes[4] = {
        {EVioCropoutScatterKind::BuildingPad, std::max(0, Config.target_building_pads), 1.00, 1.00},
        {EVioCropoutScatterKind::Tree,        std::max(0, Config.target_trees),         0.85, 1.25},
        {EVioCropoutScatterKind::Stone,       std::max(0, Config.target_stones),        0.75, 1.35},
        {EVioCropoutScatterKind::Bush,        std::max(0, Config.target_bushes),        0.75, 1.20}
    };

    const size_t total_reserve = static_cast<size_t>(
        std::max(0, Config.target_building_pads) +
        std::max(0, Config.target_trees) +
        std::max(0, Config.target_stones) +
        std::max(0, Config.target_bushes));
    out.reserve(total_reserve);

    // Deterministic stratified grid + SplitMix64 dart throwing for uniform island coverage
    constexpr int32 kStratGrid = 16;
    for (const auto& pass : passes) {
        if (pass.target_count <= 0) continue;
        int32 placed = 0;
        const int32 max_attempts = std::max(pass.target_count * 120, 640);
        for (int32 attempt = 0; attempt < max_attempts && placed < pass.target_count; ++attempt) {
            double cx = 0.0, cy = 0.0;
            if (attempt < kStratGrid * kStratGrid) {
                const int32 cell_idx = static_cast<int32>((static_cast<uint64_t>(attempt) * 73ULL +
                                                           static_cast<uint64_t>(pass.kind) * 31ULL) %
                                                          static_cast<uint64_t>(kStratGrid * kStratGrid));
                const int32 gx = cell_idx % kStratGrid;
                const int32 gy = cell_idx / kStratGrid;
                cx = min_x + (static_cast<double>(gx) + nextUnit()) * (span_x / static_cast<double>(kStratGrid));
                cy = min_y + (static_cast<double>(gy) + nextUnit()) * (span_y / static_cast<double>(kStratGrid));
            } else {
                cx = min_x + nextUnit() * span_x;
                cy = min_y + nextUnit() * span_y;
            }

            double cz = 0.0;
            FVector cn = FVector::UpVector;
            if (!SampleSurfaceAtXY(cx, cy, cz, cn)) continue;
            const EVioIslandElevationBand band = ClassifyIslandElevationBand(cz, cn.Z);
            if (!fitsBandAndSlope(pass.kind, cz, cn.Z, band)) continue;
            if (!hasClearance(cx, cy, pass.kind)) continue;

            FVioScatterPlacement p;
            p.placement_id = ooovio::Uuid7::New();
            p.kind = pass.kind;
            p.band = band;
            p.local_position = FVector(cx, cy, cz);
            p.local_normal = cn;
            p.yaw_degrees = nextUnit() * 360.0;
            p.uniform_scale = pass.scale_min + nextUnit() * (pass.scale_max - pass.scale_min);
            out.push_back(p);
            ++placed;
        }
    }

    return out;
}

std::string UVioDynamicMeshComponent::ComputeScatterLayoutHashHex(
    const std::vector<FVioScatterPlacement>& Placements) {
    FBlake3 hasher;
    static const char kDomain[] = "ooovio-island-scatter-v1";
    hasher.Update(kDomain, sizeof(kDomain) - 1);

    auto writeLE32 = [&](uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8u) & 0xFFu),
            static_cast<uint8_t>((v >> 16u) & 0xFFu),
            static_cast<uint8_t>((v >> 24u) & 0xFFu)
        };
        hasher.Update(b, 4);
    };
    auto writeLE64 = [&](uint64_t v) {
        uint8_t b[8]{};
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
        hasher.Update(b, 8);
    };

    writeLE32(static_cast<uint32_t>(Placements.size()));
    for (const auto& p : Placements) {
        const uint8_t kind_band[2] = {static_cast<uint8_t>(p.kind), static_cast<uint8_t>(p.band)};
        hasher.Update(kind_band, 2);
        writeLE64(static_cast<uint64_t>(static_cast<int64_t>(std::llround(p.local_position.X * 10.0))));
        writeLE64(static_cast<uint64_t>(static_cast<int64_t>(std::llround(p.local_position.Y * 10.0))));
        writeLE64(static_cast<uint64_t>(static_cast<int64_t>(std::llround(p.local_position.Z * 10.0))));
        writeLE32(static_cast<uint32_t>(static_cast<int32_t>(std::llround(p.yaw_degrees * 10.0))));
        writeLE32(static_cast<uint32_t>(static_cast<int32_t>(std::llround(p.uniform_scale * 1000.0))));
    }
    return hasher.Finalize().ToHexStd();
}

void UVioDynamicMeshComponent::ApplySolidifyAndElevationColor() {
    if (Positions.IsEmpty() || Triangles.Num() < 3) return;
    if ((!bIslandWelded || WeldedGridSize == 0) && HasIslandScaleXY(Positions)) {
        WeldAndRemeshIsland();
        return;
    }
    ComputeSmoothNormals();
    Colors.SetNum(Positions.Num());
    for (int32 i = 0; i < Positions.Num(); ++i) {
        const double nz = Normals.IsValidIndex(i) ? Normals[i].Z : 1.0;
        Colors[i] = ComputeStylizedIslandVertexColor(Positions[i].Z, nz, Positions[i].X, Positions[i].Y);
    }
    if (bAutoCommitOnEdit) CommitToRenderMesh(true);
}

void UVioDynamicMeshComponent::ApplyIterativeSmoothing(int32 Iterations, float Alpha) {
    const int32 nverts = Positions.Num();
    if (nverts < 3 || Triangles.Num() < 3) return;
    const int32 iters = std::clamp(Iterations, 1, 16);
    const double a = std::clamp(static_cast<double>(Alpha), 0.01, 0.95);

    // Group coincident vertices (e.g., cone/cylinder 0/2pi UV seam) via spatial hash so smoothing stays watertight
    struct PosKey {
        int64_t x, y, z;
        bool operator==(const PosKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct PosKeyHash {
        size_t operator()(const PosKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL ^
                         static_cast<uint64_t>(k.y) * 19349663ULL ^
                         static_cast<uint64_t>(k.z) * 83492791ULL;
            return static_cast<size_t>(h ^ (h >> 33u));
        }
    };
    std::unordered_map<PosKey, int32, PosKeyHash> weld_map;
    weld_map.reserve(static_cast<size_t>(nverts));
    std::vector<int32> canon(static_cast<size_t>(nverts), 0);
    int32 num_unique = 0;
    for (int32 v = 0; v < nverts; ++v) {
        PosKey k{
            static_cast<int64_t>(std::llround(Positions[v].X * 4.0)),
            static_cast<int64_t>(std::llround(Positions[v].Y * 4.0)),
            static_cast<int64_t>(std::llround(Positions[v].Z * 4.0))
        };
        auto [it, inserted] = weld_map.emplace(k, num_unique);
        if (inserted) ++num_unique;
        canon[static_cast<size_t>(v)] = it->second;
    }

    std::vector<FVector> u_pos(static_cast<size_t>(num_unique), FVector::ZeroVector);
    for (int32 v = 0; v < nverts; ++v) u_pos[static_cast<size_t>(canon[static_cast<size_t>(v)])] = Positions[v];

    std::vector<FVector> accum(static_cast<size_t>(num_unique), FVector::ZeroVector);
    std::vector<int32> counts(static_cast<size_t>(num_unique), 0);
    for (int32 it = 0; it < iters; ++it) {
        std::fill(accum.begin(), accum.end(), FVector::ZeroVector);
        std::fill(counts.begin(), counts.end(), 0);
        for (int32 t = 0; t + 2 < Triangles.Num(); t += 3) {
            const int32 i0 = Triangles[t], i1 = Triangles[t + 1], i2 = Triangles[t + 2];
            if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= nverts || i1 >= nverts || i2 >= nverts) continue;
            const int32 c0 = canon[static_cast<size_t>(i0)];
            const int32 c1 = canon[static_cast<size_t>(i1)];
            const int32 c2 = canon[static_cast<size_t>(i2)];
            accum[static_cast<size_t>(c0)] += u_pos[static_cast<size_t>(c1)] + u_pos[static_cast<size_t>(c2)]; counts[static_cast<size_t>(c0)] += 2;
            accum[static_cast<size_t>(c1)] += u_pos[static_cast<size_t>(c0)] + u_pos[static_cast<size_t>(c2)]; counts[static_cast<size_t>(c1)] += 2;
            accum[static_cast<size_t>(c2)] += u_pos[static_cast<size_t>(c0)] + u_pos[static_cast<size_t>(c1)]; counts[static_cast<size_t>(c2)] += 2;
        }
        for (int32 c = 0; c < num_unique; ++c) {
            if (counts[static_cast<size_t>(c)] > 0) {
                FVector avg = accum[static_cast<size_t>(c)] / static_cast<double>(counts[static_cast<size_t>(c)]);
                u_pos[static_cast<size_t>(c)] = FMath::Lerp(u_pos[static_cast<size_t>(c)], avg, a);
            }
        }
    }
    for (int32 v = 0; v < nverts; ++v) {
        Positions[v] = u_pos[static_cast<size_t>(canon[static_cast<size_t>(v)])];
    }
    if (!bIslandWelded && PrimitiveAppendCount >= 2 && HasIslandScaleXY(Positions)) {
        WeldAndRemeshIsland();
        return;
    }
    ComputeSmoothNormals();
    if (bAutoCommitOnEdit) CommitToRenderMesh(true);
}

void UVioDynamicMeshComponent::ApplyPerlinNoise2D(float Frequency, float Amplitude, float SeedOffset) {
    const float freq = std::max(1e-5f, Frequency);
    for (int32 i = 0; i < Positions.Num(); ++i) {
        const float nx = static_cast<float>(Positions[i].X) * freq + SeedOffset;
        const float ny = static_cast<float>(Positions[i].Y) * freq - SeedOffset * 0.73f;
        const float nval = Perlin2D(nx, ny);
        Positions[i].Z += static_cast<double>(nval * Amplitude);
    }
    ComputeSmoothNormals();
    if (bAutoCommitOnEdit) CommitToRenderMesh(true);
}

void UVioDynamicMeshComponent::ComputeSmoothNormals() {
    Normals.Empty();
    Normals.Reserve(Positions.Num());
    for (int32 i = 0; i < Positions.Num(); ++i) {
        Normals.Add(FVector::ZeroVector);
    }
    for (int32 t = 0; t + 2 < Triangles.Num(); t += 3) {
        int32 i0 = Triangles[t], i1 = Triangles[t + 1], i2 = Triangles[t + 2];
        if (!Positions.IsValidIndex(i0) || !Positions.IsValidIndex(i1) || !Positions.IsValidIndex(i2)) continue;
        const FVector e1 = Positions[i1] - Positions[i0];
        const FVector e2 = Positions[i2] - Positions[i0];
        const FVector fn = FVector::CrossProduct(e1, e2);
        Normals[i0] = Normals[i0] + fn;
        Normals[i1] = Normals[i1] + fn;
        Normals[i2] = Normals[i2] + fn;
    }
    for (int32 i = 0; i < Normals.Num(); ++i) {
        Normals[i] = Normals[i].SizeSquared() > 1e-12 ? Normals[i].GetSafeNormal() : FVector::UpVector;
    }
}

void UVioDynamicMeshComponent::ComputeSplitNormals() {
    TArray<FVector> new_pos;
    TArray<FVector> new_nrm;
    TArray<FVector2D> new_uv;
    TArray<FColor> new_col;
    TArray<int32> new_tri;
    new_pos.Reserve(Triangles.Num());
    new_nrm.Reserve(Triangles.Num());
    new_uv.Reserve(Triangles.Num());
    new_col.Reserve(Triangles.Num());
    new_tri.Reserve(Triangles.Num());

    for (int32 t = 0; t + 2 < Triangles.Num(); t += 3) {
        int32 i0 = Triangles[t], i1 = Triangles[t + 1], i2 = Triangles[t + 2];
        if (!Positions.IsValidIndex(i0) || !Positions.IsValidIndex(i1) || !Positions.IsValidIndex(i2)) continue;
        const FVector e1 = Positions[i1] - Positions[i0];
        const FVector e2 = Positions[i2] - Positions[i0];
        FVector fn = FVector::CrossProduct(e1, e2);
        fn = fn.SizeSquared() > 1e-12 ? fn.GetSafeNormal() : FVector::UpVector;
        const int32 base = new_pos.Num();
        const int32 idx[3] = {i0, i1, i2};
        for (int k = 0; k < 3; ++k) {
            new_pos.Add(Positions[idx[k]]);
            new_nrm.Add(fn);
            new_uv.Add(UVs.IsValidIndex(idx[k]) ? UVs[idx[k]] : FVector2D::ZeroVector);
            new_col.Add(Colors.IsValidIndex(idx[k]) ? Colors[idx[k]] : FColor::White);
            new_tri.Add(base + k);
        }
    }

    Positions = std::move(new_pos);
    Normals = std::move(new_nrm);
    UVs = std::move(new_uv);
    Colors = std::move(new_col);
    Triangles = std::move(new_tri);
}

bool UVioDynamicMeshComponent::CommitToRenderMesh(bool bCreateCollision) {
    if (Positions.IsEmpty() || Triangles.Num() < 3) return false;
    if (Normals.Num() != Positions.Num()) ComputeSmoothNormals();
    TArray<FProcMeshTangent> tangents;
    CreateMeshSection(0, Positions, Triangles, Normals, UVs, Colors, tangents, bCreateCollision);
    return true;
}
