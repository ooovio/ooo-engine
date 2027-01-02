#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooo/renderer.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_sim_ext.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"

#include <cmath>
#include <limits>
#include <vector>

namespace {

struct ScopedCvarInt151 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt151(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt151() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

constexpr double kBoundsTolCm = 1e-4;

bool IsFiniteVec3f151(const FVector3f& v) {
    return std::isfinite(v.X) && std::isfinite(v.Y) && std::isfinite(v.Z);
}

bool IsFiniteBounds151(const FBoxSphereBounds& b) {
    return std::isfinite(b.Origin.X) && std::isfinite(b.Origin.Y) && std::isfinite(b.Origin.Z) &&
           std::isfinite(b.BoxExtent.X) && std::isfinite(b.BoxExtent.Y) && std::isfinite(b.BoxExtent.Z) &&
           std::isfinite(b.SphereRadius) &&
           b.BoxExtent.X >= 0.0 && b.BoxExtent.Y >= 0.0 && b.BoxExtent.Z >= 0.0 && b.SphereRadius >= 0.0;
}

double MaxOutsideBounds151(const std::vector<FVector3f>& verts, const FBoxSphereBounds& bounds, int* out_outside_count = nullptr) {
    const FVector bmin = bounds.Origin - bounds.BoxExtent;
    const FVector bmax = bounds.Origin + bounds.BoxExtent;
    double max_excess = 0.0;
    int outside_count = 0;
    for (const FVector3f& v : verts) {
        const double ex_lo = bmin.X - static_cast<double>(v.X);
        const double ex_hi = static_cast<double>(v.X) - bmax.X;
        const double ey_lo = bmin.Y - static_cast<double>(v.Y);
        const double ey_hi = static_cast<double>(v.Y) - bmax.Y;
        const double ez_lo = bmin.Z - static_cast<double>(v.Z);
        const double ez_hi = static_cast<double>(v.Z) - bmax.Z;
        const double excess = std::max({0.0, ex_lo, ex_hi, ey_lo, ey_hi, ez_lo, ez_hi});
        if (excess > kBoundsTolCm) {
            ++outside_count;
        }
        max_excess = std::max(max_excess, excess);
    }
    if (out_outside_count) {
        *out_outside_count = outside_count;
    }
    return max_excess;
}

double Dist3f151(const FVector3f& a, const FVector3f& b) {
    const double dx = static_cast<double>(a.X) - static_cast<double>(b.X);
    const double dy = static_cast<double>(a.Y) - static_cast<double>(b.Y);
    const double dz = static_cast<double>(a.Z) - static_cast<double>(b.Z);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

FVector3f Mid3f151(const FVector3f& a, const FVector3f& b) {
    return FVector3f(0.5f * (a.X + b.X), 0.5f * (a.Y + b.Y), 0.5f * (a.Z + b.Z));
}

UVioGroomAsset* MakeStraightVerticalStrandAsset151(float root_radius = 0.25f, float tip_radius = 0.075f) {
    auto* asset = NewObject<UVioGroomAsset>(nullptr, TEXT("Issue151VerticalAsset"));
    FVioHairStrand st;
    st.points = {
        FVector3f(0.0f, 0.0f, 0.0f),
        FVector3f(0.0f, 0.0f, 5.0f),
        FVector3f(0.0f, 0.0f, 10.0f),
    };
    st.prev_points = st.points;
    st.root_radius = root_radius;
    st.tip_radius = tip_radius;
    asset->Strands.push_back(std::move(st));
    return asset;
}

} // namespace

OOO_TEST(Issue151_AssetComputeBoundsIncludesCrossSection) {
    {
        auto* asset = MakeStraightVerticalStrandAsset151(0.25f, 0.075f);
        const FBox b = asset->ComputeBounds();
        CHECK(b.IsValid != 0);
        CHECK_NEAR(b.Min.X, -0.25, 1e-5);
        CHECK_NEAR(b.Min.Y, -0.25, 1e-5);
        CHECK_NEAR(b.Min.Z, -0.25, 1e-5);
        CHECK_NEAR(b.Max.X, 0.25, 1e-5);
        CHECK_NEAR(b.Max.Y, 0.25, 1e-5);
        CHECK_NEAR(b.Max.Z, 10.075, 1e-5);
        const FVector ext = b.GetExtent();
        CHECK_NEAR(ext.X, 0.25, 1e-5);
        CHECK_NEAR(ext.Y, 0.25, 1e-5);
        CHECK_NEAR(ext.Z, 5.1625, 1e-5);
    }

    // Reverse taper (tip wider than root)
    {
        auto* asset = MakeStraightVerticalStrandAsset151(0.05f, 0.60f);
        const FBox b = asset->ComputeBounds();
        CHECK(b.IsValid != 0);
        CHECK_NEAR(b.Min.X, -0.60, 1e-5);
        CHECK_NEAR(b.Min.Y, -0.60, 1e-5);
        CHECK_NEAR(b.Min.Z, -0.05, 1e-5);
        CHECK_NEAR(b.Max.X, 0.60, 1e-5);
        CHECK_NEAR(b.Max.Y, 0.60, 1e-5);
        CHECK_NEAR(b.Max.Z, 10.60, 1e-5);
        CHECK_NEAR(b.GetExtent().X, 0.60, 1e-5);
        CHECK_NEAR(b.GetExtent().Y, 0.60, 1e-5);
    }

    // 1-point strand uses max(0, root_radius, tip_radius)
    {
        UVioGroomAsset asset;
        FVioHairStrand st;
        st.points = {FVector3f(1.0f, 2.0f, 3.0f)};
        st.root_radius = 0.2f;
        st.tip_radius = 0.5f;
        asset.Strands.push_back(st);
        const FBox b = asset.ComputeBounds();
        CHECK(b.IsValid != 0);
        CHECK_NEAR(b.Min.X, 0.5, 1e-5);
        CHECK_NEAR(b.Min.Y, 1.5, 1e-5);
        CHECK_NEAR(b.Min.Z, 2.5, 1e-5);
        CHECK_NEAR(b.Max.X, 1.5, 1e-5);
        CHECK_NEAR(b.Max.Y, 2.5, 1e-5);
        CHECK_NEAR(b.Max.Z, 3.5, 1e-5);
    }

    // Empty asset produces invalid box
    {
        UVioGroomAsset empty_asset;
        CHECK_EQ(empty_asset.ComputeBounds().IsValid, 0u);
    }
}

OOO_TEST(Issue151_ExactRepro_UniformScaleLocalAndWorldSpace) {
    auto* asset = MakeStraightVerticalStrandAsset151(0.25f, 0.075f);
    auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151UniformComp"));
    CHECK(comp->RadiusSpace == EVioGroomRadiusSpace::LocalSpace);
    comp->SetGroomAsset(asset);

    const double scales[] = {0.25, 1.0, 2.0, 4.0};
    const FVector cameras[] = {FVector(1000.0, 0.0, 5.0), FVector(0.0, 1000.0, 5.0)};

    std::vector<FVector3f> pos, tan;
    std::vector<FVector2f> uv;
    std::vector<FColor> col;
    std::vector<uint32> idx;

    // 1. LocalSpace (default): diameter and length both scale proportionally; aspect ratio preserved
    comp->SetRadiusSpace(EVioGroomRadiusSpace::LocalSpace);
    for (double s : scales) {
        comp->SetWorldScale3D(FVector(s, s, s));
        CHECK(comp->bBoundsValid);
        CHECK(IsFiniteBounds151(comp->Bounds));
        CHECK_NEAR(comp->Bounds.BoxExtent.X, 0.25 * s, 1e-4);
        CHECK_NEAR(comp->Bounds.BoxExtent.Y, 0.25 * s, 1e-4);

        const FBoxSphereBounds cons = comp->GetConservativeBoundsNoGpuSync();
        CHECK(IsFiniteBounds151(cons));

        for (const FVector& cam : cameras) {
            comp->BuildStrandRibbonGeometry(cam, pos, tan, uv, col, idx);
            CHECK_EQ(pos.size(), 6u);
            CHECK_EQ(idx.size(), 12u);

            const double length = Dist3f151(Mid3f151(pos[0], pos[1]), Mid3f151(pos[4], pos[5]));
            const double root_diam = Dist3f151(pos[0], pos[1]);
            const double tip_diam = Dist3f151(pos[4], pos[5]);

            CHECK_NEAR(length, 10.0 * s, 1e-4);
            CHECK_NEAR(root_diam, 0.50 * s, 1e-4);
            CHECK_NEAR(tip_diam, 0.15 * s, 1e-4);
            CHECK_NEAR(root_diam / length, 0.05, 1e-4);
            CHECK_NEAR(tip_diam / length, 0.015, 1e-4);

            int outside_exact = -1;
            const double max_ex_exact = MaxOutsideBounds151(pos, comp->Bounds, &outside_exact);
            CHECK_EQ(outside_exact, 0);
            CHECK(max_ex_exact <= kBoundsTolCm);

            int outside_cons = -1;
            const double max_ex_cons = MaxOutsideBounds151(pos, cons, &outside_cons);
            CHECK_EQ(outside_cons, 0);
            CHECK(max_ex_cons <= kBoundsTolCm);
        }
    }

    // 2. WorldSpace: strand length scales while ribbon diameters remain constant in world cm
    comp->SetRadiusSpace(EVioGroomRadiusSpace::WorldSpace);
    for (double s : scales) {
        comp->SetWorldScale3D(FVector(s, s, s));
        CHECK(comp->bBoundsValid);
        CHECK(IsFiniteBounds151(comp->Bounds));
        CHECK_NEAR(comp->Bounds.BoxExtent.X, 0.25, 1e-4);
        CHECK_NEAR(comp->Bounds.BoxExtent.Y, 0.25, 1e-4);

        const FBoxSphereBounds cons = comp->GetConservativeBoundsNoGpuSync();
        CHECK(IsFiniteBounds151(cons));

        for (const FVector& cam : cameras) {
            comp->BuildStrandRibbonGeometry(cam, pos, tan, uv, col, idx);
            CHECK_EQ(pos.size(), 6u);
            CHECK_EQ(idx.size(), 12u);

            const double length = Dist3f151(Mid3f151(pos[0], pos[1]), Mid3f151(pos[4], pos[5]));
            const double root_diam = Dist3f151(pos[0], pos[1]);
            const double tip_diam = Dist3f151(pos[4], pos[5]);

            CHECK_NEAR(length, 10.0 * s, 1e-4);
            CHECK_NEAR(root_diam, 0.50, 1e-4);
            CHECK_NEAR(tip_diam, 0.15, 1e-4);

            int outside_exact = -1;
            CHECK(MaxOutsideBounds151(pos, comp->Bounds, &outside_exact) <= kBoundsTolCm);
            CHECK_EQ(outside_exact, 0);

            int outside_cons = -1;
            CHECK(MaxOutsideBounds151(pos, cons, &outside_cons) <= kBoundsTolCm);
            CHECK_EQ(outside_cons, 0);
        }
    }
}

OOO_TEST(Issue151_NonUniformMirroredRotatedTransformsAndObliqueCameras) {
    auto* straight_asset = MakeStraightVerticalStrandAsset151(0.35f, 0.12f);
    auto* proc_asset = NewObject<UVioGroomAsset>(nullptr, TEXT("Issue151ProcAsset"));
    proc_asset->GenerateProceduralGroom(16, 6, 30.0f, 10.0f);

    const FVector test_scales[] = {
        FVector(0.5, 2.5, 4.0),
        FVector(3.0, 0.25, 1.5),
        FVector(0.15, 4.5, 0.3),
        FVector(-1.0, 1.0, 1.0),
        FVector(-2.0, -3.0, 1.5),
        FVector(1.0, -2.0, -0.5),
        FVector(-2.0, -2.0, -2.0),
    };
    const FRotator test_rotations[] = {
        FRotator(0.0, 0.0, 0.0),
        FRotator(25.0, 40.0, -30.0),
        FRotator(-65.0, 135.0, 72.0),
        FRotator(90.0, 0.0, 45.0),
    };
    const FVector test_cameras[] = {
        FVector(1000.0, 0.0, 5.0),
        FVector(0.0, 1000.0, 5.0),
        FVector(0.0, 0.0, 1000.0),      // top-down collinear with vertical strand
        FVector(0.0, 0.0, -1000.0),     // bottom-up collinear
        FVector(600.0, 600.0, 600.0),   // 3D diagonal
        FVector(125.5, -79.5, 500.0),   // near-tangent oblique from shifted origin
        FVector(135.0, -95.0, 52.0),    // close oblique camera
    };
    const EVioGroomRadiusSpace modes[] = {
        EVioGroomRadiusSpace::LocalSpace,
        EVioGroomRadiusSpace::WorldSpace,
    };

    std::vector<FVector3f> pos, tan;
    std::vector<FVector2f> uv;
    std::vector<FColor> col;
    std::vector<uint32> idx;

    UVioGroomAsset* assets[] = {straight_asset, proc_asset};
    for (UVioGroomAsset* asset : assets) {
        auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151MatrixComp"));
        comp->SetGroomAsset(asset);

        for (EVioGroomRadiusSpace mode : modes) {
            comp->RadiusSpace = mode;
            for (const FVector& sc : test_scales) {
                for (const FRotator& rot : test_rotations) {
                    comp->SetWorldTransform(FTransform(rot, FVector(125.0, -80.0, 45.0), sc));
                    CHECK(comp->bBoundsValid);
                    CHECK(IsFiniteBounds151(comp->Bounds));
                    const FBoxSphereBounds cons = comp->GetConservativeBoundsNoGpuSync();
                    CHECK(IsFiniteBounds151(cons));

                    for (const FVector& cam : test_cameras) {
                        comp->BuildStrandRibbonGeometry(cam, pos, tan, uv, col, idx);
                        CHECK(!pos.empty());
                        CHECK_EQ(pos.size() % 2u, 0u);
                        CHECK_EQ(pos.size(), tan.size());

                        for (size_t i = 0; i < pos.size(); ++i) {
                            CHECK(IsFiniteVec3f151(pos[i]));
                            CHECK(IsFiniteVec3f151(tan[i]));
                        }

                        // Every ribbon pair has strictly positive finite separation
                        for (size_t i = 0; i < pos.size(); i += 2) {
                            const double sep = Dist3f151(pos[i], pos[i + 1]);
                            CHECK(std::isfinite(sep) && sep > 1e-5);
                        }

                        // Verify consistent camera-facing winding on straight-strand segments when view isn't collinear
                        if (asset == straight_asset && pos.size() == 6u) {
                            for (size_t seg = 0; seg < 2; ++seg) {
                                const FVector v0(pos[seg * 2].X, pos[seg * 2].Y, pos[seg * 2].Z);
                                const FVector v1(pos[seg * 2 + 1].X, pos[seg * 2 + 1].Y, pos[seg * 2 + 1].Z);
                                const FVector v2(pos[(seg + 1) * 2].X, pos[(seg + 1) * 2].Y, pos[(seg + 1) * 2].Z);
                                const FVector seg_tan = (v2 - v0).GetSafeNormal();
                                const FVector to_cam = (cam - 0.5 * (v0 + v1)).GetSafeNormal();
                                if (FVector::CrossProduct(seg_tan, to_cam).Size() > 1e-2) {
                                    const FVector tri_n = FVector::CrossProduct(v1 - v0, v2 - v0);
                                    CHECK(FVector::DotProduct(tri_n, to_cam) > 0.0);
                                }
                            }
                        }

                        int out_exact = -1;
                        CHECK(MaxOutsideBounds151(pos, comp->Bounds, &out_exact) <= kBoundsTolCm);
                        CHECK_EQ(out_exact, 0);

                        int out_cons = -1;
                        CHECK(MaxOutsideBounds151(pos, cons, &out_cons) <= kBoundsTolCm);
                        CHECK_EQ(out_cons, 0);
                    }
                }
            }
        }
    }

    // Mirrored uniform-magnitude scales preserve exact positive diameter (no inversion)
    {
        auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151MirrorDiamComp"));
        comp->SetGroomAsset(MakeStraightVerticalStrandAsset151(0.25f, 0.075f));
        comp->SetWorldScale3D(FVector(-2.0, 2.0, -2.0));
        comp->BuildStrandRibbonGeometry(FVector(1000.0, 0.0, -10.0), pos, tan, uv, col, idx);
        CHECK_EQ(pos.size(), 6u);
        CHECK_NEAR(Dist3f151(pos[0], pos[1]), 1.00, 1e-4);
        CHECK_NEAR(Dist3f151(pos[4], pos[5]), 0.30, 1e-4);
    }
}

OOO_TEST(Issue151_DegenerateZeroAndNegativeScalesAndRadii) {
    std::vector<FVector3f> pos, tan;
    std::vector<FVector2f> uv;
    std::vector<FColor> col;
    std::vector<uint32> idx;

    // 1. Degenerate / zero / rank-deficient / near-zero scales
    {
        auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151DegenerateScaleComp"));
        comp->SetGroomAsset(MakeStraightVerticalStrandAsset151(0.30f, 0.10f));

        const FVector degen_scales[] = {
            FVector(0.0, 0.0, 0.0),
            FVector(0.0, 2.0, 2.0),
            FVector(2.0, 0.0, 2.0),
            FVector(2.0, 2.0, 0.0),
            FVector(0.0, 0.0, 3.0),
            FVector(1e-10, 1e-10, 1e-10),
            FVector(1e-4, 1e3, 1.0),
            FVector(1e3, -1e-4, -0.5),
            FVector(std::numeric_limits<double>::quiet_NaN(), 2.0, std::numeric_limits<double>::infinity()),
        };
        const FVector cams[] = {
            FVector(1000.0, 0.0, 5.0),
            FVector(0.0, 1000.0, 5.0),
            FVector(500.0, 500.0, 500.0),
            FVector(10.0, 20.0, 30.0), // exact component location
        };
        const EVioGroomRadiusSpace modes[] = {
            EVioGroomRadiusSpace::LocalSpace,
            EVioGroomRadiusSpace::WorldSpace,
        };

        for (EVioGroomRadiusSpace mode : modes) {
            comp->RadiusSpace = mode;
            for (const FVector& sc : degen_scales) {
                comp->SetWorldTransform(FTransform(FRotator(25.0, 40.0, -30.0), FVector(10.0, 20.0, 30.0), sc));
                CHECK(comp->bBoundsValid);
                CHECK(IsFiniteBounds151(comp->Bounds));
                const FBoxSphereBounds cons = comp->GetConservativeBoundsNoGpuSync();
                CHECK(IsFiniteBounds151(cons));

                for (const FVector& cam : cams) {
                    comp->BuildStrandRibbonGeometry(cam, pos, tan, uv, col, idx);
                    CHECK_EQ(pos.size(), 6u);
                    for (size_t i = 0; i < pos.size(); ++i) {
                        CHECK(IsFiniteVec3f151(pos[i]));
                        CHECK(IsFiniteVec3f151(tan[i]));
                    }
                    if (mode == EVioGroomRadiusSpace::LocalSpace && sc.X == 0.0 && sc.Y == 0.0 && sc.Z == 0.0) {
                        CHECK_NEAR(Dist3f151(pos[0], pos[1]), 0.0, 1e-6);
                    }
                    if (mode == EVioGroomRadiusSpace::WorldSpace && sc.X == 0.0 && sc.Y == 0.0 && sc.Z == 0.0) {
                        CHECK_NEAR(Dist3f151(pos[0], pos[1]), 0.60, 1e-4);
                    }
                    int out_exact = -1;
                    CHECK(MaxOutsideBounds151(pos, comp->Bounds, &out_exact) <= kBoundsTolCm);
                    CHECK_EQ(out_exact, 0);
                    int out_cons = -1;
                    CHECK(MaxOutsideBounds151(pos, cons, &out_cons) <= kBoundsTolCm);
                    CHECK_EQ(out_cons, 0);
                }
            }
        }
    }

    // 2. Negative, zero, mixed-sign, and NaN strand radii
    {
        struct RadiusCase {
            float root_r;
            float tip_r;
            double expected_root_diam;
            double expected_mid_diam;
            double expected_tip_diam;
        };
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const RadiusCase cases[] = {
            {-0.5f, -0.2f, 0.0, 0.0, 0.0},
            {1.0f, -1.0f, 2.0, 0.0, 0.0},
            {0.0f, 0.0f, 0.0, 0.0, 0.0},
            {qnan, 0.4f, 0.0, 0.4, 0.8},
        };
        for (const RadiusCase& rc : cases) {
            auto* asset = MakeStraightVerticalStrandAsset151(rc.root_r, rc.tip_r);
            const FBox asset_b = asset->ComputeBounds();
            CHECK(asset_b.IsValid != 0);
            CHECK(std::isfinite(asset_b.Min.X) && std::isfinite(asset_b.Max.X));
            CHECK(asset_b.Min.X <= asset_b.Max.X && asset_b.Min.Y <= asset_b.Max.Y && asset_b.Min.Z <= asset_b.Max.Z);

            auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151BadRadiusComp"));
            comp->SetGroomAsset(asset);
            comp->SetWorldScale3D(FVector(1.0, 1.0, 1.0));
            CHECK(IsFiniteBounds151(comp->Bounds));
            const FBoxSphereBounds cons = comp->GetConservativeBoundsNoGpuSync();
            CHECK(IsFiniteBounds151(cons));

            comp->BuildStrandRibbonGeometry(FVector(1000.0, 0.0, 5.0), pos, tan, uv, col, idx);
            CHECK_EQ(pos.size(), 6u);
            for (const FVector3f& p : pos) CHECK(IsFiniteVec3f151(p));
            CHECK_NEAR(Dist3f151(pos[0], pos[1]), rc.expected_root_diam, 1e-4);
            CHECK_NEAR(Dist3f151(pos[2], pos[3]), rc.expected_mid_diam, 1e-4);
            CHECK_NEAR(Dist3f151(pos[4], pos[5]), rc.expected_tip_diam, 1e-4);

            int out_exact = -1;
            CHECK(MaxOutsideBounds151(pos, comp->Bounds, &out_exact) <= kBoundsTolCm);
            CHECK_EQ(out_exact, 0);
            int out_cons = -1;
            CHECK(MaxOutsideBounds151(pos, cons, &out_cons) <= kBoundsTolCm);
            CHECK_EQ(out_cons, 0);
        }
    }

    // 3. Non-finite strand point coordinates and SetGroomAsset(nullptr) safety
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        auto* asset = MakeStraightVerticalStrandAsset151(0.25f, 0.075f);
        FVioHairStrand bad;
        bad.points = {FVector3f(qnan, 0.0f, 0.0f), FVector3f(0.0f, 0.0f, 5.0f)};
        bad.root_radius = 0.25f;
        bad.tip_radius = 0.1f;
        asset->Strands.push_back(bad);

        const FBox ab = asset->ComputeBounds();
        CHECK(ab.IsValid != 0);
        CHECK(std::isfinite(ab.Min.X) && std::isfinite(ab.Max.X));

        auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151NanPtComp"));
        comp->SetGroomAsset(asset);
        CHECK(IsFiniteBounds151(comp->Bounds));
        CHECK(IsFiniteBounds151(comp->GetConservativeBoundsNoGpuSync()));
        comp->BuildStrandRibbonGeometry(FVector(1000.0, 0.0, 5.0), pos, tan, uv, col, idx);
        CHECK_EQ(pos.size(), 6u); // malformed NaN strand skipped; valid strand emitted
        for (const FVector3f& p : pos) CHECK(IsFiniteVec3f151(p));
        int out_exact = -1;
        CHECK(MaxOutsideBounds151(pos, comp->Bounds, &out_exact) <= kBoundsTolCm);
        CHECK_EQ(out_exact, 0);

        comp->SetGroomAsset(nullptr);
        CHECK(!comp->bBoundsValid);
        CHECK(comp->SimStrands.empty());
        CHECK(IsFiniteBounds151(comp->GetConservativeBoundsNoGpuSync()));
    }
}

OOO_TEST(Issue151_AnimatedEndpointTickGroomAndParentHierarchy) {
    std::vector<FVector3f> pos, tan;
    std::vector<FVector2f> uv;
    std::vector<FColor> col;
    std::vector<uint32> idx;

    const FVector cams[] = {
        FVector(1000.0, 0.0, 50.0),
        FVector(0.0, 1000.0, 50.0),
        FVector(400.0, -500.0, 350.0),
        FVector(50.0, -25.0, 900.0),
    };

    // 1. Simulated strands via TickGroom under rotated non-uniform mirrored scale
    {
        auto* asset = NewObject<UVioGroomAsset>(nullptr, TEXT("Issue151SimAsset"));
        asset->GenerateProceduralGroom(12, 6, 32.0f, 10.0f);
        for (auto& st : asset->Strands) {
            st.root_radius = 0.8f;
            st.tip_radius = 0.25f;
        }

        const EVioGroomRadiusSpace modes[] = {
            EVioGroomRadiusSpace::LocalSpace,
            EVioGroomRadiusSpace::WorldSpace,
        };
        for (EVioGroomRadiusSpace mode : modes) {
            auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151SimComp"));
            comp->RadiusSpace = mode;
            comp->SetGroomAsset(asset);
            comp->SetWorldTransform(FTransform(FRotator(20.0, -35.0, 15.0), FVector(50.0, -25.0, 80.0), FVector(-1.5, 2.25, 1.75)));

            const FVector3f tip_start = comp->SimStrands[0].points.back();
            for (int frame = 0; frame < 30; ++frame) {
                comp->TickGroom(1.0f / 60.0f, FVector(280.0, -160.0, 45.0));
                if ((frame % 5) == 4) {
                    const FBoxSphereBounds cons = comp->GetConservativeBoundsNoGpuSync();
                    CHECK(IsFiniteBounds151(comp->Bounds));
                    CHECK(IsFiniteBounds151(cons));
                    for (const FVector& cam : cams) {
                        comp->BuildStrandRibbonGeometry(cam, pos, tan, uv, col, idx);
                        CHECK(!pos.empty());
                        int out_exact = -1;
                        CHECK(MaxOutsideBounds151(pos, comp->Bounds, &out_exact) <= kBoundsTolCm);
                        CHECK_EQ(out_exact, 0);
                        int out_cons = -1;
                        CHECK(MaxOutsideBounds151(pos, cons, &out_cons) <= kBoundsTolCm);
                        CHECK_EQ(out_cons, 0);
                    }
                }
            }
            CHECK(Dist3f151(tip_start, comp->SimStrands[0].points.back()) > 0.5);
        }
    }

    // 2. Explicit animated endpoint displacement (including stretch beyond rest length) + parent transform hierarchy
    {
        auto* parent = NewObject<USceneComponent>(nullptr, TEXT("Issue151Parent"));
        auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151ChildGroom"));
        comp->SetupAttachment(parent);
        comp->SetGroomAsset(MakeStraightVerticalStrandAsset151(0.6f, 0.3f));

        parent->SetWorldTransform(FTransform(FRotator(15.0, 50.0, -20.0), FVector(30.0, -40.0, 10.0), FVector(-2.0, 1.5, 2.5)));
        comp->SetRelativeTransform(FTransform(FRotator(-10.0, 25.0, 5.0), FVector(2.0, -3.0, 4.0), FVector(1.2, 0.8, 1.0)));

        const FVector3f anim_endpoints[] = {
            FVector3f(5.0f, 0.0f, 10.0f),
            FVector3f(-8.0f, 12.0f, 18.0f),
            FVector3f(15.0f, -12.0f, 28.0f), // well beyond initial 10 cm rest length
        };

        for (EVioGroomRadiusSpace mode : {EVioGroomRadiusSpace::LocalSpace, EVioGroomRadiusSpace::WorldSpace}) {
            comp->SetRadiusSpace(mode);
            for (const FVector3f& ep : anim_endpoints) {
                comp->SimStrands[0].points[1] = FVector3f(0.5f * ep.X, 0.5f * ep.Y, 0.5f * ep.Z);
                comp->SimStrands[0].points[2] = ep;
                comp->UpdateBounds();

                const FBoxSphereBounds cons = comp->GetConservativeBoundsNoGpuSync();
                for (const FVector& cam : cams) {
                    comp->BuildStrandRibbonGeometry(cam, pos, tan, uv, col, idx);
                    CHECK_EQ(pos.size(), 6u);
                    int out_exact = -1;
                    CHECK(MaxOutsideBounds151(pos, comp->Bounds, &out_exact) <= kBoundsTolCm);
                    CHECK_EQ(out_exact, 0);
                    int out_cons = -1;
                    CHECK(MaxOutsideBounds151(pos, cons, &out_cons) <= kBoundsTolCm);
                    CHECK_EQ(out_cons, 0);
                }
            }
        }
    }
}

OOO_TEST(Issue151_OffscreenZeroReadbackConservativeBoundsIncludesLargeRadius) {
    auto* asset = MakeStraightVerticalStrandAsset151(12.0f, 4.0f);
    auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151ZeroReadbackComp"));
    comp->SetGroomAsset(asset);

    int readback_count = 0;
    auto arm_sentinel = [&]() {
        comp->bGpuStatePendingSync = true;
        comp->PendingGpuSyncFn = [&readback_count]() { ++readback_count; };
    };
    arm_sentinel();

    struct PendingCase {
        FTransform xf;
        EVioGroomRadiusSpace mode;
        FBoxSphereBounds conservative;
    };
    const FTransform transforms[] = {
        FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, 0.0), FVector(0.25, 0.25, 0.25)),
        FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, 0.0), FVector(1.0, 1.0, 1.0)),
        FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, 0.0), FVector(4.0, 4.0, 4.0)),
        FTransform(FRotator(30.0, -45.0, 20.0), FVector(100.0, -200.0, 50.0), FVector(0.5, 4.0, 2.0)),
        FTransform(FRotator(-25.0, 75.0, -35.0), FVector(-50.0, 80.0, -20.0), FVector(-4.0, 3.0, -2.0)),
    };

    std::vector<PendingCase> captured;
    for (EVioGroomRadiusSpace mode : {EVioGroomRadiusSpace::LocalSpace, EVioGroomRadiusSpace::WorldSpace}) {
        comp->SetRadiusSpace(mode);
        CHECK_EQ(readback_count, 0);
        CHECK(comp->bGpuStatePendingSync);

        for (const FTransform& xf : transforms) {
            // Even mutating transform while GPU sync is pending must NOT trigger a GPU readback!
            comp->SetWorldTransform(xf);
            CHECK_EQ(readback_count, 0);
            CHECK(comp->bGpuStatePendingSync);

            const FBoxSphereBounds cons = comp->GetConservativeBoundsNoGpuSync();
            CHECK_EQ(readback_count, 0);
            CHECK(comp->bGpuStatePendingSync);
            CHECK(IsFiniteBounds151(cons));

            // At scale 4.0 in LocalSpace: root_radius=12 * 4 = 48 cm + length=10*4 = 40 cm + 4 cm slack = 92 cm
            if (mode == EVioGroomRadiusSpace::LocalSpace &&
                std::fabs(xf.GetScale3D().X - 4.0) < 1e-6 &&
                std::fabs(xf.GetScale3D().Y - 4.0) < 1e-6 &&
                std::fabs(xf.GetScale3D().Z - 4.0) < 1e-6) {
                CHECK(cons.BoxExtent.X >= 88.0 - 1e-4);
                CHECK(cons.BoxExtent.Y >= 88.0 - 1e-4);
                CHECK(cons.BoxExtent.Z >= 88.0 - 1e-4);
            }

            captured.push_back(PendingCase{xf, mode, cons});
        }
    }
    CHECK_EQ(readback_count, 0);

    // Verify with an unsynced twin component that every captured conservative bound encloses ALL emitted ribbon vertices
    auto* twin = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151TwinComp"));
    twin->SetGroomAsset(asset);
    const FVector cams[] = {
        FVector(1000.0, 0.0, 20.0),
        FVector(0.0, 1000.0, 20.0),
        FVector(500.0, -500.0, 500.0),
        FVector(0.0, 0.0, 1000.0),
    };
    std::vector<FVector3f> pos, tan;
    std::vector<FVector2f> uv;
    std::vector<FColor> col;
    std::vector<uint32> idx;
    for (const PendingCase& pc : captured) {
        twin->SetRadiusSpace(pc.mode);
        twin->SetWorldTransform(pc.xf);
        for (const FVector& cam : cams) {
            twin->BuildStrandRibbonGeometry(cam, pos, tan, uv, col, idx);
            CHECK_EQ(pos.size(), 6u);
            int out_cons = -1;
            CHECK(MaxOutsideBounds151(pos, pc.conservative, &out_cons) <= kBoundsTolCm);
            CHECK_EQ(out_cons, 0);
        }
    }

    // Confirm readback count is STILL zero until an explicit CPU geometry read occurs, then increments once
    CHECK_EQ(readback_count, 0);
    comp->BuildStrandRibbonGeometry(FVector(1000.0, 0.0, 20.0), pos, tan, uv, col, idx);
    CHECK_EQ(readback_count, 1);
    CHECK(!comp->bGpuStatePendingSync);

    // Direct RadiusSpace mutation marks bounds stale until UpdateBounds() refreshes them
    comp->RadiusSpace = EVioGroomRadiusSpace::LocalSpace;
    comp->UpdateBounds();
    CHECK(!comp->AreBoundsStaleForRadiusSpace());
    comp->RadiusSpace = EVioGroomRadiusSpace::WorldSpace;
    CHECK(comp->AreBoundsStaleForRadiusSpace());
    comp->UpdateBounds();
    CHECK(!comp->AreBoundsStaleForRadiusSpace());

    // Direct SimStrands radius edit while bGpuStatePendingSync == true is picked up with zero additional readback
    const int before_edit_readbacks = readback_count;
    arm_sentinel();
    comp->SimStrands[0].root_radius = 25.0f;
    comp->SetWorldTransform(FTransform(FRotator::ZeroRotator, FVector::ZeroVector, FVector(2.0, 2.0, 2.0)));
    comp->RadiusSpace = EVioGroomRadiusSpace::LocalSpace;
    const FBoxSphereBounds cons_edited = comp->GetConservativeBoundsNoGpuSync();
    CHECK_EQ(readback_count, before_edit_readbacks);
    CHECK(comp->bGpuStatePendingSync);
    // length=10*2=20 + 4 + rad=25*2=50 => 74 cm
    CHECK(cons_edited.BoxExtent.X >= 70.0 - 1e-4);
    CHECK(cons_edited.BoxExtent.Y >= 70.0 - 1e-4);

    // 1-point strand bounds on component + directly populated SimStrands (no SetGroomAsset)
    {
        auto* single_comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151SinglePtComp"));
        FVioHairStrand single;
        single.points = {FVector3f(3.0f, -2.0f, 5.0f)};
        single.root_radius = 0.4f;
        single.tip_radius = 1.2f;
        single_comp->SimStrands.push_back(single);
        single_comp->SetWorldTransform(FTransform(FRotator::ZeroRotator, FVector::ZeroVector, FVector(2.0, 3.0, 4.0)));
        CHECK(single_comp->bBoundsValid);
        CHECK_NEAR(single_comp->Bounds.Origin.X, 6.0, 1e-4);
        CHECK_NEAR(single_comp->Bounds.Origin.Y, -6.0, 1e-4);
        CHECK_NEAR(single_comp->Bounds.Origin.Z, 20.0, 1e-4);
        CHECK_NEAR(single_comp->Bounds.BoxExtent.X, 2.4, 1e-4);
        CHECK_NEAR(single_comp->Bounds.BoxExtent.Y, 3.6, 1e-4);
        CHECK_NEAR(single_comp->Bounds.BoxExtent.Z, 4.8, 1e-4);
        const FBoxSphereBounds single_cons = single_comp->GetConservativeBoundsNoGpuSync();
        CHECK(IsFiniteBounds151(single_cons));
        CHECK_NEAR(single_cons.BoxExtent.X, 2.4, 1e-4);
        CHECK_NEAR(single_cons.BoxExtent.Y, 3.6, 1e-4);
        CHECK_NEAR(single_cons.BoxExtent.Z, 4.8, 1e-4);
    }
}

OOO_TEST(Issue151_SetupAttachmentAfterSetGroomAssetPropagatesParentTransformAndZeroReadback) {
    auto* asset = MakeStraightVerticalStrandAsset151(0.25f, 0.075f);

    // 1. SetGroomAsset BEFORE SetupAttachment caches Identity on comp (bWorldTransformDirty=false).
    //    Attaching to an already-scaled/translated parent MUST invalidate the cached world transform and update bounds!
    auto* parent = NewObject<USceneComponent>(nullptr, TEXT("Issue151AttachParent"));
    parent->SetWorldTransform(FTransform(FRotator(0.0, 0.0, 0.0), FVector(100.0, -50.0, 20.0), FVector(4.0, 4.0, 4.0)));

    auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151AttachChild"));
    comp->SetGroomAsset(asset);
    CHECK_NEAR(comp->Bounds.BoxExtent.X, 0.25, 1e-4);

    comp->SetupAttachment(parent);
    const FTransform xf = comp->GetComponentTransform();
    CHECK_NEAR(xf.GetScale3D().X, 4.0, 1e-5);
    CHECK_NEAR(xf.GetScale3D().Y, 4.0, 1e-5);
    CHECK_NEAR(xf.GetScale3D().Z, 4.0, 1e-5);
    CHECK_NEAR(xf.GetTranslation().X, 100.0, 1e-4);
    CHECK(comp->bBoundsValid);
    CHECK_NEAR(comp->Bounds.BoxExtent.X, 1.0, 1e-4);
    CHECK_NEAR(comp->Bounds.BoxExtent.Y, 1.0, 1e-4);

    std::vector<FVector3f> pos, tan;
    std::vector<FVector2f> uv;
    std::vector<FColor> col;
    std::vector<uint32> idx;
    comp->BuildStrandRibbonGeometry(FVector(1000.0, -50.0, 40.0), pos, tan, uv, col, idx);
    CHECK_EQ(pos.size(), 6u);
    CHECK_NEAR(Dist3f151(pos[0], pos[1]), 2.0, 1e-4);
    int out_exact = -1;
    CHECK(MaxOutsideBounds151(pos, comp->Bounds, &out_exact) <= kBoundsTolCm);
    CHECK_EQ(out_exact, 0);

    // 2. SetupAttachment while bGpuStatePendingSync == true must NOT trigger GPU->CPU readback
    auto* parent2 = NewObject<USceneComponent>(nullptr, TEXT("Issue151AttachParent2"));
    parent2->SetWorldTransform(FTransform(FRotator::ZeroRotator, FVector(500.0, 0.0, 0.0), FVector(2.0, 2.0, 2.0)));
    int readbacks = 0;
    comp->bGpuStatePendingSync = true;
    comp->PendingGpuSyncFn = [&readbacks]() { ++readbacks; };
    comp->SetupAttachment(parent2);
    CHECK_EQ(readbacks, 0);
    CHECK(comp->bGpuStatePendingSync);
    CHECK_NEAR(comp->GetComponentTransform().GetTranslation().X, 500.0, 1e-4);
    const FBoxSphereBounds cons2 = comp->GetConservativeBoundsNoGpuSync();
    CHECK_EQ(readbacks, 0);
    CHECK_NEAR(cons2.Origin.X, 500.0, 1e-3);
}

OOO_TEST(Issue151_LargeWorldCoordinatesFloat32Containment) {
    auto* asset = MakeStraightVerticalStrandAsset151(0.25f, 0.075f);
    auto* comp = NewObject<UVioGroomComponent>(nullptr, TEXT("Issue151LargeWorldComp"));
    comp->SetGroomAsset(asset);

    const FVector world_origins[] = {
        FVector(8000.3, -12000.7, 5000.1),       // 80-120 m from origin
        FVector(100000.3, -250000.7, 50000.1),   // 1-2.5 km from origin
        FVector(1000000.3, -1000000.7, 500000.1), // 10 km from origin
    };
    const FVector scales[] = {
        FVector(1.0, 1.0, 1.0),
        FVector(0.5, 2.5, 4.0),
        FVector(-2.0, 3.0, -1.5),
        FVector(0.0, 0.0, 0.0),
    };
    const FRotator rots[] = {
        FRotator::ZeroRotator,
        FRotator(25.0, 40.0, -30.0),
    };

    std::vector<FVector3f> pos, tan;
    std::vector<FVector2f> uv;
    std::vector<FColor> col;
    std::vector<uint32> idx;

    for (EVioGroomRadiusSpace mode : {EVioGroomRadiusSpace::LocalSpace, EVioGroomRadiusSpace::WorldSpace}) {
        comp->SetRadiusSpace(mode);
        for (const FVector& origin : world_origins) {
            const FVector cams[] = {
                origin + FVector(1000.0, 0.0, 5.0),
                origin + FVector(0.0, 1000.0, 5.0),
                origin + FVector(500.0, -600.0, 400.0),
            };
            for (const FVector& sc : scales) {
                for (const FRotator& rot : rots) {
                    comp->SetWorldTransform(FTransform(rot, origin, sc));
                    const FBoxSphereBounds cons = comp->GetConservativeBoundsNoGpuSync();
                    for (const FVector& cam : cams) {
                        comp->BuildStrandRibbonGeometry(cam, pos, tan, uv, col, idx);
                        CHECK_EQ(pos.size(), 6u);
                        int out_exact = -1;
                        const double ex_exact = MaxOutsideBounds151(pos, comp->Bounds, &out_exact);
                        CHECK_EQ(out_exact, 0);
                        CHECK(ex_exact <= kBoundsTolCm);
                        int out_cons = -1;
                        const double ex_cons = MaxOutsideBounds151(pos, cons, &out_cons);
                        CHECK_EQ(out_cons, 0);
                        CHECK(ex_cons <= kBoundsTolCm);
                    }
                }
            }
        }
    }
}

OOO_TEST(Issue151_LiveRendererOffscreenTransformAndRadiusSpaceZeroReadback_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    ScopedCvarInt151 cv_gpu("r.Physics.GpuClothHair", 1);
    ScopedCvarInt151 cv_sh("r.Shadow.Enable", 0);
    ScopedCvarInt151 cv_rt("r.RayTracing", 0);
    ScopedCvarInt151 cv_taa("r.VioTAA", 0);

    ooo::Renderer renderer;
#if defined(__APPLE__)
    CHECK(renderer.Initialize(256, 144, /*headless=*/true, nullptr, ooo::RHIBackendPreference::Metal3));
#else
    CHECK(renderer.Initialize(256, 144, /*headless=*/true, nullptr, ooo::RHIBackendPreference::Auto));
#endif

    auto* world = NewObject<UWorld>(nullptr, TEXT("Issue151ZeroReadbackWorld"));
    renderer.AttachWorld(world);

    // Camera at origin looking toward -Y (180 deg away from grooms at +Y=500)
    auto* pc = world->SpawnActor<APlayerController>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* cam_actor = world->SpawnActor<ACameraActor>(FVector(0.0, 0.0, 150.0), FRotator(0.0, -90.0, 0.0));
    cam_actor->GetCameraComponent()->FieldOfView = 60.0f;
    pc->SetViewTarget(cam_actor);
    world->FirstPlayerController = pc;

    auto* asset = NewObject<UVioGroomAsset>(world, TEXT("Issue151OffscreenAsset"));
    asset->GenerateProceduralGroom(64, 8, 40.0f, 12.0f);

    // 1. Standalone groom
    AActor* g1_actor = world->SpawnActor<AActor>(FVector(-120.0, 500.0, 140.0), FRotator::ZeroRotator);
    auto* g1 = NewObject<UVioGroomComponent>(g1_actor, TEXT("Issue151StandaloneGroom"));
    g1_actor->SetRootComponent(g1);
    g1_actor->SetActorLocation(FVector(-120.0, 500.0, 140.0));
    g1->bSimulateInWorldTick = true;
    g1->bCastShadow = false;
    g1->SetGroomAsset(asset);
    g1->RegisterComponent();

    // 2. Child groom attached to a parent actor
    AActor* g2_actor = world->SpawnActor<AActor>(FVector(120.0, 500.0, 140.0), FRotator::ZeroRotator);
    auto* g2_root = NewObject<USceneComponent>(g2_actor, TEXT("Issue151ParentRoot"));
    g2_actor->SetRootComponent(g2_root);
    g2_actor->SetActorLocation(FVector(120.0, 500.0, 140.0));
    auto* g2 = NewObject<UVioGroomComponent>(g2_actor, TEXT("Issue151ChildGroom"));
    g2->SetupAttachment(g2_root);
    g2->bSimulateInWorldTick = true;
    g2->bCastShadow = false;
    g2->SetGroomAsset(asset);
    g2->RegisterComponent();

    // 3. Offscreen GPU cloth moved while bGpuStatePendingSync == true must also keep zero readback
    AActor* cloth_actor = world->SpawnActor<AActor>(FVector(0.0, 550.0, 140.0), FRotator::ZeroRotator);
    auto* cloth = NewObject<UVioClothComponent>(cloth_actor, TEXT("Issue151OffscreenCloth"));
    cloth_actor->SetRootComponent(cloth);
    cloth_actor->SetActorLocation(FVector(0.0, 550.0, 140.0));
    cloth->InitClothGrid(10, 10, 8.0, /*bPinTopRow=*/true);
    cloth->bCastShadow = false;
    cloth->RegisterComponent();

    // Step world 3 ticks on GPU -> grooms & cloth have bGpuStatePendingSync == true
    for (int i = 0; i < 3; ++i) {
        world->Tick(1.0f / 60.0f);
    }
    CHECK(g1->bGpuStatePendingSync);
    CHECK(g2->bGpuStatePendingSync);
    CHECK(cloth->bGpuStatePendingSync);
    const uint64_t bytes_before = renderer.GetGpuClothHairDiagnostics().total_bytes_downloaded;

    // Mutate scale, transform, parent transform, SetRadiusSpace, and direct RadiusSpace while offscreen!
    g1->SetWorldScale3D(FVector(3.0, 3.0, 3.0));
    g1->SetRadiusSpace(EVioGroomRadiusSpace::WorldSpace);
    g2_actor->SetActorScale3D(FVector(2.0, 2.0, 2.0));
    g2_actor->SetActorLocation(FVector(140.0, 520.0, 140.0));
    g2->RadiusSpace = EVioGroomRadiusSpace::WorldSpace;
    cloth_actor->SetActorLocation(FVector(10.0, 560.0, 140.0));

    CHECK(g1->bGpuStatePendingSync);
    CHECK(g2->bGpuStatePendingSync);
    CHECK(cloth->bGpuStatePendingSync);
    CHECK_EQ(renderer.GetGpuClothHairDiagnostics().total_bytes_downloaded, bytes_before);

    // Render while looking AWAY: MUST trigger ZERO GPU->CPU readback (including inside GpuSceneBuffer::SyncFromWorld)!
    ooo::FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    const uint64_t bytes_after_offscreen = renderer.GetGpuClothHairDiagnostics().total_bytes_downloaded;
    CHECK_EQ(bytes_after_offscreen, bytes_before);
    CHECK(g1->bGpuStatePendingSync);
    CHECK(g2->bGpuStatePendingSync);
    CHECK(cloth->bGpuStatePendingSync);
    CHECK_EQ(fm.draw_calls, 0u);

    // Now aim camera directly at +Y=500 -> BOTH grooms + cloth enter view, sync immediately, and draw!
    cam_actor->SetActorLocation(FVector(0.0, -250.0, 150.0));
    cam_actor->SetActorRotation(FRotator(0.0, 90.0, 0.0));
    ooo::FrameMetrics fm_vis{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm_vis));
    const uint64_t bytes_after_visible = renderer.GetGpuClothHairDiagnostics().total_bytes_downloaded;
    CHECK(bytes_after_visible > bytes_before);
    CHECK(!g1->bGpuStatePendingSync);
    CHECK(!g2->bGpuStatePendingSync);
    CHECK(!cloth->bGpuStatePendingSync);
    CHECK(fm_vis.draw_calls >= 3u);

    renderer.Shutdown();
}

OOO_TEST(Issue151_LiveRendererFrustumBoundaryAndDirectRadiusSpaceMutation_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    ScopedCvarInt151 cv_gpu("r.Physics.GpuClothHair", 1);
    ScopedCvarInt151 cv_sh("r.Shadow.Enable", 0);
    ScopedCvarInt151 cv_rt("r.RayTracing", 0);
    ScopedCvarInt151 cv_taa("r.VioTAA", 0);

    ooo::Renderer renderer;
#if defined(__APPLE__)
    CHECK(renderer.Initialize(256, 144, /*headless=*/true, nullptr, ooo::RHIBackendPreference::Metal3));
#else
    CHECK(renderer.Initialize(256, 144, /*headless=*/true, nullptr, ooo::RHIBackendPreference::Auto));
#endif

    auto* world = NewObject<UWorld>(nullptr, TEXT("Issue151FrustumWorld"));
    renderer.AttachWorld(world);

    // Camera at origin looking along +X with 90 deg horizontal FOV:
    // right frustum boundary plane is Y = X (so at X=200, frustum edge is Y=200).
    // An AABB centered at (200, 212, 0) intersects the plane iff (BoxExtent.X + BoxExtent.Y) >= 12.
    auto* pc = world->SpawnActor<APlayerController>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* cam_actor = world->SpawnActor<ACameraActor>(FVector(0.0, 0.0, 0.0), FRotator(0.0, 0.0, 0.0));
    cam_actor->GetCameraComponent()->FieldOfView = 90.0f;
    pc->SetViewTarget(cam_actor);
    world->FirstPlayerController = pc;

    auto* asset = MakeStraightVerticalStrandAsset151(10.0f, 10.0f);
    AActor* g_actor = world->SpawnActor<AActor>(FVector(200.0, 212.0, -5.0), FRotator::ZeroRotator);
    auto* gc = NewObject<UVioGroomComponent>(g_actor, TEXT("Issue151FrustumGroom"));
    g_actor->SetRootComponent(gc);
    g_actor->SetActorLocation(FVector(200.0, 212.0, -5.0));
    gc->bSimulateInWorldTick = false;
    gc->bCastShadow = false;
    gc->SetGroomAsset(asset);
    gc->SetWorldScale3D(FVector(0.25, 0.25, 1.0)); // LocalSpace lateral extent = 2.5 cm -> 2.5+2.5=5 < 12 -> OUTSIDE
    gc->RegisterComponent();

    ooo::FrameMetrics fm0{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm0));
    CHECK_EQ(fm0.draw_calls, 0u);
    CHECK(fm0.draws_culled >= 1u);

    // Directly mutate gc->RadiusSpace = WorldSpace WITHOUT calling SetRadiusSpace/UpdateBounds:
    // WorldSpace lateral extent = 10 cm -> 10+10=20 >= 12 -> ribbon crosses INSIDE frustum -> MUST draw!
    gc->RadiusSpace = EVioGroomRadiusSpace::WorldSpace;
    CHECK(gc->AreBoundsStaleForRadiusSpace());
    ooo::FrameMetrics fm1{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm1));
    CHECK(!gc->AreBoundsStaleForRadiusSpace());
    CHECK_EQ(fm1.draw_calls, 1u);
    CHECK_EQ(fm1.triangles, 4u);

    // Switch back directly to LocalSpace -> culled again!
    gc->RadiusSpace = EVioGroomRadiusSpace::LocalSpace;
    ooo::FrameMetrics fm2{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm2));
    CHECK_EQ(fm2.draw_calls, 0u);

    // Scale up in LocalSpace to 1.0 -> lateral extent = 10 cm -> crosses INSIDE frustum -> MUST draw!
    gc->SetWorldScale3D(FVector(1.0, 1.0, 1.0));
    ooo::FrameMetrics fm3{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm3));
    CHECK_EQ(fm3.draw_calls, 1u);
    CHECK_EQ(fm3.triangles, 4u);

    // Repeat direct RadiusSpace mutation with GPU sim pending sync (bGpuStatePendingSync == true):
    // Move to Y=240 (40 cm outside edge). With scale 0.25, len_pad = 10*0.25 + 4 = 6.5, rad = 10*0.25 = 2.5 -> cons extent = 9.0 (18 < 40 -> OUTSIDE!)
    // Use a larger root_radius=30 so in WorldSpace rad=30 -> cons extent=36.5 (73 >= 40 -> INSIDE!).
    gc->SimStrands[0].root_radius = 30.0f;
    gc->SimStrands[0].tip_radius = 30.0f;
    gc->bSimulateInWorldTick = true;
    gc->SetWorldLocation(FVector(200.0, 240.0, -5.0));
    gc->SetWorldScale3D(FVector(0.25, 0.25, 0.25)); // LocalSpace: len_pad=6.5, rad=7.5 -> extent=14 (28 < 40 -> OUTSIDE)
    world->Tick(1.0f / 60.0f);
    CHECK(gc->bGpuStatePendingSync);
    const uint64_t bytes_pre = renderer.GetGpuClothHairDiagnostics().total_bytes_downloaded;

    ooo::FrameMetrics fm4{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm4));
    CHECK_EQ(fm4.draw_calls, 0u);
    CHECK_EQ(renderer.GetGpuClothHairDiagnostics().total_bytes_downloaded, bytes_pre);
    CHECK(gc->bGpuStatePendingSync);

    // Direct RadiusSpace mutation to WorldSpace while bGpuStatePendingSync == true:
    // WorldSpace extent = 30 cm -> 30+30=60 >= 40 -> crosses frustum -> syncs and draws!
    gc->RadiusSpace = EVioGroomRadiusSpace::WorldSpace;
    ooo::FrameMetrics fm5{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm5));
    CHECK(!gc->bGpuStatePendingSync);
    CHECK(renderer.GetGpuClothHairDiagnostics().total_bytes_downloaded > bytes_pre);
    CHECK_EQ(fm5.draw_calls, 1u);

    renderer.Shutdown();
}
