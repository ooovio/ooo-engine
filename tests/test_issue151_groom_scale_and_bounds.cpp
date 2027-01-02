#include "test_framework.h"

#include "ooo/vio_groom.h"
#include "ue/Engine/World.h"

#include <cmath>
#include <limits>
#include <vector>

namespace {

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
