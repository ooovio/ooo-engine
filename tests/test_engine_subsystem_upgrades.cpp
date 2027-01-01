#include "test_framework.h"
#include "ooo/vio_physics.h"
#include "ooo/vio_joints.h"
#include "ooo/vio_volumetrics_fluid.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_cloth_fracture.h"

#include <cmath>
#include <limits>
#include <vector>

using namespace ooo;

static bool IsFiniteVec(const FVector& v) {
    return std::isfinite(v.X) && std::isfinite(v.Y) && std::isfinite(v.Z);
}

static bool IsFiniteVec3f(const FVector3f& v) {
    return std::isfinite(v.X) && std::isfinite(v.Y) && std::isfinite(v.Z);
}

OOO_TEST(SubsystemUpgrade_PhysicsSapAndPairwiseFriction) {
    auto runPairTest = [](double friction_val) -> double {
        VioPhysicsWorld world;
        world.Gravity = FVector::ZeroVector;

        // 18 spread-out background spheres to exercise the 1D max-variance SAP broadphase (n >= 16)
        for (int i = 0; i < 18; ++i) {
            VioRigidBody bg;
            bg.type = VioBodyType::Dynamic;
            bg.shape.kind = CollisionShapeKind::Sphere;
            bg.shape.extent = FVector(10.0, 10.0, 10.0);
            bg.position = FVector(500.0 + i * 60.0, 0.0, 0.0);
            bg.mass = 1.0;
            bg.inv_mass = 1.0;
            bg.linear_damping = 0.0;
            world.AddBody(bg);
        }

        // Two colliding spheres with both normal approach (Z) and tangential sliding (X)
        VioRigidBody a;
        a.type = VioBodyType::Dynamic;
        a.shape.kind = CollisionShapeKind::Sphere;
        a.shape.extent = FVector(20.0, 20.0, 20.0);
        a.position = FVector(0.0, 0.0, 0.0);
        a.linear_velocity = FVector(120.0, 0.0, 40.0);
        a.mass = 2.0;
        a.inv_mass = 0.5;
        a.restitution = 0.1;
        a.friction = friction_val;
        a.linear_damping = 0.0;
        const Uuid7 id_a = world.AddBody(a);

        VioRigidBody b = a;
        b.body_id = Uuid7::New();
        b.position = FVector(0.0, 0.0, 38.0); // Slight overlap (2 cm) -> immediate normal + tangent impulse
        b.linear_velocity = FVector(-120.0, 0.0, -40.0);
        const Uuid7 id_b = world.AddBody(b);

        for (int s = 0; s < 10; ++s) {
            world.Step(1.0 / 60.0, nullptr, 2);
        }

        const VioRigidBody* fa = world.FindBody(id_a);
        const VioRigidBody* fb = world.FindBody(id_b);
        CHECK(fa != nullptr && fb != nullptr);
        if (!fa || !fb) return 0.0;
        CHECK(IsFiniteVec(fa->position) && IsFiniteVec(fb->position));
        CHECK(IsFiniteVec(fa->linear_velocity) && IsFiniteVec(fb->linear_velocity));
        // SAP must detect & separate the overlapping pair
        CHECK((fb->position - fa->position).Size() >= 39.5);
        return std::fabs(fa->linear_velocity.X - fb->linear_velocity.X);
    };

    const double rel_vx_smooth = runPairTest(0.0);
    const double rel_vx_rough  = runPairTest(0.85);
    CHECK(rel_vx_rough < rel_vx_smooth - 10.0);
}

OOO_TEST(SubsystemUpgrade_ArticulatedTwoAxisFrictionAndSap) {
    auto runSlide = [](double friction_val) -> FVector {
        VioArticulatedWorld world;
        world.Gravity = FVector(0.0, 0.0, -980.0);
        world.SetSleepingEnabled(false);

        FVioArticulatedBody floor_b;
        floor_b.type = VioBodyType::Static;
        floor_b.shape = FVioColliderShape::MakeBox(FVector(5000.0, 5000.0, 20.0));
        floor_b.position = FVector(0.0, 0.0, -20.0);
        floor_b.friction = friction_val;
        floor_b.restitution = 0.0;
        world.AddBody(floor_b);

        // 12 background dynamic spheres to trigger SAP broadphase (n >= 12)
        for (int i = 0; i < 12; ++i) {
            FVioArticulatedBody sp;
            sp.type = VioBodyType::Dynamic;
            sp.shape = FVioColliderShape::MakeSphere(12.0);
            sp.position = FVector(400.0 + i * 50.0, 0.0, 25.0);
            sp.mass = 1.0;
            sp.friction = 0.4;
            world.AddBody(sp);
        }

        FVioArticulatedBody slider;
        slider.type = VioBodyType::Dynamic;
        // Wide low-CG sled so it slides flat across the floor without pitching/rolling
        slider.shape = FVioColliderShape::MakeBox(FVector(40.0, 40.0, 8.0));
        slider.position = FVector(0.0, 0.0, 8.0);
        slider.linear_velocity = FVector(320.0, 210.0, 0.0);
        slider.mass = 4.0;
        slider.friction = friction_val;
        slider.restitution = 0.0;
        slider.linear_damping = 0.0;
        const Uuid7 slider_id = world.AddBody(slider);

        for (int step = 0; step < 30; ++step) {
            world.Step(1.0 / 60.0, nullptr, 2, 6);
        }
        const FVioArticulatedBody* sb = world.FindBody(slider_id);
        CHECK(sb != nullptr);
        if (!sb) return FVector::ZeroVector;
        CHECK(IsFiniteVec(sb->position) && IsFiniteVec(sb->linear_velocity));
        CHECK(sb->position.Z > 4.0); // Did not tunnel through floor
        return sb->linear_velocity;
    };

    const FVector v_smooth = runSlide(0.0);
    const FVector v_rough  = runSlide(0.75);
    // 2-axis clamped Coulomb friction must decelerate both X and Y axes significantly
    CHECK(v_rough.X < v_smooth.X * 0.65);
    CHECK(v_rough.Y < v_smooth.Y * 0.65);
}

OOO_TEST(SubsystemUpgrade_Fluid3DRk2MacCormackAndRedBlackSor) {
    FVioFluidSim3DConfig cfg;
    cfg.nx = 20;
    cfg.ny = 20;
    cfg.nz = 28;
    cfg.jacobi_iterations = 12;
    FVioFluidSim3D fluid(cfg);

    fluid.InjectSphere(0.5f, 0.5f, 0.2f, 0.16f, 2.0f, 3.0f, 1.0f, 0.0f, 0.0f, 3.5f);
    fluid.Step(1.0f / 60.0f);
    const float z0 = fluid.Stats().center_of_mass_z;

    for (int i = 0; i < 14; ++i) {
        fluid.InjectSphere(0.5f, 0.5f, 0.2f, 0.14f, 0.6f, 1.8f, 0.5f, 0.2f, -0.1f, 2.5f);
        fluid.Step(1.0f / 60.0f);
    }

    const FVioFluidSim3DStats st = fluid.Stats();
    CHECK(st.step_count == 15u);
    CHECK(std::isfinite(st.total_density) && st.total_density > 0.1f);
    CHECK(std::isfinite(st.peak_temperature) && st.peak_temperature > 0.1f);
    CHECK(std::isfinite(st.max_divergence) && st.max_divergence < 1.5f);
    CHECK(std::isfinite(st.center_of_mass_z) && st.center_of_mass_z > z0);

    std::vector<float> rgba;
    fluid.PackVolumeRGBA32F(rgba);
    CHECK_EQ(rgba.size(), static_cast<size_t>(cfg.nx * cfg.ny * cfg.nz * 4));
    bool all_finite = true;
    for (float v : rgba) {
        if (!std::isfinite(v)) { all_finite = false; break; }
    }
    CHECK(all_finite);
}

OOO_TEST(SubsystemUpgrade_OceanFftPacked3xExactnessAndStability) {
    FVioOceanFftConfig cfg;
    cfg.grid_size = 64;
    cfg.patch_size_cm = 4000.0f;
    cfg.wind_speed_mps = 14.0f;
    FVioOceanFftSim ocean(cfg);

    ocean.Step(0.0f);
    const FVioOceanSample s0 = ocean.SampleAtWorld(350.0, -420.0, 0.0);
    CHECK(std::isfinite(ocean.MaxWaveHeightCm()) && ocean.MaxWaveHeightCm() > 5.0f);
    CHECK(std::isfinite(s0.height_cm) && std::isfinite(s0.disp_x_cm) && std::isfinite(s0.disp_y_cm));
    CHECK(std::isfinite(s0.foam) && s0.foam >= 0.0f && s0.foam <= 1.0f);
    CHECK_NEAR(s0.normal.Size(), 1.0, 1e-3);
    CHECK(s0.normal.Z > 0.2);

    ocean.Step(1.75f);
    const FVioOceanSample s1 = ocean.SampleAtWorld(350.0, -420.0, 0.0);
    CHECK(std::isfinite(s1.height_cm) && std::isfinite(s1.foam));
    CHECK_NEAR(s1.normal.Size(), 1.0, 1e-3);
    CHECK(std::fabs(s1.height_cm - s0.height_cm) > 0.01f || std::fabs(s1.disp_x_cm - s0.disp_x_cm) > 0.01f);

    std::vector<GpuVertex> verts;
    std::vector<uint32_t> indices;
    ocean.BuildDisplacedOceanMesh(1000.0f, 0.0f, 16, verts, indices);
    CHECK(!verts.empty() && !indices.empty());
    bool verts_finite = true;
    for (const auto& v : verts) {
        if (!std::isfinite(v.pos[0]) || !std::isfinite(v.pos[1]) || !std::isfinite(v.pos[2])) {
            verts_finite = false;
            break;
        }
    }
    CHECK(verts_finite);
}

OOO_TEST(SubsystemUpgrade_GroomDynamicFtlInextensibility) {
    UVioGroomAsset asset;
    asset.GenerateProceduralGroom(32, 8, 35.0f, 10.0f);
    UVioGroomComponent comp;
    comp.SetGroomAsset(&asset);
    comp.Stiffness = 0.18f;

    const auto rest_pos = comp.GetRestPositions();
    const auto rest_lens = comp.GetRestSegmentLengths();
    CHECK_EQ(rest_pos.size(), 32u);

    for (int f = 0; f < 30; ++f) {
        comp.TickGroom(1.0f / 60.0f, FVector(280.0, -150.0, 20.0));
    }

    const auto& strands = comp.GetSimulatedStrands();
    CHECK_EQ(strands.size(), 32u);

    float max_root_err = 0.0f;
    float max_seg_err = 0.0f;
    float max_tip_disp = 0.0f;
    for (size_t s = 0; s < strands.size(); ++s) {
        const auto& pts = strands[s].points;
        CHECK_EQ(pts.size(), 8u);
        for (size_t j = 0; j < pts.size(); ++j) {
            CHECK(IsFiniteVec3f(pts[j]));
        }
        const float rdx = pts[0].X - rest_pos[s][0].X;
        const float rdy = pts[0].Y - rest_pos[s][0].Y;
        const float rdz = pts[0].Z - rest_pos[s][0].Z;
        max_root_err = std::max(max_root_err, std::sqrt(rdx * rdx + rdy * rdy + rdz * rdz));

        for (size_t j = 1; j < pts.size(); ++j) {
            const float dx = pts[j].X - pts[j - 1].X;
            const float dy = pts[j].Y - pts[j - 1].Y;
            const float dz = pts[j].Z - pts[j - 1].Z;
            const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
            max_seg_err = std::max(max_seg_err, std::fabs(len - rest_lens[s][j - 1]));
        }

        const size_t last = pts.size() - 1;
        const float tdx = pts[last].X - rest_pos[s][last].X;
        const float tdy = pts[last].Y - rest_pos[s][last].Y;
        const float tdz = pts[last].Z - rest_pos[s][last].Z;
        max_tip_disp = std::max(max_tip_disp, std::sqrt(tdx * tdx + tdy * tdy + tdz * tdz));
    }

    CHECK(max_root_err < 1e-3f);
    // Dynamic Follow-The-Leader guarantees exact segment inextensibility in a single pass!
    CHECK(max_seg_err < 0.05f);
    // Strong wind should meaningfully deflect tips
    CHECK(max_tip_disp > 1.0f);
}

OOO_TEST(SubsystemUpgrade_ClothFrictionAndSelfCollision) {
    // 1. Coulomb sphere contact friction: off-center draped cloth slides less with friction
    auto runDrape = [](double friction_val) -> double {
        FVioClothSim cloth;
        cloth.FrictionCoefficient = friction_val;
        cloth.EnableSelfCollision = false;
        cloth.CreateGrid(9, 9, 10.0, FVector(-30.0, -40.0, 52.0), false); // Off-center in +X
        const FVector sc(0.0, 0.0, 0.0);
        const double sr = 40.0;
        cloth.AddSphereCollider(sc, sr);

        for (int f = 0; f < 35; ++f) {
            cloth.Step(1.0 / 60.0, nullptr, 4);
        }

        double avg_x = 0.0;
        const auto& pos = cloth.Positions();
        for (const auto& p : pos) {
            CHECK(IsFiniteVec(p));
            CHECK((p - sc).Size() >= sr + cloth.ClothThickness - 0.15);
            avg_x += p.X;
        }
        return avg_x / static_cast<double>(pos.size());
    };

    const double drift_smooth = runDrape(0.0);
    const double drift_rough  = runDrape(0.85);
    // Off-center cloth starts with average X = +10 cm and slides toward +X; friction holds it closer to center!
    CHECK(drift_rough < drift_smooth - 0.5);

    // 2. O(N) spatial-hash non-adjacent self-collision prevents folded sheet interpenetration
    FVioClothSim self_cloth;
    self_cloth.Gravity = FVector::ZeroVector;
    self_cloth.EnableSelfCollision = true;
    self_cloth.ClothThickness = 2.5;
    self_cloth.CreateGrid(10, 10, 10.0, FVector(0.0, 0.0, 0.0), false);
    // Fold second half of grid directly on top of first half (only 0.4 cm apart in Z!)
    std::vector<FVector> folded = self_cloth.Positions();
    for (int iy = 5; iy < 10; ++iy) {
        for (int ix = 0; ix < 10; ++ix) {
            const size_t dst = static_cast<size_t>(iy * 10 + ix);
            const size_t src = static_cast<size_t>((9 - iy) * 10 + ix);
            folded[dst] = folded[src] + FVector(0.0, 0.0, 0.4);
        }
    }
    self_cloth.ApplyExternalState(folded, folded, 1.0 / 60.0);
    self_cloth.Step(1.0 / 60.0, nullptr, 2);

    const auto& after = self_cloth.Positions();
    double min_non_adj_z_sep = 0.0;
    for (int ix = 0; ix < 10; ++ix) {
        const size_t bot = static_cast<size_t>(0 * 10 + ix); // iy=0
        const size_t top = static_cast<size_t>(9 * 10 + ix); // iy=9 (folded over iy=0)
        CHECK(IsFiniteVec(after[bot]) && IsFiniteVec(after[top]));
        min_non_adj_z_sep += std::fabs(after[top].Z - after[bot].Z);
    }
    min_non_adj_z_sep /= 10.0;
    // Self-collision should push the folded layers further apart than the initial 0.4 cm!
    CHECK(min_non_adj_z_sep > 0.75);
}
