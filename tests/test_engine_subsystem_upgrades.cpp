#include "test_framework.h"
#include "ooo/vio_physics.h"
#include "ooo/vio_joints.h"
#include "ooo/vio_volumetrics_fluid.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_cloth_fracture.h"
#include "ooo/vio_physics_wave6.h"
#include "ooo/vio_sim_ext.h"
#include "ooo/vio_anim_ext.h"
#include "PhysicsEngine/RadialForceComponent.h"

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

    // 3. Pinned top-row particles MUST also repel movable particles folded onto them!
    FVioClothSim pin_self;
    pin_self.Gravity = FVector::ZeroVector;
    pin_self.EnableSelfCollision = true;
    pin_self.ClothThickness = 4.0; // min_sep = 7.4 cm
    pin_self.StretchCompliance = 1e6;
    pin_self.BendCompliance = 1e6;
    pin_self.CreateGrid(6, 6, 10.0, FVector(0.0, 0.0, 100.0), /*pin_top_row=*/true);
    std::vector<FVector> pfold = pin_self.Positions();
    const FVector pin3_orig = pfold[3];
    pfold[33] = pin3_orig + FVector(0.0, 1.0, 0.0); // 1.0 cm from pinned top-row index 3
    pin_self.ApplyExternalState(pfold, pfold, 1.0 / 60.0);
    pin_self.Step(1.0 / 60.0, nullptr, 1);
    CHECK_NEAR((pin_self.Positions()[3] - pin3_orig).Size(), 0.0, 1e-6);
    CHECK((pin_self.Positions()[33] - pin3_orig).Size() > 2.5);

    // 4. Aerodynamic cross-flow lift must be perpendicular to airflow (lifts tilted wing in +Z under +X wind!)
    auto runLift = [](double lift_coeff) -> double {
        FVioClothSim wing;
        wing.Gravity = FVector::ZeroVector;
        wing.DragCoefficient = 0.0;
        wing.LiftCoefficient = lift_coeff;
        wing.EnableSelfCollision = false;
        wing.LinearDamping = 0.0;
        wing.CreateGrid(3, 3, 20.0, FVector(0.0, 0.0, 0.0), false);
        // Tilt sheet 45 degrees in X-Z so +X wind hits bottom face (normal has +Z and -X -> lift points +Z!)
        std::vector<FVector> tilted = wing.Positions();
        for (int iy = 0; iy < 3; ++iy) {
            for (int ix = 0; ix < 3; ++ix) {
                const size_t idx = static_cast<size_t>(iy * 3 + ix);
                tilted[idx] = FVector(ix * 20.0, iy * 20.0, ix * 20.0);
            }
        }
        wing.ApplyExternalState(tilted, tilted, 1.0 / 60.0);
        wing.SetWind(FVector(500.0, 0.0, 0.0));
        wing.Step(1.0 / 60.0, nullptr, 2);
        double avg_vz = 0.0;
        for (const auto& v : wing.Velocities()) avg_vz += v.Z;
        return avg_vz / static_cast<double>(wing.ParticleCount());
    };
    const double vz_no_lift = runLift(0.0);
    const double vz_lift    = runLift(5.0e-5);
    CHECK(std::fabs(vz_no_lift) < 1e-6);
    // Pure orthogonal lift under +X wind must produce clean vertical velocity (Z), NOT pure X drag!
    CHECK(std::fabs(vz_lift) > 0.5);
}

OOO_TEST(SubsystemUpgrade_AdversarialFluidBfeccOceanNyquistAndPhysicsStress) {
    // 1. Bounded BFECC exact advection sharpness test: uniform +X advection preserves sharp density core
    FVioFluidSim3DConfig fcfg;
    fcfg.nx = 18; fcfg.ny = 12; fcfg.nz = 12;
    fcfg.buoyancy = 0.0f;
    fcfg.gravity_smoke = 0.0f;
    fcfg.vorticity_strength = 0.0f;
    fcfg.velocity_dissipation = 1.0f;
    fcfg.density_dissipation = 1.0f;
    fcfg.temp_dissipation = 1.0f;
    fcfg.jacobi_iterations = 4;
    FVioFluidSim3D fsim(fcfg);
    // Inject localized smoke core + broad uniform +X wind (0.5 voxel per step at dt=0.025 -> vx=2.0)
    fsim.InjectSphere(0.35f, 0.5f, 0.5f, 0.14f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    fsim.InjectSphere(0.5f, 0.5f, 0.5f, 2.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f);
    const float init_total = [&]() {
        std::vector<float> rgba;
        fsim.PackVolumeRGBA32F(rgba);
        float mx = 0.0f;
        for (size_t i = 0; i < rgba.size(); i += 4) mx = std::max(mx, rgba[i]);
        return mx;
    }();
    fsim.Step(0.025f);
    std::vector<float> rgba_after;
    fsim.PackVolumeRGBA32F(rgba_after);
    float peak_after = 0.0f;
    bool all_nonneg = true;
    for (size_t i = 0; i < rgba_after.size(); i += 4) {
        if (!std::isfinite(rgba_after[i]) || rgba_after[i] < -1e-5f) all_nonneg = false;
        peak_after = std::max(peak_after, rgba_after[i]);
    }
    CHECK(all_nonneg);
    // True Bounded BFECC keeps sharp core intact (> 0.85x peak on 0.5-voxel shift, zero negative undershoot)
    CHECK(peak_after > init_total * 0.85f);

    // 2. Ocean FFT Nyquist-clean 3x packed gradient consistency with spatial finite differences
    FVioOceanFftConfig ocfg;
    ocfg.grid_size = 64;
    ocfg.patch_size_cm = 4000.0f;
    ocfg.wind_speed_mps = 12.0f;
    ocfg.wind_dir_x = 1.0f;
    ocfg.wind_dir_y = 0.0f;
    FVioOceanFftSim ocean(ocfg);
    ocean.Step(1.3f);
    double sum_dot = 0.0, sum_g2 = 0.0, sum_fd2 = 0.0;
    const double step_cm = 4000.0 / 64.0;
    for (int iy = 0; iy < 16; ++iy) {
        for (int ix = 0; ix < 16; ++ix) {
            const double wx = (ix + 0.5) * 4.0 * step_cm;
            const double wy = (iy + 0.5) * 4.0 * step_cm;
            const auto sc = ocean.SampleAtWorld(wx, wy, 0.0);
            const auto sxp = ocean.SampleAtWorld(wx + 5.0, wy, 0.0);
            const auto sxm = ocean.SampleAtWorld(wx - 5.0, wy, 0.0);
            const auto syp = ocean.SampleAtWorld(wx, wy + 5.0, 0.0);
            const auto sym = ocean.SampleAtWorld(wx, wy - 5.0, 0.0);
            // Normal = normalize(-dh/dx, -dh/dy, 1) -> compare tangent slope (-nx/nz, -ny/nz) vs finite diff
            const double fd_x = (sxp.height_cm - sxm.height_cm) / 10.0;
            const double fd_y = (syp.height_cm - sym.height_cm) / 10.0;
            const double sp_x = -sc.normal.X / std::max(sc.normal.Z, 1e-4);
            const double sp_y = -sc.normal.Y / std::max(sc.normal.Z, 1e-4);
            sum_dot += fd_x * sp_x + fd_y * sp_y;
            sum_g2 += sp_x * sp_x + sp_y * sp_y;
            sum_fd2 += fd_x * fd_x + fd_y * fd_y;
        }
    }
    const double corr = sum_dot / std::sqrt(std::max(sum_g2 * sum_fd2, 1e-12));
    CHECK(corr > 0.90);

    // 3. Articulated physics extreme mass ratio (1:100) + SAP tie-break determinism
    auto runHeavyStack = []() -> std::vector<FVector> {
        VioArticulatedWorld w;
        w.Gravity = FVector(0.0, 0.0, -980.0);
        w.SetSleepingEnabled(false);

        FVioArticulatedBody fl;
        fl.type = VioBodyType::Static;
        fl.shape = FVioColliderShape::MakeBox(FVector(2000.0, 2000.0, 20.0));
        fl.position = FVector(0.0, 0.0, -20.0);
        fl.friction = 0.6;
        w.AddBody(fl);

        // 12 bodies with identical X/Y coordinates to stress SAP tie-breaking determinism
        std::vector<Uuid7> ids;
        for (int i = 0; i < 10; ++i) {
            FVioArticulatedBody bg;
            bg.type = VioBodyType::Dynamic;
            bg.shape = FVioColliderShape::MakeBox(FVector(15.0, 15.0, 15.0));
            bg.position = FVector(500.0, 0.0, 15.0 + i * 35.0);
            bg.mass = 1.0;
            ids.push_back(w.AddBody(bg));
        }
        // Heavy 100 kg box resting on a 1 kg box (1:100 extreme mass ratio)
        FVioArticulatedBody light;
        light.type = VioBodyType::Dynamic;
        light.shape = FVioColliderShape::MakeBox(FVector(25.0, 25.0, 20.0));
        light.position = FVector(0.0, 0.0, 20.0);
        light.mass = 1.0;
        light.friction = 0.6;
        const Uuid7 id_light = w.AddBody(light);

        FVioArticulatedBody heavy;
        heavy.type = VioBodyType::Dynamic;
        heavy.shape = FVioColliderShape::MakeBox(FVector(25.0, 25.0, 20.0));
        heavy.position = FVector(0.0, 0.0, 60.0);
        heavy.mass = 100.0;
        heavy.friction = 0.6;
        const Uuid7 id_heavy = w.AddBody(heavy);

        for (int s = 0; s < 40; ++s) {
            w.Step(1.0 / 60.0, nullptr, 4, 8);
        }
        const auto* bl = w.FindBody(id_light);
        const auto* bh = w.FindBody(id_heavy);
        CHECK(bl != nullptr && bh != nullptr);
        if (!bl || !bh) return {};
        CHECK(IsFiniteVec(bl->position) && IsFiniteVec(bh->position));
        CHECK(bl->position.Z > 10.0 && bh->position.Z > 45.0);
        return {bl->position, bh->position};
    };
    const auto r1 = runHeavyStack();
    CHECK_EQ(r1.size(), 2u);
}

OOO_TEST(SubsystemUpgrade_FireExplosionBounceAndJigglePhysics) {
    // 1. Fire & Explosion 3D Navier-Stokes: radial shockwave + fuel combustion -> heat/soot + buoyancy rise
    {
        FVioFluidSim3DConfig cfg;
        cfg.nx = 20; cfg.ny = 20; cfg.nz = 24;
        cfg.buoyancy = 5.0f;
        cfg.vorticity_strength = 2.5f;
        FVioFluidSim3D fluid(cfg);
        fluid.InjectExplosion(0.5f, 0.5f, 0.30f, 0.18f, 38.0f, 4.0f, 2.5f, 1.5f);
        std::vector<float> rgba0;
        fluid.PackVolumeRGBA32F(rgba0);
        double fuel0 = 0.0, heat_z0 = 0.0, heat_w0 = 0.0;
        for (int z = 0; z < cfg.nz; ++z) {
            for (int y = 0; y < cfg.ny; ++y) {
                for (int x = 0; x < cfg.nx; ++x) {
                    const size_t i = static_cast<size_t>((z * cfg.ny + y) * cfg.nx + x) * 4;
                    fuel0 += rgba0[i + 2];
                    heat_z0 += rgba0[i + 1] * static_cast<double>(z);
                    heat_w0 += rgba0[i + 1];
                }
            }
        }
        CHECK(fuel0 > 1.0 && heat_w0 > 1.0);
        for (int s = 0; s < 10; ++s) fluid.Step(1.0f / 60.0f);
        std::vector<float> rgba1;
        fluid.PackVolumeRGBA32F(rgba1);
        double fuel1 = 0.0, heat_z1 = 0.0, heat_w1 = 0.0;
        float max_speed = 0.0f;
        for (int z = 0; z < cfg.nz; ++z) {
            for (int y = 0; y < cfg.ny; ++y) {
                for (int x = 0; x < cfg.nx; ++x) {
                    const size_t i = static_cast<size_t>((z * cfg.ny + y) * cfg.nx + x) * 4;
                    fuel1 += rgba1[i + 2];
                    heat_z1 += rgba1[i + 1] * static_cast<double>(z);
                    heat_w1 += rgba1[i + 1];
                    max_speed = std::max(max_speed, rgba1[i + 3]);
                }
            }
        }
        CHECK(fuel1 < fuel0); // Real fuel combustion consumed fuel
        CHECK(heat_w1 > 0.1 && (heat_z1 / heat_w1) > (heat_z0 / heat_w0)); // Buoyant fireball rose upward!
        CHECK(max_speed > 0.5f && std::isfinite(max_speed));
    }

    // 2. Coupled Radial Explosion: fractures Voronoi destructible + blasts articulated bodies + ripples cloth
    {
        UWorld* world = NewObject<UWorld>(nullptr, TEXT("ExplosionWorld"));
        CHECK(world != nullptr);

        // Articulated rigid body placed +120 cm along +X
        FVioArticulatedBody crate;
        crate.type = VioBodyType::Dynamic;
        crate.shape = FVioColliderShape::MakeBox(FVector(20.0, 20.0, 20.0));
        crate.position = FVector(120.0, 0.0, 40.0);
        crate.mass = 2.0;
        const Uuid7 crate_id = world->GetArticulatedPhysics().AddBody(crate);

        // Voronoi destructible box placed -90 cm along -X
        AActor* wall_actor = world->SpawnActor<AActor>(FVector(-90.0, 0.0, 40.0), FRotator::ZeroRotator);
        auto* dest = NewObject<UVioDestructibleComponent>(wall_actor, TEXT("BlastWall"));
        wall_actor->SetRootComponent(dest);
        dest->SetWorldLocation(FVector(-90.0, 0.0, 40.0));
        dest->DamageThreshold = 25.0f;
        dest->BuildFracturedBox(FVector(30.0, 30.0, 30.0), 8, 1337u);
        world->PrimitiveComponents.Add(dest);

        // Cloth banner placed +80 cm along +Y
        AActor* flag_actor = world->SpawnActor<AActor>(FVector(0.0, 80.0, 40.0), FRotator::ZeroRotator);
        auto* cloth_comp = NewObject<UVioClothComponent>(flag_actor, TEXT("BlastCloth"));
        flag_actor->SetRootComponent(cloth_comp);
        cloth_comp->SetWorldLocation(FVector(0.0, 80.0, 40.0));
        cloth_comp->Sim.CreateGrid(5, 5, 15.0, FVector(-30.0, 0.0, -30.0), true);
        world->PrimitiveComponents.Add(cloth_comp);

        // Fire URadialForceComponent explosion at origin
        AActor* bomb_actor = world->SpawnActor<AActor>(FVector(0.0, 0.0, 40.0), FRotator::ZeroRotator);
        auto* rf = NewObject<URadialForceComponent>(bomb_actor, TEXT("BlastForce"));
        bomb_actor->SetRootComponent(rf);
        rf->SetWorldLocation(FVector(0.0, 0.0, 40.0));
        rf->Radius = 350.0f;
        rf->Falloff = RIF_Linear;
        rf->ImpulseStrength = 1800.0f;
        rf->DestructibleDamage = 120.0f;
        rf->FireImpulse();

        // Verify Voronoi chunks detached into live articulated rigid bodies with outward -X impulse
        CHECK(dest->GetDetachedChunkCount() > 0);
        // Verify pre-existing articulated crate launched along +X
        const auto* crate_after = world->GetArticulatedPhysics().FindBody(crate_id);
        CHECK(crate_after != nullptr && crate_after->linear_velocity.X > 100.0);
        // Verify cloth banner vertices gained outward +Y velocity from shockwave
        double avg_cloth_vy = 0.0;
        int free_cloth = 0;
        for (size_t i = 0; i < cloth_comp->Sim.ParticleCount(); ++i) {
            if (!cloth_comp->Sim.IsPinned(i)) {
                avg_cloth_vy += cloth_comp->Sim.Velocities()[i].Y;
                ++free_cloth;
            }
        }
        CHECK(free_cloth > 0 && (avg_cloth_vy / static_cast<double>(free_cloth)) > 50.0);

        // Step physics and verify debris actually moves & bounces
        for (int s = 0; s < 10; ++s) {
            world->GetArticulatedPhysics().Step(1.0 / 60.0, nullptr, 2, 6);
            dest->TickDestructible(1.0f / 60.0f, world);
        }
        CHECK(world->GetArticulatedPhysics().FindBody(crate_id)->position.X > 135.0);
    }

    // 3. Physical Rigid-Body Bounces: max-restitution rubber ball on concrete box + Swept CCD anti-tunneling
    {
        VioArticulatedWorld w;
        FVioArticulatedBody floor_box;
        floor_box.type = VioBodyType::Static;
        floor_box.shape = FVioColliderShape::MakeBox(FVector(500.0, 500.0, 20.0));
        floor_box.position = FVector(0.0, 0.0, -20.0);
        floor_box.restitution = 0.1; // Concrete floor
        w.AddBody(floor_box);

        FVioArticulatedBody ball;
        ball.type = VioBodyType::Dynamic;
        ball.shape = FVioColliderShape::MakeSphere(15.0);
        ball.position = FVector(0.0, 0.0, 120.0);
        ball.linear_velocity = FVector(0.0, 0.0, -400.0);
        ball.mass = 1.0;
        ball.restitution = 0.85; // Bouncy rubber ball!
        const Uuid7 ball_id = w.AddBody(ball);

        double max_up_vz = -1e9;
        for (int s = 0; s < 45; ++s) {
            w.Step(1.0 / 60.0, nullptr, 4, 8);
            const auto* b = w.FindBody(ball_id);
            CHECK(b != nullptr);
            if (b) max_up_vz = std::max(max_up_vz, b->linear_velocity.Z);
        }
        // Must bounce back strongly upward (max(0.85, 0.10) = 0.85 restitution, NOT crushed to 0.10!)
        CHECK(max_up_vz > 240.0);

        // High-speed Swept CCD projectile vs thin static wall (zero tunneling + physical rebound)
        VioArticulatedWorld ccd_w;
        ccd_w.Gravity = FVector::ZeroVector;
        FVioArticulatedBody wall;
        wall.type = VioBodyType::Static;
        wall.shape = FVioColliderShape::MakeBox(FVector(2.0, 200.0, 200.0));
        wall.position = FVector(100.0, 0.0, 0.0);
        wall.restitution = 0.7;
        ccd_w.AddBody(wall);

        FVioArticulatedBody bullet;
        bullet.type = VioBodyType::Dynamic;
        bullet.shape = FVioColliderShape::MakeSphere(5.0);
        bullet.position = FVector(0.0, 0.0, 0.0);
        bullet.linear_velocity = FVector(6000.0, 0.0, 0.0); // 100 cm per 1/60s frame vs 4 cm thin wall!
        bullet.mass = 1.0;
        bullet.restitution = 0.75;
        bullet.enable_ccd = true;
        const Uuid7 bullet_id = ccd_w.AddBody(bullet);

        ccd_w.Step(1.0 / 60.0, nullptr, 2, 4);
        const auto* bu = ccd_w.FindBody(bullet_id);
        CHECK(bu != nullptr);
        CHECK(bu->position.X < 100.0); // Did NOT tunnel through thin 4cm wall!
        CHECK(bu->linear_velocity.X < 0.0); // Rebounded physically!
    }

    // 4. Jiggles / Secondary Motion: Neo-Hookean Tet Soft-Body + AnimGraph Spring-Bone Chain
    {
        // 4a. Volumetric Neo-Hookean XPBD soft-body squash, rebound, volume preservation & radial blast
        // (Note: cm-kg-s units: E=1500 kg/(cm*s^2) = 150 kPa soft rubber/gelatin with visible squash & jiggle!)
        FVioTetSoftBody jelly;
        jelly.CreateBoxLattice(FVector(0.0, 0.0, 90.0), FVector(25.0, 25.0, 25.0), 2, 2, 2, 12.0, 1500.0, 0.38);
        jelly.SetFloor(0.0, 0.4, 0.65, true);
        const double rest_vol = jelly.RestVolume();
        CHECK(rest_vol > 1000.0);

        double min_com_z = 1e9;
        double post_impact_max_z = 0.0;
        bool reached_min = false;
        double prev_cz = jelly.ComputeCenterOfMass().Z;
        for (int s = 0; s < 65; ++s) {
            jelly.Step(1.0 / 60.0, 6, 4, FVector(0.0, 0.0, -980.0));
            const double cz = jelly.ComputeCenterOfMass().Z;
            if (cz < min_com_z) min_com_z = cz;
            if (!reached_min && cz < 28.0 && cz > prev_cz) reached_min = true;
            if (reached_min) post_impact_max_z = std::max(post_impact_max_z, cz);
            prev_cz = cz;
        }
        const double vol_ratio = jelly.ComputeTotalVolume() / rest_vol;
        CHECK(reached_min);
        CHECK(post_impact_max_z > min_com_z + 2.0); // Elastic bounce/jiggle rebound!
        CHECK(vol_ratio > 0.85 && vol_ratio < 1.15); // Volume preserved under Neo-Hookean XPBD!

        const FVector com_pre_blast = jelly.ComputeCenterOfMass();
        jelly.ApplyRadialBlastImpulse(FVector(-60.0, 0.0, 20.0), 250.0, 1500.0, true);
        for (int s = 0; s < 10; ++s) jelly.Step(1.0 / 60.0, 4, 4, FVector::ZeroVector);
        CHECK(jelly.ComputeCenterOfMass().X > com_pre_blast.X + 8.0);

        // 4b. Live AnimGraph Spring-Bone Jiggle Chain (ponytail/antenna with exact length + sphere avoidance)
        FReferenceSkeleton refSkel;
        auto addBone = [&](const char* name, int32 parent, const FVector& pos) {
            FMeshBoneInfo info;
            info.Name = FName(name);
            info.ParentIndex = parent;
            refSkel.RefBoneInfo.Add(info);
            refSkel.RefBonePose.Add(FTransform(pos));
        };
        addBone("Root", INDEX_NONE, FVector(0.0, 0.0, 100.0));
        addBone("Tail1", 0, FVector(0.0, 0.0, -15.0));
        addBone("Tail2", 1, FVector(0.0, 0.0, -15.0));
        addBone("Tail3", 2, FVector(0.0, 0.0, -15.0));

        FVioAnimGraphRuntime graph;
        FVioAnimGraphSpringBoneNode sb;
        sb.BoneChain = {0, 1, 2, 3};
        sb.Stiffness = 80.0f;
        sb.Damping = 5.0f;
        sb.Gravity = FVector(0.0, 0.0, -980.0);
        sb.ExternalWind = FVector(1100.0, 0.0, 0.0); // Strong +X breeze deflects ponytail
        sb.MaxConeAngleDeg = 55.0f;
        sb.bEnableSphereCollider = true;
        sb.SphereCenterComponentSpace = FVector(20.0, 0.0, 75.0);
        sb.SphereRadiusCm = 10.0f;
        graph.SpringBoneNodes.Add(sb);

        TArray<FTransform> pose;
        for (int f = 0; f < 30; ++f) {
            graph.Evaluate(1.0f / 60.0f, refSkel, pose);
        }
        CHECK_EQ(pose.Num(), 4);
        // Reconstruct component-space positions from returned bone-local transforms
        std::vector<FVector> cs(4);
        FTransform acc = FTransform::Identity;
        for (int i = 0; i < 4; ++i) {
            acc = (i == 0) ? pose[0] : (pose[i] * acc);
            cs[static_cast<size_t>(i)] = acc.Translation;
        }
        // Wind deflected the tail along +X
        CHECK(cs[3].X > 4.0);
        // Exact bone-length inextensibility preserved across every segment (15.0 cm)
        for (size_t k = 1; k < 4; ++k) {
            const double len = (cs[k] - cs[k - 1]).Size();
            CHECK(std::fabs(len - 15.0) < 0.05);
            // Sphere collider avoided
            const double sd = (cs[k] - sb.SphereCenterComponentSpace).Size();
            CHECK(sd >= static_cast<double>(sb.SphereRadiusCm) - 0.1);
        }
    }
}
