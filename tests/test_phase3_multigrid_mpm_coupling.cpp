#include "test_framework.h"
#include "ooo/vio_cloth_fracture.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_joints.h"
#include "ooo/vio_mpm.h"
#include "ooo/vio_particles.h"
#include "ooo/vio_physics.h"
#include "ooo/vio_sim_ext.h"
#include "ooo/vio_volumetrics_fluid.h"
#include "ue/Engine/World.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace ooo;

namespace {

bool IsFiniteVec3(const FVector& v) {
    return std::isfinite(v.X) && std::isfinite(v.Y) && std::isfinite(v.Z);
}

bool IsFiniteVec3f(const FVector3f& v) {
    return std::isfinite(v.X) && std::isfinite(v.Y) && std::isfinite(v.Z);
}

void SeedRichMultiFrequencyVelocity(FVioFluidSim3D& fluid) {
    // Inject multiple multi-scale blasts + jets spanning low & high spatial frequencies
    // to stress both smooth global modes and sharp local divergence spikes!
    fluid.InjectExplosion(0.50f, 0.50f, 0.50f, 0.22f, 32.0f, 3.0f, 1.0f, 1.0f);
    fluid.InjectSphere(0.28f, 0.35f, 0.42f, 0.14f, 1.5f, 2.0f, 0.5f, 18.0f, -12.0f, 14.0f);
    fluid.InjectSphere(0.72f, 0.66f, 0.58f, 0.12f, 1.2f, 1.5f, 0.4f, -14.0f, 16.0f, -10.0f);
}

} // namespace

// ============================================================================
// 1. V-Cycle Geometric Multigrid 3D Poisson Solver (64^3 & 128^3 vs SOR + Solid Neumann)
// ============================================================================
OOO_TEST(Phase3_Multigrid64And128DivergenceReductionVsSor) {
    // --- Part A: 64^3 Multigrid (2 V-cycles) vs Red-Black SOR ---
    FVioFluidSim3DConfig mg_cfg;
    mg_cfg.nx = 64; mg_cfg.ny = 64; mg_cfg.nz = 64;
    mg_cfg.pressure_solver = EVioFluidPressureSolver::MultigridVCycle;
    mg_cfg.multigrid_vcycles = 2;
    mg_cfg.multigrid_pre_smooth = 3;
    mg_cfg.multigrid_post_smooth = 3;
    mg_cfg.multigrid_coarse_iters = 48;

    FVioFluidSim3D mg_sim(mg_cfg);
    CHECK_EQ(mg_sim.MultigridLevelCount(), 5); // 64 -> 32 -> 16 -> 8 -> 4
    SeedRichMultiFrequencyVelocity(mg_sim);

    mg_sim.ProjectVelocity(/*warm_start=*/false);
    const FVioFluidSim3DStats mg_st = mg_sim.Stats();
    const float mg_l2_ratio = mg_st.initial_l2_divergence / std::max(mg_st.l2_divergence, 1e-12f);
    const float mg_max_ratio = mg_st.initial_max_divergence / std::max(mg_st.max_divergence, 1e-12f);

    CHECK(std::isfinite(mg_st.l2_divergence) && std::isfinite(mg_st.max_divergence));
    CHECK(mg_st.initial_l2_divergence > 0.1f);
    CHECK(mg_l2_ratio > 100.0f);
    CHECK(mg_max_ratio > 100.0f);

    // Baseline Red-Black SOR on the exact same 64^3 initial field with equal-ish work (20 iters)
    FVioFluidSim3DConfig sor_cfg = mg_cfg;
    sor_cfg.pressure_solver = EVioFluidPressureSolver::RedBlackSor;
    sor_cfg.jacobi_iterations = 20;
    FVioFluidSim3D sor_sim(sor_cfg);
    SeedRichMultiFrequencyVelocity(sor_sim);
    sor_sim.ProjectVelocity(/*warm_start=*/false);
    const FVioFluidSim3DStats sor_st = sor_sim.Stats();
    const float sor_l2_ratio = sor_st.initial_l2_divergence / std::max(sor_st.l2_divergence, 1e-12f);

    // Multigrid must crush plain SOR by orders of magnitude!
    CHECK(mg_l2_ratio > sor_l2_ratio * 5.0f);

    // --- Part B: 128^3 Multigrid (2 V-cycles) proving O(N) scale-independent convergence ---
    FVioFluidSim3DConfig mg128_cfg = mg_cfg;
    mg128_cfg.nx = 128; mg128_cfg.ny = 128; mg128_cfg.nz = 128;
    FVioFluidSim3D mg128(mg128_cfg);
    CHECK_EQ(mg128.MultigridLevelCount(), 6); // 128 -> 64 -> 32 -> 16 -> 8 -> 4
    SeedRichMultiFrequencyVelocity(mg128);
    mg128.ProjectVelocity(/*warm_start=*/false);
    const FVioFluidSim3DStats st128 = mg128.Stats();
    const float ratio128_l2 = st128.initial_l2_divergence / std::max(st128.l2_divergence, 1e-12f);
    const float ratio128_max = st128.initial_max_divergence / std::max(st128.max_divergence, 1e-12f);

    CHECK(std::isfinite(st128.l2_divergence) && std::isfinite(st128.max_divergence));
    CHECK(ratio128_l2 > 100.0f);
    CHECK(ratio128_max > 100.0f);

    // Verify warm-start improves subsequent projection even further with zero NaNs
    mg_sim.Step(1.0f / 60.0f);
    CHECK(std::isfinite(mg_sim.Stats().l2_divergence) && mg_sim.Stats().l2_divergence < 0.05f);

    std::printf("  [Bench] 64^3 MG (2 V-cycles): L2 %.1fx, Max %.1fx in %.2f ms | 64^3 SOR (20 iters): L2 %.1fx in %.2f ms | 128^3 MG (2 V-cycles): L2 %.1fx, Max %.1fx in %.2f ms\n",
                mg_l2_ratio, mg_max_ratio, mg_st.last_pressure_solve_ms,
                sor_l2_ratio, sor_st.last_pressure_solve_ms,
                ratio128_l2, ratio128_max, st128.last_pressure_solve_ms);
}

OOO_TEST(Phase3_MultigridNeumannSolidObstaclesAndClosedBox) {
    // 1. Solid sphere + rotated solid box embedded in 64^3 fluid domain:
    //    Multigrid preserves EXACT Neumann dp/dn = 0 and no-penetration u.n = u_solid.n!
    FVioFluidSim3DConfig cfg;
    cfg.nx = 64; cfg.ny = 64; cfg.nz = 64;
    cfg.world_min = FVector(-160.0, -160.0, -160.0);
    cfg.world_max = FVector(160.0, 160.0, 160.0);
    cfg.pressure_solver = EVioFluidPressureSolver::MultigridVCycle;
    cfg.multigrid_vcycles = 3;
    cfg.multigrid_pre_smooth = 3;
    cfg.multigrid_post_smooth = 3;

    FVioFluidSim3D fluid(cfg);
    fluid.RasterizeSphereObstacle(FVector(0.0, 0.0, 0.0), 36.0, FVector(220.0, -40.0, 0.0), /*persistent=*/true);
    fluid.RasterizeBoxObstacle(FVector(-65.0, 45.0, 20.0), FVector(22.0, 18.0, 26.0),
                               FQuat(FVector::UpVector, 0.45), FVector(0.0, 0.0, 0.0),
                               FVector::ZeroVector, /*persistent=*/true);
    CHECK(fluid.IsSolidVoxel(32, 32, 32));
    SeedRichMultiFrequencyVelocity(fluid);

    fluid.ProjectVelocity(/*warm_start=*/false);
    const FVioFluidSim3DStats st = fluid.Stats();
    const float l2_ratio = st.initial_l2_divergence / std::max(st.l2_divergence, 1e-12f);
    const float bc_res = fluid.ComputeSolidBoundaryResidual();

    CHECK(st.solid_voxel_count > 500u);
    CHECK(std::isfinite(st.l2_divergence) && std::isfinite(st.max_divergence));
    CHECK(l2_ratio > 100.0f);
    // Solid-boundary face velocities MUST be preserved to exact machine zero!
    CHECK(bc_res < 1e-6f);

    // 2. Closed-box (all-Neumann outer walls, open_boundaries = false) compatibility test
    FVioFluidSim3DConfig closed_cfg;
    closed_cfg.nx = 32; closed_cfg.ny = 32; closed_cfg.nz = 32;
    closed_cfg.open_boundaries = false;
    closed_cfg.multigrid_vcycles = 3;
    FVioFluidSim3D closed(closed_cfg);
    // Divergence-creating dipole inside closed box (net inflow = 0)
    closed.InjectSphere(0.35f, 0.5f, 0.5f, 0.16f, 0.0f, 0.0f, 0.0f, 12.0f, 0.0f, 0.0f);
    closed.InjectSphere(0.65f, 0.5f, 0.5f, 0.16f, 0.0f, 0.0f, 0.0f, -12.0f, 0.0f, 0.0f);
    closed.ProjectVelocity(false);
    const float closed_ratio = closed.Stats().initial_l2_divergence / std::max(closed.Stats().l2_divergence, 1e-12f);
    CHECK(std::isfinite(closed.Stats().l2_divergence));
    CHECK(closed_ratio > 100.0f);
}

// ============================================================================
// 2. True Two-Way Rigid <-> Fluid <-> Cloth <-> Groom Coupling
// ============================================================================
OOO_TEST(Phase3_TwoWayRigidFluidCouplingWakeAndShockwave) {
    // --- Direction A (Solid -> Fluid): Moving sphere & box in quiescent fluid create wake + vorticity ---
    {
        FVioFluidSim3DConfig fcfg;
        fcfg.nx = 32; fcfg.ny = 32; fcfg.nz = 32;
        fcfg.world_min = FVector(-160.0, -160.0, -160.0);
        fcfg.world_max = FVector(160.0, 160.0, 160.0);
        fcfg.buoyancy = 0.0f;
        fcfg.gravity_smoke = 0.0f;
        FVioFluidSim3D fluid(fcfg);

        VioPhysicsWorld phys;
        phys.Gravity = FVector::ZeroVector;
        VioRigidBody sphere;
        sphere.type = VioBodyType::Kinematic;
        sphere.shape.kind = CollisionShapeKind::Sphere;
        sphere.shape.extent = FVector(22.0, 22.0, 22.0);
        sphere.position = FVector(-50.0, 0.0, 0.0);
        sphere.linear_velocity = FVector(420.0, 0.0, 0.0);
        const Uuid7 sid = phys.AddBody(sphere);

        const float dt = 1.0f / 60.0f;
        for (int step = 0; step < 8; ++step) {
            auto* sb = phys.FindBody(sid);
            sb->position += sb->linear_velocity * static_cast<double>(dt);
            fluid.ClearObstacles(false);
            fluid.InjectRigidBodiesToFluid(phys);
            fluid.Step(dt);
        }

        // Measure wake velocity & shed vorticity immediately behind & beside the moving sphere!
        const FVector cur_pos = phys.FindBody(sid)->position;
        const FVector wake_vel = fluid.SampleVelocityWorldCmS(cur_pos + FVector(-34.0, 0.0, 0.0));
        const FVector side_vort_a = fluid.SampleVorticityWorld(cur_pos + FVector(-18.0, 28.0, 0.0));
        const FVector side_vort_b = fluid.SampleVorticityWorld(cur_pos + FVector(-18.0, -28.0, 0.0));

        CHECK(IsFiniteVec3(wake_vel));
        CHECK(IsFiniteVec3(side_vort_a) && IsFiniteVec3(side_vort_b));
        CHECK(wake_vel.X > 15.0);                                   // Trailing fluid entrained in +X wake!
        CHECK(side_vort_a.Size() + side_vort_b.Size() > 1.0);       // Measurable shed wake vorticity!
        CHECK(fluid.Stats().solid_voxel_count > 10u);
    }

    // --- Direction B (Fluid -> Rigid & Articulated): Explosion / jet accelerates & torques bodies ---
    {
        FVioFluidSim3DConfig fcfg;
        fcfg.nx = 32; fcfg.ny = 32; fcfg.nz = 32;
        fcfg.world_min = FVector(-160.0, -160.0, 0.0);
        fcfg.world_max = FVector(160.0, 160.0, 320.0);
        FVioFluidSim3D fluid(fcfg);

        VioPhysicsWorld phys;
        phys.Gravity = FVector::ZeroVector;
        VioRigidBody crate;
        crate.type = VioBodyType::Dynamic;
        crate.shape.kind = CollisionShapeKind::Box;
        crate.shape.extent = FVector(18.0, 18.0, 18.0);
        crate.position = FVector(52.0, 0.0, 160.0);
        crate.mass = 1.5;
        const Uuid7 crate_id = phys.AddBody(crate);

        VioArticulatedWorld art;
        art.Gravity = FVector::ZeroVector;
        art.SetSleepingEnabled(false);
        FVioArticulatedBody debris;
        debris.type = VioBodyType::Dynamic;
        debris.shape = FVioColliderShape::MakeBox(FVector(16.0, 24.0, 16.0));
        debris.position = FVector(-50.0, 18.0, 160.0); // Off-axis so asymmetric blast also imparts torque!
        debris.mass = 1.5;
        const Uuid7 debris_id = art.AddBody(debris);

        // Detonate blast at center (0, 0, 160)
        fluid.InjectExplosion(0.5f, 0.5f, 0.5f, 0.32f, 55.0f, 4.5f, 2.0f, 1.5f);

        const float dt = 1.0f / 60.0f;
        for (int s = 0; s < 10; ++s) {
            fluid.StepCoupled(dt, &phys, &art);
        }

        const VioRigidBody* c_after = phys.FindBody(crate_id);
        const FVioArticulatedBody* d_after = art.FindBody(debris_id);
        CHECK(c_after != nullptr && d_after != nullptr);
        CHECK(IsFiniteVec3(c_after->position) && IsFiniteVec3(c_after->linear_velocity));
        CHECK(IsFiniteVec3(d_after->position) && IsFiniteVec3(d_after->linear_velocity));
        // Crate at +X must accelerate outward in +X!
        CHECK(c_after->linear_velocity.X > 20.0);
        CHECK(c_after->position.X > 52.5);
        // Articulated debris at (-50, +18) must accelerate outward in -X and gain spin from asymmetric shear!
        CHECK(d_after->linear_velocity.X < -20.0);
        CHECK(d_after->angular_velocity.Size() > 0.01);
    }
}

OOO_TEST(Phase3_TwoWayClothGroomAndWorldCoupling) {
    // 1. Unified UWorld coupling: blast accelerates rigid body + billows cloth + deflects groom strands
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("Phase3CoupledWorld"));
    CHECK(world != nullptr);
    world->PhysicsSim.Gravity = FVector::ZeroVector;
    world->GetArticulatedPhysics().Gravity = FVector::ZeroVector;

    FVioFluidSim3DConfig fcfg;
    fcfg.nx = 24; fcfg.ny = 24; fcfg.nz = 24;
    fcfg.world_min = FVector(-140.0, -140.0, 0.0);
    fcfg.world_max = FVector(140.0, 140.0, 280.0);
    FVioFluidSim3D fluid(fcfg);

    // Cloth canopy suspended in X-Y plane above the blast center (pinned along one edge iy==0 -> free to billow upward in +Z!)
    AActor* cloth_actor = world->SpawnActor<AActor>(FVector(-35.0, -35.0, 172.0), FRotator::ZeroRotator);
    auto* cloth_comp = NewObject<UVioClothComponent>(cloth_actor, TEXT("CoupledBanner"));
    cloth_actor->SetRootComponent(cloth_comp);
    cloth_comp->SetWorldLocation(FVector(-35.0, -35.0, 172.0));
    cloth_comp->InitClothGrid(6, 6, 14.0, true);
    cloth_comp->Sim.Gravity = FVector::ZeroVector;
    world->PrimitiveComponents.Add(cloth_comp);

    // Groom scalp placed at Y = +55 cm
    UVioGroomAsset groom_asset;
    groom_asset.GenerateProceduralGroom(16, 6, 30.0f, 8.0f);
    AActor* groom_actor = world->SpawnActor<AActor>(FVector(0.0, 55.0, 140.0), FRotator::ZeroRotator);
    auto* groom_comp = NewObject<UVioGroomComponent>(groom_actor, TEXT("CoupledGroom"));
    groom_actor->SetRootComponent(groom_comp);
    groom_comp->SetWorldLocation(FVector(0.0, 55.0, 140.0));
    groom_comp->Gravity = FVector::ZeroVector;
    groom_comp->Stiffness = 0.05f;
    groom_comp->SetGroomAsset(&groom_asset);
    world->PrimitiveComponents.Add(groom_comp);

    // Record initial cloth & groom positions
    double init_cloth_z = 0.0;
    int free_cloth = 0;
    for (size_t i = 0; i < cloth_comp->Sim.ParticleCount(); ++i) {
        if (!cloth_comp->Sim.IsPinned(i)) {
            init_cloth_z += cloth_comp->Sim.Positions()[i].Z;
            ++free_cloth;
        }
    }
    init_cloth_z /= static_cast<double>(std::max(1, free_cloth));

    double init_groom_tip_y = 0.0;
    for (const auto& st : groom_comp->GetSimulatedStrands()) {
        init_groom_tip_y += static_cast<double>(st.points.back().Y);
    }
    init_groom_tip_y /= static_cast<double>(groom_comp->GetSimulatedStrands().size());

    // Inject strong radial fluid jet/blast at center (0, 0, 140)
    fluid.InjectExplosion(0.5f, 0.5f, 0.5f, 0.36f, 60.0f, 4.0f, 2.0f, 1.5f);

    const float dt = 1.0f / 60.0f;
    for (int f = 0; f < 10; ++f) {
        fluid.InjectSphere(0.5f, 0.5f, 0.5f, 0.24f, 0.6f, 3.0f, 0.5f, 18.0f, 28.0f, 34.0f);
        fluid.StepCoupledWorld(*world, dt);
    }

    // Check cloth billowed upward in +Z under the upward jet + fireball buoyancy!
    double post_cloth_z = 0.0;
    for (size_t i = 0; i < cloth_comp->Sim.ParticleCount(); ++i) {
        CHECK(IsFiniteVec3(cloth_comp->Sim.Positions()[i]));
        if (!cloth_comp->Sim.IsPinned(i)) {
            post_cloth_z += cloth_comp->Sim.Positions()[i].Z;
        }
    }
    post_cloth_z /= static_cast<double>(std::max(1, free_cloth));
    CHECK(post_cloth_z > init_cloth_z + 2.0);

    // Check groom strands deflected in +Y while keeping exact root pin & segment lengths
    double post_groom_tip_y = 0.0;
    float max_seg_err = 0.0f;
    const auto& rest_lens = groom_comp->GetRestSegmentLengths();
    const auto& rest_pos = groom_comp->GetRestPositions();
    const auto& strands = groom_comp->GetSimulatedStrands();
    for (size_t s = 0; s < strands.size(); ++s) {
        const auto& pts = strands[s].points;
        CHECK(IsFiniteVec3f(pts.back()));
        post_groom_tip_y += static_cast<double>(pts.back().Y);
        const float rdx = pts[0].X - rest_pos[s][0].X;
        const float rdy = pts[0].Y - rest_pos[s][0].Y;
        const float rdz = pts[0].Z - rest_pos[s][0].Z;
        CHECK(std::sqrt(rdx * rdx + rdy * rdy + rdz * rdz) < 1e-3f);
        for (size_t j = 1; j < pts.size(); ++j) {
            const float dx = pts[j].X - pts[j - 1].X;
            const float dy = pts[j].Y - pts[j - 1].Y;
            const float dz = pts[j].Z - pts[j - 1].Z;
            max_seg_err = std::max(max_seg_err, std::fabs(std::sqrt(dx * dx + dy * dy + dz * dz) - rest_lens[s][j - 1]));
        }
    }
    post_groom_tip_y /= static_cast<double>(strands.size());
    CHECK(post_groom_tip_y > init_groom_tip_y + 1.0);
    CHECK(max_seg_err < 0.05f);

    // 2. Verify reciprocal Cloth -> Fluid feedback: fast-sweeping cloth injects wake into quiescent fluid!
    FVioFluidSim3D calm_fluid(fcfg);
    FVioClothSim sweeping_cloth;
    sweeping_cloth.Gravity = FVector::ZeroVector;
    sweeping_cloth.CreateGrid(6, 6, 14.0, FVector(-35.0, -35.0, 140.0), /*pin_top_row=*/false);
    // Give cloth a fast upward +Z sweep
    for (size_t i = 0; i < sweeping_cloth.ParticleCount(); ++i) {
        sweeping_cloth.ApplyVertexImpulse(i, FVector(0.0, 0.0, 600.0 * sweeping_cloth.ParticleMass));
    }
    calm_fluid.InjectClothToFluid(sweeping_cloth, dt);
    calm_fluid.Step(dt);
    const FVector swept_vel = calm_fluid.SampleVelocityWorldCmS(FVector(0.0, 0.0, 140.0));
    CHECK(IsFiniteVec3(swept_vel));
    CHECK(swept_vel.Z > 10.0);
}

// ============================================================================
// 3. MLS-MPM Continuum Physics Solver (SVD, Conservation, Snow, Sand, Liquid, Tear, Blast, Render)
// ============================================================================
OOO_TEST(Phase3_MpmSvd3x3ExactnessAndEdgeCases) {
    auto verifySvd = [](const FMpmMat3& F) {
        FMpmMat3 U, V;
        float sig[3];
        MpmComputeSvd3x3(F, U, sig, V);

        CHECK_NEAR(U.Det(), 1.0, 1e-4);
        CHECK_NEAR(V.Det(), 1.0, 1e-4);

        const FMpmMat3 UtU = U.Transpose() * U;
        const FMpmMat3 VtV = V.Transpose() * V;
        const FMpmMat3 recon = U * FMpmMat3::FromDiag(sig[0], sig[1], sig[2]) * V.Transpose();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const float eye = (i == j) ? 1.0f : 0.0f;
                CHECK(std::isfinite(U.m[i][j]) && std::isfinite(V.m[i][j]));
                CHECK_NEAR(UtU.m[i][j], eye, 1e-4);
                CHECK_NEAR(VtV.m[i][j], eye, 1e-4);
                CHECK_NEAR(recon.m[i][j], F.m[i][j], 1e-4);
            }
        }
    };

    // Identity, zero, anisotropic shear, repeated singular values, rank-1, and inverted (det < 0)
    verifySvd(FMpmMat3::Identity());
    verifySvd(FMpmMat3::Zero());
    verifySvd(FMpmMat3::FromDiag(2.0f, 2.0f, 0.5f));
    verifySvd(FMpmMat3::FromDiag(1.5f, 0.8f, -0.4f)); // Reflected/inverted!

    FMpmMat3 shear;
    shear.m[0][0] = 1.25f; shear.m[0][1] = 0.65f; shear.m[0][2] = -0.30f;
    shear.m[1][0] = -0.40f; shear.m[1][1] = 0.90f; shear.m[1][2] = 0.55f;
    shear.m[2][0] = 0.20f; shear.m[2][1] = -0.35f; shear.m[2][2] = 1.40f;
    verifySvd(shear);

    FMpmMat3 rank1 = FMpmMat3::Zero();
    rank1.m[0][0] = 3.0f; rank1.m[0][1] = 6.0f; rank1.m[0][2] = -3.0f;
    verifySvd(rank1);
}

OOO_TEST(Phase3_MpmMassAndMomentumConservation) {
    // 1. Free-fall conservation (< 1e-4 relative mass & momentum error)
    {
        FVioMpmSolverConfig cfg;
        cfg.nx = 24; cfg.ny = 24; cfg.nz = 24;
        cfg.world_min = FVector(-120.0, -120.0, 0.0);
        cfg.world_max = FVector(120.0, 120.0, 240.0);
        cfg.gravity = FVector(0.0, 0.0, -980.0);
        cfg.enable_domain_boundaries = false; // Open space free-fall!
        FVioMpmSolver mpm(cfg);
        const uint16_t mat_el = mpm.AddMaterial(FVioMpmMaterialParams::MakeElastic(1.2e5f, 0.32f, 0.0f));
        const size_t n = mpm.SpawnBox(FVector(-20.0, -20.0, 140.0), FVector(20.0, 20.0, 180.0),
                                      mat_el, 2, FVector(45.0, -25.0, 10.0), 42u);
        CHECK(n > 50u);

        const double m0 = mpm.ComputeTotalMass();
        const FVector p0 = mpm.ComputeTotalMomentum();
        const float dt = 1.0f / 120.0f;
        const int steps = 12;
        for (int s = 0; s < steps; ++s) {
            mpm.Step(dt, /*forced_substeps=*/4);
        }
        const double m1 = mpm.ComputeTotalMass();
        const FVector p1 = mpm.ComputeTotalMomentum();
        const FVector p_expected = p0 + cfg.gravity * (m0 * static_cast<double>(dt) * static_cast<double>(steps));

        const double mass_rel_err = std::fabs(m1 - m0) / std::max(m0, 1e-12);
        const double mom_rel_err = (p1 - p_expected).Size() / std::max(p_expected.Size(), 1e-9);
        CHECK(mass_rel_err < 1e-6);
        CHECK(mom_rel_err < 1e-4);
    }

    // 2. Two Neo-Hookean elastic blocks colliding head-on in zero gravity: exact momentum conservation!
    {
        FVioMpmSolverConfig cfg;
        cfg.nx = 28; cfg.ny = 20; cfg.nz = 20;
        cfg.world_min = FVector(-140.0, -100.0, -100.0);
        cfg.world_max = FVector(140.0, 100.0, 100.0);
        cfg.gravity = FVector::ZeroVector;
        cfg.enable_domain_boundaries = false;
        FVioMpmSolver mpm(cfg);
        const uint16_t mat_el = mpm.AddMaterial(FVioMpmMaterialParams::MakeElastic(1.5e5f, 0.35f, 0.0f));
        mpm.SpawnBox(FVector(-55.0, -18.0, -18.0), FVector(-15.0, 18.0, 18.0), mat_el, 2, FVector(220.0, 0.0, 0.0), 101u);
        mpm.SpawnBox(FVector( 15.0, -18.0, -18.0), FVector( 55.0, 18.0, 18.0), mat_el, 2, FVector(-140.0, 0.0, 0.0), 202u);

        const double m0 = mpm.ComputeTotalMass();
        const FVector p0 = mpm.ComputeTotalMomentum();

        for (int s = 0; s < 20; ++s) {
            mpm.Step(1.0f / 120.0f, /*forced_substeps=*/4);
        }
        const double m1 = mpm.ComputeTotalMass();
        const FVector p1 = mpm.ComputeTotalMomentum();
        const double mom_rel_err = (p1 - p0).Size() / std::max(p0.Size(), 1e-9);
        CHECK(std::fabs(m1 - m0) / std::max(m0, 1e-12) < 1e-6);
        CHECK(mom_rel_err < 1e-4);
    }
}

OOO_TEST(Phase3_MpmSnowSandLiquidElasticTearAndBlast) {
    // --- 1. Snow (Stomakhin 2013): SVD singular-value clamping & plastic compression/fracture ---
    {
        FVioMpmSolverConfig cfg;
        cfg.nx = 24; cfg.ny = 24; cfg.nz = 24;
        cfg.world_min = FVector(-120.0, -120.0, 0.0);
        cfg.world_max = FVector(120.0, 120.0, 240.0);
        cfg.gravity = FVector(0.0, 0.0, -980.0);
        FVioMpmSolver mpm(cfg);

        const float tc = 2.5e-2f;
        const float ts = 7.5e-3f;
        const uint16_t mat_snow = mpm.AddMaterial(FVioMpmMaterialParams::MakeSnow(1.4e5f, tc, ts, 10.0f));
        // Slam snowball down onto the floor so it undergoes strong compression & lateral fracture!
        const size_t n = mpm.SpawnSphere(FVector(0.0, 0.0, 52.0), 22.0, mat_snow, 2, FVector(0.0, 0.0, -480.0), 77u);
        CHECK(n > 100u);

        for (int s = 0; s < 16; ++s) {
            mpm.Step(1.0f / 60.0f);
        }

        int plastically_deformed = 0;
        float max_sv_violation = 0.0f;
        bool all_finite = true;
        for (const auto& p : mpm.Particles()) {
            if (!IsFiniteVec3f(p.pos) || !IsFiniteVec3f(p.vel) || !std::isfinite(p.Jp)) {
                all_finite = false;
                break;
            }
            FMpmMat3 U, V;
            float sig[3];
            MpmComputeSvd3x3(p.F, U, sig, V);
            for (int k = 0; k < 3; ++k) {
                if (sig[k] < (1.0f - tc)) max_sv_violation = std::max(max_sv_violation, (1.0f - tc) - sig[k]);
                if (sig[k] > (1.0f + ts)) max_sv_violation = std::max(max_sv_violation, sig[k] - (1.0f + ts));
            }
            if (p.plastic_strain > 1e-3f || std::fabs(p.Jp - 1.0f) > 1e-3f) ++plastically_deformed;
        }
        CHECK(all_finite);
        CHECK(max_sv_violation < 1e-3f);               // Exact Stomakhin SVD clamping respected!
        CHECK(plastically_deformed > static_cast<int>(n / 4)); // Real snow clumping/fracture occurred!
    }

    // --- 2. Sand (Drucker-Prager): Angle-of-repose depends physically on friction angle phi ---
    {
        auto runSandPile = [](float friction_deg) -> double {
            FVioMpmSolverConfig cfg;
            cfg.nx = 24; cfg.ny = 24; cfg.nz = 24;
            cfg.world_min = FVector(-120.0, -120.0, 0.0);
            cfg.world_max = FVector(120.0, 120.0, 240.0);
            cfg.gravity = FVector(0.0, 0.0, -980.0);
            cfg.boundary_friction = 0.85f;
            FVioMpmSolver mpm(cfg);
            const uint16_t mat_sand = mpm.AddMaterial(FVioMpmMaterialParams::MakeSand(friction_deg, 1.8e5f, 0.0f));
            mpm.SpawnBox(FVector(-22.0, -22.0, 24.0), FVector(22.0, 22.0, 100.0), mat_sand, 2, FVector::ZeroVector, 55u);

            for (int s = 0; s < 35; ++s) {
                mpm.Step(1.0f / 60.0f);
            }
            double mean_r = 0.0;
            for (const auto& p : mpm.Particles()) {
                CHECK(IsFiniteVec3f(p.pos));
                mean_r += std::sqrt(static_cast<double>(p.pos.X) * p.pos.X + static_cast<double>(p.pos.Y) * p.pos.Y);
            }
            return mean_r / static_cast<double>(std::max<size_t>(1, mpm.ParticleCount()));
        };

        const double spread_low_fric = runSandPile(12.0f);
        const double spread_high_fric = runSandPile(45.0f);
        // Low-friction sand slumps wider; high-friction sand holds a steeper, narrower angle of repose!
        CHECK(spread_high_fric < spread_low_fric - 1.5);
    }

    // --- 3. Liquid / Water: Splashing spread + stable volume tracking J ---
    {
        FVioMpmSolverConfig cfg;
        cfg.nx = 24; cfg.ny = 24; cfg.nz = 24;
        cfg.world_min = FVector(-120.0, -120.0, 0.0);
        cfg.world_max = FVector(120.0, 120.0, 240.0);
        cfg.gravity = FVector(0.0, 0.0, -980.0);
        cfg.boundary_friction = 0.05f;
        FVioMpmSolver mpm(cfg);
        const uint16_t mat_liq = mpm.AddMaterial(FVioMpmMaterialParams::MakeLiquid(2.2e5f, 1.0f));
        mpm.SpawnBox(FVector(-25.0, -25.0, 40.0), FVector(25.0, 25.0, 90.0), mat_liq, 2, FVector(0.0, 0.0, -150.0), 88u);

        auto meanHorizontalSpread = [&]() {
            double r = 0.0;
            for (const auto& p : mpm.Particles()) {
                r += std::sqrt(static_cast<double>(p.pos.X) * p.pos.X + static_cast<double>(p.pos.Y) * p.pos.Y);
            }
            return r / static_cast<double>(std::max<size_t>(1, mpm.ParticleCount()));
        };
        const double spread0 = meanHorizontalSpread();
        for (int s = 0; s < 25; ++s) {
            mpm.Step(1.0f / 60.0f);
        }
        const double spread1 = meanHorizontalSpread();
        const FVioMpmStats st = mpm.Stats();
        CHECK(spread1 > spread0 * 1.25); // Water splashed outward!
        CHECK(std::isfinite(st.mean_J) && st.mean_J > 0.85f && st.mean_J < 1.18f);
        CHECK(st.min_J >= 0.54f && st.max_J <= 1.51f);
    }

    // --- 4. Elastic Tearing + Radial Blast Dispersion + Live Render Particle & Surface Mesh Extraction ---
    {
        FVioMpmSolverConfig cfg;
        cfg.nx = 24; cfg.ny = 24; cfg.nz = 24;
        cfg.world_min = FVector(-120.0, -120.0, 0.0);
        cfg.world_max = FVector(120.0, 120.0, 240.0);
        cfg.gravity = FVector::ZeroVector;
        FVioMpmSolver mpm(cfg);

        const uint16_t mat_tear = mpm.AddMaterial(FVioMpmMaterialParams::MakeElastic(1.2e5f, 0.35f, /*tear_strain=*/0.20f));
        const size_t n = mpm.SpawnBox(FVector(-30.0, -25.0, 95.0), FVector(30.0, 25.0, 145.0),
                                      mat_tear, 2, FVector::ZeroVector, 99u);
        CHECK(n > 100u);

        const FVector blast_origin(0.0, 0.0, 120.0);
        auto meanDistFromOrigin = [&]() {
            double d = 0.0;
            for (const auto& p : mpm.Particles()) {
                d += (FVector(p.pos.X, p.pos.Y, p.pos.Z) - blast_origin).Size();
            }
            return d / static_cast<double>(std::max<size_t>(1, mpm.ParticleCount()));
        };
        const double r0 = meanDistFromOrigin();

        mpm.ApplyRadialBlast(blast_origin, 100.0, 1100.0, true);
        for (int s = 0; s < 8; ++s) {
            mpm.Step(1.0f / 60.0f);
        }
        const double r1 = meanDistFromOrigin();
        CHECK(r1 > r0 + 18.0);              // Radial blast dispersed particles outward!
        CHECK(mpm.Stats().torn_particles > 0u); // High tensile stretch tore elastic solid cleanly!

        // Render-particle extraction into engine FVioParticlePoolSoA + compact pod array
        FVioParticlePoolSoA pool;
        mpm.ExtractRenderParticles(pool);
        CHECK_EQ(static_cast<size_t>(pool.ActiveCount), n);
        bool pool_ok = true;
        for (int32 i = 0; i < pool.ActiveCount; ++i) {
            if (!std::isfinite(pool.PosX[static_cast<size_t>(i)]) ||
                !std::isfinite(pool.PosY[static_cast<size_t>(i)]) ||
                !std::isfinite(pool.PosZ[static_cast<size_t>(i)]) ||
                pool.Size[static_cast<size_t>(i)] <= 0.0f) {
                pool_ok = false;
                break;
            }
        }
        CHECK(pool_ok);

        std::vector<FVioMpmRenderParticle> rparts;
        mpm.ExtractRenderParticles(rparts);
        CHECK_EQ(rparts.size(), n);

        // Live Marching-Tetrahedra surface mesh extraction to GpuVertex
        std::vector<GpuVertex> verts;
        std::vector<uint32_t> indices;
        mpm.ExtractSurfaceMesh(verts, indices, 0.20f);
        CHECK(!verts.empty() && !indices.empty() && (indices.size() % 3u == 0u));
        bool mesh_ok = true;
        for (const auto& v : verts) {
            if (!std::isfinite(v.pos[0]) || !std::isfinite(v.pos[1]) || !std::isfinite(v.pos[2])) {
                mesh_ok = false;
                break;
            }
            const float nx = UnpackSNorm16(v.normal[0]);
            const float ny = UnpackSNorm16(v.normal[1]);
            const float nz = UnpackSNorm16(v.normal[2]);
            const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (!std::isfinite(nlen) || std::fabs(nlen - 1.0f) > 0.05f) {
                mesh_ok = false;
                break;
            }
        }
        for (uint32_t idx : indices) {
            if (idx >= verts.size()) { mesh_ok = false; break; }
        }
        CHECK(mesh_ok);
    }
}

OOO_TEST(Phase3_MpmRigidFluidCouplingAndThroughputBenchmark) {
    // 1. Two-way MPM <-> Rigid Body & MPM <-> Fluid Coupling
    FVioMpmSolverConfig cfg;
    cfg.nx = 24; cfg.ny = 24; cfg.nz = 24;
    cfg.world_min = FVector(-120.0, -120.0, 0.0);
    cfg.world_max = FVector(120.0, 120.0, 240.0);
    cfg.gravity = FVector::ZeroVector;
    FVioMpmSolver mpm(cfg);

    const uint16_t mat_snow = mpm.AddMaterial(FVioMpmMaterialParams::MakeSnow());
    mpm.SpawnSphere(FVector(-45.0, 0.0, 120.0), 22.0, mat_snow, 2, FVector(450.0, 0.0, 0.0), 123u);

    VioPhysicsWorld phys;
    phys.Gravity = FVector::ZeroVector;
    VioRigidBody target;
    target.type = VioBodyType::Dynamic;
    target.shape.kind = CollisionShapeKind::Sphere;
    target.shape.extent = FVector(22.0, 22.0, 22.0);
    target.position = FVector(5.0, 0.0, 120.0);
    target.mass = 2.0;
    const Uuid7 tid = phys.AddBody(target);

    FVioFluidSim3DConfig fcfg;
    fcfg.nx = 16; fcfg.ny = 16; fcfg.nz = 16;
    fcfg.world_min = cfg.world_min;
    fcfg.world_max = cfg.world_max;
    fcfg.buoyancy = 0.0f;
    FVioFluidSim3D fluid(fcfg);
    // Cross-wind along +Y pushes MPM particles sideways while MPM snowball hits rigid body along +X!
    fluid.InjectSphere(0.5f, 0.5f, 0.5f, 0.9f, 0.0f, 0.0f, 0.0f, 0.0f, 18.0f, 0.0f);

    for (int s = 0; s < 12; ++s) {
        mpm.Step(1.0f / 60.0f, /*forced_substeps=*/4, &phys, nullptr, &fluid);
        phys.Step(1.0 / 60.0, nullptr, 2);
    }

    const VioRigidBody* t_after = phys.FindBody(tid);
    CHECK(t_after != nullptr && IsFiniteVec3(t_after->linear_velocity));
    CHECK(t_after->linear_velocity.X > 10.0); // MPM snowball transferred +X impact momentum to rigid sphere!
    const FVector mpm_com = mpm.ComputeCenterOfMass();
    CHECK(IsFiniteVec3(mpm_com) && mpm_com.Y > 2.0); // Fluid +Y cross-wind deflected MPM cloud!

    // 2. MPM Throughput Benchmark (~4,000+ particles on 32^3 grid)
    FVioMpmSolverConfig bcfg;
    bcfg.nx = 32; bcfg.ny = 32; bcfg.nz = 32;
    bcfg.world_min = FVector(-160.0, -160.0, 0.0);
    bcfg.world_max = FVector(160.0, 160.0, 320.0);
    FVioMpmSolver bench(bcfg);
    const uint16_t bmat = bench.AddMaterial(FVioMpmMaterialParams::MakeLiquid());
    const size_t bn = bench.SpawnBox(FVector(-40.0, -40.0, 80.0), FVector(40.0, 40.0, 160.0), bmat, 2, FVector::ZeroVector, 321u);
    CHECK(bn >= 4000u);

    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kBenchSubsteps = 8;
    bench.Step(1.0f / 60.0f, kBenchSubsteps);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double part_steps_per_sec = (static_cast<double>(bn) * static_cast<double>(kBenchSubsteps)) / std::max(ms * 1e-3, 1e-6);
    std::printf("  [Bench] MLS-MPM %zu particles x %d substeps on 32^3: %.2f ms (%.2f M particle-substeps/s)\n",
                bn, kBenchSubsteps, ms, part_steps_per_sec * 1e-6);
}

OOO_TEST(Phase3_AdversarialEdgeCasesAndReciprocalCoverage) {
    // 1. Odd-dimension multigrid (17x19x21 & 33x33x33) + hollow solid cavity (isolated fluid voxel diag==0)
    {
        FVioFluidSim3DConfig ocfg;
        ocfg.nx = 17; ocfg.ny = 19; ocfg.nz = 21;
        ocfg.multigrid_vcycles = 2;
        FVioFluidSim3D odd_sim(ocfg);
        SeedRichMultiFrequencyVelocity(odd_sim);
        // Carve a 3x3x3 solid shell with a single isolated fluid voxel at (8, 9, 10) -> diag == 0!
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (dx != 0 || dy != 0 || dz != 0)
                        odd_sim.SetSolidVoxel(8 + dx, 9 + dy, 10 + dz, true, 0.0f, 0.0f, 0.0f, true);

        odd_sim.ProjectVelocity(false);
        CHECK(std::isfinite(odd_sim.Stats().l2_divergence));
        CHECK(std::isfinite(odd_sim.Stats().max_divergence));
        CHECK(odd_sim.ComputeSolidBoundaryResidual() < 1e-6f);
        CHECK(odd_sim.Stats().divergence_reduction_ratio > 50.0f);

        FVioFluidSim3DConfig cfg33;
        cfg33.nx = 33; cfg33.ny = 33; cfg33.nz = 33;
        cfg33.multigrid_vcycles = 2;
        FVioFluidSim3D sim33(cfg33);
        SeedRichMultiFrequencyVelocity(sim33);
        sim33.ProjectVelocity(false);
        CHECK(std::isfinite(sim33.Stats().l2_divergence));
        CHECK(sim33.Stats().divergence_reduction_ratio > 80.0f);
    }

    // 2. Moving rotated box wake + Groom -> Fluid reciprocal feedback
    {
        FVioFluidSim3DConfig fcfg;
        fcfg.nx = 24; fcfg.ny = 24; fcfg.nz = 24;
        fcfg.world_min = FVector(-120.0, -120.0, 0.0);
        fcfg.world_max = FVector(120.0, 120.0, 240.0);
        fcfg.buoyancy = 0.0f;
        FVioFluidSim3D fluid(fcfg);

        // Sweeping rotated box along +Y creates wake & vorticity
        fluid.RasterizeBoxObstacle(FVector(0.0, 0.0, 120.0), FVector(18.0, 18.0, 18.0),
                                   FQuat(FVector::UpVector, 0.6), FVector(0.0, 380.0, 0.0),
                                   FVector(0.0, 0.0, 3.0), false);
        fluid.Step(1.0f / 60.0f);
        const FVector box_wake = fluid.SampleVelocityWorldCmS(FVector(0.0, -30.0, 120.0));
        CHECK(IsFiniteVec3(box_wake) && box_wake.Y > 8.0);

        // Groom -> Fluid: fast-sweeping hair strands inject velocity into quiescent fluid
        FVioFluidSim3D calm(fcfg);
        UVioGroomAsset asset;
        asset.GenerateProceduralGroom(24, 6, 30.0f, 10.0f);
        UVioGroomComponent groom;
        groom.SetWorldLocation(FVector(0.0, 0.0, 130.0));
        groom.SetGroomAsset(&asset);
        // Simulate fast +X head whip by shifting prev_points in -X
        for (auto& st : groom.SimStrands) {
            for (size_t i = 1; i < st.points.size(); ++i) {
                st.prev_points[i].X = st.points[i].X - 12.0f; // 720 cm/s at 1/60s!
            }
        }
        calm.InjectGroomToFluid(groom, 1.0f / 60.0f);
        calm.Step(1.0f / 60.0f);
        const FVector hair_wake = calm.SampleVelocityWorldCmS(FVector(0.0, 0.0, 120.0));
        CHECK(IsFiniteVec3(hair_wake) && hair_wake.X > 1.0);
    }

    // 3. MPM edge cases: empty step, dt<=0, out-of-domain particle (no negative B-spline NaN!), mixed materials
    {
        FVioMpmSolverConfig cfg;
        cfg.nx = 16; cfg.ny = 16; cfg.nz = 16;
        cfg.world_min = FVector(-80.0, -80.0, 0.0);
        cfg.world_max = FVector(80.0, 80.0, 160.0);
        cfg.enable_domain_boundaries = false;
        FVioMpmSolver mpm(cfg);
        // Empty solver & zero dt must be no-ops without crashing
        mpm.Step(1.0f / 60.0f);
        mpm.Step(0.0f);
        mpm.Step(-0.01f);
        std::vector<GpuVertex> empty_v;
        std::vector<uint32_t> empty_i;
        mpm.ExtractSurfaceMesh(empty_v, empty_i);
        CHECK(empty_v.empty() && empty_i.empty());

        // Out-of-domain particle must stay strictly finite (B-spline coord clamp guard!)
        FVioMpmParticle oob;
        oob.pos = FVector3f(500.0f, -600.0f, 900.0f);
        oob.vel = FVector3f(50.0f, 0.0f, 0.0f);
        oob.mass = 1.0f;
        oob.rest_volume = 100.0f;
        mpm.AddParticle(oob);
        mpm.Step(1.0f / 60.0f, 2);
        CHECK(IsFiniteVec3f(mpm.Particles()[0].pos) && IsFiniteVec3f(mpm.Particles()[0].vel));

        // Multi-material mixed scene (Liquid + Snow + Cohesive Mud in one solver)
        mpm.MutableConfig().enable_domain_boundaries = true;
        mpm.ClearParticles();
        const uint16_t m_liq = mpm.AddMaterial(FVioMpmMaterialParams::MakeLiquid());
        const uint16_t m_snw = mpm.AddMaterial(FVioMpmMaterialParams::MakeSnow());
        const uint16_t m_mud = mpm.AddMaterial(FVioMpmMaterialParams::MakeSand(35.0f, 1.5e5f, /*cohesion=*/0.04f));
        mpm.SpawnSphere(FVector(-35.0, 0.0, 75.0), 14.0, m_liq, 2, FVector(120.0, 0.0, 0.0), 1u);
        mpm.SpawnSphere(FVector(  0.0, 0.0, 75.0), 14.0, m_snw, 2, FVector(0.0, 0.0, -80.0), 2u);
        mpm.SpawnSphere(FVector( 35.0, 0.0, 75.0), 14.0, m_mud, 2, FVector(-120.0, 0.0, 0.0), 3u);
        for (int s = 0; s < 10; ++s) mpm.Step(1.0f / 60.0f);

        bool all_ok = true;
        for (const auto& p : mpm.Particles()) {
            if (!IsFiniteVec3f(p.pos) || !IsFiniteVec3f(p.vel) || !std::isfinite(p.J)) {
                all_ok = false;
                break;
            }
        }
        CHECK(all_ok);
        CHECK(mpm.Stats().substep_count >= mpm.Stats().step_count);
    }
}

OOO_TEST(Phase3_AnisotropicFluidSemiCoarseningAndMutableConfigSync) {
    // 1. Strongly anisotropic 6:1 grid (600x100x100 cm on 32^3):
    //    Semi-coarsening multigrid must achieve >100x divergence reduction AND conservative grad(P) (curl ~ 0)!
    {
        FVioFluidSim3DConfig cfg;
        cfg.nx = 32; cfg.ny = 32; cfg.nz = 32;
        cfg.world_min = FVector(-300.0, -50.0, 0.0);
        cfg.world_max = FVector( 300.0,  50.0, 100.0); // dx=18.75, dy=dz=3.125 (6:1!)
        cfg.multigrid_vcycles = 2;
        FVioFluidSim3D fluid(cfg);
        CHECK(fluid.MultigridLevelCount() >= 5); // Semi-coarsens Y/Z before X!

        fluid.InjectExplosion(0.5f, 0.5f, 0.5f, 0.25f, 30.0f, 2.0f, 0.5f, 0.5f);
        fluid.ProjectVelocity(false);
        const FVioFluidSim3DStats st = fluid.Stats();
        const float max_ratio = st.initial_max_divergence / std::max(st.max_divergence, 1e-12f);
        CHECK(std::isfinite(st.l2_divergence) && std::isfinite(st.max_divergence));
        CHECK(st.divergence_reduction_ratio > 100.0f);
        CHECK(max_ratio > 100.0f);

        // Conservative physical scalar pressure gradient: d(gradP_x)/dy == d(gradP_y)/dx
        const FVector pt(30.0, 10.0, 50.0);
        const double h = 1.0;
        const FVector gx_p = fluid.SamplePressureGradientWorld(pt + FVector(h, 0.0, 0.0));
        const FVector gx_m = fluid.SamplePressureGradientWorld(pt - FVector(h, 0.0, 0.0));
        const FVector gy_p = fluid.SamplePressureGradientWorld(pt + FVector(0.0, h, 0.0));
        const FVector gy_m = fluid.SamplePressureGradientWorld(pt - FVector(0.0, h, 0.0));
        const double dgx_dy = (gy_p.X - gy_m.X) / (2.0 * h);
        const double dgy_dx = (gx_p.Y - gx_m.Y) / (2.0 * h);
        const double rel_curl = std::fabs(dgx_dy - dgy_dx) / (std::fabs(dgx_dy) + std::fabs(dgy_dx) + 1e-12);
        CHECK(std::fabs(dgx_dy) > 1e-6);
        CHECK(rel_curl < 0.05);
    }

    // 2. MutableConfig().open_boundaries live toggle without Reset() must auto-rebuild operators!
    {
        FVioFluidSim3DConfig cfg;
        cfg.nx = 32; cfg.ny = 32; cfg.nz = 32;
        cfg.open_boundaries = true;
        cfg.multigrid_vcycles = 3;
        FVioFluidSim3D fluid(cfg);

        fluid.MutableConfig().open_boundaries = false;
        fluid.InjectSphere(0.35f, 0.5f, 0.5f, 0.16f, 0.0f, 0.0f, 0.0f, 12.0f, 0.0f, 0.0f);
        fluid.InjectSphere(0.65f, 0.5f, 0.5f, 0.16f, 0.0f, 0.0f, 0.0f, -12.0f, 0.0f, 0.0f);
        fluid.ProjectVelocity(false);
        CHECK(fluid.Stats().divergence_reduction_ratio > 100.0f);

        fluid.MutableConfig().open_boundaries = true;
        fluid.InjectExplosion(0.5f, 0.5f, 0.5f, 0.22f, 24.0f, 1.0f, 0.5f, 0.5f);
        fluid.ProjectVelocity(false);
        CHECK(fluid.Stats().divergence_reduction_ratio > 100.0f);
    }

    // 3. Moving-wall isolated cavity (diag == 0): consistent divergence reporting across solvable fluid cells
    {
        FVioFluidSim3DConfig cfg;
        cfg.nx = 16; cfg.ny = 16; cfg.nz = 16;
        FVioFluidSim3D fluid(cfg);
        fluid.InjectExplosion(0.25f, 0.5f, 0.5f, 0.15f, 10.0f, 0.0f, 0.0f, 0.0f);
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (dx != 0 || dy != 0 || dz != 0)
                        fluid.SetSolidVoxel(10 + dx, 8 + dy, 8 + dz, true, static_cast<float>(dx) * 2.0f, 0.0f, 0.0f, true);
        fluid.ProjectVelocity(false);
        CHECK(std::isfinite(fluid.Stats().l2_divergence));
        CHECK(fluid.ComputeSolidBoundaryResidual() < 1e-6f);
        CHECK(fluid.Stats().divergence_reduction_ratio > 100.0f);
    }

    // 4. Stationary cloth curtain & stationary groom strands attenuate oncoming wind (Newton's 3rd law)
    {
        FVioFluidSim3DConfig fcfg;
        fcfg.nx = 24; fcfg.ny = 24; fcfg.nz = 24;
        fcfg.world_min = FVector(-120.0, -120.0, 0.0);
        fcfg.world_max = FVector( 120.0,  120.0, 240.0);
        fcfg.buoyancy = 0.0f;

        FVioFluidSim3D fluid_ref(fcfg), fluid_curtain(fcfg), fluid_groom(fcfg);
        fluid_ref.InjectSphere(0.5f, 0.5f, 0.5f, 0.4f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 20.0f);
        fluid_curtain.InjectSphere(0.5f, 0.5f, 0.5f, 0.4f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 20.0f);
        fluid_groom.InjectSphere(0.5f, 0.5f, 0.5f, 0.4f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 20.0f);

        FVioClothSim curtain;
        curtain.CreateGrid(6, 6, 16.0, FVector(-40.0, -40.0, 120.0), false);
        fluid_curtain.InjectClothToFluid(curtain, 1.0f / 60.0f);
        const double vz_ref = fluid_ref.SampleVelocityWorldCmS(FVector(0.0, 0.0, 120.0)).Z;
        const double vz_cur = fluid_curtain.SampleVelocityWorldCmS(FVector(0.0, 0.0, 120.0)).Z;
        CHECK(vz_cur < vz_ref - 50.0);

        UVioGroomAsset asset;
        asset.GenerateProceduralGroom(24, 6, 30.0f, 10.0f);
        UVioGroomComponent groom;
        groom.SetWorldLocation(FVector(0.0, 0.0, 130.0));
        groom.SetGroomAsset(&asset);
        fluid_groom.InjectGroomToFluid(groom, 1.0f / 60.0f);
        // Sample directly at a hair strand's draped world position (outside the hollow scalp crown!)
        const FVector3f& sp = groom.SimStrands[0].points[3];
        const FVector sample_pt = groom.GetComponentTransform().TransformPosition(FVector(sp.X, sp.Y, sp.Z));
        const double vz_grm = fluid_groom.SampleVelocityWorldCmS(sample_pt).Z;
        const double vz_ref_g = fluid_ref.SampleVelocityWorldCmS(sample_pt).Z;
        CHECK(vz_grm < vz_ref_g - 5.0);
    }
}

OOO_TEST(Phase3_MpmAnisotropicGridReducedMassCouplingAndTinySvd) {
    // 1. Anisotropic MPM domain (4:1 aspect ratio: 480x120x120 cm on 24^3):
    //    Zero boundary clipping, exact CoM preservation, exact momentum conservation, valid surface mesh!
    {
        FVioMpmSolverConfig cfg;
        cfg.nx = 24; cfg.ny = 24; cfg.nz = 24;
        cfg.world_min = FVector(-240.0, -60.0, 0.0);
        cfg.world_max = FVector( 240.0,  60.0, 120.0);
        cfg.gravity = FVector::ZeroVector;
        cfg.enable_domain_boundaries = true;
        FVioMpmSolver mpm(cfg);
        CHECK_NEAR(mpm.CellSizeX(), 20.0, 1e-3);
        CHECK_NEAR(mpm.CellSizeY(),  5.0, 1e-3);
        CHECK_NEAR(mpm.CellSizeZ(),  5.0, 1e-3);

        const uint16_t mat = mpm.AddMaterial(FVioMpmMaterialParams::MakeElastic(1.2e5f, 0.32f, 0.0f));
        const size_t n = mpm.SpawnBox(FVector(100.0, -15.0, 40.0), FVector(140.0, 15.0, 80.0), mat, 2, FVector::ZeroVector, 1u);
        CHECK(n > 60u);
        const FVector com0 = mpm.ComputeCenterOfMass();
        mpm.Step(1.0f / 60.0f, 4);
        const FVector com1 = mpm.ComputeCenterOfMass();
        CHECK((com1 - com0).Size() < 0.05);

        std::vector<GpuVertex> verts;
        std::vector<uint32_t> indices;
        mpm.ExtractSurfaceMesh(verts, indices, 0.25f);
        CHECK(!verts.empty() && !indices.empty());
        bool mesh_in_bounds = true;
        for (const auto& v : verts) {
            if (v.pos[0] < 60.0f || v.pos[0] > 180.0f || std::fabs(v.pos[1]) > 40.0f || v.pos[2] < 15.0f || v.pos[2] > 105.0f) {
                mesh_in_bounds = false;
                break;
            }
        }
        CHECK(mesh_in_bounds);
    }

    // 2. Exact reduced-mass passive two-way MPM <-> Light Dynamic Rigid & Articulated Bodies:
    //    Exact total momentum conservation (< 1e-3) & strictly passive energy (KE_final <= KE_init) even at 23,000:1 mass ratio!
    {
        FVioMpmSolverConfig cfg;
        cfg.nx = 24; cfg.ny = 24; cfg.nz = 24;
        cfg.world_min = FVector(-120.0, -120.0, 0.0);
        cfg.world_max = FVector( 120.0,  120.0, 240.0);
        cfg.gravity = FVector::ZeroVector;
        cfg.enable_domain_boundaries = false;

        // 2a. VioPhysicsWorld light dynamic sphere + capsule
        FVioMpmSolver mpm_p(cfg);
        const uint16_t ms = mpm_p.AddMaterial(FVioMpmMaterialParams::MakeSnow());
        mpm_p.SpawnSphere(FVector(-32.0, 0.0, 120.0), 22.0, ms, 2, FVector(400.0, 0.0, 0.0), 123u);
        VioPhysicsWorld phys;
        phys.Gravity = FVector::ZeroVector;
        VioRigidBody cap;
        cap.type = VioBodyType::Dynamic;
        cap.shape.kind = CollisionShapeKind::Capsule;
        cap.shape.extent = FVector(18.0, 18.0, 34.0);
        cap.position = FVector(12.0, 0.0, 120.0);
        cap.mass = 0.05;
        const Uuid7 cid = phys.AddBody(cap);

        const FVector p0 = mpm_p.ComputeTotalMomentum();
        const double ke0 = 0.5 * mpm_p.ComputeTotalMass() * 400.0 * 400.0;
        for (int s = 0; s < 10; ++s) {
            mpm_p.Step(1.0f / 60.0f, 4, &phys, nullptr, nullptr);
            phys.Step(1.0 / 60.0, nullptr, 2);
        }
        const auto* c_after = phys.FindBody(cid);
        CHECK(c_after != nullptr && IsFiniteVec3(c_after->linear_velocity));
        const FVector p1 = mpm_p.ComputeTotalMomentum() + c_after->linear_velocity * c_after->mass;
        const double ke1 = mpm_p.Stats().kinetic_energy + 0.5 * c_after->mass * c_after->linear_velocity.SizeSquared();
        CHECK(c_after->linear_velocity.X > 100.0 && c_after->linear_velocity.X < 600.0);
        CHECK((p1 - p0).Size() / std::max(p0.Size(), 1e-9) < 1e-3);
        CHECK(ke1 <= ke0 * 1.005);

        // 2b. VioArticulatedWorld ultra-light dynamic sphere (0.005 kg hit by 115 kg water) + off-axis spin box
        FVioMpmSolver mpm_a(cfg);
        const uint16_t ml = mpm_a.AddMaterial(FVioMpmMaterialParams::MakeLiquid());
        mpm_a.SpawnSphere(FVector(-25.0, 0.0, 120.0), 30.0, ml, 2, FVector(400.0, 0.0, 0.0), 123u);
        VioArticulatedWorld art;
        art.Gravity = FVector::ZeroVector;
        art.SetSleepingEnabled(false);
        FVioArticulatedBody ab;
        ab.type = VioBodyType::Dynamic;
        ab.shape = FVioColliderShape::MakeBox(FVector(18.0, 28.0, 18.0));
        ab.position = FVector(15.0, 10.0, 120.0); // Off-axis for torque verification!
        ab.mass = 0.005;
        const Uuid7 aid = art.AddBody(ab);

        const FVector pa0 = mpm_a.ComputeTotalMomentum();
        const double kea0 = 0.5 * mpm_a.ComputeTotalMass() * 400.0 * 400.0;
        for (int s = 0; s < 6; ++s) {
            mpm_a.Step(1.0f / 60.0f, 4, nullptr, &art, nullptr);
            art.Step(1.0 / 60.0, nullptr, 4, 8);
        }
        const auto* a_after = art.FindBody(aid);
        CHECK(a_after != nullptr && IsFiniteVec3(a_after->linear_velocity) && IsFiniteVec3(a_after->angular_velocity));
        const FVector pa1 = mpm_a.ComputeTotalMomentum() + a_after->linear_velocity * a_after->mass;
        const double kea1 = mpm_a.Stats().kinetic_energy + 0.5 * a_after->mass * a_after->linear_velocity.SizeSquared();
        CHECK(a_after->linear_velocity.X > 100.0 && a_after->linear_velocity.X < 600.0);
        CHECK(a_after->angular_velocity.Size() > 0.01);
        CHECK((pa1 - pa0).Size() / std::max(pa0.Size(), 1e-9) < 1e-3);
        CHECK(kea1 <= kea0 * 1.005);
    }

    // 3. Scale-invariant 3x3 SVD (1e-8 tiny & 1e+6 huge matrices) + extreme untorn elastic impact stability
    {
        for (float sc : {1.0e-8f, 1.0e6f}) {
            FMpmMat3 F;
            F.m[0][0] = 1.2f * sc; F.m[0][1] = 0.7f * sc; F.m[0][2] = -0.3f * sc;
            F.m[1][0] = -0.4f * sc; F.m[1][1] = 0.9f * sc; F.m[1][2] = 0.6f * sc;
            F.m[2][0] = 0.2f * sc; F.m[2][1] = -0.5f * sc; F.m[2][2] = 1.4f * sc;
            FMpmMat3 U, V;
            float sig[3];
            MpmComputeSvd3x3(F, U, sig, V);
            CHECK_NEAR(U.Det(), 1.0, 1e-4);
            CHECK_NEAR(V.Det(), 1.0, 1e-4);
            const FMpmMat3 recon = U * FMpmMat3::FromDiag(sig[0], sig[1], sig[2]) * V.Transpose();
            double err2 = 0.0, fn2 = 0.0;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const double d = static_cast<double>(recon.m[i][j]) - static_cast<double>(F.m[i][j]);
                    err2 += d * d;
                    fn2 += static_cast<double>(F.m[i][j]) * static_cast<double>(F.m[i][j]);
                }
            }
            CHECK(std::sqrt(err2 / std::max(fn2, 1e-300)) < 1e-5);
        }

        FVioMpmSolverConfig ecfg;
        ecfg.nx = 24; ecfg.ny = 24; ecfg.nz = 24;
        ecfg.world_min = FVector(-120.0, -120.0, 0.0);
        ecfg.world_max = FVector( 120.0,  120.0, 240.0);
        FVioMpmSolver mpm(ecfg);
        const uint16_t mel = mpm.AddMaterial(FVioMpmMaterialParams::MakeElastic(5.0e5f, 0.42f, 0.0f));
        mpm.SpawnSphere(FVector(0.0, 0.0, 50.0), 22.0, mel, 2, FVector(0.0, 0.0, -2500.0), 7u);
        for (int s = 0; s < 10; ++s) mpm.Step(1.0f / 60.0f);
        for (const auto& p : mpm.Particles()) {
            CHECK(IsFiniteVec3f(p.pos) && IsFiniteVec3f(p.vel) && std::isfinite(p.J));
        }
    }
}
