#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/vio_texture_stream.h"
#include "ooo/vio_vsm.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Camera/CameraComponent.h"
#include "ue/Components/DecalComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/LightPostExt.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/Engine.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/GameFramework/GameModeBase.h"
#include "ue/GameFramework/HUD.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInterface.h"
#include "ooo/material_compiler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarInt157 {
    std::string name;
    int prev = 0;
    bool had = false;
    ScopedCvarInt157(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt157() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

struct ScopedCvarFloat157 {
    std::string name;
    float prev = 0.0f;
    bool had = false;
    ScopedCvarFloat157(const char* n, float val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
            prev = cv->GetFloat();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarFloat157() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str())) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

static UStaticMesh* MakeUnitCubeMesh157(float half_ext = 40.0f) {
    auto* sm = NewObject<UStaticMesh>();
    auto* rd = sm->GetRenderData();
    rd->LODResources.SetNum(1);
    auto& lod = rd->LODResources[0];

    struct FaceDef {
        float n[3];
        float p[4][3];
    };
    const float h = half_ext;
    const FaceDef faces[6] = {
        {{ 1, 0, 0}, {{ h,-h,-h}, { h, h,-h}, { h, h, h}, { h,-h, h}}},
        {{-1, 0, 0}, {{-h, h,-h}, {-h,-h,-h}, {-h,-h, h}, {-h, h, h}}},
        {{ 0, 1, 0}, {{ h, h,-h}, {-h, h,-h}, {-h, h, h}, { h, h, h}}},
        {{ 0,-1, 0}, {{-h,-h,-h}, { h,-h,-h}, { h,-h, h}, {-h,-h, h}}},
        {{ 0, 0, 1}, {{-h,-h, h}, { h,-h, h}, { h, h, h}, {-h, h, h}}},
        {{ 0, 0,-1}, {{-h, h,-h}, { h, h,-h}, { h,-h,-h}, {-h,-h,-h}}},
    };
    const float uvs[4][2] = {{0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}};
    for (int f = 0; f < 6; ++f) {
        const uint32 base = static_cast<uint32>(lod.Positions.Num());
        for (int v = 0; v < 4; ++v) {
            lod.Positions.Add(FVector3f(faces[f].p[v][0], faces[f].p[v][1], faces[f].p[v][2]));
            lod.Normals.Add(FVector3f(faces[f].n[0], faces[f].n[1], faces[f].n[2]));
            lod.UVs.Add(FVector2f(uvs[v][0], uvs[v][1]));
        }
        lod.Indices.Add(base + 0);
        lod.Indices.Add(base + 1);
        lod.Indices.Add(base + 2);
        lod.Indices.Add(base + 0);
        lod.Indices.Add(base + 2);
        lod.Indices.Add(base + 3);
    }
    lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
    lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
    rd->Bounds = FBox(FVector(-h, -h, -h), FVector(h, h, h));
    return sm;
}

static UTexture2D* MakeCheckerTexture157(int dim, uint8_t r0, uint8_t g0, uint8_t b0,
                                         uint8_t r1, uint8_t g1, uint8_t b1) {
    auto* tex = NewObject<UTexture2D>();
    tex->SizeX = dim;
    tex->SizeY = dim;
    tex->RGBA8Pixels.resize(static_cast<size_t>(dim) * static_cast<size_t>(dim) * 4u);
    for (int y = 0; y < dim; ++y) {
        for (int x = 0; x < dim; ++x) {
            const bool alt = (((x >> 4) ^ (y >> 4)) & 1) != 0;
            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(dim) + static_cast<size_t>(x)) * 4u;
            tex->RGBA8Pixels[o + 0] = alt ? r1 : r0;
            tex->RGBA8Pixels[o + 1] = alt ? g1 : g0;
            tex->RGBA8Pixels[o + 2] = alt ? b1 : b0;
            tex->RGBA8Pixels[o + 3] = 255u;
        }
    }
    return tex;
}

static void ComputeCenterMeanRgb157(const std::vector<uint8_t>& rgba, int w, int h,
                                    double& out_r, double& out_g, double& out_b) {
    const int x0 = w / 3, x1 = (2 * w) / 3;
    const int y0 = h / 3, y1 = (2 * h) / 3;
    double sr = 0.0, sg = 0.0, sb = 0.0;
    size_t cnt = 0u;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            sr += static_cast<double>(rgba[o + 0]);
            sg += static_cast<double>(rgba[o + 1]);
            sb += static_cast<double>(rgba[o + 2]);
            ++cnt;
        }
    }
    const double inv = (cnt > 0u) ? (1.0 / static_cast<double>(cnt)) : 0.0;
    out_r = sr * inv;
    out_g = sg * inv;
    out_b = sb * inv;
}

} // namespace

// ============================================================================
// 1. Multi-hundred-actor steady-state RenderWorld CPU overhead, determinism &
//    zero spurious GPU-scene uploads during camera flythrough
// ============================================================================
OOO_TEST(Issue157_MultiHundredActorSteadyOverheadAndDeterminism) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue157_MultiHundredActorSteadyOverheadAndDeterminism");

    ScopedCvarInt157 cv_taa("r.VioTAA", 0);
    ScopedCvarInt157 cv_rt("r.RayTracing", 0);
    ScopedCvarInt157 cv_vsm("r.Shadow.Virtual", 0);
    ScopedCvarFloat157 cv_minpx("r.Primitive.MinScreenRadiusPx", 2.0f);

    UWorld* world = NewObject<UWorld>();
    UStaticMesh* cube_mesh = MakeUnitCubeMesh157(45.0f);

    // 24 shared materials (8 textured, 4 translucent, 4 masked, 8 opaque)
    std::vector<UMaterial*> mats;
    mats.reserve(24u);
    for (int m = 0; m < 24; ++m) {
        auto* mat = NewObject<UMaterial>();
        mat->UseVertexColorOverride = 0;
        const float r = 0.2f + 0.7f * static_cast<float>((m * 7) % 11) / 10.0f;
        const float g = 0.2f + 0.7f * static_cast<float>((m * 5) % 11) / 10.0f;
        const float b = 0.2f + 0.7f * static_cast<float>((m * 3) % 11) / 10.0f;
        mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(r, g, b, 1.0f));
        mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.35f + 0.02f * static_cast<float>(m));
        if (m < 8) {
            mat->BaseColorTexture = MakeCheckerTexture157(
                128,
                static_cast<uint8_t>(40 + m * 22), static_cast<uint8_t>(80 + m * 15), static_cast<uint8_t>(120 + m * 10),
                static_cast<uint8_t>(200 - m * 12), static_cast<uint8_t>(180 - m * 10), static_cast<uint8_t>(90 + m * 14));
        } else if (m < 12) {
            mat->BlendMode = BLEND_Translucent;
            mat->ScalarParameters.Add(FName(TEXT("Opacity")), 0.35f);
        } else if (m < 16) {
            mat->BlendMode = BLEND_Masked;
        }
        mats.push_back(mat);
    }

    // Spawn 360 static mesh actors in a 20x18 plaza grid
    std::vector<AActor*> mesh_actors;
    mesh_actors.reserve(360u);
    for (int gy = 0; gy < 18; ++gy) {
        for (int gx = 0; gx < 20; ++gx) {
            const int idx = gy * 20 + gx;
            const FVector loc(300.0 + gx * 140.0, (gy - 9) * 140.0, 45.0 + ((idx % 3) * 30.0));
            AActor* a = world->SpawnActor<AActor>(loc, FRotator::ZeroRotator);
            auto* smc = a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Mesh"));
            a->SetRootComponent(smc);
            a->SetActorLocation(loc);
            smc->SetStaticMesh(cube_mesh);
            smc->SetMaterial(0, mats[static_cast<size_t>(idx % 24)]);
            smc->UpdateBounds();
            smc->RegisterComponent();
            mesh_actors.push_back(a);
        }
    }

    // Lights, post-process volume & decals (exercises single-pass SceneComponents classifier)
    AActor* sun_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator(-45.0, 30.0, 0.0));
    auto* dl = sun_a->CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("Sun"));
    sun_a->SetRootComponent(dl);
    sun_a->SetActorRotation(FRotator(-45.0, 30.0, 0.0));
    dl->Intensity = 3.2f;
    dl->RegisterComponent();

    AActor* sky_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* sl = sky_a->CreateDefaultSubobject<USkyLightComponent>(TEXT("Sky"));
    sky_a->SetRootComponent(sl);
    sl->Intensity = 1.2f;
    sl->RegisterComponent();

    for (int li = 0; li < 4; ++li) {
        const FVector lp(600.0 + li * 400.0, (li % 2 == 0 ? -300.0 : 300.0), 220.0);
        AActor* pa = world->SpawnActor<AActor>(lp, FRotator::ZeroRotator);
        auto* pl = pa->CreateDefaultSubobject<UPointLightComponent>(TEXT("Pt"));
        pa->SetRootComponent(pl);
        pa->SetActorLocation(lp);
        pl->Intensity = 4000.0f;
        pl->AttenuationRadius = 600.0f;
        pl->RegisterComponent();
    }

    AActor* spot_a = world->SpawnActor<AActor>(FVector(500.0, 0.0, 320.0), FRotator(-60.0, 0.0, 0.0));
    auto* sp = spot_a->CreateDefaultSubobject<USpotLightComponent>(TEXT("Spot"));
    spot_a->SetRootComponent(sp);
    spot_a->SetActorLocation(FVector(500.0, 0.0, 320.0));
    spot_a->SetActorRotation(FRotator(-60.0, 0.0, 0.0));
    sp->Intensity = 3500.0f;
    sp->AttenuationRadius = 700.0f;
    sp->RegisterComponent();

    APostProcessVolume* ppv = world->SpawnActor<APostProcessVolume>(FVector::ZeroVector, FRotator::ZeroRotator);
    ppv->bEnabled = true;
    ppv->bUnbound = true;

    AActor* dec_a = world->SpawnActor<AActor>(FVector(500.0, 0.0, 10.0), FRotator::ZeroRotator);
    auto* dc = dec_a->CreateDefaultSubobject<UDecalComponent>(TEXT("Decal"));
    dec_a->SetRootComponent(dc);
    dec_a->SetActorLocation(FVector(500.0, 0.0, 10.0));
    dc->RegisterComponent();

    // Camera + PlayerController
    ACameraActor* cam = world->SpawnActor<ACameraActor>(FVector(-260.0, 0.0, 260.0), FRotator(-18.0, 0.0, 0.0));
    cam->SetActorLocationAndRotation(FVector(-260.0, 0.0, 260.0), FRotator(-18.0, 0.0, 0.0));
    cam->GetCameraComponent()->FieldOfView = 72.0f;
    APlayerController* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;
    pc->SetViewTarget(cam);

    Renderer renderer;
    CHECK(renderer.Initialize(320, 180, true, nullptr, ooo_test::PlatformTestBackendPref()));

    // Frame 1 (warmup + uploads + initial RSS/GPU metrics)
    FrameMetrics fm0{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm0));
    CHECK(fm0.rss_mb > 0.0);
    CHECK(fm0.gpu_mb > 0.0);
    CHECK(fm0.draw_calls >= 100u);

    // Determinism check: 2 consecutive static frames with r.VioTAA=0 must match bit-for-bit
    FrameMetrics fm_det1{}, fm_det2{};
    std::vector<uint8_t> rgba_a, rgba_b;
    int wa = 0, ha = 0, wb = 0, hb = 0;
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm_det1));
    CHECK(renderer.ReadbackRGBA8(rgba_a, wa, ha));
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm_det2));
    CHECK(renderer.ReadbackRGBA8(rgba_b, wb, hb));
    CHECK_EQ(wa, 320);
    CHECK_EQ(ha, 180);
    CHECK_EQ(rgba_a.size(), rgba_b.size());
    CHECK_EQ(std::memcmp(rgba_a.data(), rgba_b.data(), rgba_a.size()), 0);

    // Verify pick ID map contains our static mesh actors & round-trips accurately
    const auto pick_map = renderer.GetLastPickIdMap();
    CHECK(pick_map.size() >= 300u);
    bool found_first_actor = false;
    for (const auto& [pid, aid] : pick_map) {
        if (aid == mesh_actors[0]->ObjectId) {
            CHECK(renderer.LookupActorIdByPickId(pid) == mesh_actors[0]->ObjectId);
            found_first_actor = true;
            break;
        }
    }
    CHECK(found_first_actor);

    // Steady-state camera flythrough (40 frames): moving ONLY ACameraActor must produce 0 GPU scene dirty uploads!
    const uint64_t gen_before = renderer.GetGpuSceneBuffer().GetStats().sync_generation;
    double render_ms_sum = 0.0;
    for (int f = 0; f < 40; ++f) {
        const FVector fly_pos(-260.0 + static_cast<double>(f) * 8.0, std::sin(f * 0.15) * 40.0, 260.0);
        cam->SetActorLocationAndRotation(fly_pos, FRotator(-18.0, std::sin(f * 0.1) * 5.0, 0.0));
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        CHECK(fm.rss_mb > 0.0);
        CHECK_EQ(renderer.GetGpuSceneBuffer().DirtyCount(), 0u);
        render_ms_sum += fm.render_ms;
    }
    const uint64_t gen_after = renderer.GetGpuSceneBuffer().GetStats().sync_generation;
    CHECK_EQ(gen_after, gen_before); // Zero spurious SyncGpuSceneBuffer flushes during camera motion!
    CHECK(renderer.GetGpuSceneBuffer().GetStats().last_sync_ms < 5.0);
    CHECK((render_ms_sum / 40.0) < 50.0);

    renderer.Shutdown();
}

// ============================================================================
// 2. Dynamic actor transforms, motion vectors, material mutation & spawn/destroy
// ============================================================================
OOO_TEST(Issue157_DynamicActorMotionVectorsAndMaterialMutation) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue157_DynamicActorMotionVectorsAndMaterialMutation");

    ScopedCvarInt157 cv_taa("r.VioTAA", 0);
    ScopedCvarInt157 cv_rt("r.RayTracing", 0);
    ScopedCvarInt157 cv_vsm("r.Shadow.Virtual", 0);

    UWorld* world = NewObject<UWorld>();
    UStaticMesh* cube_mesh = MakeUnitCubeMesh157(80.0f);

    auto* dyn_mat = NewObject<UMaterial>();
    dyn_mat->UseVertexColorOverride = 0;
    dyn_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.95f, 0.05f, 0.05f, 1.0f));
    dyn_mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.55f);

    AActor* hero = world->SpawnActor<AActor>(FVector(260.0, 0.0, 80.0), FRotator::ZeroRotator);
    auto* hero_smc = hero->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("HeroCube"));
    hero->SetRootComponent(hero_smc);
    hero->SetActorLocation(FVector(260.0, 0.0, 80.0));
    hero_smc->SetStaticMesh(cube_mesh);
    hero_smc->SetMaterial(0, dyn_mat);
    hero_smc->UpdateBounds();
    hero_smc->RegisterComponent();

    AActor* sun_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator(-35.0, 20.0, 0.0));
    auto* dl = sun_a->CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("Sun"));
    sun_a->SetRootComponent(dl);
    sun_a->SetActorRotation(FRotator(-35.0, 20.0, 0.0));
    dl->Intensity = 3.5f;
    dl->RegisterComponent();

    ACameraActor* cam = world->SpawnActor<ACameraActor>(FVector(-40.0, 0.0, 80.0), FRotator(0.0, 0.0, 0.0));
    cam->SetActorLocationAndRotation(FVector(-40.0, 0.0, 80.0), FRotator(0.0, 0.0, 0.0));
    cam->GetCameraComponent()->FieldOfView = 60.0f;
    APlayerController* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;
    pc->SetViewTarget(cam);

    Renderer renderer;
    CHECK(renderer.Initialize(256, 256, true, nullptr, ooo_test::PlatformTestBackendPref()));

    // Frame 1: Red cube centered in view
    FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    std::vector<uint8_t> rgba_red;
    int w = 0, h = 0;
    CHECK(renderer.ReadbackRGBA8(rgba_red, w, h));
    double r1 = 0.0, g1 = 0.0, b1 = 0.0;
    ComputeCenterMeanRgb157(rgba_red, w, h, r1, g1, b1);
    CHECK(r1 > b1 + 35.0);

    // Frame 2: Mutate material BaseColor in-place from red -> blue; per-frame FrameMatCache must NOT serve stale red!
    dyn_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.05f, 0.08f, 0.95f, 1.0f));
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    std::vector<uint8_t> rgba_blue;
    CHECK(renderer.ReadbackRGBA8(rgba_blue, w, h));
    double r2 = 0.0, g2 = 0.0, b2 = 0.0;
    ComputeCenterMeanRgb157(rgba_blue, w, h, r2, g2, b2);
    CHECK(b2 > r2 + 35.0);

    // Frame 3: Move hero actor dynamically -> GpuSceneBuffer must detect change & update prev_world_matrix!
    const uint64_t gen_before_move = renderer.GetGpuSceneBuffer().GetStats().sync_generation;
    hero->SetActorLocation(FVector(260.0, 280.0, 80.0));
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(renderer.GetGpuSceneBuffer().GetStats().sync_generation > gen_before_move);
    const uint32_t hero_slot = renderer.GetGpuSceneBuffer().FindSlot(hero_smc->ObjectId);
    CHECK(hero_slot != UINT32_MAX);
    if (hero_slot != UINT32_MAX) {
        const auto& inst = renderer.GetGpuSceneBuffer().Instances()[hero_slot];
        CHECK(std::fabs(inst.world_matrix[7] - 280.0f) < 1e-2f);
        CHECK(std::fabs(inst.prev_world_matrix[7] - 0.0f) < 1e-2f);
    }

    // Frame 4: Spawn then destroy an actor -> verify GpuSceneBuffer tracks exact active instance count
    const uint32_t active_before = renderer.GetGpuSceneBuffer().GetStats().active_instances;
    AActor* temp_a = world->SpawnActor<AActor>(FVector(260.0, -180.0, 80.0), FRotator::ZeroRotator);
    auto* temp_smc = temp_a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("TempCube"));
    temp_a->SetRootComponent(temp_smc);
    temp_a->SetActorLocation(FVector(260.0, -180.0, 80.0));
    temp_smc->SetStaticMesh(cube_mesh);
    temp_smc->SetMaterial(0, dyn_mat);
    temp_smc->UpdateBounds();
    temp_smc->RegisterComponent();
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK_EQ(renderer.GetGpuSceneBuffer().GetStats().active_instances, active_before + 1u);

    temp_a->MarkAsGarbage();
    temp_smc->MarkAsGarbage();
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK_EQ(renderer.GetGpuSceneBuffer().GetStats().active_instances, active_before);

    renderer.Shutdown();
}

// ============================================================================
// 3. Deduplicated texture streaming demand parity & live CVar responsiveness
// ============================================================================
OOO_TEST(Issue157_StreamingDemandDeduplicationAndLiveCvarResponsiveness) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue157_StreamingDemandDeduplicationAndLiveCvarResponsiveness");

    ScopedCvarInt157 cv_taa("r.VioTAA", 0);
    ScopedCvarInt157 cv_rt("r.RayTracing", 0);
    ScopedCvarInt157 cv_vsm("r.Shadow.Virtual", 0);
    ScopedCvarInt157 cv_mip("r.Streaming.MipStreaming", 1);
    ScopedCvarInt157 cv_pool("r.Streaming.PoolSizeMB", 1024);
    ScopedCvarFloat157 cv_minpx("r.Primitive.MinScreenRadiusPx", 0.0f);

    UWorld* world = NewObject<UWorld>();
    UStaticMesh* cube_mesh = MakeUnitCubeMesh157(40.0f);

    UTexture2D* tex_close_and_far = MakeCheckerTexture157(256, 220, 60, 60, 80, 200, 80);
    UTexture2D* tex_far_only = MakeCheckerTexture157(256, 60, 60, 220, 200, 200, 60);

    auto* mat_shared = NewObject<UMaterial>();
    mat_shared->UseVertexColorOverride = 0;
    mat_shared->BaseColorTexture = tex_close_and_far;

    auto* mat_far = NewObject<UMaterial>();
    mat_far->UseVertexColorOverride = 0;
    mat_far->BaseColorTexture = tex_far_only;

    // 10 far meshes + 1 close mesh sharing tex_close_and_far (closest view MUST win min desired_top_mip & max priority!)
    for (int i = 0; i < 10; ++i) {
        const FVector loc(6500.0 + i * 250.0, (i - 5) * 180.0, 40.0);
        AActor* a = world->SpawnActor<AActor>(loc, FRotator::ZeroRotator);
        auto* smc = a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("FarShared"));
        a->SetRootComponent(smc);
        a->SetActorLocation(loc);
        smc->SetStaticMesh(cube_mesh);
        smc->SetMaterial(0, mat_shared);
        smc->UpdateBounds();
        smc->RegisterComponent();
    }
    {
        const FVector loc(160.0, -40.0, 40.0);
        AActor* a = world->SpawnActor<AActor>(loc, FRotator::ZeroRotator);
        auto* smc = a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("CloseShared"));
        a->SetRootComponent(smc);
        a->SetActorLocation(loc);
        smc->SetStaticMesh(cube_mesh);
        smc->SetMaterial(0, mat_shared);
        smc->UpdateBounds();
        smc->RegisterComponent();
    }
    // 10 far-only meshes using tex_far_only
    for (int i = 0; i < 10; ++i) {
        const FVector loc(8000.0 + i * 250.0, (i - 5) * 180.0, 40.0);
        AActor* a = world->SpawnActor<AActor>(loc, FRotator::ZeroRotator);
        auto* smc = a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("FarOnly"));
        a->SetRootComponent(smc);
        a->SetActorLocation(loc);
        smc->SetStaticMesh(cube_mesh);
        smc->SetMaterial(0, mat_far);
        smc->UpdateBounds();
        smc->RegisterComponent();
    }

    ACameraActor* cam = world->SpawnActor<ACameraActor>(FVector(0.0, 0.0, 40.0), FRotator(0.0, 0.0, 0.0));
    cam->SetActorLocationAndRotation(FVector(0.0, 0.0, 40.0), FRotator(0.0, 0.0, 0.0));
    cam->GetCameraComponent()->FieldOfView = 72.0f;
    APlayerController* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;
    pc->SetViewTarget(cam);

    Renderer renderer;
    CHECK(renderer.Initialize(320, 180, true, nullptr, ooo_test::PlatformTestBackendPref()));

    FrameMetrics fm1{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm1));
    CHECK(tex_close_and_far->GpuTextureId.IsValid());
    CHECK(tex_far_only->GpuTextureId.IsValid());

    FVioTextureStreamEntry e_shared{}, e_far{};
    CHECK(renderer.TextureStreamingPool().GetEntry(tex_close_and_far->GpuTextureId, e_shared));
    CHECK(renderer.TextureStreamingPool().GetEntry(tex_far_only->GpuTextureId, e_far));
    CHECK_EQ(e_shared.desired_top_mip, 0); // Close draw dominates the 10 far draws sharing the same texture!
    CHECK(e_shared.priority > e_far.priority);
    CHECK(e_shared.desired_top_mip <= e_far.desired_top_mip);
    const uint64_t f1_used = e_shared.last_used_frame;

    // Disable mip streaming at runtime via CVar (tests cached CVar pointer live read + TouchTexture fallback!)
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.Streaming.MipStreaming"))->Set(0, ECVF_SetByCode);
    FrameMetrics fm2{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm2));
    CHECK(renderer.TextureStreamingPool().GetEntry(tex_close_and_far->GpuTextureId, e_shared));
    CHECK(e_shared.last_used_frame > f1_used);

    // Live CVar pool budget update MUST take effect immediately on the next RenderWorld call!
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.Streaming.PoolSizeMB"))->Set(256, ECVF_SetByCode);
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm2));
    CHECK_EQ(renderer.TextureStreamingPool().BudgetBytes(), 256ULL * 1024ULL * 1024ULL);

    // Live CVar MinScreenRadiusPx culling MUST take effect immediately on the next RenderWorld call!
    const uint32_t draws_no_cull = fm2.draw_calls;
    CHECK(draws_no_cull >= 20u);
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.Primitive.MinScreenRadiusPx"))->Set(40.0f, ECVF_SetByCode);
    FrameMetrics fm3{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm3));
    CHECK(fm3.draw_calls < draws_no_cull);
    CHECK(fm3.draws_culled > 0u);

    // Restoring MinScreenRadiusPx=0 immediately restores all draws!
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.Primitive.MinScreenRadiusPx"))->Set(0.0f, ECVF_SetByCode);
    FrameMetrics fm4{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm4));
    CHECK_EQ(fm4.draw_calls, draws_no_cull);

    renderer.Shutdown();
}

// ============================================================================
// 4. FVioVirtualShadowMap O(occupied-slots) ProcessPageRequests, Scroll,
//    InvalidateAll & Flat vs Packed Request Parity
// ============================================================================
OOO_TEST(Issue157_VsmOccupiedSlotPageRequestsAndScrollParity) {
    FVioVirtualShadowMap vsm_flat;
    FVioVirtualShadowMap vsm_packed;

    const FVector sun_dir = FVector(0.35, 0.45, 0.82).GetSafeNormal();
    const FVector cam0(0.0, 0.0, 150.0);
    vsm_flat.UpdateClipmaps(cam0, sun_dir);
    vsm_packed.UpdateClipmaps(cam0, sun_dir);

    constexpr uint32_t kTotalPages = FVioVirtualShadowMap::kClipmapLevels * FVioVirtualShadowMap::kPagesPerClipmap;
    std::vector<uint32_t> flat_req(kTotalPages, 0u);
    std::vector<uint32_t> packed_req(kTotalPages / 32u, 0u);

    // Request a 16x16 block in clipmap 0 + an 8x8 block in clipmap 1 (320 pages total)
    auto setReq = [&](uint32_t lvl, uint32_t vx, uint32_t vy) {
        const uint32_t idx = FVioVirtualShadowMap::FlatPageIndex(lvl, vx, vy);
        flat_req[idx] = 1u;
        packed_req[idx >> 5u] |= (1u << (idx & 31u));
    };
    for (uint32_t y = 56u; y < 72u; ++y) {
        for (uint32_t x = 56u; x < 72u; ++x) setReq(0u, x, y);
    }
    for (uint32_t y = 60u; y < 68u; ++y) {
        for (uint32_t x = 60u; x < 68u; ++x) setReq(1u, x, y);
    }

    std::vector<FVioVsmDirtyPage> dirty_flat, dirty_packed;
    vsm_flat.ProcessPageRequests(flat_req, 1u, dirty_flat, 0u);
    vsm_packed.ProcessPageRequests(packed_req, 1u, dirty_packed, 0u);
    CHECK_EQ(dirty_flat.size(), 320u);
    CHECK_EQ(dirty_packed.size(), 320u);
    CHECK(vsm_flat.GetPageTableRef() == vsm_packed.GetPageTableRef());

    // Frame 2: Identical requests -> 0 dirty pages, all 320 clean cached!
    vsm_flat.ProcessPageRequests(flat_req, 2u, dirty_flat, 0u);
    vsm_packed.ProcessPageRequests(packed_req, 2u, dirty_packed, 0u);
    CHECK_EQ(dirty_flat.size(), 0u);
    CHECK_EQ(dirty_packed.size(), 0u);
    CHECK_EQ(vsm_flat.GetStats().cached_clean_pages, 320u);
    CHECK_EQ(vsm_flat.GetStats().allocated_physical_pages, 320u);

    // Frame 3: Scroll camera across 150 steps -> verify zero slot leaks and exact flat/packed parity!
    for (int s = 1; s <= 150; ++s) {
        const FVector cam_s(static_cast<double>(s) * 45.0, static_cast<double>(s) * 20.0, 150.0);
        vsm_flat.UpdateClipmaps(cam_s, sun_dir);
        vsm_packed.UpdateClipmaps(cam_s, sun_dir);
        vsm_flat.ProcessPageRequests(flat_req, static_cast<uint64_t>(s + 2), dirty_flat, 0u);
        vsm_packed.ProcessPageRequests(packed_req, static_cast<uint64_t>(s + 2), dirty_packed, 0u);
        CHECK_EQ(dirty_flat.size(), dirty_packed.size());
        CHECK(vsm_flat.GetPageTableRef() == vsm_packed.GetPageTableRef());
    }

    // Verify page_table_ resident count matches physical pool allocated count (no phantom entries!)
    const auto st = vsm_flat.GetStats();
    uint32_t table_resident_cnt = 0u;
    for (uint32_t entry : vsm_flat.GetPageTableRef()) {
        if (FVioVirtualShadowMap::IsPageResident(entry)) ++table_resident_cnt;
    }
    CHECK_EQ(table_resident_cnt, st.allocated_physical_pages);

    // InvalidateAll must dirty every resident page (cached_clean_pages -> 0) without freeing them
    vsm_flat.InvalidateAll();
    CHECK_EQ(vsm_flat.GetStats().cached_clean_pages, 0u);
    CHECK_EQ(vsm_flat.GetStats().allocated_physical_pages, st.allocated_physical_pages);

    // Re-requesting re-renders all 320 pages cleanly
    vsm_flat.ProcessPageRequests(flat_req, 200u, dirty_flat, 0u);
    CHECK_EQ(dirty_flat.size(), 320u);
    CHECK_EQ(vsm_flat.GetStats().cached_clean_pages, 320u);
}

// ============================================================================
// 5. FVioGpuSceneBuffer adversarial regressions: Step 2 bounds fallback radius,
//    cross-thread out-of-band UpdateTransform invalidation, RemoveInstance loop
//    stability, and concurrent framework-actor classification
// ============================================================================
OOO_TEST(Issue157_GpuSceneBoundsFallbackCrossThreadAndTrackedIds) {
    // Subtest A: Step 2 (no-primitive actor) fast-path must detect bBoundsValid true -> false fallback radius change
    {
        UWorld* world = NewObject<UWorld>();
        AActor* a = world->SpawnActor<AActor>(FVector(100.0, 20.0, 30.0), FRotator::ZeroRotator);
        auto* root = a->CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
        a->SetRootComponent(root);
        a->SetActorLocation(FVector(100.0, 20.0, 30.0));
        root->Bounds = FBoxSphereBounds(FVector(100.0, 20.0, 30.0), FVector(300.0, 300.0, 300.0), 300.0);
        root->bBoundsValid = true;

        FVioGpuSceneBuffer buf;
        CHECK_EQ(buf.SyncFromWorld(world), 1u);
        CHECK_EQ(buf.SyncFromWorld(world), 0u); // primes ThreadFastCache
        const uint32_t slot = buf.FindSlot(a->ObjectId);
        CHECK(slot != UINT32_MAX);
        CHECK(std::fabs(buf.Instances()[slot].bounds_sphere[3] - 300.0f) < 1e-2f);

        // Invalidate bounds -> radius MUST fall back from 300.0f to 50.0f!
        root->bBoundsValid = false;
        const uint32_t changed = buf.SyncFromWorld(world);
        CHECK(changed >= 1u);
        CHECK(std::fabs(buf.Instances()[slot].bounds_sphere[3] - 50.0f) < 1e-2f);
    }

    // Subtest B: Cross-thread out-of-band UpdateTransform MUST invalidate another thread's fast cache
    {
        UWorld* world = NewObject<UWorld>();
        UStaticMesh* cube = MakeUnitCubeMesh157(40.0f);
        AActor* a = world->SpawnActor<AActor>(FVector(120.0, 0.0, 40.0), FRotator::ZeroRotator);
        auto* smc = a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Cube"));
        a->SetRootComponent(smc);
        a->SetActorLocation(FVector(120.0, 0.0, 40.0));
        smc->SetStaticMesh(cube);
        smc->UpdateBounds();
        smc->RegisterComponent();

        FVioGpuSceneBuffer buf;
        CHECK_EQ(buf.SyncFromWorld(world), 1u);
        CHECK_EQ(buf.SyncFromWorld(world), 0u); // primes main thread's fast cache

        // Mutate buffer from a DIFFERENT thread
        std::thread worker([&]() {
            FTransform shifted = FTransform::Identity;
            shifted.SetLocation(FVector(999.0, 0.0, 40.0));
            buf.UpdateTransform(smc->ObjectId, shifted);
        });
        worker.join();

        const uint32_t slot = buf.FindSlot(smc->ObjectId);
        CHECK(slot != UINT32_MAX);
        CHECK(std::fabs(buf.Instances()[slot].world_matrix[3] - 999.0f) < 1e-2f);

        // Main thread SyncFromWorld MUST notice out-of-band mutation and restore world transform (120.0)!
        const uint32_t changed = buf.SyncFromWorld(world);
        CHECK(changed >= 1u);
        CHECK(std::fabs(buf.Instances()[slot].world_matrix[3] - 120.0f) < 1e-2f);
    }

    // Subtest C: Repeated external RemoveInstance + SyncFromWorld must not leak or duplicate tracked state
    {
        UWorld* world = NewObject<UWorld>();
        UStaticMesh* cube = MakeUnitCubeMesh157(40.0f);
        AActor* a = world->SpawnActor<AActor>(FVector(50.0, 0.0, 40.0), FRotator::ZeroRotator);
        auto* smc = a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Cube"));
        a->SetRootComponent(smc);
        a->SetActorLocation(FVector(50.0, 0.0, 40.0));
        smc->SetStaticMesh(cube);
        smc->UpdateBounds();
        smc->RegisterComponent();

        FVioGpuSceneBuffer buf;
        for (int iter = 0; iter < 300; ++iter) {
            CHECK(buf.SyncFromWorld(world) >= 1u);
            CHECK_EQ(buf.GetStats().active_instances, 1u);
            CHECK(buf.RemoveInstance(smc->ObjectId));
            CHECK_EQ(buf.GetStats().active_instances, 0u);
        }
        CHECK(buf.SyncFromWorld(world) >= 1u);
        CHECK_EQ(buf.GetStats().active_instances, 1u);
        CHECK_EQ(buf.SyncFromWorld(world), 0u);
    }

    // Subtest D: Concurrent SyncFromWorld on two independent worlds/buffers (exercises framework-actor cache thread safety)
    {
        auto makeWorld = []() {
            UWorld* w = NewObject<UWorld>();
            w->SpawnActor<ACameraActor>(FVector(0.0, 0.0, 100.0), FRotator::ZeroRotator);
            w->SpawnActor<APlayerController>();
            w->SpawnActor<AGameModeBase>();
            w->SpawnActor<AHUD>();
            AActor* a = w->SpawnActor<AActor>(FVector(200.0, 0.0, 0.0), FRotator::ZeroRotator);
            auto* root = a->CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
            a->SetRootComponent(root);
            return w;
        };
        UWorld* w1 = makeWorld();
        UWorld* w2 = makeWorld();
        FVioGpuSceneBuffer b1, b2;
        std::thread t1([&]() {
            for (int i = 0; i < 60; ++i) b1.SyncFromWorld(w1);
        });
        std::thread t2([&]() {
            for (int i = 0; i < 60; ++i) b2.SyncFromWorld(w2);
        });
        t1.join();
        t2.join();
        CHECK_EQ(b1.GetStats().active_instances, 1u);
        CHECK_EQ(b2.GetStats().active_instances, 1u);
    }
}

// ============================================================================
// 6. Grandparent material inheritance mutation + offscreen shadow-only
//    emissive cache non-leakage across frames
// ============================================================================
OOO_TEST(Issue157_GrandparentMaterialMutationAndOffscreenEmissiveNoLeak) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue157_GrandparentMaterialMutationAndOffscreenEmissiveNoLeak");

    ScopedCvarInt157 cv_taa("r.VioTAA", 0);
    ScopedCvarInt157 cv_rt("r.RayTracing", 0);
    ScopedCvarInt157 cv_vsm("r.Shadow.Virtual", 0);
    ScopedCvarInt157 cv_autoexp("r.AutoExposure", 0);
    ScopedCvarInt157 cv_async("r.ShaderPrewarmAsync", 0);

    // Subtest A: 3-level material chain (MI_Child -> MI_Parent -> M_GrandParent)
    // Reparenting MI_Parent->ParentMaterial from neutral to water master MUST invalidate getMatNameFlags immediately!
    {
        UWorld* world = NewObject<UWorld>();
        UStaticMesh* cube_mesh = MakeUnitCubeMesh157(90.0f);

        auto* m_neutral = NewObject<UMaterial>(nullptr, FName(TEXT("M_NeutralGrandParent")));
        m_neutral->UseVertexColorOverride = 0;
        m_neutral->BlendMode = BLEND_Opaque;
        m_neutral->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.25f, 0.25f, 0.25f, 1.0f));
        m_neutral->ScalarParameters.Add(FName(TEXT("Roughness")), 0.85f);

        auto* m_water = NewObject<UMaterial>(nullptr, FName(TEXT("M_WaterGrandParent")));
        m_water->UseVertexColorOverride = 0;
        m_water->BlendMode = BLEND_Opaque;
        m_water->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.25f, 0.25f, 0.25f, 1.0f));
        m_water->ScalarParameters.Add(FName(TEXT("Roughness")), 0.85f);

        auto* mi_parent = NewObject<UMaterialInstanceConstant>(nullptr, FName(TEXT("MI_MidLayer")));
        mi_parent->ParentMaterial = m_neutral;
        auto* mi_child = NewObject<UMaterialInstanceConstant>(nullptr, FName(TEXT("MI_LeafSurface")));
        mi_child->ParentMaterial = mi_parent;

        AActor* hero = world->SpawnActor<AActor>(FVector(240.0, 0.0, 90.0), FRotator::ZeroRotator);
        auto* smc = hero->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Surface"));
        hero->SetRootComponent(smc);
        hero->SetActorLocation(FVector(240.0, 0.0, 90.0));
        smc->SetStaticMesh(cube_mesh);
        smc->SetMaterial(0, mi_child);
        smc->UpdateBounds();
        smc->RegisterComponent();

        AActor* sun_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator(-35.0, 20.0, 0.0));
        auto* dl = sun_a->CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("Sun"));
        sun_a->SetRootComponent(dl);
        sun_a->SetActorRotation(FRotator(-35.0, 20.0, 0.0));
        dl->Intensity = 3.5f;
        dl->RegisterComponent();

        AActor* sky_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* sl = sky_a->CreateDefaultSubobject<USkyLightComponent>(TEXT("Sky"));
        sky_a->SetRootComponent(sl);
        sl->Intensity = 1.8f;
        sl->RegisterComponent();

        ACameraActor* cam = world->SpawnActor<ACameraActor>(FVector(-40.0, 0.0, 120.0), FRotator(-10.0, 0.0, 0.0));
        cam->SetActorLocationAndRotation(FVector(-40.0, 0.0, 120.0), FRotator(-10.0, 0.0, 0.0));
        cam->GetCameraComponent()->FieldOfView = 60.0f;
        APlayerController* pc = world->SpawnActor<APlayerController>();
        world->FirstPlayerController = pc;
        pc->SetViewTarget(cam);

        Renderer renderer;
        CHECK(renderer.Initialize(256, 256, true, nullptr, ooo_test::PlatformTestBackendPref()));

        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        std::vector<uint8_t> rgba_neutral;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba_neutral, w, h));

        // Reparent grandparent (2 hops up from mi_child!) to M_WaterGrandParent:
        // water shader sets material_flags[2] = 1.f (animated water normal + Fresnel sky reflection)
        mi_parent->ParentMaterial = m_water;
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        std::vector<uint8_t> rgba_water;
        CHECK(renderer.ReadbackRGBA8(rgba_water, w, h));

        // Must NOT match the cached neutral frame!
        CHECK(std::memcmp(rgba_neutral.data(), rgba_water.data(), rgba_neutral.size()) != 0);

        renderer.Shutdown();
    }

    // Subtest B: Offscreen bindShadowOnlyMaterial stale sh_extra_params[2..3] emissive leak across frames
    // With RT reflections enabled (r.RayTracing=2), a mirror facing an offscreen cube behind the camera
    // reflects that offscreen cube's RT TLAS emissive radiance!
    {
        ScopedCvarInt157 cv_rt2("r.RayTracing", 2);
        ScopedCvarInt157 cv_rtq("r.RayTracing.Quality", 2);

        UWorld* world = NewObject<UWorld>();
        UStaticMesh* cube_mesh = MakeUnitCubeMesh157(90.0f);
        // Multi-section cube (2 sections) so offscreen multi-section mesh hits bindShadowOnlyMaterial(..., false)
        UStaticMesh* multi_mesh = MakeUnitCubeMesh157(90.0f);
        {
            auto& lod = multi_mesh->GetRenderData()->LODResources[0];
            FMeshSectionRange s0; s0.MaterialIndex = 0; s0.FirstIndex = 0; s0.IndexCount = 18;
            FMeshSectionRange s1; s1.MaterialIndex = 1; s1.FirstIndex = 18; s1.IndexCount = 18;
            lod.Sections.Add(s0);
            lod.Sections.Add(s1);
        }

        auto* m_mirror = NewObject<UMaterial>();
        m_mirror->UseVertexColorOverride = 0;
        m_mirror->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.95f, 0.95f, 0.95f, 1.0f));
        m_mirror->ScalarParameters.Add(FName(TEXT("Roughness")), 0.02f);
        m_mirror->ScalarParameters.Add(FName(TEXT("Metalness")), 1.0f);

        auto* m_masked = NewObject<UMaterial>();
        m_masked->UseVertexColorOverride = 0;
        m_masked->BlendMode = BLEND_Masked;
        m_masked->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.2f, 0.2f, 0.2f, 1.0f));

        auto* m_off = NewObject<UMaterial>();
        m_off->UseVertexColorOverride = 0;
        m_off->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.02f, 0.02f, 0.02f, 1.0f));
        m_off->ScalarParameters.Add(FName(TEXT("Roughness")), 0.9f);
        m_off->VectorParameters.Add(FName(TEXT("EmissiveColor")), FLinearColor(1.0f, 0.05f, 0.02f, 1.0f));
        m_off->ScalarParameters.Add(FName(TEXT("EmissiveStrength")), 10.0f);

        // Mirror directly in front of camera
        AActor* mir_a = world->SpawnActor<AActor>(FVector(240.0, 0.0, 90.0), FRotator::ZeroRotator);
        auto* mir_smc = mir_a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Mirror"));
        mir_a->SetRootComponent(mir_smc);
        mir_a->SetActorLocation(FVector(240.0, 0.0, 90.0));
        mir_smc->SetStaticMesh(cube_mesh);
        mir_smc->SetMaterial(0, m_mirror);
        mir_smc->UpdateBounds();
        mir_smc->RegisterComponent();

        // Tiny in-view corner helper using m_off (hidden on Frame 1, visible on Frame 2 -> sets mb.has_full = true)
        AActor* inview_a = world->SpawnActor<AActor>(FVector(600.0, 220.0, 220.0), FRotator::ZeroRotator);
        auto* inview_smc = inview_a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("InViewHelper"));
        inview_a->SetRootComponent(inview_smc);
        inview_a->SetActorLocation(FVector(600.0, 220.0, 220.0));
        inview_smc->SetRelativeScale3D(FVector(0.15, 0.15, 0.15));
        inview_smc->SetStaticMesh(cube_mesh);
        inview_smc->SetMaterial(0, m_off);
        inview_smc->SetVisibility(false);
        inview_smc->UpdateBounds();
        inview_smc->RegisterComponent();

        // Offscreen multi-section helper behind camera (hidden on Frame 1, visible on Frame 2 -> calls bindShadowOnlyMaterial(m_off, item, false))
        AActor* multi_off_a = world->SpawnActor<AActor>(FVector(-900.0, 400.0, 90.0), FRotator::ZeroRotator);
        auto* multi_off_smc = multi_off_a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("MultiOff"));
        multi_off_a->SetRootComponent(multi_off_smc);
        multi_off_a->SetActorLocation(FVector(-900.0, 400.0, 90.0));
        multi_off_smc->SetStaticMesh(multi_mesh);
        multi_off_smc->SetMaterial(0, m_off);
        multi_off_smc->SetMaterial(1, m_masked);
        multi_off_smc->SetVisibility(false);
        multi_off_smc->UpdateBounds();
        multi_off_smc->RegisterComponent();

        // Large offscreen single-section cube directly behind camera (reflected squarely by the mirror!)
        AActor* back_a = world->SpawnActor<AActor>(FVector(-340.0, 0.0, 90.0), FRotator::ZeroRotator);
        auto* back_smc = back_a->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("BackCube"));
        back_a->SetRootComponent(back_smc);
        back_a->SetActorLocation(FVector(-340.0, 0.0, 90.0));
        back_smc->SetRelativeScale3D(FVector(1.0, 3.0, 3.0));
        back_smc->SetStaticMesh(cube_mesh);
        back_smc->SetMaterial(0, m_off);
        back_smc->UpdateBounds();
        back_smc->RegisterComponent();

        // Dim ambient so mirror reflection is dominated by back_a's emissive state
        AActor* sun_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator(-60.0, 0.0, 0.0));
        auto* dl = sun_a->CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("Sun"));
        sun_a->SetRootComponent(dl);
        dl->Intensity = 0.05f;
        dl->RegisterComponent();

        AActor* sky_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* sl = sky_a->CreateDefaultSubobject<USkyLightComponent>(TEXT("Sky"));
        sky_a->SetRootComponent(sl);
        sl->Intensity = 0.02f;
        sl->RegisterComponent();

        ACameraActor* cam = world->SpawnActor<ACameraActor>(FVector(0.0, 0.0, 90.0), FRotator(0.0, 0.0, 0.0));
        cam->SetActorLocationAndRotation(FVector(0.0, 0.0, 90.0), FRotator(0.0, 0.0, 0.0));
        cam->GetCameraComponent()->FieldOfView = 55.0f;
        APlayerController* pc = world->SpawnActor<APlayerController>();
        world->FirstPlayerController = pc;
        pc->SetViewTarget(cam);

        Renderer renderer;
        CHECK(renderer.Initialize(256, 256, true, nullptr, ooo_test::PlatformTestBackendPref()));
        if (renderer.Device() && renderer.Device()->SupportsRayTracingApi()) {
            FrameMetrics fm{};
            // Frame 1: m_off is bright red emissive -> caches sh_extra_params[2..3] on m_off's slot!
            CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
            std::vector<uint8_t> rgba_emissive;
            int w = 0, h = 0;
            CHECK(renderer.ReadbackRGBA8(rgba_emissive, w, h));
            double r_on = 0.0, g_on = 0.0, b_on = 0.0;
            ComputeCenterMeanRgb157(rgba_emissive, w, h, r_on, g_on, b_on);

            // Frame 2: Turn OFF m_off emissive, AND enable inview_smc (sets mb.has_full=true)
            // + multi_off_smc (sets mb.has_shadow_no_em=true) BEFORE back_smc calls bindShadowOnlyMaterial(m_off, item, true)!
            m_off->VectorParameters.Add(FName(TEXT("EmissiveColor")), FLinearColor(0.0f, 0.0f, 0.0f, 1.0f));
            inview_smc->SetVisibility(true);
            multi_off_smc->SetVisibility(true);
            CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
            std::vector<uint8_t> rgba_dark;
            CHECK(renderer.ReadbackRGBA8(rgba_dark, w, h));
            double r_off = 0.0, g_off = 0.0, b_off = 0.0;
            ComputeCenterMeanRgb157(rgba_dark, w, h, r_off, g_off, b_off);

            // If RT reflection picked up back_a on Frame 1, turning emissive OFF must drop red reflection dramatically!
            if (r_on > g_on + 20.0) {
                CHECK(r_off < r_on * 0.45);
                CHECK((r_off - g_off) < 15.0);
            }
        }
        renderer.Shutdown();
    }
}

// ============================================================================
// 7. Custom-shader draw reuse in FastDrawVector / CopyDrawItemFast +
//    null material transition + CVar re-registration across Renderer restart
// ============================================================================
OOO_TEST(Issue157_CustomShaderSlotReuseAndNullMaterialReset) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Issue157_CustomShaderSlotReuseAndNullMaterialReset");

    ScopedCvarInt157 cv_taa("r.VioTAA", 0);
    ScopedCvarInt157 cv_rt("r.RayTracing", 0);
    ScopedCvarInt157 cv_vsm("r.Shadow.Virtual", 0);
    ScopedCvarInt157 cv_autoexp("r.AutoExposure", 0);
    ScopedCvarInt157 cv_async("r.ShaderPrewarmAsync", 0);

    UWorld* world = NewObject<UWorld>();
    UStaticMesh* cube_mesh = MakeUnitCubeMesh157(85.0f);

    // Custom material graph with vector param + texture + Fresnel -> forces custom shader PSO + custom_mat_params + custom_texture_ids!
    auto* mat_custom = NewObject<UMaterial>(nullptr, FName(TEXT("M_CustomGreenTest")));
    mat_custom->UseVertexColorOverride = 0;
    mat_custom->BaseColorTexture = MakeCheckerTexture157(64, 10, 235, 20, 20, 245, 30);
    mat_custom->VectorParameters.Add(FName(TEXT("TintParam")), FLinearColor(0.05f, 0.98f, 0.08f, 1.0f));
    {
        auto graph = std::make_shared<UMaterialGraph>();
        graph->name = "Issue157CustomGreen";
        FMaterialExprNode vp;
        vp.kind = EMaterialExprKind::VectorParam;
        vp.param_name = "TintParam";
        vp.vec3_value[0] = 0.05f; vp.vec3_value[1] = 0.98f; vp.vec3_value[2] = 0.08f;
        auto n_vp = graph->AddNode(vp);

        FMaterialExprNode n_r;
        n_r.kind = EMaterialExprKind::Constant;
        n_r.scalar_value = 0.45f;
        auto r_id = graph->AddNode(n_r);

        FMaterialExprNode n_fr;
        n_fr.kind = EMaterialExprKind::Fresnel;
        n_fr.scalar_value = 2.0f;
        auto fr_id = graph->AddNode(n_fr);

        FMaterialExprNode n_em;
        n_em.kind = EMaterialExprKind::Multiply;
        n_em.input_a = n_vp;
        n_em.input_b = fr_id;
        auto em_id = graph->AddNode(n_em);

        graph->BaseColor = n_vp;
        graph->Roughness = r_id;
        graph->Emissive = em_id;
        mat_custom->ExpressionGraph = graph;
    }

    auto* mat_std_blue = NewObject<UMaterial>(nullptr, FName(TEXT("M_StdBlueTest")));
    mat_std_blue->UseVertexColorOverride = 0;
    mat_std_blue->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.04f, 0.08f, 0.95f, 1.0f));
    mat_std_blue->ScalarParameters.Add(FName(TEXT("Roughness")), 0.55f);

    AActor* hero = world->SpawnActor<AActor>(FVector(250.0, 0.0, 85.0), FRotator::ZeroRotator);
    auto* hero_smc = hero->CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Hero"));
    hero->SetRootComponent(hero_smc);
    hero->SetActorLocation(FVector(250.0, 0.0, 85.0));
    hero_smc->SetStaticMesh(cube_mesh);
    hero_smc->SetMaterial(0, mat_custom);
    hero_smc->UpdateBounds();
    hero_smc->RegisterComponent();

    AActor* sun_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator(-35.0, 20.0, 0.0));
    auto* dl = sun_a->CreateDefaultSubobject<UDirectionalLightComponent>(TEXT("Sun"));
    sun_a->SetRootComponent(dl);
    sun_a->SetActorRotation(FRotator(-35.0, 20.0, 0.0));
    dl->Intensity = 3.5f;
    dl->RegisterComponent();

    ACameraActor* cam = world->SpawnActor<ACameraActor>(FVector(-40.0, 0.0, 85.0), FRotator(0.0, 0.0, 0.0));
    cam->SetActorLocationAndRotation(FVector(-40.0, 0.0, 85.0), FRotator(0.0, 0.0, 0.0));
    cam->GetCameraComponent()->FieldOfView = 60.0f;
    APlayerController* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;
    pc->SetViewTarget(cam);

    Renderer renderer;
    CHECK(renderer.Initialize(256, 256, true, nullptr, ooo_test::PlatformTestBackendPref()));

    // Frame 1: Custom shader green cube on slot 0 of both FastDrawVector and sorted_draws
    FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(mat_custom->GetEffectiveCustomShaderId().IsValid());
    std::vector<uint8_t> rgba1;
    int w = 0, h = 0;
    CHECK(renderer.ReadbackRGBA8(rgba1, w, h));
    double r1 = 0, g1 = 0, b1 = 0;
    ComputeCenterMeanRgb157(rgba1, w, h, r1, g1, b1);
    CHECK(g1 > b1 + 30.0);

    // Frame 2: Reuse EXACT slot 0 with standard blue material (tests CopyDrawItemFast custom->standard zeroing!)
    hero_smc->SetMaterial(0, mat_std_blue);
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    std::vector<uint8_t> rgba2;
    CHECK(renderer.ReadbackRGBA8(rgba2, w, h));
    double r2 = 0, g2 = 0, b2 = 0;
    ComputeCenterMeanRgb157(rgba2, w, h, r2, g2, b2);
    CHECK(b2 > g2 + 30.0);

    // Frame 3: Reuse EXACT slot 0 with nullptr material (white default, zero custom shader/params leak!)
    hero_smc->SetMaterial(0, nullptr);
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    std::vector<uint8_t> rgba3;
    CHECK(renderer.ReadbackRGBA8(rgba3, w, h));
    double r3 = 0, g3 = 0, b3 = 0;
    ComputeCenterMeanRgb157(rgba3, w, h, r3, g3, b3);
    CHECK(r3 > 80.0 && g3 > 80.0 && b3 > 80.0);
    CHECK(std::fabs(r3 - g3) < 25.0 && std::fabs(g3 - b3) < 25.0);

    // Frame 4: Swap back to custom shader green and confirm custom params still bind cleanly!
    hero_smc->SetMaterial(0, mat_custom);
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    std::vector<uint8_t> rgba4;
    CHECK(renderer.ReadbackRGBA8(rgba4, w, h));
    double r4 = 0, g4 = 0, b4 = 0;
    ComputeCenterMeanRgb157(rgba4, w, h, r4, g4, b4);
    CHECK(g4 > b4 + 30.0);

    renderer.Shutdown();

    // Re-registering a CVar between Renderer Shutdown and Initialize MUST NOT cause UAF via stale CachedCVarSlot!
    const int prev_taa = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioTAA"))->GetInt();
    IConsoleManager::Get().RegisterConsoleVariable(TEXT("r.VioTAA"), 0);
    CHECK(renderer.Initialize(128, 128, true, nullptr, ooo_test::PlatformTestBackendPref()));
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    renderer.Shutdown();
    IConsoleManager::Get().RegisterConsoleVariable(TEXT("r.VioTAA"), prev_taa);
}
