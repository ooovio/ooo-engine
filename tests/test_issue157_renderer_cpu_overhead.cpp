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
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInterface.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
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
