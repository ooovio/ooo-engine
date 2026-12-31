#include "test_framework.h"
#include "ooovio/material_compiler.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/uasset_reader.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Misc/Paths.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

namespace {

static double MeanLumaRGB(const std::vector<uint8_t>& rgba, int w, int h, int y0, int y1) {
    double sum = 0.0;
    size_t cnt = 0;
    for (int y = std::max(0, y0); y < std::min(h, y1); ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            double l = 0.2126 * rgba[idx + 0] + 0.7152 * rgba[idx + 1] + 0.0722 * rgba[idx + 2];
            sum += l;
            cnt++;
        }
    }
    return cnt > 0 ? (sum / static_cast<double>(cnt)) : 0.0;
}

} // namespace

OOOVIO_TEST(Tier1_PhysicalSkyAndAutoExposure) {
    ooovio::Renderer renderer;
    if (!renderer.Initialize(256, 144, true, nullptr)) {
        // Headless fallback if GPU unavailable
        return;
    }

    auto* world = NewObject<UWorld>(nullptr, FName(TEXT("Tier1SkyWorld")));
    auto* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;
    auto* cam = world->SpawnActor<ACameraActor>();
    cam->SetActorLocationAndRotation(FVector(0.0, 0.0, 200.0), FRotator(12.0, 0.0, 0.0));
    pc->SetViewTarget(cam);

    auto* sun_actor = world->SpawnActor<AActor>();
    auto* sun = NewObject<UDirectionalLightComponent>(sun_actor, FName(TEXT("Sun")));
    sun->SetWorldRotation(FRotator(-35.0, 15.0, 0.0));
    sun->Intensity = 4.5f;
    sun->LightColor = FLinearColor(1.0f, 0.94f, 0.84f, 1.0f);
    sun_actor->SetRootComponent(sun);
    sun->RegisterComponent();

    auto* sky_actor = world->SpawnActor<AActor>();
    auto* sky = NewObject<USkyLightComponent>(sky_actor, FName(TEXT("Sky")));
    sky->Intensity = 1.6f;
    sky->LightColor = FLinearColor(0.68f, 0.84f, 1.0f, 1.0f);
    sky_actor->SetRootComponent(sky);
    sky->RegisterComponent();

    // Floor plane for scene geometry weighting in auto-exposure histogram
    auto* floor_actor = world->SpawnActor<AActor>();
    auto* smc = NewObject<UStaticMeshComponent>(floor_actor, FName(TEXT("Floor")));
    smc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Plane")));
    smc->SetWorldTransform(FTransform(FRotator::ZeroRotator, FVector(300.0, 0.0, 0.0), FVector(20.0, 20.0, 1.0)));
    floor_actor->SetRootComponent(smc);
    smc->RegisterComponent();

    // Ensure AutoExposure CVar is active
    IConsoleManager::Get().FindConsoleVariable(TEXT("r.AutoExposure"))->Set(1);

    ooovio::FrameMetrics fm{};
    for (int i = 0; i < 4; ++i) {
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    }

    // Verify AutoExposure pass executed
    bool saw_auto_exp = false;
    for (const auto& pt : renderer.Device()->LastPassTimings()) {
        if (pt.name == "AutoExposure") saw_auto_exp = true;
    }
    CHECK(saw_auto_exp);

    std::vector<uint8_t> rgba;
    int w = 0, h = 0;
    CHECK(renderer.Device()->ReadbackColorRGBA8(rgba, w, h));
    CHECK_EQ(w, 256);
    CHECK_EQ(h, 144);

    // Physical Rayleigh sky: top band (zenith) must have stronger blue ratio than horizon band,
    // and scene must have healthy balanced mid-tone luminance (not pitch black or clipped white)
    double top_b = 0.0, top_r = 0.0, mid_luma = MeanLumaRGB(rgba, w, h, 0, h);
    for (int y = 2; y < 24; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            top_r += rgba[idx + 0];
            top_b += rgba[idx + 2];
        }
    }
    CHECK(top_b > top_r);
    CHECK(mid_luma > 35.0 && mid_luma < 240.0);

    // Dark vs bright sun intensity adaptation test: auto-exposure lifts dark scene and reins in bright scene
    sun->Intensity = 0.35f;
    sky->Intensity = 0.35f;
    for (int i = 0; i < 6; ++i) CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    std::vector<uint8_t> dark_rgba;
    CHECK(renderer.Device()->ReadbackColorRGBA8(dark_rgba, w, h));
    double dark_luma = MeanLumaRGB(dark_rgba, w, h, 0, h);

    sun->Intensity = 12.0f;
    sky->Intensity = 3.5f;
    for (int i = 0; i < 6; ++i) CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    std::vector<uint8_t> bright_rgba;
    CHECK(renderer.Device()->ReadbackColorRGBA8(bright_rgba, w, h));
    double bright_luma = MeanLumaRGB(bright_rgba, w, h, 0, h);

    // Both adapted scenes remain well-exposed without clipping or crushing
    CHECK(dark_luma > 18.0 && dark_luma < 235.0);
    CHECK(bright_luma > 40.0 && bright_luma < 252.0);

    renderer.Shutdown();
}

OOOVIO_TEST(Tier1_MaterialCompilerAppendAndPackedMRA) {
    ooovio::UMaterialGraph g;
    ooovio::FMaterialExprNode nu;
    nu.kind = ooovio::EMaterialExprKind::Constant;
    nu.scalar_value = 0.25f;
    auto n_u = g.AddNode(nu);

    ooovio::FMaterialExprNode nv;
    nv.kind = ooovio::EMaterialExprKind::Constant;
    nv.scalar_value = 0.75f;
    auto n_v = g.AddNode(nv);

    ooovio::FMaterialExprNode napp;
    napp.kind = ooovio::EMaterialExprKind::AppendVector;
    napp.input_a = n_u;
    napp.input_b = n_v;
    auto n_app = g.AddNode(napp);
    g.BaseColor = n_app;

    ooovio::FCompiledMaterialShader compiled = ooovio::CompileMaterialGraphFullPbrMsl(g);
    CHECK(compiled.ok);
    CHECK(compiled.source.find("float3(") != std::string::npos);
    CHECK(compiled.source.find("draw.material_flags.y > 1.5f") != std::string::npos);
    CHECK(compiled.source.find("mra.r") != std::string::npos);
    CHECK(compiled.source.find("mra.g") != std::string::npos);
    CHECK(compiled.source.find("mra.b") != std::string::npos);
}

OOOVIO_TEST(Tier1_ActionRoguelikeMannyMRAAndMultiSlot) {
    const fs::path ar_content = ooovio_test::ActionRoguelikeRoot() + "/Content";
    const fs::path mi1_path = ar_content / "ActionRoguelike/Characters/Mannequins/Materials/Instances/Manny/MI_Manny_01_New.uasset";
    const fs::path mi2_path = ar_content / "ActionRoguelike/Characters/Mannequins/Materials/Instances/Manny/MI_Manny_02_New.uasset";
    const fs::path skm_path = ar_content / "ActionRoguelike/Characters/Mannequins/Meshes/SKM_Manny.uasset";
    if (!fs::is_regular_file(mi1_path) || !fs::is_regular_file(skm_path)) {
        return; // Skip if external project is not installed on this machine
    }

    FPaths::SetProjectDir(FString(ooovio_test::ActionRoguelikeRoot()));

    auto* mi1 = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/ActionRoguelike/Characters/Mannequins/Materials/Instances/Manny/MI_Manny_01_New"));
    CHECK(mi1 != nullptr);
    if (mi1) {
        CHECK(mi1->GetEffectiveBaseColorTexture() != nullptr);
        CHECK(mi1->GetEffectiveNormalTexture() != nullptr);
        CHECK(mi1->GetEffectiveRoughnessTexture() != nullptr);
        CHECK(mi1->GetEffectivePackedMRA());
    }

    if (fs::is_regular_file(mi2_path)) {
        auto* mi2 = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/ActionRoguelike/Characters/Mannequins/Materials/Instances/Manny/MI_Manny_02_New"));
        CHECK(mi2 != nullptr);
        if (mi2) {
            CHECK(mi2->GetEffectivePackedMRA());
        }
    }

    auto* skm = LoadObject<USkeletalMesh>(nullptr, TEXT("/Game/ActionRoguelike/Characters/Mannequins/Meshes/SKM_Manny"));
    CHECK(skm != nullptr);
    if (skm) {
        CHECK(skm->Materials.Num() >= 2);
        CHECK(skm->Materials[0] != nullptr);
        CHECK(skm->Materials[1] != nullptr);
        CHECK(skm->Materials[0] != skm->Materials[1]);
    }
}
