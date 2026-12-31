#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooovio/material_compiler.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/vio_virtual_texture.h"
#include "ooovio/vio_groom.h"
#include "ooovio/vio_sdf_gi.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/renderer.h"
#include "ue/CoreMinimal.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/LightPostExt.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Misc/Paths.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

OOOVIO_TEST(P1_All26NewMaterialExpressionsWpoSubstrateAndHairCompile) {
    using namespace ooovio;

    // 1. Build a rich graph exercising all 26 new EMaterialExprKind nodes + WPO + LayeredSubstrate
    UMaterialGraph g;
    g.name = "M_P1_All26_Substrate_WPO";
    g.shading_model = EMaterialShadingModel::LayeredSubstrate;

    auto addConst = [&](float v) {
        FMaterialExprNode n;
        n.kind = EMaterialExprKind::Constant;
        n.scalar_value = v;
        return g.AddNode(std::move(n));
    };
    auto addConst3 = [&](float x, float y, float z) {
        FMaterialExprNode n;
        n.kind = EMaterialExprKind::Constant3;
        n.vec3_value[0] = x; n.vec3_value[1] = y; n.vec3_value[2] = z;
        return g.AddNode(std::move(n));
    };

    Uuid7 c_half = addConst(0.5f);
    Uuid7 c_neg  = addConst(-0.35f);
    Uuid7 c_hi   = addConst(1.75f);
    Uuid7 c_colA = addConst3(0.8f, 0.4f, 0.2f);
    Uuid7 c_colB = addConst3(0.2f, 0.5f, 0.9f);
    auto make0 = [&](EMaterialExprKind k) {
        FMaterialExprNode n; n.kind = k; return g.AddNode(std::move(n));
    };
    Uuid7 c_uv   = make0(EMaterialExprKind::TexCoord);
    Uuid7 c_time = make0(EMaterialExprKind::Time);
    Uuid7 c_wpos = make0(EMaterialExprKind::WorldPosition);
    Uuid7 c_opos = make0(EMaterialExprKind::ObjectPosition);
    Uuid7 c_cpos = make0(EMaterialExprKind::CameraPosition);
    Uuid7 c_vnrm = make0(EMaterialExprKind::VertexNormalWS);
    Uuid7 c_pnrm = make0(EMaterialExprKind::PixelNormalWS);

    auto make1 = [&](EMaterialExprKind k, Uuid7 a) {
        FMaterialExprNode n; n.kind = k; n.input_a = a; return g.AddNode(std::move(n));
    };
    auto make2 = [&](EMaterialExprKind k, Uuid7 a, Uuid7 b) {
        FMaterialExprNode n; n.kind = k; n.input_a = a; n.input_b = b; return g.AddNode(std::move(n));
    };
    auto make3 = [&](EMaterialExprKind k, Uuid7 a, Uuid7 b, Uuid7 c) {
        FMaterialExprNode n; n.kind = k; n.input_a = a; n.input_b = b; n.input_c = c; return g.AddNode(std::move(n));
    };

    Uuid7 n_abs   = make1(EMaterialExprKind::Abs, c_neg);
    Uuid7 n_flr   = make1(EMaterialExprKind::Floor, c_hi);
    Uuid7 n_frc   = make1(EMaterialExprKind::Frac, c_hi);
    Uuid7 n_ceil  = make1(EMaterialExprKind::Ceil, c_half);
    Uuid7 n_min   = make2(EMaterialExprKind::Min, n_abs, n_frc);
    Uuid7 n_max   = make2(EMaterialExprKind::Max, n_min, c_half);
    Uuid7 n_dist  = make2(EMaterialExprKind::Distance, c_wpos, c_opos);
    Uuid7 n_cross = make2(EMaterialExprKind::Cross, c_vnrm, c_pnrm);
    Uuid7 n_refl  = make2(EMaterialExprKind::Reflect, c_vnrm, c_pnrm);
    Uuid7 n_xform = make1(EMaterialExprKind::TransformVector, n_refl);
    Uuid7 n_rot   = make2(EMaterialExprKind::Rotator, c_uv, c_time);
    Uuid7 n_bump  = make2(EMaterialExprKind::BumpOffset, n_rot, n_max);
    Uuid7 n_wat   = make2(EMaterialExprKind::WorldAlignedTexture, c_wpos, c_hi);
    Uuid7 n_desat = make2(EMaterialExprKind::Desaturation, n_wat, n_max);
    Uuid7 n_bb    = make1(EMaterialExprKind::BlackBody, addConst(4500.0f));
    Uuid7 n_noise = make1(EMaterialExprKind::Noise, c_wpos);
    Uuid7 n_smask = make3(EMaterialExprKind::SphereMask, c_wpos, c_cpos, addConst(500.0f));
    Uuid7 n_sstep = make3(EMaterialExprKind::SmoothStep, c_half, n_ceil, n_noise);
    Uuid7 n_dfade = make2(EMaterialExprKind::DepthFade, c_half, addConst(100.0f));

    FMaterialExprNode sw_param;
    sw_param.kind = EMaterialExprKind::StaticSwitchParam;
    sw_param.param_name = "UseWarmColor";
    sw_param.static_switch_default = true;
    sw_param.input_a = c_colA;
    sw_param.input_b = c_colB;
    Uuid7 n_ssw = g.AddNode(std::move(sw_param));

    FMaterialExprNode sw_node;
    sw_node.kind = EMaterialExprKind::Switch;
    sw_node.static_switch_default = false;
    sw_node.input_a = n_desat;
    sw_node.input_b = n_ssw;
    Uuid7 n_sw = g.AddNode(std::move(sw_node));

    FMaterialExprNode if_node;
    if_node.kind = EMaterialExprKind::If;
    if_node.input_a = n_sstep;
    if_node.input_b = c_half;
    if_node.input_c = n_sw;
    if_node.input_d = n_bb;
    if_node.input_e = n_xform;
    Uuid7 n_if = g.AddNode(std::move(if_node));

    FMaterialExprNode tex_node;
    tex_node.kind = EMaterialExprKind::TextureSample;
    tex_node.input_a = n_bump;
    Uuid7 n_tex = g.AddNode(std::move(tex_node));

    Uuid7 n_base = make3(EMaterialExprKind::Lerp, n_if, n_tex, n_smask);
    Uuid7 n_rough = make1(EMaterialExprKind::Saturate, make2(EMaterialExprKind::Multiply, n_dfade, n_flr));
    Uuid7 n_ao = make1(EMaterialExprKind::Saturate, make2(EMaterialExprKind::Add, n_dist, c_half));
    Uuid7 n_wpo = make2(EMaterialExprKind::Multiply, n_cross, make1(EMaterialExprKind::Sin, c_time));

    g.BaseColor = n_base;
    g.Roughness = n_rough;
    g.AmbientOcclusion = n_ao;
    g.Specular = c_half;
    g.Refraction = addConst(1.33f);
    g.FuzzColor = c_colB;
    g.FuzzRoughness = c_half;
    g.SecondLayerBaseColor = c_colA;
    g.SecondLayerRoughness = addConst(0.15f);
    g.SecondLayerWeight = addConst(0.4f);
    g.WorldPositionOffset = n_wpo;

    // Compile to both HLSL and Full PBR Metal MSL
    FCompiledMaterialShader hlsl = CompileMaterialGraph(g, EShaderTargetLang::DirectX12HLSL);
    CHECK(hlsl.ok);
    CHECK(hlsl.source.find("EvaluateMaterial") != std::string::npos);

    FCompiledMaterialShader msl = CompileMaterialGraphFullPbrMsl(g);
    CHECK(msl.ok);
    CHECK(msl.has_vertex_wpo);
    CHECK(msl.source.find("custom_pbr_vs") != std::string::npos);
    CHECK(msl.source.find("custom_pbr_fs") != std::string::npos);

    // 2. Also compile HairStrand shading model
    UMaterialGraph hair_g;
    hair_g.name = "M_P1_HairStrand";
    hair_g.shading_model = EMaterialShadingModel::HairStrand;
    FMaterialExprNode hc;
    hc.kind = EMaterialExprKind::Constant3;
    hc.vec3_value[0] = 0.25f; hc.vec3_value[1] = 0.14f; hc.vec3_value[2] = 0.08f;
    hair_g.BaseColor = hair_g.AddNode(std::move(hc));
    FCompiledMaterialShader hair_msl = CompileMaterialGraphFullPbrMsl(hair_g);
    CHECK(hair_msl.ok);

    // 3. Live Metal 3 PSO compilation of BOTH shaders (verifies 0 MSL syntax/type errors on Apple Silicon GPU!)
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("P1_MaterialPsoCompile");
    auto rhi = ooovio_test::CreatePlatformTestRHIDevice();
    if (rhi && rhi->Initialize(128, 128, true, nullptr)) {
#ifdef _WIN32
        FCompiledMaterialShader g_sh = CompileMaterialGraphFullPbrHlsl(g);
        FCompiledMaterialShader hair_sh = CompileMaterialGraphFullPbrHlsl(hair_g);
        CHECK(g_sh.ok && hair_sh.ok);
        CHECK(rhi->CompileCustomMaterialShader(g.graph_id, g_sh.source, false));
        CHECK(rhi->CompileCustomMaterialShader(hair_g.graph_id, hair_sh.source, false));
#else
        CHECK(rhi->CompileCustomMaterialShader(g.graph_id, msl.source, false));
        CHECK(rhi->CompileCustomMaterialShader(hair_g.graph_id, hair_msl.source, false));
#endif
        rhi->Shutdown();
    }
}

OOOVIO_TEST(P1_RealActionRoguelikeChestMaterialAndMaterialFunctionInlining) {
    using namespace ooovio;
    const std::string ar_root = ooovio_test::ActionRoguelikeRoot();
    const std::string chest_mat = ar_root + "/Content/ExampleContent/Materials/M_Treasure_Chest.uasset";
    const std::string mf_path   = ar_root + "/Content/ActionRoguelike/Materials/MF_HitFlashDemo.uasset";
    std::error_code ec;
    if (!fs::is_regular_file(chest_mat, ec)) OOOVIO_SKIP_TEST("optional sample project not present");

    FPaths::SetProjectDir(FString(ar_root));

    // 1. Parse MF_HitFlashDemo MaterialFunction
    if (fs::is_regular_file(mf_path, ec)) {
        ParsedUAsset mf_parsed;
        CHECK(LoadUAssetFile(mf_path, mf_parsed, true));
        CHECK(mf_parsed.has_material);
        CHECK(mf_parsed.material.graph.nodes.size() >= 3u);
    }

    // 2. Parse M_Treasure_Chest and compile its real expression graph to Metal 3 PSO
    ParsedUAsset chest_parsed;
    CHECK(LoadUAssetFile(chest_mat, chest_parsed, true));
    CHECK(chest_parsed.has_material);
    CHECK(!chest_parsed.material.uses_vertex_color);
    CHECK(!chest_parsed.material.graph.BaseColor.IsNil());
    CHECK(chest_parsed.material.graph.nodes.size() >= 6u);

    FCompiledMaterialShader chest_msl = CompileMaterialGraphFullPbrMsl(chest_parsed.material.graph);
    CHECK(chest_msl.ok);

    // 3. Render a cube with loaded M_Treasure_Chest and verify NO bright magenta mask artifact!
    auto* mat = LoadObject<UMaterialInterface>(nullptr, "/Game/ExampleContent/Materials/M_Treasure_Chest");
    CHECK(mat != nullptr);

    UWorld* world = NewObject<UWorld>(nullptr, TEXT("P1ChestTestWorld"));
    auto* dl_actor = world->SpawnActor<AActor>(FVector(0, 0, 500), FRotator(-45, 30, 0));
    auto* dl = NewObject<UDirectionalLightComponent>(dl_actor, TEXT("Sun"));
    dl->Intensity = 4.0f;
    dl->SetWorldRotation(FRotator(-45, 30, 0));
    dl->RegisterComponent();

    auto* cube_actor = world->SpawnActor<AActor>(FVector(0, 0, 0), FRotator::ZeroRotator);
    auto* smc = NewObject<UStaticMeshComponent>(cube_actor, TEXT("ChestCube"));
    smc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Cube"));
    smc->SetMaterial(0, mat);
    smc->RegisterComponent();

    auto* cam = world->SpawnActor<ACameraActor>(FVector(-220, 0, 40), FRotator(-10, 0, 0));
    auto* pc = world->SpawnActor<APlayerController>();
    pc->SetViewTarget(cam);
    world->FirstPlayerController = pc;

    Renderer renderer;
    if (renderer.Initialize(256, 144, true, nullptr, ooovio_test::PlatformTestBackendPref())) {
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        if (renderer.PendingAsyncShaderCount() > 0) {
            renderer.WaitForAsyncShaders();
            CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        }
        CHECK(mat->GetEffectiveCustomShaderId().IsValid());

        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        CHECK_EQ(w, 256);
        CHECK_EQ(h, 144);

        // Center pixel hits the cube; verify it is NOT raw magenta (R high, B high, G near 0)
        const size_t idx = (static_cast<size_t>(h / 2) * static_cast<size_t>(w) + static_cast<size_t>(w / 2)) * 4u;
        const int r = rgba[idx + 0];
        const int g = rgba[idx + 1];
        const int b = rgba[idx + 2];
        const bool is_magenta_mask = (r > 180 && b > 180 && g < 60);
        CHECK(!is_magenta_mask);

        renderer.Shutdown();
    }
}

OOOVIO_TEST(P1_VirtualTexturePoolTilingLruAndRvtBaking) {
    using namespace ooovio;

    FVioVirtualTexturePool pool(4, 4, 128); // 16 physical tiles (512x512 atlas)
    Uuid7 vt_id = pool.RegisterVirtualTexture(16384, 16384, true);
    CHECK(vt_id.IsValid());

    // Request and bake a runtime virtual tile
    pool.RequestTile(vt_id, 0, 5, 7, 1);
    auto reqs = pool.ConsumePendingRequests();
    CHECK_EQ(reqs.size(), static_cast<size_t>(1));

    bool baked = pool.BakeRuntimeVirtualTile(
        vt_id, 0, 5, 7, 1,
        [](float u, float v) {
            return FLinearColor(std::clamp(u, 0.0f, 1.0f), std::clamp(v, 0.0f, 1.0f), 180.0f / 255.0f, 1.0f);
        });
    CHECK(baked);
    CHECK(pool.IsTileResident(vt_id, 0, 5, 7));

    // Sample through indirection page table
    uint8_t sampled[4] = {0, 0, 0, 0};
    const float u = (5.5f * 128.0f) / 16384.0f;
    const float v = (7.5f * 128.0f) / 16384.0f;
    CHECK(pool.SampleVirtualTextureRGBA8(vt_id, u, v, 0, sampled));
    CHECK(sampled[2] >= 178 && sampled[2] <= 182);
    CHECK_EQ(sampled[3], static_cast<uint8_t>(255));

    // Fill pool past 16 tiles to verify LRU eviction
    std::vector<uint8_t> solid_tile(128u * 128u * 4u, 200u);
    for (uint32_t i = 0; i < 20u; ++i) {
        CHECK(pool.UploadTileRGBA8(vt_id, 0, 10u + i, 2u, solid_tile.data(), 2u + i));
    }
    auto stats = pool.GetStats();
    CHECK_EQ(stats.used_physical_tiles, 16u);
    CHECK(stats.eviction_count >= 5u);
}

OOOVIO_TEST(P1_GroomHairStrandsPhysicsAndTranslucentRefractionRender) {
    using namespace ooovio;

    auto* groom_asset = NewObject<UVioGroomAsset>(nullptr, TEXT("TestGroom"));
    groom_asset->GenerateProceduralGroom(48, 8, 28.0f, 12.0f);
    CHECK_EQ(groom_asset->GetStrandCount(), 48);

    UWorld* world = NewObject<UWorld>(nullptr, TEXT("P1GroomRefractWorld"));
    auto* dl_actor = world->SpawnActor<AActor>(FVector(0, 0, 400), FRotator(-50, 20, 0));
    auto* dl = NewObject<UDirectionalLightComponent>(dl_actor, TEXT("Sun"));
    dl->Intensity = 4.0f;
    dl->SetWorldRotation(FRotator(-50, 20, 0));
    dl->RegisterComponent();

    auto* g_actor = world->SpawnActor<AActor>(FVector(0, -40, 20), FRotator::ZeroRotator);
    auto* gc = NewObject<UVioGroomComponent>(g_actor, TEXT("HairComp"));
    gc->SetGroomAsset(groom_asset);
    gc->RegisterComponent();

    FVector3f tip_before = gc->GetSimulatedStrands()[0].points.back();
    FVector3f root_before = gc->GetSimulatedStrands()[0].points.front();
    for (int i = 0; i < 15; ++i) {
        gc->TickGroom(1.0f / 60.0f, FVector(350.0, 120.0, 0.0));
    }
    FVector3f tip_after = gc->GetSimulatedStrands()[0].points.back();
    FVector3f root_after = gc->GetSimulatedStrands()[0].points.front();

    // Root vertex 0 remains pinned while tip displaces under gravity + wind
    CHECK_NEAR(root_after.X, root_before.X, 1e-4f);
    CHECK_NEAR(root_after.Y, root_before.Y, 1e-4f);
    CHECK_NEAR(root_after.Z, root_before.Z, 1e-4f);
    float disp = std::sqrt((tip_after.X - tip_before.X) * (tip_after.X - tip_before.X) +
                           (tip_after.Y - tip_before.Y) * (tip_after.Y - tip_before.Y) +
                           (tip_after.Z - tip_before.Z) * (tip_after.Z - tip_before.Z));
    CHECK(disp > 0.5f);

    // Add translucent glass/potion sphere to exercise translucent scene-color refraction pass
    auto* trans_mat = NewObject<UMaterial>(nullptr, TEXT("RefractGlass"));
    trans_mat->BlendMode = BLEND_Translucent;
    trans_mat->ScalarParameters.Add(FName(TEXT("Opacity")), 0.45f);
    trans_mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.08f);
    trans_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.25f, 0.75f, 0.95f, 1.0f));

    auto* sphere_actor = world->SpawnActor<AActor>(FVector(0, 45, 20), FRotator::ZeroRotator);
    auto* smc = NewObject<UStaticMeshComponent>(sphere_actor, TEXT("GlassSphere"));
    smc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Sphere"));
    smc->SetMaterial(0, trans_mat);
    smc->RegisterComponent();

    auto* cam = world->SpawnActor<ACameraActor>(FVector(-240, 0, 40), FRotator(-8, 0, 0));
    auto* pc = world->SpawnActor<APlayerController>();
    pc->SetViewTarget(cam);
    world->FirstPlayerController = pc;

    Renderer renderer;
    if (renderer.Initialize(256, 144, true, nullptr, ooovio_test::PlatformTestBackendPref())) {
        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        CHECK(fm.draw_calls >= 2u);
        CHECK(fm.triangles > 100u);
        renderer.Shutdown();
    }
}

OOOVIO_TEST(P1_CustomCodeNamedInputsHlslToMslAndRootFailureCache) {
    using namespace ooovio;

    // 1. Verify CustomCode with named inputs (Coord, Fur) + HLSL ddx/ddy/frac/lerp compiles cleanly on Metal 3
    UMaterialGraph g;
    g.name = "M_CustomFurHlsl";
    Uuid7 n_uv  = g.AddNode({.kind = EMaterialExprKind::TexCoord});
    Uuid7 n_fur = g.AddNode({.kind = EMaterialExprKind::Constant3, .vec3_value = {0.65f, 0.42f, 0.28f}});
    FMaterialExprNode cn;
    cn.kind = EMaterialExprKind::CustomCode;
    cn.custom_output_type = 3;
    cn.custom_inputs = {
        {"Coord", n_uv, 0},
        {"Fur",   n_fur, 0},
    };
    cn.custom_code =
        "float2 a = ddx(Coord), b = ddy(Coord);\n"
        "float2 dh = float2(ddx(Fur.x), ddy(Fur.x));\n"
        "float g = frac(length(a) + length(b) + length(dh));\n"
        "return lerp(Fur, float3(0.9, 0.85, 0.7), saturate(g));";
    g.BaseColor = g.AddNode(cn);

    FCompiledMaterialShader msl = CompileMaterialGraphFullPbrMsl(g);
    CHECK(msl.ok);
    CHECK(msl.source.find("dfdx(Coord)") != std::string::npos);
    CHECK(msl.source.find("dfdy(Coord)") != std::string::npos);
    CHECK(msl.source.find("fract(") != std::string::npos);
    CHECK(msl.source.find("mix(") != std::string::npos);
    CHECK(msl.source.find("float2 Coord") != std::string::npos);
    CHECK(msl.source.find("float3 Fur") != std::string::npos);

    Renderer renderer;
    if (renderer.Initialize(128, 128, true, nullptr, ooovio_test::PlatformTestBackendPref())) {
#ifdef _WIN32
        FCompiledMaterialShader plat_sh = CompileMaterialGraphFullPbrHlsl(g);
        CHECK(plat_sh.ok);
        CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), plat_sh.source, false));
#else
        CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), msl.source, false));
#endif

        // 2. Verify failing parent UMaterial is cached by root_m->ObjectId across multiple child MICs
        auto* bad_parent = NewObject<UMaterial>(nullptr, TEXT("M_BadCustomParent"));
        auto bad_g = std::make_shared<UMaterialGraph>();
        bad_g->name = "M_BadCustomParent";
        FMaterialExprNode bad_cn;
        bad_cn.kind = EMaterialExprKind::CustomCode;
        bad_cn.custom_code = "return TotallyUndeclaredSymbolXYZ;";
        bad_g->BaseColor = bad_g->AddNode(bad_cn);
        bad_parent->ExpressionGraph = bad_g;

        auto* mic1 = NewObject<UMaterialInstanceConstant>(nullptr, TEXT("MI_BadChild1"));
        mic1->ParentMaterial = bad_parent;
        auto* mic2 = NewObject<UMaterialInstanceConstant>(nullptr, TEXT("MI_BadChild2"));
        mic2->ParentMaterial = bad_parent;

        UWorld* world = NewObject<UWorld>(nullptr, TEXT("P1RootFailCacheWorld"));
        auto* cam = world->SpawnActor<ACameraActor>(FVector(-250, 0, 50), FRotator(-5, 0, 0));
        auto* pc = world->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam);
        world->FirstPlayerController = pc;

        auto* a1 = world->SpawnActor<AActor>(FVector(0, -60, 0), FRotator::ZeroRotator);
        auto* c1 = NewObject<UStaticMeshComponent>(a1, TEXT("C1"));
        c1->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Cube"));
        c1->SetMaterial(0, mic1);
        c1->RegisterComponent();

        auto* a2 = world->SpawnActor<AActor>(FVector(0, 60, 0), FRotator::ZeroRotator);
        auto* c2 = NewObject<UStaticMeshComponent>(a2, TEXT("C2"));
        c2->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Cube"));
        c2->SetMaterial(0, mic2);
        c2->RegisterComponent();

        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        CHECK(!mic1->CustomShaderId.IsValid());
        CHECK(!mic2->CustomShaderId.IsValid());
        CHECK(fm.draw_calls >= 2u);
        renderer.Shutdown();
    }
}

OOOVIO_TEST(P1_PhotorealismIblContactShadowsFoliageAndHlslAttributes) {
    using namespace ooovio;

    // 1. Verify HLSL [unroll] + scalar .x swizzles (Fur.x, Seconds.x, Clock.x) compile cleanly to Metal 3
    UMaterialGraph g;
    g.name = "M_HlslUnrollAndScalarSwizzle";
    Uuid7 n_uv = g.AddNode({.kind = EMaterialExprKind::TexCoord});
    Uuid7 n_fur = g.AddNode({.kind = EMaterialExprKind::Constant, .scalar_value = 0.55f});
    Uuid7 n_sec = g.AddNode({.kind = EMaterialExprKind::Time});
    FMaterialExprNode cn;
    cn.kind = EMaterialExprKind::CustomCode;
    cn.custom_output_type = 3;
    cn.custom_inputs = {
        {"Coord",   n_uv,  0},
        {"Fur",     n_fur, 0},
        {"Seconds", n_sec, 0},
        {"Clock",   n_sec, 0},
    };
    cn.custom_code =
        "float acc = 0.0;\n"
        "[unroll] for(int i=0;i<2;i++){\n"
        "  float u = 2.0 * Coord.x - 0.57 * Seconds.x + Clock.x * 0.1 + float(i);\n"
        "  acc += frac(u) * Fur.x;\n"
        "}\n"
        "float2 dh = float2(ddx(Fur.x), ddy(Fur.x));\n"
        "return float3(saturate(acc), saturate(length(dh)), 0.35);";
    g.BaseColor = g.AddNode(cn);

    FCompiledMaterialShader msl = CompileMaterialGraphFullPbrMsl(g);
    CHECK(msl.ok);
    CHECK(msl.source.find("[unroll]") == std::string::npos);
    CHECK(msl.source.find("Seconds.x") == std::string::npos);
    CHECK(msl.source.find("Clock.x") == std::string::npos);
    CHECK(msl.source.find("Fur.x") == std::string::npos);

    Renderer renderer;
    if (renderer.Initialize(256, 144, true, nullptr, ooovio_test::PlatformTestBackendPref())) {
#ifdef _WIN32
        FCompiledMaterialShader plat_sh = CompileMaterialGraphFullPbrHlsl(g);
        CHECK(plat_sh.ok);
        CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), plat_sh.source, false));
#else
        CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), msl.source, false));
#endif

        // 2. Verify HDR Sky Cubemap IBL pass + large-radius shadow caster + sunlit-vs-shadow contrast + foliage & water
        UWorld* world = NewObject<UWorld>(nullptr, TEXT("P1PhotorealWorld"));
        auto* sun_a = world->SpawnActor<AActor>(FVector(0, 0, 1000), FRotator(-45, -75, 0));
        auto* sun = NewObject<UDirectionalLightComponent>(sun_a, TEXT("Sun"));
        sun_a->SetRootComponent(sun);
        sun->Intensity = 3.5f;
        sun->LightColor = FLinearColor(1.0f, 0.96f, 0.88f, 1.0f);
        sun->SetWorldRotation(FRotator(-45, -75, 0));
        sun->RegisterComponent();
        auto* sky = NewObject<USkyLightComponent>(sun_a, TEXT("Sky"));
        sky->Intensity = 3.6f; // High-intensity skylight that previously washed out shadows!
        sky->LightColor = FLinearColor(0.70f, 0.85f, 1.0f, 1.0f);
        sky->RegisterComponent();

        // Ground plane receiving sunlight and shadow
        auto* g_mat = NewObject<UMaterial>(nullptr, TEXT("M_GroundMat"));
        g_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.75f, 0.72f, 0.65f, 1.0f));
        g_mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.80f);
        auto* g_a = world->SpawnActor<AActor>(FVector(0, 0, 0), FRotator::ZeroRotator);
        auto* g_mc = NewObject<UStaticMeshComponent>(g_a, TEXT("Ground"));
        g_a->SetRootComponent(g_mc);
        g_mc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Cube"));
        g_mc->SetMaterial(0, g_mat);
        g_mc->SetWorldLocation(FVector(0, 0, 0));
        g_mc->SetWorldScale3D(FVector(40.0, 40.0, 0.2));
        g_mc->RegisterComponent();

        // Large-bounds occluder casting a crisp shadow onto the center-left ground in view
        auto* occ_a = world->SpawnActor<AActor>(FVector(120, 40, 140), FRotator::ZeroRotator);
        auto* occ_mc = NewObject<UStaticMeshComponent>(occ_a, TEXT("LargeShadowCaster"));
        occ_a->SetRootComponent(occ_mc);
        occ_mc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Cube"));
        occ_mc->SetMaterial(0, g_mat);
        occ_mc->SetWorldLocation(FVector(120, 40, 140));
        occ_mc->SetWorldScale3D(FVector(2.0, 2.0, 3.0));
        occ_mc->RegisterComponent();
        // Force a large bounding sphere whose center is >60m away while still overlapping the camera
        occ_mc->Bounds = FBoxSphereBounds(FVector(6500.0, 40.0, 140.0), FVector(6600.0, 400.0, 400.0), 6700.0);
        occ_mc->bBoundsValid = true;

        // Foliage + water props in view
        auto* leaf_mat = NewObject<UMaterial>(nullptr, TEXT("MI_Leaves"));
        leaf_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.22f, 0.52f, 0.18f, 1.0f));
        auto* leaf_a = world->SpawnActor<AActor>(FVector(350, 220, 90), FRotator::ZeroRotator);
        auto* leaf_mc = NewObject<UStaticMeshComponent>(leaf_a, TEXT("FoliageCanopy"));
        leaf_a->SetRootComponent(leaf_mc);
        leaf_mc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Sphere"));
        leaf_mc->SetMaterial(0, leaf_mat);
        leaf_mc->SetWorldLocation(FVector(350, 220, 90));
        leaf_mc->RegisterComponent();

        auto* water_mat = NewObject<UMaterial>(nullptr, TEXT("MI_Current"));
        water_mat->BlendMode = BLEND_Translucent;
        water_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.10f, 0.38f, 0.48f, 0.45f));
        auto* water_a = world->SpawnActor<AActor>(FVector(280, 160, 25), FRotator::ZeroRotator);
        auto* water_mc = NewObject<UStaticMeshComponent>(water_a, TEXT("WaterSheet"));
        water_a->SetRootComponent(water_mc);
        water_mc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Cube"));
        water_mc->SetMaterial(0, water_mat);
        water_mc->SetWorldLocation(FVector(280, 160, 25));
        water_mc->SetWorldScale3D(FVector(2.0, 2.0, 0.05));
        water_mc->RegisterComponent();

        auto* cam = world->SpawnActor<ACameraActor>(FVector(-420, 0, 360), FRotator(-38, 0, 0));
        auto* pc = world->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam);
        world->FirstPlayerController = pc;

        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));

        bool found_ibl = false;
        for (const auto& pt : renderer.LastPassTimings()) {
            if (pt.name == "SkyIBL_Prefilter") found_ibl = true;
        }
        CHECK(found_ibl);

        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        CHECK_EQ(w, 256);
        CHECK_EQ(h, 144);

        // Verify shadow-cast region on the ground is meaningfully darker than sunlit ground
        auto sampleLuma = [&](int x0, int y0, int x1, int y1) {
            double sum = 0.0;
            int cnt = 0;
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                    sum += 0.2126 * rgba[idx] + 0.7152 * rgba[idx + 1] + 0.0722 * rgba[idx + 2];
                    cnt++;
                }
            }
            return (cnt > 0) ? (sum / cnt) : 0.0;
        };
        double shadow_min = 255.0;
        for (int y = 55; y < 135; ++y) {
            for (int x = 20; x < 130; ++x) {
                size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                double l = 0.2126 * rgba[idx] + 0.7152 * rgba[idx + 1] + 0.0722 * rgba[idx + 2];
                if (l < shadow_min) shadow_min = l;
            }
        }
        double sunlit_luma = sampleLuma(150, 95, 230, 130);
        CHECK(sunlit_luma > 40.0);
        CHECK(sunlit_luma > shadow_min * 1.4);

        // 3. Verify UE Left-Handed Z-Up triangle winding (Cross(C-A, B-A) = +Z, Metal-CCW on screen)
        // preserves upward +Z vertex normal and receives full direct sunlight (never inverted by !is_front)
        UWorld* ue_wind_world = NewObject<UWorld>(nullptr, TEXT("P1UeWindingWorld"));
        auto* sun2_a = ue_wind_world->SpawnActor<AActor>(FVector(0, 0, 1000), FRotator(-49, -49, 0));
        auto* sun2 = NewObject<UDirectionalLightComponent>(sun2_a, TEXT("Sun2"));
        sun2_a->SetRootComponent(sun2);
        sun2->Intensity = 3.5f;
        sun2->LightColor = FLinearColor(1.0f, 0.96f, 0.88f, 1.0f);
        sun2->SetWorldRotation(FRotator(-49, -49, 0));
        sun2->RegisterComponent();

        auto* ue_quad = NewObject<UStaticMesh>(nullptr, TEXT("UeLhGroundQuad"));
        ue_quad->RenderData->LODResources.SetNum(1);
        auto& ulod = ue_quad->RenderData->LODResources[0];
        // A=(-2000,-2000,0), B=(-2000,2000,0), C=(2000,-2000,0), D=(2000,2000,0)
        // Cross(C-A, B-A) = Cross((4000,0,0), (0,4000,0)) = (0,0,+Z) -> exact UE LH front-face winding!
        ulod.Positions = {
            FVector3f(-2000.f, -2000.f, 0.f),
            FVector3f(-2000.f,  2000.f, 0.f),
            FVector3f( 2000.f, -2000.f, 0.f),
            FVector3f( 2000.f,  2000.f, 0.f)
        };
        ulod.Normals = {FVector3f(0,0,1), FVector3f(0,0,1), FVector3f(0,0,1), FVector3f(0,0,1)};
        ulod.Tangents = {FVector3f(1,0,0), FVector3f(1,0,0), FVector3f(1,0,0), FVector3f(1,0,0)};
        ulod.UVs = {FVector2f(0,0), FVector2f(0,1), FVector2f(1,0), FVector2f(1,1)};
        ulod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, 4);
        ulod.Indices = {0, 1, 2, 1, 3, 2};
        ue_quad->RenderData->Bounds = FBox(FVector(-2000, -2000, -10), FVector(2000, 2000, 10));

        auto* uq_a = ue_wind_world->SpawnActor<AActor>(FVector(0, 0, 0), FRotator::ZeroRotator);
        auto* uq_mc = NewObject<UStaticMeshComponent>(uq_a, TEXT("UeGround"));
        uq_a->SetRootComponent(uq_mc);
        uq_mc->SetStaticMesh(ue_quad);
        uq_mc->SetMaterial(0, g_mat);
        uq_mc->RegisterComponent();

        auto* cam2 = ue_wind_world->SpawnActor<ACameraActor>(FVector(-420, 0, 360), FRotator(-38, 0, 0));
        auto* pc2 = ue_wind_world->SpawnActor<APlayerController>();
        pc2->SetViewTarget(cam2);
        ue_wind_world->FirstPlayerController = pc2;

        CHECK(renderer.RenderWorld(ue_wind_world, nullptr, nullptr, fm));
        CHECK(renderer.RenderWorld(ue_wind_world, nullptr, nullptr, fm));
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        double ue_ground_luma = sampleLuma(80, 90, 176, 132);
        // With direct sun hitting upward +Z normal (not flipped to -Z), bright limestone ground must be > 130 sRGB
        CHECK(ue_ground_luma > 130.0);

        renderer.Shutdown();
    }
}

OOOVIO_TEST(P1_ZeroBytePackedTangentsAndSkinnedTangentParity) {
    using namespace ooovio;

    static_assert(sizeof(GpuVertex) == 32, "GpuVertex must stay 32 bytes");
    static_assert(sizeof(GpuSkinVertex) == 64, "GpuSkinVertex must stay 64 bytes");
    static_assert(sizeof(GpuDrawUniforms) == 128, "GpuDrawUniforms must be 128 bytes");
    static_assert(sizeof(GpuPointShadowInfo) == 144, "GpuPointShadowInfo must be 144 bytes");

    // 1. Round-trip accuracy across arbitrary normals, tangents, and handedness signs
    const FVector normals[4] = {
        FVector(0, 0, 1),
        FVector(1, 0, 0),
        FVector(0.57735, -0.57735, 0.57735).GetSafeNormal(),
        FVector(-0.3, 0.8, -0.5).GetSafeNormal()
    };
    for (int ni = 0; ni < 4; ++ni) {
        const FVector N = normals[ni];
        const FVector refUp = (std::fabs(N.Z) < 0.99) ? FVector(0, 0, 1) : FVector(1, 0, 0);
        const FVector T0 = FVector::CrossProduct(refUp, N).GetSafeNormal();
        const FVector B0 = FVector::CrossProduct(N, T0);
        for (int a = 0; a < 8; ++a) {
            const double ang = -3.0 + static_cast<double>(a) * 0.85;
            const FVector T = (T0 * std::cos(ang) + B0 * std::sin(ang)).GetSafeNormal();
            for (float sign_v : {1.0f, -1.0f}) {
                int16_t pk = PackTangentAngleSNorm16(static_cast<float>(N.X), static_cast<float>(N.Y), static_cast<float>(N.Z),
                                                     static_cast<float>(T.X), static_cast<float>(T.Y), static_cast<float>(T.Z),
                                                     sign_v);
                CHECK(pk != 0);
                float ux = 0.f, uy = 0.f, uz = 0.f, us = 0.f;
                CHECK(UnpackTangentAngleSNorm16(static_cast<float>(N.X), static_cast<float>(N.Y), static_cast<float>(N.Z),
                                                pk, ux, uy, uz, us));
                CHECK_NEAR(us, sign_v, 1e-5f);
                CHECK_NEAR(ux, static_cast<float>(T.X), 0.002f);
                CHECK_NEAR(uy, static_cast<float>(T.Y), 0.002f);
                CHECK_NEAR(uz, static_cast<float>(T.Z), 0.002f);
            }
        }
    }

    // 2. CPU vs Metal 3 GPU skinned tangent parity under bone rotation
    constexpr uint32_t kVerts = 16;
    std::vector<GpuSkinVertex> in_verts(kVerts);
    for (uint32_t i = 0; i < kVerts; ++i) {
        auto& sv = in_verts[i];
        sv.pos[0] = static_cast<float>(i) * 10.f;
        sv.pos[1] = 0.f;
        sv.pos[2] = 20.f;
        sv.source_vertex_id = i;
        FVector N(0.0, 0.0, 1.0);
        FVector T(std::cos(i * 0.35), std::sin(i * 0.35), 0.0);
        sv.normal[0] = PackSNorm16(static_cast<float>(N.X));
        sv.normal[1] = PackSNorm16(static_cast<float>(N.Y));
        sv.normal[2] = PackSNorm16(static_cast<float>(N.Z));
        sv.normal[3] = PackTangentAngleSNorm16(0.f, 0.f, 1.f,
                                               static_cast<float>(T.X), static_cast<float>(T.Y), static_cast<float>(T.Z),
                                               (i & 1u) ? -1.f : 1.f);
        sv.bone_indices[0] = 0;
        sv.bone_weights[0] = 255;
        sv.color[0] = sv.color[1] = sv.color[2] = sv.color[3] = 255;
    }
    GpuMat4 bone = MakeModelMatrix(FTransform(FRotator(35.0, 62.0, -18.0).Quaternion(), FVector(10, 20, 30)));
    std::vector<GpuVertex> cpu_out(kVerts), gpu_out(kVerts);
    CpuReferenceSkinAndMorph(in_verts.data(), kVerts, &bone, 1, nullptr, 0, cpu_out.data());

    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("P1_GpuSkinAndMorph");
    auto rhi = ooovio_test::CreatePlatformTestRHIDevice();
    if (rhi && rhi->Initialize(128, 128, true, nullptr)) {
        CHECK(rhi->ComputeSkinAndMorph(in_verts.data(), kVerts, &bone, 1, nullptr, 0, gpu_out.data()));
        for (uint32_t i = 0; i < kVerts; ++i) {
            float cn[3] = {UnpackSNorm16(cpu_out[i].normal[0]), UnpackSNorm16(cpu_out[i].normal[1]), UnpackSNorm16(cpu_out[i].normal[2])};
            float gn[3] = {UnpackSNorm16(gpu_out[i].normal[0]), UnpackSNorm16(gpu_out[i].normal[1]), UnpackSNorm16(gpu_out[i].normal[2])};
            float ctx = 0, cty = 0, ctz = 0, cs = 0;
            float gtx = 0, gty = 0, gtz = 0, gs = 0;
            CHECK(UnpackTangentAngleSNorm16(cn[0], cn[1], cn[2], cpu_out[i].normal[3], ctx, cty, ctz, cs));
            CHECK(UnpackTangentAngleSNorm16(gn[0], gn[1], gn[2], gpu_out[i].normal[3], gtx, gty, gtz, gs));
            CHECK_NEAR(cs, gs, 1e-5f);
            CHECK_NEAR(ctx, gtx, 0.005f);
            CHECK_NEAR(cty, gty, 0.005f);
            CHECK_NEAR(ctz, gtz, 0.005f);
        }
        rhi->Shutdown();
    }
}

OOOVIO_TEST(P1_MultiTextureCustomMaterialAndMicOverride) {
    using namespace ooovio;

    auto makeSolidTex = [](const TCHAR* name, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) {
        auto* tex = NewObject<UTexture2D>(nullptr, name);
        tex->SizeX = 8;
        tex->SizeY = 8;
        tex->RGBA8Pixels.resize(8u * 8u * 4u);
        for (size_t i = 0; i < 64u; ++i) {
            tex->RGBA8Pixels[i * 4 + 0] = r;
            tex->RGBA8Pixels[i * 4 + 1] = g;
            tex->RGBA8Pixels[i * 4 + 2] = b;
            tex->RGBA8Pixels[i * 4 + 3] = a;
        }
        return tex;
    };

    UTexture2D* tex_red   = makeSolidTex(TEXT("T_Red"),   245, 25,  25);
    UTexture2D* tex_green = makeSolidTex(TEXT("T_Green"), 25,  245, 25);
    UTexture2D* tex_blue  = makeSolidTex(TEXT("T_Blue"),  25,  25,  245);
    UTexture2D* tex_yel   = makeSolidTex(TEXT("T_Yel"),   245, 240, 20);

    // 3-texture custom material: left third=TexA, middle third=TexB, right third=TexC
    auto g = std::make_shared<UMaterialGraph>();
    g->name = "M_ThreeTexSplit";
    FMaterialExprNode uv_n; uv_n.kind = EMaterialExprKind::TexCoord;
    Uuid7 id_uv = g->AddNode(std::move(uv_n));
    FMaterialExprNode u_mask; u_mask.kind = EMaterialExprKind::ComponentMask; u_mask.input_a = id_uv; u_mask.param_name = "R";
    Uuid7 id_u = g->AddNode(std::move(u_mask));

    FMaterialExprNode tA; tA.kind = EMaterialExprKind::TextureSample; tA.texture_param_name = "TexA";
    FMaterialExprNode tB; tB.kind = EMaterialExprKind::TextureSample; tB.texture_param_name = "TexB";
    FMaterialExprNode tC; tC.kind = EMaterialExprKind::TextureSample; tC.texture_param_name = "TexC";
    Uuid7 id_a = g->AddNode(std::move(tA));
    Uuid7 id_b = g->AddNode(std::move(tB));
    Uuid7 id_c = g->AddNode(std::move(tC));

    FMaterialExprNode c13; c13.kind = EMaterialExprKind::Constant; c13.scalar_value = 0.333f;
    FMaterialExprNode c23; c23.kind = EMaterialExprKind::Constant; c23.scalar_value = 0.666f;
    Uuid7 id_c13 = g->AddNode(std::move(c13));
    Uuid7 id_c23 = g->AddNode(std::move(c23));

    // If (u < 0.333) -> TexA else If (u < 0.666) -> TexB else TexC
    FMaterialExprNode if_bc; if_bc.kind = EMaterialExprKind::If;
    if_bc.input_a = id_u; if_bc.input_b = id_c23; if_bc.input_c = id_c; if_bc.input_d = id_b; if_bc.input_e = id_b;
    Uuid7 id_bc = g->AddNode(std::move(if_bc));

    FMaterialExprNode if_abc; if_abc.kind = EMaterialExprKind::If;
    if_abc.input_a = id_u; if_abc.input_b = id_c13; if_abc.input_c = id_bc; if_abc.input_d = id_a; if_abc.input_e = id_a;
    Uuid7 id_abc = g->AddNode(std::move(if_abc));
    g->BaseColor = id_abc;

    FCompiledMaterialShader compiled = CompileMaterialGraphFullPbrMsl(*g);
    CHECK(compiled.ok);
    CHECK_EQ(compiled.texture_slots.size(), 3u);
    CHECK(compiled.source.find("mat_tex_1") != std::string::npos);
    CHECK(compiled.source.find("mat_tex_2") != std::string::npos);

    auto* base_mat = NewObject<UMaterial>(nullptr, TEXT("M_ThreeTexBase"));
    base_mat->ExpressionGraph = g;
    base_mat->UseVertexColorOverride = 0;
    base_mat->TextureParameters.Add(FName(TEXT("TexA")), tex_red);
    base_mat->TextureParameters.Add(FName(TEXT("TexB")), tex_green);
    base_mat->TextureParameters.Add(FName(TEXT("TexC")), tex_blue);

    auto* mic = NewObject<UMaterialInstanceConstant>(nullptr, TEXT("MI_ThreeTexOverride"));
    mic->ParentMaterial = base_mat;
    mic->TextureParameters.Add(FName(TEXT("TexB")), tex_yel);

    // Build camera-facing wall quad at X=300, Y in [-240..240], Z in [-140..140]
    auto* wall_mesh = NewObject<UStaticMesh>(nullptr, TEXT("M_MultiTexWall"));
    wall_mesh->RenderData->LODResources.SetNum(1);
    auto& lod = wall_mesh->RenderData->LODResources[0];
    lod.Positions = {
        FVector3f(300, -240, -140),
        FVector3f(300,  240, -140),
        FVector3f(300,  240,  140),
        FVector3f(300, -240,  140)
    };
    lod.Normals  = {FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0)};
    lod.Tangents = {FVector3f(0,1,0),  FVector3f(0,1,0),  FVector3f(0,1,0),  FVector3f(0,1,0)};
    lod.UVs      = {FVector2f(0,1), FVector2f(1,1), FVector2f(1,0), FVector2f(0,0)};
    lod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, 4);
    lod.Indices  = {0, 1, 2, 0, 2, 3};
    wall_mesh->RenderData->Bounds = FBox(FVector(290, -250, -150), FVector(310, 250, 150));

    Renderer renderer;
    if (renderer.Initialize(240, 120, true, nullptr)) {
        auto setCVar = [](const TCHAR* n, int v) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) cv->Set(v);
        };
        setCVar(TEXT("r.AutoExposure"), 0);
        setCVar(TEXT("r.VioTAA"), 0);
        setCVar(TEXT("r.RayTracing"), 0);
        setCVar(TEXT("r.Shadow.Virtual"), 0);

        UWorld* world = NewObject<UWorld>(nullptr, TEXT("P1MultiTexWorld"));
        auto* sun_a = world->SpawnActor<AActor>(FVector(0, 0, 500), FRotator(-20, 0, 0));
        auto* sun = NewObject<UDirectionalLightComponent>(sun_a, TEXT("Sun"));
        sun_a->SetRootComponent(sun);
        sun->Intensity = 4.0f;
        sun->SetWorldRotation(FRotator(-15, 0, 0));
        sun->RegisterComponent();

        auto* wall_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* wall_c = NewObject<UStaticMeshComponent>(wall_a, TEXT("Wall"));
        wall_a->SetRootComponent(wall_c);
        wall_c->SetStaticMesh(wall_mesh);
        wall_c->SetMaterial(0, base_mat);
        wall_c->RegisterComponent();

        auto* cam = world->SpawnActor<ACameraActor>(FVector(0, 0, 0), FRotator(0, 0, 0));
        auto* pc = world->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam);
        world->FirstPlayerController = pc;

        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        if (renderer.PendingAsyncShaderCount() > 0u) {
            renderer.WaitForAsyncShaders();
            CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        }
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));

        auto sampleRGB = [&](int x, int y, double& r, double& g_v, double& b) {
            size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            r = rgba[idx + 0]; g_v = rgba[idx + 1]; b = rgba[idx + 2];
        };
        double lr, lg, lb, mr, mg, mb, rr, rg, rb;
        sampleRGB(45,  60, lr, lg, lb); // left third -> Red (TexA)
        sampleRGB(120, 60, mr, mg, mb); // middle third -> Green (TexB)
        sampleRGB(195, 60, rr, rg, rb); // right third -> Blue (TexC)
        CHECK(lr > lg + 35.0 && lr > lb + 35.0);
        CHECK(mg > mr + 35.0 && mg > mb + 35.0);
        CHECK(rb > rr + 35.0 && rb > rg + 35.0);

        // Swap to MIC overriding TexB -> Yellow (high R & G, low B!)
        wall_c->SetMaterial(0, mic);
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        sampleRGB(120, 60, mr, mg, mb);
        CHECK(mr > mb + 45.0 && mg > mb + 45.0);

        setCVar(TEXT("r.AutoExposure"), 1);
        setCVar(TEXT("r.VioTAA"), 1);
        setCVar(TEXT("r.RayTracing"), 1);
        setCVar(TEXT("r.Shadow.Virtual"), 1);
        renderer.Shutdown();
    }
}

OOOVIO_TEST(P1_MaskedAlphaCutoutShadowCasting) {
    using namespace ooovio;

    // 16x16 half-opaque (u < 0.5, alpha=255) / half-cutout (u >= 0.5, alpha=0) texture
    auto* mask_tex = NewObject<UTexture2D>(nullptr, TEXT("T_HalfMask"));
    mask_tex->SizeX = 16;
    mask_tex->SizeY = 16;
    mask_tex->RGBA8Pixels.resize(16u * 16u * 4u);
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            size_t idx = static_cast<size_t>(y * 16 + x) * 4u;
            mask_tex->RGBA8Pixels[idx + 0] = 60;
            mask_tex->RGBA8Pixels[idx + 1] = 180;
            mask_tex->RGBA8Pixels[idx + 2] = 60;
            mask_tex->RGBA8Pixels[idx + 3] = (x < 8) ? 255 : 0;
        }
    }

    auto* masked_mat = NewObject<UMaterial>(nullptr, TEXT("M_AlphaCutoutCaster"));
    masked_mat->BlendMode = BLEND_Masked;
    masked_mat->OpacityMaskClipValue = 0.5f;
    masked_mat->bHasOpacityMaskClipOverride = true;
    masked_mat->BaseColorTexture = mask_tex;
    masked_mat->UseVertexColorOverride = 0;

    auto* white_mat = NewObject<UMaterial>(nullptr, TEXT("M_ShadowReceiver"));
    white_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.85f, 0.85f, 0.85f, 1.f));
    white_mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.85f);
    white_mat->UseVertexColorOverride = 0;

    auto makeQuadXY = [](const TCHAR* name, float half_x, float half_y, float z) {
        auto* sm = NewObject<UStaticMesh>(nullptr, name);
        sm->RenderData->LODResources.SetNum(1);
        auto& l = sm->RenderData->LODResources[0];
        l.Positions = {
            FVector3f(-half_x, -half_y, z),
            FVector3f(-half_x,  half_y, z),
            FVector3f( half_x, -half_y, z),
            FVector3f( half_x,  half_y, z)
        };
        l.Normals  = {FVector3f(0,0,1), FVector3f(0,0,1), FVector3f(0,0,1), FVector3f(0,0,1)};
        l.Tangents = {FVector3f(0,1,0), FVector3f(0,1,0), FVector3f(0,1,0), FVector3f(0,1,0)};
        // UV.x runs along Y (-half_y -> 0, +half_y -> 1) so left (-Y) is opaque and right (+Y) is cutout!
        l.UVs = {FVector2f(0,0), FVector2f(1,0), FVector2f(0,1), FVector2f(1,1)};
        l.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, 4);
        l.Indices = {0, 1, 2, 1, 3, 2};
        sm->RenderData->Bounds = FBox(FVector(-half_x, -half_y, z - 5.f), FVector(half_x, half_y, z + 5.f));
        return sm;
    };

    Renderer renderer;
    if (renderer.Initialize(256, 144, true, nullptr)) {
        auto setCVar = [](const TCHAR* n, int v) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) cv->Set(v);
        };
        setCVar(TEXT("r.AutoExposure"), 0);
        setCVar(TEXT("r.VioTAA"), 0);
        setCVar(TEXT("r.RayTracing"), 0);
        setCVar(TEXT("r.Shadow.Virtual"), 0);

        UWorld* world = NewObject<UWorld>(nullptr, TEXT("P1MaskedShadowWorld"));
        // Overhead sun straight down (-Z) so caster at Z=250 casts shadow directly onto ground at Z=0
        auto* sun_a = world->SpawnActor<AActor>(FVector(0, 0, 1000), FRotator(-85, 0, 0));
        auto* sun = NewObject<UDirectionalLightComponent>(sun_a, TEXT("Sun"));
        sun_a->SetRootComponent(sun);
        sun->Intensity = 4.5f;
        sun->SetWorldRotation(FRotator(-85, 0, 0));
        sun->RegisterComponent();

        auto* ground_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* ground_c = NewObject<UStaticMeshComponent>(ground_a, TEXT("Ground"));
        ground_a->SetRootComponent(ground_c);
        ground_c->SetStaticMesh(makeQuadXY(TEXT("M_MaskGround"), 1500.f, 1500.f, 0.f));
        ground_c->SetMaterial(0, white_mat);
        ground_c->RegisterComponent();

        auto* caster_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* caster_c = NewObject<UStaticMeshComponent>(caster_a, TEXT("MaskedCaster"));
        caster_a->SetRootComponent(caster_c);
        caster_c->SetStaticMesh(makeQuadXY(TEXT("M_MaskCaster"), 400.f, 400.f, 250.f));
        caster_c->SetMaterial(0, masked_mat);
        caster_c->RegisterComponent();

        // Place camera looking down at both the masked caster (Z=180) and the shadowed ground (Z=0)
        // with sun angled from behind-above (-45 pitch) so shadow falls on ground in front of caster (+X)!
        sun->SetWorldRotation(FRotator(-45, 0, 0));
        caster_a->SetActorLocation(FVector(-120, 0, 0));
        auto* cam = world->SpawnActor<ACameraActor>(FVector(-450, 0, 420), FRotator(-40, 0, 0));
        auto* pc = world->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam);
        world->FirstPlayerController = pc;

        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        if (renderer.PendingAsyncShaderCount() > 0u) {
            renderer.WaitForAsyncShaders();
            CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        }
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));

        auto avgLuma = [&](int x0, int y0, int x1, int y1) {
            double s = 0.0; int cnt = 0;
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                    s += 0.2126 * rgba[idx] + 0.7152 * rgba[idx + 1] + 0.0722 * rgba[idx + 2];
                    cnt++;
                }
            }
            return s / std::max(1, cnt);
        };
        // Shadow of caster at X=-120, Z=250 with -45deg sun falls on ground at X=+130 (upper-middle of view!)
        double left_shadow_luma = avgLuma(55, 25, 105, 58);
        double right_cutout_luma = avgLuma(150, 25, 200, 58);
        if (!(right_cutout_luma > left_shadow_luma * 1.25)) {
            std::printf("  [DEBUG MaskedShadow] left=%.2f right=%.2f\n", left_shadow_luma, right_cutout_luma);
        }
        CHECK(right_cutout_luma > left_shadow_luma * 1.25);

        setCVar(TEXT("r.AutoExposure"), 1);
        setCVar(TEXT("r.VioTAA"), 1);
        setCVar(TEXT("r.RayTracing"), 1);
        setCVar(TEXT("r.Shadow.Virtual"), 1);
        renderer.Shutdown();
    }
}

OOOVIO_TEST(P1_PointLightShadowCubemapAndLtcRectLight) {
    using namespace ooovio;

    auto* wall_mat = NewObject<UMaterial>(nullptr, TEXT("M_PtShadowWall"));
    wall_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.85f, 0.85f, 0.85f, 1.f));
    wall_mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.45f);
    wall_mat->UseVertexColorOverride = 0;

    // Back wall at X = +300 facing -X
    auto* wall_mesh = NewObject<UStaticMesh>(nullptr, TEXT("M_PtWall"));
    wall_mesh->RenderData->LODResources.SetNum(1);
    {
        auto& l = wall_mesh->RenderData->LODResources[0];
        l.Positions = {
            FVector3f(300, -400, -250), FVector3f(300, 400, -250),
            FVector3f(300,  400,  250), FVector3f(300,-400,  250)
        };
        l.Normals  = {FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0)};
        l.Tangents = {FVector3f(0,1,0),  FVector3f(0,1,0),  FVector3f(0,1,0),  FVector3f(0,1,0)};
        l.UVs      = {FVector2f(0,1), FVector2f(1,1), FVector2f(1,0), FVector2f(0,0)};
        l.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, 4);
        l.Indices  = {0, 1, 2, 0, 2, 3};
        wall_mesh->RenderData->Bounds = FBox(FVector(290, -410, -260), FVector(310, 410, 260));
    }

    // Small occluder plate at X = +180, Y in [-35..35], Z in [-35..35] between point light (X=80) and wall (X=300)
    auto* occ_mesh = NewObject<UStaticMesh>(nullptr, TEXT("M_PtOccluder"));
    occ_mesh->RenderData->LODResources.SetNum(1);
    {
        auto& l = occ_mesh->RenderData->LODResources[0];
        l.Positions = {
            FVector3f(180, -35, -35), FVector3f(180, 35, -35),
            FVector3f(180,  35,  35), FVector3f(180,-35,  35)
        };
        l.Normals  = {FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0)};
        l.UVs      = {FVector2f(0,1), FVector2f(1,1), FVector2f(1,0), FVector2f(0,0)};
        l.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, 4);
        l.Indices  = {0, 1, 2, 0, 2, 3};
        occ_mesh->RenderData->Bounds = FBox(FVector(175, -40, -40), FVector(185, 40, 40));
    }

    Renderer renderer;
    if (renderer.Initialize(256, 144, true, nullptr)) {
        auto setCVar = [](const TCHAR* n, int v) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) cv->Set(v);
        };
        setCVar(TEXT("r.AutoExposure"), 0);
        setCVar(TEXT("r.VioTAA"), 0);
        setCVar(TEXT("r.RayTracing"), 0);
        setCVar(TEXT("r.Shadow.Virtual"), 0);

        // Part 1: Point-light omnidirectional shadow cubemap test
        UWorld* world = NewObject<UWorld>(nullptr, TEXT("P1PointShadowWorld"));
        auto* sun_a = world->SpawnActor<AActor>(FVector(0, 0, 500), FRotator(-45, 0, 0));
        auto* sun = NewObject<UDirectionalLightComponent>(sun_a, TEXT("SunOff"));
        sun_a->SetRootComponent(sun);
        sun->Intensity = 0.0f;
        sun->RegisterComponent();

        auto* sky_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* sky = NewObject<USkyLightComponent>(sky_a, TEXT("SkyDim"));
        sky_a->SetRootComponent(sky);
        sky->Intensity = 0.05f;
        sky->RegisterComponent();

        auto* pl_a = world->SpawnActor<AActor>(FVector(80, 0, 0), FRotator::ZeroRotator);
        auto* pl = NewObject<UPointLightComponent>(pl_a, TEXT("ShadowedPointLight"));
        pl_a->SetRootComponent(pl);
        pl->Intensity = 9000.0f;
        pl->AttenuationRadius = 900.0f;
        pl->LightColor = FLinearColor(1.0f, 0.92f, 0.80f, 1.0f);
        pl->bCastShadows = true;
        pl->RegisterComponent();

        auto* wall_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* wall_c = NewObject<UStaticMeshComponent>(wall_a, TEXT("Wall"));
        wall_a->SetRootComponent(wall_c);
        wall_c->SetStaticMesh(wall_mesh);
        wall_c->SetMaterial(0, wall_mat);
        wall_c->RegisterComponent();

        auto* occ_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* occ_c = NewObject<UStaticMeshComponent>(occ_a, TEXT("Occluder"));
        occ_a->SetRootComponent(occ_c);
        occ_c->SetStaticMesh(occ_mesh);
        occ_c->SetMaterial(0, wall_mat);
        occ_c->RegisterComponent();

        // Camera offset slightly to the side looking at the wall so occluder sits out of the wall center line-of-sight
        auto* cam = world->SpawnActor<ACameraActor>(FVector(20, -180, 0), FRotator(0, 32, 0));
        auto* pc = world->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam);
        world->FirstPlayerController = pc;

        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        if (renderer.PendingAsyncShaderCount() > 0u) {
            renderer.WaitForAsyncShaders();
            CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        }
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));

        auto sampleLumaBox = [&](int x0, int y0, int x1, int y1) {
            double s = 0.0; int cnt = 0;
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                    s += 0.2126 * rgba[idx] + 0.7152 * rgba[idx + 1] + 0.0722 * rgba[idx + 2];
                    cnt++;
                }
            }
            return s / std::max(1, cnt);
        };
        // Shadowed center of the wall vs unoccluded lit wall beside it
        double center_shadow_luma = sampleLumaBox(118, 62, 138, 82);
        double lit_edge_luma = sampleLumaBox(45, 55, 75, 90);
        CHECK(lit_edge_luma > 75.0);
        CHECK(lit_edge_luma > center_shadow_luma * 1.45);

        // Part 2: Analytical LTC Rect Area Light test (no sun, no point lights)
        pl->SetVisibility(false);
        occ_c->SetVisibility(false);
        cam->SetActorLocation(FVector(0, 0, 0));
        cam->SetActorRotation(FRotator(0, 0, 0));

        // Baseline dark wall with rect light off
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        double dark_luma = sampleLumaBox(96, 48, 160, 96);

        // Turn on LTC Rect Light illuminating wall at X=300
        auto* rl_a = world->SpawnActor<AActor>(FVector(120, 0, 0), FRotator(0, 0, 0));
        auto* rl = NewObject<URectLightComponent>(rl_a, TEXT("StudioRectLight"));
        rl_a->SetRootComponent(rl);
        rl->Intensity = 6000.0f;
        rl->AttenuationRadius = 900.0f;
        rl->SourceWidth = 140.0f;
        rl->SourceHeight = 90.0f;
        rl->LightColor = FLinearColor(0.95f, 0.90f, 1.0f, 1.0f);
        rl->RegisterComponent();

        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        double rect_lit_luma = sampleLumaBox(96, 48, 160, 96);
        CHECK(rect_lit_luma > dark_luma + 45.0);

        setCVar(TEXT("r.AutoExposure"), 1);
        setCVar(TEXT("r.VioTAA"), 1);
        setCVar(TEXT("r.RayTracing"), 1);
        setCVar(TEXT("r.Shadow.Virtual"), 1);
        renderer.Shutdown();
    }
}

OOOVIO_TEST(P1_SurfaceCacheGiIndoorSkyOcclusion) {
    using namespace ooovio;

    // Build an enclosed dark box room around (-400..0, -200..200, 0..300) in CollisionWorld,
    // leaving (+200..+600) completely open sky outdoors!
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("P1SurfaceCacheWorld"));
    auto addWallBox = [&](const FVector& c, const FVector& half_ext) {
        auto bvh = std::make_shared<BVHMesh>();
        const float x0 = static_cast<float>(c.X - half_ext.X), x1 = static_cast<float>(c.X + half_ext.X);
        const float y0 = static_cast<float>(c.Y - half_ext.Y), y1 = static_cast<float>(c.Y + half_ext.Y);
        const float z0 = static_cast<float>(c.Z - half_ext.Z), z1 = static_cast<float>(c.Z + half_ext.Z);
        std::vector<FVector3f> pts = {
            {x0,y0,z0},{x1,y0,z0},{x1,y1,z0},{x0,y1,z0},
            {x0,y0,z1},{x1,y0,z1},{x1,y1,z1},{x0,y1,z1}
        };
        std::vector<uint32_t> idx = {
            0,1,2,0,2,3, 4,6,5,4,7,6,
            0,4,5,0,5,1, 2,6,7,2,7,3,
            0,3,7,0,7,4, 1,5,6,1,6,2
        };
        std::vector<BVHTriangle> tris;
        tris.reserve(idx.size() / 3u);
        for (size_t i = 0; i + 2 < idx.size(); i += 3u) {
            BVHTriangle t{};
            const FVector3f& p0 = pts[idx[i + 0]];
            const FVector3f& p1 = pts[idx[i + 1]];
            const FVector3f& p2 = pts[idx[i + 2]];
            t.v0[0] = p0.X; t.v0[1] = p0.Y; t.v0[2] = p0.Z;
            t.v1[0] = p1.X; t.v1[1] = p1.Y; t.v1[2] = p1.Z;
            t.v2[0] = p2.X; t.v2[1] = p2.Y; t.v2[2] = p2.Z;
            tris.push_back(t);
        }
        bvh->Build(std::move(tris));
        world->Collision.AddOrUpdateBody(Uuid7::Nil(), bvh, FTransform::Identity, true, 0xFFFFFFFFu, nullptr, nullptr);
    };
    // Enclosed room centered at X=-300, Y=0, Z=150 (walls on all 6 sides)
    addWallBox(FVector(-300, 0, 310),  FVector(160, 160, 15)); // ceiling
    addWallBox(FVector(-300, 0, -10),  FVector(160, 160, 15)); // floor
    addWallBox(FVector(-460, 0, 150),  FVector(15, 160, 160)); // -X wall
    addWallBox(FVector(-140, 0, 150),  FVector(15, 160, 160)); // +X wall
    addWallBox(FVector(-300, -160, 150), FVector(160, 15, 160)); // -Y wall
    addWallBox(FVector(-300,  160, 150), FVector(160, 15, 160)); // +Y wall

    auto& grid = world->GetIrradianceGrid();
    grid.BakeFromWorld(world->Collision,
                       FVector(-500, -250, 0), FVector(500, 250, 400),
                       9, 5, 5,
                       FVector(0.3, 0.3, 0.9).GetSafeNormal(),
                       FLinearColor(1.0f, 0.96f, 0.90f, 1.f),
                       FLinearColor(0.65f, 0.80f, 1.0f, 1.f));
    CHECK(grid.IsBuilt());

    FVioSHIrradiance indoor_sh  = grid.SampleSH(FVector(-300, 0, 150));
    FVioSHIrradiance outdoor_sh = grid.SampleSH(FVector( 300, 0, 150));
    CHECK(indoor_sh.sh[0][3] < 0.25f);  // enclosed room blocks sky!
    CHECK(outdoor_sh.sh[0][3] > 0.85f); // open air sees sky!

    // Render identical white quad indoors vs outdoors under sky-only lighting on Metal 3
    auto* mat = NewObject<UMaterial>(nullptr, TEXT("M_ScProbeTest"));
    mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.8f, 0.8f, 0.8f, 1.f));
    mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.85f);
    mat->UseVertexColorOverride = 0;

    auto* quad = NewObject<UStaticMesh>(nullptr, TEXT("M_ScQuad"));
    quad->RenderData->LODResources.SetNum(1);
    {
        auto& l = quad->RenderData->LODResources[0];
        l.Positions = {FVector3f(0,-80,-60), FVector3f(0,80,-60), FVector3f(0,80,60), FVector3f(0,-80,60)};
        l.Normals   = {FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0)};
        l.UVs       = {FVector2f(0,1), FVector2f(1,1), FVector2f(1,0), FVector2f(0,0)};
        l.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, 4);
        l.Indices   = {0, 1, 2, 0, 2, 3};
        quad->RenderData->Bounds = FBox(FVector(-5, -85, -65), FVector(5, 85, 65));
    }

    Renderer renderer;
    if (renderer.Initialize(192, 108, true, nullptr)) {
        auto setCVar = [](const TCHAR* n, int v) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) cv->Set(v);
        };
        setCVar(TEXT("r.AutoExposure"), 0);
        setCVar(TEXT("r.VioTAA"), 0);
        setCVar(TEXT("r.RayTracing"), 0);
        setCVar(TEXT("r.Shadow.Virtual"), 0);
        setCVar(TEXT("r.VioGI.SurfaceCache"), 1);

        auto* sun_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator(-45, 0, 0));
        auto* sun = NewObject<UDirectionalLightComponent>(sun_a, TEXT("SunZero"));
        sun_a->SetRootComponent(sun);
        sun->Intensity = 0.0f;
        sun->RegisterComponent();

        auto* sky_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* sky = NewObject<USkyLightComponent>(sky_a, TEXT("SkyBright"));
        sky_a->SetRootComponent(sky);
        sky->Intensity = 3.0f;
        sky->LightColor = FLinearColor(0.8f, 0.9f, 1.0f, 1.f);
        sky->RegisterComponent();

        auto* q_a = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* q_c = NewObject<UStaticMeshComponent>(q_a, TEXT("SampleQuad"));
        q_a->SetRootComponent(q_c);
        q_c->SetStaticMesh(quad);
        q_c->SetMaterial(0, mat);
        q_a->SetActorLocation(FVector(-300, 0, 150));
        q_c->UpdateBounds();
        q_c->RegisterComponent();

        auto* cam = world->SpawnActor<ACameraActor>(FVector(-410, 0, 150), FRotator(0, 0, 0));
        auto* pc = world->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam);
        world->FirstPlayerController = pc;

        auto renderCenterLuma = [&]() {
            FrameMetrics fm{};
            CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
            std::vector<uint8_t> rgba; int w = 0, h = 0;
            CHECK(renderer.ReadbackRGBA8(rgba, w, h));
            double s = 0.0; int cnt = 0;
            for (int y = 40; y < 68; ++y) {
                for (int x = 76; x < 116; ++x) {
                    size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                    s += 0.2126 * rgba[idx] + 0.7152 * rgba[idx + 1] + 0.0722 * rgba[idx + 2];
                    cnt++;
                }
            }
            return s / std::max(1, cnt);
        };

        double indoor_sc_luma = renderCenterLuma();

        // Move quad + camera to open outdoor probe region (+300, 0, 150)
        q_a->SetActorLocation(FVector(300, 0, 150));
        q_c->UpdateBounds();
        cam->SetActorLocation(FVector(190, 0, 150));
        double outdoor_sc_luma = renderCenterLuma();
        if (!(outdoor_sc_luma > indoor_sc_luma * 1.35)) {
            std::printf("  [DEBUG SurfaceCache] indoor_sc=%.2f outdoor_sc=%.2f\n", indoor_sc_luma, outdoor_sc_luma);
        }
        CHECK(outdoor_sc_luma > indoor_sc_luma * 1.35);

        // Move back indoors and disable r.VioGI.SurfaceCache=0 -> unoccluded sky brightness must rise!
        q_a->SetActorLocation(FVector(-300, 0, 150));
        q_c->UpdateBounds();
        cam->SetActorLocation(FVector(-410, 0, 150));
        setCVar(TEXT("r.VioGI.SurfaceCache"), 0);
        double indoor_nosc_luma = renderCenterLuma();
        if (!(indoor_nosc_luma > indoor_sc_luma * 1.25)) {
            std::printf("  [DEBUG SurfaceCache] indoor_sc=%.2f indoor_nosc=%.2f\n", indoor_sc_luma, indoor_nosc_luma);
        }
        CHECK(indoor_nosc_luma > indoor_sc_luma * 1.25);

        setCVar(TEXT("r.VioGI.SurfaceCache"), 1);
        setCVar(TEXT("r.AutoExposure"), 1);
        setCVar(TEXT("r.VioTAA"), 1);
        setCVar(TEXT("r.RayTracing"), 1);
        setCVar(TEXT("r.Shadow.Virtual"), 1);
        renderer.Shutdown();
    }
}

OOOVIO_TEST(P1_LiveMpcGpuUniformsAndCropoutMaterialFunctions) {
    using namespace ooovio;

    // 1. Live GPU MPC uniform update WITHOUT recompiling the custom PSO
    UMaterialParameterCollection mpc;
    mpc.name = "MPC_LiveTest";
    mpc.SetVectorParameter("LiveTint", {0.95f, 0.05f, 0.05f, 1.0f});
    const Uuid7 mpc_id = MaterialParameterCollectionRegistry::Get().RegisterOrUpdateByPath("/Game/Test/MPC_LiveTest", mpc);
    CHECK(mpc_id.IsValid());

    auto g = std::make_shared<UMaterialGraph>();
    g->name = "M_LiveMpcTest";
    FMaterialExprNode mp_n;
    mp_n.kind = EMaterialExprKind::CollectionParameter;
    mp_n.collection_id = mpc_id;
    mp_n.param_name = "LiveTint";
    g->BaseColor = g->AddNode(std::move(mp_n));
    FMaterialExprNode rc;
    rc.kind = EMaterialExprKind::Constant;
    rc.scalar_value = 0.85f;
    g->Roughness = g->AddNode(std::move(rc));

    FCompiledMaterialShader msl = CompileMaterialGraphFullPbrMsl(*g);
    CHECK(msl.ok);
    CHECK(msl.source.find("mpc.slots[") != std::string::npos);

    FCompiledMaterialShader hlsl = CompileMaterialGraph(*g, EShaderTargetLang::DirectX12HLSL);
    CHECK(hlsl.ok);
    CHECK(hlsl.source.find("mpc_slots[") != std::string::npos);

    auto* mat = NewObject<UMaterial>(nullptr, TEXT("M_LiveMpcMat"));
    mat->ExpressionGraph = g;
    mat->UseVertexColorOverride = 0;

    auto* quad = NewObject<UStaticMesh>(nullptr, TEXT("M_MpcQuad"));
    quad->RenderData->LODResources.SetNum(1);
    auto& lod = quad->RenderData->LODResources[0];
    lod.Positions = {
        FVector3f(220, -160, -110),
        FVector3f(220,  160, -110),
        FVector3f(220,  160,  110),
        FVector3f(220, -160,  110)
    };
    lod.Normals  = {FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0)};
    lod.Tangents = {FVector3f(0,1,0),  FVector3f(0,1,0),  FVector3f(0,1,0),  FVector3f(0,1,0)};
    lod.UVs      = {FVector2f(0,1), FVector2f(1,1), FVector2f(1,0), FVector2f(0,0)};
    lod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, 4);
    lod.Indices  = {0, 1, 2, 0, 2, 3};
    quad->RenderData->Bounds = FBox(FVector(210, -170, -120), FVector(230, 170, 120));

    Renderer renderer;
    if (renderer.Initialize(160, 90, true, nullptr)) {
        auto setCVar = [](const TCHAR* n, int v) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(n)) cv->Set(v);
        };
        setCVar(TEXT("r.AutoExposure"), 0);
        setCVar(TEXT("r.VioTAA"), 0);
        setCVar(TEXT("r.RayTracing"), 0);
        setCVar(TEXT("r.Shadow.Virtual"), 0);

        UWorld* world = NewObject<UWorld>(nullptr, TEXT("P1LiveMpcWorld"));
        auto* sun_a = world->SpawnActor<AActor>(FVector(0, 0, 400), FRotator(-15, 0, 0));
        auto* sun = NewObject<UDirectionalLightComponent>(sun_a, TEXT("Sun"));
        sun_a->SetRootComponent(sun);
        sun->Intensity = 4.0f;
        sun->SetWorldRotation(FRotator(-15, 0, 0));
        sun->RegisterComponent();

        auto* qa = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* qc = NewObject<UStaticMeshComponent>(qa, TEXT("Quad"));
        qa->SetRootComponent(qc);
        qc->SetStaticMesh(quad);
        qc->SetMaterial(0, mat);
        qc->RegisterComponent();

        auto* cam = world->SpawnActor<ACameraActor>(FVector(0, 0, 0), FRotator(0, 0, 0));
        auto* pc = world->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam);
        world->FirstPlayerController = pc;

        FrameMetrics fm{};
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        if (renderer.PendingAsyncShaderCount() > 0u) {
            renderer.WaitForAsyncShaders();
            CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        }
        Uuid7 shader_id_before = mat->CustomShaderId;
        CHECK(shader_id_before.IsValid());

        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        size_t cidx = (static_cast<size_t>(h / 2) * static_cast<size_t>(w) + static_cast<size_t>(w / 2)) * 4u;
        CHECK(rgba[cidx + 0] > rgba[cidx + 2] + 40); // Red before MPC update

        // Mutate live MPC vector -> Blue WITHOUT recompiling PSO!
        MaterialParameterCollectionRegistry::Get().SetVectorParameter(mpc_id, "LiveTint", {0.05f, 0.05f, 0.95f, 1.0f});
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        CHECK_EQ(mat->CustomShaderId, shader_id_before); // Zero PSO recompile!
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        CHECK(rgba[cidx + 2] > rgba[cidx + 0] + 40); // Blue after live MPC update!

        // 2. Guarded real Cropout UE 5.3 MPC + MaterialFunction + M_BaseTemplate / M_Grass compilation check
        const std::string cropout_root = ooovio_test::CropoutRoot();
        if (std::filesystem::exists(cropout_root + "/CropoutSampleProject.uproject")) {
            FPaths::SetProjectDir(FString(cropout_root));

            ParsedUAsset mpc_asset;
            CHECK(LoadUAssetFile(cropout_root + "/Content/Blueprint/Core/Extras/MPC_Cropout.uasset", mpc_asset, true));
            CHECK(mpc_asset.has_mpc);
            CHECK(!mpc_asset.mpc.vector_params.empty());

            ParsedUAsset mf_wind, mf_ground, mf_wobble;
            CHECK(LoadUAssetFile(cropout_root + "/Content/Environment/Materials/Mat_Functions/MF_SimpleWind.uasset", mf_wind, true));
            CHECK(LoadUAssetFile(cropout_root + "/Content/Environment/Materials/Mat_Functions/MF_GroundBlend.uasset", mf_ground, true));
            CHECK(LoadUAssetFile(cropout_root + "/Content/Environment/Materials/Mat_Functions/MF_Wobble.uasset", mf_wobble, true));
            CHECK(!mf_wind.material.graph.nodes.empty());
            CHECK(!mf_ground.material.graph.nodes.empty());
            CHECK(!mf_wobble.material.graph.nodes.empty());

            ParsedUAsset m_base, m_grass;
            CHECK(LoadUAssetFile(cropout_root + "/Content/Environment/Materials/M_BaseTemplate.uasset", m_base, true));
            CHECK(LoadUAssetFile(cropout_root + "/Content/Environment/Materials/M_Grass.uasset", m_grass, true));
            auto c_base = CompileMaterialGraphFullPbrMsl(m_base.material.graph);
            auto c_grass = CompileMaterialGraphFullPbrMsl(m_grass.material.graph);
            CHECK(c_base.ok);
            CHECK(c_grass.ok);
            if (renderer.Device()) {
                const auto bt = renderer.Device()->BackendType();
                if (bt == RHIBackendType::DirectX12) {
                    auto h_base = CompileMaterialGraphFullPbrHlsl(m_base.material.graph);
                    auto h_grass = CompileMaterialGraphFullPbrHlsl(m_grass.material.graph);
                    CHECK(h_base.ok);
                    CHECK(h_grass.ok);
                    CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), h_base.source, false));
                    CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), h_grass.source, false));
                } else if (bt == RHIBackendType::Vulkan) {
                    auto v_base = CompileMaterialGraphFullPbrGlsl(m_base.material.graph);
                    auto v_grass = CompileMaterialGraphFullPbrGlsl(m_grass.material.graph);
                    CHECK(v_base.ok);
                    CHECK(v_grass.ok);
                    CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), v_base.source, false));
                    CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), v_grass.source, false));
                } else {
                    CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), c_base.source, false));
                    CHECK(renderer.Device()->CompileCustomMaterialShader(Uuid7::New(), c_grass.source, false));
                }
            }
        }

        setCVar(TEXT("r.AutoExposure"), 1);
        setCVar(TEXT("r.VioTAA"), 1);
        setCVar(TEXT("r.RayTracing"), 1);
        setCVar(TEXT("r.Shadow.Virtual"), 1);
        renderer.Shutdown();
    }
}
