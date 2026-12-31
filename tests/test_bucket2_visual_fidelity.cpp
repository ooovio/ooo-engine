#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/material_compiler.h"
#include "ooo/renderer.h"
#include "ooo/rhi_cuda.h"
#include "ooo/rhi_metal.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"

#include <cmath>
#include <vector>

OOO_TEST(Bucket2_HardwareRayTracingFroxelsAndVolumetricClouds) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Bucket2_HardwareRayTracingFroxelsAndVolumetricClouds");
    ooo::Renderer renderer;
    CHECK(renderer.Initialize(256, 144, true, nullptr));

    UWorld* world = NewObject<UWorld>(nullptr, FName(TEXT("VisualFidelityWorld")));
    auto* pc = world->SpawnActor<APlayerController>();
    auto* cam = world->SpawnActor<ACameraActor>(FVector(-450.0, 0.0, 160.0), FRotator(8.0, 0.0, 0.0));
    pc->SetViewTarget(cam);
    world->FirstPlayerController = pc;

    auto* cube_act = world->SpawnActor<AActor>(FVector(0.0, 0.0, 60.0), FRotator::ZeroRotator);
    auto* smc = NewObject<UStaticMeshComponent>(cube_act);
    smc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube")));
    smc->SetWorldScale3D(FVector(2.0, 2.0, 2.0));
    cube_act->RootComponent = smc;
    smc->RegisterComponent();

    // Enable Hardware Ray Tracing, 3D Froxel Volumetric Fog, and Volumetric Clouds
    auto setCVar = [](const TCHAR* name, int val) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) cv->Set(val);
    };
    setCVar(TEXT("r.RayTracing"), 1);
    setCVar(TEXT("r.VolumetricFog.Froxels"), 1);
    setCVar(TEXT("r.VolumetricClouds"), 1);

    ooo::FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    if (renderer.Device()->SupportsHardwareRayTracing()) {
        CHECK(renderer.Device()->HasRayTracingTLAS());
    }

    bool found_rt = false, found_froxel = false;
    for (const auto& pt : renderer.Device()->LastPassTimings()) {
        if (pt.name == "HardwareRayTracing") found_rt = true;
        if (pt.name == "VolumetricFogFroxels") found_froxel = true;
    }
    CHECK(found_rt);
    CHECK(found_froxel);

    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(renderer.ReadbackRGBA8(rgba, rw, rh));
    CHECK_EQ(rw, 256);
    CHECK_EQ(rh, 144);
    double sum = 0.0;
    for (size_t i = 0; i < rgba.size(); i += 4) sum += rgba[i] + rgba[i + 1] + rgba[i + 2];
    CHECK(sum / static_cast<double>(rw * rh * 3) > 8.0);

    setCVar(TEXT("r.RayTracing"), 0);
    setCVar(TEXT("r.VolumetricFog.Froxels"), 0);
    renderer.Shutdown();
}

OOO_TEST(Bucket2_NativeMetalFXTemporalUpscaler) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Bucket2_NativeMetalFXTemporalUpscaler");
    ooo::Renderer renderer;
    CHECK(renderer.Initialize(320, 180, true, nullptr));

    UWorld* world = NewObject<UWorld>(nullptr, FName(TEXT("MetalFXWorld")));
    auto* pc = world->SpawnActor<APlayerController>();
    auto* cam = world->SpawnActor<ACameraActor>(FVector(-420.0, 0.0, 140.0), FRotator(-10.0, 0.0, 0.0));
    pc->SetViewTarget(cam);
    world->FirstPlayerController = pc;

    auto* sphere_act = world->SpawnActor<AActor>(FVector(0.0, 0.0, 60.0), FRotator::ZeroRotator);
    auto* smc = NewObject<UStaticMeshComponent>(sphere_act);
    smc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere")));
    smc->SetWorldScale3D(FVector(2.0, 2.0, 2.0));
    sphere_act->RootComponent = smc;
    smc->RegisterComponent();

    // Render native 100% baseline
    auto setCVar = [](const TCHAR* name, int val) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) cv->Set(val);
    };
    setCVar(TEXT("r.ScreenPercentage"), 100);
    setCVar(TEXT("r.MetalFX"), 1);
    ooo::FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    std::vector<uint8_t> native_rgba;
    int nw = 0, nh = 0;
    CHECK(renderer.ReadbackRGBA8(native_rgba, nw, nh));

    // Render at 67% internal resolution with Apple MetalFX Temporal Scaler
    setCVar(TEXT("r.ScreenPercentage"), 67);
    setCVar(TEXT("r.MetalFX"), 1);
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(std::fabs(renderer.Device()->GetRenderScale() - 0.67f) < 0.02f);

    std::vector<uint8_t> mfx_rgba;
    int mw = 0, mh = 0;
    CHECK(renderer.ReadbackRGBA8(mfx_rgba, mw, mh));
    CHECK_EQ(mw, nw);
    CHECK_EQ(mh, nh);

    if (renderer.Device()->SupportsTemporalUpscaler()) {
        bool found_mfx = false;
        for (const auto& pt : renderer.Device()->LastPassTimings()) {
#ifdef __APPLE__
            if (pt.name == "MetalFX_Upscale") found_mfx = true;
#else
            if (pt.name == "TemporalUpscale" || pt.name == "MetalFX_Upscale") found_mfx = true;
#endif
        }
        CHECK(found_mfx);
        auto diff = ooo::ComputeImageVisualDiff(native_rgba.data(), mfx_rgba.data(), nw, nh);
        CHECK(diff.valid);
        CHECK(diff.ssim > 0.75);
    }

    setCVar(TEXT("r.ScreenPercentage"), 100);
    renderer.Shutdown();
}

OOO_TEST(Bucket2_AdvancedMaterialCompilerShadingModelsAndMPC) {
    // 1. Register a Material Parameter Collection (MPC) by UUIDv7
    ooo::UMaterialParameterCollection mpc;
    mpc.name = "MPC_GlobalEnv";
    mpc.SetVectorParameter("TintColor", {0.2f, 0.7f, 0.9f, 1.0f});
    mpc.SetScalarParameter("Wetness", 0.75f);
    const ooo::Uuid7 mpc_id = ooo::MaterialParameterCollectionRegistry::Get().Register(mpc);
    CHECK(ooo::MaterialParameterCollectionRegistry::Get().Contains(mpc_id));

    auto buildAndVerify = [&](ooo::EMaterialShadingModel model, const char* expected_token) {
        ooo::UMaterialGraph g;
        g.name = "AdvancedMat";
        g.shading_model = model;

        ooo::FMaterialExprNode pom;
        pom.kind = ooo::EMaterialExprKind::ParallaxOcclusion;
        pom.pom_height_ratio = 0.05f;
        pom.pom_steps = 8;
        auto id_pom = g.AddNode(pom);

        ooo::FMaterialExprNode tex;
        tex.kind = ooo::EMaterialExprKind::TextureSample;
        tex.input_a = id_pom;
        auto id_tex = g.AddNode(tex);

        ooo::FMaterialExprNode mpc_n;
        mpc_n.kind = ooo::EMaterialExprKind::CollectionParameter;
        mpc_n.collection_id = mpc_id;
        mpc_n.param_name = "TintColor";
        auto id_mpc = g.AddNode(mpc_n);

        ooo::FMaterialExprNode custom;
        custom.kind = ooo::EMaterialExprKind::CustomCode;
        custom.custom_code = "return clamp(A * B + float3(0.05f, 0.05f, 0.05f), 0.0f, 1.0f);";
        custom.input_a = id_tex;
        custom.input_b = id_mpc;
        auto id_custom = g.AddNode(custom);

        ooo::FMaterialExprNode c_cc;
        c_cc.kind = ooo::EMaterialExprKind::Constant;
        c_cc.scalar_value = 0.85f;
        auto id_cc = g.AddNode(c_cc);

        ooo::FMaterialExprNode c_aniso;
        c_aniso.kind = ooo::EMaterialExprKind::Constant;
        c_aniso.scalar_value = 0.6f;
        auto id_aniso = g.AddNode(c_aniso);

        ooo::FMaterialExprNode c_sss;
        c_sss.kind = ooo::EMaterialExprKind::Constant3;
        c_sss.vec3_value[0] = 0.9f; c_sss.vec3_value[1] = 0.3f; c_sss.vec3_value[2] = 0.2f;
        auto id_sss = g.AddNode(c_sss);

        g.BaseColor = id_custom;
        g.ClearCoat = id_cc;
        g.Anisotropy = id_aniso;
        g.SubsurfaceColor = id_sss;

        auto hlsl = ooo::CompileMaterialGraph(g, ooo::EShaderTargetLang::DirectX12HLSL);
        CHECK(hlsl.ok);
        CHECK(hlsl.source.find("CustomNode_0") != std::string::npos);
        CHECK(hlsl.source.find("pom_uv") != std::string::npos);
        CHECK(hlsl.source.find("mpc_TintColor") != std::string::npos);

        auto msl = ooo::CompileMaterialGraphFullPbrMsl(g);
        CHECK(msl.ok);
        CHECK(msl.source.find(expected_token) != std::string::npos);
#ifdef _WIN32
        auto plat_sh = ooo::CompileMaterialGraphFullPbrHlsl(g);
        CHECK(plat_sh.ok);
        return plat_sh.source;
#else
        return msl.source;
#endif
    };

    std::string cc_msl = buildAndVerify(ooo::EMaterialShadingModel::ClearCoat, "Clear-Coat");
    std::string aniso_msl = buildAndVerify(ooo::EMaterialShadingModel::Anisotropic, "CustomD_GGX_Aniso");
    std::string sss_msl = buildAndVerify(ooo::EMaterialShadingModel::Subsurface, "Subsurface Scattering");
    std::string unlit_msl = buildAndVerify(ooo::EMaterialShadingModel::Unlit, "color = albedo + mo.emissive;");

    // Live-compile all 4 shading models on real Metal 3 GPU!
    OOO_SKIP_IF_NO_PLATFORM_GPU("Bucket2_ShadingModelsCompile");
    auto dev = ooo_test::CreatePlatformTestRHIDevice();
    CHECK(dev && dev->Initialize(128, 128, true, nullptr));
    CHECK(dev->CompileCustomMaterialShader(ooo::Uuid7::New(), cc_msl, false));
    CHECK(dev->CompileCustomMaterialShader(ooo::Uuid7::New(), aniso_msl, false));
    CHECK(dev->CompileCustomMaterialShader(ooo::Uuid7::New(), sss_msl, false));
    CHECK(dev->CompileCustomMaterialShader(ooo::Uuid7::New(), unlit_msl, false));
    dev->Shutdown();
}
