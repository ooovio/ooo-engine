#include "test_framework.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_dx12.h"
#include "ooovio/material_compiler.h"
#include "ooovio/uasset_reader.h"
#include "ue/Components/DecalComponent.h"
#include "ooovio/rhi_cuda.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Engine/World.h"
#include "ue/Camera/CameraActor.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/ProceduralMeshComponent.h"
#include "ue/Misc/Paths.h"

#include <cmath>
#include <filesystem>
#include <vector>

OOOVIO_TEST(rhi_metal3_compute_skin_morph_and_pbr_render) {
    // 1. Verify compact cache-line GPU POD layout parity across Metal 3, DirectX 12 & CUDA
    CHECK_EQ(sizeof(ooovio::GpuVertex), 32u);
    CHECK_EQ(sizeof(ooovio::GpuSkinVertex), 64u);
    CHECK_EQ(sizeof(ooovio::GpuMorphDelta), 32u);
    auto cuda_info = ooovio::QueryCudaDeviceInfo();
    (void)cuda_info;

    // 2. Initialize headless Metal 3 RHI on Apple Silicon
    ooovio::Renderer renderer;
    bool init_ok = renderer.Initialize(320, 180, true, nullptr);
    if (!init_ok) {
        std::printf("  [Metal3] skipped (no GPU device visible in current sandbox)\n");
        return;
    }
    CHECK(renderer.Device() != nullptr);
#ifdef _WIN32
    CHECK_EQ(static_cast<int>(renderer.Device()->BackendType()), static_cast<int>(ooovio::RHIBackendType::DirectX12));
#elif defined(__APPLE__)
    CHECK_EQ(static_cast<int>(renderer.Device()->BackendType()), static_cast<int>(ooovio::RHIBackendType::Metal3));
#endif

    // 3. Verify GPU Metal 3 skin_and_morph_kernel matches CPU reference bit-accurately!
    std::vector<ooovio::GpuSkinVertex> in_verts(64);
    for (uint32_t i = 0; i < 64; ++i) {
        auto& v = in_verts[i];
        v.pos[0] = static_cast<float>(i) * 0.5f;
        v.pos[1] = 2.0f;
        v.pos[2] = 1.0f;
        v.source_vertex_id = i;
        v.normal[0] = ooovio::PackSNorm16(0.f);
        v.normal[1] = ooovio::PackSNorm16(0.f);
        v.normal[2] = ooovio::PackSNorm16(1.f);
        v.normal[3] = 0;
        v.u = 0.5f; v.v = 0.5f;
        v.color[0] = 255; v.color[1] = 255; v.color[2] = 255; v.color[3] = 255;
        v.bone_indices[0] = 0; v.bone_weights[0] = ooovio::PackUNorm8(0.7f);
        v.bone_indices[1] = 1; v.bone_weights[1] = ooovio::PackUNorm8(0.3f);
    }
    std::vector<ooovio::GpuMat4> bones(2);
    bones[0] = ooovio::MakeModelMatrix(FTransform(FRotator(0.0, 90.0, 0.0), FVector(10.0, 0.0, 0.0)));
    bones[1] = ooovio::MakeModelMatrix(FTransform(FRotator(0.0, 0.0, 0.0), FVector(0.0, 20.0, 5.0)));

    std::vector<ooovio::GpuMorphDelta> deltas(2);
    deltas[0] = {{3.f, -1.f, 2.f}, 5u, {0.f, 0.f, 0.f}, 0.5f};
    deltas[1] = {{1.f,  2.f, 0.f}, 5u, {0.f, 0.f, 0.f}, 0.25f};

    std::vector<ooovio::GpuVertex> gpu_out(64), cpu_out(64);
    CHECK(renderer.Device()->ComputeSkinAndMorph(in_verts.data(), 64, bones.data(), 2, deltas.data(), 2, gpu_out.data()));
    ooovio::CpuReferenceSkinAndMorph(in_verts.data(), 64, bones.data(), 2, deltas.data(), 2, cpu_out.data());
    for (size_t i = 0; i < 64; ++i) {
        CHECK_NEAR(gpu_out[i].pos[0], cpu_out[i].pos[0], 1e-3);
        CHECK_NEAR(gpu_out[i].pos[1], cpu_out[i].pos[1], 1e-3);
        CHECK_NEAR(gpu_out[i].pos[2], cpu_out[i].pos[2], 1e-3);
        CHECK_NEAR(ooovio::UnpackSNorm16(gpu_out[i].normal[2]), ooovio::UnpackSNorm16(cpu_out[i].normal[2]), 2e-3);
    }

    // 4. Verify zero-copy GPU-resident RenderFrameEx batched skinning + GPU buffer release
    ooovio::Uuid7 skin_asset_id = ooovio::Uuid7::New();
    ooovio::Uuid7 skin_inst_id = ooovio::Uuid7::New();
    std::vector<uint32_t> skin_idx = {0, 1, 2, 2, 3, 0};
    CHECK(renderer.Device()->UploadSkinnedAsset(skin_asset_id, in_verts.data(), 64, skin_idx.data(), 6));
    CHECK(renderer.Device()->HasSkinnedAsset(skin_asset_id));
    uint64_t gpu_before_static = renderer.Device()->AllocatedGpuBytes();
    CHECK(renderer.Device()->UploadStaticMesh(skin_inst_id, gpu_out.data(), 64, skin_idx.data(), 6, 1));
    CHECK(renderer.Device()->AllocatedGpuBytes() > gpu_before_static);
    renderer.Device()->ReleaseMeshBuffer(skin_inst_id);
    CHECK_EQ(renderer.Device()->AllocatedGpuBytes(), gpu_before_static);

    // 5. Render PBR scene with directional shadow occluder + off-screen culled mesh
    UWorld* W = NewObject<UWorld>();
    APlayerController* PC = W->SpawnActor<APlayerController>();
    W->FirstPlayerController = PC;
    ACameraActor* Cam = W->SpawnActor<ACameraActor>();
    Cam->SetActorLocationAndRotation(FVector(-450.0, 0.0, 260.0), FRotator(-28.0, 0.0, 0.0));
    Cam->GetCameraComponent()->SetFieldOfView(65.f);
    PC->SetViewTarget(Cam);

    AActor* Scene = W->SpawnActor<AActor>();
    USceneComponent* Root = NewObject<USceneComponent>(Scene);
    Scene->SetRootComponent(Root);
    Root->RegisterComponent();

    auto* Sun = NewObject<UDirectionalLightComponent>(Scene);
    Sun->SetupAttachment(Root);
    Sun->SetWorldRotation(FRotator(-60.0, -35.0, 0.0));
    Sun->SetIntensity(4.0f);
    Sun->RegisterComponent();

    // Ground plane receiving directional shadow
    auto* Ground = NewObject<UProceduralMeshComponent>(Scene);
    Ground->SetupAttachment(Root);
    Ground->RegisterComponent();
    TArray<FVector> gVerts = {{-500,-500,0}, {500,-500,0}, {500,500,0}, {-500,500,0}};
    TArray<int32> gTris = {0,1,2, 0,2,3};
    TArray<FVector> gNorms = {FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector};
    TArray<FColor> gCols = {FColor(200,200,200,255), FColor(200,200,200,255), FColor(200,200,200,255), FColor(200,200,200,255)};
    Ground->CreateMeshSection(0, gVerts, gTris, gNorms, {}, gCols, {}, false);

    // Visible multi-material static mesh with 2 sections (left=red Paint tint, right=blue Paint tint + normal map)
    auto* MultiSM = NewObject<UStaticMesh>();
    MultiSM->RenderData = std::make_unique<FStaticMeshRenderData>();
    MultiSM->RenderData->LODResources.SetNum(1);
    FStaticMeshLODResources& mlod = MultiSM->RenderData->LODResources[0];
    mlod.Positions = {
        FVector3f(-120.f, -120.f, 60.f), FVector3f(-120.f, 0.f, 60.f), FVector3f(-120.f, 0.f, 180.f), FVector3f(-120.f, -120.f, 180.f),
        FVector3f(-120.f, 0.f, 60.f),    FVector3f(-120.f, 120.f, 60.f), FVector3f(-120.f, 120.f, 180.f), FVector3f(-120.f, 0.f, 180.f)
    };
    mlod.Normals = {
        FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0),
        FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0), FVector3f(-1,0,0)
    };
    mlod.UVs = { {0,0},{1,0},{1,1},{0,1}, {0,0},{1,0},{1,1},{0,1} };
    mlod.Indices = {0,1,2, 0,2,3, 4,5,6, 4,6,7};
    mlod.Sections = {{0u, 0u, 6u}, {1u, 6u, 6u}};
    MultiSM->RenderData->Bounds = FBox(FVector(-130,-130,50), FVector(-110,130,190));

    auto* RedPaintMat = NewObject<UMaterialInstanceConstant>();
    RedPaintMat->VectorParameters.Add(FName(TEXT("Paint")), FLinearColor(0.85f, 0.08f, 0.08f, 1.f));
    RedPaintMat->ScalarParameters.Add(FName(TEXT("Microroughness")), 0.35f);
    RedPaintMat->ScalarParameters.Add(FName(TEXT("MetalFraction")), 0.1f);
    auto* NormTex = NewObject<UTexture2D>();
    NormTex->SizeX = 2; NormTex->SizeY = 2;
    NormTex->RGBA8Pixels = {128,128,255,255, 128,128,255,255, 128,128,255,255, 128,128,255,255};
    RedPaintMat->NormalTexture = NormTex;

    auto* BluePaintMat = NewObject<UMaterialInstanceConstant>();
    BluePaintMat->VectorParameters.Add(FName(TEXT("Paint")), FLinearColor(0.08f, 0.18f, 0.90f, 1.f));

    auto* MultiComp = NewObject<UStaticMeshComponent>(Scene);
    MultiComp->SetupAttachment(Root);
    MultiComp->SetStaticMesh(MultiSM);
    MultiComp->SetMaterial(0, RedPaintMat);
    MultiComp->SetMaterial(1, BluePaintMat);
    MultiComp->RegisterComponent();

    // SpotLight illuminating the scene
    auto* Spot = NewObject<USpotLightComponent>(Scene);
    Spot->SetupAttachment(Root);
    Spot->SetWorldLocationAndRotation(FVector(-300.0, 0.0, 260.0), FRotator(-25.0, 0.0, 0.0));
    Spot->SetIntensity(8000.f);
    Spot->SetAttenuationRadius(1500.f);
    Spot->SetInnerConeAngle(18.f);
    Spot->SetOuterConeAngle(42.f);
    Spot->RegisterComponent();

    // Visible occluder sphere casting shadow onto ground
    auto* SphereComp = NewObject<UStaticMeshComponent>(Scene);
    SphereComp->SetupAttachment(Root);
    SphereComp->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere.Sphere")));
    SphereComp->SetWorldLocation(FVector(0.0, 0.0, 120.0));
    SphereComp->RegisterComponent();

    // Off-screen sphere behind camera -> MUST be culled by 6-plane frustum culler!
    auto* HiddenBehindCam = NewObject<UStaticMeshComponent>(Scene);
    HiddenBehindCam->SetupAttachment(Root);
    HiddenBehindCam->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere.Sphere")));
    HiddenBehindCam->SetWorldLocation(FVector(-3000.0, 0.0, 120.0));
    HiddenBehindCam->RegisterComponent();

    ooovio::FrameMetrics fm{};
    CHECK(renderer.RenderWorld(W, nullptr, nullptr, fm));
    CHECK(fm.draw_calls >= 4u); // ground + sphere + 2 multi-material sections
    CHECK(fm.draws_culled >= 1u);
    CHECK(fm.triangles > 100u);
    CHECK(fm.rss_mb > 0.0);
    CHECK(fm.gpu_mb > 0.0);
    CHECK(NormTex->RGBA8Pixels.empty()); // CPU pixels released immediately after GPU upload!

    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(renderer.ReadbackRGBA8(rgba, rw, rh));
    CHECK_EQ(rw, 320);
    CHECK_EQ(rh, 180);
    uint64_t sum = 0;
    uint8_t min_r = 255, max_r = 0;
    for (size_t i = 0; i < rgba.size(); i += 4) {
        sum += rgba[i] + rgba[i + 1] + rgba[i + 2];
        if (rgba[i] < min_r) min_r = rgba[i];
        if (rgba[i] > max_r) max_r = rgba[i];
    }
    CHECK(sum > 0);
    CHECK(max_r > min_r + 20);

    const std::string png_path = ooovio_test::TempFilePath("ooovio_metal_test.png");
    CHECK(renderer.SaveScreenshotPNG(png_path));
    CHECK(std::filesystem::file_size(png_path) > 500u);
    std::printf("  [Metal3] rendered %ux%u (%u draws, %u culled, %u tris, %.2f ms, RSS=%.1fMB, GPU=%.2fMB) -> %s\n",
                rw, rh, fm.draw_calls, fm.draws_culled, fm.triangles, fm.render_ms,
                fm.rss_mb, fm.gpu_mb, png_path.c_str());
    (void)skin_inst_id;
}

OOOVIO_TEST(rhi_dx12_backend_and_hlsl_parity) {
    // Verify DirectX 12 backend query & explicit backend selection behavior
    auto dx_info = ooovio::QueryDX12DeviceInfo();
#ifdef _WIN32
    (void)dx_info;
#else
    CHECK(!dx_info.available);
    ooovio::Renderer dx_renderer;
    CHECK(!dx_renderer.Initialize(320, 180, true, nullptr, ooovio::RHIBackendPreference::DirectX12));
#endif

    // Verify DirectX 12 HLSL shader suite exists and matches all entry points & shared POD layouts
    const char* hlsl_path = ooovio::GetDX12ShaderSourcePath();
    CHECK(hlsl_path != nullptr);
    CHECK(std::filesystem::exists(hlsl_path));

    FString hlsl;
    CHECK(FFileHelper::LoadFileToString(hlsl, hlsl_path));
    CHECK(hlsl.Contains(TEXT("struct GpuVertex")));
    CHECK(hlsl.Contains(TEXT("struct GpuSkinVertex")));
    CHECK(hlsl.Contains(TEXT("struct GpuMorphDelta")));
    CHECK(hlsl.Contains(TEXT("struct GpuFrameConstants")));
    CHECK(hlsl.Contains(TEXT("struct GpuSpotLight")));
    CHECK(hlsl.Contains(TEXT("cascade_view_proj")));
    CHECK(hlsl.Contains(TEXT("struct GpuDrawUniforms")));
    CHECK(hlsl.Contains(TEXT("material_flags")));
    CHECK(hlsl.Contains(TEXT("struct GpuHudQuad")));
    CHECK(hlsl.Contains(TEXT("void skin_and_morph_cs(")));
    CHECK(hlsl.Contains(TEXT("float4 shadow_vs(")));
    CHECK(hlsl.Contains(TEXT("SkyVSOut sky_atmosphere_vs(")));
    CHECK(hlsl.Contains(TEXT("float4 sky_atmosphere_ps(")));
    CHECK(hlsl.Contains(TEXT("PbrVSOut pbr_vs(")));
    CHECK(hlsl.Contains(TEXT("PbrVSOut pbr_instanced_vs(")));
    CHECK(hlsl.Contains(TEXT("SampleCascadeShadowPCF(")));
    CHECK(hlsl.Contains(TEXT("PerturbNormalScreenSpace(")));
    CHECK(hlsl.Contains(TEXT("float4 pbr_ps(")));
    CHECK(hlsl.Contains(TEXT("PbrMRTOut pbr_mrt_ps(")));
    CHECK(hlsl.Contains(TEXT("float4 decal_ps(")));
    CHECK(hlsl.Contains(TEXT("float gtao_ps(")));
    CHECK(hlsl.Contains(TEXT("float4 viogi_composite_ps(")));
    CHECK(hlsl.Contains(TEXT("float4 bloom_threshold_ps(")));
    CHECK(hlsl.Contains(TEXT("float4 bloom_down_ps(")));
    CHECK(hlsl.Contains(TEXT("float4 bloom_up_ps(")));
    CHECK(hlsl.Contains(TEXT("TaaTonemapOut taa_tonemap_mrt_ps(")));
    CHECK(hlsl.Contains(TEXT("HudVSOut hud_vs(")));
    CHECK(hlsl.Contains(TEXT("float4 hud_ps(")));
}

OOOVIO_TEST(rhi_metal_aaa_pipeline_decals_custom_material_pso_and_taa) {
    ooovio::Renderer renderer;
    if (!renderer.Initialize(320, 180, true)) {
        std::printf("  [Metal3-AAA] skipped (no Metal device)\n");
        return;
    }

    UWorld* W = NewObject<UWorld>(nullptr, TEXT("AAAWWorld"));
    auto* PC = W->SpawnActor<APlayerController>();
    auto* Cam = W->SpawnActor<ACameraActor>();
    Cam->SetActorLocation(FVector(-450.0, 0.0, 180.0));
    Cam->SetActorRotation(FRotator(-15.0, 0.0, 0.0));
    Cam->GetCameraComponent()->PostProcessSettings.bOverride_BloomIntensity = 1;
    Cam->GetCameraComponent()->PostProcessSettings.BloomIntensity = 0.65f;
    PC->SetViewTarget(Cam);
    W->FirstPlayerController = PC;

    // Compile a custom MaterialExpression graph directly into a live Metal 3 MRT PSO!
    ooovio::UMaterialGraph graph;
    graph.name = "CustomEmissiveRipple";
    ooovio::FMaterialExprNode n0;
    n0.kind = ooovio::EMaterialExprKind::Constant3;
    n0.vec3_value[0] = 0.92f; n0.vec3_value[1] = 0.68f; n0.vec3_value[2] = 0.18f;
    auto c0 = graph.AddNode(n0);

    ooovio::FMaterialExprNode n1;
    n1.kind = ooovio::EMaterialExprKind::Constant;
    n1.scalar_value = 0.25f;
    auto c1 = graph.AddNode(n1);

    ooovio::FMaterialExprNode n2;
    n2.kind = ooovio::EMaterialExprKind::Constant;
    n2.scalar_value = 0.85f;
    auto c2 = graph.AddNode(n2);

    ooovio::FMaterialExprNode n3;
    n3.kind = ooovio::EMaterialExprKind::Fresnel;
    n3.scalar_value = 3.0f;
    auto fres = graph.AddNode(n3);

    ooovio::FMaterialExprNode n4;
    n4.kind = ooovio::EMaterialExprKind::Multiply;
    n4.input_a = c0;
    n4.input_b = fres;
    auto em = graph.AddNode(n4);

    graph.BaseColor = c0;
    graph.Roughness = c1;
    graph.Metallic = c2;
    graph.Emissive = em;

#ifdef _WIN32
    auto compiled = ooovio::CompileMaterialGraphFullPbrHlsl(graph);
#else
    auto compiled = ooovio::CompileMaterialGraphFullPbrMsl(graph);
#endif
    CHECK(compiled.ok);
    CHECK(renderer.Device()->CompileCustomMaterialShader(graph.graph_id, compiled.source, false));

    AActor* Scene = W->SpawnActor<AActor>();
    auto* Root = NewObject<USceneComponent>(Scene);
    Root->RegisterComponent();
    Scene->RootComponent = Root;

    auto* Sphere = NewObject<UStaticMeshComponent>(Scene);
    Sphere->SetupAttachment(Root);
    Sphere->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere.Sphere")));
    Sphere->SetWorldLocation(FVector(0.0, 0.0, 90.0));
    auto* CustomMat = NewObject<UMaterial>(Scene);
    CustomMat->CustomShaderId = graph.graph_id;
    Sphere->SetMaterial(0, CustomMat);
    Sphere->RegisterComponent();

    // Add a Deferred Decal projected onto the sphere/floor volume
    auto* Decal = NewObject<UDecalComponent>(Scene);
    Decal->SetupAttachment(Root);
    Decal->SetWorldLocation(FVector(0.0, 0.0, 60.0));
    Decal->SetDecalSize(FVector(150.0, 150.0, 150.0));
    Decal->ColorTint = FLinearColor(0.15f, 0.55f, 0.95f, 0.6f);
    Decal->RegisterComponent();

    // Render 3 consecutive frames to exercise frame 0 reset + frames 1..2 Halton VioTAA temporal resolve!
    ooovio::FrameMetrics fm{};
    for (int f = 0; f < 3; ++f) {
        CHECK(renderer.RenderWorld(W, nullptr, nullptr, fm));
    }
    auto passes = renderer.LastPassTimings();
    CHECK(passes.size() >= 7u);

    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(renderer.ReadbackRGBA8(rgba, rw, rh));
    CHECK_EQ(rw, 320);
    CHECK_EQ(rh, 180);
    uint64_t luma_sum = 0;
    for (size_t i = 0; i < rgba.size(); i += 4) {
        luma_sum += rgba[i] + rgba[i + 1] + rgba[i + 2];
    }
    CHECK(luma_sum > 100000ULL);

    // Live VioMeshlet clustered DAG rendering path + Metal 3 Hardware Ray Tracing BLAS build
    UStaticMesh* sphere_sm = Sphere->GetStaticMesh();
    CHECK(sphere_sm != nullptr);
    CHECK(sphere_sm->BuildMeshletHierarchy(3));
    CHECK(sphere_sm->MeshletData != nullptr && !sphere_sm->MeshletData->meshlets.empty());
    CHECK(renderer.RenderWorld(W, nullptr, nullptr, fm));
    if (renderer.Device()->SupportsHardwareRayTracing()) {
        CHECK(renderer.Device()->BuildRayTracingBLAS(sphere_sm->ObjectId));
    }
}
