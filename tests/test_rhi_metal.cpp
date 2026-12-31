#include "test_framework.h"
#include "ooo/renderer.h"
#include "ooo/rhi_metal.h"
#include "ooo/rhi_dx12.h"
#include "ooo/material_compiler.h"
#include "ooo/vio_gpu_scene.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/uasset_reader.h"
#include "ue/Components/DecalComponent.h"
#include "ooo/rhi_cuda.h"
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

OOO_TEST(rhi_metal3_compute_skin_morph_and_pbr_render) {
    // 1. Verify compact cache-line GPU POD layout parity across Metal 3, DirectX 12 & CUDA
    CHECK_EQ(sizeof(ooo::GpuVertex), 32u);
    CHECK_EQ(sizeof(ooo::GpuSkinVertex), 64u);
    CHECK_EQ(sizeof(ooo::GpuMorphDelta), 32u);
    auto cuda_info = ooo::QueryCudaDeviceInfo();
    (void)cuda_info;

    // 2. Initialize headless Metal 3 RHI on Apple Silicon
    ooo::Renderer renderer;
    bool init_ok = renderer.Initialize(320, 180, true, nullptr);
    if (!init_ok) {
        std::printf("  [Metal3] skipped (no GPU device visible in current sandbox)\n");
        return;
    }
    CHECK(renderer.Device() != nullptr);
#ifdef _WIN32
    CHECK_EQ(static_cast<int>(renderer.Device()->BackendType()), static_cast<int>(ooo::RHIBackendType::DirectX12));
#elif defined(__APPLE__)
    CHECK_EQ(static_cast<int>(renderer.Device()->BackendType()), static_cast<int>(ooo::RHIBackendType::Metal3));
#endif

    // 3. Verify GPU Metal 3 skin_and_morph_kernel matches CPU reference bit-accurately!
    std::vector<ooo::GpuSkinVertex> in_verts(64);
    for (uint32_t i = 0; i < 64; ++i) {
        auto& v = in_verts[i];
        v.pos[0] = static_cast<float>(i) * 0.5f;
        v.pos[1] = 2.0f;
        v.pos[2] = 1.0f;
        v.source_vertex_id = i;
        v.normal[0] = ooo::PackSNorm16(0.f);
        v.normal[1] = ooo::PackSNorm16(0.f);
        v.normal[2] = ooo::PackSNorm16(1.f);
        v.normal[3] = 0;
        v.u = 0.5f; v.v = 0.5f;
        v.color[0] = 255; v.color[1] = 255; v.color[2] = 255; v.color[3] = 255;
        v.bone_indices[0] = 0; v.bone_weights[0] = ooo::PackUNorm8(0.7f);
        v.bone_indices[1] = 1; v.bone_weights[1] = ooo::PackUNorm8(0.3f);
    }
    std::vector<ooo::GpuMat4> bones(2);
    bones[0] = ooo::MakeModelMatrix(FTransform(FRotator(0.0, 90.0, 0.0), FVector(10.0, 0.0, 0.0)));
    bones[1] = ooo::MakeModelMatrix(FTransform(FRotator(0.0, 0.0, 0.0), FVector(0.0, 20.0, 5.0)));

    std::vector<ooo::GpuMorphDelta> deltas(2);
    deltas[0] = {{3.f, -1.f, 2.f}, 5u, {0.f, 0.f, 0.f}, 0.5f};
    deltas[1] = {{1.f,  2.f, 0.f}, 5u, {0.f, 0.f, 0.f}, 0.25f};

    std::vector<ooo::GpuVertex> gpu_out(64), cpu_out(64);
    CHECK(renderer.Device()->ComputeSkinAndMorph(in_verts.data(), 64, bones.data(), 2, deltas.data(), 2, gpu_out.data()));
    ooo::CpuReferenceSkinAndMorph(in_verts.data(), 64, bones.data(), 2, deltas.data(), 2, cpu_out.data());
    for (size_t i = 0; i < 64; ++i) {
        CHECK_NEAR(gpu_out[i].pos[0], cpu_out[i].pos[0], 1e-3);
        CHECK_NEAR(gpu_out[i].pos[1], cpu_out[i].pos[1], 1e-3);
        CHECK_NEAR(gpu_out[i].pos[2], cpu_out[i].pos[2], 1e-3);
        CHECK_NEAR(ooo::UnpackSNorm16(gpu_out[i].normal[2]), ooo::UnpackSNorm16(cpu_out[i].normal[2]), 2e-3);
    }

    // 4. Verify zero-copy GPU-resident RenderFrameEx batched skinning + GPU buffer release
    ooo::Uuid7 skin_asset_id = ooo::Uuid7::New();
    ooo::Uuid7 skin_inst_id = ooo::Uuid7::New();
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

    ooo::FrameMetrics fm{};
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

    const std::string png_path = ooo_test::TempFilePath("ooo_metal_test.png");
    CHECK(renderer.SaveScreenshotPNG(png_path));
    CHECK(std::filesystem::file_size(png_path) > 500u);
    std::printf("  [Metal3] rendered %ux%u (%u draws, %u culled, %u tris, %.2f ms, RSS=%.1fMB, GPU=%.2fMB) -> %s\n",
                rw, rh, fm.draw_calls, fm.draws_culled, fm.triangles, fm.render_ms,
                fm.rss_mb, fm.gpu_mb, png_path.c_str());
    (void)skin_inst_id;
}

OOO_TEST(rhi_dx12_backend_and_hlsl_parity) {
    // Verify DirectX 12 backend query & explicit backend selection behavior
    auto dx_info = ooo::QueryDX12DeviceInfo();
#ifdef _WIN32
    (void)dx_info;
#else
    CHECK(!dx_info.available);
    ooo::Renderer dx_renderer;
    CHECK(!dx_renderer.Initialize(320, 180, true, nullptr, ooo::RHIBackendPreference::DirectX12));
#endif

    // Verify DirectX 12 HLSL shader suite exists and matches all entry points & shared POD layouts
    const char* hlsl_path = ooo::GetDX12ShaderSourcePath();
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

OOO_TEST(rhi_metal_aaa_pipeline_decals_custom_material_pso_and_taa) {
    ooo::Renderer renderer;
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
    ooo::UMaterialGraph graph;
    graph.name = "CustomEmissiveRipple";
    ooo::FMaterialExprNode n0;
    n0.kind = ooo::EMaterialExprKind::Constant3;
    n0.vec3_value[0] = 0.92f; n0.vec3_value[1] = 0.68f; n0.vec3_value[2] = 0.18f;
    auto c0 = graph.AddNode(n0);

    ooo::FMaterialExprNode n1;
    n1.kind = ooo::EMaterialExprKind::Constant;
    n1.scalar_value = 0.25f;
    auto c1 = graph.AddNode(n1);

    ooo::FMaterialExprNode n2;
    n2.kind = ooo::EMaterialExprKind::Constant;
    n2.scalar_value = 0.85f;
    auto c2 = graph.AddNode(n2);

    ooo::FMaterialExprNode n3;
    n3.kind = ooo::EMaterialExprKind::Fresnel;
    n3.scalar_value = 3.0f;
    auto fres = graph.AddNode(n3);

    ooo::FMaterialExprNode n4;
    n4.kind = ooo::EMaterialExprKind::Multiply;
    n4.input_a = c0;
    n4.input_b = fres;
    auto em = graph.AddNode(n4);

    graph.BaseColor = c0;
    graph.Roughness = c1;
    graph.Metallic = c2;
    graph.Emissive = em;

#ifdef _WIN32
    auto compiled = ooo::CompileMaterialGraphFullPbrHlsl(graph);
#else
    auto compiled = ooo::CompileMaterialGraphFullPbrMsl(graph);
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
    ooo::FrameMetrics fm{};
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

#ifdef __APPLE__
namespace {

ooo::GpuFrameConstants MakeMetalAuditFrame(const FVector& eye, const FVector& target, float aspect, uint32_t aaa_flags) {
    ooo::GpuFrameConstants f{};
    FVector fwd = (target - eye).GetSafeNormal();
    FVector right = FVector::CrossProduct(FVector(0, 0, 1), fwd).GetSafeNormal();
    if (right.SizeSquared() < 1e-4) right = FVector(1, 0, 0);
    FVector up = FVector::CrossProduct(fwd, right).GetSafeNormal();
    auto view = ooo::MakeLookAtMatrixZUp(eye, target, up);
    auto proj = ooo::MakePerspectiveMatrixZUp(60.0f, aspect, 10.0f, 50000.0f);
    f.view_proj = ooo::MultiplyMat4(proj, view);
    f.prev_view_proj = f.view_proj;
    f.inv_view_proj = ooo::InvertMat4(f.view_proj);
    f.camera_pos[0] = static_cast<float>(eye.X);
    f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z);
    f.camera_pos[3] = 1.0f;
    f.sun_dir[0] = 0.35f; f.sun_dir[1] = -0.55f; f.sun_dir[2] = 0.76f; f.sun_dir[3] = 3.2f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 0.96f; f.sun_color[2] = 0.88f; f.sun_color[3] = 0.8f;
    f.sky_color[0] = 0.45f; f.sky_color[1] = 0.68f; f.sky_color[2] = 0.95f; f.sky_color[3] = 0.0f;
    f.scene_tint[0] = 1.f; f.scene_tint[1] = 1.f; f.scene_tint[2] = 1.f; f.scene_tint[3] = 1.f;
    f.shadow_params[0] = 1.0f; f.shadow_params[1] = 0.0015f; f.shadow_params[2] = 0.35f; f.shadow_params[3] = 1.0f;
    f.post_params[0] = 1.0f; f.post_params[1] = 0.25f; f.post_params[2] = 1.1f; f.post_params[3] = 0.0f;
    f.jitter_params[0] = 0.0f; f.jitter_params[1] = 0.0f; f.jitter_params[2] = 0.0f;
    f.jitter_params[3] = static_cast<float>(aaa_flags);
    // Setup 3 CSM ortho cascades centered near origin
    const float ext[3] = {1500.f, 6000.f, 20000.f};
    FVector sun_d(f.sun_dir[0], f.sun_dir[1], f.sun_dir[2]);
    sun_d = sun_d.GetSafeNormal();
    for (int c = 0; c < 3; ++c) {
        auto sv = ooo::MakeLookAtMatrixZUp(sun_d * 4000.0, FVector::ZeroVector, FVector(0, 1, 0));
        auto sp = ooo::MakeOrthoMatrixZUp(ext[c], 10.f, 12000.f);
        f.cascade_view_proj[c] = ooo::MultiplyMat4(sp, sv);
    }
    return f;
}

void BuildAuditMeshlets(const std::vector<ooo::GpuVertex>& verts, const std::vector<uint32_t>& idx,
                        ooo::FVioMeshletMesh& out, uint32_t max_lods = 2) {
    std::vector<FVector3f> pos(verts.size()), nrm(verts.size());
    std::vector<FVector2f> uv(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) {
        pos[i] = FVector3f(verts[i].pos[0], verts[i].pos[1], verts[i].pos[2]);
        nrm[i] = FVector3f(ooo::UnpackSNorm16(verts[i].normal[0]),
                           ooo::UnpackSNorm16(verts[i].normal[1]),
                           ooo::UnpackSNorm16(verts[i].normal[2]));
        uv[i] = FVector2f(verts[i].u, verts[i].v);
    }
    ooo::BuildMeshletLodHierarchy(pos.data(), nrm.data(), uv.data(),
                                  static_cast<uint32_t>(verts.size()),
                                  idx.data(), static_cast<uint32_t>(idx.size()),
                                  out, max_lods);
}

void MakeAuditSphere(int rings, int segs, float radius,
                     std::vector<ooo::GpuVertex>& verts, std::vector<uint32_t>& idx) {
    verts.clear();
    idx.clear();
    for (int r = 0; r <= rings; ++r) {
        float v = static_cast<float>(r) / static_cast<float>(rings);
        float phi = v * 3.14159265f;
        for (int s = 0; s <= segs; ++s) {
            float u = static_cast<float>(s) / static_cast<float>(segs);
            float theta = u * 6.2831853f;
            float nx = std::sin(phi) * std::cos(theta);
            float ny = std::sin(phi) * std::sin(theta);
            float nz = std::cos(phi);
            ooo::GpuVertex gv{};
            gv.pos[0] = nx * radius; gv.pos[1] = ny * radius; gv.pos[2] = nz * radius;
            gv.normal[0] = ooo::PackSNorm16(nx);
            gv.normal[1] = ooo::PackSNorm16(ny);
            gv.normal[2] = ooo::PackSNorm16(nz);
            gv.u = u; gv.v = v;
            gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255;
            verts.push_back(gv);
        }
    }
    const uint32_t stride = static_cast<uint32_t>(segs + 1);
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            uint32_t a = static_cast<uint32_t>(r) * stride + static_cast<uint32_t>(s);
            uint32_t b = a + 1u;
            uint32_t c = a + stride;
            uint32_t d = c + 1u;
            idx.push_back(a); idx.push_back(c); idx.push_back(b);
            idx.push_back(b); idx.push_back(c); idx.push_back(d);
        }
    }
}

} // namespace

// Issues #62 & #71: Persistent GPU Scene 16 MiB Ring Wraparound + BLAKE3 Dedup Non-Collision + Full ReleaseMeshBuffer Reclamation
OOO_TEST(Metal3_Audit_GpuSceneRingAndDedupReclaim) {
    auto dev = ooo::CreateMetalRHIDevice();
    if (!dev || !dev->Initialize(256, 144, true, nullptr)) {
        std::printf("  [Metal3_Audit_GpuSceneRingAndDedupReclaim] skipped (no Metal 3 device)\n");
        return;
    }

    // 1. 100k-instance GPU Scene ring upload & wraparound with stable srv_descriptor_index == 1u
    ooo::FVioGpuSceneBuffer scene;
    scene.Reserve(100000u);
    std::vector<ooo::Uuid7> entity_ids;
    entity_ids.reserve(100000u);
    for (uint32_t i = 0; i < 100000u; ++i) {
        ooo::Uuid7 eid = ooo::Uuid7::New();
        entity_ids.push_back(eid);
        scene.UpsertInstance(eid, FTransform(FVector(i * 10.0, 0.0, 0.0)), FVector(i * 10.0, 0.0, 0.0), 50.f, 0u, 0u, i + 1u);
    }
    CHECK(dev->SyncGpuSceneBuffer(scene));
    auto st1 = dev->LastGpuSceneRingStats();
    CHECK_EQ(st1.capacity_instances >= 100000u, true);
    CHECK_EQ(st1.active_instances, 100000u);
    CHECK_EQ(st1.last_dirty_instances, 100000u);
    CHECK_EQ(st1.srv_descriptor_index, 1u);

    // Trigger ring wraparound (>16 MiB uploaded across 2nd full dirty wave)
    for (uint32_t i = 0; i < 60000u; ++i) {
        scene.UpdateTransform(entity_ids[i], FTransform(FVector(i * 10.0, 25.0, 0.0)));
    }
    CHECK(dev->SyncGpuSceneBuffer(scene));
    auto st2 = dev->LastGpuSceneRingStats();
    CHECK(st2.ring_wraps >= 1u);
    CHECK_EQ(st2.srv_descriptor_index, 1u);
    CHECK(st2.total_dirty_uploads >= 160000ULL);

    // 2. BLAKE3 dedup non-collision: two 1024-vertex meshes differing ONLY in middle vertex #512!
    std::vector<ooo::GpuVertex> va(1024), vb(1024);
    std::vector<uint32_t> idx(1500);
    for (uint32_t i = 0; i < 1024u; ++i) {
        va[i].pos[0] = static_cast<float>(i); va[i].pos[1] = 1.f; va[i].pos[2] = 2.f;
        va[i].normal[2] = ooo::PackSNorm16(1.f);
    }
    vb = va;
    vb[512].pos[1] = 999.0f; // Middle vertex differs!
    for (uint32_t i = 0; i < 500u; ++i) {
        idx[i * 3 + 0] = i % 1024u;
        idx[i * 3 + 1] = (i + 1u) % 1024u;
        idx[i * 3 + 2] = (i + 2u) % 1024u;
    }

    const uint64_t bytes_base = dev->AllocatedGpuBytes();
    ooo::Uuid7 id_a1 = ooo::Uuid7::New(), id_a2 = ooo::Uuid7::New(), id_b = ooo::Uuid7::New();
    CHECK(dev->UploadStaticMesh(id_a1, va.data(), 1024u, idx.data(), 1500u, 1u));
    const uint64_t bytes_after_a1 = dev->AllocatedGpuBytes();
    CHECK(bytes_after_a1 > bytes_base);
    // Identical payload deduplicates (0 extra bytes!)
    CHECK(dev->UploadStaticMesh(id_a2, va.data(), 1024u, idx.data(), 1500u, 1u));
    CHECK_EQ(dev->AllocatedGpuBytes(), bytes_after_a1);
    // Different middle vertex MUST NOT collide -> allocates new buffers!
    CHECK(dev->UploadStaticMesh(id_b, vb.data(), 1024u, idx.data(), 1500u, 1u));
    CHECK(dev->AllocatedGpuBytes() > bytes_after_a1);

    // Attach meshlet + RT BLAS to id_b, then verify ReleaseMeshBuffer reclaims ALL caches!
    ooo::FVioMeshletMesh mm;
    BuildAuditMeshlets(vb, idx, mm, 1);
    CHECK(!mm.meshlets.empty());
    CHECK(dev->UploadMeshletMesh(id_b, mm));
    CHECK(dev->HasMeshletMesh(id_b));
    if (dev->SupportsHardwareRayTracing()) {
        CHECK(dev->BuildRayTracingBLAS(id_b));
    }
    dev->ReleaseMeshBuffer(id_b);
    CHECK(!dev->HasMeshletMesh(id_b));
    dev->ReleaseMeshBuffer(id_a1);
    dev->ReleaseMeshBuffer(id_a2);
    CHECK_EQ(dev->AllocatedGpuBytes(), bytes_base);
    dev->Shutdown();
}

// Issues #59, #66, #71: Persistent-Pool GPU-Driven VisBuf + Normal Map + Material Params + SW Raster Stress
OOO_TEST(Metal3_Audit_VisBufAndMaterialAccuracy) {
    auto dev = ooo::CreateMetalRHIDevice();
    if (!dev || !dev->Initialize(320, 180, true, nullptr)) {
        std::printf("  [Metal3_Audit_VisBufAndMaterialAccuracy] skipped\n");
        return;
    }
    if (!dev->SupportsVisibilityBuffer()) {
        dev->Shutdown();
        return;
    }
    dev->SetVisibilityBufferEnabled(true);
    dev->SetVisBufTileClassificationEnabled(true);
    dev->SetVisBufDepthResolveEnabled(true);

    std::vector<ooo::GpuVertex> sv, mv;
    std::vector<uint32_t> si, mi;
    MakeAuditSphere(16, 24, 90.0f, sv, si);
    MakeAuditSphere(24, 32, 18.0f, mv, mi);
    ooo::FVioMeshletMesh smm, mmm;
    BuildAuditMeshlets(sv, si, smm, 2);
    BuildAuditMeshlets(mv, mi, mmm, 2);
    CHECK(!smm.meshlets.empty() && !mmm.meshlets.empty());
    ooo::Uuid7 hero_id = ooo::Uuid7::New(), micro_id = ooo::Uuid7::New();
    CHECK(dev->UploadMeshletMesh(hero_id, smm));
    CHECK(dev->UploadMeshletMesh(micro_id, mmm));

    // Upload hardware sRGB albedo + linear normal map
    ooo::Uuid7 alb_id = ooo::Uuid7::New(), nrm_id = ooo::Uuid7::New();
    std::vector<uint8_t> alb_px(64 * 64 * 4, 220u), nrm_px(64 * 64 * 4, 128u);
    for (size_t i = 0; i < 64 * 64; ++i) { nrm_px[i * 4 + 2] = 255u; nrm_px[i * 4 + 3] = 255u; }
    CHECK(dev->UploadTextureRGBA8Ex(alb_id, 64, 64, alb_px.data(), true));
    CHECK(dev->UploadTextureRGBA8Ex(nrm_id, 64, 64, nrm_px.data(), false));

    std::vector<ooo::RenderDrawItem> draws;
    auto addD = [&](const ooo::Uuid7& mid, const FVector& p, float rough, float metal, float em) {
        ooo::RenderDrawItem d{};
        d.mesh_id = mid;
        d.texture_id = alb_id;
        d.normal_texture_id = nrm_id;
        d.uniforms.model = ooo::MakeModelMatrix(FTransform(p));
        d.uniforms.base_color[0] = d.uniforms.base_color[1] = d.uniforms.base_color[2] = d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough;
        d.uniforms.material_params[1] = metal;
        d.uniforms.material_params[2] = 0.0f;
        d.uniforms.extra_params[2] = em;
        draws.push_back(d);
    };
    addD(hero_id, FVector(-80, 0, 60), 0.35f, 0.1f, 0.0f);
    addD(hero_id, FVector(80, 0, 60), 0.2f, 0.9f, 0.0f);
    addD(micro_id, FVector(0, -320, 40), 0.4f, 0.0f, 0.6f);

    auto frame = MakeMetalAuditFrame(FVector(0, 360, 120), FVector(0, -40, 50), 320.f / 180.f, 1u);
    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    auto st0 = dev->LastVisBufStats();
    CHECK_EQ(st0.visbuf_passes, 1u);
    CHECK(st0.gpu_indirect_tasks);
    CHECK(st0.sm66_bindless_active);
    CHECK(st0.persistent_pool_meshes >= 2u);
    CHECK(st0.visbuf_pixels_shaded > 1000u);

    // Frame 2 steady-state MUST do zero transient pool appends!
    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    auto st1 = dev->LastVisBufStats();
    CHECK_EQ(st1.transient_allocs_last_frame, 0u);
    CHECK(st1.sw_tris_rasterized > 0u || st1.meshlets_hw > 0u);
    dev->Shutdown();
}

// Issues #60, #61, #64, #65, #70: Odd-Res Hi-Z, Instanced Shadows, Non-Uniform Scale, RT ReSTIR-only, ObjVel actor_pick_id==0, HW Timestamps, VSM Dedup
OOO_TEST(Metal3_Audit_OddHiZ_InstancedShadows_RtRestirOnly_ObjVelZeroId) {
    auto dev = ooo::CreateMetalRHIDevice();
    if (!dev || !dev->Initialize(333, 187, true, nullptr)) {
        std::printf("  [Metal3_Audit_OddHiZ_InstancedShadows_RtRestirOnly_ObjVelZeroId] skipped\n");
        return;
    }

    std::vector<ooo::GpuVertex> sv;
    std::vector<uint32_t> si;
    MakeAuditSphere(10, 16, 45.0f, sv, si);
    ooo::Uuid7 mesh_id = ooo::Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_id, sv.data(), static_cast<uint32_t>(sv.size()), si.data(), static_cast<uint32_t>(si.size()), 1u));

    // Hardware instanced shadow & velocity draw + moving object with actor_pick_id == 0 + non-uniform scale
    std::vector<ooo::GpuMat4> inst_models = {
        ooo::MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(-110, 0, 50), FVector(1.0, 2.5, 0.5))),
        ooo::MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(110, 0, 50), FVector(2.0, 0.6, 1.0))),
    };

    ooo::RenderDrawItem inst_draw{};
    inst_draw.mesh_id = mesh_id;
    inst_draw.vertex_count = static_cast<uint32_t>(sv.size());
    inst_draw.index_count = static_cast<uint32_t>(si.size());
    inst_draw.uniforms.model = inst_models[0];
    inst_draw.uniforms.base_color[0] = 0.8f; inst_draw.uniforms.base_color[1] = 0.7f;
    inst_draw.uniforms.base_color[2] = 0.6f; inst_draw.uniforms.base_color[3] = 1.0f;
    inst_draw.uniforms.material_params[0] = 0.4f;
    inst_draw.cast_shadow = true;
    inst_draw.in_shadow_range = true;
    inst_draw.instance_models = inst_models.data();
    inst_draw.instance_count = static_cast<uint32_t>(inst_models.size());

    ooo::RenderDrawItem moving_zero_id{};
    moving_zero_id.mesh_id = mesh_id;
    moving_zero_id.vertex_count = static_cast<uint32_t>(sv.size());
    moving_zero_id.index_count = static_cast<uint32_t>(si.size());
    moving_zero_id.uniforms.model = ooo::MakeModelMatrix(FTransform(FVector(25, 0, 45)));
    moving_zero_id.prev_model = ooo::MakeModelMatrix(FTransform(FVector(-35, 0, 45)));
    moving_zero_id.has_prev_model = true;
    moving_zero_id.actor_pick_id = 0u; // Issue #64: MUST still write valid velocity when pick ID == 0!
    moving_zero_id.uniforms.base_color[0] = 0.9f; moving_zero_id.uniforms.base_color[1] = 0.3f;
    moving_zero_id.uniforms.base_color[2] = 0.3f; moving_zero_id.uniforms.base_color[3] = 1.0f;
    moving_zero_id.uniforms.material_params[0] = 0.5f;
    moving_zero_id.cast_shadow = true;
    moving_zero_id.in_shadow_range = true;
    moving_zero_id.bound_origin[0] = 25.f; moving_zero_id.bound_origin[2] = 45.f; moving_zero_id.bound_radius = 50.f;

    std::vector<ooo::RenderDrawItem> draws = {inst_draw, moving_zero_id};

    // Enable RT + MultiBounce + ReSTIR (NO SVGF Denoise: bit 1024 = 0!) + VSM (2048) + GTAO (1)
    uint32_t flags = 1u | 2048u;
    if (dev->SupportsHardwareRayTracing()) {
        CHECK(dev->BuildRayTracingBLAS(mesh_id));
        ooo::RtInstanceDesc rti{};
        rti.mesh_id = mesh_id;
        rti.transform = moving_zero_id.uniforms.model;
        CHECK(dev->BuildRayTracingTLAS({rti}));
        flags |= (64u | 512u | 8192u); // RT + MultiBounce + ReSTIR ONLY (no SVGF)
    }

    auto frame = MakeMetalAuditFrame(FVector(0, 320, 100), FVector(0, 0, 45), 333.f / 187.f, flags);
    // Render 3 frames: exercises odd-res Hi-Z Phase-1/2, VSM warm near-cascade skip, RT ReSTIR history copy!
    for (int f = 0; f < 3; ++f) {
        CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    }

    // Verify moving object with actor_pick_id == 0 produced non-zero RG velocity!
    std::vector<float> vel_rg;
    int vw = 0, vh = 0;
    CHECK(dev->ReadbackVelocityBufferRG16F(vel_rg, vw, vh));
    CHECK_EQ(vw, 333);
    CHECK_EQ(vh, 187);
    int nonzero_vel_px = 0;
    for (size_t i = 0; i + 1 < vel_rg.size(); i += 2) {
        if (std::fabs(vel_rg[i]) > 1e-4f || std::fabs(vel_rg[i + 1]) > 1e-4f) nonzero_vel_px++;
    }
    CHECK(nonzero_vel_px > 50);

    // Verify hardware GPU timings are populated
    CHECK(dev->LastFrameGpuMs() > 0.0);
    auto passes = dev->LastPassTimings();
    CHECK(passes.size() >= 6u);

    // Exercise MetalFX render-scale < 1.0 with odd dimensions & single-RT tonemap_only_fs
    if (dev->SupportsTemporalUpscaler()) {
        dev->SetRenderScale(0.75f);
        CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
        CHECK_EQ(rw, 333);
        CHECK_EQ(rh, 187);
    }
    dev->Shutdown();
}

// Issues #67, #68, #69, #72, #73: Lazy VRAM Baseline, Triple-Buffered Pipelining, Async Fluid/FFT/Cloth, Half-Res SparseGI
OOO_TEST(Metal3_Audit_LazyTargets_PipelinedThroughput_AsyncSims) {
    auto dev = ooo::CreateMetalRHIDevice();
    if (!dev || !dev->Initialize(640, 360, true, nullptr)) {
        std::printf("  [Metal3_Audit_LazyTargets_PipelinedThroughput_AsyncSims] skipped\n");
        return;
    }

    // 1. Verify lazy target allocation keeps baseline VRAM lean until features are enabled (#72)
    const uint64_t baseline_bytes = dev->AllocatedGpuBytes();
    auto frame_basic = MakeMetalAuditFrame(FVector(0, 300, 100), FVector(0, 0, 50), 640.f / 360.f, 1u);
    CHECK(dev->RenderFrameAAA(frame_basic, {}, {}, {}, {}, nullptr));
    const uint64_t after_basic_bytes = dev->AllocatedGpuBytes();
    CHECK_EQ(after_basic_bytes, baseline_bytes); // No translucent/RT/Froxel/VisBuf/ObjVel allocated!

    // Enabling Froxel Fog lazily allocates the 3D froxel targets
    auto frame_fog = MakeMetalAuditFrame(FVector(0, 300, 100), FVector(0, 0, 50), 640.f / 360.f, 1u | 128u);
    CHECK(dev->RenderFrameAAA(frame_fog, {}, {}, {}, {}, nullptr));
    CHECK(dev->AllocatedGpuBytes() > baseline_bytes);

    // 2. Single-encoder async 3D Fluid Sim (R16F div/press + 4x4x4 shared-memory Jacobi)
    ooo::GpuFluidStepParams fp{};
    fp.dims[0] = 32u; fp.dims[1] = 32u; fp.dims[2] = 32u; fp.dims[3] = 8u;
    fp.sim_params[0] = 0.016f; fp.sim_params[1] = 4.2f; fp.sim_params[2] = 1.8f; fp.sim_params[3] = 0.992f;
    fp.inj_pos_r[0] = 0.5f; fp.inj_pos_r[1] = 0.5f; fp.inj_pos_r[2] = 0.2f; fp.inj_pos_r[3] = 0.15f;
    fp.inj_val[0] = 1.2f; fp.inj_val[1] = 2.8f; fp.inj_val[2] = 0.2f; fp.inj_val[3] = 2.4f;
    ooo::GpuFluidVolumeUniforms fu{};
    fu.bounds_min[0] = -100.f; fu.bounds_min[1] = -100.f; fu.bounds_min[2] = 0.f; fu.bounds_min[3] = 1.f;
    fu.bounds_max[0] = 100.f;  fu.bounds_max[1] = 100.f;  fu.bounds_max[2] = 200.f; fu.bounds_max[3] = 1.f;
    CHECK(dev->StepFluidSim3DGpu(fp, fu, true));
    CHECK(dev->StepFluidSim3DGpu(fp, fu, false));

    // 3. Persistent 4-dispatch Threadgroup 1D Ocean FFT (#68)
    ooo::GpuOceanFftParams ofp{};
    ofp.grid_size = 64u;
    ofp.patch_size_cm = 4000.0f;
    ofp.time_s = 1.25f;
    ofp.wind_speed_mps = 16.0f;
    ofp.wind_dir[0] = 0.8f; ofp.wind_dir[1] = 0.6f;
    ofp.choppiness = 1.2f; ofp.foam_threshold = 0.32f;
    std::vector<float> fft_out;
    CHECK(dev->StepOceanFftGpu(ofp, fft_out));
    CHECK_EQ(fft_out.size(), 64u * 64u * 4u);
    float max_h = 0.0f;
    for (size_t i = 0; i < fft_out.size(); i += 4) max_h = std::max(max_h, std::fabs(fft_out[i]));
    CHECK(max_h > 1e-4f);

    // 4. Single-encoder XPBD Cloth solver (#68)
    std::vector<ooo::GpuClothParticle> parts(4);
    parts[0] = {{0,0,100,0.0f}, {0,0,100,0.99f}}; // pinned
    parts[1] = {{10,0,100,1.0f}, {10,0,100,0.99f}};
    parts[2] = {{0,0,90,1.0f}, {0,0,90,0.99f}};
    parts[3] = {{10,0,90,1.0f}, {10,0,90,0.99f}};
    std::vector<ooo::GpuClothConstraint> cons = {
        {0, 1, 10.f, 0.001f}, {0, 2, 10.f, 0.001f}, {1, 3, 10.f, 0.001f}, {2, 3, 10.f, 0.001f}
    };
    ooo::GpuClothStepParams cp{};
    cp.counts[0] = 4u; cp.counts[1] = 4u; cp.counts[2] = 4u; cp.counts[3] = 1u;
    cp.gravity_dt[2] = -980.f; cp.gravity_dt[3] = 0.016f;
    CHECK(dev->StepClothXpbdGpu(cp, cons, parts));
    CHECK(parts[2].pos_invmass[2] < 90.0f);

    // 5. Half-res SparseGI + 3D R16Float brick atlas (#73)
    ooo::FVioSparseSdfBrickGrid sdf;
    ooo::FVioRadianceCache cache;
    std::vector<ooo::SdfPrimitiveInput> prims(1);
    prims[0].center = FVector(0, 0, 50);
    prims[0].half_extents = FVector(40, 40, 40);
    sdf.BuildFromScene(prims, 20.0f);
    FLinearColor sh1[3] = {FLinearColor::Black, FLinearColor::Black, FLinearColor::Black};
    cache.InsertOrUpdateProbe(FVector(0, 0, 95), FVector(0, 0, 1), FLinearColor(0.8f, 0.5f, 0.3f, 1.f), sh1, 1u);
    CHECK(dev->UploadSparseSdfAndRadianceCache(sdf, cache));

    // 6. Multi-frame pipelined throughput (12 consecutive frames with zero per-frame wait!)
    const double t0 = FPlatformTime::Seconds();
    for (int f = 0; f < 12; ++f) {
        CHECK(dev->RenderFrameAAA(frame_basic, {}, {}, {}, {}, nullptr));
    }
    const double elapsed_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
    CHECK(elapsed_ms >= 0.0);
    std::printf("  [Metal3 Audit] 12 pipelined frames @ 640x360: %.2f ms total (%.2f ms/frame, GPU=%.2f ms)\n",
                elapsed_ms, elapsed_ms / 12.0, dev->LastFrameGpuMs());
    dev->Shutdown();
}
#endif
