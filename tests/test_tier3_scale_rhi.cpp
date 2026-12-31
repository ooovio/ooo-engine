#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/pak_vfs.h"
#include "ooo/renderer.h"
#include "ooo/rhi_cuda.h"
#include "ooo/rhi_dx12.h"
#include "ooo/rhi_metal.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_sdf_gi.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"

#include <cmath>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

OOO_TEST(Tier3_DynamicGpuSdfGiProbeTracing) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Tier3_DynamicGpuSdfGiProbeTracing");
    auto dev = ooo_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr && dev->Initialize(256, 144, true, nullptr));

    // Build a real 3D Global SDF containing a solid wall box
    ooo::CollisionWorld cworld;
    auto box_mesh = std::make_shared<ooo::BVHMesh>();
    auto* cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube"));
    CHECK(cube != nullptr);
    cube->RebuildCollisionBVH();
    cworld.AddOrUpdateBody(ooo::Uuid7::New(), cube->CollisionBVH,
                           FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, 0.0), FVector(6.0, 6.0, 0.5)),
                           true, 0xFFFFFFFFu, nullptr, nullptr);

    ooo::FVioGlobalSDF sdf;
    sdf.BuildFromCollisionWorld(cworld, FVector(-400.0, -400.0, -200.0), FVector(400.0, 400.0, 400.0), 16, 16, 8);
    CHECK(sdf.IsBuilt());
    CHECK(dev->UploadGlobalSDF(sdf));

    ooo::GpuFrameConstants frame{};
    frame.sun_dir[0] = 0.3f; frame.sun_dir[1] = 0.2f; frame.sun_dir[2] = 0.93f; frame.sun_dir[3] = 3.5f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.95f; frame.sun_color[2] = 0.85f; frame.sun_color[3] = 1.4f;
    frame.sky_color[0] = 0.65f; frame.sky_color[1] = 0.80f; frame.sky_color[2] = 1.0f; frame.sky_color[3] = 0.0f;
    frame.post_params[3] = 0.0f;

    std::vector<ooo::FVioSHIrradiance> probes_base;
    CHECK(dev->UpdateDynamicGIProbes(frame, FVector(-300.0, -300.0, 20.0), FVector(300.0, 300.0, 260.0), 4, 4, 2, &probes_base));
    CHECK_EQ(probes_base.size(), 32u);
    CHECK(probes_base[0].sh[0][0] > 0.01f);

    // Add a strong dynamic red point light near the floor -> probe DC red channel must increase!
    frame.post_params[3] = 1.0f;
    frame.point_lights[0].pos_radius[0] = 0.0f;
    frame.point_lights[0].pos_radius[1] = 0.0f;
    frame.point_lights[0].pos_radius[2] = 100.0f;
    frame.point_lights[0].pos_radius[3] = 600.0f;
    frame.point_lights[0].color_inten[0] = 1.0f;
    frame.point_lights[0].color_inten[1] = 0.05f;
    frame.point_lights[0].color_inten[2] = 0.05f;
    frame.point_lights[0].color_inten[3] = 40000.0f;

    std::vector<ooo::FVioSHIrradiance> probes_lit;
    CHECK(dev->UpdateDynamicGIProbes(frame, FVector(-300.0, -300.0, 20.0), FVector(300.0, 300.0, 260.0), 4, 4, 2, &probes_lit));
    CHECK_EQ(probes_lit.size(), 32u);

    double sum_r_base = 0.0, sum_r_lit = 0.0;
    for (size_t i = 0; i < probes_base.size(); ++i) {
        sum_r_base += probes_base[i].sh[0][0];
        sum_r_lit  += probes_lit[i].sh[0][0];
    }
    CHECK(sum_r_lit > sum_r_base + 0.02);

    dev->Shutdown();
}

OOO_TEST(Tier3_Metal3HardwareMeshShadersAndHiZPyramid) {
    OOO_SKIP_IF_NO_PLATFORM_GPU("Tier3_Metal3HardwareMeshShadersAndHiZPyramid");
    ooo::Renderer renderer;
    CHECK(renderer.Initialize(256, 144, true, nullptr));

    // On Apple Silicon macOS 13+, Metal 3 hardware mesh shaders ([[object]] + [[mesh]]) must be live
    CHECK(renderer.Device()->SupportsMeshShaders());

    auto* world = NewObject<UWorld>(nullptr, FName(TEXT("Tier3MeshletWorld")));
    auto* pc = world->SpawnActor<APlayerController>();
    world->FirstPlayerController = pc;
    auto* cam = world->SpawnActor<ACameraActor>();
    cam->SetActorLocationAndRotation(FVector(-320.0, 0.0, 80.0), FRotator(-10.0, 0.0, 0.0));
    pc->SetViewTarget(cam);

    auto* sphere = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere"));
    CHECK(sphere != nullptr);
    CHECK(sphere->BuildMeshletHierarchy(3));
    CHECK(sphere->MeshletData != nullptr);
    CHECK(!sphere->MeshletData->meshlets.empty());

    auto* actor = world->SpawnActor<AActor>();
    auto* smc = NewObject<UStaticMeshComponent>(actor, FName(TEXT("MeshletSphere")));
    smc->SetStaticMesh(sphere);
    smc->SetWorldTransform(FTransform(FRotator::ZeroRotator, FVector(0.0, 0.0, 40.0), FVector(1.5, 1.5, 1.5)));
    actor->SetRootComponent(smc);
    smc->RegisterComponent();

    IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet"))->Set(1);

    ooo::FrameMetrics fm{};
    // Render 2 frames so Frame 1 populates Hi-Z pyramid and Frame 2 runs with active Hi-Z occlusion culling
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(renderer.Device()->HasMeshletMesh(sphere->ObjectId));

    bool saw_hiz = false;
    for (const auto& pt : renderer.Device()->LastPassTimings()) {
        if (pt.name == "HiZPyramid") saw_hiz = true;
    }
    CHECK(saw_hiz);

    std::vector<uint8_t> rgba;
    int w = 0, h = 0;
    CHECK(renderer.Device()->ReadbackColorRGBA8(rgba, w, h));
    // Verify center pixel of sphere differs from sky corner (hardware mesh shader drew geometry!)
    size_t c_idx = (static_cast<size_t>(h / 2) * static_cast<size_t>(w) + static_cast<size_t>(w / 2)) * 4u;
    size_t s_idx = (4u * static_cast<size_t>(w) + 4u) * 4u;
    int diff = std::abs(static_cast<int>(rgba[c_idx + 0]) - static_cast<int>(rgba[s_idx + 0])) +
               std::abs(static_cast<int>(rgba[c_idx + 1]) - static_cast<int>(rgba[s_idx + 1])) +
               std::abs(static_cast<int>(rgba[c_idx + 2]) - static_cast<int>(rgba[s_idx + 2]));
    CHECK(diff > 15);

    renderer.Shutdown();
}

OOO_TEST(Tier3_FullIoStoreMultiBlockRoundTrip) {
    const std::string base = ooo_test::TempFilePath("ooo_test_iostore_" + ooo::Uuid7::New().ToString());
    const std::string utoc_zlib = base + "_zlib.utoc";
    const std::string ucas_zlib = base + "_zlib.ucas";
    const std::string utoc_vlz  = base + "_vlz.utoc";
    const std::string ucas_vlz  = base + "_vlz.ucas";

    // Create a multi-block payload (> 160 KB so it spans >= 3 compressed blocks at 64 KB)
    std::vector<uint8_t> big_payload(180000);
    for (size_t i = 0; i < big_payload.size(); ++i) {
        big_payload[i] = static_cast<uint8_t>((i * 13u + (i / 64u)) & 0xFFu);
    }
    std::vector<uint8_t> small_payload = {'O','O','O','V','I','O','_','I','O','S','T','O','R','E','_','O','K'};

    std::vector<std::pair<std::string, std::vector<uint8_t>>> files = {
        {"Content/Game/Textures/T_BigTest.uasset", big_payload},
        {"Content/Game/Config/Manifest.txt", small_payload}
    };

    std::vector<ooo::IoStoreChunkId> cids_z;
    std::string err;
    CHECK(ooo::PakVFS::WriteIoStoreArchive(utoc_zlib, files, 1u, 65536u, &cids_z, &err));
    CHECK_EQ(cids_z.size(), 2u);

    ooo::PakVFS::Get().UnmountAll();
    CHECK(ooo::PakVFS::Get().MountIoStore(utoc_zlib, "", &err));
    CHECK(ooo::PakVFS::Get().MountedIoStoreChunkCount() >= 2u);
    CHECK(ooo::PakVFS::Get().FileExists("Content/Game/Textures/T_BigTest.uasset"));
    CHECK(ooo::PakVFS::Get().FileExists("Content/Game/Config/Manifest.txt"));

    std::vector<uint8_t> read_big, read_small, read_chunk;
    CHECK(ooo::PakVFS::Get().ReadFile("Content/Game/Textures/T_BigTest.uasset", read_big));
    CHECK(read_big == big_payload);
    CHECK(ooo::PakVFS::Get().ReadFile("Content/Game/Config/Manifest.txt", read_small));
    CHECK(read_small == small_payload);
    CHECK(ooo::PakVFS::Get().ReadChunkById(cids_z[0].bytes, read_chunk));
    CHECK(read_chunk == big_payload);

    // Also verify VioLZ compressed IoStore archive
    std::vector<ooo::IoStoreChunkId> cids_v;
    CHECK(ooo::PakVFS::WriteIoStoreArchive(utoc_vlz, files, 2u, 65536u, &cids_v, &err));
    ooo::PakVFS::Get().UnmountAll();
    CHECK(ooo::PakVFS::Get().MountIoStore(utoc_vlz, "", &err));
    std::vector<uint8_t> read_vlz;
    CHECK(ooo::PakVFS::Get().ReadChunkById(cids_v[0].bytes, read_vlz));
    CHECK(read_vlz == big_payload);

    ooo::PakVFS::Get().UnmountAll();
    std::error_code ec;
    fs::remove(utoc_zlib, ec); fs::remove(ucas_zlib, ec);
    fs::remove(utoc_vlz, ec);  fs::remove(ucas_vlz, ec);
}

OOO_TEST(Tier3_DirectX12AndCudaParityValidation) {
    // 1. DirectX 12 HLSL AAA shader parity check
    std::string dx12_rep;
    CHECK(ooo::ValidateDX12ShaderParity(&dx12_rep));

    // 2. CUDA CPU-reference auto-exposure histogram parity check
    std::vector<float> dark_hdr(64 * 64 * 4, 0.06f);
    std::vector<float> bright_hdr(64 * 64 * 4, 1.80f);
    float dark_luma = 0.0f, bright_luma = 0.0f;
    float exp_dark = ooo::CpuReferenceAutoExposureHistogram(dark_hdr.data(), 64, 64, 1.0f, true, &dark_luma);
    float exp_bright = ooo::CpuReferenceAutoExposureHistogram(bright_hdr.data(), 64, 64, 1.0f, true, &bright_luma);
    CHECK(exp_dark > 1.5f);
    CHECK(exp_bright < 0.85f);
    CHECK(bright_luma > dark_luma * 10.0f);

    // 3. CUDA CPU-reference Hi-Z occlusion culling check
    auto* sphere = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere"));
    CHECK(sphere != nullptr);
    CHECK(sphere->BuildMeshletHierarchy(2));
    ooo::GpuMat4 model = ooo::MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(500.0, 0.0, 0.0), FVector::OneVector));
    ooo::GpuMat4 view = ooo::MakeViewMatrixZUp(FVector(0.0, 0.0, 0.0), FRotator::ZeroRotator);
    ooo::GpuMat4 proj = ooo::MakePerspectiveMatrixZUp(75.0f, 16.0f / 9.0f, 10.0f, 10000.0f);
    ooo::GpuMat4 vp = ooo::MultiplyMat4(proj, view);
    float frustum[6][4] = {
        {0, 0, 0, 1e6f}, {0, 0, 0, 1e6f}, {0, 0, 0, 1e6f},
        {0, 0, 0, 1e6f}, {0, 0, 0, 1e6f}, {0, 0, 0, 1e6f}
    };
    float cam_p[3] = {0.0f, 0.0f, 0.0f};
    std::vector<float> open_hiz(64 * 64, 1.0f);
    std::vector<float> wall_hiz(64 * 64, 0.05f); // close occluder wall
    std::vector<uint32_t> vis_open, vis_wall;
    uint32_t culled_open = 0, culled_wall = 0;
    ooo::CpuReferenceHiZCull(*sphere->MeshletData, model, vp, frustum, cam_p,
                                open_hiz.data(), 64, 64, 1.5f, 1.0f, 720.0f, vis_open, &culled_open);
    ooo::CpuReferenceHiZCull(*sphere->MeshletData, model, vp, frustum, cam_p,
                                wall_hiz.data(), 64, 64, 1.5f, 1.0f, 720.0f, vis_wall, &culled_wall);
    CHECK(!vis_open.empty());
    CHECK_EQ(culled_open, 0u);
    CHECK(culled_wall > 0u);
    CHECK(vis_wall.size() < vis_open.size());

    // 4. CUDA CPU-reference 3D SDF GI probe tracing check
    ooo::FVioGlobalSDF sdf;
    ooo::GpuFrameConstants frame{};
    frame.sun_dir[2] = 1.0f; frame.sun_dir[3] = 3.0f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 1.0f; frame.sun_color[2] = 1.0f; frame.sun_color[3] = 1.2f;
    frame.sky_color[0] = 0.6f; frame.sky_color[1] = 0.8f; frame.sky_color[2] = 1.0f;
    std::vector<ooo::FVioSHIrradiance> sh_out;
    ooo::CpuReferenceTraceSdfGIProbes(sdf, frame, FVector(-100.0), FVector(100.0), 2, 2, 2, sh_out);
    CHECK_EQ(sh_out.size(), 8u);
    CHECK(sh_out[0].sh[0][2] > 0.05f);
}
