#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/texture_decode.h"
#include "ooovio/vio_texture_stream.h"
#include "ooovio/material_compiler.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInterface.h"

#include <cmath>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

OOOVIO_TEST(Bucket1_ShaderBinaryCacheReloadAndGpuTimestamps) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Bucket1_ShaderBinaryCacheReloadAndGpuTimestamps");
    const std::string cache_path = ooovio_test::TempFilePath("ooovio_test_pso_cache_" + ooovio::Uuid7::New().ToString() + ".metallib");
    std::error_code ec;
    fs::remove(cache_path, ec);

    // Cold run: creates archive on disk
    {
        auto dev = ooovio_test::CreatePlatformTestRHIDevice();
        CHECK(dev != nullptr);
        dev->SetShaderCachePath(cache_path);
        CHECK(dev->Initialize(256, 144, true, nullptr));
        CHECK(dev->FlushShaderCache());
        CHECK(fs::exists(cache_path) && fs::file_size(cache_path) > 0);
        dev->Shutdown();
    }

    // Warm run: loads existing binary archive + verifies live ReloadShaders + GPU timestamp + memory breakdown
    {
        auto dev = ooovio_test::CreatePlatformTestRHIDevice();
        CHECK(dev != nullptr);
        dev->SetShaderCachePath(cache_path);
        CHECK(dev->Initialize(256, 144, true, nullptr));
        CHECK(dev->WasLastShaderCacheHit());
        CHECK(dev->ReloadShaders());

        ooovio::GpuFrameConstants frame{};
        frame.view_proj = ooovio::MultiplyMat4(
            ooovio::MakePerspectiveMatrixZUp(75.0f, 16.0f / 9.0f, 2.0f, 50000.0f),
            ooovio::MakeViewMatrixZUp(FVector(-300.0, 0.0, 120.0), FRotator(-10.0, 0.0, 0.0)));
        frame.inv_view_proj = ooovio::InvertMat4(frame.view_proj);
        frame.prev_view_proj = frame.view_proj;
        frame.sun_dir[2] = 1.0f; frame.sun_dir[3] = 3.0f;
        frame.sun_color[0] = frame.sun_color[1] = frame.sun_color[2] = frame.sun_color[3] = 1.0f;
        frame.sky_color[0] = 0.6f; frame.sky_color[1] = 0.8f; frame.sky_color[2] = 1.0f;
        frame.scene_tint[0] = frame.scene_tint[1] = frame.scene_tint[2] = frame.scene_tint[3] = 1.0f;

        CHECK(dev->RenderFrameAAA(frame, {}, {}, {}, {}, nullptr));
        CHECK(dev->LastFrameGpuMs() > 0.0);
        auto breakdown = dev->GetGpuMemoryBreakdown();
        CHECK(!breakdown.empty());
        dev->Shutdown();
    }
    fs::remove(cache_path, ec);
}

OOOVIO_TEST(Bucket1_GpuBlockCompressionEncodersAndStreamingPool) {
    const int w = 64, h = 64;
    std::vector<uint8_t> rgba(static_cast<size_t>(w * h * 4));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = static_cast<size_t>(y * w + x) * 4u;
            rgba[idx + 0] = static_cast<uint8_t>((x * 4) & 255);
            rgba[idx + 1] = static_cast<uint8_t>((y * 4) & 255);
            rgba[idx + 2] = static_cast<uint8_t>(((x + y) * 2) & 255);
            rgba[idx + 3] = static_cast<uint8_t>(128 + (x & 127));
        }
    }

    auto verifyCodec = [&](ooovio::ECompressedTexFormat fmt, double min_psnr_db) {
        std::vector<ooovio::CompressedMipLevel> mips;
        CHECK(ooovio::BuildCompressedMipChain(fmt, w, h, rgba.data(), mips));
        CHECK(mips.size() >= 4u);
        std::vector<uint8_t> decoded;
        CHECK(ooovio::DecodeCompressedTextureToRGBA8(fmt, w, h, mips[0].data.data(), mips[0].data.size(), decoded));
        CHECK_EQ(decoded.size(), rgba.size());
        double mse = 0.0;
        for (size_t i = 0; i < rgba.size(); i += 4) {
            for (int c = 0; c < 3; ++c) {
                double d = static_cast<double>(rgba[i + c]) - static_cast<double>(decoded[i + c]);
                mse += d * d;
            }
        }
        mse /= static_cast<double>(w * h * 3);
        double psnr = (mse <= 1e-9) ? 99.0 : 10.0 * std::log10((255.0 * 255.0) / mse);
        CHECK(psnr >= min_psnr_db);
        return mips;
    };

    auto bc1_mips = verifyCodec(ooovio::ECompressedTexFormat::BC1_DXT1, 24.0);
    auto bc3_mips = verifyCodec(ooovio::ECompressedTexFormat::BC3_DXT5, 24.0);
    auto bc7_mips = verifyCodec(ooovio::ECompressedTexFormat::BC7, 24.0);

    // Verify compressed GPU upload + VRAM reduction vs RGBA8 + FVioTextureStreamingPool LRU eviction
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Bucket1_CompressedTexturesAndStreamingPool");
    auto dev = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(dev && dev->Initialize(128, 128, true, nullptr));
    const uint64_t base_bytes = dev->AllocatedGpuBytes();
    const ooovio::Uuid7 tex_bc1 = ooovio::Uuid7::New();
    const ooovio::Uuid7 tex_bc3 = ooovio::Uuid7::New();
    CHECK(dev->UploadTextureCompressed(tex_bc1, ooovio::ECompressedTexFormat::BC1_DXT1, w, h, bc1_mips));
    const uint64_t bc1_delta = dev->AllocatedGpuBytes() - base_bytes;
    // Uncompressed 64x64 RGBA8 is 16,384 bytes; BC1 mip chain is ~2,736 bytes (< 4x smaller!)
    CHECK(bc1_delta > 0 && bc1_delta < 6000u);
    CHECK(dev->UploadTextureCompressed(tex_bc3, ooovio::ECompressedTexFormat::BC3_DXT5, w, h, bc3_mips));
    (void)bc7_mips;

    ooovio::FVioTextureStreamingPool pool(1); // 1 MB budget
    const ooovio::Uuid7 old_id = ooovio::Uuid7::New();
    const ooovio::Uuid7 new_id = ooovio::Uuid7::New();
    pool.RegisterTexture(old_id, 700 * 1024, 512, 512, 8, 1, true);
    pool.RegisterTexture(new_id, 700 * 1024, 512, 512, 8, 10, true);
    std::vector<ooovio::Uuid7> evicted;
    uint32_t ev_cnt = pool.EnforceBudget(dev.get(), 10, &evicted);
    CHECK_EQ(ev_cnt, 1u);
    CHECK_EQ(evicted.size(), 1u);
    CHECK(evicted[0] == old_id);
    CHECK(ooovio::FVioTextureStreamingPool::ComputeDesiredMipLevel(50.0f, 100.0f, 8) == 0);
    CHECK(ooovio::FVioTextureStreamingPool::ComputeDesiredMipLevel(5000.0f, 100.0f, 8) > 0);
    dev->ReleaseTexture(tex_bc1);
    dev->ReleaseTexture(tex_bc3);
    dev->Shutdown();
}

OOOVIO_TEST(Bucket1_ClusteredLightsIndirectCullAndPrewarm) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Bucket1_ClusteredLightsIndirectCullAndPrewarm");
    ooovio::Renderer renderer;
    CHECK(renderer.Initialize(256, 144, true, nullptr));

    UWorld* world = NewObject<UWorld>(nullptr, FName(TEXT("ClusterWorld")));
    auto* pc = world->SpawnActor<APlayerController>();
    auto* cam = world->SpawnActor<ACameraActor>(FVector(-600.0, 0.0, 180.0), FRotator(-12.0, 0.0, 0.0));
    pc->SetViewTarget(cam);
    world->FirstPlayerController = pc;

    // Spawn floor + 48 dynamic point lights (exceeds legacy 16-light limit -> activates 3D Clustered Forward+!)
    auto* floor_act = world->SpawnActor<AActor>(FVector(0.0, 0.0, 0.0), FRotator::ZeroRotator);
    auto* floor_smc = NewObject<UStaticMeshComponent>(floor_act);
    floor_smc->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube")));
    floor_smc->SetWorldScale3D(FVector(20.0, 20.0, 0.5));
    floor_act->RootComponent = floor_smc;
    floor_smc->RegisterComponent();

    // Attach procedural material to test PrewarmWorldMaterials
    auto* mat = NewObject<UMaterial>(floor_act, FName(TEXT("M_PrewarmTest")));
    mat->UseVertexColorOverride = 0;
    mat->ExpressionGraph = std::make_shared<ooovio::UMaterialGraph>();
    ooovio::FMaterialExprNode n_t_node;
    n_t_node.kind = ooovio::EMaterialExprKind::Time;
    auto n_t = mat->ExpressionGraph->AddNode(n_t_node);
    ooovio::FMaterialExprNode n_s_node;
    n_s_node.kind = ooovio::EMaterialExprKind::Sin;
    n_s_node.input_a = n_t;
    auto n_s = mat->ExpressionGraph->AddNode(n_s_node);
    mat->ExpressionGraph->BaseColor = n_s;
    floor_smc->SetMaterial(0, mat);

    uint32_t warmed = renderer.PrewarmWorldMaterials(world);
    CHECK_EQ(warmed, 1u);
    CHECK(mat->CustomShaderId.IsValid());

    for (int i = 0; i < 48; ++i) {
        auto* la = world->SpawnActor<AActor>(FVector(-300.0 + (i % 8) * 90.0, -250.0 + (i / 8) * 90.0, 80.0), FRotator::ZeroRotator);
        auto* pl = NewObject<UPointLightComponent>(la);
        pl->SetWorldLocation(la->GetActorLocation());
        pl->Intensity = 6000.0f;
        pl->AttenuationRadius = 260.0f;
        pl->LightColor = FLinearColor((i % 3 == 0) ? 1.f : 0.2f, (i % 3 == 1) ? 1.f : 0.2f, (i % 3 == 2) ? 1.f : 0.2f, 1.f);
        la->RootComponent = pl;
        pl->RegisterComponent();
    }

    ooovio::FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(fm.gpu_ms > 0.0);
    bool found_cluster_pass = false;
    for (const auto& pt : renderer.Device()->LastPassTimings()) {
        if (pt.name == "ClusteredLightCull") found_cluster_pass = true;
    }
    CHECK(found_cluster_pass);

    // Verify GPU-driven indirect frustum culling on Metal 3 ICB
    CHECK(renderer.Device()->SupportsIndirectDraw());
    ooovio::GpuFrameConstants frame{};
    frame.view_proj = ooovio::MultiplyMat4(
        ooovio::MakePerspectiveMatrixZUp(75.0f, 16.0f / 9.0f, 2.0f, 50000.0f),
        ooovio::MakeViewMatrixZUp(FVector(-600.0, 0.0, 180.0), FRotator(0.0, 0.0, 0.0)));
    std::vector<ooovio::GpuIndirectDrawRecord> recs;
    for (int i = 0; i < 10; ++i) {
        ooovio::GpuIndirectDrawRecord r{};
        // 6 in front of camera (+X), 4 behind camera (-X)
        double x = (i < 6) ? (200.0 + i * 100.0) : (-1500.0 - i * 100.0);
        r.model = ooovio::MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(x, 0.0, 180.0), FVector::OneVector));
        r.bound_center_radius[3] = 50.0f;
        r.index_count = 36;
        recs.push_back(r);
    }
    uint32_t vis_cnt = 0;
    CHECK(renderer.Device()->ExecuteIndirectCullAndCount(frame, recs, vis_cnt));
    CHECK_EQ(vis_cnt, 6u);
    renderer.Shutdown();
}
