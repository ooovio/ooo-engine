#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooovio/ddc.h"
#include "ooovio/texture_decode.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/renderer.h"
#include "ooovio/bvh.h"
#include "ooovio/material_compiler.h"
#include "ooovio/uuid7.h"
#include "ue/Engine/World.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/ProceduralMeshComponent.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

OOOVIO_TEST(DDC_Blake3PutGetTamperRejectAndLruEviction) {
    using namespace ooovio;

    auto& ddc = DerivedDataCache::Get();
    const std::string prev_dir = ddc.GetCacheDir();
    const bool prev_en = ddc.IsEnabled();

    fs::path tmp_ddc = fs::temp_directory_path() / ("ooovio_ddc_test_" + Uuid7::New().ToString());
    ddc.SetCacheDir(tmp_ddc.string());
    ddc.SetEnabled(true);
    ddc.ResetStats();

    // 1. Put + Get roundtrip
    std::vector<uint8_t> payload(4096);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    std::string k1 = DerivedDataCache::ComputeKey("unit_test_v1", payload.data(), payload.size(), 42u, 99u);
    CHECK_EQ(k1.size(), static_cast<size_t>(64));
    CHECK(!ddc.Contains(k1));
    CHECK(ddc.Put(k1, payload.data(), payload.size()));
    CHECK(ddc.Contains(k1));

    std::vector<uint8_t> got;
    CHECK(ddc.Get(k1, got));
    CHECK_EQ(got.size(), payload.size());
    CHECK(std::memcmp(got.data(), payload.data(), payload.size()) == 0);
    CHECK(ddc.GetStats().hits >= 1u);

    // 2. Tamper detection: corrupt 1 byte in stored file -> Get must reject & clean it up
    fs::path entry_file = tmp_ddc / k1.substr(0, 2) / (k1 + ".vddc");
    CHECK(fs::is_regular_file(entry_file));
    {
        std::fstream fs_io(entry_file, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(fs_io.good());
        fs_io.seekp(64);
        char flipped = static_cast<char>(payload[16] ^ 0x5Au);
        fs_io.write(&flipped, 1);
    }
    std::vector<uint8_t> tampered;
    CHECK(!ddc.Get(k1, tampered));
    CHECK(tampered.empty());

    // 3. LRU Eviction: store 3 entries (~4 KB each) and cap to 5 KB -> oldest entries evicted
    std::vector<uint8_t> a(4096, 0x11), b(4096, 0x22), c(4096, 0x33);
    std::string ka = DerivedDataCache::ComputeKey("lru", a.data(), a.size(), 1);
    std::string kb = DerivedDataCache::ComputeKey("lru", b.data(), b.size(), 2);
    std::string kc = DerivedDataCache::ComputeKey("lru", c.data(), c.size(), 3);
    CHECK(ddc.Put(ka, a.data(), a.size()));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK(ddc.Put(kb, b.data(), b.size()));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK(ddc.Put(kc, c.data(), c.size()));

    uint64_t evicted = ddc.EnforceMaxSizeBytes(5000u);
    CHECK(evicted >= 2u);
    CHECK(!ddc.Contains(ka));
    CHECK(ddc.Contains(kc));

    // 4. Compressed BC1 mip chain DDC serialization roundtrip
    const int W = 256, H = 256;
    std::vector<uint8_t> rgba(static_cast<size_t>(W * H * 4), 255u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t idx = static_cast<size_t>(y * W + x) * 4u;
            rgba[idx + 0] = static_cast<uint8_t>(x);
            rgba[idx + 1] = static_cast<uint8_t>(y);
            rgba[idx + 2] = static_cast<uint8_t>((x ^ y) & 0xFF);
            rgba[idx + 3] = 255u;
        }
    }
    std::vector<CompressedMipLevel> mips;
    CHECK(BuildCompressedMipChain(ECompressedTexFormat::BC1_DXT1, W, H, rgba.data(), mips));
    CHECK(mips.size() >= 8u);
    std::string tk = DerivedDataCache::ComputeKey("tex_bc_v1", rgba.data(), rgba.size(),
                                                  (static_cast<uint64_t>(static_cast<uint32_t>(ECompressedTexFormat::BC1_DXT1)) << 32) | 256u, 256u);
    CHECK(ddc.Put(tk, mips[0].data.data(), mips[0].data.size()));
    std::vector<uint8_t> cached_mip0;
    CHECK(ddc.Get(tk, cached_mip0));
    CHECK_EQ(cached_mip0.size(), mips[0].data.size());

    // Restore original DDC settings and clean temp dir
    ddc.SetCacheDir(prev_dir);
    ddc.SetEnabled(prev_en);
    std::error_code ec;
    fs::remove_all(tmp_ddc, ec);
}

#if defined(__APPLE__)
OOOVIO_TEST(DDC_MetalBinaryArchiveAutoPersistenceRoundTrip) {
    using namespace ooovio;
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("DDC_MetalBinaryArchiveAutoPersistenceRoundTrip");
    fs::path cache_file = fs::temp_directory_path() / ("ooovio_ba_" + Uuid7::New().ToString() + ".metallib");
    std::error_code ec;
    fs::remove(cache_file, ec);

    {
        auto dev = ooovio_test::CreatePlatformTestRHIDevice();
        CHECK(dev != nullptr);
        dev->SetShaderCachePath(cache_file.string());
        CHECK(dev->Initialize(64, 64, true, nullptr));
        // Shutdown automatically calls FlushShaderCache() -> writes binary archive on disk
        dev->Shutdown();
    }
    CHECK(fs::is_regular_file(cache_file, ec));

    {
        auto dev2 = ooovio_test::CreatePlatformTestRHIDevice();
        dev2->SetShaderCachePath(cache_file.string());
        CHECK(dev2->Initialize(64, 64, true, nullptr));
        CHECK(dev2->WasLastShaderCacheHit());
        dev2->Shutdown();
    }
    fs::remove(cache_file, ec);
}

OOOVIO_TEST(DDC_AsyncColdShaderPrewarmAndHotSwap) {
    using namespace ooovio;
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("DDC_AsyncColdShaderPrewarmAndHotSwap");
    auto& ddc = DerivedDataCache::Get();
    const std::string prev_dir = ddc.GetCacheDir();
    const bool prev_en = ddc.IsEnabled();

    fs::path tmp_ddc = fs::temp_directory_path() / ("ooovio_async_ddc_" + Uuid7::New().ToString());
    ddc.SetCacheDir(tmp_ddc.string());
    ddc.SetEnabled(true);
    ddc.ResetStats();

    auto world = std::make_unique<UWorld>();
    AActor* actor = world->SpawnActor<AActor>(FVector(400, 0, 200), FRotator::ZeroRotator);
    auto* pmc = NewObject<UProceduralMeshComponent>(actor);
    actor->SetRootComponent(pmc);
    pmc->SetWorldLocation(FVector(400, 0, 200));
    pmc->RegisterComponent();
    TArray<FVector> verts = {FVector(0, -100, -100), FVector(0, 100, -100), FVector(0, 0, 100)};
    TArray<int32> tris = {0, 1, 2};
    TArray<FVector> norms = {FVector(-1, 0, 0), FVector(-1, 0, 0), FVector(-1, 0, 0)};
    TArray<FVector2D> uvs = {FVector2D(0, 0), FVector2D(1, 0), FVector2D(0.5, 1)};
    TArray<FColor> cols = {FColor::White, FColor::White, FColor::White};
    pmc->CreateMeshSection(0, verts, tris, norms, uvs, cols, {}, false);

    auto* mat = NewObject<UMaterial>();
    mat->UseVertexColorOverride = 0;
    auto graph = std::make_shared<UMaterialGraph>();
    FMaterialExprNode n_time;
    n_time.kind = EMaterialExprKind::Time;
    Uuid7 id_time = graph->AddNode(n_time);

    FMaterialExprNode n_sin;
    n_sin.kind = EMaterialExprKind::Sin;
    n_sin.input_a = id_time;
    Uuid7 id_sin = graph->AddNode(n_sin);

    FMaterialExprNode n_tint;
    n_tint.kind = EMaterialExprKind::VectorParam;
    n_tint.param_name = "TintColor";
    n_tint.vec3_value[0] = 0.2f;
    n_tint.vec3_value[1] = 0.7f;
    n_tint.vec3_value[2] = 0.9f;
    Uuid7 id_tint = graph->AddNode(n_tint);

    FMaterialExprNode n_mul;
    n_mul.kind = EMaterialExprKind::Multiply;
    n_mul.input_a = id_tint;
    n_mul.input_b = id_sin;
    graph->BaseColor = graph->AddNode(n_mul);
    mat->ExpressionGraph = graph;
    pmc->SetMaterial(0, mat);

    Renderer renderer;
    CHECK(renderer.Initialize(128, 128, true));

    FrameMetrics fm1{};
    CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm1));
    // Cold shader was queued asynchronously without blocking Frame 1
    renderer.WaitForAsyncShaders();
    CHECK_EQ(renderer.PendingAsyncShaderCount(), static_cast<size_t>(0));

    // Render Frame 2 so hot-swapped custom PSO is actively bound
    FrameMetrics fm2{};
    CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm2));
    CHECK(mat->CustomShaderId.IsValid());

    renderer.Shutdown();
    ddc.SetCacheDir(prev_dir);
    ddc.SetEnabled(prev_en);
    std::error_code ec;
    fs::remove_all(tmp_ddc, ec);
}

OOOVIO_TEST(DDC_CpuStagingMemoryTrim) {
    using namespace ooovio;
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("DDC_CpuStagingMemoryTrim");
    auto world = std::make_unique<UWorld>();
    AActor* actor = world->SpawnActor<AActor>(FVector(400, 0, 200), FRotator::ZeroRotator);
    auto* pmc = NewObject<UProceduralMeshComponent>(actor);
    actor->SetRootComponent(pmc);
    pmc->SetWorldLocation(FVector(400, 0, 200));
    pmc->RegisterComponent();

    TArray<FVector> verts = {FVector(0, -100, -100), FVector(0, 100, -100), FVector(0, 0, 100)};
    TArray<int32> tris = {0, 1, 2};
    TArray<FVector> norms = {FVector(-1, 0, 0), FVector(-1, 0, 0), FVector(-1, 0, 0)};
    TArray<FVector2D> uvs = {FVector2D(0, 0), FVector2D(1, 0), FVector2D(0.5, 1)};
    TArray<FColor> cols = {FColor::White, FColor::White, FColor::White};
    pmc->CreateMeshSection(0, verts, tris, norms, uvs, cols, {}, false);

    auto* tex = NewObject<UTexture2D>();
    tex->SizeX = 64;
    tex->SizeY = 64;
    tex->RGBA8Pixels.assign(64u * 64u * 4u, 200u);
    auto* mat = NewObject<UMaterial>();
    mat->BaseColorTexture = tex;
    pmc->SetMaterial(0, mat);

    Renderer renderer;
    CHECK(renderer.Initialize(128, 128, true));

    FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
    CHECK(tex->GpuTextureId.IsValid());
    CHECK(tex->RGBA8Pixels.empty());
    const auto* sec = pmc->GetProcMeshSection(0);
    CHECK(sec != nullptr);
    CHECK(sec->ProcVertexBuffer.IsEmpty());
    CHECK_EQ(sec->CachedVertexCount, static_cast<uint32>(3));

    // Re-populate staging pixels on an already-uploaded texture and verify TrimCpuStagingMemory frees them
    tex->RGBA8Pixels.assign(64u * 64u * 4u, 128u);
    uint64_t freed = renderer.TrimCpuStagingMemory(world.get());
    CHECK(freed >= 64u * 64u * 4u);
    CHECK(tex->RGBA8Pixels.empty());

    renderer.Shutdown();
}

OOOVIO_TEST(DDC_BvhAndMeshAndLazyTextureCacheRoundTrip) {
    using namespace ooovio;
    auto& ddc = DerivedDataCache::Get();
    const std::string prev_dir = ddc.GetCacheDir();
    const bool prev_en = ddc.IsEnabled();

    fs::path tmp_ddc = fs::temp_directory_path() / ("ooovio_bvh_tex_ddc_" + Uuid7::New().ToString());
    ddc.SetCacheDir(tmp_ddc.string());
    ddc.SetEnabled(true);
    ddc.ResetStats();

    // 1. BVH DDC cache round-trip (>= 4096 triangles)
    auto makeGridTris = []() {
        std::vector<BVHTriangle> tris;
        constexpr int N = 48; // 48*48*2 = 4608 triangles
        tris.reserve(N * N * 2);
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                float x0 = static_cast<float>(x) * 10.f, y0 = static_cast<float>(y) * 10.f;
                float x1 = x0 + 10.f, y1 = y0 + 10.f;
                BVHTriangle t0{{x0, y0, 0.f}, {x1, y0, 0.f}, {x1, y1, 0.f}, 0u};
                BVHTriangle t1{{x0, y0, 0.f}, {x1, y1, 0.f}, {x0, y1, 0.f}, 0u};
                tris.push_back(t0);
                tris.push_back(t1);
            }
        }
        return tris;
    };

    BVHMesh bvh1;
    bvh1.Build(makeGridTris());
    CHECK(!bvh1.IsEmpty());
    const uint64_t hits_before = ddc.GetStats().hits;

    BVHMesh bvh2;
    bvh2.Build(makeGridTris());
    CHECK_EQ(bvh2.Nodes().size(), bvh1.Nodes().size());
    CHECK_EQ(bvh2.TriIndices().size(), bvh1.TriIndices().size());
    CHECK(ddc.GetStats().hits > hits_before);

    double t1 = 0.0, t2 = 0.0;
    FVector n1, n2;
    uint32_t s1 = 0, s2 = 0, ti1 = 0, ti2 = 0;
    CHECK(bvh1.RaycastLocal(FVector(125.0, 125.0, 100.0), FVector(0.0, 0.0, -1.0), 500.0, t1, n1, s1, ti1));
    CHECK(bvh2.RaycastLocal(FVector(125.0, 125.0, 100.0), FVector(0.0, 0.0, -1.0), 500.0, t2, n2, s2, ti2));
    CHECK_NEAR(t1, t2, 1e-4);

    // 2. Lazy DDC compressed texture upload with empty RGBA8Pixels (0 MB CPU staging!)
    const int W = 64, H = 64;
    std::vector<uint8_t> rgba(static_cast<size_t>(W * H * 4), 220u);
    std::vector<CompressedMipLevel> mips;
    CHECK(BuildCompressedMipChain(ECompressedTexFormat::BC1_DXT1, W, H, rgba.data(), mips));
    size_t total_sz = 20u;
    for (const auto& ml : mips) total_sz += 12u + ml.data.size();
    std::vector<uint8_t> blob(total_sz);
    uint32_t hdr[5] = {0x54424331u, static_cast<uint32_t>(W), static_cast<uint32_t>(H),
                       static_cast<uint32_t>(ECompressedTexFormat::BC1_DXT1), static_cast<uint32_t>(mips.size())};
    std::memcpy(blob.data(), hdr, sizeof(hdr));
    size_t off = 20u;
    for (const auto& ml : mips) {
        uint32_t mhdr[3] = {static_cast<uint32_t>(ml.width), static_cast<uint32_t>(ml.height), static_cast<uint32_t>(ml.data.size())};
        std::memcpy(blob.data() + off, mhdr, sizeof(mhdr));
        off += 12u;
        std::memcpy(blob.data() + off, ml.data.data(), ml.data.size());
        off += ml.data.size();
    }
    std::string tkey = DerivedDataCache::ComputeKey("tex_file_bc_v1", "synthetic_lazy_tex", 18, 64, 64);
    CHECK(ddc.Put(tkey, blob.data(), blob.size()));

    auto world = std::make_unique<UWorld>();
    AActor* actor = world->SpawnActor<AActor>(FVector(400, 0, 200), FRotator::ZeroRotator);
    auto* pmc = NewObject<UProceduralMeshComponent>(actor);
    actor->SetRootComponent(pmc);
    pmc->SetWorldLocation(FVector(400, 0, 200));
    pmc->RegisterComponent();
    TArray<FVector> verts = {FVector(0, -100, -100), FVector(0, 100, -100), FVector(0, 0, 100)};
    TArray<int32> tris = {0, 1, 2};
    TArray<FVector> norms = {FVector(-1, 0, 0), FVector(-1, 0, 0), FVector(-1, 0, 0)};
    TArray<FVector2D> uvs = {FVector2D(0, 0), FVector2D(1, 0), FVector2D(0.5, 1)};
    TArray<FColor> cols = {FColor::White, FColor::White, FColor::White};
    pmc->CreateMeshSection(0, verts, tris, norms, uvs, cols, {}, false);

    auto* lazy_tex = NewObject<UTexture2D>();
    lazy_tex->SizeX = W;
    lazy_tex->SizeY = H;
    lazy_tex->DdcTexKey = tkey;
    lazy_tex->DdcTexFormat = static_cast<uint32_t>(ECompressedTexFormat::BC1_DXT1);
    CHECK(lazy_tex->RGBA8Pixels.empty());
    auto* mat = NewObject<UMaterial>();
    mat->BaseColorTexture = lazy_tex;
    pmc->SetMaterial(0, mat);

    if (!::ooovio_test::HasLivePlatformGpu()) {
        ddc.SetCacheDir(prev_dir);
        ddc.SetEnabled(prev_en);
        std::error_code skip_ec;
        fs::remove_all(tmp_ddc, skip_ec);
        OOOVIO_SKIP_IF_NO_PLATFORM_GPU("DDC_BvhAndMeshAndLazyTextureCacheRoundTrip");
    }
    Renderer renderer;
    CHECK(renderer.Initialize(128, 128, true));
    FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world.get(), nullptr, nullptr, fm));
    CHECK(lazy_tex->GpuTextureId.IsValid());
    CHECK(lazy_tex->RGBA8Pixels.empty());
    renderer.Shutdown();

    ddc.SetCacheDir(prev_dir);
    ddc.SetEnabled(prev_en);
    std::error_code ec;
    fs::remove_all(tmp_ddc, ec);
}
#endif
