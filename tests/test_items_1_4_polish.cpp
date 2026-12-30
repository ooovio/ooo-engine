#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooovio/engine_host.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_dx12.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/uht.h"
#include "ooovio/vio_meshlet.h"
#include "ue/CoreMinimal.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Misc/Paths.h"
#include "ue/ProceduralMeshComponent.h"
#include "ue/Subsystems/WorldSubsystem.h"
#include "ue/UI/UserWidget.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

namespace {

class ATestPoolHostActor : public AActor {
    OOOVIO_DECLARE_CLASS(ATestPoolHostActor, AActor, TestItems14)
public:
    TMap<TSubclassOf<AActor>, int32> ActorPoolClasses;
};

class UTestTickableCoinSubsystem : public UTickableWorldSubsystem {
    OOOVIO_DECLARE_CLASS(UTestTickableCoinSubsystem, UTickableWorldSubsystem, TestItems14)
public:
    bool bHadWorldInInit = false;
    int32 TickCalls = 0;
    float TotalDt = 0.0f;

    virtual void Initialize(FSubsystemCollectionBase& Collection) override {
        UTickableWorldSubsystem::Initialize(Collection);
        bHadWorldInInit = (GetWorld() != nullptr);
    }
    virtual void Tick(float DeltaTime) override {
        TickCalls++;
        TotalDt += DeltaTime;
    }
};

struct FTestGameplayAttr {
    float Base = 0.0f;
    float Modifier = 0.0f;
};

class UTestAttrSet : public UObject {
    OOOVIO_DECLARE_CLASS(UTestAttrSet, UObject, TestItems14)
public:
    FTestGameplayAttr Credits{0.0f, 0.0f};
};

class UTestAttrActionComp : public UActorComponent {
    OOOVIO_DECLARE_CLASS(UTestAttrActionComp, UActorComponent, TestItems14)
public:
    TObjectPtr<UTestAttrSet> AttributeSet;
};

static void MakeSubdividedGridMesh(int n,
                                   float half_span,
                                   float z_height,
                                   std::vector<FVector3f>& pos,
                                   std::vector<FVector3f>& nrm,
                                   std::vector<FVector2f>& uv,
                                   std::vector<FColor>& col,
                                   std::vector<uint32_t>& idx) {
    pos.clear(); nrm.clear(); uv.clear(); col.clear(); idx.clear();
    const int stride = n + 1;
    for (int y = 0; y <= n; ++y) {
        const float fy = static_cast<float>(y) / static_cast<float>(n);
        for (int x = 0; x <= n; ++x) {
            const float fx = static_cast<float>(x) / static_cast<float>(n);
            const float wx = -half_span + fx * (half_span * 2.0f);
            const float wy = -half_span + fy * (half_span * 2.0f);
            const float wz = z_height + std::sin(fx * 6.28318f) * 8.0f;
            pos.push_back(FVector3f(wx, wy, wz));
            nrm.push_back(FVector3f(0.0f, 0.0f, 1.0f));
            uv.push_back(FVector2f(fx, fy));
            col.push_back(FColor(45, 205, 85, 255));
        }
    }
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            uint32_t i00 = static_cast<uint32_t>(y * stride + x);
            uint32_t i10 = i00 + 1u;
            uint32_t i01 = i00 + static_cast<uint32_t>(stride);
            uint32_t i11 = i01 + 1u;
            idx.push_back(i00); idx.push_back(i01); idx.push_back(i10);
            idx.push_back(i10); idx.push_back(i01); idx.push_back(i11);
        }
    }
}

static void MakeBoxMesh(float hx, float hy, float hz,
                        std::vector<ooovio::GpuVertex>& verts,
                        std::vector<uint32_t>& indices) {
    verts.clear();
    indices.clear();
    struct Face { float n[3]; float p[4][3]; };
    static const Face kFaces[6] = {
        {{ 0, 0, 1}, {{-1,-1, 1},{ 1,-1, 1},{ 1, 1, 1},{-1, 1, 1}}},
        {{ 0, 0,-1}, {{-1, 1,-1},{ 1, 1,-1},{ 1,-1,-1},{-1,-1,-1}}},
        {{ 1, 0, 0}, {{ 1,-1,-1},{ 1, 1,-1},{ 1, 1, 1},{ 1,-1, 1}}},
        {{-1, 0, 0}, {{-1, 1,-1},{-1,-1,-1},{-1,-1, 1},{-1, 1, 1}}},
        {{ 0, 1, 0}, {{ 1, 1,-1},{-1, 1,-1},{-1, 1, 1},{ 1, 1, 1}}},
        {{ 0,-1, 0}, {{-1,-1,-1},{ 1,-1,-1},{ 1,-1, 1},{-1,-1, 1}}},
    };
    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        for (int v = 0; v < 4; ++v) {
            ooovio::GpuVertex gv{};
            gv.pos[0] = kFaces[f].p[v][0] * hx;
            gv.pos[1] = kFaces[f].p[v][1] * hy;
            gv.pos[2] = kFaces[f].p[v][2] * hz;
            gv.normal[0] = ooovio::PackSNorm16(kFaces[f].n[0]);
            gv.normal[1] = ooovio::PackSNorm16(kFaces[f].n[1]);
            gv.normal[2] = ooovio::PackSNorm16(kFaces[f].n[2]);
            gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
            verts.push_back(gv);
        }
        indices.push_back(base + 0); indices.push_back(base + 1); indices.push_back(base + 2);
        indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 3);
    }
}

static ooovio::GpuMat4 MakeLookAtMat(const FVector& eye, const FVector& target, const FVector& up) {
    FVector fwd = (target - eye).GetSafeNormal();
    FVector right = FVector::CrossProduct(up, fwd).GetSafeNormal();
    FVector tru = FVector::CrossProduct(fwd, right).GetSafeNormal();
    ooovio::GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(tru.X);   V.m[5] = static_cast<float>(tru.Y);   V.m[9]  = static_cast<float>(tru.Z);   V.m[13] = static_cast<float>(-FVector::DotProduct(tru, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[15] = 1.0f;
    return V;
}

static ooovio::GpuMat4 MakePerspMat(float fov_deg, float aspect, float nz, float fz) {
    float sx = 1.0f / std::tan(fov_deg * 0.5f * 3.14159265f / 180.0f);
    float sy = sx * aspect;
    float sz = fz / (fz - nz);
    float tz = -(nz * fz) / (fz - nz);
    ooovio::GpuMat4 P{};
    P.m[0] = sx; P.m[5] = sy; P.m[10] = sz; P.m[11] = 1.0f; P.m[14] = tz;
    return P;
}

static ooovio::GpuMat4 MulMat4(const ooovio::GpuMat4& a, const ooovio::GpuMat4& b) {
    ooovio::GpuMat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[col * 4 + k];
            r.m[col * 4 + row] = s;
        }
    }
    return r;
}

static ooovio::GpuMat4 TransMat(float x, float y, float z) {
    ooovio::GpuMat4 m{};
    m.m[0] = 1.0f; m.m[5] = 1.0f; m.m[10] = 1.0f; m.m[15] = 1.0f;
    m.m[12] = x; m.m[13] = y; m.m[14] = z;
    return m;
}

} // namespace

OOOVIO_TEST(Items1_4_UhtBalancedMetaTMapClassKeysAndViewportCleanup) {
    using namespace ooovio;

    // 1. Verify ooovio-uht parses nested meta=(...) UPROPERTYs AND comma-bearing TMap<K, V> declarations
    fs::path tmp_dir = fs::temp_directory_path() / ("ooovio_uht_i14_" + Uuid7::New().ToString());
    fs::create_directories(tmp_dir);
    fs::path hdr = tmp_dir / "TestDirectorGM.h";
    {
        std::ofstream ofs(hdr);
        ofs << "#pragma once\n"
            << "#include \"CoreMinimal.h\"\n"
            << "#include \"TestDirectorGM.generated.h\"\n"
            << "USTRUCT()\n"
            << "struct FTestDirEntry {\n"
            << "    GENERATED_BODY()\n"
            << "    UPROPERTY(EditAnywhere)\n"
            << "    float StartingCredits = 0.f;\n"
            << "};\n"
            << "UCLASS()\n"
            << "class ATestDirectorGM : public AActor {\n"
            << "    GENERATED_BODY()\n"
            << "protected:\n"
            << "    UPROPERTY(EditAnywhere, Category=\"Spawning\", meta = (TitleProperty=\"EditorDisplayName\"))\n"
            << "    TArray<FTestDirEntry> Directors;\n"
            << "    UPROPERTY(EditDefaultsOnly, Category=\"Actor Pooling\")\n"
            << "    TMap<TSubclassOf<AActor>, int32> ActorPoolClasses;\n"
            << "};\n";
    }
    fs::path gen_h = tmp_dir / "TestDirectorGM.generated.h";
    UhtResult ur = RunUhtOnHeader(hdr.string(), gen_h.string(), "TestMod");
    CHECK(ur.ok && ur.generated && ur.has_gen_cpp_body);
    std::ifstream gcpp(ur.gen_cpp_path);
    std::ostringstream gss;
    gss << gcpp.rdbuf();
    const std::string gen_src = gss.str();
    CHECK(gen_src.find("\"Directors\"") != std::string::npos);
    CHECK(gen_src.find("\"ActorPoolClasses\"") != std::string::npos);
    gcpp.close();
    std::error_code rm_ec;
    fs::remove_all(tmp_dir, rm_ec);

    // 2. Verify TMap<TSubclassOf<AActor>, int32> reflection setter hydration
    UClass* host_cls = ATestPoolHostActor::StaticClass();
    RegisterReflectedProperty(host_cls, "ActorPoolClasses", &ATestPoolHostActor::ActorPoolClasses);
    auto* host = NewObject<ATestPoolHostActor>(nullptr, TEXT("PoolHost"));
    FReflectedPropValue mp;
    mp.kind = EReflectedValueKind::Map;
    mp.map_val[ACharacter::StaticClass()->ScriptPath.Std()] = FReflectedPropValue::MakeInt(10);
    std::unordered_map<std::string, FReflectedPropValue> props;
    props["ActorPoolClasses"] = std::move(mp);
    CHECK(ApplyReflectedProperties(host, props) >= 1);
    CHECK_EQ(host->ActorPoolClasses.Num(), 1);
    int32* found_cnt = host->ActorPoolClasses.Find(TSubclassOf<AActor>(ACharacter::StaticClass()));
    CHECK(found_cnt != nullptr && *found_cnt == 10);

    // 3. Verify ClearUIViewport removes all viewport widgets (no cross-world HUD leaks)
    ClearUIViewport();
    auto* uw = NewObject<UUserWidget>(nullptr, TEXT("TransientTestHUD"));
    uw->AddToViewport(0);
    CHECK(GetUIViewportWidgetsSummary().size() >= 1u);
    ClearUIViewport();
    CHECK_EQ(GetUIViewportWidgetsSummary().size(), 0u);

    // 3b. Verify UTickableWorldSubsystem has WorldPrivate set in Initialize() and ticks in UWorld::Tick()
    auto* sub_world = NewObject<UWorld>(nullptr, TEXT("TickableSubWorld"));
    auto* sub = sub_world->GetSubsystem<UTestTickableCoinSubsystem>();
    CHECK(sub != nullptr);
    CHECK(sub->bHadWorldInInit);
    CHECK(sub->GetWorld() == sub_world);
    sub_world->Tick(0.05f);
    sub_world->Tick(0.05f);
    CHECK_EQ(sub->TickCalls, 2);
    CHECK(sub->TotalDt > 0.09f);

    // 3c. Verify struct-valued AttributeSet Credits ({Base, Modifier}) auto-binds to Credits_Widget.CreditCountText
    {
        RegisterReflectedProperty(UTestAttrSet::StaticClass(), "Credits", &UTestAttrSet::Credits);
        RegisterReflectedProperty(UTestAttrActionComp::StaticClass(), "AttributeSet", &UTestAttrActionComp::AttributeSet);

        auto* pc = sub_world->SpawnActor<APlayerController>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* pawn = sub_world->SpawnActor<APawn>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* acomp = NewObject<UTestAttrActionComp>(pawn, TEXT("TestActionComp"));
        acomp->AttributeSet = NewObject<UTestAttrSet>(acomp, TEXT("TestAttrSet"));
        acomp->AttributeSet->Credits = FTestGameplayAttr{20.0f, 10.0f};
        acomp->RegisterComponent();
        pc->Possess(pawn);

        auto* hud_w = NewObject<UUserWidget>(pc, TEXT("CreditsBindTestHUD"));
        hud_w->OwningPlayer = pc;
        auto tb = std::make_shared<FVioTextBlock>("0");
        hud_w->RegisterNamedWidget("Credits_Widget.CreditCountText", tb);
        hud_w->AddToViewport(0);
        CHECK_EQ(tb->Text, "30");
        acomp->AttributeSet->Credits.Base = 50.0f;
        hud_w->EvaluateBindings();
        CHECK_EQ(tb->Text, "60");
        ClearUIViewport();
    }

    // 4. Guarded verification on real ActionRoguelike GameModeBP.uasset
    const std::string ar_root = ooovio_test::ActionRoguelikeRoot();
    std::error_code ec;
    if (fs::is_regular_file(ar_root + "/Content/ActionRoguelike/GameModeBP.uasset", ec)) {
        FPaths::SetProjectDir(FString(ar_root.c_str()));
        std::unordered_map<std::string, FReflectedPropValue> cdo;
        CHECK(ExtractUAssetObjectProperties("/Game/ActionRoguelike/GameModeBP", cdo));
        CHECK(cdo.count("Directors") == 1u);
        CHECK(cdo["Directors"].array_val.size() >= 1u);
        CHECK(cdo.count("ActorPoolClasses") == 1u);
        CHECK(cdo["ActorPoolClasses"].map_val.size() >= 1u);
    }
}

OOOVIO_TEST(Items1_4_MeshletColorsDdcRoundtripAndMetalBufferDedup) {
    using namespace ooovio;

    // 1. Vertex-color preservation across LOD0..LOD3 + compact MLT2 binary DDC roundtrip
    std::vector<FVector3f> pos, nrm;
    std::vector<FVector2f> uv;
    std::vector<FColor> col;
    std::vector<uint32_t> idx;
    MakeSubdividedGridMesh(48, 400.0f, 0.0f, pos, nrm, uv, col, idx);
    CHECK(pos.size() >= 2400u);

    FVioMeshletMesh mm;
    BuildMeshletLodHierarchy(pos.data(), nrm.data(), uv.data(),
                             static_cast<uint32_t>(pos.size()),
                             idx.data(), static_cast<uint32_t>(idx.size()),
                             mm, 4u, col.data());
    CHECK(mm.lod_count >= 2u);
    CHECK(mm.meshlets.size() > 16u);
    CHECK_EQ(mm.lod_colors.size(), mm.lod_positions.size());
    CHECK_EQ(mm.lod_colors[0].R, 45u);
    CHECK_EQ(mm.lod_colors[0].G, 205u);
    CHECK_EQ(mm.lod_colors.back().G, 205u);

    std::vector<uint8_t> blob;
    CHECK(SerializeMeshletMesh(mm, blob));
    CHECK(blob.size() > 64u);

    FVioMeshletMesh mm2;
    CHECK(DeserializeMeshletMesh(blob.data(), blob.size(), mm2));
    CHECK_EQ(mm2.lod_count, mm.lod_count);
    CHECK_EQ(mm2.meshlets.size(), mm.meshlets.size());
    CHECK_EQ(mm2.lod_positions.size(), mm.lod_positions.size());
    CHECK_EQ(mm2.lod_colors.size(), mm.lod_colors.size());
    CHECK_EQ(mm2.lod_colors[0].G, 205u);

    // 2. Metal 3 GPU buffer deduplication + MTLResourceStorageModePrivate upload (>64 KB)
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Items1_4_GpuBufferDeduplication");
    auto dev = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(128, 72, true, nullptr));

    std::vector<GpuVertex> verts(pos.size());
    for (size_t i = 0; i < pos.size(); ++i) {
        verts[i].pos[0] = pos[i].X; verts[i].pos[1] = pos[i].Y; verts[i].pos[2] = pos[i].Z;
        verts[i].normal[2] = PackSNorm16(1.0f);
        verts[i].color[0] = col[i].R; verts[i].color[1] = col[i].G; verts[i].color[2] = col[i].B; verts[i].color[3] = 255u;
    }
    const Uuid7 id_a = Uuid7::New();
    const Uuid7 id_b = Uuid7::New();
    CHECK(dev->UploadStaticMesh(id_a, verts.data(), static_cast<uint32_t>(verts.size()),
                                idx.data(), static_cast<uint32_t>(idx.size()), 1u));
    const uint64_t bytes_after_first = dev->AllocatedGpuBytes();
    CHECK(dev->UploadStaticMesh(id_b, verts.data(), static_cast<uint32_t>(verts.size()),
                                idx.data(), static_cast<uint32_t>(idx.size()), 1u));
    const uint64_t bytes_after_dup = dev->AllocatedGpuBytes();
    CHECK_EQ(bytes_after_dup, bytes_after_first);

    // Skeletal asset deduplication
    std::vector<GpuSkinVertex> sverts(pos.size());
    for (size_t i = 0; i < pos.size(); ++i) {
        sverts[i].pos[0] = pos[i].X; sverts[i].pos[1] = pos[i].Y; sverts[i].pos[2] = pos[i].Z;
        sverts[i].normal[2] = PackSNorm16(1.0f);
        sverts[i].bone_weights[0] = 255u;
    }
    const Uuid7 sk_a = Uuid7::New();
    const Uuid7 sk_b = Uuid7::New();
    CHECK(dev->UploadSkinnedAsset(sk_a, sverts.data(), static_cast<uint32_t>(sverts.size()),
                                  idx.data(), static_cast<uint32_t>(idx.size())));
    const uint64_t sk_after_first = dev->AllocatedGpuBytes();
    CHECK(dev->UploadSkinnedAsset(sk_b, sverts.data(), static_cast<uint32_t>(sverts.size()),
                                  idx.data(), static_cast<uint32_t>(idx.size())));
    CHECK_EQ(dev->AllocatedGpuBytes(), sk_after_first);

    CHECK(dev->UploadMeshletMesh(id_a, mm2));
    CHECK(dev->HasMeshletMesh(id_a));

    // 3. Verify 16-bit index packing (vertex_count <= 65535 -> 2B/index instead of 4B/index)
    const uint64_t expected_static_bytes =
        verts.size() * sizeof(GpuVertex) + idx.size() * sizeof(uint16_t);
    uint64_t reported_id_a = 0;
    for (const auto& e : dev->GetGpuMemoryBreakdown()) {
        if (e.id == id_a && e.category == "StaticMesh") reported_id_a = e.bytes;
    }
    CHECK_EQ(reported_id_a, expected_static_bytes);

    // 4. Verify Private-storage compressed texture upload (BC1 8x8)
    CompressedMipLevel mip0;
    mip0.width = 8; mip0.height = 8;
    mip0.data.assign(32u, 0xAAu);
    const Uuid7 tex_id = Uuid7::New();
    CHECK(dev->UploadTextureCompressed(tex_id, ECompressedTexFormat::BC1_DXT1, 8, 8, {mip0}));

    // 5. Verify normal-aware SimplifyVoxelQuadric preserves distinct sharp faces on a box
    std::vector<FVector3f> bpos, bnrm;
    std::vector<FVector2f> buv;
    std::vector<FColor> bcol;
    std::vector<uint32_t> bidx;
    std::vector<GpuVertex> bgv;
    MakeBoxMesh(50.0f, 50.0f, 50.0f, bgv, bidx);
    for (const auto& v : bgv) {
        bpos.push_back(FVector3f(v.pos[0], v.pos[1], v.pos[2]));
        bnrm.push_back(FVector3f(v.normal[0] / 32767.f, v.normal[1] / 32767.f, v.normal[2] / 32767.f));
        buv.push_back(FVector2f(v.u, v.v));
        bcol.push_back(FColor::White);
    }
    FVioMeshletMesh box_mm;
    BuildMeshletLodHierarchy(bpos.data(), bnrm.data(), buv.data(),
                             static_cast<uint32_t>(bpos.size()),
                             bidx.data(), static_cast<uint32_t>(bidx.size()),
                             box_mm, 3u, bcol.data());
    CHECK(box_mm.meshlets.size() >= 1u);
    CHECK(box_mm.lod_positions.size() >= 24u);

    dev->Shutdown();

    // 6. Verify off-screen ProceduralMesh zlib spill + compact 12B/vert CollisionPositions + lazy BVH raycast
    auto* world = NewObject<UWorld>(nullptr, TEXT("TrimSpillWorld"));
    auto* actor = world->SpawnActor<AActor>(FVector(50000.0, 0.0, 0.0), FRotator::ZeroRotator);
    auto* pmc = NewObject<UProceduralMeshComponent>(actor, TEXT("OffscreenProc"));
    actor->SetRootComponent(pmc);
    pmc->SetWorldLocation(FVector(50000.0, 0.0, 0.0));
    pmc->RegisterComponent();
    TArray<FVector> pv;
    TArray<int32> pi;
    TArray<FVector> pn;
    TArray<FVector2D> puv;
    TArray<FColor> pc;
    for (int i = 0; i < 1200; ++i) {
        double fx = static_cast<double>(i % 40) * 10.0;
        double fy = static_cast<double>(i / 40) * 10.0;
        pv.Add(FVector(fx, fy, 0.0));
        pn.Add(FVector(0.0, 0.0, 1.0));
        puv.Add(FVector2D(0.0, 0.0));
        pc.Add(FColor::White);
    }
    for (int y = 0; y < 29; ++y) {
        for (int x = 0; x < 39; ++x) {
            int i0 = y * 40 + x;
            pi.Add(i0); pi.Add(i0 + 1); pi.Add(i0 + 40);
            pi.Add(i0 + 1); pi.Add(i0 + 41); pi.Add(i0 + 40);
        }
    }
    pmc->CreateMeshSection(0, pv, pi, pn, puv, pc, {}, true);
    Renderer renderer;
    CHECK(renderer.Initialize(128, 72, true, nullptr));
    const uint64_t freed = renderer.TrimCpuStagingMemory(world);
    CHECK(freed > 50000u);
    auto* sec = pmc->GetProcMeshSection(0);
    CHECK(sec != nullptr);
    CHECK(sec->ProcVertexBuffer.IsEmpty());
    CHECK(!sec->CompressedGpuBlob.empty());
    CHECK_EQ(sec->CollisionPositions.Num(), 1200);
    FHitResult hit;
    CHECK(world->LineTraceSingleByChannel(hit, FVector(50055.0, 55.0, 200.0), FVector(50055.0, 55.0, -200.0), ECC_WorldStatic));
    CHECK(sec->CollisionPositions.IsEmpty()); // Released after lazy BVH built!
    renderer.Shutdown();

    // 7. Verify lazy DDC UMorphTarget preserves HasDataForLOD(0) via CachedDeltaCount when Vertices are deferred
    auto* lazy_mt = NewObject<UMorphTarget>(nullptr, TEXT("LazyMantleFold"));
    lazy_mt->MorphLODModels.SetNum(1);
    lazy_mt->MorphLODModels[0].CachedDeltaCount = 256u;
    CHECK(lazy_mt->MorphLODModels[0].Vertices.IsEmpty());
    CHECK(lazy_mt->HasDataForLOD(0));
}

OOOVIO_TEST(Items1_4_RestirGiFireflySuppressionAndMultiBackendParity) {
    using namespace ooovio;

    // 1. DX12 (45 stages) & Vulkan (16 stages) ReSTIR GI parity verification
    std::string dx_rep;
    CHECK(ValidateDX12ShaderParity(&dx_rep));
    CHECK(dx_rep.find("VERIFIED") != std::string::npos);
    std::string vk_rep;
    CHECK(ValidateVulkanShaderParity(&vk_rep));

    // 2. Live Metal 3 ReSTIR GI + 2-Bounce Reflection emissive bounce smoothness test
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Items1_4_ReStirGi");
    auto dev = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(256, 144, true, nullptr));

    std::vector<GpuVertex> fv, mv;
    std::vector<uint32_t> fi, mi;
    MakeBoxMesh(500.0f, 500.0f, 10.0f, fv, fi);
    MakeBoxMesh(45.0f, 45.0f, 140.0f, mv, mi);
    const Uuid7 floor_id = Uuid7::New();
    const Uuid7 mono_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(floor_id, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1u));
    CHECK(dev->UploadStaticMesh(mono_id, mv.data(), static_cast<uint32_t>(mv.size()), mi.data(), static_cast<uint32_t>(mi.size()), 1u));

    if (dev->SupportsHardwareRayTracing()) {
        CHECK(dev->BuildRayTracingBLAS(floor_id));
        CHECK(dev->BuildRayTracingBLAS(mono_id));
        RtInstanceDesc d_floor{};
        d_floor.mesh_id = floor_id;
        d_floor.transform = TransMat(220.0f, 0.0f, -10.0f);
        d_floor.albedo[0] = 0.55f; d_floor.albedo[1] = 0.55f; d_floor.albedo[2] = 0.55f;
        d_floor.roughness = 0.72f;

        RtInstanceDesc d_mono{};
        d_mono.mesh_id = mono_id;
        d_mono.transform = TransMat(260.0f, -110.0f, 140.0f);
        d_mono.albedo[0] = 0.1f; d_mono.albedo[1] = 0.9f; d_mono.albedo[2] = 1.0f;
        d_mono.roughness = 0.2f;
        d_mono.emissive[0] = 0.05f; d_mono.emissive[1] = 3.2f; d_mono.emissive[2] = 3.8f;
        CHECK(dev->BuildRayTracingTLAS({d_floor, d_mono}));
    }

    GpuFrameConstants frame{};
    GpuMat4 view = MakeLookAtMat(FVector(-220, 0, 170), FVector(240, 0, 70), FVector(0, 0, 1));
    GpuMat4 proj = MakePerspMat(60.0f, 256.0f / 144.0f, 10.0f, 50000.0f);
    frame.view_proj = MulMat4(proj, view);
    frame.prev_view_proj = frame.view_proj;
    frame.camera_pos[0] = -220.0f; frame.camera_pos[1] = 0.0f; frame.camera_pos[2] = 170.0f;
    frame.sun_dir[0] = 0.4f; frame.sun_dir[1] = 0.2f; frame.sun_dir[2] = 0.9f;
    frame.sun_color[0] = 1.2f; frame.sun_color[1] = 1.1f; frame.sun_color[2] = 1.0f;
    frame.sky_color[0] = 0.2f; frame.sky_color[1] = 0.25f; frame.sky_color[2] = 0.35f;
    frame.scene_tint[0] = frame.scene_tint[1] = frame.scene_tint[2] = frame.scene_tint[3] = 1.0f;
    frame.pp_grade[0] = 0.0f; frame.pp_grade[1] = 1.0f; frame.pp_grade[2] = 1.0f; frame.pp_grade[3] = 0.0f;
    frame.jitter_params[2] = 1.0f;
    // Enable GTAO(1) + VioGI(2) + HWRT(64) + MultiBounce(512) + SVGF(1024) + ReSTIR(8192)
    frame.jitter_params[3] = static_cast<float>(1u | 2u | 64u | 512u | 1024u | 8192u);

    RenderDrawItem fitem{};
    fitem.mesh_id = floor_id;
    fitem.vertex_count = static_cast<uint32_t>(fv.size());
    fitem.index_count = static_cast<uint32_t>(fi.size());
    fitem.geometry_revision = 1u;
    fitem.uniforms.model = TransMat(220.0f, 0.0f, -10.0f);
    fitem.uniforms.base_color[0] = 0.55f; fitem.uniforms.base_color[1] = 0.55f; fitem.uniforms.base_color[2] = 0.55f; fitem.uniforms.base_color[3] = 1.0f;
    fitem.uniforms.material_params[0] = 0.72f;

    RenderDrawItem mitem{};
    mitem.mesh_id = mono_id;
    mitem.vertex_count = static_cast<uint32_t>(mv.size());
    mitem.index_count = static_cast<uint32_t>(mi.size());
    mitem.geometry_revision = 1u;
    mitem.uniforms.model = TransMat(260.0f, -110.0f, 140.0f);
    mitem.uniforms.base_color[0] = 0.05f; mitem.uniforms.base_color[1] = 3.2f; mitem.uniforms.base_color[2] = 3.8f; mitem.uniforms.base_color[3] = 1.0f;
    mitem.uniforms.material_params[0] = 0.2f;

    for (int f = 0; f < 5; ++f) {
        CHECK(dev->RenderFrame(frame, {fitem, mitem}, {}, nullptr));
    }

    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK_EQ(rw, 256);
    CHECK_EQ(rh, 144);
    // Sample lower floor region (rows 100..135, cols 40..210) and verify smooth firefly-free lighting
    double sum_l = 0.0, max_l = 0.0;
    int cnt = 0;
    for (int y = 100; y < 135; ++y) {
        for (int x = 40; x < 210; ++x) {
            const size_t idx_p = (static_cast<size_t>(y) * static_cast<size_t>(rw) + static_cast<size_t>(x)) * 4u;
            const double l = (0.2126 * rgba[idx_p] + 0.7152 * rgba[idx_p + 1] + 0.0722 * rgba[idx_p + 2]) / 255.0;
            sum_l += l;
            if (l > max_l) max_l = l;
            ++cnt;
        }
    }
    const double mean_l = sum_l / std::max(1, cnt);
    CHECK(mean_l > 0.02);
    CHECK(max_l / (mean_l + 0.05) < 5.5);
    dev->Shutdown();
}

OOOVIO_TEST(Items1_4_CropoutVillageAndMainMenuDeepVerification) {
    using namespace ooovio;
    const std::string root = ooovio_test::CropoutRoot();
    std::error_code ec;
    if (!fs::is_regular_file(root + "/CropoutSampleProject.uproject", ec)) {
        return; // Guarded when optional external Cropout sample is absent
    }

    // 1. Verify UE 5.3 MaterialInstanceConstant TextureParameterValues extraction (MI_Tree, MI_TownCenter)
    FPaths::SetProjectDir(FString(root.c_str()));
    ParsedUAsset tree_mi, tc_mi;
    CHECK(LoadUAssetFile(root + "/Content/Environment/Materials/MI_Tree.uasset", tree_mi, true));
    CHECK(tree_mi.has_material);
    CHECK(tree_mi.material.texture_params.size() >= 3u);
    CHECK(tree_mi.material.texture_params.count("Albedo") == 1u);
    CHECK(tree_mi.material.texture_params.count("Normal") == 1u);
    CHECK(tree_mi.material.texture_params.count("Masks") == 1u);

    CHECK(LoadUAssetFile(root + "/Content/Environment/Materials/MI_TownCenter.uasset", tc_mi, true));
    CHECK(tc_mi.material.texture_params.size() >= 3u);

    // 1b. Verify loaded Cropout MI_Tree material classifies _RM mask texture as PackedMRAOverride == 3 (R=Rough, G=Metal)
    auto* loaded_tree_mi = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Environment/Materials/MI_Tree.MI_Tree"));
    CHECK(loaded_tree_mi != nullptr);
    CHECK_EQ(loaded_tree_mi->GetEffectivePackedMRA(), 3);
    static const FName kTestRough[2] = {FName(TEXT("Roughness")), FName(TEXT("Rough"))};
    CHECK(loaded_tree_mi->GetEffectiveScalarAny(kTestRough, 2, -1.0f) >= 0.0f);

    // 2. Verify virtual map path "/Game/Village", project_name == "CropoutSampleProject", 0 leaked widgets, BP_IslandGen/BP_Spawner spawned
    auto* stale_widget = NewObject<UUserWidget>(nullptr, TEXT("StaleWidgetFromPriorWorld"));
    stale_widget->AddToViewport(99);
    ProjectBootstrapResult boot;
    CHECK(BootstrapProjectWorld(root + "/CropoutSampleProject.uproject", "/Game/Village", {}, 1280, 720, boot));
    CHECK(boot.ok);
    CHECK_EQ(boot.project_name, "CropoutSampleProject");
    CHECK(boot.world != nullptr);
    CHECK(boot.world->Actors.Num() >= 14);
    bool found_stale = false;
    for (const auto& ws : GetUIViewportWidgetsSummary()) {
        if (ws.widget_id == stale_widget->ObjectId) found_stale = true;
    }
    CHECK(!found_stale);

    int bp_runtime_cnt = 0;
    for (AActor* a : boot.world->Actors) {
        if (a && a->FindComponentByClass<UVioBlueprintRuntimeComponent>() != nullptr) bp_runtime_cnt++;
    }
    CHECK(bp_runtime_cnt >= 2);

    // 3. Verify MainMenu.umap boots cleanly via BP_MainMenuGM Kismet execution & mounts UI_MainMenu
    ProjectBootstrapResult menu_boot;
    CHECK(BootstrapProjectWorld(root + "/CropoutSampleProject.uproject", "/Game/MainMenu", {}, 1280, 720, menu_boot));
    CHECK(menu_boot.ok);
    CHECK_EQ(menu_boot.project_name, "CropoutSampleProject");
    CHECK(GetUIViewportWidgetsSummary().size() >= 2u);
}
