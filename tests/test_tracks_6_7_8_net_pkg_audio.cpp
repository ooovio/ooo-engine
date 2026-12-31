#include "test_framework.h"
#include "ooovio/vio_net.h"
#include "ooovio/vio_net_advanced.h"
#include "ooovio/zen_package.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/vio_streaming.h"
#include "ooovio/vio_texture_stream.h"
#include "ooovio/vio_audio_ext.h"
#include "ooovio/audio.h"
#include "ooovio/bvh.h"
#include "ue/AbilitySystemComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/Materials/MaterialInstanceDynamic.h"

#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

static UStaticMesh* MakeTestBoxMesh(float half_ext = 40.0f) {
    UStaticMesh* m = NewObject<UStaticMesh>();
    FStaticMeshLODResources lod;
    lod.Positions.Add(FVector3f(-half_ext, -half_ext, -half_ext));
    lod.Positions.Add(FVector3f( half_ext, -half_ext, -half_ext));
    lod.Positions.Add(FVector3f( half_ext,  half_ext,  half_ext));
    lod.Normals.Add(FVector3f(0, 0, 1));
    lod.Normals.Add(FVector3f(0, 0, 1));
    lod.Normals.Add(FVector3f(0, 0, 1));
    lod.UVs.Add(FVector2f(0, 0));
    lod.UVs.Add(FVector2f(1, 0));
    lod.UVs.Add(FVector2f(1, 1));
    lod.Indices.Add(0); lod.Indices.Add(1); lod.Indices.Add(2);
    lod.CachedVertexCount = 3;
    lod.CachedIndexCount = 3;
    m->RenderData->LODResources.Add(std::move(lod));
    m->RenderData->Bounds = FBox(FVector(-half_ext), FVector(half_ext));
    return m;
}

static void AddBoxRoomWallsToBvh(UWorld* world, float half_extent_cm) {
    std::vector<ooovio::BVHTriangle> tris;
    const float h = half_extent_cm;
    auto addQuad = [&](FVector a, FVector b, FVector c, FVector d) {
        ooovio::BVHTriangle t1{}, t2{};
        t1.v0[0] = (float)a.X; t1.v0[1] = (float)a.Y; t1.v0[2] = (float)a.Z;
        t1.v1[0] = (float)b.X; t1.v1[1] = (float)b.Y; t1.v1[2] = (float)b.Z;
        t1.v2[0] = (float)c.X; t1.v2[1] = (float)c.Y; t1.v2[2] = (float)c.Z;
        t2.v0[0] = (float)a.X; t2.v0[1] = (float)a.Y; t2.v0[2] = (float)a.Z;
        t2.v1[0] = (float)c.X; t2.v1[1] = (float)c.Y; t2.v1[2] = (float)c.Z;
        t2.v2[0] = (float)d.X; t2.v2[1] = (float)d.Y; t2.v2[2] = (float)d.Z;
        tris.push_back(t1);
        tris.push_back(t2);
    };
    addQuad({ h,-h,-h}, { h, h,-h}, { h, h, h}, { h,-h, h});
    addQuad({-h, h,-h}, {-h,-h,-h}, {-h,-h, h}, {-h, h, h});
    addQuad({-h, h,-h}, { h, h,-h}, { h, h, h}, {-h, h, h});
    addQuad({ h,-h,-h}, {-h,-h,-h}, {-h,-h, h}, { h,-h, h});
    addQuad({-h,-h, h}, { h,-h, h}, { h, h, h}, {-h, h, h});
    addQuad({-h, h,-h}, { h, h,-h}, { h,-h,-h}, {-h,-h,-h});

    auto mesh = std::make_shared<ooovio::BVHMesh>();
    mesh->Build(std::move(tris));
    world->Collision.AddOrUpdateBody(ooovio::Uuid7::Nil(), mesh, FTransform::Identity, true, 0xFFFFFFFFu, nullptr, nullptr);
}

class UTestSpeculativeCostAbility : public UGameplayAbility {
    OOOVIO_DECLARE_CLASS(UTestSpeculativeCostAbility, UGameplayAbility, Test)
public:
    virtual void ActivateAbility(const FGameplayAbilitySpecHandle Handle,
                                 const FGameplayAbilityActorInfo* ActorInfo,
                                 const FGameplayAbilityActivationInfo ActivationInfo) override {
        bIsActive = true;
        ++ActivationCount;
        if (ActorInfo && ActorInfo->AbilitySystemComponent) {
            auto* asc = ActorInfo->AbilitySystemComponent;
            asc->SetNumericAttributeBase(FName("Mana"), asc->GetNumericAttribute(FName("Mana")) - 35.0f);
            asc->AddLooseGameplayTag(FGameplayTag::RequestTag(TEXT("State.Casting")));
        }
        (void)Handle; (void)ActivationInfo;
    }
};

} // namespace

OOOVIO_TEST(Track6_VisualSpawnRepHermiteFastArrayDormancyPredictionAndGasRollback) {
    // 1. Visual dynamic actor spawn replication with simulated latency + jitter + packet loss
    auto server_world = std::make_unique<UWorld>();
    auto client_world = std::make_unique<UWorld>();
    auto* srv_net = NewObject<UVioNetDriver>();
    auto* cli_net = NewObject<UVioNetDriver>();
    srv_net->ConnectLoopback(cli_net);

    FVioNetImpairmentConfig imp{};
    imp.base_latency_ms = 40.0f; // 80ms RTT
    imp.jitter_ms = 8.0f;
    imp.packet_loss_rate = 0.05f;
    srv_net->SetImpairmentConfig(imp);

    AActor* prop = server_world->SpawnActor<AActor>(FVector(320.0, 40.0, 80.0), FRotator(0, 45, 0));
    prop->bReplicates = true;
    auto* smc = NewObject<UStaticMeshComponent>(prop, TEXT("GlowingCube"));
    smc->SetStaticMesh(MakeTestBoxMesh(45.0f));
    auto* mid = UMaterialInstanceDynamic::Create(nullptr, smc);
    mid->SetVectorParameterValue(FName(TEXT("BaseColor")), FLinearColor(0.05f, 0.95f, 1.0f, 1.0f));
    smc->SetMaterial(0, mid);
    prop->SetRootComponent(smc);
    prop->OwnedComponents.Add(smc);
    smc->OwnerPrivate = prop;
    smc->RegisterComponent();

    CHECK(srv_net->SyncWorldReplicatedActors(server_world.get()) >= 1u);
    std::vector<FVioRpcMessage> rpcs;
    // Advance simulated clock past latency + reliable retransmit window so spawn definitely arrives
    for (int step = 0; step < 30; ++step) {
        srv_net->TickNetwork(0.025f);
        cli_net->TickNetwork(0.025f);
        cli_net->PollIncoming(rpcs, client_world.get());
        srv_net->PollIncoming(rpcs, server_world.get());
    }
    CHECK_EQ(cli_net->GetDynamicSpawnedActorCount(), 1u);

    ooovio::Uuid7 local_prop_id = cli_net->ResolveLocalActorId(prop->ObjectId);
    AActor* cli_prop = Cast<AActor>(ooovio::ObjectRegistry::Get().FindObjectById(local_prop_id));
    CHECK(cli_prop != nullptr);
    UStaticMeshComponent* cli_smc = nullptr;
    if (cli_prop) {
        for (UActorComponent* c : cli_prop->OwnedComponents) {
            if (auto* m = Cast<UStaticMeshComponent>(c)) { cli_smc = m; break; }
        }
    }
    CHECK(cli_smc != nullptr);
    CHECK(cli_smc && cli_smc->GetStaticMesh() != nullptr);
    if (cli_smc && cli_smc->GetMaterial(0)) {
        FLinearColor c = cli_smc->GetMaterial(0)->GetEffectiveVector(FName("BaseColor"), FLinearColor::Black);
        CHECK_NEAR(c.G, 0.95f, 0.02f);
        CHECK_NEAR(c.B, 1.00f, 0.02f);
    }

    // Dormancy skips updates until flushed
    srv_net->SetActorNetDormancy(prop->ObjectId, true);
    CHECK(srv_net->IsActorNetDormant(prop->ObjectId));
    prop->SetActorLocation(FVector(500.0, 0.0, 80.0));
    CHECK_EQ(srv_net->SyncWorldReplicatedActors(server_world.get()), 0u);
    srv_net->FlushActorDormancy(prop->ObjectId);
    CHECK(srv_net->SyncWorldReplicatedActors(server_world.get()) >= 1u);

    // 2. Smooth Cubic Hermite Interpolation & CharacterMovement Prediction/Reconciliation
    FVioHermiteInterpolator interp;
    interp.PushSample({0.0, FVector(0.0, 0.0, 0.0), FVector(200.0, 0.0, 0.0), FRotator(0.0, 0.0, 0.0)});
    interp.PushSample({1.0, FVector(200.0, 0.0, 0.0), FVector(200.0, 0.0, 0.0), FRotator(0.0, 90.0, 0.0)});
    FVector eval_pos;
    FRotator eval_rot;
    CHECK(interp.Evaluate(0.5, eval_pos, eval_rot));
    CHECK_NEAR(eval_pos.X, 100.0, 1.0);
    CHECK_NEAR(eval_rot.Yaw, 45.0, 1.0);

    auto* ch = client_world->SpawnActor<ACharacter>(FVector(0, 0, 0), FRotator::ZeroRotator);
    CHECK(ch && ch->CharacterMovement);
    ch->CharacterMovement->SubmitPredictedMove(1, 0.1f, FVector(1, 0, 0), false);
    ch->CharacterMovement->SubmitPredictedMove(2, 0.1f, FVector(1, 0, 0), false);
    CHECK_EQ(ch->CharacterMovement->GetUnackedPredictedMoveCount(), 2u);
    CHECK(ch->GetActorLocation().X > 10.0);
    ch->CharacterMovement->ReconcileAuthoritativeState(1, FVector(20.0, 0.0, 0.0), FVector(200.0, 0.0, 0.0), true);
    CHECK_EQ(ch->CharacterMovement->GetUnackedPredictedMoveCount(), 1u);

    // 3. FFastArraySerializer UUIDv7 delta replication
    FFastArraySerializer srv_arr, cli_arr;
    int added_cb = 0, changed_cb = 0, removed_cb = 0;
    cli_arr.OnItemAdded = [&](const FFastArraySerializerItem&) { ++added_cb; };
    cli_arr.OnItemChanged = [&](const FFastArraySerializerItem&) { ++changed_cb; };
    cli_arr.OnItemRemoved = [&](const ooovio::Uuid7&) { ++removed_cb; };

    std::vector<ooovio::Uuid7> item_ids;
    for (int i = 0; i < 10; ++i) {
        item_ids.push_back(srv_arr.AddItem({static_cast<uint8_t>(i), 0xAAu}));
    }
    std::unordered_map<ooovio::Uuid7, int32_t> client_keys;
    FNetBitWriter w1;
    CHECK_EQ(srv_arr.NetDeltaSerializeWrite(w1, client_keys), 10u);
    FNetBitReader r1(w1.GetBuffer(), w1.GetNumBits());
    CHECK(cli_arr.NetDeltaSerializeRead(r1));
    CHECK_EQ(cli_arr.Num(), 10u);
    CHECK_EQ(added_cb, 10);

    // Modify 2 items, remove 1 -> delta write should ONLY touch 3 entries
    CHECK(srv_arr.UpdateItem(item_ids[2], {99u, 88u}));
    CHECK(srv_arr.UpdateItem(item_ids[5], {77u, 66u}));
    CHECK(srv_arr.RemoveItem(item_ids[7]));
    FNetBitWriter w2;
    CHECK_EQ(srv_arr.NetDeltaSerializeWrite(w2, client_keys), 3u);
    FNetBitReader r2(w2.GetBuffer(), w2.GetNumBits());
    CHECK(cli_arr.NetDeltaSerializeRead(r2));
    CHECK_EQ(cli_arr.Num(), 9u);
    CHECK_EQ(changed_cb, 2);
    CHECK_EQ(removed_cb, 1);
    CHECK(cli_arr.FindItem(item_ids[7]) == nullptr);
    CHECK(cli_arr.FindItem(item_ids[2]) != nullptr);
    CHECK_EQ(cli_arr.FindItem(item_ids[2])->Payload[0], 99u);

    // 4. GAS FPredictionKey speculative activation + Reject rollback + Confirm commit
    auto* asc = NewObject<UAbilitySystemComponent>(ch);
    asc->OwnerPrivate = ch;
    asc->InitAbilityActorInfo(ch, ch);
    asc->SetNumericAttributeBase(FName("Mana"), 100.0f);
    auto* abil = NewObject<UTestSpeculativeCostAbility>(asc);
    FGameplayAbilitySpecHandle h = asc->GiveAbility(abil, 1);

    FPredictionKey key1 = asc->TryActivateAbilitySpeculative(h);
    CHECK(key1.IsValid());
    CHECK_NEAR(asc->GetNumericAttribute(FName("Mana")), 65.0f, 1e-3f);
    CHECK(asc->RejectPredictionKey(key1.KeyId));
    CHECK_NEAR(asc->GetNumericAttribute(FName("Mana")), 100.0f, 1e-3f);
    CHECK(!abil->IsActive());

    FPredictionKey key2 = asc->TryActivateAbilitySpeculative(h);
    CHECK(key2.IsValid());
    CHECK_NEAR(asc->GetNumericAttribute(FName("Mana")), 65.0f, 1e-3f);
    CHECK(asc->ConfirmPredictionKey(key2.KeyId));
    CHECK_NEAR(asc->GetNumericAttribute(FName("Mana")), 65.0f, 1e-3f);
    CHECK_EQ(asc->GetPendingPredictionCount(), 0u);
}

OOOVIO_TEST(Track7_ZenSchemaRegistryMultiCodecIoStoreAndBudgetedStreaming) {
    using namespace ooovio;

    // 1. FVioUnversionedSchemaRegistry built from live ClassRegistry
    (void)AActor::StaticClass();
    (void)APawn::StaticClass();
    (void)ACharacter::StaticClass();
    (void)UStaticMeshComponent::StaticClass();
    auto& reg = FVioUnversionedSchemaRegistry::Get();
    size_t scount = reg.BuildFromClassRegistry();
    CHECK(scount >= 4u);
    CHECK(reg.FindSchemaByClassId(APawn::StaticClass()->ClassId) != nullptr);

    // 2. Multi-codec IoStore (None=0, Zlib=1, VioLZ=2) + MountDirectory auto-mount
    fs::path tmp_root = fs::temp_directory_path() / ("ooovio_track7_" + Uuid7::New().ToString());
    fs::path src_dir = tmp_root / "Content";
    fs::path pak_dir = tmp_root / "Paks";
    fs::create_directories(src_dir / "Data");
    fs::create_directories(pak_dir);

    std::string big_payload;
    for (int i = 0; i < 400; ++i) big_payload += "OOOVIO_ZEN_IOSTORE_MULTI_CODEC_BLOCK_DATA_0123456789_";
    {
        std::ofstream f1(src_dir / "Data" / "manifest.json", std::ios::binary);
        f1.write(big_payload.data(), static_cast<std::streamsize>(big_payload.size()));
    }

    for (uint32_t codec = 0u; codec <= 2u; ++codec) {
        fs::path out_utoc = pak_dir / ("test_codec_" + std::to_string(codec) + ".utoc");
        size_t fcnt = 0;
        std::string err;
        CHECK(PakVFS::CookDirectoryToIoStore(src_dir.string(), out_utoc.string(), codec, &fcnt, &err));
        CHECK_EQ(fcnt, 1u);
        PakVFS::Get().UnmountAll();
        CHECK(PakVFS::Get().MountIoStore(out_utoc.string(), "", &err));
        std::vector<uint8_t> read_bytes;
        CHECK(PakVFS::Get().ReadFile("/Game/Data/manifest.json", read_bytes));
        CHECK_EQ(read_bytes.size(), big_payload.size());
        CHECK_EQ(std::memcmp(read_bytes.data(), big_payload.data(), big_payload.size()), 0);
    }

    // MountDirectory auto-discovers and mounts all .utoc archives in pak_dir
    PakVFS::Get().UnmountAll();
    CHECK_EQ(PakVFS::Get().MountDirectory(pak_dir.string()), 3u);
    CHECK(PakVFS::Get().FileExists("/Game/Data/manifest.json"));
    PakVFS::Get().UnmountAll();
    fs::remove_all(tmp_root);

    // 3. View-cone prioritized budgeted streaming + p99 hitch telemetry
    auto* streamer = NewObject<UVioWorldStreamer>();
    streamer->CellSizeCm = 1000.0;
    streamer->LoadRadiusCm = 5000.0;
    streamer->UnloadRadiusCm = 7000.0;
    streamer->MaxStreamStepMs = 5.0;

    std::vector<int> load_order;
    Uuid7 front_id = streamer->RegisterCell(2, 0, [&](FVioStreamCell&) { load_order.push_back(1); });
    Uuid7 rear_id  = streamer->RegisterCell(-2, 0, [&](FVioStreamCell&) { load_order.push_back(-1); });
    (void)front_id; (void)rear_id;

    // Viewer at origin looking +X -> front cell (2,0) must load BEFORE rear cell (-2,0)
    auto res = streamer->UpdateStreamingPrioritized(FVector(0, 0, 0), FVector(1, 0, 0), 5.0);
    CHECK_EQ(res.newly_loaded.size(), 2u);
    CHECK_EQ(load_order.size(), 2u);
    CHECK_EQ(load_order[0], 1);
    CHECK_EQ(load_order[1], -1);
    CHECK(streamer->GetP99StreamStepMs() >= 0.0);

    // Texture pool view-cone priority & budgeted eviction
    float p_front = FVioTextureStreamingPool::ComputeViewConePriority(500.0f, 1.0f, 100.0f);
    float p_back  = FVioTextureStreamingPool::ComputeViewConePriority(500.0f, -1.0f, 100.0f);
    CHECK(p_front > p_back * 1.5f);

    FVioTextureStreamingPool pool(1); // 1 MB budget
    pool.RegisterTexture(Uuid7::New(), 800 * 1024, 512, 512, 1, 1, false);
    pool.RegisterTexture(Uuid7::New(), 800 * 1024, 512, 512, 1, 2, false);
    std::vector<Uuid7> evicted;
    uint32_t ev_cnt = pool.UpdateBudgetedStep(nullptr, 5, 2.0, &evicted);
    CHECK(ev_cnt >= 1u);
    CHECK(pool.GetP99StepMs() >= 0.0);
}

OOOVIO_TEST(Track8_LockFreeMetaSound6RayRoomAcousticsAndBackends) {
    using namespace ooovio;

    // 1. Lock-free fixed-capacity MetaSound graph (zero heap allocations in ProcessBlock)
    auto graph = std::make_shared<FVioMetaSoundGraph>();
    Uuid7 osc = graph->AddNode(EVioMetaSoundNodeType::Oscillator, 330.0f, 0.5f, 0.0f);
    Uuid7 env = graph->AddNode(EVioMetaSoundNodeType::AdsrEnvelope, 0.005f, 0.05f, 0.8f, 0.1f);
    Uuid7 lpf = graph->AddNode(EVioMetaSoundNodeType::BiquadFilter, 1800.0f, 0.707f, 0.0f);
    Uuid7 dly = graph->AddNode(EVioMetaSoundNodeType::DelayLine, 12.0f, 0.25f, 0.35f);
    Uuid7 pan = graph->AddNode(EVioMetaSoundNodeType::SpatialPanner, 0.65f, 0.9f);

    CHECK(graph->Connect(osc, env));
    CHECK(graph->Connect(env, lpf));
    CHECK(graph->Connect(lpf, dly));
    CHECK(graph->Connect(dly, pan));
    CHECK(graph->SetOutputNode(pan));
    CHECK(graph->SetParamAtomic(osc, 0, 440.0f));
    CHECK_NEAR(graph->GetParamAtomic(osc, 0), 440.0f, 1e-4f);

    std::vector<float> buf(512 * 2, 0.0f);
    graph->ProcessBlock(buf.data(), 512, 48000);
    double rmsL = 0.0, rmsR = 0.0;
    for (int i = 0; i < 512; ++i) {
        CHECK(std::isfinite(buf[i * 2 + 0]) && std::isfinite(buf[i * 2 + 1]));
        rmsL += buf[i * 2 + 0] * buf[i * 2 + 0];
        rmsR += buf[i * 2 + 1] * buf[i * 2 + 1];
    }
    CHECK(rmsL > 1e-4);
    CHECK(rmsR > rmsL); // panned right (+0.65)

    // Mix through AudioEngine::MixBlock
    AudioEngine::Get().StopAll();
    Uuid7 gid = AudioEngine::Get().AttachMetaSoundGraph(graph);
    CHECK(AudioEngine::Get().AttachedMetaSoundCount() >= 1u);
    std::vector<float> mixed(256 * 2, 0.0f);
    AudioEngine::Get().MixBlock(mixed.data(), 256, FVector::ZeroVector, FVector::RightVector);
    double mixed_energy = 0.0;
    for (float s : mixed) mixed_energy += s * s;
    CHECK(mixed_energy > 1e-4);
    CHECK(AudioEngine::Get().DetachMetaSoundGraph(gid));

    // 2. 6-ray BVH room acoustics: small room (400cm) vs large hall (2400cm)
    auto small_world = std::make_unique<UWorld>();
    AddBoxRoomWallsToBvh(small_world.get(), 200.0f);
    FVioRoomAcoustics small_ac = EstimateRoomAcoustics(small_world.get(), FVector::ZeroVector, 4000.0f);
    CHECK_EQ(small_ac.HitCount, 6);

    auto hall_world = std::make_unique<UWorld>();
    AddBoxRoomWallsToBvh(hall_world.get(), 1200.0f);
    FVioRoomAcoustics hall_ac = EstimateRoomAcoustics(hall_world.get(), FVector::ZeroVector, 4000.0f);
    CHECK_EQ(hall_ac.HitCount, 6);
    CHECK(hall_ac.DecayRT60 > small_ac.DecayRT60 + 0.5f);
    CHECK(hall_ac.RoomSize > small_ac.RoomSize + 0.3f);

    FVioFDNReverb rev;
    ApplyRoomAcousticsToReverb(hall_ac, rev);
    CHECK_NEAR(rev.DecayRT60, hall_ac.DecayRT60, 1e-4f);

    // 3. Cross-platform audio backend enumeration & selection
    auto backends = AudioEngine::QueryAvailableBackends();
    CHECK_EQ(backends.size(), 4u);
    CHECK(AudioEngine::Get().SelectBackend(EVioAudioBackend::Null));
    CHECK(AudioEngine::Get().GetActiveBackend() == EVioAudioBackend::Null);
}
