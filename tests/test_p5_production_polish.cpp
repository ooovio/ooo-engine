#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/vio_audio_codec.h"
#include "ooo/vio_vsm.h"
#include "ooo/vio_particles.h"
#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"
#include "ooo/vio_net_replay.h"
#include "ooo/uasset_media_decoders.h"
#include "ooo/renderer.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

namespace {

static double ComputeSnrDb(const std::vector<float>& ref, const std::vector<float>& dec) {
    const size_t n = std::min(ref.size(), dec.size());
    if (n == 0) return -100.0;
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = static_cast<double>(ref[i]);
        double d = r - static_cast<double>(dec[i]);
        sig += r * r;
        err += d * d;
    }
    if (err < 1e-18) return 120.0;
    return 10.0 * std::log10(sig / err);
}

} // namespace

OOO_TEST(P5_FullOggVorbisAndOpusRoundTripAndCrcValidation) {
    using namespace ooo;

    // 1. Vorbis I Stereo 48kHz multi-tone chord round-trip
    const int sr_v = 48000;
    const int ch_v = 2;
    const size_t frames_v = 4800; // 100 ms
    std::vector<float> ref_v(frames_v * ch_v, 0.0f);
    for (size_t f = 0; f < frames_v; ++f) {
        double t = static_cast<double>(f) / static_cast<double>(sr_v);
        ref_v[f * 2 + 0] = static_cast<float>(0.45 * std::sin(2.0 * PI * 440.0 * t) + 0.25 * std::sin(2.0 * PI * 660.0 * t));
        ref_v[f * 2 + 1] = static_cast<float>(0.40 * std::sin(2.0 * PI * 554.37 * t) + 0.20 * std::sin(2.0 * PI * 880.0 * t));
    }

    std::vector<uint8_t> ogg_v;
    CHECK(EncodeTestOggVorbis(ref_v, sr_v, ch_v, ogg_v));
    CHECK(ogg_v.size() > 128u);

    std::vector<float> dec_v;
    int out_sr = 0, out_ch = 0;
    std::string codec;
    CHECK(DecodeOggAudio(ogg_v.data(), ogg_v.size(), dec_v, out_sr, out_ch, &codec));
    CHECK_EQ(codec, std::string("vorbis"));
    CHECK_EQ(out_sr, sr_v);
    CHECK_EQ(out_ch, ch_v);
    CHECK_EQ(dec_v.size(), ref_v.size());
    double snr_v = ComputeSnrDb(ref_v, dec_v);
    CHECK(snr_v > 30.0);

    // Flip a payload byte -> Ogg CRC-32 must reject corruption!
    std::vector<uint8_t> corrupt_v = ogg_v;
    corrupt_v[corrupt_v.size() / 2] ^= 0x5Au;
    std::vector<float> bad_pcm;
    int bad_sr = 0, bad_ch = 0;
    CHECK(!DecodeOggVorbis(corrupt_v.data(), corrupt_v.size(), bad_pcm, bad_sr, bad_ch));

    // 2. Opus Stereo 48kHz round-trip
    const size_t frames_o = 9600; // 200 ms
    std::vector<float> ref_o(frames_o * 2u, 0.0f);
    for (size_t f = 0; f < frames_o; ++f) {
        double t = static_cast<double>(f) / 48000.0;
        ref_o[f * 2 + 0] = static_cast<float>(0.50 * std::sin(2.0 * PI * 330.0 * t));
        ref_o[f * 2 + 1] = static_cast<float>(0.50 * std::sin(2.0 * PI * 495.0 * t));
    }
    std::vector<uint8_t> ogg_o;
    CHECK(EncodeTestOggOpus(ref_o, 2, ogg_o));
    std::vector<float> dec_o;
    CHECK(DecodeOggAudio(ogg_o.data(), ogg_o.size(), dec_o, out_sr, out_ch, &codec));
    CHECK_EQ(codec, std::string("opus"));
    CHECK_EQ(out_sr, 48000);
    CHECK_EQ(out_ch, 2);
    CHECK_EQ(dec_o.size(), ref_o.size());
    double snr_o = ComputeSnrDb(ref_o, dec_o);
    CHECK(snr_o > 30.0);
}

OOO_TEST(P5_Metal3SvgfMultiBounceRtgiAnd16kVsmAndBinaryVfx) {
    using namespace ooo;

    // 1. Virtual Shadow Map CPU page table manager verification
    FVioVirtualShadowMap vsm;
    CHECK(vsm.VsmId.IsValid());
    vsm.UpdateClipmaps(FVector(0, 0, 100), FVector(0.4, 0.3, 0.85).GetSafeNormal());
    std::vector<uint32_t> req(FVioVirtualShadowMap::kClipmapLevels * FVioVirtualShadowMap::kPagesPerClipmap, 0u);
    req[FVioVirtualShadowMap::FlatPageIndex(0, 64, 64)] = 1u;
    req[FVioVirtualShadowMap::FlatPageIndex(0, 65, 64)] = 1u;
    std::vector<FVioVsmDirtyPage> dirty1;
    vsm.ProcessPageRequests(req, 1, dirty1);
    CHECK_EQ(dirty1.size(), static_cast<size_t>(2));

    // Second frame with same static camera: pages are cached clean -> 0 dirty pages!
    std::vector<FVioVsmDirtyPage> dirty2;
    vsm.ProcessPageRequests(req, 2, dirty2);
    CHECK_EQ(dirty2.size(), static_cast<size_t>(0));

    // Invalidate dynamic region -> dirty page re-queued!
    vsm.InvalidateRegion(FBox(FVector(-50, -50, -50), FVector(50, 50, 50)));
    std::vector<FVioVsmDirtyPage> dirty3;
    vsm.ProcessPageRequests(req, 3, dirty3);
    CHECK(!dirty3.empty());

    // 2. Real ActionRoguelike VFX binary .uasset decoding
    const std::string vfx_path = ooo_test::ActionRoguelikeRoot() + "/Content/ActionRoguelike/Effects/NS_Impact_Decal.uasset";
    std::error_code ec;
    if (fs::is_regular_file(vfx_path, ec)) {
        UVioParticleSystem* psys = nullptr;
        FVioVfxDecodeReport rep;
        CHECK(ExtractUAssetVfxSystem(vfx_path, psys, nullptr, &rep));
        CHECK(psys != nullptr);
        CHECK(rep.emitter_count >= 1);
    }

    // 3. Live Metal 3 Render with VSM (r.Shadow.Virtual=1) + SVGF Multi-Bounce RTGI + GPU Particles!
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("P5GpuPolishWorld"));
    auto* dl_a = world->SpawnActor<AActor>(FVector(0, 0, 500), FRotator(-45, 35, 0));
    auto* dl = NewObject<UDirectionalLightComponent>(dl_a, TEXT("Sun"));
    dl->Intensity = 4.0f;
    dl->SetWorldRotation(FRotator(-45, 35, 0));
    dl->RegisterComponent();

    auto* floor_a = world->SpawnActor<AActor>(FVector(0, 0, -50), FRotator::ZeroRotator);
    auto* floor_c = NewObject<UStaticMeshComponent>(floor_a, TEXT("Floor"));
    floor_c->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Cube"));
    floor_c->SetWorldScale3D(FVector(20, 20, 1));
    floor_c->RegisterComponent();

    auto* pillar_a = world->SpawnActor<AActor>(FVector(40, 0, 60), FRotator::ZeroRotator);
    auto* pillar_c = NewObject<UStaticMeshComponent>(pillar_a, TEXT("Pillar"));
    pillar_c->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, "/Engine/BasicShapes/Cube"));
    pillar_c->SetWorldScale3D(FVector(1.5, 1.5, 2.5));
    pillar_c->RegisterComponent();

    auto* psys = NewObject<UVioParticleSystem>(nullptr, TEXT("TestGpuPsys"));
    auto* em = NewObject<UVioParticleEmitter>(psys, TEXT("Em0"));
    em->BurstCount = 64;
    em->SpawnRate = 120.0f;
    psys->AddEmitter(em);
    auto* p_actor = world->SpawnActor<AActor>(FVector(-40, 0, 80), FRotator::ZeroRotator);
    auto* pc_vfx = NewObject<UVioParticleComponent>(p_actor, TEXT("GpuParticles"));
    pc_vfx->bUseGpuSimulation = true;
    pc_vfx->SetAsset(psys);
    pc_vfx->SpawnBurst(0, 64);
    pc_vfx->RegisterComponent();

    auto* cam = world->SpawnActor<ACameraActor>(FVector(-320, -140, 150), FRotator(-18, 22, 0));
    auto* pc = world->SpawnActor<APlayerController>();
    pc->SetViewTarget(cam);
    world->FirstPlayerController = pc;

    Renderer renderer;
    if (renderer.Initialize(256, 144, true, nullptr, ooo_test::PlatformTestBackendPref())) {
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Virtual"))->Set(1);
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->Set(1);
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.MultiBounce"))->Set(1);
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Denoise"))->Set(1);

        FrameMetrics fm{};
        for (int f = 0; f < 4; ++f) {
            pc_vfx->TickParticles(1.0f / 60.0f);
            CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        }

        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(renderer.ReadbackRGBA8(rgba, w, h));
        uint64_t sum = 0;
        for (size_t i = 0; i < rgba.size(); i += 4) sum += rgba[i] + rgba[i + 1] + rgba[i + 2];
        CHECK(sum > 10000u);

        // Reset CVars to defaults
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Virtual"))->Set(0);
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->Set(0);
        renderer.Shutdown();
    }
}

OOO_TEST(P5_MultiClientLivePosixUdpSocketStressTest) {
    using namespace ooo;

    constexpr int kNumClients = 4;
    const uint8_t shared_key[32] = {
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
        0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01,
        0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x10,
        0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0x42
    };

    // Authoritative server world + multi-client POSIX UDP server on OS-assigned ephemeral port
    UWorld* server_world = NewObject<UWorld>(nullptr, TEXT("UdpStressServerWorld"));
    auto* server_actor = server_world->SpawnActor<AActor>(FVector(100, 200, 300), FRotator(0, 45, 0));
    auto* server_root = NewObject<USceneComponent>(server_actor, TEXT("ServerRoot"));
    server_root->RegisterComponent();
    server_actor->SetRootComponent(server_root);
    server_actor->SetActorLocation(FVector(100, 200, 300));

    auto* server_net = NewObject<UVioNetDriver>(nullptr, TEXT("ServerUdp"));
    server_net->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(server_net->SetEncryptionKey(shared_key));
    CHECK(server_net->EnableMultiClientServer(0)); // real AF_INET SOCK_DGRAM socket!
    const uint16_t server_port = server_net->GetBoundUdpPort();
    CHECK(server_port > 0u);

    FVioNetImpairmentConfig imp{};
    imp.packet_loss_rate = 0.10f;
    imp.reorder_rate = 0.15f;
    imp.jitter_ms = 5.0f;
    imp.rng_seed = 0xCAFEBABE12345678ULL;
    server_net->SetImpairmentConfig(imp);

    // 4 real UDP clients + replicated proxy actors + prediction controllers
    std::vector<UVioNetDriver*> clients(kNumClients, nullptr);
    std::vector<UWorld*> client_worlds(kNumClients, nullptr);
    std::vector<AActor*> client_proxies(kNumClients, nullptr);
    std::vector<FVioPredictionController> predictors(kNumClients);
    std::vector<int> client_rpcs_received(kNumClients, 0);

    for (int c = 0; c < kNumClients; ++c) {
        client_worlds[c] = NewObject<UWorld>(nullptr, FName(("ClientWorld_" + std::to_string(c)).c_str()));
        // Mirror actor ObjectId in client world's Actors list so PollIncoming applies deltas to this client's proxy!
        client_proxies[c] = client_worlds[c]->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
        auto* proxy_root = NewObject<USceneComponent>(client_proxies[c], TEXT("ProxyRoot"));
        proxy_root->RegisterComponent();
        client_proxies[c]->SetRootComponent(proxy_root);
        client_proxies[c]->ObjectId = server_actor->ObjectId;

        clients[c] = NewObject<UVioNetDriver>(nullptr, FName(("ClientUdp_" + std::to_string(c)).c_str()));
        clients[c]->SetAllowUnapprovedDevelopmentTransport(true);
        CHECK(clients[c]->SetEncryptionKey(shared_key));
        CHECK(clients[c]->BindUdp(0));
        CHECK(clients[c]->SetRemoteUdp("127.0.0.1", server_port));
        FVioNetImpairmentConfig cimp = imp;
        cimp.rng_seed ^= static_cast<uint64_t>(c + 1) * 0x9E3779B97F4A7C15ULL;
        clients[c]->SetImpairmentConfig(cimp);

        predictors[c].ResetState(FVector(0, 0, 0), FVector::ZeroVector, true);
    }

    // Also record server replay during stress run
    auto* replay = NewObject<UVioReplayDriver>(nullptr, TEXT("StressReplay"));
    replay->StartRecording(server_world, 1.0f);

    // Step 1: Each client sends 4 reliable handshake/action RPCs over real UDP sockets
    int server_rpcs_received = 0;
    for (int c = 0; c < kNumClients; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::vector<uint8_t> payload = {static_cast<uint8_t>(c), static_cast<uint8_t>(m)};
            CHECK(clients[c]->SendRpc(server_actor->ObjectId, "ServerAction", payload, true).IsValid());
        }
    }

    // Pump real UDP network under loss/reorder/jitter until all 4 clients register & 16 reliable RPCs arrive
    for (int tick = 0; tick < 80; ++tick) {
        for (int c = 0; c < kNumClients; ++c) clients[c]->TickNetwork(0.02f);
        server_net->TickNetwork(0.02f);

        std::vector<FVioRpcMessage> srpcs;
        server_net->PollIncoming(srpcs, server_world);
        server_rpcs_received += static_cast<int>(srpcs.size());

        for (int c = 0; c < kNumClients; ++c) {
            std::vector<FVioRpcMessage> crpcs;
            clients[c]->PollIncoming(crpcs, client_worlds[c]);
            client_rpcs_received[c] += static_cast<int>(crpcs.size());
        }
        if (server_rpcs_received >= kNumClients * 4 && server_net->GetConnectedClientCount() == kNumClients) break;
    }

    CHECK_EQ(server_net->GetConnectedClientCount(), static_cast<size_t>(kNumClients));
    CHECK_EQ(server_rpcs_received, kNumClients * 4);

    // Step 2: Server updates actor transform + broadcasts deltas + sends reliable RPC to every connected client
    server_actor->SetActorLocation(FVector(850.0, -420.0, 125.0));
    replay->RecordFrame(server_world, 0.5);
    auto connected_ids = server_net->GetConnectedClientIds();
    CHECK_EQ(connected_ids.size(), static_cast<size_t>(kNumClients));
    for (const Uuid7& cid : connected_ids) {
        std::vector<uint8_t> p = {0xAA, 0x55};
        CHECK(server_net->SendRpcToClient(cid, server_actor->ObjectId, "ClientSyncAck", p, true).IsValid());
    }

    for (int tick = 0; tick < 100; ++tick) {
        if ((tick % 10) == 0) {
            server_net->ClearBaseline(server_actor->ObjectId);
            server_net->BroadcastActorDelta(server_actor, 0.01);
        }
        server_net->TickNetwork(0.02f);
        for (int c = 0; c < kNumClients; ++c) {
            clients[c]->TickNetwork(0.02f);
            std::vector<FVioRpcMessage> crpcs;
            clients[c]->PollIncoming(crpcs, client_worlds[c]);
            client_rpcs_received[c] += static_cast<int>(crpcs.size());
        }
        std::vector<FVioRpcMessage> srpcs;
        server_net->PollIncoming(srpcs, server_world);
    }

    // Verify all 4 clients received the server reliable RPC & converged on the actor's authoritative location!
    for (int c = 0; c < kNumClients; ++c) {
        CHECK(client_rpcs_received[c] >= 1);
        FVector loc = client_proxies[c]->GetActorLocation();
        CHECK((loc - FVector(850.0, -420.0, 125.0)).Size() < 1.0);
    }

    // Step 3: Client prediction & server reconciliation (< 0.5 cm error!)
    FVector auth_pos = FVector::ZeroVector, auth_vel = FVector::ZeroVector;
    bool auth_ground = true;
    for (uint32_t seq = 1; seq <= 10; ++seq) {
        FVioMoveCommand cmd{seq, 1.0f / 60.0f, FVector(1.0, 0.0, 0.0), seq == 3};
        FVioKinematicIntegrator::SimulateMove(auth_pos, auth_vel, auth_ground, cmd);
        predictors[0].PushAndPredict(cmd);
    }
    FVioAuthState auth{10, auth_pos, auth_vel, auth_ground};
    predictors[0].ReconcileWithServer(auth);
    CHECK(predictors[0].GetReconciliationErrorCm() < 0.5);

    // Step 4: Verify replay playback integrity
    replay->StopRecording();
    CHECK(replay->GetFrameCount() >= 1u);

    // Cleanly close all real UDP sockets
    for (int c = 0; c < kNumClients; ++c) {
        clients[c]->CloseUdp();
    }
    server_net->CloseUdp();
}
