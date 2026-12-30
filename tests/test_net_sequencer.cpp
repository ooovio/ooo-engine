#include "test_framework.h"
#include "ooovio/vio_net.h"
#include "ooovio/vio_sequencer.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace {

class AReplicatedTestActor : public AActor {
    OOOVIO_DECLARE_CLASS(AReplicatedTestActor, AActor, VioNetTest)
public:
    float Health = 100.0f;
    int32 Ammo = 30;
    bool bShieldActive = false;
    FString Callsign = TEXT("Alpha");
    FVector Velocity = FVector::ZeroVector;

    AReplicatedTestActor() {
        auto* root = NewObject<USceneComponent>(this);
        SetRootComponent(root);
    }

    static void RegisterReflectedProperties(const AReplicatedTestActor* sample) {
        static bool bRegistered = false;
        if (bRegistered) return;
        bRegistered = true;

        UClass* cls = StaticClass();
        const auto* base = reinterpret_cast<const uint8*>(sample);
        auto off = [base](const void* member) -> size_t {
            return static_cast<size_t>(reinterpret_cast<const uint8*>(member) - base);
        };

        cls->AddProperty(FName(TEXT("Health")), EPropertyType::Float, off(&sample->Health), sizeof(float), "float");
        cls->AddProperty(FName(TEXT("Ammo")), EPropertyType::Int32, off(&sample->Ammo), sizeof(int32), "int32");
        cls->AddProperty(FName(TEXT("bShieldActive")), EPropertyType::Bool, off(&sample->bShieldActive), sizeof(bool), "bool");
        cls->AddProperty(FName(TEXT("Callsign")), EPropertyType::FString, off(&sample->Callsign), sizeof(FString), "FString");
        cls->AddProperty(FName(TEXT("Velocity")), EPropertyType::FVector, off(&sample->Velocity), sizeof(FVector), "FVector");
    }
};

} // namespace

OOOVIO_TEST(vionet_bitstream_delta_replication_and_rpc) {
    // 1. Bit-level packing round-trip across all supported primitives
    FNetBitWriter writer;
    const ooovio::Uuid7 sample_uuid = ooovio::Uuid7::New();
    const FVector sample_vec(123.45, -678.90, 42.12);
    const FRotator sample_rot(15.25, -110.5, 45.75);
    const std::string sample_str = "ooovio-vionet-payload";

    writer.WriteBool(true);
    writer.WriteBool(false);
    writer.WriteBits(5u, 3);       // 3-bit value
    writer.WriteBits(19u, 5);      // 5-bit value
    writer.WriteBits(4093u, 13);   // 13-bit value
    writer.WriteInt32(-987654321);
    writer.WriteFloat(3.1415925f);
    writer.WriteDouble(2.718281828459045);
    writer.WriteVector(sample_vec, 0.01);
    writer.WriteRotator(sample_rot, 16);
    writer.WriteString(sample_str);
    writer.WriteUuid(sample_uuid);

    // Quantized vector should be substantially smaller than 3 raw doubles (192 bits)
    FNetBitWriter vec_only_writer;
    vec_only_writer.WriteVector(sample_vec, 0.01);
    CHECK(vec_only_writer.GetNumBits() < 100u);

    FNetBitReader reader(writer.GetBuffer(), writer.GetNumBits());
    CHECK_EQ(reader.ReadBool(), true);
    CHECK_EQ(reader.ReadBool(), false);
    CHECK_EQ(reader.ReadBits(3), 5u);
    CHECK_EQ(reader.ReadBits(5), 19u);
    CHECK_EQ(reader.ReadBits(13), 4093u);
    CHECK_EQ(reader.ReadInt32(), -987654321);
    CHECK_NEAR(reader.ReadFloat(), 3.1415925f, 1e-6);
    CHECK_NEAR(reader.ReadDouble(), 2.718281828459045, 1e-12);

    const FVector out_vec = reader.ReadVector(0.01);
    CHECK_NEAR(out_vec.X, sample_vec.X, 0.015);
    CHECK_NEAR(out_vec.Y, sample_vec.Y, 0.015);
    CHECK_NEAR(out_vec.Z, sample_vec.Z, 0.015);

    const FRotator out_rot = reader.ReadRotator(16);
    CHECK_NEAR(FMath::FindDeltaAngleDegrees(out_rot.Pitch, sample_rot.Pitch), 0.0, 0.02);
    CHECK_NEAR(FMath::FindDeltaAngleDegrees(out_rot.Yaw, sample_rot.Yaw), 0.0, 0.02);
    CHECK_NEAR(FMath::FindDeltaAngleDegrees(out_rot.Roll, sample_rot.Roll), 0.0, 0.02);

    CHECK_EQ(reader.ReadString(), sample_str);
    CHECK(reader.ReadUuid() == sample_uuid);
    CHECK(!reader.HasError());
    CHECK(reader.AtEnd());

    // 2. Reflected property + transform delta replication
    UWorld* world = NewObject<UWorld>();
    auto* server_actor = world->SpawnActor<AReplicatedTestActor>();
    auto* client_actor = world->SpawnActor<AReplicatedTestActor>();
    AReplicatedTestActor::RegisterReflectedProperties(server_actor);

    server_actor->Health = 87.5f;
    server_actor->Ammo = 24;
    server_actor->bShieldActive = true;
    server_actor->Callsign = TEXT("Falcon7");
    server_actor->Velocity = FVector(10.0, -20.5, 3.25);
    server_actor->SetActorLocationAndRotation(FVector(500.0, -250.0, 120.0), FRotator(10.0, 90.0, 0.0));
    server_actor->SetActorScale3D(FVector(1.5, 1.5, 1.5));

    auto* server_driver = NewObject<UVioNetDriver>();
    auto* client_driver = NewObject<UVioNetDriver>();

    // Initial full snapshot
    FNetBitWriter initial_w;
    CHECK(server_driver->ReplicateActorDelta(server_actor, initial_w));
    const size_t initial_bits = initial_w.GetNumBits();
    CHECK(initial_bits > 0u);
    CHECK_EQ(server_driver->GetLastReplicatedPropertyCount(), 5u);

    FNetBitReader initial_r(initial_w.GetBuffer(), initial_bits);
    CHECK(client_driver->ApplyActorDelta(client_actor, initial_r));
    CHECK_NEAR(client_actor->Health, 87.5f, 1e-5);
    CHECK_EQ(client_actor->Ammo, 24);
    CHECK_EQ(client_actor->bShieldActive, true);
    CHECK_EQ(client_actor->Callsign.Std(), std::string("Falcon7"));
    CHECK_NEAR(client_actor->Velocity.X, 10.0, 0.02);
    CHECK_NEAR(client_actor->Velocity.Y, -20.5, 0.02);
    CHECK_NEAR(client_actor->Velocity.Z, 3.25, 0.02);
    CHECK_NEAR(client_actor->GetActorLocation().X, 500.0, 0.02);
    CHECK_NEAR(client_actor->GetActorLocation().Y, -250.0, 0.02);
    CHECK_NEAR(client_actor->GetActorLocation().Z, 120.0, 0.02);
    CHECK_NEAR(FMath::FindDeltaAngleDegrees(client_actor->GetActorRotation().Yaw, 90.0), 0.0, 0.05);
    CHECK_NEAR(client_actor->GetActorTransform().GetScale3D().X, 1.5, 0.02);

    // No changes -> zero bits written, returns false
    FNetBitWriter noop_w;
    CHECK(!server_driver->ReplicateActorDelta(server_actor, noop_w));
    CHECK_EQ(noop_w.GetNumBits(), 0u);

    // Mutate ONLY Ammo -> only 1 property serialized, much smaller than full snapshot
    server_actor->Ammo = 19;
    FNetBitWriter delta_w;
    CHECK(server_driver->ReplicateActorDelta(server_actor, delta_w));
    CHECK_EQ(server_driver->GetLastReplicatedPropertyCount(), 1u);
    CHECK(delta_w.GetNumBits() < initial_bits);

    FNetBitReader delta_r(delta_w.GetBuffer(), delta_w.GetNumBits());
    CHECK(client_driver->ApplyActorDelta(client_actor, delta_r));
    CHECK_EQ(client_actor->Ammo, 19);
    CHECK_NEAR(client_actor->Health, 87.5f, 1e-5);
    CHECK_EQ(client_actor->Callsign.Std(), std::string("Falcon7"));

    // Mutate ONLY actor location -> transform-only delta (0 properties serialized)
    server_actor->SetActorLocation(FVector(512.25, -240.0, 125.5));
    FNetBitWriter xform_w;
    CHECK(server_driver->ReplicateActorDelta(server_actor, xform_w));
    CHECK_EQ(server_driver->GetLastReplicatedPropertyCount(), 0u);

    FNetBitReader xform_r(xform_w.GetBuffer(), xform_w.GetNumBits());
    CHECK(client_driver->ApplyActorDelta(client_actor, xform_r));
    CHECK_NEAR(client_actor->GetActorLocation().X, 512.25, 0.02);
    CHECK_NEAR(client_actor->GetActorLocation().Y, -240.0, 0.02);
    CHECK_NEAR(client_actor->GetActorLocation().Z, 125.5, 0.02);

    // 3. Reliable & unreliable RPC delivery over loopback peering
    server_driver->ConnectLoopback(client_driver);

    const std::vector<uint8_t> fire_payload = {0xDE, 0xAD, 0xBE, 0xEF, 0x42};
    const ooovio::Uuid7 rpc1_id = server_driver->SendRpc(client_actor->ObjectId, "ServerFireWeapon", fire_payload, true);
    CHECK(rpc1_id.IsValid());
    CHECK_EQ((rpc1_id.raw.bytes[6] >> 4), 7); // RFC 9562 UUIDv7 version nibble
    CHECK_EQ(server_driver->GetPendingReliableCount(), 1u);

    const std::vector<uint8_t> ping_payload = {0x01, 0x02};
    const ooovio::Uuid7 rpc2_id = server_driver->SendRpc(client_actor->ObjectId, "HeartbeatPing", ping_payload, false);
    CHECK(rpc2_id.IsValid());

    std::vector<FVioRpcMessage> received;
    const size_t rx_count = client_driver->PollIncoming(received, world);
    CHECK_EQ(rx_count, 2u);
    CHECK_EQ(received.size(), 2u);

    CHECK(received[0].rpc_id == rpc1_id);
    CHECK(received[0].target_object_id == client_actor->ObjectId);
    CHECK_EQ(received[0].function_name, std::string("ServerFireWeapon"));
    CHECK_EQ(received[0].reliable, true);
    CHECK_EQ(received[0].payload.size(), fire_payload.size());
    CHECK_EQ(received[0].payload[0], 0xDE);
    CHECK_EQ(received[0].payload[4], 0x42);

    CHECK(received[1].rpc_id == rpc2_id);
    CHECK_EQ(received[1].function_name, std::string("HeartbeatPing"));
    CHECK_EQ(received[1].reliable, false);
    CHECK_EQ(received[1].payload.size(), 2u);

    // Client auto-sent ACK upon receiving reliable RPC; polling server clears pending reliable queue
    std::vector<FVioRpcMessage> server_rx;
    server_driver->PollIncoming(server_rx, world);
    CHECK_EQ(server_driver->GetPendingReliableCount(), 0u);
    CHECK(client_driver->GetRemoteAck() >= 2u);

    // Cleanup
    server_driver->DisconnectLoopback();
    delete server_driver;
    delete client_driver;
    delete world;
}

OOOVIO_TEST(viosequencer_cubic_hermite_camera_and_events) {
    UWorld* world = NewObject<UWorld>();

    // Spawn an actor with a root scene component and a camera actor
    auto* mover = world->SpawnActor<AActor>();
    auto* mover_root = NewObject<USceneComponent>(mover);
    mover->SetRootComponent(mover_root);

    auto* camera = world->SpawnActor<ACameraActor>();
    CHECK(camera->GetCameraComponent() != nullptr);

    auto* seq = NewObject<UVioLevelSequence>();
    CHECK(seq->SequenceId.IsValid());

    // Actor transform track: Cubic Hermite from (0,0,0) -> (100,0,0) over [0, 1], then to (100,200,50) over [1, 2]
    seq->AddTransformKey(mover->ObjectId, FVioTransformKey{
        0.0, FVector(0.0, 0.0, 0.0), FRotator(0.0, 0.0, 0.0), FVector(1.0, 1.0, 1.0), EVioInterpMode::CubicHermite
    });
    seq->AddTransformKey(mover->ObjectId, FVioTransformKey{
        1.0, FVector(100.0, 0.0, 0.0), FRotator(0.0, 90.0, 0.0), FVector(2.0, 2.0, 2.0), EVioInterpMode::CubicHermite
    });
    seq->AddTransformKey(mover->ObjectId, FVioTransformKey{
        2.0, FVector(100.0, 200.0, 50.0), FRotator(0.0, 180.0, 0.0), FVector(1.0, 1.0, 1.0), EVioInterpMode::CubicHermite
    });

    // Camera transform + FOV track (Cubic Hermite with explicit tangents)
    seq->AddTransformKey(camera->ObjectId, FVioTransformKey{
        0.0, FVector(-300.0, 0.0, 100.0), FRotator(0.0, 0.0, 0.0), FVector(1.0, 1.0, 1.0), EVioInterpMode::CubicHermite
    });
    seq->AddTransformKey(camera->ObjectId, FVioTransformKey{
        2.0, FVector(-100.0, 0.0, 200.0), FRotator(-15.0, 0.0, 0.0), FVector(1.0, 1.0, 1.0), EVioInterpMode::CubicHermite
    });

    seq->AddFovKey(camera->ObjectId, FVioFloatKey{0.0, 90.0f, 0.0f, 0.0f, EVioInterpMode::CubicHermite});
    seq->AddFovKey(camera->ObjectId, FVioFloatKey{1.0, 45.0f, 0.0f, 0.0f, EVioInterpMode::CubicHermite});
    seq->AddFovKey(camera->ObjectId, FVioFloatKey{2.0, 75.0f, 0.0f, 0.0f, EVioInterpMode::CubicHermite});

    // Sequencer events
    seq->AddEventKey(0.5, "ShotMidpoint");
    seq->AddEventKey(1.5, "CameraPullback");
    seq->AddEventKey(2.0, "SequenceFinished");

    CHECK_NEAR(seq->DurationSeconds, 2.0, 1e-9);

    auto* player = NewObject<UVioSequencePlayer>();
    player->SetSequence(seq);
    player->SetWorld(world);

    std::vector<std::pair<std::string, double>> fired_events;
    player->OnEvent = [&](const std::string& name, double t) {
        fired_events.emplace_back(name, t);
    };

    // Start playback and advance to t = 0.25s
    player->Play();
    CHECK(player->IsPlaying());
    player->Tick(0.25f);
    CHECK_NEAR(player->GetPlaybackPosition(), 0.25, 1e-6);

    // At u = 0.25 with zero endpoint tangents on FOV [90 -> 45]:
    // h01(0.25) = 3*(0.25)^2 - 2*(0.25)^3 = 5/32 = 0.15625 (distinct from linear 0.25!)
    const float expected_fov_025 = 90.0f + (45.0f - 90.0f) * 0.15625f;
    CHECK_NEAR(camera->GetCameraComponent()->FieldOfView, expected_fov_025, 1e-4);

    // Camera X at u = 0.125 (0.25 / 2.0) with 2 keys -> smooth Hermite h01(0.125) = 3/64 - 2/512 = 11/256
    const double cam_alpha_025 = 3.0 * (0.125 * 0.125) - 2.0 * (0.125 * 0.125 * 0.125);
    CHECK_NEAR(camera->GetActorLocation().X, -300.0 + 200.0 * cam_alpha_025, 1e-4);
    CHECK_EQ(fired_events.size(), 0u);

    // Pause check: ticking while paused should not move playback
    player->Pause();
    player->Tick(0.5f);
    CHECK_NEAR(player->GetPlaybackPosition(), 0.25, 1e-6);

    // Resume and tick to t = 0.50s -> should fire "ShotMidpoint"
    player->Play();
    player->Tick(0.25f);
    CHECK_NEAR(player->GetPlaybackPosition(), 0.5, 1e-6);
    CHECK_NEAR(camera->GetCameraComponent()->FieldOfView, 67.5f, 1e-4);
    CHECK_EQ(fired_events.size(), 1u);
    CHECK_EQ(fired_events[0].first, std::string("ShotMidpoint"));
    CHECK_NEAR(fired_events[0].second, 0.5, 1e-6);

    // Tick to t = 1.0s -> exact waypoint match for mover & camera FOV
    player->Tick(0.5f);
    CHECK_NEAR(mover->GetActorLocation().X, 100.0, 1e-4);
    CHECK_NEAR(mover->GetActorLocation().Y, 0.0, 1e-4);
    CHECK_NEAR(FMath::FindDeltaAngleDegrees(mover->GetActorRotation().Yaw, 90.0), 0.0, 0.05);
    CHECK_NEAR(mover->GetActorTransform().GetScale3D().X, 2.0, 1e-4);
    CHECK_NEAR(camera->GetCameraComponent()->FieldOfView, 45.0f, 1e-4);

    // Tick to t = 2.0s -> fires remaining events and stops (non-looping)
    player->Tick(1.0f);
    CHECK_NEAR(player->GetPlaybackPosition(), 2.0, 1e-6);
    CHECK(!player->IsPlaying());
    CHECK_NEAR(mover->GetActorLocation().Y, 200.0, 1e-4);
    CHECK_NEAR(mover->GetActorLocation().Z, 50.0, 1e-4);
    CHECK_NEAR(camera->GetCameraComponent()->FieldOfView, 75.0f, 1e-4);
    CHECK_EQ(fired_events.size(), 3u);
    CHECK_EQ(fired_events[1].first, std::string("CameraPullback"));
    CHECK_EQ(fired_events[2].first, std::string("SequenceFinished"));

    // Looping playback test
    fired_events.clear();
    player->SetLooping(true);
    player->Stop();
    CHECK_NEAR(player->GetPlaybackPosition(), 0.0, 1e-6);
    CHECK_NEAR(camera->GetCameraComponent()->FieldOfView, 90.0f, 1e-4);

    player->Play();
    player->Tick(1.0f); // fires ShotMidpoint (0.5)
    CHECK_EQ(fired_events.size(), 1u);
    player->Tick(1.6f); // wraps 1.0 -> 2.0 (fires 1.5, 2.0) then 0.0 -> 0.6 (fires 0.5 again!)
    CHECK(player->IsPlaying());
    CHECK_NEAR(player->GetPlaybackPosition(), 0.6, 1e-5);
    CHECK_EQ(fired_events.size(), 4u);
    CHECK_EQ(fired_events[0].first, std::string("ShotMidpoint"));
    CHECK_EQ(fired_events[1].first, std::string("CameraPullback"));
    CHECK_EQ(fired_events[2].first, std::string("SequenceFinished"));
    CHECK_EQ(fired_events[3].first, std::string("ShotMidpoint"));

    // Verify camera FOV at wrapped t = 0.6 matches SetPlaybackPosition(0.6)
    const float looped_fov = camera->GetCameraComponent()->FieldOfView;
    const float expected_fov_06 = UVioLevelSequence::EvaluateFloatKeys(seq->FovTracks[camera->ObjectId].Keys, 0.6);
    CHECK_NEAR(looped_fov, expected_fov_06, 1e-4);

    delete player;
    delete seq;
    delete world;
}
