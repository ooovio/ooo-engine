#include "test_framework.h"
#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"
#include "ue/Engine/World.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>

namespace {

class AReplicatedTestHero : public AActor {
    OOO_DECLARE_CLASS(AReplicatedTestHero, AActor, Engine)
public:
    float Health = 100.0f;
    int32 Score = 0;
    bool bShieldActive = false;
    FString Callsign = TEXT("Alpha");
    FVector AimTarget = FVector::ZeroVector;
    // Non-replicated local state (must NOT be overwritten by replication deltas)
    float LocalOnlyCameraShake = 1.25f;

    AReplicatedTestHero() {
        auto* rc = NewObject<USceneComponent>(this, TEXT("HeroRoot"));
        SetRootComponent(rc);
        rc->RegisterComponent();
    }

    static void EnsurePropsRegistered() {
        static bool s_done = false;
        if (s_done) return;
        s_done = true;
        UClass* C = StaticClass();
        ooo::RegisterReflectedProperty<AReplicatedTestHero>(C, "Health", &AReplicatedTestHero::Health, true);
        ooo::RegisterReflectedProperty<AReplicatedTestHero>(C, "Score", &AReplicatedTestHero::Score, true);
        ooo::RegisterReflectedProperty<AReplicatedTestHero>(C, "bShieldActive", &AReplicatedTestHero::bShieldActive, true);
        ooo::RegisterReflectedProperty<AReplicatedTestHero>(C, "Callsign", &AReplicatedTestHero::Callsign, true);
        ooo::RegisterReflectedProperty<AReplicatedTestHero>(C, "AimTarget", &AReplicatedTestHero::AimTarget, true);
        ooo::RegisterReflectedProperty<AReplicatedTestHero>(C, "LocalOnlyCameraShake", &AReplicatedTestHero::LocalOnlyCameraShake, false);
    }
};

} // namespace

OOO_TEST(MultiProc_UPropertyReplicatedEncryptedUdpSync) {
    using namespace ooo;
    AReplicatedTestHero::EnsurePropsRegistered();

    UWorld* server_world = NewObject<UWorld>(nullptr, TEXT("NetServerWorld"));
    UWorld* client_world = NewObject<UWorld>(nullptr, TEXT("NetClientWorld"));

    auto* srv_hero = server_world->SpawnActor<AReplicatedTestHero>(FVector(100.0, 200.0, 50.0), FRotator(0.0, 45.0, 0.0));
    auto* cli_hero = client_world->SpawnActor<AReplicatedTestHero>(FVector::ZeroVector, FRotator::ZeroRotator);
    CHECK(srv_hero != nullptr && cli_hero != nullptr);

    // Bind same replicated UUIDv7 on both server and client actors
    CHECK(UVioNetDriver::SetActorReplicationId(cli_hero, srv_hero->ObjectId));
    CHECK(cli_hero->ObjectId == srv_hero->ObjectId);

    // Mutate authoritative server state + distinct local-only client state
    srv_hero->SetActorLocation(FVector(512.5, -240.25, 88.0));
    srv_hero->Health = 63.5f;
    srv_hero->Score = 4200;
    srv_hero->bShieldActive = true;
    srv_hero->Callsign = TEXT("Vanguard-7");
    srv_hero->AimTarget = FVector(900.0, 120.0, 45.0);
    srv_hero->LocalOnlyCameraShake = 9.99f;

    cli_hero->LocalOnlyCameraShake = 0.42f;

    // Spin up real encrypted UDP Listen Server + UDP Client on ephemeral OS loopback ports
    uint8_t key[32];
    for (uint8_t i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(0xA0u + i);

    auto* server_drv = NewObject<UVioNetDriver>(server_world, TEXT("ListenServer"));
    server_drv->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(server_drv->SetEncryptionKey(key));
    CHECK(server_drv->EnableMultiClientServer(0));
    const uint16_t srv_port = server_drv->GetBoundUdpPort();
    CHECK(srv_port > 0);

    auto* client_drv = NewObject<UVioNetDriver>(client_world, TEXT("UdpClient"));
    client_drv->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(client_drv->SetEncryptionKey(key));
    CHECK(client_drv->BindUdp(0));
    CHECK(client_drv->SetRemoteUdp("127.0.0.1", srv_port));

    // Handshake RPC client -> server so server auto-registers client peer
    std::string hello = "join_match";
    client_drv->SendRpc(srv_hero->ObjectId, "ServerJoin", std::vector<uint8_t>(hello.begin(), hello.end()), true);

    std::vector<FVioRpcMessage> srv_rpcs;
    for (int i = 0; i < 20 && server_drv->GetConnectedClientCount() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        server_drv->TickNetwork(0.016f);
        server_drv->PollIncoming(srv_rpcs, server_world);
    }
    CHECK_EQ(server_drv->GetConnectedClientCount(), size_t(1));
    CHECK(srv_rpcs.size() >= 1u);
    CHECK_EQ(srv_rpcs[0].function_name, std::string("ServerJoin"));

    // Broadcast authoritative hero delta (transform + UPROPERTY(Replicated)) + reliable RPC server -> client
    CHECK(server_drv->BroadcastActorDelta(srv_hero));
    std::string rpc_msg = "damage_confirm:36.5";
    const auto cids = server_drv->GetConnectedClientIds();
    CHECK(server_drv->SendRpcToClient(cids[0], srv_hero->ObjectId, "ClientOnDamage",
                                      std::vector<uint8_t>(rpc_msg.begin(), rpc_msg.end()), true).IsValid());

    std::vector<FVioRpcMessage> cli_rpcs;
    for (int i = 0; i < 20 && cli_rpcs.empty(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        client_drv->TickNetwork(0.016f);
        client_drv->PollIncoming(cli_rpcs, client_world);
    }

    // Verify transform convergence (< 1 cm) + all 5 UPROPERTY(Replicated) fields synced + non-replicated field untouched!
    CHECK((cli_hero->GetActorLocation() - srv_hero->GetActorLocation()).Size() < 1.0);
    CHECK(std::fabs(cli_hero->Health - 63.5f) < 1e-4f);
    CHECK_EQ(cli_hero->Score, 4200);
    CHECK(cli_hero->bShieldActive);
    CHECK_EQ(cli_hero->Callsign.Std(), std::string("Vanguard-7"));
    CHECK((cli_hero->AimTarget - srv_hero->AimTarget).Size() < 1.0);
    CHECK(std::fabs(cli_hero->LocalOnlyCameraShake - 0.42f) < 1e-4f);
    CHECK_EQ(cli_rpcs.size(), size_t(1));
    CHECK_EQ(cli_rpcs[0].function_name, std::string("ClientOnDamage"));

    client_drv->CloseUdp();
    server_drv->CloseUdp();
}

OOO_TEST(MultiProc_AutoProxySpawnAndPredictionConvergence) {
    using namespace ooo;

    UWorld* server_world = NewObject<UWorld>(nullptr, TEXT("AutoProxySrvWorld"));
    UWorld* client_world = NewObject<UWorld>(nullptr, TEXT("AutoProxyCliWorld"));

    auto* srv_actor = server_world->SpawnActor<AActor>(FVector(300.0, -150.0, 25.0), FRotator::ZeroRotator);
    auto* root_sc = NewObject<USceneComponent>(srv_actor, TEXT("Root"));
    srv_actor->SetRootComponent(root_sc);
    root_sc->RegisterComponent();
    srv_actor->SetActorLocation(FVector(300.0, -150.0, 25.0));

    uint8_t key2[32];
    for (uint8_t i = 0; i < 32; ++i) key2[i] = static_cast<uint8_t>(0xB0u + i);
    auto* server_drv = NewObject<UVioNetDriver>(server_world, TEXT("SrvDrv"));
    server_drv->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(server_drv->SetEncryptionKey(key2));
    CHECK(server_drv->EnableMultiClientServer(0));
    auto* client_drv = NewObject<UVioNetDriver>(client_world, TEXT("CliDrv"));
    client_drv->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(client_drv->SetEncryptionKey(key2));
    CHECK(client_drv->BindUdp(0));
    CHECK(client_drv->SetRemoteUdp("127.0.0.1", server_drv->GetBoundUdpPort()));

    client_drv->SendRpc(client_drv->DriverId, "__vio_hello", {'h','i'}, true);
    std::vector<FVioRpcMessage> rpcs;
    for (int i = 0; i < 20 && server_drv->GetConnectedClientCount() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        server_drv->PollIncoming(rpcs, server_world);
    }
    CHECK_EQ(server_drv->GetConnectedClientCount(), size_t(1));

    // Client starts with 0 actors; server broadcasts srv_actor -> client auto-spawns proxy with matching UUIDv7
    CHECK_EQ(client_world->Actors.Num(), 0);
    CHECK(server_drv->BroadcastActorDelta(srv_actor));

    for (int i = 0; i < 20 && client_world->Actors.Num() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        client_drv->PollIncoming(rpcs, client_world);
    }
    CHECK_EQ(client_world->Actors.Num(), 1);
    AActor* proxy = client_world->Actors[0];
    CHECK(proxy != nullptr);
    CHECK(proxy->ObjectId == srv_actor->ObjectId);
    CHECK((proxy->GetActorLocation() - FVector(300.0, -150.0, 25.0)).Size() < 1.0);

    // Simulate client prediction + server movement reconciliation across 5 ticks (< 2 cm error)
    FVioPredictionController pred_ctrl;
    pred_ctrl.ResetState(FVector(300.0, -150.0, 25.0), FVector::ZeroVector, true);
    FVector srv_pos(300.0, -150.0, 25.0);
    FVector srv_vel = FVector::ZeroVector;
    bool srv_grounded = true;
    for (uint32_t tick = 1; tick <= 5; ++tick) {
        FVioMoveCommand cmd{};
        cmd.seq = tick;
        cmd.dt = 0.05f;
        cmd.move_input = FVector(1.0, 0.0, 0.0);
        pred_ctrl.PushAndPredict(cmd);
        FVioKinematicIntegrator::SimulateMove(srv_pos, srv_vel, srv_grounded, cmd, pred_ctrl.GetConfig());
        srv_actor->SetActorLocation(srv_pos);
        server_drv->BroadcastActorDelta(srv_actor);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        client_drv->PollIncoming(rpcs, client_world);
    }
    FVioAuthState auth{};
    auth.ack_seq = 5;
    auth.position = proxy->GetActorLocation();
    auth.velocity = srv_vel;
    auth.grounded = srv_grounded;
    pred_ctrl.ReconcileWithServer(auth);
    CHECK(pred_ctrl.GetReconciliationErrorCm() < 2.0);
    CHECK((proxy->GetActorLocation() - srv_pos).Size() < 1.0);

    client_drv->CloseUdp();
    server_drv->CloseUdp();
}
