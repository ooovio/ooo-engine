#include "test_framework.h"

#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"
#include "ooo/vio_net_replay.h"
#include "../src/third_party/monocypher/monocypher.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Actor.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#ifdef RegisterClass
#undef RegisterClass
#endif
using test_socket_t = SOCKET;
using test_socklen_t = int;
static constexpr test_socket_t kInvalidTestSock = INVALID_SOCKET;
static inline void TestCloseSock(test_socket_t fd) { ::closesocket(fd); }
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using test_socket_t = int;
using test_socklen_t = socklen_t;
static constexpr test_socket_t kInvalidTestSock = -1;
static inline void TestCloseSock(test_socket_t fd) { ::close(fd); }
#endif

namespace {

using namespace ooo;

std::vector<uint8_t> HexToBytesI1(const char* hex) {
    const size_t n = std::strlen(hex);
    std::vector<uint8_t> out;
    out.reserve(n / 2u);
    auto nib = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(10 + (c - 'a'));
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(10 + (c - 'A'));
        return 0;
    };
    for (size_t i = 0; i + 1u < n; i += 2u) {
        out.push_back(static_cast<uint8_t>((nib(hex[i]) << 4u) | nib(hex[i + 1u])));
    }
    return out;
}

} // namespace

// ============================================================================
// 1. Audited Monocypher 4.0.3 RFC 8439 ChaCha20-Poly1305 & RFC 7748 X25519 KATs
// ============================================================================
OOO_TEST(Issue1_MonocypherRfc8439AndX25519KnownAnswers) {
    // RFC 8439 Section 2.8.2 AEAD test vector
    const auto key = HexToBytesI1(
        "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
    const auto nonce = HexToBytesI1("070000004041424344454647");
    const auto aad = HexToBytesI1("50515253c0c1c2c3c4c5c6c7");
    const std::string pt_str =
        "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    const auto expected_ct = HexToBytesI1(
        "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6"
        "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36"
        "92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc"
        "3ff4def08e4b7a9de576d26586cec64b6116");
    const auto expected_tag = HexToBytesI1("1ae10b594f09e26a7e902ecbd0600691");

    std::vector<uint8_t> ct(pt_str.size());
    uint8_t tag[16]{};
    crypto_aead_ctx enc_ctx;
    crypto_aead_init_ietf(&enc_ctx, key.data(), nonce.data());
    crypto_aead_write(&enc_ctx, ct.data(), tag, aad.data(), aad.size(),
                      reinterpret_cast<const uint8_t*>(pt_str.data()), pt_str.size());
    crypto_wipe(&enc_ctx, sizeof(enc_ctx));

    CHECK(ct == expected_ct);
    CHECK(std::memcmp(tag, expected_tag.data(), 16) == 0);

    std::vector<uint8_t> dec(pt_str.size());
    crypto_aead_ctx dec_ctx;
    crypto_aead_init_ietf(&dec_ctx, key.data(), nonce.data());
    const int rc = crypto_aead_read(&dec_ctx, dec.data(), tag, aad.data(), aad.size(), ct.data(), ct.size());
    crypto_wipe(&dec_ctx, sizeof(dec_ctx));
    CHECK_EQ(rc, 0);
    CHECK(std::memcmp(dec.data(), pt_str.data(), pt_str.size()) == 0);

    // RFC 7748 Section 6.1 X25519 known-answer vector
    const auto alice_sk = HexToBytesI1("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
    const auto alice_pk_exp = HexToBytesI1("8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a");
    const auto bob_sk = HexToBytesI1("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
    const auto bob_pk_exp = HexToBytesI1("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f");
    const auto shared_exp = HexToBytesI1("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742");

    uint8_t alice_pk[32]{}, bob_pk[32]{}, s1[32]{}, s2[32]{};
    crypto_x25519_public_key(alice_pk, alice_sk.data());
    crypto_x25519_public_key(bob_pk, bob_sk.data());
    CHECK(std::memcmp(alice_pk, alice_pk_exp.data(), 32) == 0);
    CHECK(std::memcmp(bob_pk, bob_pk_exp.data(), 32) == 0);

    CHECK(VioNetCrypto::ComputeX25519SharedSecret(alice_sk.data(), bob_pk, s1));
    CHECK(VioNetCrypto::ComputeX25519SharedSecret(bob_sk.data(), alice_pk, s2));
    CHECK(std::memcmp(s1, shared_exp.data(), 32) == 0);
    CHECK(std::memcmp(s1, s2, 32) == 0);

    // Low-order / all-zero public key must be rejected
    uint8_t zero_pk[32]{};
    uint8_t bad_shared[32]{};
    CHECK(!VioNetCrypto::ComputeX25519SharedSecret(alice_sk.data(), zero_pk, bad_shared));

    // OS CSPRNG produces non-identical random samples
    uint8_t r1[32]{}, r2[32]{};
    CHECK(FillCryptoRandomBytes(r1, sizeof(r1)));
    CHECK(FillCryptoRandomBytes(r2, sizeof(r2)));
    CHECK(std::memcmp(r1, r2, sizeof(r1)) != 0);
}

// ============================================================================
// 2. Directional Key Isolation, Anti-Reflection, AAD Context & Version Checks
// ============================================================================
OOO_TEST(Issue1_DirectionalKeysAntiReflectionAndAadContext) {
    uint8_t key_c2s[VioNetCrypto::kKeyBytes]{};
    uint8_t key_s2c[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < VioNetCrypto::kKeyBytes; ++i) {
        key_c2s[i] = static_cast<uint8_t>(0x11u + i);
        key_s2c[i] = static_cast<uint8_t>(0x81u + i);
    }

    VioNetCrypto c2s_tx(key_c2s, EVioNetCryptoDirection::ClientToServer, 1u);
    VioNetCrypto c2s_rx(key_c2s, EVioNetCryptoDirection::ClientToServer, 1u);
    VioNetCrypto s2c_rx(key_s2c, EVioNetCryptoDirection::ServerToClient, 1u);
    // Even if misconfigured with the same raw key, mismatched direction MUST fail
    VioNetCrypto same_key_wrong_dir(key_c2s, EVioNetCryptoDirection::ServerToClient, 1u);

    const std::string payload = "directional-context-authenticated-frame";
    const std::string aad = "v2|session-01|client-A";
    const std::string wrong_aad = "v2|session-01|client-B";

    std::vector<uint8_t> pkt, out;
    CHECK(c2s_tx.EncryptPacket(reinterpret_cast<const uint8_t*>(payload.data()), payload.size(), pkt,
                               reinterpret_cast<const uint8_t*>(aad.data()), aad.size()));
    CHECK_EQ(pkt.size(), payload.size() + VioNetCrypto::kOverheadBytes);
    CHECK_EQ(pkt[0], VioNetCrypto::kProtocolVersion);
    CHECK_EQ(pkt[1], static_cast<uint8_t>(EVioNetCryptoDirection::ClientToServer));

    // Wrong direction / reflected packet rejected
    CHECK(!s2c_rx.DecryptAndVerifyPacket(pkt.data(), pkt.size(), out, nullptr,
                                         reinterpret_cast<const uint8_t*>(aad.data()), aad.size()));
    CHECK(!same_key_wrong_dir.DecryptAndVerifyPacket(pkt.data(), pkt.size(), out, nullptr,
                                                     reinterpret_cast<const uint8_t*>(aad.data()), aad.size()));

    // Wrong caller AAD rejected without advancing replay window
    CHECK(!c2s_rx.DecryptAndVerifyPacket(pkt.data(), pkt.size(), out, nullptr,
                                         reinterpret_cast<const uint8_t*>(wrong_aad.data()), wrong_aad.size()));

    // Tampered protocol version (downgrade to v1 and v2) rejected
    for (uint8_t bad_v : {uint8_t(1u), uint8_t(2u)}) {
        std::vector<uint8_t> bad_ver = pkt;
        bad_ver[0] = bad_v;
        CHECK(!c2s_rx.DecryptAndVerifyPacket(bad_ver.data(), bad_ver.size(), out, nullptr,
                                             reinterpret_cast<const uint8_t*>(aad.data()), aad.size()));
    }

    // Tampered direction byte rejected
    std::vector<uint8_t> bad_dir = pkt;
    bad_dir[1] = static_cast<uint8_t>(EVioNetCryptoDirection::ServerToClient);
    CHECK(!c2s_rx.DecryptAndVerifyPacket(bad_dir.data(), bad_dir.size(), out, nullptr,
                                         reinterpret_cast<const uint8_t*>(aad.data()), aad.size()));

    // Tampered epoch byte rejected
    std::vector<uint8_t> bad_epoch = pkt;
    bad_epoch[2] ^= 0x01u;
    CHECK(!c2s_rx.DecryptAndVerifyPacket(bad_epoch.data(), bad_epoch.size(), out, nullptr,
                                         reinterpret_cast<const uint8_t*>(aad.data()), aad.size()));

    // Authentic packet still verifies cleanly because none of the forged attempts advanced replay state
    uint64_t rx_ctr = 0;
    CHECK(c2s_rx.DecryptAndVerifyPacket(pkt.data(), pkt.size(), out, &rx_ctr,
                                        reinterpret_cast<const uint8_t*>(aad.data()), aad.size()));
    CHECK_EQ(rx_ctr, 1u);
    CHECK(std::string(out.begin(), out.end()) == payload);
}

// ============================================================================
// 3. Rekey Epoch Lifecycle, No Same-Key Nonce Reset, Nonce Cap & Audit Gate
// ============================================================================
OOO_TEST(Issue1_RekeyEpochLifecycleAndNonceExhaustion) {
    // Move-only compile-time invariant: live AEAD sender state cannot be accidentally cloned
    static_assert(!std::is_copy_constructible_v<VioNetCrypto>);
    static_assert(!std::is_copy_assignable_v<VioNetCrypto>);
    static_assert(std::is_move_constructible_v<VioNetCrypto>);
    static_assert(std::is_move_assignable_v<VioNetCrypto>);

    // Production gate must stay false until an independent external security audit completes
    CHECK(!VioNetCrypto::IsProductionTransportApproved());

    uint8_t key[VioNetCrypto::kKeyBytes]{};
    uint8_t key2[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < sizeof(key); ++i) {
        key[i] = static_cast<uint8_t>(0x40u + i);
        key2[i] = static_cast<uint8_t>(0x70u + i);
    }

    VioNetCrypto tx(key, EVioNetCryptoDirection::ClientToServer, 1u);
    VioNetCrypto rx(key, EVioNetCryptoDirection::ClientToServer, 1u);

    // Reinstalling identical (key, epoch, dir) via SetTrafficKey must be rejected
    CHECK(!tx.SetTrafficKey(key, 1u, EVioNetCryptoDirection::ClientToServer));

    const std::vector<uint8_t> pt = {'r', 'e', 'k', 'e', 'y', '-', 't', 'e', 's', 't'};
    std::vector<uint8_t> e1_pkt1, e1_pkt2, e2_pkt1, out;
    CHECK(tx.EncryptPacket(pt, e1_pkt1));
    CHECK(tx.EncryptPacket(pt, e1_pkt2));
    CHECK(rx.DecryptAndVerifyPacket(e1_pkt1, out));
    CHECK(out == pt);

    // Explicit rekey with fresh entropy ratchets both key and epoch to 2
    const uint8_t entropy[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    CHECK(tx.Rekey(entropy, sizeof(entropy)));
    CHECK(rx.Rekey(entropy, sizeof(entropy)));
    CHECK_EQ(tx.GetKeyEpoch(), 2u);
    CHECK_EQ(rx.GetKeyEpoch(), 2u);
    CHECK_EQ(tx.GetSendNonce(), 0u);
    CHECK(rx.HasPreviousEpochKey());

    // Epoch 2 packet #1 must produce distinct ciphertext from epoch 1 packet #1
    CHECK(tx.EncryptPacket(pt, e2_pkt1));
    CHECK(e2_pkt1 != e1_pkt1);
    uint32_t dec_epoch = 0;
    CHECK(rx.DecryptAndVerifyPacket(e2_pkt1.data(), e2_pkt1.size(), out, nullptr, nullptr, 0, &dec_epoch));
    CHECK_EQ(dec_epoch, 2u);
    CHECK(out == pt);

    // In-flight epoch 1 packet #2 still accepted during grace window, but replay of #1 is rejected
    CHECK(!rx.DecryptAndVerifyPacket(e1_pkt1, out));
    CHECK(rx.DecryptAndVerifyPacket(e1_pkt2.data(), e1_pkt2.size(), out, nullptr, nullptr, 0, &dec_epoch));
    CHECK_EQ(dec_epoch, 1u);
    CHECK(out == pt);
    CHECK(!rx.DecryptAndVerifyPacket(e1_pkt2, out));

    // After dropping previous epoch key, any further epoch 1 packet is rejected
    VioNetCrypto tx_stale(key, EVioNetCryptoDirection::ClientToServer, 1u);
    std::vector<uint8_t> e1_pkt3;
    CHECK(tx_stale.EncryptPacket(pt, e1_pkt3));
    CHECK(tx_stale.EncryptPacket(pt, e1_pkt3));
    CHECK(tx_stale.EncryptPacket(pt, e1_pkt3)); // counter 3
    rx.DropPreviousEpochKey();
    CHECK(!rx.HasPreviousEpochKey());
    CHECK(!rx.DecryptAndVerifyPacket(e1_pkt3, out));

    // Switching K1 -> K2 -> K1 at the same (epoch, dir) MUST be rejected to prevent nonce reset
    VioNetCrypto rk(key, EVioNetCryptoDirection::Unidirectional, 1u);
    CHECK(rk.SetTrafficKey(key2, 1u, EVioNetCryptoDirection::Unidirectional));
    CHECK(!rk.SetTrafficKey(key, 1u, EVioNetCryptoDirection::Unidirectional));

    // Auto-rekey threshold and hard nonce exhaustion refusal at kMaxPacketsPerKey until Rekey()
    CHECK(!tx.NeedsRekey());
    tx.SetSendNonceForTest(VioNetCrypto::kAutoRekeyPacketThreshold);
    CHECK(tx.NeedsRekey());
    tx.SetSendNonceForTest(VioNetCrypto::kMaxPacketsPerKey);
    std::vector<uint8_t> exhausted_pkt;
    CHECK(!tx.EncryptPacket(pt, exhausted_pkt));
    CHECK(tx.Rekey());
    CHECK(!tx.NeedsRekey());
    CHECK(tx.EncryptPacket(pt, exhausted_pkt));
}

// ============================================================================
// 4. UVioNetSession Forward Secrecy, Reconnect Isolation, Live Rekey & AAD
// ============================================================================
OOO_TEST(Issue1_SessionForwardSecrecyReconnectRekeyAndTamper) {
    uint8_t sharedKey[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < sizeof(sharedKey); ++i) sharedKey[i] = static_cast<uint8_t>(0x60u + i);

    UWorld* srvWorld = NewObject<UWorld>();
    UWorld* cliWorld = NewObject<UWorld>();

    UVioNetSession* server = NewObject<UVioNetSession>();
    server->StartServer(sharedKey, 2000.0);

    UVioNetSession* client = NewObject<UVioNetSession>();
    CHECK(client->ConnectLoopbackToServer(server, sharedKey));

    double t = 0.0;
    for (int step = 0; step < 6; ++step) {
        t += 0.05;
        client->TickClient(cliWorld, t);
        server->TickServer(srvWorld, t);
    }
    CHECK(client->IsClientConnected());
    CHECK_EQ(server->GetConnectedClientCount(), 1u);
    const Uuid7 first_client_id = client->GetLocalClientId();
    CHECK_EQ(server->GetClientKeyEpoch(first_client_id), 1u);
    CHECK_EQ(client->GetLocalKeyEpoch(), 1u);

    // Live in-session key rotation from epoch 1 -> epoch 2
    CHECK(server->RekeyClientSession(first_client_id));
    CHECK_EQ(server->GetClientKeyEpoch(first_client_id), 2u);
    t += 0.05;
    client->TickClient(cliWorld, t);
    CHECK_EQ(client->GetLocalKeyEpoch(), 2u);

    // Post-rekey bidirectional encrypted messages succeed under epoch 2 directional keys
    const std::vector<uint8_t> msg_c2s = {'e', 'p', 'o', 'c', 'h', '2', '-', 'c', '2', 's'};
    const std::vector<uint8_t> msg_s2c = {'e', 'p', 'o', 'c', 'h', '2', '-', 's', '2', 'c'};
    CHECK(client->SendMessageToServer(msg_c2s).IsValid());
    CHECK(server->SendMessageToClient(first_client_id, msg_s2c).IsValid());
    t += 0.05;
    server->TickServer(srvWorld, t);
    client->TickClient(cliWorld, t);

    std::vector<FVioNetCustomMessage> srv_rx, cli_rx;
    server->DrainReceivedMessages(srv_rx);
    client->DrainReceivedMessages(cli_rx);
    CHECK_EQ(srv_rx.size(), 1u);
    CHECK(srv_rx[0].Payload == msg_c2s);
    CHECK_EQ(cli_rx.size(), 1u);
    CHECK(cli_rx[0].Payload == msg_s2c);

    // Reconnect establishes a brand-new forward-secret ephemeral session cleanly
    UVioNetSession* client_reconn = NewObject<UVioNetSession>();
    CHECK(client_reconn->ConnectLoopbackToServer(server, sharedKey));
    for (int step = 0; step < 6; ++step) {
        t += 0.05;
        client_reconn->TickClient(cliWorld, t);
        server->TickServer(srvWorld, t);
    }
    CHECK(client_reconn->IsClientConnected());
    CHECK_EQ(server->GetConnectedClientCount(), 2u);
    CHECK(client_reconn->GetLocalClientId() != first_client_id);

    // Version downgrade / tampered outer envelope rejected on real UDP session
    UVioNetSession* udpSrv = NewObject<UVioNetSession>();
    CHECK(udpSrv->StartServerUdp(0, sharedKey));
    const uint16_t udpPort = udpSrv->GetBoundUdpPort();
    CHECK(udpPort > 0u);

    UVioNetDriver* rogue = NewObject<UVioNetDriver>();
    CHECK(rogue->BindUdp(0));
    CHECK(rogue->SetRemoteUdp("127.0.0.1", udpPort));
    std::vector<uint8_t> bad_v1_frame(64u, 0x01u); // version=1 (legacy/downgrade)
    rogue->SendRpc(udpSrv->SessionId, "VioNetFrame", bad_v1_frame, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    udpSrv->TickServer(srvWorld, t + 0.1);
    CHECK_EQ(udpSrv->GetConnectedClientCount(), 0u);
    CHECK(udpSrv->GetRejectedFrameCount() >= 1u);

    rogue->CloseUdp();
    udpSrv->Disconnect();
    client_reconn->Disconnect();
    client->Disconnect();
    server->Disconnect();
}

// ============================================================================
// 5. UVioNetDriver Directional Key Separation & Reflection Rejection over UDP
// ============================================================================
OOO_TEST(Issue1_DriverDirectionalIsolationAndAntiReflection) {
    uint8_t key[32]{};
    for (size_t i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(0xB0u + i);

    // Self-reflection attack over loopback UDP: Initiator sends encrypted packet to its own port
    UVioNetDriver* self_drv = NewObject<UVioNetDriver>();
    self_drv->SetEncryptionKey(key);
    self_drv->SetTransportRole(EVioNetDriverRole::Initiator);
    CHECK(self_drv->BindUdp(0));
    const uint16_t own_port = self_drv->GetBoundUdpPort();
    CHECK(own_port > 0u);
    CHECK(self_drv->SetRemoteUdp("127.0.0.1", own_port));

    const Uuid7 target = Uuid7::New();
    const std::vector<uint8_t> payload = {'r', 'e', 'f', 'l', 'e', 'c', 't'};
    CHECK(self_drv->SendRpc(target, "ReflectedRpc", payload, false).IsValid());

    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::vector<FVioRpcMessage> rpcs;
    CHECK_EQ(self_drv->PollIncoming(rpcs, nullptr), 0u);
    CHECK(rpcs.empty());
    CHECK(self_drv->GetDecryptionFailureCount() >= 1u);
    self_drv->CloseUdp();

    // Legitimate bidirectional encrypted loopback driver pair uses opposite directional keys cleanly
    UVioNetDriver* drv_a = NewObject<UVioNetDriver>();
    UVioNetDriver* drv_b = NewObject<UVioNetDriver>();
    drv_a->SetEncryptionKey(key);
    drv_b->SetEncryptionKey(key);
    drv_a->ConnectLoopback(drv_b);
    CHECK(drv_a->GetTransportRole() == EVioNetDriverRole::Initiator);
    CHECK(drv_b->GetTransportRole() == EVioNetDriverRole::Responder);

    CHECK(drv_a->SendRpc(target, "FromA", {'A'}, true).IsValid());
    CHECK(drv_b->SendRpc(target, "FromB", {'B'}, true).IsValid());
    std::vector<FVioRpcMessage> rx_a, rx_b;
    CHECK_EQ(drv_b->PollIncoming(rx_b, nullptr), 1u);
    CHECK_EQ(drv_a->PollIncoming(rx_a, nullptr), 1u);
    CHECK_EQ(rx_b[0].function_name, std::string("FromA"));
    CHECK_EQ(rx_a[0].function_name, std::string("FromB"));
    CHECK_EQ(drv_a->GetDecryptionFailureCount(), 0u);
    CHECK_EQ(drv_b->GetDecryptionFailureCount(), 0u);
}

// ============================================================================
// 6. Handshake Connect-Retry Nonce Uniqueness & Active-Session Overwrite Defense
// ============================================================================
OOO_TEST(Issue1_HandshakeRetryNoNonceReuseAndSessionOverwriteRejected) {
    uint8_t sharedKey[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < sizeof(sharedKey); ++i) sharedKey[i] = static_cast<uint8_t>(0x21u + i);

    UWorld* srvWorld = NewObject<UWorld>();
    UVioNetSession* server = NewObject<UVioNetSession>();
    CHECK(server->StartServerUdp(0, sharedKey));
    const uint16_t srvPort = server->GetBoundUdpPort();
    CHECK(srvPort > 0u);

    UVioNetDriver* cliRaw = NewObject<UVioNetDriver>();
    CHECK(cliRaw->BindUdp(0));
    const uint16_t cliPort = cliRaw->GetBoundUdpPort();
    CHECK(cliPort > 0u);
    CHECK(cliRaw->SetRemoteUdp("127.0.0.1", srvPort));

    const Uuid7 clientId = Uuid7::New();
    std::array<uint8_t, 16> connectSalt{};
    CHECK(FillCryptoRandomBytes(connectSalt.data(), connectSalt.size()));
    uint8_t cliEphSec[32]{}, cliEphPub[32]{};
    CHECK(VioNetCrypto::GenerateX25519Keypair(cliEphSec, cliEphPub));
    const uint64_t cliNonce = 0x123456789ABCDEF0ULL;

    auto deriveHsKey = [&](const std::array<uint8_t, 16>& salt, bool s2c, uint8_t out[32]) {
        uint8_t ctx[1u + 16u + 16u]{};
        ctx[0] = UVioNetSession::kSessionProtocolVersion;
        std::memcpy(ctx + 1, clientId.raw.bytes, 16);
        std::memcpy(ctx + 17, salt.data(), 16);
        CHECK(VioNetCrypto::DeriveSubkey(sharedKey,
                                         s2c ? "ooo-vionet-hs-s2c-v3" : "ooo-vionet-hs-c2s-v3",
                                         ctx, sizeof(ctx), out));
    };

    uint8_t hs_c2s[32]{}, hs_s2c[32]{};
    deriveHsKey(connectSalt, false, hs_c2s);
    deriveHsKey(connectSalt, true, hs_s2c);
    VioNetCrypto hsTx(hs_c2s, EVioNetCryptoDirection::ClientToServer, 1u);
    VioNetCrypto hsRx(hs_s2c, EVioNetCryptoDirection::ServerToClient, 1u);

    // Build Phase-0 Connect body: [1B type=1][1B ver=3][8B cliNonce][2B cliPort][32B cliEphPub]
    std::vector<uint8_t> connectPt;
    connectPt.push_back(1u);
    connectPt.push_back(UVioNetSession::kSessionProtocolVersion);
    for (int i = 0; i < 8; ++i) connectPt.push_back(static_cast<uint8_t>((cliNonce >> (i * 8)) & 0xFFu));
    connectPt.push_back(static_cast<uint8_t>(cliPort & 0xFFu));
    connectPt.push_back(static_cast<uint8_t>((cliPort >> 8u) & 0xFFu));
    connectPt.insert(connectPt.end(), cliEphPub, cliEphPub + 32);

    std::vector<uint8_t> outerHdr;
    outerHdr.push_back(UVioNetSession::kSessionProtocolVersion);
    outerHdr.push_back(0u);
    outerHdr.insert(outerHdr.end(), clientId.raw.bytes, clientId.raw.bytes + 16);
    outerHdr.insert(outerHdr.end(), connectSalt.begin(), connectSalt.end());

    auto makeConnectWire = [&](VioNetCrypto& tx, const std::vector<uint8_t>& hdr) {
        std::vector<uint8_t> enc, wire;
        CHECK(tx.EncryptPacket(connectPt.data(), connectPt.size(), enc, hdr.data(), hdr.size()));
        wire.insert(wire.end(), hdr.begin(), hdr.end());
        wire.insert(wire.end(), enc.begin(), enc.end());
        return wire;
    };

    // 1. Send Connect #1 (counter=1) -> receive Challenge #1 (counter=1)
    const std::vector<uint8_t> connectWire1 = makeConnectWire(hsTx, outerHdr);
    cliRaw->SendRpc(server->SessionId, "VioNetFrame", connectWire1, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    server->TickServer(srvWorld, 0.1);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    std::vector<FVioRpcMessage> chalMsgs1;
    CHECK_EQ(cliRaw->PollIncoming(chalMsgs1, nullptr), 1u);
    const std::vector<uint8_t> chalWire1 = chalMsgs1[0].payload;
    CHECK(chalWire1.size() > 34u + VioNetCrypto::kOverheadBytes);
    std::vector<uint8_t> chalPlain1;
    uint64_t chalCounter1 = 0;
    CHECK(hsRx.DecryptAndVerifyPacket(chalWire1.data() + 34u, chalWire1.size() - 34u,
                                      chalPlain1, &chalCounter1, chalWire1.data(), 34u));
    CHECK_EQ(chalCounter1, 1u);

    // 2. Replay exact Connect #1 (duplicate counter=1) -> MUST be rejected (no Challenge emitted!)
    const uint64_t rejBefore = server->GetRejectedFrameCount();
    cliRaw->SendRpc(server->SessionId, "VioNetFrame", connectWire1, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    server->TickServer(srvWorld, 0.2);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::vector<FVioRpcMessage> dupMsgs;
    CHECK_EQ(cliRaw->PollIncoming(dupMsgs, nullptr), 0u);
    CHECK(server->GetRejectedFrameCount() > rejBefore);

    // 3. Send legitimate Connect retry #2 (counter=2) -> server MUST emit Challenge #2 at counter=2
    //    with IDENTICAL DH/nonce plaintext (zero AEAD nonce reuse, zero DH regeneration!)
    const std::vector<uint8_t> connectWire2 = makeConnectWire(hsTx, outerHdr);
    cliRaw->SendRpc(server->SessionId, "VioNetFrame", connectWire2, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    server->TickServer(srvWorld, 0.3);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    std::vector<FVioRpcMessage> chalMsgs2;
    CHECK_EQ(cliRaw->PollIncoming(chalMsgs2, nullptr), 1u);
    const std::vector<uint8_t> chalWire2 = chalMsgs2[0].payload;
    CHECK(chalWire2 != chalWire1);
    std::vector<uint8_t> chalPlain2;
    uint64_t chalCounter2 = 0;
    CHECK(hsRx.DecryptAndVerifyPacket(chalWire2.data() + 34u, chalWire2.size() - 34u,
                                      chalPlain2, &chalCounter2, chalWire2.data(), 34u));
    CHECK_EQ(chalCounter2, 2u);
    CHECK(chalPlain2 == chalPlain1);

    // 4. Complete handshake using cached Challenge #1/#2 DH values -> verify Connected + Accept proof
    uint64_t srvNonce = 0;
    for (int i = 0; i < 8; ++i) srvNonce |= static_cast<uint64_t>(chalPlain1[10 + i]) << (i * 8);
    uint8_t srvEphPub[32]{};
    std::memcpy(srvEphPub, chalPlain1.data() + 18, 32);
    Uuid7 srvSessId;
    std::memcpy(srvSessId.raw.bytes, chalPlain1.data() + 50, 16);

    uint8_t sharedDh[32]{};
    CHECK(VioNetCrypto::ComputeX25519SharedSecret(cliEphSec, srvEphPub, sharedDh));
    uint8_t transcript[1u + 32u + 16u + 16u + 16u + 32u + 32u + 8u + 8u]{};
    size_t off = 0;
    transcript[off++] = UVioNetSession::kSessionProtocolVersion;
    std::memcpy(transcript + off, sharedDh, 32); off += 32;
    std::memcpy(transcript + off, srvSessId.raw.bytes, 16); off += 16;
    std::memcpy(transcript + off, clientId.raw.bytes, 16); off += 16;
    std::memcpy(transcript + off, connectSalt.data(), 16); off += 16;
    std::memcpy(transcript + off, cliEphPub, 32); off += 32;
    std::memcpy(transcript + off, srvEphPub, 32); off += 32;
    for (int i = 0; i < 8; ++i) transcript[off++] = static_cast<uint8_t>((cliNonce >> (i * 8)) & 0xFFu);
    for (int i = 0; i < 8; ++i) transcript[off++] = static_cast<uint8_t>((srvNonce >> (i * 8)) & 0xFFu);

    uint8_t rootSecret[32]{}, c2sKey[32]{}, s2cKey[32]{};
    CHECK(VioNetCrypto::DeriveSubkey(sharedKey, "ooo-vionet-session-root-v3", transcript, off, rootSecret));
    CHECK(VioNetCrypto::DeriveSubkey(rootSecret, "ooo-vionet-traffic-c2s-v3", transcript, off, c2sKey));
    CHECK(VioNetCrypto::DeriveSubkey(rootSecret, "ooo-vionet-traffic-s2c-v3", transcript, off, s2cKey));

    uint8_t proofCtx[1u + 8u + 16u + 16u + 16u + 32u + 32u]{};
    size_t poff = 0;
    proofCtx[poff++] = UVioNetSession::kSessionProtocolVersion;
    for (int i = 0; i < 8; ++i) proofCtx[poff++] = static_cast<uint8_t>((srvNonce >> (i * 8)) & 0xFFu);
    std::memcpy(proofCtx + poff, srvSessId.raw.bytes, 16); poff += 16;
    std::memcpy(proofCtx + poff, clientId.raw.bytes, 16); poff += 16;
    std::memcpy(proofCtx + poff, connectSalt.data(), 16); poff += 16;
    std::memcpy(proofCtx + poff, cliEphPub, 32); poff += 32;
    std::memcpy(proofCtx + poff, srvEphPub, 32); poff += 32;

    uint8_t chalProof[32]{}, expAcceptProof[32]{};
    CHECK(VioNetCrypto::DeriveSubkey(c2sKey, "ooo-vionet-challenge-proof-v3", proofCtx, poff, chalProof));
    CHECK(VioNetCrypto::DeriveSubkey(s2cKey, "ooo-vionet-accept-proof-v3", proofCtx, poff, expAcceptProof));

    VioNetCrypto sessTx(c2sKey, EVioNetCryptoDirection::ClientToServer, 1u);
    VioNetCrypto sessRx(s2cKey, EVioNetCryptoDirection::ServerToClient, 1u);

    std::vector<uint8_t> sessHdr;
    sessHdr.push_back(UVioNetSession::kSessionProtocolVersion);
    sessHdr.push_back(1u);
    sessHdr.insert(sessHdr.end(), clientId.raw.bytes, clientId.raw.bytes + 16);

    std::vector<uint8_t> respPt;
    respPt.push_back(3u); // ChallengeResponse
    respPt.insert(respPt.end(), chalProof, chalProof + 32);
    std::vector<uint8_t> respEnc, respWire;
    CHECK(sessTx.EncryptPacket(respPt.data(), respPt.size(), respEnc, sessHdr.data(), sessHdr.size()));
    respWire.insert(respWire.end(), sessHdr.begin(), sessHdr.end());
    respWire.insert(respWire.end(), respEnc.begin(), respEnc.end());

    cliRaw->SendRpc(server->SessionId, "VioNetFrame", respWire, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    server->TickServer(srvWorld, 0.4);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK(server->IsClientConnectedOnServer(clientId));

    std::vector<FVioRpcMessage> accMsgs;
    CHECK_EQ(cliRaw->PollIncoming(accMsgs, nullptr), 1u);
    std::vector<uint8_t> accPlain;
    CHECK(sessRx.DecryptAndVerifyPacket(accMsgs[0].payload.data() + 18u, accMsgs[0].payload.size() - 18u,
                                        accPlain, nullptr, accMsgs[0].payload.data(), 18u));
    CHECK_EQ(accPlain.size(), 1u + 16u + 32u);
    CHECK_EQ(accPlain[0], 4u); // Accept
    CHECK(std::memcmp(accPlain.data() + 1, srvSessId.raw.bytes, 16) == 0);
    CHECK(crypto_verify32(accPlain.data() + 17, expAcceptProof) == 0);

    // 5. Active-session overwrite DoS: forged Phase-0 Connect with fresh salt targeting Connected clientId
    //    MUST be rejected and MUST NOT disrupt the connected session!
    std::array<uint8_t, 16> hijackSalt{};
    CHECK(FillCryptoRandomBytes(hijackSalt.data(), hijackSalt.size()));
    uint8_t hijackC2s[32]{};
    deriveHsKey(hijackSalt, false, hijackC2s);
    VioNetCrypto hijackTx(hijackC2s, EVioNetCryptoDirection::ClientToServer, 1u);
    std::vector<uint8_t> hijackHdr;
    hijackHdr.push_back(UVioNetSession::kSessionProtocolVersion);
    hijackHdr.push_back(0u);
    hijackHdr.insert(hijackHdr.end(), clientId.raw.bytes, clientId.raw.bytes + 16);
    hijackHdr.insert(hijackHdr.end(), hijackSalt.begin(), hijackSalt.end());
    const std::vector<uint8_t> hijackWire = makeConnectWire(hijackTx, hijackHdr);

    const uint64_t rejBeforeHijack = server->GetRejectedFrameCount();
    cliRaw->SendRpc(server->SessionId, "VioNetFrame", hijackWire, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    server->TickServer(srvWorld, 0.5);
    CHECK(server->GetRejectedFrameCount() > rejBeforeHijack);
    CHECK(server->IsClientConnectedOnServer(clientId));
    CHECK_EQ(server->GetConnectedClientCount(), 1u);

    cliRaw->CloseUdp();
    server->Disconnect();
}

// ============================================================================
// 7. Mutual Accept Proof Tamper, Duplicate Challenge & v2 Downgrade Rejection
// ============================================================================
OOO_TEST(Issue1_MutualAcceptProofTamperAndDuplicateChallengeRejected) {
    uint8_t sharedKey[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < sizeof(sharedKey); ++i) sharedKey[i] = static_cast<uint8_t>(0x55u + i);

    UVioNetDriver* mitmSrv = NewObject<UVioNetDriver>();
    CHECK(mitmSrv->BindUdp(0));
    const uint16_t mitmPort = mitmSrv->GetBoundUdpPort();
    CHECK(mitmPort > 0u);

    UWorld* cliWorld = NewObject<UWorld>();
    UVioNetSession* client = NewObject<UVioNetSession>();
    CHECK(client->ConnectUdp("127.0.0.1", mitmPort, sharedKey));
    const Uuid7 clientId = client->GetLocalClientId();
    const uint16_t cliPort = client->GetBoundUdpPort();
    CHECK(mitmSrv->SetRemoteUdp("127.0.0.1", cliPort));

    // Client sends Phase-0 Connect
    client->TickClient(cliWorld, 0.1);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::vector<FVioRpcMessage> rx;
    CHECK_EQ(mitmSrv->PollIncoming(rx, nullptr), 1u);
    const std::vector<uint8_t>& connWire = rx[0].payload;
    CHECK(connWire.size() > 34u + VioNetCrypto::kOverheadBytes);

    std::array<uint8_t, 16> connectSalt{};
    std::memcpy(connectSalt.data(), connWire.data() + 18u, 16);

    uint8_t hsCtx[1u + 16u + 16u]{};
    hsCtx[0] = UVioNetSession::kSessionProtocolVersion;
    std::memcpy(hsCtx + 1, clientId.raw.bytes, 16);
    std::memcpy(hsCtx + 17, connectSalt.data(), 16);
    uint8_t hs_c2s[32]{}, hs_s2c[32]{};
    CHECK(VioNetCrypto::DeriveSubkey(sharedKey, "ooo-vionet-hs-c2s-v3", hsCtx, sizeof(hsCtx), hs_c2s));
    CHECK(VioNetCrypto::DeriveSubkey(sharedKey, "ooo-vionet-hs-s2c-v3", hsCtx, sizeof(hsCtx), hs_s2c));
    VioNetCrypto hsRx(hs_c2s, EVioNetCryptoDirection::ClientToServer, 1u);
    VioNetCrypto hsTx(hs_s2c, EVioNetCryptoDirection::ServerToClient, 1u);

    std::vector<uint8_t> connPlain;
    CHECK(hsRx.DecryptAndVerifyPacket(connWire.data() + 34u, connWire.size() - 34u,
                                      connPlain, nullptr, connWire.data(), 34u));
    uint64_t cliNonce = 0;
    for (int i = 0; i < 8; ++i) cliNonce |= static_cast<uint64_t>(connPlain[2 + i]) << (i * 8);
    uint8_t cliEphPub[32]{};
    std::memcpy(cliEphPub, connPlain.data() + 12, 32);

    uint8_t srvEphSec[32]{}, srvEphPub[32]{}, sharedDh[32]{};
    CHECK(VioNetCrypto::GenerateX25519Keypair(srvEphSec, srvEphPub));
    CHECK(VioNetCrypto::ComputeX25519SharedSecret(srvEphSec, cliEphPub, sharedDh));
    const uint64_t srvNonce = 0xCAFEBABE11223344ULL;
    const Uuid7 srvSessId = Uuid7::New();

    // Send valid Challenge #1 -> client transitions ConnectSent -> ChallengeSent
    std::vector<uint8_t> chalPt;
    chalPt.push_back(2u); // Challenge
    chalPt.push_back(UVioNetSession::kSessionProtocolVersion);
    for (int i = 0; i < 8; ++i) chalPt.push_back(static_cast<uint8_t>((cliNonce >> (i * 8)) & 0xFFu));
    for (int i = 0; i < 8; ++i) chalPt.push_back(static_cast<uint8_t>((srvNonce >> (i * 8)) & 0xFFu));
    chalPt.insert(chalPt.end(), srvEphPub, srvEphPub + 32);
    chalPt.insert(chalPt.end(), srvSessId.raw.bytes, srvSessId.raw.bytes + 16);

    auto sendHs = [&](const std::vector<uint8_t>& pt) {
        std::vector<uint8_t> enc, wire;
        wire.insert(wire.end(), connWire.begin(), connWire.begin() + 34);
        CHECK(hsTx.EncryptPacket(pt.data(), pt.size(), enc, wire.data(), 34u));
        wire.insert(wire.end(), enc.begin(), enc.end());
        mitmSrv->SendRpc(srvSessId, "VioNetFrame", wire, false);
    };

    sendHs(chalPt);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    client->TickClient(cliWorld, 0.2);
    CHECK(client->GetClientHandshakeState() == EVioHandshakeState::ChallengeSent);

    // Duplicate Challenge #2 while in ChallengeSent MUST be rejected by strict state machine
    const uint64_t rej1 = client->GetRejectedFrameCount();
    sendHs(chalPt);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    client->TickClient(cliWorld, 0.3);
    CHECK(client->GetRejectedFrameCount() > rej1);
    CHECK(client->GetClientHandshakeState() == EVioHandshakeState::ChallengeSent);

    // Derive session s2cKey & ServerAcceptProof
    uint8_t transcript[1u + 32u + 16u + 16u + 16u + 32u + 32u + 8u + 8u]{};
    size_t off = 0;
    transcript[off++] = UVioNetSession::kSessionProtocolVersion;
    std::memcpy(transcript + off, sharedDh, 32); off += 32;
    std::memcpy(transcript + off, srvSessId.raw.bytes, 16); off += 16;
    std::memcpy(transcript + off, clientId.raw.bytes, 16); off += 16;
    std::memcpy(transcript + off, connectSalt.data(), 16); off += 16;
    std::memcpy(transcript + off, cliEphPub, 32); off += 32;
    std::memcpy(transcript + off, srvEphPub, 32); off += 32;
    for (int i = 0; i < 8; ++i) transcript[off++] = static_cast<uint8_t>((cliNonce >> (i * 8)) & 0xFFu);
    for (int i = 0; i < 8; ++i) transcript[off++] = static_cast<uint8_t>((srvNonce >> (i * 8)) & 0xFFu);
    uint8_t rootSecret[32]{}, s2cKey[32]{};
    CHECK(VioNetCrypto::DeriveSubkey(sharedKey, "ooo-vionet-session-root-v3", transcript, off, rootSecret));
    CHECK(VioNetCrypto::DeriveSubkey(rootSecret, "ooo-vionet-traffic-s2c-v3", transcript, off, s2cKey));

    uint8_t proofCtx[1u + 8u + 16u + 16u + 16u + 32u + 32u]{};
    size_t poff = 0;
    proofCtx[poff++] = UVioNetSession::kSessionProtocolVersion;
    for (int i = 0; i < 8; ++i) proofCtx[poff++] = static_cast<uint8_t>((srvNonce >> (i * 8)) & 0xFFu);
    std::memcpy(proofCtx + poff, srvSessId.raw.bytes, 16); poff += 16;
    std::memcpy(proofCtx + poff, clientId.raw.bytes, 16); poff += 16;
    std::memcpy(proofCtx + poff, connectSalt.data(), 16); poff += 16;
    std::memcpy(proofCtx + poff, cliEphPub, 32); poff += 32;
    std::memcpy(proofCtx + poff, srvEphPub, 32); poff += 32;
    uint8_t acceptProof[32]{};
    CHECK(VioNetCrypto::DeriveSubkey(s2cKey, "ooo-vionet-accept-proof-v3", proofCtx, poff, acceptProof));

    VioNetCrypto sessTx(s2cKey, EVioNetCryptoDirection::ServerToClient, 1u);
    auto sendAccept = [&](const uint8_t proof[32]) {
        std::vector<uint8_t> pt;
        pt.push_back(4u); // Accept
        pt.insert(pt.end(), srvSessId.raw.bytes, srvSessId.raw.bytes + 16);
        pt.insert(pt.end(), proof, proof + 32);
        std::vector<uint8_t> hdr;
        hdr.push_back(UVioNetSession::kSessionProtocolVersion);
        hdr.push_back(1u);
        hdr.insert(hdr.end(), clientId.raw.bytes, clientId.raw.bytes + 16);
        std::vector<uint8_t> enc, wire;
        CHECK(sessTx.EncryptPacket(pt.data(), pt.size(), enc, hdr.data(), hdr.size()));
        wire.insert(wire.end(), hdr.begin(), hdr.end());
        wire.insert(wire.end(), enc.begin(), enc.end());
        mitmSrv->SendRpc(srvSessId, "VioNetFrame", wire, false);
    };

    // Tampered 1-bit flipped Accept proof MUST be rejected!
    uint8_t badProof[32]{};
    std::memcpy(badProof, acceptProof, 32);
    badProof[0] ^= 0x01u;
    const uint64_t rej2 = client->GetRejectedFrameCount();
    sendAccept(badProof);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    client->TickClient(cliWorld, 0.4);
    CHECK(!client->IsClientConnected());
    CHECK(client->GetRejectedFrameCount() > rej2);

    // Authentic Accept proof transitions client cleanly to Connected
    sendAccept(acceptProof);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    client->TickClient(cliWorld, 0.5);
    CHECK(client->IsClientConnected());

    // Downgraded v2 outer frame rejected
    const uint64_t rej3 = client->GetRejectedFrameCount();
    std::vector<uint8_t> badV2(64u, 0x02u);
    mitmSrv->SendRpc(srvSessId, "VioNetFrame", badV2, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    client->TickClient(cliWorld, 0.6);
    CHECK(client->GetRejectedFrameCount() > rej3);

    mitmSrv->CloseUdp();
    client->Disconnect();
}

// ============================================================================
// 8. Reliable Confirmed Rekey / RekeyAck Lifecycle, Overlap Refusal & Grace Wipe
// ============================================================================
OOO_TEST(Issue1_ReliableRekeyAckUnderPacketLossAndGraceKeyWipe) {
    uint8_t sharedKey[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < sizeof(sharedKey); ++i) sharedKey[i] = static_cast<uint8_t>(0x88u + i);

    UWorld* srvWorld = NewObject<UWorld>();
    UWorld* cliWorld = NewObject<UWorld>();
    UVioNetSession* server = NewObject<UVioNetSession>();
    server->StartServer(sharedKey, 2000.0);
    UVioNetSession* client = NewObject<UVioNetSession>();
    CHECK(client->ConnectLoopbackToServer(server, sharedKey));

    double t = 0.0;
    for (int i = 0; i < 6; ++i) {
        t += 0.05;
        client->TickClient(cliWorld, t);
        server->TickServer(srvWorld, t);
    }
    CHECK(client->IsClientConnected());
    const Uuid7 cid = client->GetLocalClientId();
    CHECK(!server->HasPendingClientRekey(cid));
    CHECK(!server->HasClientPreviousEpochKey(cid));
    CHECK(!client->HasLocalPreviousEpochKey());

    // Initiate rekey 1 -> 2: pending until RekeyAck arrives; overlapping rekey MUST be refused!
    CHECK(server->RekeyClientSession(cid));
    CHECK_EQ(server->GetClientKeyEpoch(cid), 2u);
    CHECK(server->HasPendingClientRekey(cid));
    CHECK(server->HasClientPreviousEpochKey(cid));
    CHECK(!server->RekeyClientSession(cid)); // Overlapping rekey rejected!

    // Client processes Rekey, ratchets to epoch 2, and emits RekeyAck(2)
    t += 0.05;
    client->TickClient(cliWorld, t);
    CHECK_EQ(client->GetLocalKeyEpoch(), 2u);
    CHECK(client->HasLocalPreviousEpochKey());

    // Server processes RekeyAck(2) -> clears pending rekey AND wipes retired epoch-1 grace key!
    t += 0.05;
    server->TickServer(srvWorld, t);
    CHECK(!server->HasPendingClientRekey(cid));
    CHECK(!server->HasClientPreviousEpochKey(cid));

    // Server sends an epoch-2 message -> client decrypts it AND wipes its retired epoch-1 grace key!
    const std::vector<uint8_t> msg = {'a', 'f', 't', 'e', 'r', '-', 'a', 'c', 'k'};
    CHECK(server->SendMessageToClient(cid, msg).IsValid());
    t += 0.05;
    client->TickClient(cliWorld, t);
    CHECK(!client->HasLocalPreviousEpochKey());
    std::vector<FVioNetCustomMessage> rx;
    client->DrainReceivedMessages(rx);
    CHECK_EQ(rx.size(), 1u);
    CHECK(rx[0].Payload == msg);

    // Subsequent rekey 2 -> 3 now succeeds cleanly
    CHECK(server->RekeyClientSession(cid));
    CHECK_EQ(server->GetClientKeyEpoch(cid), 3u);

    client->Disconnect();
    server->Disconnect();
}

// ============================================================================
// 9. UVioNetDriver Salt-Oscillation Replay Defense, 128-Bit Salts & Fail-Closed Gate
// ============================================================================
OOO_TEST(Issue1_DriverSaltOscillationReplayRejectedAndProductionGateFailClosed) {
    uint8_t key[32]{};
    for (size_t i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(0xC1u + i);

    // 1. Fail-closed production transport review gate (must reject UDP while unapproved)
    CHECK(!VioNetCrypto::IsProductionTransportApproved());
    UVioNetSession* prodSess = NewObject<UVioNetSession>();
    prodSess->SetRequireProductionApprovedTransport(true);
    CHECK(prodSess->GetRequireProductionApprovedTransport());
    CHECK(!prodSess->StartServerUdp(0, key));
    CHECK(!prodSess->ConnectUdp("127.0.0.1", 40000, key));

    UVioNetDriver* prodDrv = NewObject<UVioNetDriver>();
    prodDrv->SetRequireProductionApprovedTransport(true);
    CHECK(prodDrv->GetRequireProductionApprovedTransport());
    CHECK(!prodDrv->BindUdp(0));
    CHECK(!prodDrv->EnableMultiClientServer(0));

    // 2. Salt-oscillation replay defense with a raw UDP capture/replay MITM socket
    UVioNetDriver* rxDrv = NewObject<UVioNetDriver>();
    rxDrv->SetEncryptionKey(key);
    rxDrv->SetTransportRole(EVioNetDriverRole::Responder);
    CHECK(rxDrv->BindUdp(0));
    const uint16_t rxPort = rxDrv->GetBoundUdpPort();
    CHECK(rxPort > 0u);

    // Raw UDP MITM socket bound on loopback
    const test_socket_t mitmFd = ::socket(AF_INET, SOCK_DGRAM, 0);
    CHECK(mitmFd != kInvalidTestSock);
    sockaddr_in bindAddr{};
    bindAddr.sin_family = AF_INET;
    bindAddr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bindAddr.sin_port = 0;
    CHECK_EQ(::bind(mitmFd, reinterpret_cast<sockaddr*>(&bindAddr), sizeof(bindAddr)), 0);
    sockaddr_in mitmBound{};
    test_socklen_t mitmLen = sizeof(mitmBound);
    CHECK_EQ(::getsockname(mitmFd, reinterpret_cast<sockaddr*>(&mitmBound), &mitmLen), 0);
    const uint16_t mitmPort = ntohs(mitmBound.sin_port);

    UVioNetDriver* txDrv = NewObject<UVioNetDriver>();
    txDrv->SetEncryptionKey(key);
    txDrv->SetTransportRole(EVioNetDriverRole::Initiator);
    CHECK(txDrv->BindUdp(0));
    CHECK(txDrv->SetRemoteUdp("127.0.0.1", mitmPort));

    sockaddr_in rxDst{};
    rxDst.sin_family = AF_INET;
    rxDst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    rxDst.sin_port = htons(rxPort);

    auto captureAndForward = [&](std::vector<uint8_t>& outWire) {
        std::vector<uint8_t> buf(4096u);
        sockaddr_in src{};
        test_socklen_t slen = sizeof(src);
        const int n = static_cast<int>(::recvfrom(mitmFd, reinterpret_cast<char*>(buf.data()),
                                                  static_cast<int>(buf.size()), 0,
                                                  reinterpret_cast<sockaddr*>(&src), &slen));
        CHECK(n > 0);
        outWire.assign(buf.begin(), buf.begin() + n);
        CHECK(::sendto(mitmFd, reinterpret_cast<const char*>(outWire.data()),
                       static_cast<int>(outWire.size()), 0,
                       reinterpret_cast<const sockaddr*>(&rxDst), sizeof(rxDst)) == n);
    };

    const Uuid7 tgt = Uuid7::New();
    std::vector<uint8_t> wireA, wireB;

    // Packet under salt A
    CHECK(txDrv->SendRpc(tgt, "MsgSaltA", {'A'}, false).IsValid());
    captureAndForward(wireA);
    CHECK(wireA.size() >= 20u + VioNetCrypto::kOverheadBytes);
    CHECK_EQ(wireA[0], 0x03u);
    CHECK_EQ(wireA[1], 0xEEu);
    CHECK_EQ(wireA[2], 3u); // v3 wire format
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::vector<FVioRpcMessage> rpcs;
    CHECK_EQ(rxDrv->PollIncoming(rpcs, nullptr), 1u);
    CHECK_EQ(rpcs[0].function_name, std::string("MsgSaltA"));

    // Rotate sender to fresh 128-bit salt B
    CHECK(txDrv->Rekey());
    CHECK(txDrv->SendRpc(tgt, "MsgSaltB", {'B'}, false).IsValid());
    captureAndForward(wireB);
    CHECK(std::memcmp(wireA.data() + 4u, wireB.data() + 4u, 16u) != 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(rxDrv->PollIncoming(rpcs, nullptr), 1u);
    CHECK_EQ(rpcs[0].function_name, std::string("MsgSaltB"));

    // Active attacker replays recorded wireA (retired salt A) -> MUST BE REJECTED!
    const uint64_t failBefore = rxDrv->GetDecryptionFailureCount();
    CHECK(::sendto(mitmFd, reinterpret_cast<const char*>(wireA.data()),
                   static_cast<int>(wireA.size()), 0,
                   reinterpret_cast<const sockaddr*>(&rxDst), sizeof(rxDst)) == static_cast<int>(wireA.size()));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(rxDrv->PollIncoming(rpcs, nullptr), 0u);
    CHECK(rpcs.empty());
    CHECK(rxDrv->GetDecryptionFailureCount() > failBefore);

    // Forged legacy v2 (0xEE02) packet MUST be rejected!
    std::vector<uint8_t> legacyV2 = wireB;
    legacyV2[0] = 0x02u;
    legacyV2[2] = 2u;
    const uint64_t failBeforeV2 = rxDrv->GetDecryptionFailureCount();
    CHECK(::sendto(mitmFd, reinterpret_cast<const char*>(legacyV2.data()),
                   static_cast<int>(legacyV2.size()), 0,
                   reinterpret_cast<const sockaddr*>(&rxDst), sizeof(rxDst)) == static_cast<int>(legacyV2.size()));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(rxDrv->PollIncoming(rpcs, nullptr), 0u);
    CHECK(rxDrv->GetDecryptionFailureCount() > failBeforeV2);

    TestCloseSock(mitmFd);
    txDrv->CloseUdp();
    rxDrv->CloseUdp();
}
