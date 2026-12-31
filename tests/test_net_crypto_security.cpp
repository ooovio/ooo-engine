#include "test_framework.h"

#include "ooovio/vio_net.h"
#include "ooovio/vio_net_advanced.h"
#include "ooovio/vio_net_replay.h"
#include "../src/third_party/monocypher/monocypher.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Actor.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ooovio;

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
OOOVIO_TEST(Issue1_MonocypherRfc8439AndX25519KnownAnswers) {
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
OOOVIO_TEST(Issue1_DirectionalKeysAntiReflectionAndAadContext) {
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

    // Tampered protocol version (downgrade to v1) rejected
    std::vector<uint8_t> bad_ver = pkt;
    bad_ver[0] = 1u;
    CHECK(!c2s_rx.DecryptAndVerifyPacket(bad_ver.data(), bad_ver.size(), out, nullptr,
                                         reinterpret_cast<const uint8_t*>(aad.data()), aad.size()));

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
OOOVIO_TEST(Issue1_RekeyEpochLifecycleAndNonceExhaustion) {
    // Production gate must stay false until an independent external security audit completes
    CHECK(!VioNetCrypto::IsProductionTransportApproved());

    uint8_t key[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < sizeof(key); ++i) key[i] = static_cast<uint8_t>(0x40u + i);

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

    // Epoch 2 packet #1 must produce distinct ciphertext from epoch 1 packet #1
    CHECK(tx.EncryptPacket(pt, e2_pkt1));
    CHECK(e2_pkt1 != e1_pkt1);
    CHECK(rx.DecryptAndVerifyPacket(e2_pkt1, out));
    CHECK(out == pt);

    // In-flight epoch 1 packet #2 still accepted during grace window, but replay of #1 is rejected
    CHECK(!rx.DecryptAndVerifyPacket(e1_pkt1, out));
    CHECK(rx.DecryptAndVerifyPacket(e1_pkt2, out));
    CHECK(out == pt);
    CHECK(!rx.DecryptAndVerifyPacket(e1_pkt2, out));

    // After dropping previous epoch key, any further epoch 1 packet is rejected
    VioNetCrypto tx_stale(key, EVioNetCryptoDirection::ClientToServer, 1u);
    std::vector<uint8_t> e1_pkt3;
    CHECK(tx_stale.EncryptPacket(pt, e1_pkt3));
    CHECK(tx_stale.EncryptPacket(pt, e1_pkt3));
    CHECK(tx_stale.EncryptPacket(pt, e1_pkt3)); // counter 3
    rx.DropPreviousEpochKey();
    CHECK(!rx.DecryptAndVerifyPacket(e1_pkt3, out));

    // Calling SetKey with identical key material ratchets epoch rather than resetting nonce under same key
    VioNetCrypto rk(key, EVioNetCryptoDirection::Unidirectional, 1u);
    std::vector<uint8_t> k1_p1, k2_p1;
    CHECK(rk.EncryptPacket(pt, k1_p1));
    rk.SetKey(key);
    CHECK_EQ(rk.GetKeyEpoch(), 2u);
    CHECK(rk.EncryptPacket(pt, k2_p1));
    CHECK(k1_p1 != k2_p1);

    // Nonce exhaustion refusal at kMaxPacketsPerKey until Rekey()
    tx.SetSendNonceForTest(VioNetCrypto::kMaxPacketsPerKey);
    std::vector<uint8_t> exhausted_pkt;
    CHECK(!tx.EncryptPacket(pt, exhausted_pkt));
    CHECK(tx.Rekey());
    CHECK(tx.EncryptPacket(pt, exhausted_pkt));
}

// ============================================================================
// 4. UVioNetSession Forward Secrecy, Reconnect Isolation, Live Rekey & AAD
// ============================================================================
OOOVIO_TEST(Issue1_SessionForwardSecrecyReconnectRekeyAndTamper) {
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
OOOVIO_TEST(Issue1_DriverDirectionalIsolationAndAntiReflection) {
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
