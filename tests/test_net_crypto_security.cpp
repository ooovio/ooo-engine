#include "test_framework.h"

#include "ooo/engine_host.h"
#include "ooo/mcp_server.h"
#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"
#include "ooo/vio_net_replay.h"
#include "../src/third_party/monocypher/monocypher.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Actor.h"
#include "ue/Serialization/JsonSerializer.h"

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

namespace ooo {
struct VioNetCryptoTestAccess {
    static void SetSendNonce(VioNetCrypto& c, uint64_t n) { c.SetSendNonceForTest(n); }
};
struct VioNetSessionTestAccess {
    static void InjectServerUdpMessages(UVioNetSession& s,
                                        const std::vector<FVioRpcMessage>& msgs,
                                        double now_sec) {
        s.ProcessServerIncoming(s.ServerUdpDriver_, msgs, now_sec);
    }
    static void InjectServerLoopbackMessages(UVioNetSession& s,
                                             UVioNetDriver* drv,
                                             const std::vector<FVioRpcMessage>& msgs,
                                             double now_sec) {
        s.ProcessServerIncoming(drv, msgs, now_sec);
    }
};
} // namespace ooo

// Compile-time enforcement (dependent concepts for SFINAE): counter and replay-window
// mutators are NOT publicly callable on VioNetCrypto
template <typename T>
concept HasPublicResetReplayWindow = requires(T& c) { c.ResetReplayWindow(); };
template <typename T>
concept HasPublicSetSendNonceForTest = requires(T& c) { c.SetSendNonceForTest(1u); };
static_assert(!HasPublicResetReplayWindow<VioNetCrypto>,
              "VioNetCrypto::ResetReplayWindow must not be publicly callable");
static_assert(!HasPublicSetSendNonceForTest<VioNetCrypto>,
              "VioNetCrypto::SetSendNonceForTest must not be publicly callable");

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
// 1. Vendored Monocypher 4.0.3 RFC 8439 ChaCha20-Poly1305 & RFC 7748 X25519 KATs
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

    // RFC 7693 Section 4 / Appendix A: BLAKE2b-512("abc")
    {
        uint8_t digest[64]{};
        crypto_blake2b(digest, sizeof(digest), reinterpret_cast<const uint8_t*>("abc"), 3u);
        const auto exp_abc = HexToBytesI1(
            "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d1"
            "7d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923");
        CHECK(std::memcmp(digest, exp_abc.data(), 64u) == 0);
    }

    // RFC 7693 Appendix E: full BLAKE2b unkeyed + keyed self-test
    {
        auto selftest_seq = [](size_t len, uint32_t seed) {
            uint32_t a = 0xDEAD4BADu * seed;
            uint32_t b = 1u;
            std::vector<uint8_t> out(len);
            for (size_t i = 0; i < len; ++i) {
                const uint32_t t = a + b;
                a = b;
                b = t;
                out[i] = static_cast<uint8_t>((t >> 24u) & 0xFFu);
            }
            return out;
        };
        const size_t b2b_md_len[4] = {20u, 32u, 48u, 64u};
        const size_t b2b_in_len[6] = {0u, 3u, 128u, 129u, 255u, 1024u};
        crypto_blake2b_ctx grand;
        crypto_blake2b_init(&grand, 32u);
        for (size_t outlen : b2b_md_len) {
            for (size_t inlen : b2b_in_len) {
                const auto inp = selftest_seq(inlen, static_cast<uint32_t>(inlen));
                uint8_t md[64]{};
                crypto_blake2b(md, outlen, inp.empty() ? nullptr : inp.data(), inp.size());
                crypto_blake2b_update(&grand, md, outlen);

                const auto bkey = selftest_seq(outlen, static_cast<uint32_t>(outlen));
                crypto_blake2b_keyed(md, outlen, bkey.data(), bkey.size(),
                                     inp.empty() ? nullptr : inp.data(), inp.size());
                crypto_blake2b_update(&grand, md, outlen);
            }
        }
        uint8_t grand_digest[32]{};
        crypto_blake2b_final(&grand, grand_digest);
        const auto exp_app_e = HexToBytesI1(
            "c23a7800d98123bd10f506c61e29da5603d763b8bbad2e737f5e765a7bccd475");
        CHECK(std::memcmp(grand_digest, exp_app_e.data(), 32u) == 0);
    }

    // Keyed BLAKE2b VioNetCrypto::DeriveSubkey golden vectors (independently verified against Python hashlib.blake2b)
    {
        uint8_t mk[32]{};
        for (size_t i = 0; i < 32u; ++i) mk[i] = static_cast<uint8_t>(0x10u + i);
        uint8_t ctx[16]{};
        for (size_t i = 0; i < 16u; ++i) ctx[i] = static_cast<uint8_t>(0x01u + i);

        struct KdfVec { const char* domain; const char* expected_hex; };
        const KdfVec kvecs[7] = {
            {"ooo-vionet-hs-c2s-v3",      "24b8e0e9584d9b7ecbddc4e52bcbdad9a7e42afe041e8ffec80749619212d283"},
            {"ooo-vionet-hs-s2c-v3",      "6af11f1271c23ca3861ab7d56b118fe90832fe70fdb1c451347b3ebb1605022c"},
            {"ooo-vionet-session-root-v3","bf52887a8685ab2c755ce96ed97b87f0ad65ee540b8e45b29e774c7406aca7b6"},
            {"ooo-vionet-traffic-c2s-v3", "b2c97bba103205219936ab482942b783186ad6f96a032361a3209f48733fdd2b"},
            {"ooo-vionet-traffic-s2c-v3", "a1c44580a3f85dd02bbae4cafc7a909f4a327708a59c2ea6e3832984750eb3db"},
            {"ooo-drv-c2s-v3",            "aecaab541a7fc8a2c3729c51168738c7af989a88a4972b8bdf48e4ce1930688f"},
            {"ooo-drv-s2c-v3",            "f868924cf5cfeb72b4ca61256c553da852eef54da5358c4de9d98c57d5a9133e"},
        };
        for (const auto& kv : kvecs) {
            uint8_t out_k[32]{};
            CHECK(VioNetCrypto::DeriveSubkey(mk, kv.domain, ctx, sizeof(ctx), out_k));
            const auto exp = HexToBytesI1(kv.expected_hex);
            CHECK(std::memcmp(out_k, exp.data(), 32u) == 0);
        }
    }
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

    // Production transport approved by repository owner sign-off on commit c29c3bc (Issue #1)
    CHECK(VioNetCrypto::IsProductionTransportApproved());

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
    VioNetCryptoTestAccess::SetSendNonce(tx, VioNetCrypto::kAutoRekeyPacketThreshold);
    CHECK(tx.NeedsRekey());
    VioNetCryptoTestAccess::SetSendNonce(tx, VioNetCrypto::kMaxPacketsPerKey);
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
    udpSrv->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(udpSrv->StartServerUdp(0, sharedKey));
    const uint16_t udpPort = udpSrv->GetBoundUdpPort();
    CHECK(udpPort > 0u);

    UVioNetDriver* rogue = NewObject<UVioNetDriver>();
    rogue->SetAllowUnapprovedDevelopmentTransport(true);
    rogue->SetAllowInsecurePlaintextForDevelopment(true);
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
    self_drv->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(self_drv->SetEncryptionKey(key));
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
    server->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(server->StartServerUdp(0, sharedKey));
    const uint16_t srvPort = server->GetBoundUdpPort();
    CHECK(srvPort > 0u);

    UVioNetDriver* cliRaw = NewObject<UVioNetDriver>();
    cliRaw->SetAllowUnapprovedDevelopmentTransport(true);
    cliRaw->SetAllowInsecurePlaintextForDevelopment(true);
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
    mitmSrv->SetAllowUnapprovedDevelopmentTransport(true);
    mitmSrv->SetAllowInsecurePlaintextForDevelopment(true);
    CHECK(mitmSrv->BindUdp(0));
    const uint16_t mitmPort = mitmSrv->GetBoundUdpPort();
    CHECK(mitmPort > 0u);

    UWorld* cliWorld = NewObject<UWorld>();
    UVioNetSession* client = NewObject<UVioNetSession>();
    client->SetAllowUnapprovedDevelopmentTransport(true);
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

    // 1. Approved production gate still enforces mandatory non-zero keys (zero plaintext fallback)
    //    and allows default encrypted UDP startup without development opt-in.
    CHECK(VioNetCrypto::IsProductionTransportApproved());
    UVioNetSession* prodSess = NewObject<UVioNetSession>();
    CHECK(prodSess->GetRequireProductionApprovedTransport());
    CHECK(!prodSess->StartServerUdp(0, nullptr));
    CHECK(!prodSess->ConnectUdp("127.0.0.1", 40000, nullptr));
    CHECK(prodSess->StartServerUdp(0, key));
    CHECK(prodSess->GetBoundUdpPort() > 0u);
    prodSess->Disconnect();

    UVioNetDriver* prodDrv = NewObject<UVioNetDriver>();
    CHECK(prodDrv->GetRequireProductionApprovedTransport());
    CHECK(!prodDrv->GetAllowInsecurePlaintextForDevelopment());
    CHECK(!prodDrv->BindUdp(0));
    CHECK(!prodDrv->EnableMultiClientServer(0));
    CHECK(prodDrv->SetEncryptionKey(key));
    CHECK(prodDrv->BindUdp(0));
    CHECK(prodDrv->GetBoundUdpPort() > 0u);
    prodDrv->CloseUdp();
    CHECK(prodDrv->EnableMultiClientServer(0));
    CHECK(prodDrv->GetBoundUdpPort() > 0u);
    prodDrv->CloseUdp();

    // 2. Salt-oscillation replay defense with a raw UDP capture/replay MITM socket
    //    (exercising default production-approved encrypted path directly)
    UVioNetDriver* rxDrv = NewObject<UVioNetDriver>();
    CHECK(rxDrv->SetEncryptionKey(key));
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
    CHECK(txDrv->SetEncryptionKey(key));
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

// ============================================================================
// 10. Default Fail-Closed Enforcement Across EngineHost, MCP & Raw Drivers
// ============================================================================
OOO_TEST(Issue1_DefaultFailClosedEnforcementAndEntryPoints) {
    const std::string validHex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const std::string zeroHex(64u, '0');
    const std::string badHex = "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz";
    uint8_t zeroKey[32]{};
    uint8_t validKey[32]{};
    for (size_t i = 0; i < 32u; ++i) validKey[i] = static_cast<uint8_t>(0x33u + i);

    // 1. UVioNetDriver & UVioNetSession reject null/all-zero keys and fail closed on UDP without a valid key
    //    both by default and with development opt-in (no silent plaintext UDP!)
    UVioNetDriver* rawDrv = NewObject<UVioNetDriver>();
    CHECK(rawDrv->GetRequireProductionApprovedTransport());
    CHECK(!rawDrv->GetAllowInsecurePlaintextForDevelopment());
    CHECK(!rawDrv->SetEncryptionKey(nullptr));
    CHECK(!rawDrv->SetEncryptionKey(zeroKey));
    CHECK(!rawDrv->BindUdp(0));
    CHECK(!rawDrv->EnableMultiClientServer(0));
    rawDrv->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(!rawDrv->BindUdp(0));
    CHECK(!rawDrv->EnableMultiClientServer(0));

    UVioNetSession* rawSess = NewObject<UVioNetSession>();
    CHECK(rawSess->GetRequireProductionApprovedTransport());
    CHECK(!rawSess->StartServer(nullptr));
    CHECK(!rawSess->StartServer(zeroKey));
    CHECK(!rawSess->StartServerUdp(0, nullptr));
    CHECK(!rawSess->StartServerUdp(0, zeroKey));
    CHECK(!rawSess->ConnectUdp("127.0.0.1", 40000, nullptr));
    CHECK(!rawSess->ConnectUdp("127.0.0.1", 40000, zeroKey));
    rawSess->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(!rawSess->StartServerUdp(0, nullptr));
    CHECK(!rawSess->StartServerUdp(0, zeroKey));
    CHECK(!rawSess->ConnectUdp("127.0.0.1", 40000, nullptr));
    CHECK(!rawSess->ConnectUdp("127.0.0.1", 40000, zeroKey));

    // 2. EngineHost::ConfigureAndStartHostNetDriver actual entry point
    UWorld* hostWorld = NewObject<UWorld>();
    UVioNetDriver* outDrv = nullptr;
    std::string outMode, outErr;

    // Missing, short, malformed, or all-zero --net-key MUST fail closed both by default and with dev opt-in
    for (const bool allowDev : {false, true}) {
        for (const std::string& badKeyStr : {std::string(""), std::string("1234"), badHex, zeroHex}) {
            RunOptions ro{};
            ro.dedicated_server = true;
            ro.listen_port = 0;
            ro.net_key_hex = badKeyStr;
            ro.allow_unapproved_dev_net = allowDev;
            CHECK(!ConfigureAndStartHostNetDriver(hostWorld, ro, outDrv, outMode, outErr));
            CHECK(outDrv == nullptr);
            CHECK(!outErr.empty());
        }
    }
    // Default (allow_unapproved_dev_net=false) + valid non-zero key succeeds for dedicated server & client!
    UVioNetDriver* srvHostDrv = nullptr;
    {
        RunOptions ro{};
        ro.dedicated_server = true;
        ro.listen_port = 0;
        ro.net_key_hex = validHex;
        ro.allow_unapproved_dev_net = false;
        CHECK(ConfigureAndStartHostNetDriver(hostWorld, ro, srvHostDrv, outMode, outErr));
        CHECK(srvHostDrv != nullptr);
        CHECK_EQ(outMode, std::string("dedicated_server"));
        CHECK(srvHostDrv->IsEncryptionEnabled());
        CHECK(srvHostDrv->GetBoundUdpPort() > 0u);
    }
    UVioNetDriver* cliHostDrv = nullptr;
    {
        RunOptions ro{};
        ro.connect_host = "127.0.0.1";
        ro.connect_port = srvHostDrv->GetBoundUdpPort();
        ro.net_key_hex = validHex;
        ro.allow_unapproved_dev_net = false;
        CHECK(ConfigureAndStartHostNetDriver(hostWorld, ro, cliHostDrv, outMode, outErr));
        CHECK(cliHostDrv != nullptr);
        CHECK_EQ(outMode, std::string("client"));
        CHECK(cliHostDrv->IsEncryptionEnabled());
        cliHostDrv->CloseUdp();
    }
    srvHostDrv->CloseUdp();

    // 3. McpServer net_start_listen_server & net_connect_client actual entry points
    McpServer mcp;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 90;
    CHECK(mcp.Initialize(cfg));
    (void)mcp.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    auto callMcpTool = [&](int id, const std::string& name, const std::string& argsJson) -> TSharedPtr<FJsonObject> {
        const std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
            ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
            "\",\"arguments\":" + argsJson + "}}";
        const std::string raw = mcp.HandleJsonRpcMessage(req);
        TSharedPtr<FJsonObject> env;
        if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(raw)), env) || !env.IsValid()) return nullptr;
        const TSharedPtr<FJsonObject>* res = nullptr;
        const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
        if (!env->TryGetObjectField(TEXT("result"), res) || !(*res)->TryGetArrayField(TEXT("content"), content) || content->Num() == 0) {
            return nullptr;
        }
        FString txt;
        if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
        TSharedPtr<FJsonObject> parsed;
        FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), parsed);
        return parsed;
    };

    // Missing / malformed / all-zero key MUST fail closed both by default and with allow_unapproved_dev_transport=true
    auto r1 = callMcpTool(1, "net_start_listen_server", "{\"port\":0}");
    CHECK(r1.IsValid() && !r1->GetBoolField(TEXT("ok")));
    auto r2 = callMcpTool(2, "net_start_listen_server", "{\"port\":0,\"encryption_key_hex\":\"" + badHex + "\"}");
    CHECK(r2.IsValid() && !r2->GetBoolField(TEXT("ok")));
    auto r3 = callMcpTool(3, "net_start_listen_server", "{\"port\":0,\"encryption_key_hex\":\"" + zeroHex + "\"}");
    CHECK(r3.IsValid() && !r3->GetBoolField(TEXT("ok")));
    auto r4 = callMcpTool(4, "net_start_listen_server", "{\"port\":0,\"allow_unapproved_dev_transport\":true}");
    CHECK(r4.IsValid() && !r4->GetBoolField(TEXT("ok")));
    auto r5 = callMcpTool(5, "net_start_listen_server",
        "{\"port\":0,\"encryption_key_hex\":\"" + badHex + "\",\"allow_unapproved_dev_transport\":true}");
    CHECK(r5.IsValid() && !r5->GetBoolField(TEXT("ok")));
    auto r6 = callMcpTool(6, "net_start_listen_server",
        "{\"port\":0,\"encryption_key_hex\":\"" + zeroHex + "\",\"allow_unapproved_dev_transport\":true}");
    CHECK(r6.IsValid() && !r6->GetBoolField(TEXT("ok")));

    // Default (WITHOUT allow_unapproved_dev_transport) + valid non-zero key succeeds and enforces encryption
    auto r7 = callMcpTool(7, "net_start_listen_server",
        "{\"port\":0,\"encryption_key_hex\":\"" + validHex + "\"}");
    CHECK(r7.IsValid() && r7->GetBoolField(TEXT("ok")) && r7->GetBoolField(TEXT("encrypted")));
    const int mcpSrvPort = static_cast<int>(r7->GetNumberField(TEXT("bound_port")));
    CHECK(mcpSrvPort > 0);

    // Client entry point: missing/malformed/zero key fails closed (default & dev opt-in); default + valid key succeeds
    auto c1 = callMcpTool(8, "net_connect_client",
        "{\"host\":\"127.0.0.1\",\"port\":" + std::to_string(mcpSrvPort) + "}");
    CHECK(c1.IsValid() && !c1->GetBoolField(TEXT("ok")));
    auto c2 = callMcpTool(9, "net_connect_client",
        "{\"host\":\"127.0.0.1\",\"port\":" + std::to_string(mcpSrvPort) +
        ",\"encryption_key_hex\":\"" + badHex + "\"}");
    CHECK(c2.IsValid() && !c2->GetBoolField(TEXT("ok")));
    auto c3 = callMcpTool(10, "net_connect_client",
        "{\"host\":\"127.0.0.1\",\"port\":" + std::to_string(mcpSrvPort) +
        ",\"encryption_key_hex\":\"" + zeroHex + "\"}");
    CHECK(c3.IsValid() && !c3->GetBoolField(TEXT("ok")));
    auto c4 = callMcpTool(11, "net_connect_client",
        "{\"host\":\"127.0.0.1\",\"port\":" + std::to_string(mcpSrvPort) +
        ",\"allow_unapproved_dev_transport\":true}");
    CHECK(c4.IsValid() && !c4->GetBoolField(TEXT("ok")));
    auto c5 = callMcpTool(12, "net_connect_client",
        "{\"host\":\"127.0.0.1\",\"port\":" + std::to_string(mcpSrvPort) +
        ",\"encryption_key_hex\":\"" + validHex + "\"}");
    CHECK(c5.IsValid() && c5->GetBoolField(TEXT("ok")) && c5->GetBoolField(TEXT("encrypted")));

    mcp.Shutdown();
}

// ============================================================================
// 11. Non-Evicting Key & Salt Lifetime Ceilings Across Rotation & Reconnect
// ============================================================================
OOO_TEST(Issue1_LifetimeCeilingsNonEvictingAndPrivateMutators) {
    // 1. VioNetCrypto non-evicting 256-key lifetime ceiling (zero FIFO eviction!)
    uint8_t k0[32]{};
    for (size_t i = 0; i < 32u; ++i) k0[i] = static_cast<uint8_t>(0x71u + i);
    VioNetCrypto ctx(k0, EVioNetCryptoDirection::ClientToServer, 1u);
    CHECK_EQ(ctx.GetRecordedKeyTupleCount(), 1u);

    for (size_t i = 1; i < VioNetCrypto::kMaxKeyLifetimeRotations; ++i) {
        CHECK(ctx.Rekey());
    }
    CHECK_EQ(ctx.GetRecordedKeyTupleCount(), VioNetCrypto::kMaxKeyLifetimeRotations);
    CHECK_EQ(ctx.GetKeyEpoch(), static_cast<uint32_t>(VioNetCrypto::kMaxKeyLifetimeRotations));

    // 257th rotation and any fresh SetTrafficKey MUST fail closed (never evict k0!)
    CHECK(!ctx.Rekey());
    uint8_t kFresh[32]{};
    for (size_t i = 0; i < 32u; ++i) kFresh[i] = static_cast<uint8_t>(0xE0u + i);
    CHECK(!ctx.SetTrafficKey(kFresh, 999u, EVioNetCryptoDirection::ClientToServer));
    // Reinstalling k0 (oldest tuple) MUST still be rejected!
    CHECK(!ctx.SetTrafficKey(k0, 1u, EVioNetCryptoDirection::ClientToServer));
    // Even after Clear(), k0 MUST NOT be reinstallable on the same context!
    ctx.Clear();
    CHECK(!ctx.SetTrafficKey(k0, 1u, EVioNetCryptoDirection::ClientToServer));

    // 2. UVioNetDriver non-evicting 4,096 retired-salt ceiling (receive + send + reconnect)
    uint8_t masterA[32]{};
    uint8_t masterB[32]{};
    for (size_t i = 0; i < 32u; ++i) {
        masterA[i] = static_cast<uint8_t>(0x41u + i);
        masterB[i] = static_cast<uint8_t>(0x91u + i);
    }

    UVioNetDriver* rx = NewObject<UVioNetDriver>();
    UVioNetDriver* tx = NewObject<UVioNetDriver>();
    rx->SetAllowUnapprovedDevelopmentTransport(true);
    tx->SetAllowUnapprovedDevelopmentTransport(true);
    rx->SetTransportRole(EVioNetDriverRole::Responder);
    tx->SetTransportRole(EVioNetDriverRole::Initiator);
    CHECK(rx->SetEncryptionKey(masterA));
    CHECK(tx->SetEncryptionKey(masterA));
    tx->ConnectLoopback(rx);

    const Uuid7 tgt = Uuid7::New();
    std::vector<FVioRpcMessage> rpcs;

    // Build an explicit wire-replay copy of salt #0 using raw VioNetCrypto so we can verify
    // salt #0 is NEVER evicted even after 4,096 subsequent rotations!
    auto buildSignedDriverFrame = [&](const uint8_t mkey[32], const std::array<uint8_t, 16>& salt) {
        uint8_t subkey[32]{};
        CHECK(VioNetCrypto::DeriveSubkey(mkey, "ooo-drv-c2s-v3", salt.data(), salt.size(), subkey));
        VioNetCrypto c(subkey, EVioNetCryptoDirection::ClientToServer, 1u);
        VioNetCrypto::WipeMemory(subkey, sizeof(subkey));

        FNetBitWriter body;
        body.WriteBits(1u, 8); // kPacketTypeRpc
        body.WriteUuid(Uuid7::New());
        body.WriteUuid(tgt);
        body.WriteString("BoundTest");
        body.WriteBit(false);
        body.WriteUInt32(1u);
        body.WriteUInt32(1u);
        const uint8_t b = 0x42u;
        body.WriteBytes(&b, 1u);

        FNetBitWriter plain;
        plain.WriteBits(0x564Eu, 16); // kPacketMagic
        plain.WriteUInt32(1u);
        plain.WriteUInt32(0u);
        plain.WriteUInt64(0u);
        const auto& db = body.GetBuffer();
        plain.WriteUInt32(static_cast<uint32_t>(db.size()));
        plain.WriteBytes(db.data(), db.size());

        uint8_t hdr[20]{};
        hdr[0] = 0x03u;
        hdr[1] = 0xEEu;
        hdr[2] = 3u;
        hdr[3] = static_cast<uint8_t>(EVioNetCryptoDirection::ClientToServer);
        std::memcpy(hdr + 4, salt.data(), 16u);

        std::vector<uint8_t> enc, wire;
        CHECK(c.EncryptPacket(plain.GetBuffer().data(), plain.GetBuffer().size(), enc, hdr, sizeof(hdr)));
        wire.insert(wire.end(), hdr, hdr + sizeof(hdr));
        wire.insert(wire.end(), enc.begin(), enc.end());
        return wire;
    };

    // Deliver initial salt #0 via UDP so we retain wire0 for an explicit post-4096 oldest-salt replay test
    CHECK(rx->BindUdp(0));
    const uint16_t rxInitPort = rx->GetBoundUdpPort();
    const test_socket_t initSfd = ::socket(AF_INET, SOCK_DGRAM, 0);
    CHECK(initSfd != kInvalidTestSock);
    sockaddr_in initDst{};
    initDst.sin_family = AF_INET;
    initDst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    initDst.sin_port = htons(rxInitPort);
    std::array<uint8_t, 16> salt0{};
    CHECK(FillCryptoRandomBytes(salt0.data(), salt0.size()));
    const std::vector<uint8_t> wire0 = buildSignedDriverFrame(masterA, salt0);
    CHECK(::sendto(initSfd, reinterpret_cast<const char*>(wire0.data()),
                   static_cast<int>(wire0.size()), 0,
                   reinterpret_cast<const sockaddr*>(&initDst), sizeof(initDst)) ==
          static_cast<int>(wire0.size()));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK_EQ(rx->PollIncoming(rpcs, nullptr), 1u);
    CHECK_EQ(rx->GetRetiredRecvSaltCount(), 0u);
    TestCloseSock(initSfd);
    // CloseUdp() retires active salt0 into RetiredRecvSalts_ (#1)
    rx->CloseUdp();
    CHECK_EQ(rx->GetRetiredRecvSaltCount(), 1u);

    // First loopback packet from tx installs tx's initial salt (1 retired so far: salt0)
    CHECK(tx->SendRpc(tgt, "Salt1", {'1'}, false).IsValid());
    rpcs.clear();
    CHECK_EQ(rx->PollIncoming(rpcs, nullptr), 1u);
    CHECK_EQ(rx->GetRetiredRecvSaltCount(), 1u);

    // Perform remaining kMaxRetiredSalts - 2 (4094) loopback rotations -> 4095 retired + 1 active
    for (size_t i = 1; i < UVioNetDriver::kMaxRetiredSalts - 1u; ++i) {
        CHECK(tx->Rekey());
        CHECK(tx->SendRpc(tgt, "SaltN", {'N'}, false).IsValid());
        rpcs.clear();
        CHECK_EQ(rx->PollIncoming(rpcs, nullptr), 1u);
    }
    CHECK_EQ(rx->GetRetiredRecvSaltCount(), UVioNetDriver::kMaxRetiredSalts - 1u);

    // CloseUdp() retires the active salt into slot #4096 (exact kMaxRetiredSalts); re-BindUdp()
    // succeeds with all 4096 retired salts preserved!
    rx->CloseUdp();
    CHECK_EQ(rx->GetRetiredRecvSaltCount(), UVioNetDriver::kMaxRetiredSalts);
    CHECK(!rx->IsMasterKeyLifetimeExhausted());
    CHECK(rx->BindUdp(0));

    // Exhaust tx's remaining 2 Rekey() slots to hit exact kMaxRetiredSalts (4096) sender rotations
    CHECK(tx->Rekey());
    CHECK(tx->Rekey());
    CHECK_EQ(tx->GetTxSaltRotationCount(), UVioNetDriver::kMaxRetiredSalts);
    CHECK(!tx->Rekey());
    // Reinstalling the SAME master key or role-rebuild at the limit MUST fail closed!
    CHECK(!tx->SetEncryptionKey(masterA));
    CHECK(!tx->SetTransportRole(EVioNetDriverRole::Responder));
    CHECK(tx->GetTransportRole() == EVioNetDriverRole::Initiator);

    // On rx (4096 retired salts, 0 active):
    // 1. Replaying oldest retired salt #0 (wire0) MUST be rejected (never evicted!).
    // 2. One final fresh salt (#4097) may become active (0 additional retirements).
    // 3. A subsequent 4098th salt (overflowWire) MUST fail closed (would exceed 4096 retired!).
    std::array<uint8_t, 16> finalSalt{}, overflowSalt{};
    CHECK(FillCryptoRandomBytes(finalSalt.data(), finalSalt.size()));
    CHECK(FillCryptoRandomBytes(overflowSalt.data(), overflowSalt.size()));
    const std::vector<uint8_t> finalWire = buildSignedDriverFrame(masterA, finalSalt);
    const std::vector<uint8_t> overflowWire = buildSignedDriverFrame(masterA, overflowSalt);
    const uint64_t failBeforeReplay = rx->GetDecryptionFailureCount();
    const uint16_t rxPort = rx->GetBoundUdpPort();
    const test_socket_t sfd = ::socket(AF_INET, SOCK_DGRAM, 0);
    CHECK(sfd != kInvalidTestSock);
    sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    dst.sin_port = htons(rxPort);
    // Replay oldest retired salt #0 -> REJECTED!
    CHECK(::sendto(sfd, reinterpret_cast<const char*>(wire0.data()),
                   static_cast<int>(wire0.size()), 0,
                   reinterpret_cast<const sockaddr*>(&dst), sizeof(dst)) ==
          static_cast<int>(wire0.size()));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(rx->PollIncoming(rpcs, nullptr), 0u);
    CHECK(rx->GetDecryptionFailureCount() > failBeforeReplay);

    // Accept final active salt #4097
    CHECK(::sendto(sfd, reinterpret_cast<const char*>(finalWire.data()),
                   static_cast<int>(finalWire.size()), 0,
                   reinterpret_cast<const sockaddr*>(&dst), sizeof(dst)) ==
          static_cast<int>(finalWire.size()));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(rx->PollIncoming(rpcs, nullptr), 1u);

    // Attempt 4098th distinct salt -> FAILS CLOSED (cannot retire #4097 past 4096)!
    const uint64_t failBeforeOverflow = rx->GetDecryptionFailureCount();
    CHECK(::sendto(sfd, reinterpret_cast<const char*>(overflowWire.data()),
                   static_cast<int>(overflowWire.size()), 0,
                   reinterpret_cast<const sockaddr*>(&dst), sizeof(dst)) ==
          static_cast<int>(overflowWire.size()));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(rx->PollIncoming(rpcs, nullptr), 0u);
    CHECK(rx->GetDecryptionFailureCount() > failBeforeOverflow);

    // Context rebuild & same-key reinstall while #4097 is active at cap MUST fail closed atomically!
    CHECK(!rx->SetEncryptionKey(masterA));
    CHECK(!rx->SetTransportRole(EVioNetDriverRole::Initiator));
    CHECK(rx->GetTransportRole() == EVioNetDriverRole::Responder);

    // CloseUdp() while #4097 cannot fit into 4096 retired slots exhausts master key lifetime ->
    // re-BindUdp() under masterA fails closed until a distinct new master key (masterB) is installed!
    rx->CloseUdp();
    CHECK(rx->IsMasterKeyLifetimeExhausted());
    CHECK(!rx->BindUdp(0));

    // Installing a DISTINCT new master key (masterB) starts a clean budget!
    CHECK(rx->SetEncryptionKey(masterB));
    CHECK(tx->SetEncryptionKey(masterB));
    CHECK(!rx->IsMasterKeyLifetimeExhausted());
    CHECK_EQ(rx->GetRetiredRecvSaltCount(), 0u);
    CHECK_EQ(tx->GetTxSaltRotationCount(), 0u);
    CHECK(tx->Rekey());

    TestCloseSock(sfd);
    rx->CloseUdp();
    tx->DisconnectLoopback();
}

// ============================================================================
// 12. Real Packet-Loss Rekey Drop & RekeyAck Drop + Same-Client Reconnect (CI)
// ============================================================================
OOO_TEST(Issue1_RekeyPacketDropAndAckDropWithSameClientReconnect) {
    uint8_t sharedKey[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < sizeof(sharedKey); ++i) sharedKey[i] = static_cast<uint8_t>(0x9Au + i);

    auto runDropScenario = [&](bool dropInitialRekey) {
        UWorld* srvWorld = NewObject<UWorld>();
        UWorld* cliWorld = NewObject<UWorld>();
        UVioNetSession* server = NewObject<UVioNetSession>();
        CHECK(server->StartServer(sharedKey, 2000.0));
        UVioNetSession* client = NewObject<UVioNetSession>();
        CHECK(client->ConnectLoopbackToServer(server, sharedKey));

        double t = 0.0;
        for (int i = 0; i < 6; ++i) {
            t += 0.05;
            client->TickClient(cliWorld, t);
            server->TickServer(srvWorld, t);
        }
        CHECK(client->IsClientConnected());
        const Uuid7 firstCid = client->GetLocalClientId();
        CHECK_EQ(server->GetClientKeyEpoch(firstCid), 1u);
        CHECK_EQ(client->GetLocalKeyEpoch(), 1u);

        FVioNetImpairmentConfig dropAll{};
        dropAll.packet_loss_rate = 1.0f;
        FVioNetImpairmentConfig noLoss{};
        noLoss.packet_loss_rate = 0.0f;

        if (dropInitialRekey) {
            // Drop the initial server->client Rekey packet
            CHECK(server->SetServerClientImpairmentConfig(firstCid, dropAll));
            CHECK(server->RekeyClientSession(firstCid));
            CHECK(server->SetServerClientImpairmentConfig(firstCid, noLoss));

            // Client ticks immediately -> initial Rekey was truly dropped (still epoch 1)
            t += 0.05;
            client->TickClient(cliWorld, t);
            CHECK_EQ(client->GetLocalKeyEpoch(), 1u);
            CHECK(server->HasPendingClientRekey(firstCid));

            // Advance past HeartbeatIntervalSeconds so server retransmits cached PendingRekeyWireFrame
            t += server->HeartbeatIntervalSeconds + 0.1;
            server->TickServer(srvWorld, t);
            client->TickClient(cliWorld, t);
            CHECK_EQ(client->GetLocalKeyEpoch(), 2u);
            server->TickServer(srvWorld, t + 0.05);
            CHECK(!server->HasPendingClientRekey(firstCid));
            CHECK(!server->HasClientPreviousEpochKey(firstCid));
        } else {
            // Deliver initial Rekey, then drop the client->server RekeyAck(2) packet
            CHECK(server->RekeyClientSession(firstCid));
            CHECK(client->SetClientImpairmentConfig(dropAll));
            t += 0.05;
            client->TickClient(cliWorld, t);
            CHECK_EQ(client->GetLocalKeyEpoch(), 2u);
            CHECK(client->SetClientImpairmentConfig(noLoss));

            // Server did NOT receive RekeyAck(2) -> pending rekey & grace key still active
            t += 0.05;
            server->TickServer(srvWorld, t);
            CHECK(server->HasPendingClientRekey(firstCid));
            CHECK(server->HasClientPreviousEpochKey(firstCid));

            // Subsequent client->server epoch-2 traffic (heartbeat after HeartbeatIntervalSeconds)
            // proves epoch 2 and clears pending + grace key
            t += client->HeartbeatIntervalSeconds + 0.1;
            client->TickClient(cliWorld, t);
            server->TickServer(srvWorld, t);
            CHECK(!server->HasPendingClientRekey(firstCid));
            CHECK(!server->HasClientPreviousEpochKey(firstCid));
        }

        // Bidirectional epoch-2 messages succeed and wipe client's retired epoch-1 grace key
        const std::vector<uint8_t> s2cMsg = {'s', '2', 'c', '-', 'e', '2'};
        const std::vector<uint8_t> c2sMsg = {'c', '2', 's', '-', 'e', '2'};
        CHECK(server->SendMessageToClient(firstCid, s2cMsg).IsValid());
        CHECK(client->SendMessageToServer(c2sMsg).IsValid());
        t += 0.05;
        client->TickClient(cliWorld, t);
        server->TickServer(srvWorld, t);
        CHECK(!client->HasLocalPreviousEpochKey());
        CHECK(!server->HasClientPreviousEpochKey(firstCid));

        std::vector<FVioNetCustomMessage> cliRx, srvRx;
        client->DrainReceivedMessages(cliRx);
        server->DrainReceivedMessages(srvRx);
        CHECK_EQ(cliRx.size(), 1u);
        if (!cliRx.empty()) CHECK(cliRx[0].Payload == s2cMsg);
        CHECK_EQ(srvRx.size(), 1u);
        if (!srvRx.empty()) CHECK(srvRx[0].Payload == c2sMsg);

        // Reconnect the SAME client object with a brand-new UUIDv7 ClientId & fresh X25519 session
        client->Disconnect();
        CHECK(client->ConnectLoopbackToServer(server, sharedKey));
        const Uuid7 secondCid = client->GetLocalClientId();
        CHECK(secondCid.IsValid());
        CHECK(secondCid != firstCid);
        for (int i = 0; i < 6; ++i) {
            t += 0.05;
            client->TickClient(cliWorld, t);
            server->TickServer(srvWorld, t);
        }
        CHECK(client->IsClientConnected());
        CHECK_EQ(client->GetLocalKeyEpoch(), 1u);
        CHECK_EQ(server->GetClientKeyEpoch(secondCid), 1u);

        const std::vector<uint8_t> reconnMsg = {'r', 'e', 'c', 'o', 'n', 'n'};
        CHECK(client->SendMessageToServer(reconnMsg).IsValid());
        t += 0.05;
        server->TickServer(srvWorld, t);
        srvRx.clear();
        server->DrainReceivedMessages(srvRx);
        CHECK_EQ(srvRx.size(), 1u);
        if (!srvRx.empty()) {
            CHECK(srvRx[0].SenderClientId == secondCid);
            CHECK(srvRx[0].Payload == reconnMsg);
        }

        client->Disconnect();
        server->Disconnect();
    };

    runDropScenario(/*dropInitialRekey=*/true);
    runDropScenario(/*dropInitialRekey=*/false);
}

// ============================================================================
// 13. UVioNetSession Server Replies to Observed UDP Source Endpoint (Off-Host Ready)
// ============================================================================
OOO_TEST(Issue1_SessionUdpReplyUsesObservedSourceEndpoint) {
    uint8_t sharedKey[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < sizeof(sharedKey); ++i) sharedKey[i] = static_cast<uint8_t>(0xD4u + i);

    UWorld* srvWorld = NewObject<UWorld>();
    UVioNetSession* server = NewObject<UVioNetSession>();
    server->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(server->StartServerUdp(0, sharedKey));
    const uint16_t srvPort = server->GetBoundUdpPort();
    CHECK(srvPort > 0u);

    UVioNetDriver* cliRaw = NewObject<UVioNetDriver>();
    cliRaw->SetAllowUnapprovedDevelopmentTransport(true);
    cliRaw->SetAllowInsecurePlaintextForDevelopment(true);
    CHECK(cliRaw->BindUdp(0));
    const uint16_t actualCliPort = cliRaw->GetBoundUdpPort();
    CHECK(actualCliPort > 0u);
    CHECK(cliRaw->SetRemoteUdp("127.0.0.1", srvPort));

    const Uuid7 cid = Uuid7::New();
    std::array<uint8_t, 16> salt{};
    CHECK(FillCryptoRandomBytes(salt.data(), salt.size()));
    uint8_t ephSec[32]{}, ephPub[32]{};
    CHECK(VioNetCrypto::GenerateX25519Keypair(ephSec, ephPub));
    VioNetCrypto::WipeMemory(ephSec, sizeof(ephSec));

    uint8_t hsCtx[1u + 16u + 16u]{};
    hsCtx[0] = UVioNetSession::kSessionProtocolVersion;
    std::memcpy(hsCtx + 1, cid.raw.bytes, 16);
    std::memcpy(hsCtx + 17, salt.data(), 16);
    uint8_t hsC2s[32]{};
    CHECK(VioNetCrypto::DeriveSubkey(sharedKey, "ooo-vionet-hs-c2s-v3", hsCtx, sizeof(hsCtx), hsC2s));
    VioNetCrypto hsTx(hsC2s, EVioNetCryptoDirection::ClientToServer, 1u);
    VioNetCrypto::WipeMemory(hsC2s, sizeof(hsC2s));

    // Deliberately claim a spoofed UDP port (9999) inside the Connect body;
    // server MUST reply to the observed recvfrom UDP source host & actualCliPort!
    const uint16_t spoofedPort = (actualCliPort == 9999u) ? 9998u : 9999u;
    std::vector<uint8_t> pt;
    pt.push_back(1u); // Connect
    pt.push_back(UVioNetSession::kSessionProtocolVersion);
    for (int i = 0; i < 8; ++i) pt.push_back(static_cast<uint8_t>(0x10 + i));
    pt.push_back(static_cast<uint8_t>(spoofedPort & 0xFFu));
    pt.push_back(static_cast<uint8_t>((spoofedPort >> 8u) & 0xFFu));
    pt.insert(pt.end(), ephPub, ephPub + 32);

    std::vector<uint8_t> hdr;
    hdr.push_back(UVioNetSession::kSessionProtocolVersion);
    hdr.push_back(0u);
    hdr.insert(hdr.end(), cid.raw.bytes, cid.raw.bytes + 16);
    hdr.insert(hdr.end(), salt.begin(), salt.end());

    std::vector<uint8_t> enc, wire;
    CHECK(hsTx.EncryptPacket(pt.data(), pt.size(), enc, hdr.data(), hdr.size()));
    wire.insert(wire.end(), hdr.begin(), hdr.end());
    wire.insert(wire.end(), enc.begin(), enc.end());

    cliRaw->SendRpc(server->SessionId, "VioNetFrame", wire, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    server->TickServer(srvWorld, 0.1);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    // Verify server recorded the observed recvfrom IP & port (NOT spoofedPort) and Challenge arrived!
    CHECK_EQ(server->GetServerClientReplyHost(cid), std::string("127.0.0.1"));
    CHECK_EQ(server->GetServerClientReplyPort(cid), actualCliPort);
    std::vector<FVioRpcMessage> chalRx;
    CHECK_EQ(cliRaw->PollIncoming(chalRx, nullptr), 1u);
    CHECK_EQ(chalRx[0].source_host, std::string("127.0.0.1"));
    CHECK(chalRx[0].source_port > 0u);

    // Missing UDP endpoint metadata (empty source_host or source_port == 0) MUST fail closed
    // with ZERO fallback to loopback or the client-advertised body port!
    {
        const Uuid7 cidNoHost = Uuid7::New();
        std::array<uint8_t, 16> saltNoHost{};
        CHECK(FillCryptoRandomBytes(saltNoHost.data(), saltNoHost.size()));
        uint8_t ctx2[1u + 16u + 16u]{};
        ctx2[0] = UVioNetSession::kSessionProtocolVersion;
        std::memcpy(ctx2 + 1, cidNoHost.raw.bytes, 16);
        std::memcpy(ctx2 + 17, saltNoHost.data(), 16);
        uint8_t k2[32]{};
        CHECK(VioNetCrypto::DeriveSubkey(sharedKey, "ooo-vionet-hs-c2s-v3", ctx2, sizeof(ctx2), k2));
        VioNetCrypto tx2(k2, EVioNetCryptoDirection::ClientToServer, 1u);
        VioNetCrypto::WipeMemory(k2, sizeof(k2));

        std::vector<uint8_t> hdr2;
        hdr2.push_back(UVioNetSession::kSessionProtocolVersion);
        hdr2.push_back(0u);
        hdr2.insert(hdr2.end(), cidNoHost.raw.bytes, cidNoHost.raw.bytes + 16);
        hdr2.insert(hdr2.end(), saltNoHost.begin(), saltNoHost.end());
        std::vector<uint8_t> enc2, wire2;
        CHECK(tx2.EncryptPacket(pt.data(), pt.size(), enc2, hdr2.data(), hdr2.size()));
        wire2.insert(wire2.end(), hdr2.begin(), hdr2.end());
        wire2.insert(wire2.end(), enc2.begin(), enc2.end());

        FVioRpcMessage missingHostRpc;
        missingHostRpc.function_name = "VioNetFrame";
        missingHostRpc.payload = wire2;
        missingHostRpc.source_host = "";
        missingHostRpc.source_port = actualCliPort;

        const uint64_t rejBefore = server->GetRejectedFrameCount();
        VioNetSessionTestAccess::InjectServerUdpMessages(*server, {missingHostRpc}, 0.2);
        CHECK(server->GetRejectedFrameCount() > rejBefore);
        CHECK(server->GetServerClientReplyHost(cidNoHost).empty());
        CHECK_EQ(server->GetServerClientReplyPort(cidNoHost), 0u);

        FVioRpcMessage missingPortRpc = missingHostRpc;
        missingPortRpc.source_host = "127.0.0.1";
        missingPortRpc.source_port = 0u;
        const uint64_t rejBefore2 = server->GetRejectedFrameCount();
        VioNetSessionTestAccess::InjectServerUdpMessages(*server, {missingPortRpc}, 0.3);
        CHECK(server->GetRejectedFrameCount() > rejBefore2);
        CHECK(server->GetServerClientReplyHost(cidNoHost).empty());
        CHECK_EQ(server->GetServerClientReplyPort(cidNoHost), 0u);
    }

    cliRaw->CloseUdp();
    server->Disconnect();
}

// ============================================================================
// 14. Multi-Client UVioNetDriver Full Master-Key Lifetime & Rebuild Limits
// ============================================================================
OOO_TEST(Issue1_MultiClientDriverFullKeyLifetimeAndRebuildLimits) {
    uint8_t masterA[32]{};
    uint8_t masterB[32]{};
    for (size_t i = 0; i < 32u; ++i) {
        masterA[i] = static_cast<uint8_t>(0x51u + i);
        masterB[i] = static_cast<uint8_t>(0xA5u + i);
    }

    const Uuid7 tgt = Uuid7::New();
    auto buildClientFrame = [&](const uint8_t mkey[32], const std::array<uint8_t, 16>& salt, const std::string& fn) {
        uint8_t subkey[32]{};
        CHECK(VioNetCrypto::DeriveSubkey(mkey, "ooo-drv-c2s-v3", salt.data(), salt.size(), subkey));
        VioNetCrypto c(subkey, EVioNetCryptoDirection::ClientToServer, 1u);
        VioNetCrypto::WipeMemory(subkey, sizeof(subkey));

        FNetBitWriter body;
        body.WriteBits(1u, 8); // kPacketTypeRpc
        body.WriteUuid(Uuid7::New());
        body.WriteUuid(tgt);
        body.WriteString(fn);
        body.WriteBit(false);
        body.WriteUInt32(1u);
        body.WriteUInt32(1u);
        const uint8_t b = 0x77u;
        body.WriteBytes(&b, 1u);

        FNetBitWriter plain;
        plain.WriteBits(0x564Eu, 16); // kPacketMagic
        plain.WriteUInt32(1u);
        plain.WriteUInt32(0u);
        plain.WriteUInt64(0u);
        const auto& db = body.GetBuffer();
        plain.WriteUInt32(static_cast<uint32_t>(db.size()));
        plain.WriteBytes(db.data(), db.size());

        uint8_t hdr[20]{};
        hdr[0] = 0x03u;
        hdr[1] = 0xEEu;
        hdr[2] = 3u;
        hdr[3] = static_cast<uint8_t>(EVioNetCryptoDirection::ClientToServer);
        std::memcpy(hdr + 4, salt.data(), 16u);

        std::vector<uint8_t> enc, wire;
        CHECK(c.EncryptPacket(plain.GetBuffer().data(), plain.GetBuffer().size(), enc, hdr, sizeof(hdr)));
        wire.insert(wire.end(), hdr, hdr + sizeof(hdr));
        wire.insert(wire.end(), enc.begin(), enc.end());
        return wire;
    };

    UVioNetDriver* srv = NewObject<UVioNetDriver>();
    srv->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(srv->SetTransportRole(EVioNetDriverRole::Responder));
    CHECK(srv->SetEncryptionKey(masterA));
    CHECK(srv->EnableMultiClientServer(0));
    uint16_t srvPort = srv->GetBoundUdpPort();
    CHECK(srvPort > 0u);

    auto makeUdpSender = [&]() {
        test_socket_t fd = ::socket(AF_INET, SOCK_DGRAM, 0);
        CHECK(fd != kInvalidTestSock);
        sockaddr_in b{};
        b.sin_family = AF_INET;
        b.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        b.sin_port = 0;
        CHECK_EQ(::bind(fd, reinterpret_cast<sockaddr*>(&b), sizeof(b)), 0);
        return fd;
    };
    auto sendToSrv = [&](test_socket_t fd, uint16_t port, const std::vector<uint8_t>& wire) {
        sockaddr_in dst{};
        dst.sin_family = AF_INET;
        dst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        dst.sin_port = htons(port);
        CHECK(::sendto(fd, reinterpret_cast<const char*>(wire.data()),
                       static_cast<int>(wire.size()), 0,
                       reinterpret_cast<const sockaddr*>(&dst), sizeof(dst)) ==
              static_cast<int>(wire.size()));
    };

    std::array<uint8_t, 16> saltA{}, saltB{}, saltC{};
    CHECK(FillCryptoRandomBytes(saltA.data(), saltA.size()));
    CHECK(FillCryptoRandomBytes(saltB.data(), saltB.size()));
    CHECK(FillCryptoRandomBytes(saltC.data(), saltC.size()));
    const std::vector<uint8_t> wireA = buildClientFrame(masterA, saltA, "PeerSaltA");
    const std::vector<uint8_t> wireB = buildClientFrame(masterA, saltB, "PeerSaltB");
    const std::vector<uint8_t> wireC = buildClientFrame(masterA, saltC, "PeerSaltC");

    // 1. Peer registers under saltA, rotates to saltB (retires saltA), then RemoveClientPeer retires saltB!
    const test_socket_t fd1 = makeUdpSender();
    sendToSrv(fd1, srvPort, wireA);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::vector<FVioRpcMessage> rpcs;
    CHECK_EQ(srv->PollIncoming(rpcs, nullptr), 1u);
    CHECK_EQ(srv->GetConnectedClientCount(), 1u);
    const Uuid7 peer1Id = srv->GetConnectedClientIds()[0];
    CHECK_EQ(srv->GetRetiredRecvSaltCount(), 0u);

    sendToSrv(fd1, srvPort, wireB);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(srv->PollIncoming(rpcs, nullptr), 1u);
    CHECK_EQ(srv->GetRetiredRecvSaltCount(), 1u); // saltA retired into unified driver history

    CHECK(srv->RemoveClientPeer(peer1Id));
    CHECK_EQ(srv->GetConnectedClientCount(), 0u);
    CHECK_EQ(srv->GetRetiredRecvSaltCount(), 2u); // saltB ALSO retired on peer removal!

    // Reconnecting peer from a NEW UDP socket replaying saltA or saltB MUST be rejected!
    const test_socket_t fd2 = makeUdpSender();
    const uint64_t failBeforeRemoveReplay = srv->GetDecryptionFailureCount();
    sendToSrv(fd2, srvPort, wireA);
    sendToSrv(fd2, srvPort, wireB);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(srv->PollIncoming(rpcs, nullptr), 0u);
    CHECK_EQ(srv->GetConnectedClientCount(), 0u);
    CHECK(srv->GetDecryptionFailureCount() >= failBeforeRemoveReplay + 2u);

    // 2. New peer connects under saltC -> CloseUdp() + EnableMultiClientServer(0) rebind under
    //    the SAME master key MUST retire saltC and reject replaying saltC!
    sendToSrv(fd2, srvPort, wireC);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(srv->PollIncoming(rpcs, nullptr), 1u);
    CHECK_EQ(srv->GetConnectedClientCount(), 1u);

    srv->CloseUdp();
    CHECK_EQ(srv->GetConnectedClientCount(), 0u);
    CHECK_EQ(srv->GetRetiredRecvSaltCount(), 3u); // saltC retired on CloseUdp()!
    CHECK(srv->EnableMultiClientServer(0));
    srvPort = srv->GetBoundUdpPort();

    const uint64_t failBeforeRebindReplay = srv->GetDecryptionFailureCount();
    sendToSrv(fd2, srvPort, wireC);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(srv->PollIncoming(rpcs, nullptr), 0u);
    CHECK_EQ(srv->GetConnectedClientCount(), 0u);
    CHECK(srv->GetDecryptionFailureCount() > failBeforeRebindReplay);

    // 3. Exhaust unified TxSaltRotationCount_ on multi-client server -> Rekey, SetTransportRole,
    //    SetEncryptionKey(same_key), RegisterClientPeer, and new UDP auto-registration MUST ALL fail closed!
    while (srv->GetTxSaltRotationCount() < UVioNetDriver::kMaxRetiredSalts) {
        CHECK(srv->Rekey());
    }
    CHECK_EQ(srv->GetTxSaltRotationCount(), UVioNetDriver::kMaxRetiredSalts);
    CHECK(!srv->Rekey());
    CHECK(!srv->SetTransportRole(EVioNetDriverRole::Initiator));
    CHECK(srv->GetTransportRole() == EVioNetDriverRole::Responder); // unchanged on atomic failure!
    CHECK(!srv->SetEncryptionKey(masterA));
    CHECK(!srv->RegisterClientPeer("127.0.0.1", 41234).IsValid());

    // Brand-new peer packet with fresh saltD MUST also be rejected because server cannot mint peer tx_salt!
    std::array<uint8_t, 16> saltD{};
    CHECK(FillCryptoRandomBytes(saltD.data(), saltD.size()));
    const std::vector<uint8_t> wireD = buildClientFrame(masterA, saltD, "PeerSaltD");
    const uint64_t failBeforeTxExhaust = srv->GetDecryptionFailureCount();
    sendToSrv(fd2, srvPort, wireD);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(srv->PollIncoming(rpcs, nullptr), 0u);
    CHECK_EQ(srv->GetConnectedClientCount(), 0u);
    CHECK(srv->GetDecryptionFailureCount() > failBeforeTxExhaust);

    // Installing a DISTINCT new master key (masterB) resets lifetime budget cleanly and accepts saltD!
    CHECK(srv->SetEncryptionKey(masterB));
    CHECK_EQ(srv->GetRetiredRecvSaltCount(), 0u);
    CHECK_EQ(srv->GetTxSaltRotationCount(), 0u);
    CHECK(!srv->IsMasterKeyLifetimeExhausted());
    const std::vector<uint8_t> wireD_B = buildClientFrame(masterB, saltD, "PeerSaltD_MasterB");
    sendToSrv(fd2, srvPort, wireD_B);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    rpcs.clear();
    CHECK_EQ(srv->PollIncoming(rpcs, nullptr), 1u);
    CHECK_EQ(srv->GetConnectedClientCount(), 1u);

    TestCloseSock(fd1);
    TestCloseSock(fd2);
    srv->CloseUdp();
}

// ============================================================================
// 15. UVioNetSession 8,192 ConnectSalt Ceiling & Two Sequential UDP Reconnects
// ============================================================================
OOO_TEST(Issue1_SessionConnectSalt8192CeilingAndSequentialUdpReconnect) {
    uint8_t sharedKey[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < sizeof(sharedKey); ++i) sharedKey[i] = static_cast<uint8_t>(0xE2u + i);

    // Part A: 8,192 non-evicting ConnectSalt ceiling while retaining existing connected clients
    {
        UWorld* srvWorld = NewObject<UWorld>();
        UWorld* cliWorld = NewObject<UWorld>();
        UVioNetSession* server = NewObject<UVioNetSession>();
        CHECK(server->StartServer(sharedKey, 2000.0));

        // Establish 1 anchor connected client (consumes ConnectSalt #1)
        UVioNetSession* anchor = NewObject<UVioNetSession>();
        CHECK(anchor->ConnectLoopbackToServer(server, sharedKey));
        double t = 0.0;
        for (int i = 0; i < 6; ++i) {
            t += 0.05;
            anchor->TickClient(cliWorld, t);
            server->TickServer(srvWorld, t);
        }
        CHECK(anchor->IsClientConnected());
        const Uuid7 anchorCid = anchor->GetLocalClientId();
        CHECK_EQ(server->GetRecordedConnectSaltCount(), 1u);

        // Build a reusable X25519 client public key and inject 8,191 additional distinct
        // authenticated Connect frames directly to reach exact kMaxConnectSaltsPerServer (8,192).
        uint8_t ephSec[32]{}, ephPub[32]{};
        CHECK(VioNetCrypto::GenerateX25519Keypair(ephSec, ephPub));
        VioNetCrypto::WipeMemory(ephSec, sizeof(ephSec));

        std::vector<uint8_t> connectPt;
        connectPt.push_back(1u); // Connect
        connectPt.push_back(UVioNetSession::kSessionProtocolVersion);
        for (int i = 0; i < 8; ++i) connectPt.push_back(static_cast<uint8_t>(0x20 + i));
        connectPt.push_back(0u);
        connectPt.push_back(0u);
        connectPt.insert(connectPt.end(), ephPub, ephPub + 32);

        UVioNetDriver* sinkDrv = NewObject<UVioNetDriver>();
        std::vector<FVioRpcMessage> batch;
        batch.reserve(256u);

        auto makeConnectRpc = [&](uint64_t idx) {
            const Uuid7 cid = Uuid7::New();
            std::array<uint8_t, 16> salt{};
            for (int b = 0; b < 8; ++b) salt[b] = static_cast<uint8_t>((idx >> (b * 8)) & 0xFFu);
            salt[8] = 0x5Au;
            salt[15] = 0xA5u;

            uint8_t hsCtx[1u + 16u + 16u]{};
            hsCtx[0] = UVioNetSession::kSessionProtocolVersion;
            std::memcpy(hsCtx + 1, cid.raw.bytes, 16);
            std::memcpy(hsCtx + 17, salt.data(), 16);
            uint8_t hsC2s[32]{};
            (void)VioNetCrypto::DeriveSubkey(sharedKey, "ooo-vionet-hs-c2s-v3", hsCtx, sizeof(hsCtx), hsC2s);
            VioNetCrypto hsTx(hsC2s, EVioNetCryptoDirection::ClientToServer, 1u);
            VioNetCrypto::WipeMemory(hsC2s, sizeof(hsC2s));

            std::vector<uint8_t> hdr;
            hdr.reserve(34u);
            hdr.push_back(UVioNetSession::kSessionProtocolVersion);
            hdr.push_back(0u);
            hdr.insert(hdr.end(), cid.raw.bytes, cid.raw.bytes + 16);
            hdr.insert(hdr.end(), salt.begin(), salt.end());

            std::vector<uint8_t> enc, wire;
            (void)hsTx.EncryptPacket(connectPt.data(), connectPt.size(), enc, hdr.data(), hdr.size());
            wire.reserve(hdr.size() + enc.size());
            wire.insert(wire.end(), hdr.begin(), hdr.end());
            wire.insert(wire.end(), enc.begin(), enc.end());

            FVioRpcMessage rpc;
            rpc.function_name = "VioNetFrame";
            rpc.payload = std::move(wire);
            return rpc;
        };

        for (size_t i = 1; i < UVioNetSession::kMaxConnectSaltsPerServer; ++i) {
            batch.push_back(makeConnectRpc(static_cast<uint64_t>(i)));
            if (batch.size() == 256u) {
                VioNetSessionTestAccess::InjectServerLoopbackMessages(*server, sinkDrv, batch, t);
                batch.clear();
            }
        }
        if (!batch.empty()) {
            VioNetSessionTestAccess::InjectServerLoopbackMessages(*server, sinkDrv, batch, t);
            batch.clear();
        }
        CHECK_EQ(server->GetRecordedConnectSaltCount(), UVioNetSession::kMaxConnectSaltsPerServer);

        // 8,193rd handshake MUST be refused while anchor remains connected and exchanges encrypted data!
        const uint64_t rejBefore8193 = server->GetRejectedFrameCount();
        UVioNetSession* overflowClient = NewObject<UVioNetSession>();
        CHECK(overflowClient->ConnectLoopbackToServer(server, sharedKey));
        for (int i = 0; i < 4; ++i) {
            t += 0.05;
            overflowClient->TickClient(cliWorld, t);
            server->TickServer(srvWorld, t);
        }
        CHECK(!overflowClient->IsClientConnected());
        CHECK(server->GetRejectedFrameCount() > rejBefore8193);
        CHECK_EQ(server->GetRecordedConnectSaltCount(), UVioNetSession::kMaxConnectSaltsPerServer);

        // Existing anchor session continues exchanging bidirectional encrypted messages cleanly
        const std::vector<uint8_t> ping = {'a', 'n', 'c', 'h', 'o', 'r', '-', 'o', 'k'};
        CHECK(anchor->SendMessageToServer(ping).IsValid());
        CHECK(server->SendMessageToClient(anchorCid, ping).IsValid());
        t += 0.05;
        server->TickServer(srvWorld, t);
        anchor->TickClient(cliWorld, t);
        std::vector<FVioNetCustomMessage> srvRx, cliRx;
        server->DrainReceivedMessages(srvRx);
        anchor->DrainReceivedMessages(cliRx);
        CHECK_EQ(srvRx.size(), 1u);
        if (!srvRx.empty()) CHECK(srvRx[0].Payload == ping);
        CHECK_EQ(cliRx.size(), 1u);
        if (!cliRx.empty()) CHECK(cliRx[0].Payload == ping);

        overflowClient->Disconnect();
        anchor->Disconnect();
        server->Disconnect();
    }

    // Part B: Two complete sequential localhost UDP sessions on the SAME client object
    //         (handshake -> rekey to epoch 2 -> bidirectional data -> disconnect -> reconnect)
    {
        UWorld* srvWorld = NewObject<UWorld>();
        UWorld* cliWorld = NewObject<UWorld>();
        UVioNetSession* server = NewObject<UVioNetSession>();
        server->SetAllowUnapprovedDevelopmentTransport(true);
        CHECK(server->StartServerUdp(0, sharedKey, 2000.0));
        const uint16_t srvPort = server->GetBoundUdpPort();
        CHECK(srvPort > 0u);

        UVioNetSession* client = NewObject<UVioNetSession>();
        client->SetAllowUnapprovedDevelopmentTransport(true);

        Uuid7 prevCid = Uuid7::Nil();
        double t = 0.0;
        for (int run = 0; run < 2; ++run) {
            CHECK(client->ConnectUdp("127.0.0.1", srvPort, sharedKey));
            const Uuid7 cid = client->GetLocalClientId();
            CHECK(cid.IsValid());
            if (prevCid.IsValid()) CHECK(cid != prevCid);
            prevCid = cid;

            for (int step = 0; step < 10 && !client->IsClientConnected(); ++step) {
                t += 0.05;
                client->TickClient(cliWorld, t);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                server->TickServer(srvWorld, t);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(client->IsClientConnected());
            CHECK_EQ(client->GetLocalKeyEpoch(), 1u);
            CHECK_EQ(server->GetClientKeyEpoch(cid), 1u);

            // Live UDP rekey 1 -> 2 + confirmation
            CHECK(server->RekeyClientSession(cid));
            for (int step = 0; step < 10 &&
                 (client->GetLocalKeyEpoch() != 2u || server->HasPendingClientRekey(cid)); ++step) {
                t += 0.05;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                client->TickClient(cliWorld, t);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                server->TickServer(srvWorld, t);
            }
            CHECK_EQ(client->GetLocalKeyEpoch(), 2u);
            CHECK(!server->HasPendingClientRekey(cid));
            CHECK(!server->HasClientPreviousEpochKey(cid));

            // Bidirectional epoch-2 UDP messaging
            const std::vector<uint8_t> c2s = {'u', 'd', 'p', '-', static_cast<uint8_t>('0' + run), '-', 'c'};
            const std::vector<uint8_t> s2c = {'u', 'd', 'p', '-', static_cast<uint8_t>('0' + run), '-', 's'};
            CHECK(client->SendMessageToServer(c2s).IsValid());
            CHECK(server->SendMessageToClient(cid, s2c).IsValid());
            std::vector<FVioNetCustomMessage> srvRx, cliRx;
            for (int step = 0; step < 10 && (srvRx.empty() || cliRx.empty()); ++step) {
                t += 0.05;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                server->TickServer(srvWorld, t);
                client->TickClient(cliWorld, t);
                server->DrainReceivedMessages(srvRx);
                client->DrainReceivedMessages(cliRx);
            }
            CHECK_EQ(srvRx.size(), 1u);
            if (!srvRx.empty()) CHECK(srvRx[0].Payload == c2s);
            CHECK_EQ(cliRx.size(), 1u);
            if (!cliRx.empty()) CHECK(cliRx[0].Payload == s2c);
            CHECK(!client->HasLocalPreviousEpochKey());

            client->Disconnect();
        }
        server->Disconnect();
    }
}
