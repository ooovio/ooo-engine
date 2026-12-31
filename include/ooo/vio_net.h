#pragma once

#include "Engine/World.h"
#include "ooo/uuid7.h"

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class VioNetCrypto;

// ============================================================================
// Bit-level network serialization (LSB-first bit packing)
// ============================================================================

class FNetBitWriter {
public:
    FNetBitWriter() = default;
    explicit FNetBitWriter(size_t reserve_bytes) { Buffer_.reserve(reserve_bytes); }

    void Reset();

    void WriteBit(bool value);
    void WriteBool(bool value) { WriteBit(value); }
    void WriteBits(uint32_t value, uint32_t num_bits);
    void WriteUInt32(uint32_t value) { WriteBits(value, 32); }
    void WriteUInt64(uint64_t value);
    void WriteInt32(int32_t value);
    void WriteInt64(int64_t value);
    void WriteFloat(float value);
    void WriteDouble(double value);
    void WriteBytes(const uint8_t* data, size_t count);

    // Quantized vector packing: when precision > 0, quantizes each axis by
    // precision and encodes with a compact shared bit-width header.
    // When precision <= 0, writes full 64-bit IEEE-754 components.
    void WriteVector(const FVector& v, double precision = 0.01);
    void WriteRotator(const FRotator& r, uint32_t bits_per_axis = 16);
    void WriteQuat(const FQuat& q);
    void WriteString(const std::string& s);
    void WriteUuid(const ooo::Uuid7& id);

    const std::vector<uint8_t>& GetBuffer() const { return Buffer_; }
    std::vector<uint8_t> TakeBuffer();
    size_t GetNumBits() const { return NumBits_; }
    size_t GetNumBytes() const { return Buffer_.size(); }

private:
    std::vector<uint8_t> Buffer_;
    size_t NumBits_ = 0;
};

class FNetBitReader {
public:
    FNetBitReader() = default;
    FNetBitReader(const uint8_t* data, size_t num_bytes, size_t num_bits = 0);
    explicit FNetBitReader(const std::vector<uint8_t>& buffer, size_t num_bits = 0);

    void Reset() { BitPos_ = 0; bError_ = false; }

    bool ReadBit();
    bool ReadBool() { return ReadBit(); }
    uint32_t ReadBits(uint32_t num_bits);
    uint32_t ReadUInt32() { return ReadBits(32); }
    uint64_t ReadUInt64();
    int32_t ReadInt32();
    int64_t ReadInt64();
    float ReadFloat();
    double ReadDouble();
    void ReadBytes(uint8_t* out_data, size_t count);

    FVector ReadVector(double precision = 0.01);
    FRotator ReadRotator(uint32_t bits_per_axis = 16);
    FQuat ReadQuat();
    std::string ReadString();
    ooo::Uuid7 ReadUuid();

    size_t GetPosBits() const { return BitPos_; }
    size_t GetTotalBits() const { return TotalBits_; }
    size_t GetBitsLeft() const { return BitPos_ <= TotalBits_ ? (TotalBits_ - BitPos_) : 0; }
    bool AtEnd() const { return BitPos_ >= TotalBits_; }
    bool HasError() const { return bError_; }

private:
    const uint8_t* Data_ = nullptr;
    size_t TotalBits_ = 0;
    size_t BitPos_ = 0;
    bool bError_ = false;
};

// ============================================================================
// Network RPC, Impairment & Packet structures
// ============================================================================

struct FVioNetImpairmentConfig {
    float packet_loss_rate = 0.0f;
    float reorder_rate = 0.0f;
    float base_latency_ms = 0.0f; // one-way base delay in ms (e.g. 40ms -> 80ms RTT)
    float jitter_ms = 0.0f;
    uint64_t rng_seed = 0x564E4554ULL;
};

struct FVioRpcMessage {
    ooo::Uuid7 rpc_id;
    ooo::Uuid7 target_object_id;
    std::string function_name;
    bool reliable = true;
    uint32_t seq = 0;
    std::vector<uint8_t> payload;
    ooo::Uuid7 sender_client_id = ooo::Uuid7::Nil();
    std::string source_host;
    uint16_t source_port = 0;
};

struct FVioNetPacket {
    uint32_t sequence = 0;
    uint32_t ack = 0;
    uint64_t ack_bits = 0;
    std::vector<uint8_t> data;
    ooo::Uuid7 source_client_id = ooo::Uuid7::Nil();
    std::string source_host;
    uint16_t source_port = 0;
};

// ============================================================================
// UVioNetDriver: Loopback + Multi-Client Non-Blocking POSIX UDP Driver
//   with Authenticated Wire Encryption (VioNetCrypto) & Impairment Simulation
// ============================================================================

enum class EVioNetDriverRole : uint8_t {
    Auto = 0,
    Initiator = 1,
    Responder = 2
};

class UVioNetDriver : public UObject {
    OOO_DECLARE_CLASS(UVioNetDriver, UObject, VioNet)
public:
    ooo::Uuid7 DriverId;

    UVioNetDriver();
    virtual ~UVioNetDriver() override;

    // In-process bidirectional loopback peering
    void ConnectLoopback(UVioNetDriver* peer);
    void DisconnectLoopback();
    UVioNetDriver* GetLoopbackPeer() const { return LoopbackPeer_; }

    // Optional non-blocking POSIX UDP transport
    bool BindUdp(uint16_t port);
    bool SetRemoteUdp(const std::string& host, uint16_t port);
    void CloseUdp();
    bool IsUdpBound() const { return UdpFd_ >= 0; }
    uint16_t GetBoundUdpPort() const { return BoundUdpPort_; }
    std::string GetRemoteUdpHost() const;
    uint16_t GetRemoteUdpPort() const { return RemoteUdpPort_; }

    // Authenticated datagram encryption (directional per-peer VioNetCrypto with 128-bit salts & anti-replay).
    // Hard non-evicting ceiling of kMaxRetiredSalts salt rotations per master key; once reached,
    // a new distinct master key must be installed via SetEncryptionKey().
    static constexpr size_t kDriverSaltBytes = 16;
    static constexpr size_t kMaxRetiredSalts = 4096;
    bool SetEncryptionKey(const uint8_t key[32]);
    void ClearEncryptionKey();
    bool Rekey();
    bool IsEncryptionEnabled() const { return bEncryptionEnabled_; }
    bool SetTransportRole(EVioNetDriverRole role);
    EVioNetDriverRole GetTransportRole() const { return TransportRole_; }
    // Production approval is required by default (fail-closed); development callers must opt out explicitly.
    void SetRequireProductionApprovedTransport(bool bRequire) { bRequireProductionApprovedTransport_ = bRequire; }
    bool GetRequireProductionApprovedTransport() const { return bRequireProductionApprovedTransport_; }
    void SetAllowUnapprovedDevelopmentTransport(bool bAllow) { bRequireProductionApprovedTransport_ = !bAllow; }
    void SetAllowInsecurePlaintextForDevelopment(bool bAllow) { bAllowInsecurePlaintextForDevelopment_ = bAllow; }
    bool GetAllowInsecurePlaintextForDevelopment() const { return bAllowInsecurePlaintextForDevelopment_; }
    size_t GetRetiredRecvSaltCount() const { return RetiredRecvSalts_.size(); }
    size_t GetTxSaltRotationCount() const { return TxSaltRotationCount_; }
    bool IsMasterKeyLifetimeExhausted() const { return bMasterKeyLifetimeExhausted_; }

    // Deterministic simulated packet loss / jitter / reordering
    void SetImpairmentConfig(const FVioNetImpairmentConfig& cfg);
    const FVioNetImpairmentConfig& GetImpairmentConfig() const { return ImpairmentConfig_; }

    // Multi-Client UDP Server Mode (auto-registers remote clients by UUIDv7 on first packet)
    bool EnableMultiClientServer(uint16_t port = 0);
    bool IsMultiClientServer() const { return bMultiClientServer_; }
    ooo::Uuid7 RegisterClientPeer(const std::string& host, uint16_t port);
    bool RemoveClientPeer(const ooo::Uuid7& client_id);
    std::vector<ooo::Uuid7> GetConnectedClientIds() const;
    size_t GetConnectedClientCount() const;

    // Reflected property + transform delta replication keyed by actor->ObjectId
    static bool SetActorReplicationId(AActor* actor, const ooo::Uuid7& net_id);
    void MapRemoteActorToLocal(const ooo::Uuid7& remote_id, const ooo::Uuid7& local_id) {
        if (remote_id.IsValid() && local_id.IsValid()) RemoteToLocalActorMap_[remote_id] = local_id;
    }
    void ClearRemoteActorMappings() { RemoteToLocalActorMap_.clear(); }
    ooo::Uuid7 ResolveLocalActorId(const ooo::Uuid7& remote_id) const {
        auto it = RemoteToLocalActorMap_.find(remote_id);
        return (it != RemoteToLocalActorMap_.end()) ? it->second : remote_id;
    }
    bool ReplicateActorDelta(const AActor* actor, FNetBitWriter& out, double vector_precision = 0.01);
    bool ApplyActorDelta(AActor* actor, FNetBitReader& in, double vector_precision = 0.01);
    bool SendActorDelta(const AActor* actor, double vector_precision = 0.01);
    bool BroadcastActorDelta(const AActor* actor, double vector_precision = 0.01);

    // Dynamic authoritative actor lifecycle replication (NetGUID spawn & destroy packets)
    bool SendActorSpawn(const AActor* actor, double vector_precision = 0.01);
    bool BroadcastActorSpawn(const AActor* actor, double vector_precision = 0.01);
    bool SendActorDestroy(const ooo::Uuid7& net_actor_id);
    bool BroadcastActorDestroy(const ooo::Uuid7& net_actor_id);
    size_t SyncWorldReplicatedActors(UWorld* world, double vector_precision = 0.01);
    void SetActorNetDormancy(const ooo::Uuid7& actor_id, bool dormant);
    bool IsActorNetDormant(const ooo::Uuid7& actor_id) const;
    void FlushActorDormancy(const ooo::Uuid7& actor_id);
    void SetActorNetUpdateFrequency(const ooo::Uuid7& actor_id, float hz);
    float GetActorNetUpdateFrequency(const ooo::Uuid7& actor_id) const;
    size_t GetDynamicSpawnedActorCount() const { return DynamicSpawnedActorCount_; }
    size_t GetDynamicDestroyedActorCount() const { return DynamicDestroyedActorCount_; }

    void ClearBaseline(const ooo::Uuid7& actor_id);
    void ClearAllBaselines();
    size_t GetLastReplicatedPropertyCount() const { return LastReplicatedPropCount_; }

    // RPC send & incoming poll (optionally applying deltas / native RPCs in apply_world)
    ooo::Uuid7 SendRpc(const ooo::Uuid7& target_id,
                          const std::string& fn_name,
                          const std::vector<uint8_t>& payload,
                          bool reliable = true);

    ooo::Uuid7 SendRpcToClient(const ooo::Uuid7& client_id,
                                  const ooo::Uuid7& target_id,
                                  const std::string& fn_name,
                                  const std::vector<uint8_t>& payload,
                                  bool reliable = true);

    size_t PollIncoming(std::vector<FVioRpcMessage>& out_rpcs, UWorld* apply_world = nullptr);
    void RetransmitUnackedReliable();

    // Advances simulated network clock, flushes delayed/reordered packets, and triggers reliable retransmits
    void TickNetwork(float dt_seconds);

    // Sequence / reliability / diagnostics state inspection
    uint32_t GetLocalSequence() const { return LocalSequence_; }
    uint32_t GetRemoteAck() const { return RemoteAck_; }
    size_t GetPendingReliableCount() const;
    uint64_t GetDroppedPacketCount() const { return DroppedPacketCount_; }
    uint64_t GetDecryptionFailureCount() const { return DecryptionFailureCount_; }
    uint64_t GetTxPacketCount() const { return TxPacketCount_; }
    uint64_t GetRxPacketCount() const { return RxPacketCount_; }

private:
    struct FActorBaseline {
        bool has_baseline = false;
        bool has_transform = false;
        FVector last_location = FVector::ZeroVector;
        FRotator last_rotation = FRotator::ZeroRotator;
        FVector last_scale = FVector::OneVector;
        std::vector<std::vector<uint8_t>> property_snapshots;
    };

    struct FPendingReliable {
        FVioNetPacket packet;
        double last_sent_time = 0.0;
    };

    struct FEndpointKey {
        uint32_t ipv4_addr = 0; // network byte order
        uint16_t udp_port = 0;  // host byte order
        bool operator==(const FEndpointKey& o) const {
            return ipv4_addr == o.ipv4_addr && udp_port == o.udp_port;
        }
    };

    struct FEndpointKeyHash {
        size_t operator()(const FEndpointKey& k) const noexcept {
            const uint64_t combined = (static_cast<uint64_t>(k.ipv4_addr) << 16) |
                                      static_cast<uint64_t>(k.udp_port);
            return std::hash<uint64_t>{}(combined);
        }
    };

    struct FClientPeer {
        ooo::Uuid7 client_id;
        uint32_t ipv4_addr = 0; // network byte order
        uint16_t udp_port = 0;  // host byte order
        uint32_t local_sequence = 0;
        uint32_t remote_ack = 0;
        uint64_t remote_ack_bits = 0;
        uint32_t rpc_sequence = 0;
        std::unordered_map<uint32_t, FPendingReliable> pending_reliable;
        std::unordered_set<ooo::Uuid7> received_reliable_rpc_ids;
        std::unordered_map<ooo::Uuid7, FActorBaseline> baselines;
        std::unique_ptr<VioNetCrypto> send_crypto;
        std::unique_ptr<VioNetCrypto> recv_crypto;
        std::array<uint8_t, kDriverSaltBytes> tx_salt{};
        bool has_tx_salt = false;
        std::array<uint8_t, kDriverSaltBytes> recv_salt{};
        bool has_recv_salt = false;
    };

    struct FDelayedOutbound {
        double deliver_at = 0.0;
        bool to_client = false;
        ooo::Uuid7 target_client_id = ooo::Uuid7::Nil();
        FVioNetPacket packet;
    };

    bool ReplicateActorDeltaInto(const AActor* actor,
                                 FNetBitWriter& out,
                                 double vector_precision,
                                 std::unordered_map<ooo::Uuid7, FActorBaseline>& baselines);

    uint64_t NextRngU64();
    float NextRngUnitFloat();
    bool ShouldDropOrDelay(double& out_delay_seconds);

    bool RebuildDriverCryptoContexts();
    bool IsSaltActiveOnOtherEndpoint(const std::array<uint8_t, kDriverSaltBytes>& salt,
                                     const ooo::Uuid7* self_peer_id) const;
    void RetireActiveSaltsForKeyLifetime(bool retire_single, bool retire_peers);
    bool EncodeWireBytes(const FVioNetPacket& packet,
                         VioNetCrypto* send_crypto,
                         const std::array<uint8_t, kDriverSaltBytes>& tx_salt,
                         bool has_tx_salt,
                         std::vector<uint8_t>& out_wire);
    bool DecodeWireBytes(const uint8_t* wire,
                         size_t len,
                         std::unique_ptr<VioNetCrypto>& io_recv_crypto,
                         std::array<uint8_t, kDriverSaltBytes>& io_recv_salt,
                         bool& io_has_recv_salt,
                         FVioNetPacket& out_pkt,
                         const ooo::Uuid7* self_peer_id = nullptr);

    void EnqueueIncoming(FVioNetPacket&& packet);
    void EnqueueIncomingWire(const uint8_t* wire, size_t len);
    void TransmitPacketImmediate(const FVioNetPacket& packet);
    void TransmitPacketToClientImmediate(const ooo::Uuid7& client_id, const FVioNetPacket& packet);
    void TransmitPacket(const FVioNetPacket& packet);
    void TransmitPacketToClient(const ooo::Uuid7& client_id, const FVioNetPacket& packet);
    void SendAckPacket();
    void SendAckPacketToClient(const ooo::Uuid7& client_id);
    void DrainUdpSocket();

    UVioNetDriver* LoopbackPeer_ = nullptr;
    int UdpFd_ = -1;
    uint16_t BoundUdpPort_ = 0;
    bool bHasRemoteUdp_ = false;
    uint32_t RemoteIpv4Addr_ = 0; // network byte order
    uint16_t RemoteUdpPort_ = 0;  // host byte order

    bool bMultiClientServer_ = false;
    bool bEncryptionEnabled_ = false;
    bool bMasterKeyLifetimeExhausted_ = false;
    bool bRequireProductionApprovedTransport_ = true;
    bool bAllowInsecurePlaintextForDevelopment_ = false;
    EVioNetDriverRole TransportRole_ = EVioNetDriverRole::Auto;
    uint8_t EncryptionKey_[32]{};
    std::array<uint8_t, kDriverSaltBytes> TxSalt_{};
    bool bHasTxSalt_ = false;
    size_t TxSaltRotationCount_ = 0;
    std::array<uint8_t, kDriverSaltBytes> RecvSalt_{};
    bool bHasRecvSalt_ = false;
    std::unordered_set<std::string> RetiredRecvSalts_;
    std::unique_ptr<VioNetCrypto> SendCrypto_;
    std::unique_ptr<VioNetCrypto> RecvCrypto_;

    FVioNetImpairmentConfig ImpairmentConfig_{};
    uint64_t RngState_ = 0x564E4554ULL;
    double SimTimeSeconds_ = 0.0;
    uint64_t DroppedPacketCount_ = 0;
    uint64_t DecryptionFailureCount_ = 0;
    uint64_t TxPacketCount_ = 0;
    uint64_t RxPacketCount_ = 0;
    size_t DynamicSpawnedActorCount_ = 0;
    size_t DynamicDestroyedActorCount_ = 0;

    uint32_t LocalSequence_ = 0;
    uint32_t RemoteAck_ = 0;
    uint64_t RemoteAckBits_ = 0;
    uint32_t RpcSequence_ = 0;
    size_t LastReplicatedPropCount_ = 0;

    std::deque<FVioNetPacket> IncomingQueue_;
    std::vector<FDelayedOutbound> DelayedOutbound_;
    std::unordered_map<uint32_t, FPendingReliable> PendingReliable_;
    std::unordered_set<ooo::Uuid7> ReceivedReliableRpcIds_;
    std::unordered_map<ooo::Uuid7, FActorBaseline> Baselines_;

    std::unordered_map<ooo::Uuid7, FClientPeer> Clients_;
    std::unordered_map<FEndpointKey, ooo::Uuid7, FEndpointKeyHash> EndpointToClientId_;
    std::unordered_map<ooo::Uuid7, ooo::Uuid7> RemoteToLocalActorMap_;
    std::unordered_set<ooo::Uuid7> SyncedReplicatedActorIds_;
    std::unordered_set<ooo::Uuid7> ReceivedSpawnPacketIds_;
    std::unordered_set<ooo::Uuid7> ReceivedDestroyPacketIds_;
    std::unordered_set<ooo::Uuid7> DormantActorIds_;
    std::unordered_set<ooo::Uuid7> FlushDormancyActorIds_;
    std::unordered_map<ooo::Uuid7, float> ActorUpdateFreqHz_;
    std::unordered_map<ooo::Uuid7, double> ActorLastSyncTime_;
};
