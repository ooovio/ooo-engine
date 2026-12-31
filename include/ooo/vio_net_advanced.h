#pragma once

#include "CoreMinimal.h"
#include "ooo/uuid7.h"
#include "ooo/vio_net.h"
#include "ooo/vio_world_checkpoint.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// Client-Side Prediction & Server Reconciliation
// ============================================================================

struct FVioMoveCommand {
    uint32_t seq = 0;
    float dt = 0.0f;
    FVector move_input = FVector::ZeroVector;
    bool jump = false;
};

struct FVioAuthState {
    uint32_t ack_seq = 0;
    FVector position = FVector::ZeroVector;
    FVector velocity = FVector::ZeroVector;
    bool grounded = true;
};

struct FVioKinematicConfig {
    double max_speed_cm_s = 600.0;
    double acceleration_cm_s2 = 2400.0;
    double ground_friction = 8.0;
    double gravity_z_cm_s2 = -980.0;
    double jump_z_velocity_cm_s = 420.0;
    double ground_plane_z_cm = 0.0;
};

class FVioKinematicIntegrator {
public:
    static void SimulateMove(FVector& pos, FVector& vel, bool& grounded, const FVioMoveCommand& cmd);
    static void SimulateMove(FVector& pos, FVector& vel, bool& grounded,
                             const FVioMoveCommand& cmd, const FVioKinematicConfig& cfg);
};

class FVioPredictionController {
public:
    ooo::Uuid7 ControllerId;

    FVioPredictionController() : ControllerId(ooo::Uuid7::New()) {}

    void SetConfig(const FVioKinematicConfig& cfg) { Config_ = cfg; }
    const FVioKinematicConfig& GetConfig() const { return Config_; }

    void ResetState(const FVector& pos, const FVector& vel = FVector::ZeroVector, bool grounded = true);

    void PushAndPredict(const FVioMoveCommand& cmd);
    void ReconcileWithServer(const FVioAuthState& auth);

    size_t GetUnackedMoveCount() const { return UnackedMoves_.size(); }
    double GetReconciliationErrorCm() const { return LastReconciliationErrorCm_; }
    uint32_t GetLastAckedSeq() const { return LastAckedSeq_; }

    const FVector& GetPosition() const { return Position_; }
    const FVector& GetVelocity() const { return Velocity_; }
    bool IsGrounded() const { return Grounded_; }

private:
    FVioKinematicConfig Config_{};
    FVector Position_ = FVector::ZeroVector;
    FVector Velocity_ = FVector::ZeroVector;
    bool Grounded_ = true;
    uint32_t LastAckedSeq_ = 0;
    double LastReconciliationErrorCm_ = 0.0;
    std::deque<FVioMoveCommand> UnackedMoves_;
};

// ============================================================================
// Smooth Cubic Hermite Movement Interpolation (Simulated Proxies)
// ============================================================================

struct FVioRepMovementSample {
    double timestamp_s = 0.0;
    FVector location = FVector::ZeroVector;
    FVector velocity = FVector::ZeroVector;
    FRotator rotation = FRotator::ZeroRotator;
};

class FVioHermiteInterpolator {
public:
    explicit FVioHermiteInterpolator(size_t max_samples = 32, double max_extrapolation_s = 0.15)
        : MaxSamples_(max_samples), MaxExtrapolationS_(max_extrapolation_s) {}

    void PushSample(const FVioRepMovementSample& sample);
    bool Evaluate(double render_time_s, FVector& out_location, FRotator& out_rotation) const;
    void Clear() { Samples_.clear(); }
    size_t SampleCount() const { return Samples_.size(); }

private:
    size_t MaxSamples_ = 32;
    double MaxExtrapolationS_ = 0.15;
    std::deque<FVioRepMovementSample> Samples_;
};

// ============================================================================
// FFastArraySerializer — UUIDv7-Keyed Delta-Replicated Dynamic Array
// ============================================================================

struct FFastArraySerializerItem {
    ooo::Uuid7 ItemId;
    int32_t ReplicationKey = 0;
    std::vector<uint8_t> Payload;
};

class FFastArraySerializer {
public:
    std::function<void(const FFastArraySerializerItem&)> OnItemAdded;
    std::function<void(const FFastArraySerializerItem&)> OnItemChanged;
    std::function<void(const ooo::Uuid7&)> OnItemRemoved;

    ooo::Uuid7 AddItem(const std::vector<uint8_t>& payload);
    bool UpdateItem(const ooo::Uuid7& item_id, const std::vector<uint8_t>& payload);
    bool RemoveItem(const ooo::Uuid7& item_id);
    bool MarkItemDirty(const ooo::Uuid7& item_id);
    const FFastArraySerializerItem* FindItem(const ooo::Uuid7& item_id) const;
    size_t Num() const { return Items_.size(); }
    int32_t GetArrayReplicationKey() const { return ArrayReplicationKey_; }

    size_t NetDeltaSerializeWrite(FNetBitWriter& out,
                                  std::unordered_map<ooo::Uuid7, int32_t>& io_client_keys) const;

    bool NetDeltaSerializeRead(FNetBitReader& in,
                               std::vector<ooo::Uuid7>* out_added = nullptr,
                               std::vector<ooo::Uuid7>* out_changed = nullptr,
                               std::vector<ooo::Uuid7>* out_removed = nullptr);

private:
    int32_t ArrayReplicationKey_ = 0;
    std::unordered_map<ooo::Uuid7, FFastArraySerializerItem> Items_;
};

// ============================================================================
// Spatial Replication Graph (2D Spatial Hash + Priority-Weighted Age Ordering)
// ============================================================================

struct FVioRepNode {
    ooo::Uuid7 actor_id;
    FVector position = FVector::ZeroVector;
    float net_priority = 1.0f;
    float relevancy_radius_cm = 5000.0f;
    uint64_t last_replicated_frame = 0;
};

class FVioReplicationGraph {
public:
    explicit FVioReplicationGraph(double cell_size_cm = 2000.0);

    void RegisterActor(const FVioRepNode& node);
    bool UpdateActorPosition(const ooo::Uuid7& actor_id, const FVector& new_pos);
    bool RemoveActor(const ooo::Uuid7& actor_id);

    const FVioRepNode* FindNode(const ooo::Uuid7& actor_id) const;
    size_t GetActorCount() const { return Nodes_.size(); }
    double GetCellSizeCm() const { return CellSizeCm_; }

    void GatherRelevantActorsForClient(const FVector& client_pos,
                                       uint64_t current_frame,
                                       size_t max_actors,
                                       std::vector<ooo::Uuid7>& out_ids);

private:
    struct CellCoord {
        int64_t x = 0;
        int64_t y = 0;
        bool operator==(const CellCoord& o) const { return x == o.x && y == o.y; }
    };

    struct CellCoordHash {
        size_t operator()(const CellCoord& c) const noexcept {
            uint64_t ux = static_cast<uint64_t>(c.x);
            uint64_t uy = static_cast<uint64_t>(c.y);
            uint64_t h = ux * 0x9E3779B97F4A7C15ULL ^ (uy + 0x9E3779B97F4A7C15ULL + (ux << 6) + (ux >> 2));
            return static_cast<size_t>(h);
        }
    };

    struct NodeEntry {
        FVioRepNode node;
        CellCoord cell{};
        bool is_global = false;
    };

    CellCoord PositionToCell(const FVector& pos) const;
    bool IsGlobalRelevancy(float radius_cm) const;
    void RecomputeMaxLocalRadius();

    double CellSizeCm_ = 2000.0;
    double MaxLocalRadiusCm_ = 0.0;
    std::unordered_map<ooo::Uuid7, NodeEntry> Nodes_;
    std::unordered_map<CellCoord, std::unordered_set<ooo::Uuid7>, CellCoordHash> Grid_;
    std::unordered_set<ooo::Uuid7> GlobalNodes_;
};

// ============================================================================
// Authenticated Datagram Cipher (Vendored Monocypher 4.0.3 RFC 8439
// ChaCha20-Poly1305 AEAD + X25519 + BLAKE2b KDF + Anti-Replay Window)
//
// Security Status: Underlying primitives come from vendored upstream
// Monocypher 4.0.3 (note: Cure53's published MON-01 report audited 3.1.1,
// not 4.0.3 or VioNet). Repository owner (rbgran) signed off on VioNet v3
// for production at commit c29c3bc (Issue #1) following two rounds of
// adversarial source/test review and RFC 8439/7748/7693 KAT verification
// (maintainer/owner sign-off, not a third-party external audit firm; see
// IsProductionTransportApproved() and docs/SECURITY_TRANSPORT_AUDIT.md).
// ============================================================================

namespace ooo {
bool FillCryptoRandomBytes(uint8_t* out, size_t len);
struct VioNetCryptoTestAccess;
} // namespace ooo

enum class EVioNetCryptoDirection : uint8_t {
    Unidirectional = 0,
    ClientToServer = 1,
    ServerToClient = 2
};

class VioNetCrypto {
public:
    static constexpr uint8_t kProtocolVersion = 3;
    static constexpr size_t kKeyBytes = 32;
    static constexpr size_t kAeadNonceBytes = 12;
    static constexpr size_t kNonceBytes = 8;
    static constexpr size_t kHeaderBytes = 14; // [1B version][1B dir][4B epoch][8B counter]
    static constexpr size_t kTagBytes = 16;    // Poly1305 AEAD tag
    static constexpr size_t kOverheadBytes = kHeaderBytes + kTagBytes;
    static constexpr uint64_t kReplayWindowBits = 64;
    static constexpr uint64_t kAutoRekeyPacketThreshold = (1ULL << 30);
    static constexpr uint64_t kMaxPacketsPerKey = (1ULL << 32);
    // Hard non-evicting per-context lifetime ceiling on key installations / rekey epochs.
    // Once reached, further SetTrafficKey/Rekey calls fail closed and a fresh session is required.
    static constexpr size_t kMaxKeyLifetimeRotations = 256;
    // Production transport approved by repository owner sign-off on commit c29c3bc (Issue #1).
    static constexpr bool kProductionTransportApproved = true;

    static bool IsProductionTransportApproved() { return kProductionTransportApproved; }

    VioNetCrypto();
    explicit VioNetCrypto(const uint8_t key[kKeyBytes],
                          EVioNetCryptoDirection dir = EVioNetCryptoDirection::Unidirectional,
                          uint32_t epoch = 1);
    ~VioNetCrypto();

    // Strictly move-only: copying a live AEAD context risks catastrophic nonce reuse.
    VioNetCrypto(const VioNetCrypto&) = delete;
    VioNetCrypto& operator=(const VioNetCrypto&) = delete;
    VioNetCrypto(VioNetCrypto&& other) noexcept;
    VioNetCrypto& operator=(VioNetCrypto&& other) noexcept;

    void Clear();

    // Install a directional traffic key at an explicit non-zero epoch.
    // Returns false if key is null, epoch == 0, or if this (key, epoch, dir) tuple
    // was previously installed on this context (prevents K1 -> K2 -> K1 nonce reset).
    bool SetTrafficKey(const uint8_t key[kKeyBytes],
                       uint32_t epoch = 1,
                       EVioNetCryptoDirection dir = EVioNetCryptoDirection::Unidirectional);

    // Ratchet to a fresh 256-bit traffic key at KeyEpoch_ + 1, keeping the previous epoch
    // as a bounded grace receive key for in-flight datagrams until DropPreviousEpochKey().
    // Fails closed once kMaxKeyLifetimeRotations is reached (never evicts prior fingerprints).
    bool Rekey(const uint8_t* extra_entropy = nullptr, size_t entropy_len = 0);
    void DropPreviousEpochKey();

    bool HasKey() const { return bHasKey_; }
    bool HasPreviousEpochKey() const { return bHasPrevKey_; }
    bool NeedsRekey() const { return bHasKey_ && SendNonce_ >= kAutoRekeyPacketThreshold; }
    uint32_t GetKeyEpoch() const { return KeyEpoch_; }
    EVioNetCryptoDirection GetDirection() const { return Direction_; }
    uint64_t GetSendNonce() const { return SendNonce_; }
    uint64_t GetHighestRecvNonce() const { return HighestAcceptedNonce_; }
    size_t GetRecordedKeyTupleCount() const { return UsedKeyFingerprints_.size(); }

    // Vendored Monocypher 4.0.3 primitives for session key agreement & KDF
    static bool DeriveSubkey(const uint8_t master_key[kKeyBytes],
                             const char* domain,
                             const uint8_t* context,
                             size_t context_len,
                             uint8_t out_key[kKeyBytes]);
    static bool GenerateX25519Keypair(uint8_t out_secret[32], uint8_t out_public[32]);
    static bool ComputeX25519SharedSecret(const uint8_t local_secret[32],
                                          const uint8_t remote_public[32],
                                          uint8_t out_shared[32]);
    static void WipeMemory(void* ptr, size_t len);

    bool EncryptPacket(const uint8_t* plaintext,
                       size_t plaintext_len,
                       std::vector<uint8_t>& out_packet,
                       const uint8_t* aad = nullptr,
                       size_t aad_len = 0);

    bool EncryptPacket(const std::vector<uint8_t>& plaintext,
                       std::vector<uint8_t>& out_packet);

    bool DecryptAndVerifyPacket(const uint8_t* packet,
                                size_t packet_len,
                                std::vector<uint8_t>& out_plaintext,
                                uint64_t* out_nonce = nullptr,
                                const uint8_t* aad = nullptr,
                                size_t aad_len = 0,
                                uint32_t* out_epoch = nullptr);

    bool DecryptAndVerifyPacket(const std::vector<uint8_t>& packet,
                                std::vector<uint8_t>& out_plaintext,
                                uint64_t* out_nonce = nullptr);

private:
    friend struct ooo::VioNetCryptoTestAccess;

    // Restricted to internal lifecycle transitions and dedicated unit-test access.
    void ResetReplayWindow();
    void SetSendNonceForTest(uint64_t n) { SendNonce_ = n; }

    static void DeriveNonceIv(const uint8_t key[kKeyBytes],
                              uint32_t epoch,
                              EVioNetCryptoDirection dir,
                              uint8_t out_iv[kAeadNonceBytes]);
    static void BuildAeadNonce(const uint8_t iv[kAeadNonceBytes],
                               uint32_t epoch,
                               uint64_t counter,
                               uint8_t out_nonce[kAeadNonceBytes]);
    static std::string ComputeKeyTupleFingerprint(const uint8_t key[kKeyBytes],
                                                  uint32_t epoch,
                                                  EVioNetCryptoDirection dir);
    void WipeActiveAndPreviousKeys();
    static bool CheckReplayWindowState(uint64_t nonce, uint64_t highest, uint64_t mask);
    static void AcceptNonceInWindowState(uint64_t nonce, uint64_t& highest, uint64_t& mask);

    uint8_t Key_[kKeyBytes]{};
    uint8_t NonceIv_[kAeadNonceBytes]{};
    bool bHasKey_ = false;
    EVioNetCryptoDirection Direction_ = EVioNetCryptoDirection::Unidirectional;
    uint32_t KeyEpoch_ = 0;
    uint64_t SendNonce_ = 0;
    uint64_t HighestAcceptedNonce_ = 0;
    uint64_t ReplayWindowMask_ = 0;

    // Grace receive key from the immediately preceding epoch during rekey rollover
    uint8_t PrevKey_[kKeyBytes]{};
    uint8_t PrevNonceIv_[kAeadNonceBytes]{};
    bool bHasPrevKey_ = false;
    uint32_t PrevEpoch_ = 0;
    uint64_t PrevHighestAcceptedNonce_ = 0;
    uint64_t PrevReplayWindowMask_ = 0;

    // Non-evicting key-tuple history (16-byte keyed BLAKE2b fingerprints) preventing key/epoch reuse
    // over the entire enforced kMaxKeyLifetimeRotations lifetime of this context.
    std::unordered_set<std::string> UsedKeyFingerprints_;
};

// ============================================================================
// Authoritative Dedicated-Server Movement & GAS Combat Sessions (UUIDv7-Keyed)
// Zero edits to include/ue/ — binds directly to ACharacter & UAbilitySystemComponent
// ============================================================================

class ACharacter;
class UAbilitySystemComponent;

struct FVioNetMoveRpc {
    ooo::Uuid7 character_id;
    uint32_t seq = 0;
    float dt = 0.0f;
    FVector move_input = FVector::ZeroVector;
    bool jump = false;
    FVector client_pos = FVector::ZeroVector;

    void Serialize(FNetBitWriter& out) const;
    bool Deserialize(FNetBitReader& in);
};

struct FVioNetAdjustRpc {
    ooo::Uuid7 character_id;
    uint32_t ack_seq = 0;
    FVector auth_pos = FVector::ZeroVector;
    FVector auth_vel = FVector::ZeroVector;
    bool grounded = true;

    void Serialize(FNetBitWriter& out) const;
    bool Deserialize(FNetBitReader& in);
};

class FVioAuthoritativeMovementSession {
public:
    void BindCharacter(const ooo::Uuid7& character_id,
                       ACharacter* character,
                       const FVioKinematicConfig& cfg = {});

    bool ClientPredictAndBuildMoveRpc(const ooo::Uuid7& character_id,
                                      const FVector& move_input,
                                      bool jump,
                                      float dt,
                                      std::vector<uint8_t>& out_rpc);

    bool ServerProcessMoveRpc(const std::vector<uint8_t>& move_rpc,
                              double server_time_s,
                              std::vector<uint8_t>& out_adjust_rpc);

    bool ClientApplyAdjustRpc(const std::vector<uint8_t>& adjust_rpc);

    bool GetCharacterState(const ooo::Uuid7& character_id,
                           FVector& out_pos,
                           FVector& out_vel,
                           bool& out_grounded) const;
    double GetLastReconciliationErrorCm(const ooo::Uuid7& character_id) const;
    uint32_t GetServerLastSeq(const ooo::Uuid7& character_id) const;
    bool SampleHistoricalPosition(const ooo::Uuid7& character_id,
                                  double query_time_s,
                                  FVector& out_pos) const;

private:
    struct Entry {
        ACharacter* character = nullptr;
        FVioKinematicConfig cfg{};
        FVioPredictionController predictor;
        uint32_t next_client_seq = 1;
        // Authoritative server state
        FVector auth_pos = FVector::ZeroVector;
        FVector auth_vel = FVector::ZeroVector;
        bool auth_grounded = true;
        uint32_t server_last_seq = 0;
        std::deque<std::pair<double, FVector>> pos_history;
    };
    std::unordered_map<ooo::Uuid7, Entry> Entries_;
};

struct FVioNetFireAbilityRpc {
    ooo::Uuid7 attacker_id;
    ooo::Uuid7 ability_id;
    uint32_t shot_seq = 0;
    FVector origin = FVector::ZeroVector;
    FVector dir = FVector(1.0, 0.0, 0.0);
    float damage = 25.0f;
    float max_range_cm = 4000.0f;

    void Serialize(FNetBitWriter& out) const;
    bool Deserialize(FNetBitReader& in);
};

struct FVioNetGasStateRpc {
    ooo::Uuid7 target_id;
    uint32_t state_seq = 0;
    float health = 100.0f;
    float max_health = 100.0f;

    void Serialize(FNetBitWriter& out) const;
    bool Deserialize(FNetBitReader& in);
};

class FVioAuthoritativeCombatSession {
public:
    void RegisterCombatant(const ooo::Uuid7& actor_id,
                           ACharacter* character,
                           UAbilitySystemComponent* asc,
                           float initial_health = 100.0f,
                           float max_health = 100.0f);

    bool ClientBuildFireAbilityRpc(const ooo::Uuid7& attacker_id,
                                   const ooo::Uuid7& ability_id,
                                   const FVector& origin,
                                   const FVector& dir,
                                   float damage,
                                   uint32_t shot_seq,
                                   std::vector<uint8_t>& out_rpc) const;

    bool ServerValidateAndApplyHit(const std::vector<uint8_t>& fire_rpc,
                                   std::vector<uint8_t>& out_gas_state_rpc,
                                   ooo::Uuid7* out_hit_target_id = nullptr);

    bool ClientApplyGasStateRpc(const std::vector<uint8_t>& gas_state_rpc);

    float GetCombatantHealth(const ooo::Uuid7& actor_id) const;
    uint32_t GetConfirmedHitCount() const { return ConfirmedHits_; }

private:
    struct Combatant {
        ACharacter* character = nullptr;
        UAbilitySystemComponent* asc = nullptr;
        float health = 100.0f;
        float max_health = 100.0f;
        uint32_t last_state_seq = 0;
        std::unordered_set<uint32_t> processed_shot_seqs;
    };
    std::unordered_map<ooo::Uuid7, Combatant> Combatants_;
    uint32_t NextStateSeq_ = 1;
    uint32_t ConfirmedHits_ = 0;
};

// ============================================================================
// Wave 7 Track 8a: Large-Scale Networked World Systems
//   1. FVioSpatialInterestGrid    — 2D Spatial Hash Relevancy & Enter/Exit Diff
//   2. FVioQuantizedTransformDelta — Bit-Packed Quantized Transform + Vel Codec
//   3. FVioLagCompensatedHitscan  — Server Rewind Hitscan & Hitbox Ring Buffer
// ============================================================================

struct FVioInterestActorEntry {
    ooo::Uuid7 actor_id;
    FVector position = FVector::ZeroVector;
    FVector velocity = FVector::ZeroVector;
    bool always_relevant = false;
    float priority_bias = 1.0f;
};

struct FVioInterestQueryResult {
    std::vector<ooo::Uuid7> relevant_actors;
    std::vector<ooo::Uuid7> entered_actors;
    std::vector<ooo::Uuid7> exited_actors;
    size_t total_actors = 0;
    double bandwidth_savings_pct = 0.0;
};

class FVioSpatialInterestGrid {
public:
    explicit FVioSpatialInterestGrid(double cell_size_cm = 1000.0);

    ooo::Uuid7 GridId() const { return GridId_; }

    void UpdateActor(const ooo::Uuid7& actor_id,
                     const FVector& pos,
                     const FVector& vel = FVector::ZeroVector,
                     bool always_relevant = false,
                     float priority_bias = 1.0f);

    void RemoveActor(const ooo::Uuid7& actor_id);
    void ClearClientState(const ooo::Uuid7& client_id);
    size_t ActorCount() const { return Actors_.size(); }

    FVioInterestQueryResult QueryRelevantActors(const ooo::Uuid7& client_id,
                                                const FVector& viewer_pos,
                                                double relevancy_radius_cm,
                                                size_t max_actors = 64);

private:
    struct CellCoord {
        int64_t x = 0;
        int64_t y = 0;
        bool operator==(const CellCoord& o) const { return x == o.x && y == o.y; }
    };

    struct CellCoordHash {
        size_t operator()(const CellCoord& c) const noexcept {
            const uint64_t ux = static_cast<uint64_t>(c.x);
            const uint64_t uy = static_cast<uint64_t>(c.y);
            const uint64_t h = ux * 0x9E3779B97F4A7C15ULL ^
                               (uy + 0x9E3779B97F4A7C15ULL + (ux << 6) + (ux >> 2));
            return static_cast<size_t>(h);
        }
    };

    struct StoredActor {
        FVioInterestActorEntry entry;
        CellCoord cell{};
    };

    CellCoord PositionToCell(const FVector& pos) const;

    ooo::Uuid7 GridId_;
    double CellSizeCm_ = 1000.0;
    std::unordered_map<ooo::Uuid7, StoredActor> Actors_;
    std::unordered_map<CellCoord, std::unordered_set<ooo::Uuid7>, CellCoordHash> Grid_;
    std::unordered_set<ooo::Uuid7> AlwaysRelevantActors_;
    std::unordered_map<ooo::Uuid7, std::unordered_set<ooo::Uuid7>> ClientPreviousRelevant_;
};

struct FVioQuantizedDeltaStats {
    size_t encoded_bits = 0;
    size_t raw_bits = 320;
    double compression_ratio = 1.0;
};

class FVioQuantizedTransformDelta {
public:
    static FVioQuantizedDeltaStats Encode(const FTransform& base_xf,
                                          const FTransform& cur_xf,
                                          const FVector& velocity_cm_s,
                                          FNetBitWriter& out);

    static bool Decode(const FTransform& base_xf,
                       FNetBitReader& in,
                       FTransform& out_xf,
                       FVector& out_velocity_cm_s);
};

struct FVioHitboxSnapshot {
    double timestamp_s = 0.0;
    FVector capsule_base = FVector::ZeroVector;
    FVector capsule_top = FVector(0.0, 0.0, 180.0);
    double radius_cm = 35.0;
    FVector head_center = FVector(0.0, 0.0, 165.0);
    double head_radius_cm = 18.0;
};

struct FVioLagCompHitResult {
    bool hit = false;
    bool headshot = false;
    ooo::Uuid7 target_id;
    double rewind_time_s = 0.0;
    double hit_distance_cm = 0.0;
    FVector impact_point = FVector::ZeroVector;
    FVector impact_normal = FVector::UpVector;
};

class FVioLagCompensatedHitscan {
public:
    explicit FVioLagCompensatedHitscan(double max_history_s = 0.5);

    ooo::Uuid7 SystemId() const { return SystemId_; }

    void RecordSnapshot(const ooo::Uuid7& actor_id, const FVioHitboxSnapshot& snap);
    void RemoveActor(const ooo::Uuid7& actor_id);

    bool SampleRewoundHitbox(const ooo::Uuid7& actor_id,
                             double target_time_s,
                             FVioHitboxSnapshot& out_snap) const;

    FVioLagCompHitResult EvaluateRewoundHitscan(const ooo::Uuid7& attacker_id,
                                                const FVector& ray_origin,
                                                const FVector& ray_dir,
                                                double max_range_cm,
                                                double server_time_s,
                                                double client_rtt_s,
                                                double interp_delay_s = 0.05) const;

private:
    ooo::Uuid7 SystemId_;
    double MaxHistoryS_ = 0.5;
    std::unordered_map<ooo::Uuid7, std::deque<FVioHitboxSnapshot>> History_;
};

// ============================================================================
// Wave 8 Track 7: Deterministic-by-Default Rollback Netcode & Lockstep Replay
// ============================================================================

struct FVioPlayerFrameInput {
    uint32_t frame = 0;
    ooo::Uuid7 player_id;
    FVector move_axis = FVector::ZeroVector;
    bool jump = false;
    bool action_primary = false;
    uint32_t input_flags = 0;

    bool operator==(const FVioPlayerFrameInput& o) const;
    bool operator!=(const FVioPlayerFrameInput& o) const { return !(*this == o); }
};

struct FVioRollbackStats {
    uint32_t total_frames_simulated = 0;
    uint32_t rollback_count = 0;
    uint32_t max_rollback_depth = 0;
    uint32_t total_resimulated_frames = 0;
    uint32_t desync_count = 0;
    std::string final_state_hash;
};

class FVioDeterministicRollbackManager {
public:
    ooo::Uuid7 SessionId;

    using StepCallback = std::function<void(UWorld*,
                                            uint32_t frame,
                                            float dt,
                                            uint64_t frame_rng,
                                            const std::vector<FVioPlayerFrameInput>& inputs)>;

    FVioDeterministicRollbackManager() : SessionId(ooo::Uuid7::New()) {}

    void Initialize(UWorld* world,
                    uint64_t seed,
                    float fixed_dt = 1.0f / 60.0f,
                    uint32_t max_rollback_frames = 64u);

    void RegisterPlayer(const ooo::Uuid7& player_id, AActor* actor = nullptr);
    void SetCustomStepCallback(StepCallback cb);

    bool StepLocalFrame(const std::vector<FVioPlayerFrameInput>& local_inputs);
    bool SubmitRemoteInputAndRollbackIfNeeded(const FVioPlayerFrameInput& remote_input);

    uint32_t CurrentFrame() const;
    const FVioRollbackStats& GetStats() const;
    std::string GetFrameHash(uint32_t frame) const;

    ooo::FVioDeterministicReplayRecord ExportReplay(const std::string& failure_reason = "") const;
    bool VerifyDeterminismAgainstReplay(const ooo::FVioDeterministicReplayRecord& expected,
                                        uint32_t* out_first_diverge_frame = nullptr) const;

private:
    struct PlayerKinematicState {
        FVector velocity = FVector::ZeroVector;
        bool grounded = true;
    };

    struct CheckpointSlot {
        uint32_t frame = 0;
        bool valid = false;
        ooo::FVioWorldCheckpoint world_checkpoint;
        std::unordered_map<ooo::Uuid7, PlayerKinematicState> kinematic_states;
    };

    static uint64_t DeriveFrameRng(uint64_t seed, uint32_t frame);
    AActor* FindActorById(const ooo::Uuid7& actor_id) const;
    void CaptureFrameCheckpoint(uint32_t frame);
    std::vector<FVioPlayerFrameInput> ResolveInputsForFrame(uint32_t frame) const;
    void ExecuteStep(uint32_t frame, const std::vector<FVioPlayerFrameInput>& inputs);
    void DefaultKinematicStep(const std::vector<FVioPlayerFrameInput>& inputs);

    UWorld* world_ = nullptr;
    uint64_t rng_seed_ = 0;
    float fixed_dt_ = 1.0f / 60.0f;
    uint32_t max_rollback_frames_ = 64u;
    uint32_t current_frame_ = 0;

    FVioKinematicConfig kinematic_cfg_{};
    StepCallback custom_step_callback_;
    FVioRollbackStats stats_{};

    ooo::FVioWorldCheckpoint initial_checkpoint_;
    std::set<ooo::Uuid7> registered_players_;
    std::unordered_map<ooo::Uuid7, PlayerKinematicState> player_kinematics_;

    std::vector<CheckpointSlot> ring_buffer_;
    std::unordered_map<ooo::Uuid7, std::map<uint32_t, FVioPlayerFrameInput>> confirmed_by_player_;
    std::vector<std::vector<FVioPlayerFrameInput>> simulated_inputs_;
    std::vector<std::string> frame_hashes_;
};

namespace ooo {
using ::FVioInterestActorEntry;
using ::FVioInterestQueryResult;
using ::FVioSpatialInterestGrid;
using ::FVioQuantizedDeltaStats;
using ::FVioQuantizedTransformDelta;
using ::FVioHitboxSnapshot;
using ::FVioLagCompHitResult;
using ::FVioLagCompensatedHitscan;
using ::FVioPlayerFrameInput;
using ::FVioRollbackStats;
using ::FVioDeterministicRollbackManager;
} // namespace ooo
