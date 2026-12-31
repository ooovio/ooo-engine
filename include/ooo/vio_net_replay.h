#pragma once

#include "Engine/World.h"
#include "Hash/Blake3.h"
#include "ooo/uuid7.h"
#include "ooo/vio_lz.h"
#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ooo {

// Clean-room VioLZ encoder producing standard VioLZ (decoder type 0x06) bitstreams
// natively decoded by ooo::VioLzDecompress.
bool VioLZCompress(const uint8_t* Src, size_t SrcLen, std::vector<uint8_t>& OutCompressed);
bool VioLZDecompress(const uint8_t* Src, size_t SrcLen, size_t ExpectedRawLen, std::vector<uint8_t>& OutRaw);

} // namespace ooo

// ============================================================================
// 1. FVioPacketFragmenter — MTU Fragmentation, Out-of-Order Reassembly & Dedup
// ============================================================================
class FVioPacketFragmenter {
public:
    static constexpr size_t kFragmentHeaderBytes = 28;
    static constexpr uint32_t kFragmentMagic = 0x56465247u; // 'VFRG'

    bool Fragment(const ooo::Uuid7& MessageId,
                  const std::vector<uint8_t>& Payload,
                  size_t MtuBytes,
                  std::vector<std::vector<uint8_t>>& OutFragments) const;

    bool ReceiveFragment(const std::vector<uint8_t>& Fragment,
                         double NowSeconds,
                         ooo::Uuid7& OutMessageId,
                         std::vector<uint8_t>& OutCompletePayload);

    size_t PruneStale(double NowSeconds, double TimeoutSeconds);
    size_t PendingMessageCount() const { return Pending_.size(); }
    void Clear();

private:
    struct ReassemblyBuffer {
        ooo::Uuid7 MessageId;
        uint16_t FragmentCount = 0;
        uint32_t TotalPayloadBytes = 0;
        uint16_t ReceivedCount = 0;
        double LastUpdateTime = 0.0;
        std::vector<bool> ReceivedMask;
        std::vector<std::vector<uint8_t>> Chunks;
    };

    std::unordered_map<ooo::Uuid7, ReassemblyBuffer> Pending_;
    std::unordered_map<ooo::Uuid7, double> CompletedMessages_;
};

// ============================================================================
// 2. FVioCongestionController — EWMA RTT, Sliding-Window Loss, & AIMD Pacing
// ============================================================================
class FVioCongestionController {
public:
    double MinSendRateBytesPerSec = 4096.0;
    double MaxSendRateBytesPerSec = 10.0 * 1024.0 * 1024.0;
    double InitialSendRateBytesPerSec = 65536.0;
    double AdditiveIncreaseBytesPerAck = 1200.0;
    double MultiplicativeDecreaseFactor = 0.5;
    size_t LossWindowSize = 64;

    FVioCongestionController();

    void OnPacketSent(uint32_t Seq, double NowSeconds, size_t Bytes);
    void OnPacketAcked(uint32_t Seq, double NowSeconds);
    void OnPacketLost(uint32_t Seq, double NowSeconds);
    void Reset();

    double GetSmoothedRttMs() const { return SmoothedRttMs_; }
    double GetRttVarianceMs() const { return RttVarianceMs_; }
    double GetPacketLossRatio() const { return PacketLossRatio_; }
    double GetTargetSendRateBytesPerSec() const { return TargetSendRateBytesPerSec_; }
    size_t GetInFlightCount() const { return InFlight_.size(); }
    size_t GetBytesInFlight() const { return BytesInFlight_; }
    bool HasRttSample() const { return bHasRttSample_; }

private:
    struct InFlightPacket {
        double SentTime = 0.0;
        size_t Bytes = 0;
    };

    void RecordOutcome(bool bLost);

    double SmoothedRttMs_ = 0.0;
    double RttVarianceMs_ = 0.0;
    bool bHasRttSample_ = false;
    double PacketLossRatio_ = 0.0;
    double TargetSendRateBytesPerSec_ = 65536.0;
    size_t BytesInFlight_ = 0;

    std::unordered_map<uint32_t, InFlightPacket> InFlight_;
    std::deque<bool> OutcomeWindow_; // true = lost, false = acked
    size_t LostInWindow_ = 0;
};

// ============================================================================
// 3. UVioNetSession — Unified Multi-Client Encrypted Session & Spatial Rep
// ============================================================================
enum class EVioNetDormancy : uint8_t {
    Awake = 0,
    DormantAll = 1,
    DormantInitial = 2
};

enum class EVioNetSessionRole : uint8_t {
    None = 0,
    Server = 1,
    Client = 2
};

enum class EVioHandshakeState : uint8_t {
    Disconnected = 0,
    ConnectSent = 1,
    ChallengeSent = 2,
    Connected = 3,
    TimedOut = 4
};

struct FVioNetCustomMessage {
    ooo::Uuid7 MessageId;
    ooo::Uuid7 SenderClientId;
    std::vector<uint8_t> Payload;
};

namespace ooo {
struct VioNetSessionTestAccess;
} // namespace ooo

class UVioNetSession : public UObject {
    OOO_DECLARE_CLASS(UVioNetSession, UObject, VioNet)
public:
    static constexpr uint8_t kSessionProtocolVersion = 3;

    ooo::Uuid7 SessionId;

    double HeartbeatIntervalSeconds = 1.0;
    double ClientTimeoutSeconds = 5.0;
    double FragmentTimeoutSeconds = 10.0;
    size_t MtuBytes = 512;
    size_t MaxActorsPerClientTick = 128;
    float DefaultRelevancyRadiusCm = 5000.0f;

    UVioNetSession();
    virtual ~UVioNetSession() override;

    // Role & transport setup
    static constexpr size_t kMaxConnectSaltsPerServer = 8192;
    bool StartServer(const uint8_t SharedKey[VioNetCrypto::kKeyBytes], double CellSizeCm = 2000.0);
    bool StartServerUdp(uint16_t Port, const uint8_t SharedKey[VioNetCrypto::kKeyBytes], double CellSizeCm = 2000.0);
    bool ConnectLoopbackToServer(UVioNetSession* Server, const uint8_t SharedKey[VioNetCrypto::kKeyBytes]);
    bool ConnectUdp(const std::string& Host, uint16_t ServerPort, const uint8_t SharedKey[VioNetCrypto::kKeyBytes]);
    void Disconnect();

    // Key rotation & protocol security diagnostics
    // Production approval is required by default (fail-closed); development callers must opt out explicitly.
    void SetRequireProductionApprovedTransport(bool bRequire) { bRequireProductionApprovedTransport_ = bRequire; }
    bool GetRequireProductionApprovedTransport() const { return bRequireProductionApprovedTransport_; }
    void SetAllowUnapprovedDevelopmentTransport(bool bAllow) { bRequireProductionApprovedTransport_ = !bAllow; }
    bool RekeyClientSession(const ooo::Uuid7& ClientId);
    uint32_t GetClientKeyEpoch(const ooo::Uuid7& ClientId) const;
    uint32_t GetLocalKeyEpoch() const { return ClientSessionSendCrypto_.GetKeyEpoch(); }
    bool HasPendingClientRekey(const ooo::Uuid7& ClientId) const;
    bool HasClientPreviousEpochKey(const ooo::Uuid7& ClientId) const;
    bool HasLocalPreviousEpochKey() const {
        return ClientSessionRecvCrypto_.HasPreviousEpochKey() || ClientSessionSendCrypto_.HasPreviousEpochKey();
    }
    uint64_t GetRejectedFrameCount() const { return RejectedFrameCount_; }
    size_t GetRecordedConnectSaltCount() const { return RecentConnectSaltSet_.size(); }
    std::string GetServerClientReplyHost(const ooo::Uuid7& ClientId) const;
    uint16_t GetServerClientReplyPort(const ooo::Uuid7& ClientId) const;
    bool SetClientImpairmentConfig(const FVioNetImpairmentConfig& Cfg);
    bool SetServerClientImpairmentConfig(const ooo::Uuid7& ClientId, const FVioNetImpairmentConfig& Cfg);

    EVioNetSessionRole GetRole() const { return Role_; }
    EVioHandshakeState GetClientHandshakeState() const { return ClientHandshakeState_; }
    bool IsClientConnected() const { return ClientHandshakeState_ == EVioHandshakeState::Connected; }
    ooo::Uuid7 GetLocalClientId() const { return LocalClientId_; }
    uint16_t GetBoundUdpPort() const;

    // Client spatial viewpoint (used by server's FVioReplicationGraph)
    void SetClientViewPosition(const FVector& Pos) { ClientViewPosition_ = Pos; }
    const FVector& GetClientViewPosition() const { return ClientViewPosition_; }
    bool SetServerClientViewPosition(const ooo::Uuid7& ClientId, const FVector& Pos);

    // Per-actor relevancy & dormancy configuration (server-side, keyed by ActorId UUIDv7)
    void SetActorRelevancy(const ooo::Uuid7& ActorId, float RelevancyRadiusCm, float NetPriority = 1.0f);
    void SetActorDormancy(const ooo::Uuid7& ActorId, EVioNetDormancy Dormancy);
    EVioNetDormancy GetActorDormancy(const ooo::Uuid7& ActorId) const;
    void FlushNetDormancy(const ooo::Uuid7& ActorId);

    // Fragmented + encrypted application messaging
    ooo::Uuid7 SendMessageToClient(const ooo::Uuid7& ClientId, const std::vector<uint8_t>& Payload);
    ooo::Uuid7 SendMessageToServer(const std::vector<uint8_t>& Payload);
    void DrainReceivedMessages(std::vector<FVioNetCustomMessage>& OutMessages);

    // Simulation ticks
    void TickServer(UWorld* World, double NowSeconds);
    void TickClient(UWorld* World, double NowSeconds);

    // Inspection & diagnostics (all UUIDv7-keyed)
    size_t GetConnectedClientCount() const;
    size_t GetTimedOutClientCount() const { return TimedOutClientIds_.size(); }
    bool IsClientConnectedOnServer(const ooo::Uuid7& ClientId) const;
    EVioHandshakeState GetClientStateOnServer(const ooo::Uuid7& ClientId) const;
    const FVioCongestionController* GetClientCongestionOnServer(const ooo::Uuid7& ClientId) const;
    const FVioCongestionController& GetLocalCongestion() const { return LocalCongestion_; }
    FVioReplicationGraph& GetReplicationGraph() { return ReplicationGraph_; }
    AActor* FindReplicatedActorOnClient(const ooo::Uuid7& ServerActorId) const;
    size_t GetClientReplicatedActorCount() const { return ClientActorsByServerId_.size(); }
    uint64_t GetServerReplicatedActorSendCount(const ooo::Uuid7& ActorId) const;

private:
    friend struct ooo::VioNetSessionTestAccess;
    enum class ControlMsgType : uint8_t {
        Connect = 1,
        Challenge = 2,
        ChallengeResponse = 3,
        Accept = 4,
        Heartbeat = 5,
        HeartbeatAck = 6,
        FragmentedData = 7,
        Rekey = 8,
        RekeyAck = 9
    };

    enum class DataChannelType : uint8_t {
        ActorSnapshot = 1,
        CustomPayload = 2
    };

    struct ServerClientPeer {
        ooo::Uuid7 ClientId;
        UVioNetDriver* Driver = nullptr;
        bool bOwnsDriver = false;
        EVioHandshakeState State = EVioHandshakeState::Disconnected;
        uint64_t ClientNonce = 0;
        uint64_t ServerChallengeNonce = 0;
        std::array<uint8_t, 16> ConnectSalt{};
        std::array<uint8_t, 32> ClientEphPublic{};
        std::array<uint8_t, 32> ServerEphPublic{};
        std::array<uint8_t, 32> ExpectedChallengeProof{};
        std::array<uint8_t, 32> ServerAcceptProof{};
        std::vector<uint8_t> CachedChallengeBody;
        VioNetCrypto HandshakeSendCrypto;
        VioNetCrypto HandshakeRecvCrypto;
        VioNetCrypto SendCrypto;
        VioNetCrypto RecvCrypto;
        uint32_t PendingRekeyEpoch = 0;
        std::vector<uint8_t> PendingRekeyWireFrame;
        double PendingRekeyLastSent = -1e9;
        FVioPacketFragmenter Fragmenter;
        FVioCongestionController Congestion;
        FVector ViewPosition = FVector::ZeroVector;
        double LastRecvTime = 0.0;
        uint32_t NextPacketSeq = 0;
        std::unordered_set<ooo::Uuid7> InitialReplicatedActors;
        std::unordered_set<ooo::Uuid7> PendingDormancyFlush;
    };

    static void DeriveHandshakeKey(const uint8_t SharedKey[VioNetCrypto::kKeyBytes],
                                   const ooo::Uuid7& ClientId,
                                   const uint8_t ConnectSalt[16],
                                   bool bServerToClient,
                                   uint8_t OutKey[VioNetCrypto::kKeyBytes]);

    static void DeriveDirectionalSessionKeys(const uint8_t SharedKey[VioNetCrypto::kKeyBytes],
                                             const uint8_t SharedDh[32],
                                             const ooo::Uuid7& ServerSessionId,
                                             const ooo::Uuid7& ClientId,
                                             const uint8_t ConnectSalt[16],
                                             const uint8_t ClientEphPublic[32],
                                             const uint8_t ServerEphPublic[32],
                                             uint64_t ClientNonce,
                                             uint64_t ServerNonce,
                                             uint8_t OutClientToServerKey[VioNetCrypto::kKeyBytes],
                                             uint8_t OutServerToClientKey[VioNetCrypto::kKeyBytes]);

    static void ComputeChallengeProof(uint64_t ServerNonce,
                                      const ooo::Uuid7& ServerSessionId,
                                      const ooo::Uuid7& ClientId,
                                      const uint8_t ConnectSalt[16],
                                      const uint8_t ClientEphPublic[32],
                                      const uint8_t ServerEphPublic[32],
                                      const uint8_t ClientToServerKey[VioNetCrypto::kKeyBytes],
                                      uint8_t OutProof[32]);

    static void ComputeServerAcceptProof(uint64_t ServerNonce,
                                         const ooo::Uuid7& ServerSessionId,
                                         const ooo::Uuid7& ClientId,
                                         const uint8_t ConnectSalt[16],
                                         const uint8_t ClientEphPublic[32],
                                         const uint8_t ServerEphPublic[32],
                                         const uint8_t ServerToClientKey[VioNetCrypto::kKeyBytes],
                                         uint8_t OutProof[32]);

    bool BuildEncryptedWireFrame(VioNetCrypto& Crypto,
                                 ControlMsgType Type,
                                 const ooo::Uuid7& ClientId,
                                 const std::vector<uint8_t>& Body,
                                 std::vector<uint8_t>& OutWire,
                                 const uint8_t* HandshakeSalt = nullptr);

    void SendEncryptedFrame(UVioNetDriver* Driver,
                            VioNetCrypto& Crypto,
                            ControlMsgType Type,
                            const ooo::Uuid7& ClientId,
                            const std::vector<uint8_t>& Body,
                            const uint8_t* HandshakeSalt = nullptr);

    bool SendFragmentedEncrypted(UVioNetDriver* Driver,
                                 VioNetCrypto& Crypto,
                                 const FVioPacketFragmenter& Fragmenter,
                                 FVioCongestionController& Congestion,
                                 uint32_t& ioSeq,
                                 const ooo::Uuid7& ClientId,
                                 const ooo::Uuid7& MessageId,
                                 DataChannelType Channel,
                                 const std::vector<uint8_t>& Payload,
                                 double NowSeconds);

    void ProcessServerIncoming(UVioNetDriver* SourceDriver,
                               const std::vector<FVioRpcMessage>& Msgs,
                               double NowSeconds);

    void ApplyClientActorSnapshot(UWorld* World, const std::vector<uint8_t>& Data);

    EVioNetSessionRole Role_ = EVioNetSessionRole::None;
    std::array<uint8_t, VioNetCrypto::kKeyBytes> SharedKey_{};
    bool bHasSharedKey_ = false;
    bool bRequireProductionApprovedTransport_ = true;
    uint64_t RejectedFrameCount_ = 0;

    // Server-side state
    UVioNetDriver* ServerUdpDriver_ = nullptr;
    std::vector<UVioNetDriver*> ServerLoopbackDrivers_;
    std::unordered_map<ooo::Uuid7, ServerClientPeer> Clients_;
    std::unordered_set<ooo::Uuid7> TimedOutClientIds_;
    std::unordered_set<std::string> RecentConnectSaltSet_;
    FVioReplicationGraph ReplicationGraph_;
    uint64_t ServerFrame_ = 0;
    double LastServerTickTime_ = 0.0;
    std::unordered_map<ooo::Uuid7, EVioNetDormancy> ActorDormancy_;
    std::unordered_map<ooo::Uuid7, std::pair<float, float>> ActorRelevancyOverrides_;
    std::unordered_map<ooo::Uuid7, uint64_t> ActorReplicationSendCounts_;

    // Client-side state
    UVioNetDriver* ClientDriver_ = nullptr;
    ooo::Uuid7 LocalClientId_;
    ooo::Uuid7 RemoteServerSessionId_;
    EVioHandshakeState ClientHandshakeState_ = EVioHandshakeState::Disconnected;
    uint64_t ClientNonce_ = 0;
    std::array<uint8_t, 16> ClientConnectSalt_{};
    std::array<uint8_t, 32> ClientEphSecret_{};
    std::array<uint8_t, 32> ClientEphPublic_{};
    std::array<uint8_t, 32> ExpectedServerAcceptProof_{};
    VioNetCrypto ClientHandshakeSendCrypto_;
    VioNetCrypto ClientHandshakeRecvCrypto_;
    VioNetCrypto ClientSessionSendCrypto_;
    VioNetCrypto ClientSessionRecvCrypto_;
    FVioPacketFragmenter ClientFragmenter_;
    FVioCongestionController LocalCongestion_;
    FVector ClientViewPosition_ = FVector::ZeroVector;
    double LastHeartbeatSentTime_ = -1e9;
    double LastServerHeardTime_ = 0.0;
    double LastConnectSentTime_ = -1e9;
    uint32_t ClientPacketSeq_ = 0;
    bool bClientConnectSent_ = false;
    std::unordered_map<ooo::Uuid7, AActor*> ClientActorsByServerId_;

    std::vector<FVioNetCustomMessage> ReceivedMessages_;
};

// ============================================================================
// 4. UVioReplayDriver — World Recording, Keyframe/Delta Seeking & Persistence
// ============================================================================
struct FVioReplayActorState {
    ooo::Uuid7 ActorId;
    std::string ClassName;
    FVector Location = FVector::ZeroVector;
    FRotator Rotation = FRotator::ZeroRotator;
    FVector Scale = FVector::OneVector;
    bool bHidden = false;
};

struct FVioReplayFrame {
    ooo::Uuid7 FrameId;
    uint32_t FrameIndex = 0;
    double TimestampSeconds = 0.0;
    bool bIsKeyframe = false;
    std::vector<FVioReplayActorState> KeyframeActors;
    std::vector<FVioReplayActorState> SpawnedOrUpdatedActors;
    std::vector<ooo::Uuid7> DestroyedActorIds;
};

class UVioReplayDriver : public UObject {
    OOO_DECLARE_CLASS(UVioReplayDriver, UObject, VioNet)
public:
    ooo::Uuid7 DriverId;

    UVioReplayDriver();

    // Recording
    void StartRecording(UWorld* World, float KeyframeIntervalS = 2.0f);
    void RecordFrame(UWorld* World, float Dt);
    void StopRecording();

    // Playback & scrubbing
    void StartPlayback(UWorld* World);
    void StopPlayback();
    void SetPlaybackSpeed(float Rate);
    float GetPlaybackSpeed() const { return PlaybackSpeed_; }
    void SetPaused(bool bPaused) { bIsPaused_ = bPaused; }
    bool IsPaused() const { return bIsPaused_; }
    void TickPlayback(UWorld* World, float Dt);
    bool SeekToTime(UWorld* World, double TargetTimeSeconds);

    // Compressed + BLAKE3-authenticated persistence
    bool SaveToFile(const std::string& Path);
    bool LoadFromFile(const std::string& Path);

    // Inspection
    ooo::Uuid7 GetRecordingId() const { return RecordingId_; }
    size_t GetFrameCount() const { return Frames_.size(); }
    size_t GetKeyframeCount() const { return KeyframeIndices_.size(); }
    double GetDurationSeconds() const { return Frames_.empty() ? 0.0 : Frames_.back().TimestampSeconds; }
    double GetPlaybackTimeSeconds() const { return PlaybackTimeSeconds_; }
    bool IsRecording() const { return bIsRecording_; }
    bool IsPlaying() const { return bIsPlaying_; }
    const std::vector<FVioReplayFrame>& GetFrames() const { return Frames_; }
    const FBlake3Hash& GetLastFileDigest() const { return LastFileDigest_; }
    size_t GetLastRawBytes() const { return LastRawBytes_; }
    size_t GetLastCompressedBytes() const { return LastCompressedBytes_; }
    AActor* FindPlaybackActor(const ooo::Uuid7& RecordedActorId) const;

private:
    void CaptureSnapshot(UWorld* World, std::unordered_map<ooo::Uuid7, FVioReplayActorState>& OutMap) const;
    static bool ActorStatesDiffer(const FVioReplayActorState& A, const FVioReplayActorState& B);
    void ReconstructStateAtFrame(size_t FrameIdx,
                                 std::unordered_map<ooo::Uuid7, FVioReplayActorState>& OutState) const;
    void ApplyStateToWorld(UWorld* World,
                           const std::unordered_map<ooo::Uuid7, FVioReplayActorState>& TargetState);

    ooo::Uuid7 RecordingId_;
    float KeyframeIntervalSeconds_ = 2.0f;
    bool bIsRecording_ = false;
    bool bIsPlaying_ = false;
    bool bIsPaused_ = false;
    float PlaybackSpeed_ = 1.0f;
    double RecordTimeSeconds_ = 0.0;
    double LastKeyframeTime_ = -1e9;
    double PlaybackTimeSeconds_ = 0.0;

    std::vector<FVioReplayFrame> Frames_;
    std::vector<size_t> KeyframeIndices_;
    std::unordered_map<ooo::Uuid7, FVioReplayActorState> LastRecordedSnapshot_;
    std::unordered_map<ooo::Uuid7, AActor*> PlaybackActorsByRecordedId_;

    FBlake3Hash LastFileDigest_{};
    size_t LastRawBytes_ = 0;
    size_t LastCompressedBytes_ = 0;
};

struct FVioReplayVisualAssertionResult {
    bool passed = false;
    double ssim = 0.0;
    double psnr_db = 0.0;
    double mae = 0.0;
    double frame_ms = 0.0;
    double rss_mb = 0.0;
    std::string summary;
};

FVioReplayVisualAssertionResult EvaluateReplayVisualAssertion(const uint8_t* actual_rgba,
                                                              const uint8_t* ref_rgba,
                                                              int width,
                                                              int height,
                                                              double min_ssim,
                                                              double max_frame_ms,
                                                              double actual_frame_ms,
                                                              double max_rss_mb,
                                                              double actual_rss_mb);
