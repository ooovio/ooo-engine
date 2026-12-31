#include "ooo/vio_net_advanced.h"
#include "Hash/Blake3.h"
#include "ue/GameFramework/Character.h"
#include "ue/AbilitySystemComponent.h"
#include "../third_party/monocypher/monocypher.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#elif !defined(__APPLE__)
#include <fcntl.h>
#include <sys/random.h>
#include <unistd.h>
#endif

// ============================================================================
// Client-Side Prediction & Server Reconciliation
// ============================================================================

void FVioKinematicIntegrator::SimulateMove(FVector& pos,
                                           FVector& vel,
                                           bool& grounded,
                                           const FVioMoveCommand& cmd) {
    static const FVioKinematicConfig kDefaultConfig{};
    SimulateMove(pos, vel, grounded, cmd, kDefaultConfig);
}

void FVioKinematicIntegrator::SimulateMove(FVector& pos,
                                           FVector& vel,
                                           bool& grounded,
                                           const FVioMoveCommand& cmd,
                                           const FVioKinematicConfig& cfg) {
    const double dt = FMath::Clamp(static_cast<double>(cmd.dt), 0.0, 0.25);
    if (dt <= 0.0) return;

    // Horizontal input (XY plane)
    FVector horiz_input(cmd.move_input.X, cmd.move_input.Y, 0.0);
    const double input_mag = horiz_input.Size2D();
    if (input_mag > 1.0) {
        horiz_input /= input_mag;
    }

    FVector horiz_vel(vel.X, vel.Y, 0.0);
    if (input_mag > 1e-6) {
        const FVector desired_vel = horiz_input * cfg.max_speed_cm_s;
        const FVector delta_v = desired_vel - horiz_vel;
        const double delta_len = delta_v.Size2D();
        const double max_dv = cfg.acceleration_cm_s2 * dt;
        if (delta_len <= max_dv) {
            horiz_vel = desired_vel;
        } else {
            horiz_vel += delta_v * (max_dv / delta_len);
        }
    } else if (grounded) {
        const double decay = std::max(0.0, 1.0 - cfg.ground_friction * dt);
        horiz_vel *= decay;
        if (horiz_vel.SizeSquared2D() < 1e-4) {
            horiz_vel = FVector::ZeroVector;
        }
    }

    vel.X = horiz_vel.X;
    vel.Y = horiz_vel.Y;

    // Jump impulse & gravity
    if (cmd.jump && grounded) {
        vel.Z = cfg.jump_z_velocity_cm_s;
        grounded = false;
    }

    if (!grounded) {
        vel.Z += cfg.gravity_z_cm_s2 * dt;
    }

    // Integrate position
    pos += vel * dt;

    // Ground plane contact
    if (pos.Z <= cfg.ground_plane_z_cm) {
        pos.Z = cfg.ground_plane_z_cm;
        if (vel.Z < 0.0) {
            vel.Z = 0.0;
        }
        grounded = true;
    } else {
        grounded = false;
    }
}

void FVioPredictionController::ResetState(const FVector& pos, const FVector& vel, bool grounded) {
    Position_ = pos;
    Velocity_ = vel;
    Grounded_ = grounded;
    LastAckedSeq_ = 0;
    LastReconciliationErrorCm_ = 0.0;
    UnackedMoves_.clear();
}

void FVioPredictionController::PushAndPredict(const FVioMoveCommand& cmd) {
    UnackedMoves_.push_back(cmd);
    FVioKinematicIntegrator::SimulateMove(Position_, Velocity_, Grounded_, cmd, Config_);
}

void FVioPredictionController::ReconcileWithServer(const FVioAuthState& auth) {
    const FVector prev_predicted_pos = Position_;

    // Discard all acknowledged moves
    while (!UnackedMoves_.empty() && UnackedMoves_.front().seq <= auth.ack_seq) {
        UnackedMoves_.pop_front();
    }

    // Snap to authoritative server state
    Position_ = auth.position;
    Velocity_ = auth.velocity;
    Grounded_ = auth.grounded;
    LastAckedSeq_ = auth.ack_seq;

    // Replay all unacknowledged client moves deterministically
    for (const FVioMoveCommand& pending : UnackedMoves_) {
        if (pending.seq > auth.ack_seq) {
            FVioKinematicIntegrator::SimulateMove(Position_, Velocity_, Grounded_, pending, Config_);
        }
    }

    LastReconciliationErrorCm_ = FVector::Distance(prev_predicted_pos, Position_);
}

// ============================================================================
// Smooth Cubic Hermite Movement Interpolation
// ============================================================================

void FVioHermiteInterpolator::PushSample(const FVioRepMovementSample& sample) {
    if (!Samples_.empty() && sample.timestamp_s < Samples_.back().timestamp_s) {
        return; // ignore out-of-order stale sample
    }
    if (!Samples_.empty() && std::fabs(sample.timestamp_s - Samples_.back().timestamp_s) < 1e-6) {
        Samples_.back() = sample;
        return;
    }
    Samples_.push_back(sample);
    while (Samples_.size() > MaxSamples_) Samples_.pop_front();
}

static double LerpShortestAngleDeg(double a, double b, double t) {
    double diff = std::fmod(b - a + 540.0, 360.0) - 180.0;
    return a + diff * t;
}

bool FVioHermiteInterpolator::Evaluate(double render_time_s, FVector& out_location, FRotator& out_rotation) const {
    if (Samples_.empty()) return false;
    if (Samples_.size() == 1 || render_time_s <= Samples_.front().timestamp_s) {
        out_location = Samples_.front().location;
        out_rotation = Samples_.front().rotation;
        return true;
    }
    if (render_time_s >= Samples_.back().timestamp_s) {
        const auto& last = Samples_.back();
        const double extra = std::min(render_time_s - last.timestamp_s, MaxExtrapolationS_);
        out_location = last.location + last.velocity * extra;
        out_rotation = last.rotation;
        return true;
    }
    for (size_t i = 0; i + 1 < Samples_.size(); ++i) {
        const auto& a = Samples_[i];
        const auto& b = Samples_[i + 1];
        if (render_time_s >= a.timestamp_s && render_time_s <= b.timestamp_s) {
            const double span = std::max(b.timestamp_s - a.timestamp_s, 1e-6);
            const double t = FMath::Clamp((render_time_s - a.timestamp_s) / span, 0.0, 1.0);
            const double t2 = t * t;
            const double t3 = t2 * t;
            const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            const double h10 = t3 - 2.0 * t2 + t;
            const double h01 = -2.0 * t3 + 3.0 * t2;
            const double h11 = t3 - t2;
            out_location = a.location * h00 + a.velocity * (h10 * span)
                         + b.location * h01 + b.velocity * (h11 * span);
            out_rotation = FRotator(
                LerpShortestAngleDeg(a.rotation.Pitch, b.rotation.Pitch, t),
                LerpShortestAngleDeg(a.rotation.Yaw, b.rotation.Yaw, t),
                LerpShortestAngleDeg(a.rotation.Roll, b.rotation.Roll, t));
            return true;
        }
    }
    out_location = Samples_.back().location;
    out_rotation = Samples_.back().rotation;
    return true;
}

// ============================================================================
// FFastArraySerializer — UUIDv7-Keyed Delta-Replicated Dynamic Array
// ============================================================================

ooo::Uuid7 FFastArraySerializer::AddItem(const std::vector<uint8_t>& payload) {
    FFastArraySerializerItem item;
    item.ItemId = ooo::Uuid7::New();
    item.ReplicationKey = 1;
    item.Payload = payload;
    const ooo::Uuid7 id = item.ItemId;
    Items_.emplace(id, std::move(item));
    ++ArrayReplicationKey_;
    return id;
}

bool FFastArraySerializer::UpdateItem(const ooo::Uuid7& item_id, const std::vector<uint8_t>& payload) {
    auto it = Items_.find(item_id);
    if (it == Items_.end()) return false;
    it->second.Payload = payload;
    ++it->second.ReplicationKey;
    ++ArrayReplicationKey_;
    return true;
}

bool FFastArraySerializer::RemoveItem(const ooo::Uuid7& item_id) {
    if (Items_.erase(item_id) == 0) return false;
    ++ArrayReplicationKey_;
    return true;
}

bool FFastArraySerializer::MarkItemDirty(const ooo::Uuid7& item_id) {
    auto it = Items_.find(item_id);
    if (it == Items_.end()) return false;
    ++it->second.ReplicationKey;
    ++ArrayReplicationKey_;
    return true;
}

const FFastArraySerializerItem* FFastArraySerializer::FindItem(const ooo::Uuid7& item_id) const {
    auto it = Items_.find(item_id);
    return (it != Items_.end()) ? &it->second : nullptr;
}

size_t FFastArraySerializer::NetDeltaSerializeWrite(FNetBitWriter& out,
                                                    std::unordered_map<ooo::Uuid7, int32_t>& io_client_keys) const {
    std::vector<const FFastArraySerializerItem*> dirty_items;
    for (const auto& [id, item] : Items_) {
        auto cit = io_client_keys.find(id);
        if (cit == io_client_keys.end() || cit->second != item.ReplicationKey) {
            dirty_items.push_back(&item);
        }
    }
    std::sort(dirty_items.begin(), dirty_items.end(),
              [](const FFastArraySerializerItem* a, const FFastArraySerializerItem* b) {
                  return a->ItemId < b->ItemId;
              });

    std::vector<ooo::Uuid7> removed_ids;
    for (const auto& [cid, key] : io_client_keys) {
        (void)key;
        if (Items_.find(cid) == Items_.end()) removed_ids.push_back(cid);
    }
    std::sort(removed_ids.begin(), removed_ids.end());

    out.WriteUInt32(static_cast<uint32_t>(dirty_items.size()));
    for (const FFastArraySerializerItem* it : dirty_items) {
        out.WriteUuid(it->ItemId);
        out.WriteInt32(it->ReplicationKey);
        out.WriteUInt32(static_cast<uint32_t>(it->Payload.size()));
        if (!it->Payload.empty()) out.WriteBytes(it->Payload.data(), it->Payload.size());
        io_client_keys[it->ItemId] = it->ReplicationKey;
    }

    out.WriteUInt32(static_cast<uint32_t>(removed_ids.size()));
    for (const ooo::Uuid7& rid : removed_ids) {
        out.WriteUuid(rid);
        io_client_keys.erase(rid);
    }
    return dirty_items.size() + removed_ids.size();
}

bool FFastArraySerializer::NetDeltaSerializeRead(FNetBitReader& in,
                                                 std::vector<ooo::Uuid7>* out_added,
                                                 std::vector<ooo::Uuid7>* out_changed,
                                                 std::vector<ooo::Uuid7>* out_removed) {
    const uint32_t dirty_cnt = in.ReadUInt32();
    if (in.HasError() || dirty_cnt > 65536u) return false;
    for (uint32_t i = 0; i < dirty_cnt; ++i) {
        const ooo::Uuid7 id = in.ReadUuid();
        const int32_t rep_key = in.ReadInt32();
        const uint32_t plen = in.ReadUInt32();
        if (in.HasError() || plen > (1u << 20)) return false;
        std::vector<uint8_t> payload(plen);
        if (plen > 0u) in.ReadBytes(payload.data(), plen);
        if (in.HasError()) return false;

        auto it = Items_.find(id);
        if (it == Items_.end()) {
            FFastArraySerializerItem item;
            item.ItemId = id;
            item.ReplicationKey = rep_key;
            item.Payload = std::move(payload);
            auto [ins_it, _] = Items_.emplace(id, std::move(item));
            if (out_added) out_added->push_back(id);
            if (OnItemAdded) OnItemAdded(ins_it->second);
        } else {
            it->second.ReplicationKey = rep_key;
            it->second.Payload = std::move(payload);
            if (out_changed) out_changed->push_back(id);
            if (OnItemChanged) OnItemChanged(it->second);
        }
    }

    const uint32_t rem_cnt = in.ReadUInt32();
    if (in.HasError() || rem_cnt > 65536u) return false;
    for (uint32_t i = 0; i < rem_cnt; ++i) {
        const ooo::Uuid7 rid = in.ReadUuid();
        if (in.HasError()) return false;
        if (Items_.erase(rid) > 0) {
            if (out_removed) out_removed->push_back(rid);
            if (OnItemRemoved) OnItemRemoved(rid);
        }
    }
    ++ArrayReplicationKey_;
    return true;
}

// ============================================================================
// Spatial Replication Graph (FVioReplicationGraph)
// ============================================================================

FVioReplicationGraph::FVioReplicationGraph(double cell_size_cm)
    : CellSizeCm_(std::max(100.0, cell_size_cm)) {}

FVioReplicationGraph::CellCoord FVioReplicationGraph::PositionToCell(const FVector& pos) const {
    return CellCoord{
        static_cast<int64_t>(std::floor(pos.X / CellSizeCm_)),
        static_cast<int64_t>(std::floor(pos.Y / CellSizeCm_))
    };
}

bool FVioReplicationGraph::IsGlobalRelevancy(float radius_cm) const {
    return radius_cm <= 0.0f || static_cast<double>(radius_cm) > CellSizeCm_ * 8.0;
}

void FVioReplicationGraph::RecomputeMaxLocalRadius() {
    double max_r = 0.0;
    for (const auto& kv : Nodes_) {
        if (!kv.second.is_global) {
            max_r = std::max(max_r, static_cast<double>(kv.second.node.relevancy_radius_cm));
        }
    }
    MaxLocalRadiusCm_ = max_r;
}

void FVioReplicationGraph::RegisterActor(const FVioRepNode& node) {
    if (!node.actor_id.IsValid()) return;

    auto existing = Nodes_.find(node.actor_id);
    if (existing != Nodes_.end()) {
        RemoveActor(node.actor_id);
    }

    NodeEntry entry;
    entry.node = node;
    entry.is_global = IsGlobalRelevancy(node.relevancy_radius_cm);
    entry.cell = PositionToCell(node.position);

    if (entry.is_global) {
        GlobalNodes_.insert(node.actor_id);
    } else {
        Grid_[entry.cell].insert(node.actor_id);
        MaxLocalRadiusCm_ = std::max(MaxLocalRadiusCm_, static_cast<double>(node.relevancy_radius_cm));
    }

    Nodes_.emplace(node.actor_id, std::move(entry));
}

bool FVioReplicationGraph::UpdateActorPosition(const ooo::Uuid7& actor_id, const FVector& new_pos) {
    auto it = Nodes_.find(actor_id);
    if (it == Nodes_.end()) return false;

    NodeEntry& entry = it->second;
    entry.node.position = new_pos;

    if (!entry.is_global) {
        const CellCoord new_cell = PositionToCell(new_pos);
        if (!(new_cell == entry.cell)) {
            auto old_bucket = Grid_.find(entry.cell);
            if (old_bucket != Grid_.end()) {
                old_bucket->second.erase(actor_id);
                if (old_bucket->second.empty()) {
                    Grid_.erase(old_bucket);
                }
            }
            entry.cell = new_cell;
            Grid_[new_cell].insert(actor_id);
        }
    }
    return true;
}

bool FVioReplicationGraph::RemoveActor(const ooo::Uuid7& actor_id) {
    auto it = Nodes_.find(actor_id);
    if (it == Nodes_.end()) return false;

    const bool was_global = it->second.is_global;
    const double old_radius = static_cast<double>(it->second.node.relevancy_radius_cm);

    if (was_global) {
        GlobalNodes_.erase(actor_id);
    } else {
        auto bucket = Grid_.find(it->second.cell);
        if (bucket != Grid_.end()) {
            bucket->second.erase(actor_id);
            if (bucket->second.empty()) {
                Grid_.erase(bucket);
            }
        }
    }

    Nodes_.erase(it);
    if (!was_global && old_radius >= MaxLocalRadiusCm_) {
        RecomputeMaxLocalRadius();
    }
    return true;
}

const FVioRepNode* FVioReplicationGraph::FindNode(const ooo::Uuid7& actor_id) const {
    auto it = Nodes_.find(actor_id);
    return it != Nodes_.end() ? &it->second.node : nullptr;
}

void FVioReplicationGraph::GatherRelevantActorsForClient(const FVector& client_pos,
                                                         uint64_t current_frame,
                                                         size_t max_actors,
                                                         std::vector<ooo::Uuid7>& out_ids) {
    out_ids.clear();
    if (max_actors == 0 || Nodes_.empty()) return;

    struct Candidate {
        ooo::Uuid7 id;
        double score = 0.0;
    };

    std::vector<Candidate> candidates;
    auto evaluateActor = [&](const ooo::Uuid7& actor_id) {
        auto it = Nodes_.find(actor_id);
        if (it == Nodes_.end()) return;
        const FVioRepNode& n = it->second.node;

        const double dist_sq = FVector::DistSquared(client_pos, n.position);
        const double radius = static_cast<double>(n.relevancy_radius_cm);
        if (radius > 0.0 && dist_sq > radius * radius) {
            return;
        }

        const double dist = std::sqrt(dist_sq);
        const uint64_t age = (current_frame > n.last_replicated_frame)
            ? (current_frame - n.last_replicated_frame)
            : 0ULL;
        const double prio = std::max(0.001, static_cast<double>(n.net_priority));
        const double dist_factor = (radius > 0.0) ? (1.0 / (1.0 + dist / radius)) : 1.0;
        const double score = prio * (1.0 + static_cast<double>(age)) * (0.5 + 0.5 * dist_factor);

        candidates.push_back(Candidate{actor_id, score});
    };

    // Query spatial hash cells within MaxLocalRadiusCm_
    if (MaxLocalRadiusCm_ > 0.0 && !Grid_.empty()) {
        const int64_t min_cx = static_cast<int64_t>(std::floor((client_pos.X - MaxLocalRadiusCm_) / CellSizeCm_));
        const int64_t max_cx = static_cast<int64_t>(std::floor((client_pos.X + MaxLocalRadiusCm_) / CellSizeCm_));
        const int64_t min_cy = static_cast<int64_t>(std::floor((client_pos.Y - MaxLocalRadiusCm_) / CellSizeCm_));
        const int64_t max_cy = static_cast<int64_t>(std::floor((client_pos.Y + MaxLocalRadiusCm_) / CellSizeCm_));

        for (int64_t cy = min_cy; cy <= max_cy; ++cy) {
            for (int64_t cx = min_cx; cx <= max_cx; ++cx) {
                auto bucket = Grid_.find(CellCoord{cx, cy});
                if (bucket == Grid_.end()) continue;
                for (const ooo::Uuid7& actor_id : bucket->second) {
                    evaluateActor(actor_id);
                }
            }
        }
    }

    // Evaluate global / large-radius actors
    for (const ooo::Uuid7& actor_id : GlobalNodes_) {
        evaluateActor(actor_id);
    }

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (std::fabs(a.score - b.score) > 1e-12) return a.score > b.score;
        return a.id < b.id;
    });

    const size_t count = std::min(max_actors, candidates.size());
    out_ids.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const ooo::Uuid7& selected_id = candidates[i].id;
        out_ids.push_back(selected_id);
        auto it = Nodes_.find(selected_id);
        if (it != Nodes_.end()) {
            it->second.node.last_replicated_frame = current_frame;
        }
    }
}

// ============================================================================
// Authenticated Datagram Cipher (Vendored Monocypher 4.0.3 RFC 8439 AEAD)
// ============================================================================

namespace ooo {

bool FillCryptoRandomBytes(uint8_t* out, size_t len) {
    if (len == 0) return true;
    if (!out) return false;
#if defined(__APPLE__)
    arc4random_buf(out, len);
    return true;
#elif defined(_WIN32)
    size_t offset = 0;
    while (offset < len) {
        const ULONG chunk = static_cast<ULONG>(std::min<size_t>(len - offset, 0x40000000u));
        if (BCryptGenRandom(nullptr, out + offset, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
            return false;
        }
        offset += chunk;
    }
    return true;
#else
    size_t offset = 0;
    while (offset < len) {
        const ssize_t n = ::getrandom(out + offset, len - offset, 0);
        if (n > 0) {
            offset += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && errno == ENOSYS) {
            const int fd = ::open("/dev/urandom", O_RDONLY);
            if (fd < 0) return false;
            while (offset < len) {
                const ssize_t r = ::read(fd, out + offset, len - offset);
                if (r > 0) {
                    offset += static_cast<size_t>(r);
                } else if (r < 0 && errno == EINTR) {
                    continue;
                } else {
                    ::close(fd);
                    return false;
                }
            }
            ::close(fd);
            return true;
        } else {
            return false;
        }
    }
    return true;
#endif
}

} // namespace ooo

namespace {

inline void WriteLE32(uint8_t out[4], uint32_t v) {
    out[0] = static_cast<uint8_t>(v & 0xFFu);
    out[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    out[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    out[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline uint32_t ReadLE32(const uint8_t in[4]) {
    return static_cast<uint32_t>(in[0]) |
           (static_cast<uint32_t>(in[1]) << 8u) |
           (static_cast<uint32_t>(in[2]) << 16u) |
           (static_cast<uint32_t>(in[3]) << 24u);
}

inline void WriteLE64(uint8_t out[8], uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

inline uint64_t ReadLE64(const uint8_t in[8]) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(in[i]) << (i * 8);
    }
    return v;
}

} // namespace

VioNetCrypto::VioNetCrypto() = default;

VioNetCrypto::VioNetCrypto(const uint8_t key[kKeyBytes],
                           EVioNetCryptoDirection dir,
                           uint32_t epoch) {
    (void)SetTrafficKey(key, epoch, dir);
}

VioNetCrypto::~VioNetCrypto() {
    Clear();
    UsedKeyFingerprints_.clear();
}

VioNetCrypto::VioNetCrypto(VioNetCrypto&& other) noexcept {
    *this = std::move(other);
}

VioNetCrypto& VioNetCrypto::operator=(VioNetCrypto&& other) noexcept {
    if (this == &other) return *this;
    Clear();
    std::memcpy(Key_, other.Key_, kKeyBytes);
    std::memcpy(NonceIv_, other.NonceIv_, kAeadNonceBytes);
    bHasKey_ = other.bHasKey_;
    Direction_ = other.Direction_;
    KeyEpoch_ = other.KeyEpoch_;
    SendNonce_ = other.SendNonce_;
    HighestAcceptedNonce_ = other.HighestAcceptedNonce_;
    ReplayWindowMask_ = other.ReplayWindowMask_;
    std::memcpy(PrevKey_, other.PrevKey_, kKeyBytes);
    std::memcpy(PrevNonceIv_, other.PrevNonceIv_, kAeadNonceBytes);
    bHasPrevKey_ = other.bHasPrevKey_;
    PrevEpoch_ = other.PrevEpoch_;
    PrevHighestAcceptedNonce_ = other.PrevHighestAcceptedNonce_;
    PrevReplayWindowMask_ = other.PrevReplayWindowMask_;
    UsedKeyFingerprints_ = std::move(other.UsedKeyFingerprints_);
    other.Clear();
    other.UsedKeyFingerprints_.clear();
    return *this;
}

void VioNetCrypto::WipeActiveAndPreviousKeys() {
    crypto_wipe(Key_, sizeof(Key_));
    crypto_wipe(NonceIv_, sizeof(NonceIv_));
    bHasKey_ = false;
    KeyEpoch_ = 0;
    SendNonce_ = 0;
    ResetReplayWindow();
    DropPreviousEpochKey();
}

void VioNetCrypto::Clear() {
    WipeActiveAndPreviousKeys();
}

void VioNetCrypto::DropPreviousEpochKey() {
    crypto_wipe(PrevKey_, sizeof(PrevKey_));
    crypto_wipe(PrevNonceIv_, sizeof(PrevNonceIv_));
    bHasPrevKey_ = false;
    PrevEpoch_ = 0;
    PrevHighestAcceptedNonce_ = 0;
    PrevReplayWindowMask_ = 0;
}

std::string VioNetCrypto::ComputeKeyTupleFingerprint(const uint8_t key[kKeyBytes],
                                                     uint32_t epoch,
                                                     EVioNetCryptoDirection dir) {
    uint8_t digest[16]{};
    crypto_blake2b_ctx ctx;
    crypto_blake2b_keyed_init(&ctx, sizeof(digest), key, kKeyBytes);
    static constexpr char kFpDomain[] = "ooo-vionet-keyfp-v3";
    crypto_blake2b_update(&ctx, reinterpret_cast<const uint8_t*>(kFpDomain), sizeof(kFpDomain) - 1);
    uint8_t meta[6]{};
    meta[0] = kProtocolVersion;
    meta[1] = static_cast<uint8_t>(dir);
    WriteLE32(meta + 2, epoch);
    crypto_blake2b_update(&ctx, meta, sizeof(meta));
    crypto_blake2b_final(&ctx, digest);
    crypto_wipe(&ctx, sizeof(ctx));
    std::string out(reinterpret_cast<const char*>(digest), sizeof(digest));
    crypto_wipe(digest, sizeof(digest));
    return out;
}

void VioNetCrypto::DeriveNonceIv(const uint8_t key[kKeyBytes],
                                 uint32_t epoch,
                                 EVioNetCryptoDirection dir,
                                 uint8_t out_iv[kAeadNonceBytes]) {
    crypto_blake2b_ctx ctx;
    crypto_blake2b_keyed_init(&ctx, kAeadNonceBytes, key, kKeyBytes);
    static constexpr char kIvDomain[] = "ooo-vionet-iv-v3";
    crypto_blake2b_update(&ctx, reinterpret_cast<const uint8_t*>(kIvDomain), sizeof(kIvDomain) - 1);
    uint8_t meta[6]{};
    meta[0] = kProtocolVersion;
    meta[1] = static_cast<uint8_t>(dir);
    WriteLE32(meta + 2, epoch);
    crypto_blake2b_update(&ctx, meta, sizeof(meta));
    crypto_blake2b_final(&ctx, out_iv);
    crypto_wipe(&ctx, sizeof(ctx));
}

void VioNetCrypto::BuildAeadNonce(const uint8_t iv[kAeadNonceBytes],
                                  uint32_t epoch,
                                  uint64_t counter,
                                  uint8_t out_nonce[kAeadNonceBytes]) {
    uint8_t raw[kAeadNonceBytes]{};
    WriteLE32(raw, epoch);
    WriteLE64(raw + 4, counter);
    for (size_t i = 0; i < kAeadNonceBytes; ++i) {
        out_nonce[i] = static_cast<uint8_t>(raw[i] ^ iv[i]);
    }
}

bool VioNetCrypto::SetTrafficKey(const uint8_t key[kKeyBytes],
                                 uint32_t epoch,
                                 EVioNetCryptoDirection dir) {
    if (!key || epoch == 0) return false;
    // Fail closed once the non-evicting per-context key lifetime ceiling is reached;
    // callers must establish a fresh handshake/context rather than evicting history.
    if (UsedKeyFingerprints_.size() >= kMaxKeyLifetimeRotations) {
        return false;
    }
    // Never reinstall any previously used (key, epoch, direction) tuple on this context
    // (blocks both immediate reinstall and K1 -> K2 -> K1 nonce-counter reset).
    const std::string fp = ComputeKeyTupleFingerprint(key, epoch, dir);
    if (UsedKeyFingerprints_.find(fp) != UsedKeyFingerprints_.end()) {
        return false;
    }
    WipeActiveAndPreviousKeys();
    std::memcpy(Key_, key, kKeyBytes);
    Direction_ = dir;
    KeyEpoch_ = epoch;
    DeriveNonceIv(Key_, KeyEpoch_, Direction_, NonceIv_);
    bHasKey_ = true;
    SendNonce_ = 0;
    ResetReplayWindow();
    UsedKeyFingerprints_.insert(fp);
    return true;
}

bool VioNetCrypto::Rekey(const uint8_t* extra_entropy, size_t entropy_len) {
    if (!bHasKey_ || KeyEpoch_ == UINT32_MAX) return false;
    if (entropy_len > 0 && !extra_entropy) return false;
    // Fail closed once the non-evicting per-context rotation budget is exhausted.
    if (UsedKeyFingerprints_.size() >= kMaxKeyLifetimeRotations) {
        return false;
    }

    const uint32_t next_epoch = KeyEpoch_ + 1u;
    uint8_t next_key[kKeyBytes]{};
    crypto_blake2b_ctx ctx;
    crypto_blake2b_keyed_init(&ctx, kKeyBytes, Key_, kKeyBytes);
    static constexpr char kRekeyDomain[] = "ooo-vionet-rekey-v3";
    crypto_blake2b_update(&ctx, reinterpret_cast<const uint8_t*>(kRekeyDomain), sizeof(kRekeyDomain) - 1);
    uint8_t meta[6]{};
    meta[0] = kProtocolVersion;
    meta[1] = static_cast<uint8_t>(Direction_);
    WriteLE32(meta + 2, next_epoch);
    crypto_blake2b_update(&ctx, meta, sizeof(meta));
    if (extra_entropy && entropy_len > 0) {
        crypto_blake2b_update(&ctx, extra_entropy, entropy_len);
    }
    crypto_blake2b_final(&ctx, next_key);
    crypto_wipe(&ctx, sizeof(ctx));

    const std::string next_fp = ComputeKeyTupleFingerprint(next_key, next_epoch, Direction_);
    if (UsedKeyFingerprints_.find(next_fp) != UsedKeyFingerprints_.end()) {
        crypto_wipe(next_key, sizeof(next_key));
        return false;
    }

    // Preserve previous epoch for bounded in-flight packet decryption
    std::memcpy(PrevKey_, Key_, kKeyBytes);
    std::memcpy(PrevNonceIv_, NonceIv_, kAeadNonceBytes);
    bHasPrevKey_ = true;
    PrevEpoch_ = KeyEpoch_;
    PrevHighestAcceptedNonce_ = HighestAcceptedNonce_;
    PrevReplayWindowMask_ = ReplayWindowMask_;

    std::memcpy(Key_, next_key, kKeyBytes);
    crypto_wipe(next_key, sizeof(next_key));
    KeyEpoch_ = next_epoch;
    DeriveNonceIv(Key_, KeyEpoch_, Direction_, NonceIv_);
    SendNonce_ = 0;
    ResetReplayWindow();
    UsedKeyFingerprints_.insert(next_fp);
    return true;
}

void VioNetCrypto::ResetReplayWindow() {
    HighestAcceptedNonce_ = 0;
    ReplayWindowMask_ = 0;
}

bool VioNetCrypto::DeriveSubkey(const uint8_t master_key[kKeyBytes],
                                const char* domain,
                                const uint8_t* context,
                                size_t context_len,
                                uint8_t out_key[kKeyBytes]) {
    if (!master_key || !domain || !out_key) return false;
    if (context_len > 0 && !context) return false;
    crypto_blake2b_ctx ctx;
    crypto_blake2b_keyed_init(&ctx, kKeyBytes, master_key, kKeyBytes);
    const size_t dlen = std::strlen(domain);
    uint8_t len_buf[8]{};
    WriteLE64(len_buf, static_cast<uint64_t>(dlen));
    crypto_blake2b_update(&ctx, len_buf, 8);
    if (dlen > 0) {
        crypto_blake2b_update(&ctx, reinterpret_cast<const uint8_t*>(domain), dlen);
    }
    WriteLE64(len_buf, static_cast<uint64_t>(context_len));
    crypto_blake2b_update(&ctx, len_buf, 8);
    if (context && context_len > 0) {
        crypto_blake2b_update(&ctx, context, context_len);
    }
    crypto_blake2b_final(&ctx, out_key);
    crypto_wipe(&ctx, sizeof(ctx));
    return true;
}

bool VioNetCrypto::GenerateX25519Keypair(uint8_t out_secret[32], uint8_t out_public[32]) {
    if (!out_secret || !out_public) return false;
    if (!ooo::FillCryptoRandomBytes(out_secret, 32)) return false;
    crypto_x25519_public_key(out_public, out_secret);
    return true;
}

bool VioNetCrypto::ComputeX25519SharedSecret(const uint8_t local_secret[32],
                                             const uint8_t remote_public[32],
                                             uint8_t out_shared[32]) {
    if (!local_secret || !remote_public || !out_shared) return false;
    crypto_x25519(out_shared, local_secret, remote_public);
    // Reject low-order / all-zero shared secrets in constant time (RFC 7748 Section 6.1)
    static const uint8_t kZeros[32]{};
    if (crypto_verify32(out_shared, kZeros) == 0) {
        crypto_wipe(out_shared, 32);
        return false;
    }
    return true;
}

void VioNetCrypto::WipeMemory(void* ptr, size_t len) {
    if (ptr && len > 0) {
        crypto_wipe(ptr, len);
    }
}

bool VioNetCrypto::CheckReplayWindowState(uint64_t nonce, uint64_t highest, uint64_t mask) {
    if (nonce == 0) return false;
    if (nonce > highest) return true;
    const uint64_t diff = highest - nonce;
    if (diff >= kReplayWindowBits) return false;
    return (mask & (1ULL << diff)) == 0;
}

void VioNetCrypto::AcceptNonceInWindowState(uint64_t nonce, uint64_t& highest, uint64_t& mask) {
    if (nonce > highest) {
        const uint64_t shift = nonce - highest;
        if (shift >= kReplayWindowBits) {
            mask = 1ULL;
        } else {
            mask = (mask << shift) | 1ULL;
        }
        highest = nonce;
    } else {
        const uint64_t diff = highest - nonce;
        if (diff < kReplayWindowBits) {
            mask |= (1ULL << diff);
        }
    }
}

bool VioNetCrypto::EncryptPacket(const uint8_t* plaintext,
                                 size_t plaintext_len,
                                 std::vector<uint8_t>& out_packet,
                                 const uint8_t* aad,
                                 size_t aad_len) {
    if (!bHasKey_) return false;
    if (plaintext_len > 0 && !plaintext) return false;
    if (aad_len > 0 && !aad) return false;
    if (SendNonce_ >= kMaxPacketsPerKey) return false;

    const uint64_t counter = ++SendNonce_;
    out_packet.resize(kHeaderBytes + plaintext_len + kTagBytes);

    uint8_t* hdr = out_packet.data();
    hdr[0] = kProtocolVersion;
    hdr[1] = static_cast<uint8_t>(Direction_);
    WriteLE32(hdr + 2, KeyEpoch_);
    WriteLE64(hdr + 6, counter);

    std::vector<uint8_t> full_aad;
    full_aad.reserve(kHeaderBytes + aad_len);
    full_aad.insert(full_aad.end(), hdr, hdr + kHeaderBytes);
    if (aad && aad_len > 0) {
        full_aad.insert(full_aad.end(), aad, aad + aad_len);
    }

    uint8_t aead_nonce[kAeadNonceBytes]{};
    BuildAeadNonce(NonceIv_, KeyEpoch_, counter, aead_nonce);

    crypto_aead_ctx aead_ctx;
    crypto_aead_init_ietf(&aead_ctx, Key_, aead_nonce);
    crypto_aead_write(&aead_ctx,
                      out_packet.data() + kHeaderBytes,
                      out_packet.data() + kHeaderBytes + plaintext_len,
                      full_aad.data(),
                      full_aad.size(),
                      plaintext,
                      plaintext_len);
    crypto_wipe(&aead_ctx, sizeof(aead_ctx));
    crypto_wipe(aead_nonce, sizeof(aead_nonce));
    return true;
}

bool VioNetCrypto::EncryptPacket(const std::vector<uint8_t>& plaintext,
                                 std::vector<uint8_t>& out_packet) {
    return EncryptPacket(plaintext.data(), plaintext.size(), out_packet, nullptr, 0);
}

bool VioNetCrypto::DecryptAndVerifyPacket(const uint8_t* packet,
                                          size_t packet_len,
                                          std::vector<uint8_t>& out_plaintext,
                                          uint64_t* out_nonce,
                                          const uint8_t* aad,
                                          size_t aad_len,
                                          uint32_t* out_epoch) {
    out_plaintext.clear();
    if (!bHasKey_ || !packet || packet_len < kOverheadBytes) return false;
    if (aad_len > 0 && !aad) return false;

    const uint8_t version = packet[0];
    const uint8_t dir = packet[1];
    const uint32_t epoch = ReadLE32(packet + 2);
    const uint64_t counter = ReadLE64(packet + 6);

    if (version != kProtocolVersion) return false;
    if (dir != static_cast<uint8_t>(Direction_)) return false;
    if (epoch == 0 || counter == 0) return false;

    const uint8_t* active_key = nullptr;
    const uint8_t* active_iv = nullptr;
    uint64_t* active_highest = nullptr;
    uint64_t* active_mask = nullptr;

    if (epoch == KeyEpoch_) {
        active_key = Key_;
        active_iv = NonceIv_;
        active_highest = &HighestAcceptedNonce_;
        active_mask = &ReplayWindowMask_;
    } else if (bHasPrevKey_ && epoch == PrevEpoch_) {
        active_key = PrevKey_;
        active_iv = PrevNonceIv_;
        active_highest = &PrevHighestAcceptedNonce_;
        active_mask = &PrevReplayWindowMask_;
    } else {
        return false;
    }

    if (!CheckReplayWindowState(counter, *active_highest, *active_mask)) {
        return false;
    }

    const size_t ciphertext_len = packet_len - kOverheadBytes;
    const uint8_t* ciphertext = packet + kHeaderBytes;
    const uint8_t* received_tag = packet + kHeaderBytes + ciphertext_len;

    std::vector<uint8_t> full_aad;
    full_aad.reserve(kHeaderBytes + aad_len);
    full_aad.insert(full_aad.end(), packet, packet + kHeaderBytes);
    if (aad && aad_len > 0) {
        full_aad.insert(full_aad.end(), aad, aad + aad_len);
    }

    uint8_t aead_nonce[kAeadNonceBytes]{};
    BuildAeadNonce(active_iv, epoch, counter, aead_nonce);

    out_plaintext.resize(ciphertext_len);
    crypto_aead_ctx aead_ctx;
    crypto_aead_init_ietf(&aead_ctx, active_key, aead_nonce);
    const int mismatch = crypto_aead_read(&aead_ctx,
                                          out_plaintext.data(),
                                          received_tag,
                                          full_aad.data(),
                                          full_aad.size(),
                                          ciphertext,
                                          ciphertext_len);
    crypto_wipe(&aead_ctx, sizeof(aead_ctx));
    crypto_wipe(aead_nonce, sizeof(aead_nonce));

    if (mismatch != 0) {
        if (!out_plaintext.empty()) {
            crypto_wipe(out_plaintext.data(), out_plaintext.size());
        }
        out_plaintext.clear();
        return false;
    }

    // Only advance anti-replay window after Poly1305 AEAD verification succeeds
    AcceptNonceInWindowState(counter, *active_highest, *active_mask);
    if (out_nonce) {
        *out_nonce = counter;
    }
    if (out_epoch) {
        *out_epoch = epoch;
    }
    return true;
}

bool VioNetCrypto::DecryptAndVerifyPacket(const std::vector<uint8_t>& packet,
                                          std::vector<uint8_t>& out_plaintext,
                                          uint64_t* out_nonce) {
    return DecryptAndVerifyPacket(packet.data(), packet.size(), out_plaintext, out_nonce, nullptr, 0, nullptr);
}

// ============================================================================
// Authoritative Dedicated-Server Movement & GAS Combat Sessions (UUIDv7-Keyed)
// ============================================================================

void FVioNetMoveRpc::Serialize(FNetBitWriter& out) const {
    out.WriteBits(0xA1u, 8);
    out.WriteUuid(character_id);
    out.WriteUInt32(seq);
    out.WriteFloat(dt);
    out.WriteVector(move_input);
    out.WriteBool(jump);
    out.WriteVector(client_pos);
}

bool FVioNetMoveRpc::Deserialize(FNetBitReader& in) {
    const uint32_t tag = in.ReadBits(8);
    if (in.HasError() || tag != 0xA1u) return false;
    character_id = in.ReadUuid();
    seq = in.ReadUInt32();
    dt = in.ReadFloat();
    move_input = in.ReadVector();
    jump = in.ReadBool();
    client_pos = in.ReadVector();
    return !in.HasError();
}

void FVioNetAdjustRpc::Serialize(FNetBitWriter& out) const {
    out.WriteBits(0xA2u, 8);
    out.WriteUuid(character_id);
    out.WriteUInt32(ack_seq);
    out.WriteVector(auth_pos);
    out.WriteVector(auth_vel);
    out.WriteBool(grounded);
}

bool FVioNetAdjustRpc::Deserialize(FNetBitReader& in) {
    const uint32_t tag = in.ReadBits(8);
    if (in.HasError() || tag != 0xA2u) return false;
    character_id = in.ReadUuid();
    ack_seq = in.ReadUInt32();
    auth_pos = in.ReadVector();
    auth_vel = in.ReadVector();
    grounded = in.ReadBool();
    return !in.HasError();
}

void FVioAuthoritativeMovementSession::BindCharacter(const ooo::Uuid7& character_id,
                                                     ACharacter* character,
                                                     const FVioKinematicConfig& cfg) {
    if (!character_id.IsValid()) return;
    Entry e;
    e.character = character;
    e.cfg = cfg;
    if (character) {
        if (auto* cmc = character->GetCharacterMovement()) {
            if (cmc->MaxWalkSpeed > 1.0f) e.cfg.max_speed_cm_s = static_cast<double>(cmc->MaxWalkSpeed);
            if (cmc->JumpZVelocity > 1.0f) e.cfg.jump_z_velocity_cm_s = static_cast<double>(cmc->JumpZVelocity);
        }
        e.auth_pos = character->GetActorLocation();
    }
    e.predictor.SetConfig(e.cfg);
    e.predictor.ResetState(e.auth_pos, FVector::ZeroVector, true);
    Entries_[character_id] = std::move(e);
}

bool FVioAuthoritativeMovementSession::ClientPredictAndBuildMoveRpc(const ooo::Uuid7& character_id,
                                                                    const FVector& move_input,
                                                                    bool jump,
                                                                    float dt,
                                                                    std::vector<uint8_t>& out_rpc) {
    auto it = Entries_.find(character_id);
    if (it == Entries_.end()) return false;
    auto& e = it->second;

    FVioMoveCommand cmd{};
    cmd.seq = e.next_client_seq++;
    cmd.dt = dt;
    cmd.move_input = move_input;
    cmd.jump = jump;
    e.predictor.PushAndPredict(cmd);
    if (e.character) {
        e.character->SetActorLocation(e.predictor.GetPosition());
        if (auto* cmc = e.character->GetCharacterMovement()) {
            cmc->Velocity = e.predictor.GetVelocity();
        }
    }

    FVioNetMoveRpc rpc{};
    rpc.character_id = character_id;
    rpc.seq = cmd.seq;
    rpc.dt = dt;
    rpc.move_input = move_input;
    rpc.jump = jump;
    rpc.client_pos = e.predictor.GetPosition();
    FNetBitWriter w;
    rpc.Serialize(w);
    out_rpc = w.GetBuffer();
    return true;
}

bool FVioAuthoritativeMovementSession::ServerProcessMoveRpc(const std::vector<uint8_t>& move_rpc,
                                                            double server_time_s,
                                                            std::vector<uint8_t>& out_adjust_rpc) {
    if (move_rpc.empty()) return false;
    FNetBitReader r(move_rpc.data(), move_rpc.size());
    FVioNetMoveRpc rpc{};
    if (!rpc.Deserialize(r)) return false;

    auto it = Entries_.find(rpc.character_id);
    if (it == Entries_.end()) return false;
    auto& e = it->second;

    // Ignore out-of-order / replayed stale move sequences under UDP packet reorder
    if (rpc.seq <= e.server_last_seq) return false;

    // If intermediate move packets were dropped by UDP impairment, bridge missing dt steps smoothly
    const uint32_t missed = rpc.seq - e.server_last_seq - 1u;
    const uint32_t bridge_steps = std::min(missed, 4u);
    for (uint32_t k = 0; k < bridge_steps; ++k) {
        FVioMoveCommand bcmd{};
        bcmd.seq = e.server_last_seq + 1u + k;
        bcmd.dt = rpc.dt;
        bcmd.move_input = rpc.move_input;
        bcmd.jump = false;
        FVioKinematicIntegrator::SimulateMove(e.auth_pos, e.auth_vel, e.auth_grounded, bcmd, e.cfg);
    }

    FVioMoveCommand cmd{};
    cmd.seq = rpc.seq;
    cmd.dt = rpc.dt;
    cmd.move_input = rpc.move_input;
    cmd.jump = rpc.jump;
    FVioKinematicIntegrator::SimulateMove(e.auth_pos, e.auth_vel, e.auth_grounded, cmd, e.cfg);
    e.server_last_seq = rpc.seq;
    if (e.character) {
        e.character->SetActorLocation(e.auth_pos);
        if (auto* cmc = e.character->GetCharacterMovement()) {
            cmc->Velocity = e.auth_vel;
        }
    }
    e.pos_history.emplace_back(server_time_s, e.auth_pos);
    while (e.pos_history.size() > 64u) e.pos_history.pop_front();

    FVioNetAdjustRpc adj{};
    adj.character_id = rpc.character_id;
    adj.ack_seq = rpc.seq;
    adj.auth_pos = e.auth_pos;
    adj.auth_vel = e.auth_vel;
    adj.grounded = e.auth_grounded;
    FNetBitWriter w;
    adj.Serialize(w);
    out_adjust_rpc = w.GetBuffer();
    return true;
}

bool FVioAuthoritativeMovementSession::ClientApplyAdjustRpc(const std::vector<uint8_t>& adjust_rpc) {
    if (adjust_rpc.empty()) return false;
    FNetBitReader r(adjust_rpc.data(), adjust_rpc.size());
    FVioNetAdjustRpc adj{};
    if (!adj.Deserialize(r)) return false;

    auto it = Entries_.find(adj.character_id);
    if (it == Entries_.end()) return false;
    auto& e = it->second;
    if (adj.ack_seq < e.predictor.GetLastAckedSeq()) return false;

    FVioAuthState auth{};
    auth.ack_seq = adj.ack_seq;
    auth.position = adj.auth_pos;
    auth.velocity = adj.auth_vel;
    auth.grounded = adj.grounded;
    e.predictor.ReconcileWithServer(auth);
    if (e.character) {
        e.character->SetActorLocation(e.predictor.GetPosition());
        if (auto* cmc = e.character->GetCharacterMovement()) {
            cmc->Velocity = e.predictor.GetVelocity();
        }
    }
    return true;
}

bool FVioAuthoritativeMovementSession::GetCharacterState(const ooo::Uuid7& character_id,
                                                         FVector& out_pos,
                                                         FVector& out_vel,
                                                         bool& out_grounded) const {
    auto it = Entries_.find(character_id);
    if (it == Entries_.end()) return false;
    const auto& e = it->second;
    if (e.server_last_seq > 0u) {
        out_pos = e.auth_pos; out_vel = e.auth_vel; out_grounded = e.auth_grounded;
    } else {
        out_pos = e.predictor.GetPosition(); out_vel = e.predictor.GetVelocity(); out_grounded = e.predictor.IsGrounded();
    }
    return true;
}

double FVioAuthoritativeMovementSession::GetLastReconciliationErrorCm(const ooo::Uuid7& character_id) const {
    auto it = Entries_.find(character_id);
    return (it != Entries_.end()) ? it->second.predictor.GetReconciliationErrorCm() : 0.0;
}

uint32_t FVioAuthoritativeMovementSession::GetServerLastSeq(const ooo::Uuid7& character_id) const {
    auto it = Entries_.find(character_id);
    return (it != Entries_.end()) ? it->second.server_last_seq : 0u;
}

bool FVioAuthoritativeMovementSession::SampleHistoricalPosition(const ooo::Uuid7& character_id,
                                                                double query_time_s,
                                                                FVector& out_pos) const {
    auto it = Entries_.find(character_id);
    if (it == Entries_.end() || it->second.pos_history.empty()) return false;
    const auto& hist = it->second.pos_history;
    if (query_time_s <= hist.front().first) { out_pos = hist.front().second; return true; }
    if (query_time_s >= hist.back().first) { out_pos = hist.back().second; return true; }
    for (size_t i = 0; i + 1 < hist.size(); ++i) {
        if (query_time_s >= hist[i].first && query_time_s <= hist[i + 1].first) {
            const double span = std::max(1e-6, hist[i + 1].first - hist[i].first);
            const double t = (query_time_s - hist[i].first) / span;
            out_pos = FMath::Lerp(hist[i].second, hist[i + 1].second, t);
            return true;
        }
    }
    out_pos = hist.back().second;
    return true;
}

void FVioNetFireAbilityRpc::Serialize(FNetBitWriter& out) const {
    out.WriteBits(0xB1u, 8);
    out.WriteUuid(attacker_id);
    out.WriteUuid(ability_id);
    out.WriteUInt32(shot_seq);
    out.WriteVector(origin);
    out.WriteVector(dir);
    out.WriteFloat(damage);
    out.WriteFloat(max_range_cm);
}

bool FVioNetFireAbilityRpc::Deserialize(FNetBitReader& in) {
    const uint32_t tag = in.ReadBits(8);
    if (in.HasError() || tag != 0xB1u) return false;
    attacker_id = in.ReadUuid();
    ability_id = in.ReadUuid();
    shot_seq = in.ReadUInt32();
    origin = in.ReadVector();
    dir = in.ReadVector();
    damage = in.ReadFloat();
    max_range_cm = in.ReadFloat();
    return !in.HasError();
}

void FVioNetGasStateRpc::Serialize(FNetBitWriter& out) const {
    out.WriteBits(0xB2u, 8);
    out.WriteUuid(target_id);
    out.WriteUInt32(state_seq);
    out.WriteFloat(health);
    out.WriteFloat(max_health);
}

bool FVioNetGasStateRpc::Deserialize(FNetBitReader& in) {
    const uint32_t tag = in.ReadBits(8);
    if (in.HasError() || tag != 0xB2u) return false;
    target_id = in.ReadUuid();
    state_seq = in.ReadUInt32();
    health = in.ReadFloat();
    max_health = in.ReadFloat();
    return !in.HasError();
}

void FVioAuthoritativeCombatSession::RegisterCombatant(const ooo::Uuid7& actor_id,
                                                       ACharacter* character,
                                                       UAbilitySystemComponent* asc,
                                                       float initial_health,
                                                       float max_health) {
    if (!actor_id.IsValid()) return;
    Combatant c;
    c.character = character;
    c.asc = asc;
    c.health = initial_health;
    c.max_health = max_health;
    if (asc) {
        asc->SetNumericAttributeBase(FName(TEXT("MaxHealth")), max_health);
        asc->SetNumericAttributeBase(FName(TEXT("Health")), initial_health);
    }
    Combatants_[actor_id] = std::move(c);
}

bool FVioAuthoritativeCombatSession::ClientBuildFireAbilityRpc(const ooo::Uuid7& attacker_id,
                                                               const ooo::Uuid7& ability_id,
                                                               const FVector& origin,
                                                               const FVector& dir,
                                                               float damage,
                                                               uint32_t shot_seq,
                                                               std::vector<uint8_t>& out_rpc) const {
    if (!attacker_id.IsValid() || !ability_id.IsValid()) return false;
    FVioNetFireAbilityRpc rpc{};
    rpc.attacker_id = attacker_id;
    rpc.ability_id = ability_id;
    rpc.shot_seq = shot_seq;
    rpc.origin = origin;
    rpc.dir = dir.GetSafeNormal();
    rpc.damage = damage;
    FNetBitWriter w;
    rpc.Serialize(w);
    out_rpc = w.GetBuffer();
    return true;
}

bool FVioAuthoritativeCombatSession::ServerValidateAndApplyHit(const std::vector<uint8_t>& fire_rpc,
                                                               std::vector<uint8_t>& out_gas_state_rpc,
                                                               ooo::Uuid7* out_hit_target_id) {
    if (fire_rpc.empty()) return false;
    FNetBitReader r(fire_rpc.data(), fire_rpc.size());
    FVioNetFireAbilityRpc rpc{};
    if (!rpc.Deserialize(r)) return false;

    auto ait = Combatants_.find(rpc.attacker_id);
    if (ait == Combatants_.end()) return false;
    if (!ait->second.processed_shot_seqs.insert(rpc.shot_seq).second) return false; // deduplicate reliable retransmit

    const FVector ray_dir = rpc.dir.GetSafeNormal();
    if (ray_dir.IsNearlyZero()) return false;

    // Authoritative server-side capsule/sphere ray test against all non-attacker combatants
    ooo::Uuid7 best_target;
    double best_t = static_cast<double>(rpc.max_range_cm);
    const double kHitRadius = 90.0;
    for (auto& [cid, comb] : Combatants_) {
        if (cid == rpc.attacker_id || !comb.character) continue;
        const FVector center = comb.character->GetActorLocation();
        const FVector oc = center - rpc.origin;
        const double t_proj = FVector::DotProduct(oc, ray_dir);
        if (t_proj < 0.0 || t_proj > best_t) continue;
        const FVector closest = rpc.origin + ray_dir * t_proj;
        const double dist_sq = FVector::DistSquared(closest, center);
        if (dist_sq <= kHitRadius * kHitRadius) {
            best_t = t_proj;
            best_target = cid;
        }
    }
    if (!best_target.IsValid()) return false;

    auto& tgt = Combatants_[best_target];
    tgt.health = std::max(0.0f, tgt.health - std::max(0.0f, rpc.damage));
    if (tgt.asc) {
        tgt.asc->SetNumericAttributeBase(FName(TEXT("Health")), tgt.health);
    }
    ++ConfirmedHits_;
    if (out_hit_target_id) *out_hit_target_id = best_target;

    FVioNetGasStateRpc rep{};
    rep.target_id = best_target;
    rep.state_seq = NextStateSeq_++;
    rep.health = tgt.health;
    rep.max_health = tgt.max_health;
    FNetBitWriter w;
    rep.Serialize(w);
    out_gas_state_rpc = w.GetBuffer();
    return true;
}

bool FVioAuthoritativeCombatSession::ClientApplyGasStateRpc(const std::vector<uint8_t>& gas_state_rpc) {
    if (gas_state_rpc.empty()) return false;
    FNetBitReader r(gas_state_rpc.data(), gas_state_rpc.size());
    FVioNetGasStateRpc rep{};
    if (!rep.Deserialize(r)) return false;

    auto it = Combatants_.find(rep.target_id);
    if (it == Combatants_.end()) return false;
    auto& c = it->second;
    if (rep.state_seq <= c.last_state_seq) return false;
    c.last_state_seq = rep.state_seq;
    c.health = rep.health;
    c.max_health = rep.max_health;
    if (c.asc) {
        c.asc->SetNumericAttributeBase(FName(TEXT("MaxHealth")), rep.max_health);
        c.asc->SetNumericAttributeBase(FName(TEXT("Health")), rep.health);
    }
    return true;
}

float FVioAuthoritativeCombatSession::GetCombatantHealth(const ooo::Uuid7& actor_id) const {
    auto it = Combatants_.find(actor_id);
    if (it == Combatants_.end()) return -1.0f;
    if (it->second.asc) return it->second.asc->GetNumericAttribute(FName(TEXT("Health")));
    return it->second.health;
}

// ============================================================================
// Wave 7 Track 8a: Large-Scale Networked World Systems
// ============================================================================

// ----------------------------------------------------------------------------
// 1. FVioSpatialInterestGrid
// ----------------------------------------------------------------------------

FVioSpatialInterestGrid::FVioSpatialInterestGrid(double cell_size_cm)
    : GridId_(ooo::Uuid7::New()),
      CellSizeCm_(std::max(1.0, cell_size_cm)) {}

FVioSpatialInterestGrid::CellCoord FVioSpatialInterestGrid::PositionToCell(const FVector& pos) const {
    return CellCoord{
        static_cast<int64_t>(std::floor(pos.X / CellSizeCm_)),
        static_cast<int64_t>(std::floor(pos.Y / CellSizeCm_))
    };
}

void FVioSpatialInterestGrid::UpdateActor(const ooo::Uuid7& actor_id,
                                          const FVector& pos,
                                          const FVector& vel,
                                          bool always_relevant,
                                          float priority_bias) {
    if (!actor_id.IsValid()) return;

    const CellCoord new_cell = PositionToCell(pos);
    auto it = Actors_.find(actor_id);
    if (it == Actors_.end()) {
        StoredActor stored;
        stored.entry.actor_id = actor_id;
        stored.entry.position = pos;
        stored.entry.velocity = vel;
        stored.entry.always_relevant = always_relevant;
        stored.entry.priority_bias = priority_bias;
        stored.cell = new_cell;

        if (always_relevant) {
            AlwaysRelevantActors_.insert(actor_id);
        } else {
            Grid_[new_cell].insert(actor_id);
        }
        Actors_.emplace(actor_id, std::move(stored));
        return;
    }

    StoredActor& existing = it->second;
    const bool was_always = existing.entry.always_relevant;
    const CellCoord old_cell = existing.cell;

    existing.entry.position = pos;
    existing.entry.velocity = vel;
    existing.entry.always_relevant = always_relevant;
    existing.entry.priority_bias = priority_bias;
    existing.cell = new_cell;

    if (was_always && !always_relevant) {
        AlwaysRelevantActors_.erase(actor_id);
        Grid_[new_cell].insert(actor_id);
    } else if (!was_always && always_relevant) {
        auto bucket = Grid_.find(old_cell);
        if (bucket != Grid_.end()) {
            bucket->second.erase(actor_id);
            if (bucket->second.empty()) {
                Grid_.erase(bucket);
            }
        }
        AlwaysRelevantActors_.insert(actor_id);
    } else if (!always_relevant && !(old_cell == new_cell)) {
        auto bucket = Grid_.find(old_cell);
        if (bucket != Grid_.end()) {
            bucket->second.erase(actor_id);
            if (bucket->second.empty()) {
                Grid_.erase(bucket);
            }
        }
        Grid_[new_cell].insert(actor_id);
    }
}

void FVioSpatialInterestGrid::RemoveActor(const ooo::Uuid7& actor_id) {
    auto it = Actors_.find(actor_id);
    if (it == Actors_.end()) return;

    if (it->second.entry.always_relevant) {
        AlwaysRelevantActors_.erase(actor_id);
    } else {
        auto bucket = Grid_.find(it->second.cell);
        if (bucket != Grid_.end()) {
            bucket->second.erase(actor_id);
            if (bucket->second.empty()) {
                Grid_.erase(bucket);
            }
        }
    }
    Actors_.erase(it);
}

void FVioSpatialInterestGrid::ClearClientState(const ooo::Uuid7& client_id) {
    if (!client_id.IsValid()) return;
    ClientPreviousRelevant_.erase(client_id);
}

FVioInterestQueryResult FVioSpatialInterestGrid::QueryRelevantActors(const ooo::Uuid7& client_id,
                                                                     const FVector& viewer_pos,
                                                                     double relevancy_radius_cm,
                                                                     size_t max_actors) {
    FVioInterestQueryResult result{};
    result.total_actors = Actors_.size();

    const double radius = std::max(0.0, relevancy_radius_cm);
    const double radius_sq = radius * radius;

    struct Candidate {
        ooo::Uuid7 id;
        bool always_relevant = false;
        double score = 0.0;
    };

    std::vector<Candidate> candidates;
    if (max_actors > 0 && !Actors_.empty()) {
        auto evaluateCandidate = [&](const ooo::Uuid7& actor_id, bool bypass_radius) {
            auto ait = Actors_.find(actor_id);
            if (ait == Actors_.end()) return;
            const FVioInterestActorEntry& e = ait->second.entry;
            const double dist_sq = FVector::DistSquared(viewer_pos, e.position);
            if (!bypass_radius && dist_sq > radius_sq) return;

            const double dist = std::sqrt(dist_sq);
            const double prio = std::max(0.0, static_cast<double>(e.priority_bias));
            const double speed = e.velocity.Size();
            const double speed_bonus = std::min(0.5, speed / 2000.0);
            const double score = prio / (1.0 + dist / CellSizeCm_) + speed_bonus;
            candidates.push_back(Candidate{actor_id, e.always_relevant, score});
        };

        // 1. Always-relevant actors are unconditionally evaluated
        for (const ooo::Uuid7& aid : AlwaysRelevantActors_) {
            evaluateCandidate(aid, true);
        }

        // 2. Spatial hash cell lookup for overlapping cells
        if (!Grid_.empty()) {
            const int64_t min_cx = static_cast<int64_t>(std::floor((viewer_pos.X - radius) / CellSizeCm_));
            const int64_t max_cx = static_cast<int64_t>(std::floor((viewer_pos.X + radius) / CellSizeCm_));
            const int64_t min_cy = static_cast<int64_t>(std::floor((viewer_pos.Y - radius) / CellSizeCm_));
            const int64_t max_cy = static_cast<int64_t>(std::floor((viewer_pos.Y + radius) / CellSizeCm_));

            const double span_x = static_cast<double>(max_cx - min_cx) + 1.0;
            const double span_y = static_cast<double>(max_cy - min_cy) + 1.0;
            if (span_x * span_y <= static_cast<double>(Grid_.size()) * 2.0) {
                for (int64_t cy = min_cy; cy <= max_cy; ++cy) {
                    for (int64_t cx = min_cx; cx <= max_cx; ++cx) {
                        auto bucket = Grid_.find(CellCoord{cx, cy});
                        if (bucket == Grid_.end()) continue;
                        for (const ooo::Uuid7& aid : bucket->second) {
                            evaluateCandidate(aid, false);
                        }
                    }
                }
            } else {
                for (const auto& kv : Grid_) {
                    const CellCoord& c = kv.first;
                    if (c.x < min_cx || c.x > max_cx || c.y < min_cy || c.y > max_cy) continue;
                    for (const ooo::Uuid7& aid : kv.second) {
                        evaluateCandidate(aid, false);
                    }
                }
            }
        }

        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.always_relevant != b.always_relevant) return a.always_relevant;
            if (std::fabs(a.score - b.score) > 1e-12) return a.score > b.score;
            return a.id < b.id;
        });

        const size_t cap = std::min(max_actors, candidates.size());
        result.relevant_actors.reserve(cap);
        for (size_t i = 0; i < cap; ++i) {
            result.relevant_actors.push_back(candidates[i].id);
        }
    }

    // Diff against per-client previous relevant set
    if (client_id.IsValid()) {
        std::unordered_set<ooo::Uuid7>& prev_set = ClientPreviousRelevant_[client_id];
        std::unordered_set<ooo::Uuid7> curr_set;
        curr_set.reserve(result.relevant_actors.size());

        for (const ooo::Uuid7& id : result.relevant_actors) {
            curr_set.insert(id);
            if (prev_set.find(id) == prev_set.end()) {
                result.entered_actors.push_back(id);
            }
        }
        for (const ooo::Uuid7& old_id : prev_set) {
            if (curr_set.find(old_id) == curr_set.end()) {
                result.exited_actors.push_back(old_id);
            }
        }
        std::sort(result.exited_actors.begin(), result.exited_actors.end());
        prev_set = std::move(curr_set);
    } else {
        result.entered_actors = result.relevant_actors;
    }

    const double denom = static_cast<double>(std::max<size_t>(1, result.total_actors));
    const double ratio = static_cast<double>(result.relevant_actors.size()) / denom;
    result.bandwidth_savings_pct = FMath::Clamp(100.0 * (1.0 - ratio), 0.0, 100.0);
    return result;
}

// ----------------------------------------------------------------------------
// 2. FVioQuantizedTransformDelta
// ----------------------------------------------------------------------------

namespace {

constexpr double kPosQuantStepCm = 0.25;
constexpr double kPosSmallMaxCm = 8191.75; // 32767 * 0.25 cm
constexpr double kPosUnchangedThresholdCm = 0.125;
constexpr double kRotUnchangedThresholdRad = 1e-4;
constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr int32_t kQuatCompMax = 511; // 10-bit signed [-511, +511]
constexpr double kVelUnchangedThresholdCmS = 0.5;
constexpr int32_t kVelQuantMax = 2047; // 12-bit signed [-2047, +2047] cm/s

inline void WriteSignedBits(FNetBitWriter& out, int32_t value, uint32_t num_bits) {
    const uint32_t mask = (num_bits >= 32u) ? 0xFFFFFFFFu : ((1u << num_bits) - 1u);
    out.WriteBits(static_cast<uint32_t>(value) & mask, num_bits);
}

inline int32_t ReadSignedBits(FNetBitReader& in, uint32_t num_bits) {
    const uint32_t raw = in.ReadBits(num_bits);
    if (num_bits == 0u || num_bits >= 32u) {
        return static_cast<int32_t>(raw);
    }
    const uint32_t sign_bit = 1u << (num_bits - 1u);
    if ((raw & sign_bit) != 0u) {
        const uint32_t extend = ~((1u << num_bits) - 1u);
        return static_cast<int32_t>(raw | extend);
    }
    return static_cast<int32_t>(raw);
}

// Per-axis tiered signed packing for position quantized ints in [-32767, +32767]:
//   tier 0 (00): 0 bits (value == 0)
//   tier 1 (01): 7-bit signed  ([-63, +63]      -> +-15.75 cm)
//   tier 2 (10): 11-bit signed ([-1023, +1023]  -> +-255.75 cm)
//   tier 3 (11): 16-bit signed ([-32767, +32767]-> +-8191.75 cm)
inline void WriteTieredPosAxis(FNetBitWriter& out, int32_t q) {
    if (q == 0) {
        out.WriteBits(0u, 2);
    } else if (q >= -63 && q <= 63) {
        out.WriteBits(1u, 2);
        WriteSignedBits(out, q, 7);
    } else if (q >= -1023 && q <= 1023) {
        out.WriteBits(2u, 2);
        WriteSignedBits(out, q, 11);
    } else {
        out.WriteBits(3u, 2);
        WriteSignedBits(out, FMath::Clamp(q, -32767, 32767), 16);
    }
}

inline int32_t ReadTieredPosAxis(FNetBitReader& in) {
    const uint32_t tier = in.ReadBits(2);
    switch (tier) {
        case 0u: return 0;
        case 1u: return ReadSignedBits(in, 7);
        case 2u: return ReadSignedBits(in, 11);
        default: return ReadSignedBits(in, 16);
    }
}

// Per-axis tiered signed packing for velocity quantized ints in [-2047, +2047] cm/s:
//   tier 0 (00): 0 bits (value == 0)
//   tier 1 (01): 7-bit signed  ([-63, +63]     cm/s)
//   tier 2 (10): 10-bit signed ([-511, +511]   cm/s)
//   tier 3 (11): 12-bit signed ([-2047, +2047] cm/s)
inline void WriteTieredVelAxis(FNetBitWriter& out, int32_t q) {
    if (q == 0) {
        out.WriteBits(0u, 2);
    } else if (q >= -63 && q <= 63) {
        out.WriteBits(1u, 2);
        WriteSignedBits(out, q, 7);
    } else if (q >= -511 && q <= 511) {
        out.WriteBits(2u, 2);
        WriteSignedBits(out, q, 10);
    } else {
        out.WriteBits(3u, 2);
        WriteSignedBits(out, FMath::Clamp(q, -kVelQuantMax, kVelQuantMax), 12);
    }
}

inline int32_t ReadTieredVelAxis(FNetBitReader& in) {
    const uint32_t tier = in.ReadBits(2);
    switch (tier) {
        case 0u: return 0;
        case 1u: return ReadSignedBits(in, 7);
        case 2u: return ReadSignedBits(in, 10);
        default: return ReadSignedBits(in, 12);
    }
}

} // namespace

FVioQuantizedDeltaStats FVioQuantizedTransformDelta::Encode(const FTransform& base_xf,
                                                            const FTransform& cur_xf,
                                                            const FVector& velocity_cm_s,
                                                            FNetBitWriter& out) {
    const size_t start_bits = out.GetNumBits();

    // 1. Position delta
    const FVector delta_pos = cur_xf.GetLocation() - base_xf.GetLocation();
    const bool has_pos_delta =
        std::fabs(delta_pos.X) >= kPosUnchangedThresholdCm ||
        std::fabs(delta_pos.Y) >= kPosUnchangedThresholdCm ||
        std::fabs(delta_pos.Z) >= kPosUnchangedThresholdCm;
    out.WriteBit(has_pos_delta);
    if (has_pos_delta) {
        const bool is_small_delta =
            std::isfinite(delta_pos.X) && std::isfinite(delta_pos.Y) && std::isfinite(delta_pos.Z) &&
            std::fabs(delta_pos.X) <= kPosSmallMaxCm &&
            std::fabs(delta_pos.Y) <= kPosSmallMaxCm &&
            std::fabs(delta_pos.Z) <= kPosSmallMaxCm;
        out.WriteBit(is_small_delta);
        if (is_small_delta) {
            const int32_t qx = FMath::Clamp(static_cast<int32_t>(std::llround(delta_pos.X / kPosQuantStepCm)), -32767, 32767);
            const int32_t qy = FMath::Clamp(static_cast<int32_t>(std::llround(delta_pos.Y / kPosQuantStepCm)), -32767, 32767);
            const int32_t qz = FMath::Clamp(static_cast<int32_t>(std::llround(delta_pos.Z / kPosQuantStepCm)), -32767, 32767);
            WriteTieredPosAxis(out, qx);
            WriteTieredPosAxis(out, qy);
            WriteTieredPosAxis(out, qz);
        } else {
            out.WriteFloat(static_cast<float>(delta_pos.X));
            out.WriteFloat(static_cast<float>(delta_pos.Y));
            out.WriteFloat(static_cast<float>(delta_pos.Z));
        }
    }

    // 2. Rotation delta (smallest-three quaternion: 2-bit largest_idx + 3x10-bit = 32 bits)
    const FQuat base_q = base_xf.GetRotation().GetNormalized();
    const FQuat cur_q = cur_xf.GetRotation().GetNormalized();
    const double abs_dot = FMath::Clamp(
        std::fabs(base_q.X * cur_q.X + base_q.Y * cur_q.Y + base_q.Z * cur_q.Z + base_q.W * cur_q.W),
        0.0, 1.0);
    const double angle_rad = 2.0 * std::acos(abs_dot);
    const bool has_rot_delta = angle_rad >= kRotUnchangedThresholdRad;
    out.WriteBit(has_rot_delta);
    if (has_rot_delta) {
        const FQuat dq = (base_q.Inverse() * cur_q).GetNormalized();
        double comps[4] = {dq.X, dq.Y, dq.Z, dq.W};
        uint32_t largest_idx = 0u;
        double largest_abs = std::fabs(comps[0]);
        for (uint32_t i = 1u; i < 4u; ++i) {
            const double a = std::fabs(comps[i]);
            if (a > largest_abs) {
                largest_abs = a;
                largest_idx = i;
            }
        }
        if (comps[largest_idx] < 0.0) {
            for (double& c : comps) c = -c;
        }
        out.WriteBits(largest_idx, 2);
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i == largest_idx) continue;
            const double norm_c = FMath::Clamp(comps[i] / kInvSqrt2, -1.0, 1.0);
            const int32_t qv = FMath::Clamp(
                static_cast<int32_t>(std::llround(norm_c * static_cast<double>(kQuatCompMax))),
                -kQuatCompMax, kQuatCompMax);
            WriteSignedBits(out, qv, 10);
        }
    }

    // 3. Velocity (quantized at 1.0 cm/s step, +-2047 cm/s)
    const bool has_vel =
        std::fabs(velocity_cm_s.X) >= kVelUnchangedThresholdCmS ||
        std::fabs(velocity_cm_s.Y) >= kVelUnchangedThresholdCmS ||
        std::fabs(velocity_cm_s.Z) >= kVelUnchangedThresholdCmS;
    out.WriteBit(has_vel);
    if (has_vel) {
        const int32_t vx = FMath::Clamp(static_cast<int32_t>(std::llround(velocity_cm_s.X)), -kVelQuantMax, kVelQuantMax);
        const int32_t vy = FMath::Clamp(static_cast<int32_t>(std::llround(velocity_cm_s.Y)), -kVelQuantMax, kVelQuantMax);
        const int32_t vz = FMath::Clamp(static_cast<int32_t>(std::llround(velocity_cm_s.Z)), -kVelQuantMax, kVelQuantMax);
        WriteTieredVelAxis(out, vx);
        WriteTieredVelAxis(out, vy);
        WriteTieredVelAxis(out, vz);
    }

    FVioQuantizedDeltaStats stats{};
    stats.encoded_bits = out.GetNumBits() - start_bits;
    stats.raw_bits = 320;
    stats.compression_ratio = (stats.encoded_bits > 0)
        ? (static_cast<double>(stats.raw_bits) / static_cast<double>(stats.encoded_bits))
        : 1.0;
    return stats;
}

bool FVioQuantizedTransformDelta::Decode(const FTransform& base_xf,
                                         FNetBitReader& in,
                                         FTransform& out_xf,
                                         FVector& out_velocity_cm_s) {
    out_xf = base_xf;
    out_velocity_cm_s = FVector::ZeroVector;

    // 1. Position delta
    const bool has_pos_delta = in.ReadBit();
    if (in.HasError()) return false;
    if (has_pos_delta) {
        const bool is_small_delta = in.ReadBit();
        if (in.HasError()) return false;
        FVector delta_pos = FVector::ZeroVector;
        if (is_small_delta) {
            const int32_t qx = ReadTieredPosAxis(in);
            const int32_t qy = ReadTieredPosAxis(in);
            const int32_t qz = ReadTieredPosAxis(in);
            if (in.HasError()) return false;
            delta_pos = FVector(
                static_cast<double>(qx) * kPosQuantStepCm,
                static_cast<double>(qy) * kPosQuantStepCm,
                static_cast<double>(qz) * kPosQuantStepCm);
        } else {
            const float dx = in.ReadFloat();
            const float dy = in.ReadFloat();
            const float dz = in.ReadFloat();
            if (in.HasError()) return false;
            delta_pos = FVector(static_cast<double>(dx), static_cast<double>(dy), static_cast<double>(dz));
        }
        out_xf.SetLocation(base_xf.GetLocation() + delta_pos);
    }

    // 2. Rotation delta
    const bool has_rot_delta = in.ReadBit();
    if (in.HasError()) return false;
    if (has_rot_delta) {
        const uint32_t largest_idx = in.ReadBits(2);
        if (in.HasError() || largest_idx >= 4u) return false;
        double comps[4] = {0.0, 0.0, 0.0, 0.0};
        double sum_sq = 0.0;
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i == largest_idx) continue;
            const int32_t qv = FMath::Clamp(ReadSignedBits(in, 10), -kQuatCompMax, kQuatCompMax);
            if (in.HasError()) return false;
            const double c = (static_cast<double>(qv) / static_cast<double>(kQuatCompMax)) * kInvSqrt2;
            comps[i] = c;
            sum_sq += c * c;
        }
        comps[largest_idx] = std::sqrt(std::max(0.0, 1.0 - sum_sq));
        const FQuat dq = FQuat(comps[0], comps[1], comps[2], comps[3]).GetNormalized();
        const FQuat base_q = base_xf.GetRotation().GetNormalized();
        out_xf.SetRotation((base_q * dq).GetNormalized());
    } else {
        out_xf.SetRotation(base_xf.GetRotation().GetNormalized());
    }

    // 3. Velocity
    const bool has_vel = in.ReadBit();
    if (in.HasError()) return false;
    if (has_vel) {
        const int32_t vx = ReadTieredVelAxis(in);
        const int32_t vy = ReadTieredVelAxis(in);
        const int32_t vz = ReadTieredVelAxis(in);
        if (in.HasError()) return false;
        out_velocity_cm_s = FVector(
            static_cast<double>(vx),
            static_cast<double>(vy),
            static_cast<double>(vz));
    }

    return !in.HasError();
}

// ----------------------------------------------------------------------------
// 3. FVioLagCompensatedHitscan
// ----------------------------------------------------------------------------

namespace {

bool IntersectRaySphere(const FVector& origin,
                        const FVector& dir,
                        const FVector& center,
                        double radius,
                        double max_t,
                        double& out_t,
                        FVector& out_point,
                        FVector& out_normal) {
    if (radius <= 0.0) return false;
    const FVector oc = origin - center;
    const double b = FVector::DotProduct(oc, dir);
    const double c = oc.SizeSquared() - radius * radius;
    const double disc = b * b - c;
    if (disc < 0.0) return false;

    const double sqrt_disc = std::sqrt(disc);
    const double t0 = -b - sqrt_disc;
    const double t1 = -b + sqrt_disc;
    if (t1 < 0.0) return false;

    const double t = (t0 >= 0.0) ? t0 : 0.0;
    if (t > max_t) return false;

    out_t = t;
    out_point = origin + dir * t;
    out_normal = (out_point - center).GetSafeNormal(SMALL_NUMBER, -dir);
    return true;
}

bool IntersectRayFiniteCapsule(const FVector& origin,
                               const FVector& dir,
                               const FVector& seg_a,
                               const FVector& seg_b,
                               double radius,
                               double max_t,
                               double& out_t,
                               FVector& out_point,
                               FVector& out_normal) {
    if (radius <= 0.0) return false;

    bool found = false;
    double best_t = max_t;
    FVector best_pt = FVector::ZeroVector;
    FVector best_n = FVector::UpVector;

    auto consider = [&](double t, const FVector& pt, const FVector& n) {
        if (!found || t < best_t) {
            found = true;
            best_t = t;
            best_pt = pt;
            best_n = n;
        }
    };

    const FVector ab = seg_b - seg_a;
    const double seg_len = ab.Size();

    // 1. Finite open cylinder body between seg_a and seg_b
    if (seg_len > SMALL_NUMBER) {
        const FVector u = ab / seg_len;
        const FVector oa = origin - seg_a;
        const double d_dot_u = FVector::DotProduct(dir, u);
        const double oa_dot_u = FVector::DotProduct(oa, u);
        const FVector d_perp = dir - u * d_dot_u;
        const FVector oa_perp = oa - u * oa_dot_u;

        const double a = d_perp.SizeSquared();
        const double b = FVector::DotProduct(oa_perp, d_perp);
        const double c = oa_perp.SizeSquared() - radius * radius;

        if (a <= 1e-12) {
            if (c <= 0.0 && oa_dot_u >= 0.0 && oa_dot_u <= seg_len) {
                const FVector q = seg_a + u * oa_dot_u;
                consider(0.0, origin, (origin - q).GetSafeNormal(SMALL_NUMBER, -dir));
            }
        } else {
            const double disc = b * b - a * c;
            if (disc >= 0.0) {
                const double sqrt_disc = std::sqrt(disc);
                const double t0 = (-b - sqrt_disc) / a;
                const double t1 = (-b + sqrt_disc) / a;
                if (t1 >= 0.0) {
                    if (t0 < 0.0) {
                        if (oa_dot_u >= 0.0 && oa_dot_u <= seg_len) {
                            const FVector q = seg_a + u * oa_dot_u;
                            consider(0.0, origin, (origin - q).GetSafeNormal(SMALL_NUMBER, -dir));
                        }
                    } else if (t0 <= best_t) {
                        const double s = oa_dot_u + t0 * d_dot_u;
                        if (s >= 0.0 && s <= seg_len) {
                            const FVector pt = origin + dir * t0;
                            const FVector q = seg_a + u * s;
                            consider(t0, pt, (pt - q).GetSafeNormal(SMALL_NUMBER, -dir));
                        }
                    }
                }
            }
        }
    }

    // 2. End-cap spheres at seg_a and seg_b
    double cap_t = 0.0;
    FVector cap_pt = FVector::ZeroVector;
    FVector cap_n = FVector::UpVector;
    if (IntersectRaySphere(origin, dir, seg_a, radius, best_t, cap_t, cap_pt, cap_n)) {
        consider(cap_t, cap_pt, cap_n);
    }
    if (seg_len > SMALL_NUMBER &&
        IntersectRaySphere(origin, dir, seg_b, radius, best_t, cap_t, cap_pt, cap_n)) {
        consider(cap_t, cap_pt, cap_n);
    }

    if (!found) return false;
    out_t = best_t;
    out_point = best_pt;
    out_normal = best_n;
    return true;
}

} // namespace

FVioLagCompensatedHitscan::FVioLagCompensatedHitscan(double max_history_s)
    : SystemId_(ooo::Uuid7::New()),
      MaxHistoryS_(std::max(0.01, max_history_s)) {}

void FVioLagCompensatedHitscan::RecordSnapshot(const ooo::Uuid7& actor_id,
                                               const FVioHitboxSnapshot& snap) {
    if (!actor_id.IsValid()) return;

    auto& hist = History_[actor_id];
    if (hist.empty() || snap.timestamp_s > hist.back().timestamp_s + 1e-9) {
        hist.push_back(snap);
    } else if (std::fabs(snap.timestamp_s - hist.back().timestamp_s) <= 1e-9) {
        hist.back() = snap;
    } else {
        auto pos = std::lower_bound(hist.begin(), hist.end(), snap.timestamp_s,
                                    [](const FVioHitboxSnapshot& s, double t) {
                                        return s.timestamp_s < t;
                                    });
        if (pos != hist.end() && std::fabs(pos->timestamp_s - snap.timestamp_s) <= 1e-9) {
            *pos = snap;
        } else {
            hist.insert(pos, snap);
        }
    }

    // Retain snapshots covering [latest - MaxHistoryS_, latest] plus one left-bracketing entry
    const double cutoff = hist.back().timestamp_s - MaxHistoryS_;
    while (hist.size() > 2u && hist[1].timestamp_s < cutoff) {
        hist.pop_front();
    }
    constexpr size_t kMaxSnapshotsPerActor = 1024u;
    while (hist.size() > kMaxSnapshotsPerActor) {
        hist.pop_front();
    }
}

void FVioLagCompensatedHitscan::RemoveActor(const ooo::Uuid7& actor_id) {
    History_.erase(actor_id);
}

bool FVioLagCompensatedHitscan::SampleRewoundHitbox(const ooo::Uuid7& actor_id,
                                                    double target_time_s,
                                                    FVioHitboxSnapshot& out_snap) const {
    auto it = History_.find(actor_id);
    if (it == History_.end() || it->second.empty()) return false;

    const auto& hist = it->second;
    if (hist.size() == 1u || target_time_s <= hist.front().timestamp_s) {
        out_snap = hist.front();
        return true;
    }
    if (target_time_s >= hist.back().timestamp_s) {
        out_snap = hist.back();
        return true;
    }

    auto upper = std::lower_bound(hist.begin(), hist.end(), target_time_s,
                                  [](const FVioHitboxSnapshot& s, double t) {
                                      return s.timestamp_s < t;
                                  });
    if (upper == hist.begin()) {
        out_snap = *upper;
        return true;
    }
    if (upper == hist.end()) {
        out_snap = hist.back();
        return true;
    }

    const FVioHitboxSnapshot& b = *upper;
    const FVioHitboxSnapshot& a = *(upper - 1);
    const double span = b.timestamp_s - a.timestamp_s;
    const double alpha = (span > 1e-12) ? FMath::Clamp((target_time_s - a.timestamp_s) / span, 0.0, 1.0) : 0.0;

    out_snap.timestamp_s = target_time_s;
    out_snap.capsule_base = FMath::Lerp(a.capsule_base, b.capsule_base, alpha);
    out_snap.capsule_top = FMath::Lerp(a.capsule_top, b.capsule_top, alpha);
    out_snap.radius_cm = FMath::Lerp(a.radius_cm, b.radius_cm, alpha);
    out_snap.head_center = FMath::Lerp(a.head_center, b.head_center, alpha);
    out_snap.head_radius_cm = FMath::Lerp(a.head_radius_cm, b.head_radius_cm, alpha);
    return true;
}

FVioLagCompHitResult FVioLagCompensatedHitscan::EvaluateRewoundHitscan(const ooo::Uuid7& attacker_id,
                                                                       const FVector& ray_origin,
                                                                       const FVector& ray_dir,
                                                                       double max_range_cm,
                                                                       double server_time_s,
                                                                       double client_rtt_s,
                                                                       double interp_delay_s) const {
    FVioLagCompHitResult best{};
    const double clamped_rewind = FMath::Clamp(
        std::max(0.0, client_rtt_s) + std::max(0.0, interp_delay_s),
        0.0,
        MaxHistoryS_);
    const double rewind_time = server_time_s - clamped_rewind;
    best.rewind_time_s = rewind_time;

    const FVector dir = ray_dir.GetSafeNormal();
    if (dir.IsNearlyZero() || max_range_cm <= 0.0) {
        return best;
    }

    double best_t = max_range_cm;
    for (const auto& kv : History_) {
        const ooo::Uuid7& actor_id = kv.first;
        if (actor_id == attacker_id) continue;

        FVioHitboxSnapshot snap{};
        if (!SampleRewoundHitbox(actor_id, rewind_time, snap)) continue;

        bool actor_hit = false;
        bool actor_headshot = false;
        double hit_t = 0.0;
        FVector hit_pt = FVector::ZeroVector;
        FVector hit_n = FVector::UpVector;

        // Test head sphere FIRST so headshots inside the body capsule radius register accurately
        if (snap.head_radius_cm > 0.0 &&
            IntersectRaySphere(ray_origin, dir, snap.head_center, snap.head_radius_cm,
                               max_range_cm, hit_t, hit_pt, hit_n)) {
            actor_hit = true;
            actor_headshot = true;
        } else if (snap.radius_cm > 0.0 &&
                   IntersectRayFiniteCapsule(ray_origin, dir, snap.capsule_base, snap.capsule_top,
                                             snap.radius_cm, max_range_cm, hit_t, hit_pt, hit_n)) {
            actor_hit = true;
            actor_headshot = false;
        }

        if (!actor_hit) continue;

        const bool is_closer = !best.hit ||
            (hit_t < best_t - 1e-9) ||
            (std::fabs(hit_t - best_t) <= 1e-9 && actor_id < best.target_id);
        if (is_closer) {
            best.hit = true;
            best.headshot = actor_headshot;
            best.target_id = actor_id;
            best.rewind_time_s = rewind_time;
            best.hit_distance_cm = hit_t;
            best.impact_point = hit_pt;
            best.impact_normal = hit_n;
            best_t = hit_t;
        }
    }

    return best;
}

// ============================================================================
// Wave 8 Track 7: Deterministic-by-Default Rollback Netcode & Lockstep Replay
// ============================================================================

bool FVioPlayerFrameInput::operator==(const FVioPlayerFrameInput& o) const {
    return frame == o.frame &&
           player_id == o.player_id &&
           std::fabs(move_axis.X - o.move_axis.X) <= 1e-6 &&
           std::fabs(move_axis.Y - o.move_axis.Y) <= 1e-6 &&
           std::fabs(move_axis.Z - o.move_axis.Z) <= 1e-6 &&
           jump == o.jump &&
           action_primary == o.action_primary &&
           input_flags == o.input_flags;
}

uint64_t FVioDeterministicRollbackManager::DeriveFrameRng(uint64_t seed, uint32_t frame) {
    uint64_t z = seed ^ (static_cast<uint64_t>(frame) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void FVioDeterministicRollbackManager::Initialize(UWorld* world,
                                                  uint64_t seed,
                                                  float fixed_dt,
                                                  uint32_t max_rollback_frames) {
    if (!SessionId.IsValid()) {
        SessionId = ooo::Uuid7::New();
    }
    world_ = world;
    rng_seed_ = seed;
    fixed_dt_ = (fixed_dt > 1e-6f && std::isfinite(fixed_dt)) ? fixed_dt : (1.0f / 60.0f);
    max_rollback_frames_ = std::max(1u, max_rollback_frames);
    current_frame_ = 0;

    stats_ = FVioRollbackStats{};
    registered_players_.clear();
    player_kinematics_.clear();
    ring_buffer_.assign(static_cast<size_t>(max_rollback_frames_), CheckpointSlot{});
    confirmed_by_player_.clear();
    simulated_inputs_.clear();
    frame_hashes_.clear();

    initial_checkpoint_ = ooo::FVioWorldCheckpointManager::CaptureSnapshot(world_, nullptr, rng_seed_);
}

AActor* FVioDeterministicRollbackManager::FindActorById(const ooo::Uuid7& actor_id) const {
    if (!world_ || !actor_id.IsValid()) return nullptr;
    for (AActor* act : world_->Actors) {
        if (act && !act->IsActorBeingDestroyed() && act->ObjectId == actor_id) {
            return act;
        }
    }
    return nullptr;
}

void FVioDeterministicRollbackManager::RegisterPlayer(const ooo::Uuid7& player_id, AActor* actor) {
    if (!player_id.IsValid()) return;

    registered_players_.insert(player_id);

    AActor* resolved = actor;
    if (resolved) {
        if (resolved->ObjectId != player_id) {
            resolved->ObjectId = player_id;
        }
        if (!resolved->GetRootComponent()) {
            auto* rc = resolved->CreateDefaultSubobject<USceneComponent>(FName(TEXT("Root")));
            resolved->SetRootComponent(rc);
        }
    } else {
        resolved = FindActorById(player_id);
    }

    PlayerKinematicState ks{};
    if (resolved) {
        const FVector loc = resolved->GetActorLocation();
        if (auto* ch = Cast<ACharacter>(resolved); ch && ch->GetCharacterMovement()) {
            ks.velocity = ch->GetCharacterMovement()->Velocity;
            ks.grounded = ch->GetCharacterMovement()->IsMovingOnGround();
        } else {
            ks.velocity = FVector::ZeroVector;
            ks.grounded = (loc.Z <= kinematic_cfg_.ground_plane_z_cm + 1e-4);
        }
    }
    player_kinematics_[player_id] = ks;

    if (current_frame_ == 0u && world_) {
        initial_checkpoint_ = ooo::FVioWorldCheckpointManager::CaptureSnapshot(world_, nullptr, rng_seed_);
    }
}

void FVioDeterministicRollbackManager::SetCustomStepCallback(StepCallback cb) {
    custom_step_callback_ = std::move(cb);
}

void FVioDeterministicRollbackManager::CaptureFrameCheckpoint(uint32_t frame) {
    if (ring_buffer_.empty()) return;
    CheckpointSlot& slot = ring_buffer_[static_cast<size_t>(frame % max_rollback_frames_)];
    slot.frame = frame;
    slot.valid = true;
    slot.world_checkpoint = ooo::FVioWorldCheckpointManager::CaptureSnapshot(
        world_, nullptr, DeriveFrameRng(rng_seed_, frame));
    slot.kinematic_states = player_kinematics_;
}

std::vector<FVioPlayerFrameInput> FVioDeterministicRollbackManager::ResolveInputsForFrame(uint32_t frame) const {
    std::vector<FVioPlayerFrameInput> out;
    out.reserve(registered_players_.size());

    // registered_players_ is a std::set<Uuid7>, already sorted in deterministic UUIDv7 byte order
    for (const ooo::Uuid7& pid : registered_players_) {
        FVioPlayerFrameInput resolved{};
        resolved.frame = frame;
        resolved.player_id = pid;

        auto pit = confirmed_by_player_.find(pid);
        if (pit != confirmed_by_player_.end() && !pit->second.empty()) {
            const auto& frame_map = pit->second;
            auto exact = frame_map.find(frame);
            if (exact != frame_map.end()) {
                resolved = exact->second;
                resolved.frame = frame;
            } else {
                // Predict by repeating the player's latest confirmed input prior to this frame
                auto ub = frame_map.upper_bound(frame);
                if (ub != frame_map.begin()) {
                    --ub;
                    resolved = ub->second;
                    resolved.frame = frame;
                }
            }
        }
        out.push_back(resolved);
    }

    return out;
}

void FVioDeterministicRollbackManager::DefaultKinematicStep(const std::vector<FVioPlayerFrameInput>& inputs) {
    if (!world_) return;

    // Inputs are already sorted by player_id (UUIDv7 order); sort defensively in case called directly
    std::vector<FVioPlayerFrameInput> sorted_inputs = inputs;
    std::sort(sorted_inputs.begin(), sorted_inputs.end(),
              [](const FVioPlayerFrameInput& a, const FVioPlayerFrameInput& b) {
                  return a.player_id < b.player_id;
              });

    for (const FVioPlayerFrameInput& inp : sorted_inputs) {
        if (!inp.player_id.IsValid()) continue;
        AActor* act = FindActorById(inp.player_id);
        if (!act) continue;

        FVector pos = act->GetActorLocation();
        auto& ks = player_kinematics_[inp.player_id];
        FVector vel = ks.velocity;
        bool grounded = ks.grounded;

        if (auto* ch = Cast<ACharacter>(act); ch && ch->GetCharacterMovement()) {
            vel = ch->GetCharacterMovement()->Velocity;
            grounded = (pos.Z <= kinematic_cfg_.ground_plane_z_cm + 1e-4 && vel.Z <= 0.0);
        }

        FVioMoveCommand cmd{};
        cmd.seq = inp.frame;
        cmd.dt = fixed_dt_;
        cmd.move_input = inp.move_axis;
        cmd.jump = inp.jump;

        FVioKinematicIntegrator::SimulateMove(pos, vel, grounded, cmd, kinematic_cfg_);

        act->SetActorLocation(pos);
        if (auto* ch = Cast<ACharacter>(act); ch && ch->GetCharacterMovement()) {
            ch->GetCharacterMovement()->Velocity = vel;
            ch->GetCharacterMovement()->SetMovementMode(grounded ? MOVE_Walking : MOVE_Falling);
        }
        ks.velocity = vel;
        ks.grounded = grounded;
    }

    world_->TimeSeconds += static_cast<double>(fixed_dt_);
}

void FVioDeterministicRollbackManager::ExecuteStep(uint32_t frame,
                                                   const std::vector<FVioPlayerFrameInput>& inputs) {
    if (!world_) return;
    const uint64_t frame_rng = DeriveFrameRng(rng_seed_, frame);
    if (custom_step_callback_) {
        custom_step_callback_(world_, frame, fixed_dt_, frame_rng, inputs);
    } else {
        DefaultKinematicStep(inputs);
    }
}

bool FVioDeterministicRollbackManager::StepLocalFrame(const std::vector<FVioPlayerFrameInput>& local_inputs) {
    if (!world_) return false;

    if (current_frame_ == 0u) {
        initial_checkpoint_ = ooo::FVioWorldCheckpointManager::CaptureSnapshot(world_, nullptr, rng_seed_);
    }

    // Record local confirmed inputs for current_frame_
    for (const FVioPlayerFrameInput& raw_inp : local_inputs) {
        if (!raw_inp.player_id.IsValid()) continue;
        if (registered_players_.find(raw_inp.player_id) == registered_players_.end()) {
            RegisterPlayer(raw_inp.player_id, nullptr);
        }
        FVioPlayerFrameInput norm = raw_inp;
        norm.frame = current_frame_;
        confirmed_by_player_[norm.player_id][current_frame_] = norm;
    }

    // Capture pre-step checkpoint for current_frame_ into ring buffer
    CaptureFrameCheckpoint(current_frame_);

    // Resolve all registered players' inputs (confirmed or predicted) in UUIDv7 order
    std::vector<FVioPlayerFrameInput> resolved_inputs = ResolveInputsForFrame(current_frame_);
    if (simulated_inputs_.size() <= static_cast<size_t>(current_frame_)) {
        simulated_inputs_.resize(static_cast<size_t>(current_frame_) + 1u);
    }
    simulated_inputs_[static_cast<size_t>(current_frame_)] = resolved_inputs;

    // Step deterministically
    ExecuteStep(current_frame_, resolved_inputs);

    // Record post-step deterministic BLAKE3 state hash
    const std::string state_hash = ooo::ComputeWorldStateHashHex(world_, nullptr);
    if (frame_hashes_.size() <= static_cast<size_t>(current_frame_)) {
        frame_hashes_.resize(static_cast<size_t>(current_frame_) + 1u);
    }
    frame_hashes_[static_cast<size_t>(current_frame_)] = state_hash;

    ++current_frame_;
    ++stats_.total_frames_simulated;
    stats_.final_state_hash = state_hash;
    return true;
}

bool FVioDeterministicRollbackManager::SubmitRemoteInputAndRollbackIfNeeded(
    const FVioPlayerFrameInput& remote_input) {
    if (!world_ || !remote_input.player_id.IsValid()) return false;

    if (registered_players_.find(remote_input.player_id) == registered_players_.end()) {
        RegisterPlayer(remote_input.player_id, nullptr);
    }

    // Record remote input as confirmed for (frame, player_id)
    confirmed_by_player_[remote_input.player_id][remote_input.frame] = remote_input;

    // Future or not-yet-simulated frame: no rollback required
    if (remote_input.frame >= current_frame_) {
        return true;
    }

    // Check if the confirmed input matches what was actually simulated on remote_input.frame
    const size_t target_idx = static_cast<size_t>(remote_input.frame);
    bool matched_prediction = false;
    if (target_idx < simulated_inputs_.size()) {
        for (const FVioPlayerFrameInput& sim_inp : simulated_inputs_[target_idx]) {
            if (sim_inp.player_id == remote_input.player_id) {
                matched_prediction = (sim_inp == remote_input);
                break;
            }
        }
    }
    if (matched_prediction) {
        return true;
    }

    // Misprediction detected: locate exact checkpoint at remote_input.frame in ring buffer
    const uint32_t target_frame = remote_input.frame;
    const size_t slot_idx = static_cast<size_t>(target_frame % max_rollback_frames_);
    if (slot_idx >= ring_buffer_.size() ||
        !ring_buffer_[slot_idx].valid ||
        ring_buffer_[slot_idx].frame != target_frame) {
        ++stats_.desync_count;
        return false;
    }

    if (!ooo::FVioWorldCheckpointManager::RestoreSnapshot(
            ring_buffer_[slot_idx].world_checkpoint, world_, nullptr)) {
        ++stats_.desync_count;
        return false;
    }
    player_kinematics_ = ring_buffer_[slot_idx].kinematic_states;
    for (const ooo::Uuid7& pid : registered_players_) {
        auto kit = player_kinematics_.find(pid);
        if (kit != player_kinematics_.end()) {
            if (AActor* act = FindActorById(pid)) {
                if (auto* ch = Cast<ACharacter>(act); ch && ch->GetCharacterMovement()) {
                    ch->GetCharacterMovement()->Velocity = kit->second.velocity;
                    ch->GetCharacterMovement()->SetMovementMode(
                        kit->second.grounded ? MOVE_Walking : MOVE_Falling);
                }
            }
        } else {
            player_kinematics_[pid] = PlayerKinematicState{};
        }
    }

    // Deterministically re-simulate every frame f in [target_frame, current_frame_ - 1]
    const uint32_t rollback_depth = current_frame_ - target_frame;
    for (uint32_t f = target_frame; f < current_frame_; ++f) {
        if (f > target_frame) {
            CaptureFrameCheckpoint(f);
        }
        std::vector<FVioPlayerFrameInput> frame_inputs = ResolveInputsForFrame(f);
        simulated_inputs_[static_cast<size_t>(f)] = frame_inputs;
        ExecuteStep(f, frame_inputs);
        frame_hashes_[static_cast<size_t>(f)] = ooo::ComputeWorldStateHashHex(world_, nullptr);
    }

    ++stats_.rollback_count;
    stats_.max_rollback_depth = std::max(stats_.max_rollback_depth, rollback_depth);
    stats_.total_resimulated_frames += rollback_depth;
    if (current_frame_ > 0u && static_cast<size_t>(current_frame_ - 1u) < frame_hashes_.size()) {
        stats_.final_state_hash = frame_hashes_[static_cast<size_t>(current_frame_ - 1u)];
    }
    return true;
}

uint32_t FVioDeterministicRollbackManager::CurrentFrame() const {
    return current_frame_;
}

const FVioRollbackStats& FVioDeterministicRollbackManager::GetStats() const {
    return stats_;
}

std::string FVioDeterministicRollbackManager::GetFrameHash(uint32_t frame) const {
    const size_t idx = static_cast<size_t>(frame);
    return (idx < frame_hashes_.size()) ? frame_hashes_[idx] : std::string{};
}

ooo::FVioDeterministicReplayRecord FVioDeterministicRollbackManager::ExportReplay(
    const std::string& failure_reason) const {
    ooo::FVioDeterministicReplayRecord rec;
    rec.replay_id = ooo::Uuid7::New();
    rec.rng_seed = rng_seed_;
    rec.fixed_dt = fixed_dt_;
    rec.initial_checkpoint = initial_checkpoint_;
    rec.frame_state_hashes = frame_hashes_;
    rec.failure_reason = failure_reason;

    for (uint32_t f = 0; f < current_frame_ && static_cast<size_t>(f) < simulated_inputs_.size(); ++f) {
        const auto& frame_list = simulated_inputs_[static_cast<size_t>(f)];
        for (const FVioPlayerFrameInput& inp : frame_list) {
            ooo::FVioReplayFrameInput r;
            r.frame = inp.frame;
            r.player_id = inp.player_id;
            r.move_axis = inp.move_axis;
            r.jump = inp.jump;
            r.action_primary = inp.action_primary;
            r.input_flags = inp.input_flags;
            rec.inputs.push_back(r);
        }
    }
    return rec;
}

bool FVioDeterministicRollbackManager::VerifyDeterminismAgainstReplay(
    const ooo::FVioDeterministicReplayRecord& expected,
    uint32_t* out_first_diverge_frame) const {
    const size_t min_len = std::min(frame_hashes_.size(), expected.frame_state_hashes.size());
    for (size_t i = 0; i < min_len; ++i) {
        if (frame_hashes_[i] != expected.frame_state_hashes[i]) {
            if (out_first_diverge_frame) *out_first_diverge_frame = static_cast<uint32_t>(i);
            return false;
        }
    }
    if (frame_hashes_.size() != expected.frame_state_hashes.size()) {
        if (out_first_diverge_frame) *out_first_diverge_frame = static_cast<uint32_t>(min_len);
        return false;
    }
    return true;
}
