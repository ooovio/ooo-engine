// Enforce strict IEEE-754 floating-point evaluation without FMA contraction across
// Apple Silicon ARM64, Linux x64 Clang, and Windows x64 MSVC for bit-exact rollback hashes.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include "ooo/vio_rollback_stress.h"

#include "ooo/telemetry.h"
#include "ooo/vio_net.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Actor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ooo {

namespace {

inline std::string DetectHostArch() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#else
    return "unknown";
#endif
}

inline std::string DetectHostOs() {
#if defined(__APPLE__)
    return "macos";
#elif defined(_WIN32)
    return "windows";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

inline std::string DetectCompiler() {
#if defined(__clang__)
    return "clang";
#elif defined(_MSC_VER)
    return "msvc";
#elif defined(__GNUC__)
    return "gcc";
#else
    return "unknown";
#endif
}

inline uint64_t SplitMix64Next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Exact discrete 8-direction + idle rational unit table (power-of-two exact fractions: 0, +/-1, +/-0.75)
// avoids any libm sin/cos/sqrt differences across macOS/Linux/Windows.
FVioPlayerFrameInput GenerateDeterministicPlayerInput(uint64_t seed,
                                                      uint32_t frame,
                                                      uint32_t player_idx,
                                                      const Uuid7& player_id) {
    uint64_t s = seed ^ (static_cast<uint64_t>(frame) * 0xD6E8FEB86659FD93ULL) ^
                 (static_cast<uint64_t>(player_idx + 1u) * 0xA5A3564E27F8862DULL);
    const uint64_t r0 = SplitMix64Next(s);
    const uint64_t r1 = SplitMix64Next(s);

    static constexpr double kAxes[9][2] = {
        { 0.0,   0.0  },
        { 1.0,   0.0  },
        {-1.0,   0.0  },
        { 0.0,   1.0  },
        { 0.0,  -1.0  },
        { 0.75,  0.75 },
        {-0.75,  0.75 },
        { 0.75, -0.75 },
        {-0.75, -0.75 },
    };

    const size_t dir_idx = static_cast<size_t>(r0 % 9ULL);
    FVioPlayerFrameInput inp{};
    inp.frame = frame;
    inp.player_id = player_id;
    inp.move_axis = FVector(kAxes[dir_idx][0], kAxes[dir_idx][1], 0.0);
    inp.jump = ((r1 & 0x1FULL) == 0ULL);
    inp.action_primary = ((r1 & 0x0FULL) == 7ULL);
    inp.input_flags = static_cast<uint32_t>((r1 >> 8u) & 0xFFu);
    return inp;
}

AActor* FindWorldActorById(UWorld* world, const Uuid7& id) {
    if (!world || !id.IsValid()) return nullptr;
    for (AActor* a : world->Actors) {
        if (a && !a->IsActorBeingDestroyed() && a->ObjectId == id) {
            return a;
        }
    }
    return nullptr;
}

struct RollbackWorldFixture {
    UWorld* world = nullptr;
    std::vector<Uuid7> player_ids;
};

RollbackWorldFixture BuildCanonicalRollbackWorld(uint32_t player_count) {
    RollbackWorldFixture fx{};
    fx.world = NewObject<UWorld>(nullptr, TEXT("CrossOsRollbackWorld"));
    fx.world->ObjectId = MakeCanonicalRollbackWorldUuid();
    fx.world->TimeSeconds = 0.0;

    const uint32_t count = std::max<uint32_t>(1u, std::min<uint32_t>(player_count, 16u));
    fx.player_ids.reserve(count);
    for (uint32_t p = 0; p < count; ++p) {
        const Uuid7 pid = MakeCanonicalRollbackPlayerUuid(p);
        fx.player_ids.push_back(pid);

        const std::string actor_name = "RollbackPlayer_" + std::to_string(p);
        AActor* act = NewObject<AActor>(fx.world, FName(actor_name.c_str()));
        act->ObjectId = pid;
        auto* root = act->CreateDefaultSubobject<USceneComponent>(FName(TEXT("Root")));
        act->SetRootComponent(root);
        const double start_x = static_cast<double>(p) * 250.0;
        const double start_y = (p % 2u == 0u) ? -125.0 : 125.0;
        act->SetActorLocation(FVector(start_x, start_y, 0.0));
        act->SetActorRotation(FRotator(0.0, 0.0, 0.0));
        act->SetActorScale3D(FVector(1.0, 1.0, 1.0));
        fx.world->Actors.Add(act);
    }
    return fx;
}

// Pure IEEE-754 non-FMA deterministic step (uses only exact +, -, *, bit shifts, and dyadic constants).
// Zero calls to libm transcendental functions so ARM64 / Linux x64 / Windows x64 produce identical bits.
FVioDeterministicRollbackManager::StepCallback MakeDeterministicNoFmaStepCallback() {
    return [](UWorld* world,
              uint32_t frame,
              float /*dt*/,
              uint64_t frame_rng,
              const std::vector<FVioPlayerFrameInput>& inputs) {
        if (!world) return;
        // Exact binary fraction dt = 1/64 s (0.015625 is exactly representable in IEEE-754 float/double)
        constexpr double kExactDt = 0.015625;
        constexpr double kMoveSpeedCmPerS = 512.0;   // 512 * 1/64 = 8.0 exact
        constexpr double kActionBoostCm = 4.0;
        constexpr double kJumpBoostCm = 32.0;
        constexpr double kGravityDropCm = 8.0;
        constexpr double kArenaBoundCm = 8192.0;

        for (const auto& inp : inputs) {
            AActor* act = FindWorldActorById(world, inp.player_id);
            if (!act) continue;

            FVector loc = act->GetActorLocation();
            FRotator rot = act->GetActorRotation();

            const double dx_base = inp.move_axis.X * (kMoveSpeedCmPerS * kExactDt);
            const double dy_base = inp.move_axis.Y * (kMoveSpeedCmPerS * kExactDt);
            const double boost = inp.action_primary ? kActionBoostCm : 0.0;
            // Deterministic 1-bit jitter derived strictly from frame_rng & player UUID hash (exact integer cm)
            const uint64_t mix = frame_rng ^ inp.player_id.Hash() ^ static_cast<uint64_t>(frame);
            const double rng_nudge = ((mix & 1ULL) != 0ULL) ? 0.25 : -0.25;

            double nx = loc.X + dx_base + (inp.move_axis.X * boost) + rng_nudge;
            double ny = loc.Y + dy_base + (inp.move_axis.Y * boost);
            double nz = loc.Z;

            if (inp.jump && nz <= 0.0) {
                nz = kJumpBoostCm;
            } else if (nz > 0.0) {
                nz = nz - kGravityDropCm;
                if (nz < 0.0) nz = 0.0;
            }

            if (nx > kArenaBoundCm) nx = kArenaBoundCm;
            if (nx < -kArenaBoundCm) nx = -kArenaBoundCm;
            if (ny > kArenaBoundCm) ny = kArenaBoundCm;
            if (ny < -kArenaBoundCm) ny = -kArenaBoundCm;

            const double yaw_step = (inp.move_axis.X * 2.0) + (inp.move_axis.Y * 1.0);
            double nyaw = rot.Yaw + yaw_step;
            if (nyaw >= 360.0) nyaw = nyaw - 360.0;
            if (nyaw < 0.0) nyaw = nyaw + 360.0;

            act->SetActorLocation(FVector(nx, ny, nz));
            act->SetActorRotation(FRotator(0.0, nyaw, 0.0));
        }
        world->TimeSeconds = static_cast<double>(frame + 1u) * kExactDt;
    };
}

double ComputeMaxActorDivergenceCm(UWorld* a, UWorld* b, const std::vector<Uuid7>& player_ids) {
    double max_div = 0.0;
    for (const auto& pid : player_ids) {
        AActor* aa = FindWorldActorById(a, pid);
        AActor* ab = FindWorldActorById(b, pid);
        if (!aa || !ab) return 1e9;
        const FVector da = aa->GetActorLocation();
        const FVector db = ab->GetActorLocation();
        const double dx = std::fabs(da.X - db.X);
        const double dy = std::fabs(da.Y - db.Y);
        const double dz = std::fabs(da.Z - db.Z);
        max_div = std::max(max_div, std::max(dx, std::max(dy, dz)));
    }
    return max_div;
}

std::vector<uint32_t> CheckpointFrameTargets(uint32_t frame_count) {
    std::vector<uint32_t> targets;
    const uint32_t defaults[4] = {30u, 60u, 120u, 240u};
    for (uint32_t f : defaults) {
        if (f <= frame_count) targets.push_back(f);
    }
    if (frame_count > 0u && (targets.empty() || targets.back() != frame_count)) {
        targets.push_back(frame_count);
    }
    return targets;
}

// Compact binary wire encoding for a single FVioPlayerFrameInput over live UDP RPC
std::vector<uint8_t> EncodeInputRpc(const FVioPlayerFrameInput& inp) {
    std::vector<uint8_t> out;
    out.resize(4u + 16u + 3u * 8u + 1u + 1u + 4u);
    size_t off = 0;
    auto putU32 = [&](uint32_t v) {
        out[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        out[off + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        out[off + 2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        out[off + 3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        off += 4u;
    };
    auto putDouble = [&](double d) {
        uint64_t bits = 0;
        std::memcpy(&bits, &d, sizeof(bits));
        for (int i = 0; i < 8; ++i) {
            out[off + static_cast<size_t>(i)] = static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu);
        }
        off += 8u;
    };

    putU32(inp.frame);
    std::memcpy(out.data() + off, inp.player_id.raw.bytes, 16u);
    off += 16u;
    putDouble(inp.move_axis.X);
    putDouble(inp.move_axis.Y);
    putDouble(inp.move_axis.Z);
    out[off++] = inp.jump ? 1u : 0u;
    out[off++] = inp.action_primary ? 1u : 0u;
    putU32(inp.input_flags);
    return out;
}

bool DecodeInputRpc(const std::vector<uint8_t>& buf, FVioPlayerFrameInput& out) {
    if (buf.size() != 4u + 16u + 3u * 8u + 1u + 1u + 4u) return false;
    size_t off = 0;
    auto getU32 = [&]() -> uint32_t {
        const uint32_t v = static_cast<uint32_t>(buf[off + 0]) |
                           (static_cast<uint32_t>(buf[off + 1]) << 8u) |
                           (static_cast<uint32_t>(buf[off + 2]) << 16u) |
                           (static_cast<uint32_t>(buf[off + 3]) << 24u);
        off += 4u;
        return v;
    };
    auto getDouble = [&]() -> double {
        uint64_t bits = 0;
        for (int i = 0; i < 8; ++i) {
            bits |= static_cast<uint64_t>(buf[off + static_cast<size_t>(i)]) << (i * 8);
        }
        off += 8u;
        double d = 0.0;
        std::memcpy(&d, &bits, sizeof(d));
        return d;
    };

    out.frame = getU32();
    std::memcpy(out.player_id.raw.bytes, buf.data() + off, 16u);
    off += 16u;
    out.move_axis.X = getDouble();
    out.move_axis.Y = getDouble();
    out.move_axis.Z = getDouble();
    out.jump = buf[off++] != 0u;
    out.action_primary = buf[off++] != 0u;
    out.input_flags = getU32();
    return true;
}

} // namespace

Uuid7 MakeCanonicalRollbackWorldUuid() {
    // Valid RFC 9562 UUIDv7 (version nibble 0x7 at byte 6, variant 0b10 at byte 8)
    OooUuid7 raw{{
        0x01, 0x94, 0x00, 0x00, 0x00, 0x17,
        0x70, 0x00,
        0x80, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x01
    }};
    return Uuid7{raw};
}

Uuid7 MakeCanonicalRollbackPlayerUuid(uint32_t player_index) {
    OooUuid7 raw{{
        0x01, 0x94, 0x00, 0x00, 0x00, 0x17,
        0x70, 0x01,
        0x80, 0x00,
        0x00, 0x00,
        static_cast<uint8_t>((player_index >> 24u) & 0xFFu),
        static_cast<uint8_t>((player_index >> 16u) & 0xFFu),
        static_cast<uint8_t>((player_index >> 8u) & 0xFFu),
        static_cast<uint8_t>((player_index + 1u) & 0xFFu)
    }};
    return Uuid7{raw};
}

FVioCrossOsRollbackReport RunCanonicalRollbackStressScenario(const FVioCrossOsRollbackConfig& cfg) {
    const auto t0 = std::chrono::steady_clock::now();

    FVioCrossOsRollbackReport rep{};
    rep.arch = DetectHostArch();
    rep.os = DetectHostOs();
    rep.compiler = DetectCompiler();
    rep.fp_contract_disabled = true;
    rep.seed = cfg.seed;
    rep.frame_count = std::max<uint32_t>(1u, cfg.frame_count);
    rep.player_count = std::max<uint32_t>(2u, std::min<uint32_t>(cfg.player_count, 16u));

    RollbackWorldFixture oracle_fx = BuildCanonicalRollbackWorld(rep.player_count);
    RollbackWorldFixture client_fx = BuildCanonicalRollbackWorld(rep.player_count);

    FVioDeterministicRollbackManager oracle;
    FVioDeterministicRollbackManager client;
    oracle.Initialize(oracle_fx.world, cfg.seed, cfg.fixed_dt, cfg.max_rollback_frames);
    client.Initialize(client_fx.world, cfg.seed, cfg.fixed_dt, cfg.max_rollback_frames);
    oracle.SetCustomStepCallback(MakeDeterministicNoFmaStepCallback());
    client.SetCustomStepCallback(MakeDeterministicNoFmaStepCallback());

    for (uint32_t p = 0; p < rep.player_count; ++p) {
        oracle.RegisterPlayer(oracle_fx.player_ids[p], FindWorldActorById(oracle_fx.world, oracle_fx.player_ids[p]));
        client.RegisterPlayer(client_fx.player_ids[p], FindWorldActorById(client_fx.world, client_fx.player_ids[p]));
    }

    struct DelayedPacket {
        uint32_t deliver_at_frame = 0;
        FVioPlayerFrameInput input;
    };
    std::vector<DelayedPacket> in_flight;
    in_flight.reserve(static_cast<size_t>(rep.frame_count) * rep.player_count);

    const uint32_t max_delay = std::min<uint32_t>(
        cfg.max_remote_delay_frames,
        std::max<uint32_t>(1u, cfg.max_rollback_frames / 2u));

    for (uint32_t f = 0; f < rep.frame_count; ++f) {
        std::vector<FVioPlayerFrameInput> all_inputs;
        all_inputs.reserve(rep.player_count);
        for (uint32_t p = 0; p < rep.player_count; ++p) {
            all_inputs.push_back(GenerateDeterministicPlayerInput(cfg.seed, f, p, oracle_fx.player_ids[p]));
        }

        // Oracle receives every player's confirmed input immediately on frame f
        oracle.StepLocalFrame(all_inputs);

        // Client owns player 0 locally; remote players 1..N-1 arrive delayed & periodically reordered
        std::vector<FVioPlayerFrameInput> local_only;
        local_only.push_back(all_inputs[0]);
        client.StepLocalFrame(local_only);

        for (uint32_t p = 1; p < rep.player_count; ++p) {
            uint32_t delay = (max_delay > 0u) ? ((f + p * 2u) % (max_delay + 1u)) : 0u;
            if (cfg.reorder_every_n > 0u && ((f + p) % cfg.reorder_every_n == 0u) && delay + 2u <= max_delay) {
                delay += 2u;
            }
            in_flight.push_back(DelayedPacket{f + delay, all_inputs[p]});
        }

        // Deliver any remote inputs arriving at frame f (reverse order on reorder ticks)
        std::vector<FVioPlayerFrameInput> arriving;
        for (auto it = in_flight.begin(); it != in_flight.end(); ) {
            if (it->deliver_at_frame <= f) {
                arriving.push_back(it->input);
                it = in_flight.erase(it);
            } else {
                ++it;
            }
        }
        if (cfg.reorder_every_n > 0u && (f % cfg.reorder_every_n == 0u)) {
            std::reverse(arriving.begin(), arriving.end());
        }
        for (const auto& remote_inp : arriving) {
            client.SubmitRemoteInputAndRollbackIfNeeded(remote_inp);
        }
    }

    // Flush remaining in-flight remote inputs so client converges cleanly onto the oracle timeline
    for (const auto& pkt : in_flight) {
        client.SubmitRemoteInputAndRollbackIfNeeded(pkt.input);
    }

    const FVioRollbackStats& st = client.GetStats();
    rep.rollback_count = st.rollback_count;
    rep.max_rollback_depth = st.max_rollback_depth;
    rep.resimulated_frames = st.total_resimulated_frames;
    rep.final_world_hash = client.GetFrameHash(rep.frame_count - 1u);
    rep.oracle_world_hash = oracle.GetFrameHash(rep.frame_count - 1u);
    rep.max_position_divergence_cm =
        ComputeMaxActorDivergenceCm(oracle_fx.world, client_fx.world, oracle_fx.player_ids);

    bool all_checkpoints_match = (!rep.final_world_hash.empty() &&
                                  rep.final_world_hash == rep.oracle_world_hash);
    for (uint32_t target_frame : CheckpointFrameTargets(rep.frame_count)) {
        const std::string c_hash = client.GetFrameHash(target_frame - 1u);
        const std::string o_hash = oracle.GetFrameHash(target_frame - 1u);
        rep.checkpoint_hashes[target_frame] = c_hash;
        if (c_hash.empty() || c_hash != o_hash) {
            all_checkpoints_match = false;
        }
    }
    rep.converged = all_checkpoints_match && (rep.max_position_divergence_cm == 0.0);

    const auto t1 = std::chrono::steady_clock::now();
    rep.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rep;
}

FVioCrossOsRollbackReport RunLoopbackUdpRollbackStress(const FVioCrossOsRollbackConfig& cfg) {
    const auto t0 = std::chrono::steady_clock::now();

    FVioCrossOsRollbackReport rep{};
    rep.arch = DetectHostArch();
    rep.os = DetectHostOs();
    rep.compiler = DetectCompiler();
    rep.fp_contract_disabled = true;
    rep.seed = cfg.seed;
    rep.frame_count = std::max<uint32_t>(1u, cfg.frame_count);
    rep.player_count = 2u;

    RollbackWorldFixture peer_a_fx = BuildCanonicalRollbackWorld(2u);
    RollbackWorldFixture peer_b_fx = BuildCanonicalRollbackWorld(2u);

    FVioDeterministicRollbackManager mgr_a;
    FVioDeterministicRollbackManager mgr_b;
    mgr_a.Initialize(peer_a_fx.world, cfg.seed, cfg.fixed_dt, cfg.max_rollback_frames);
    mgr_b.Initialize(peer_b_fx.world, cfg.seed, cfg.fixed_dt, cfg.max_rollback_frames);
    mgr_a.SetCustomStepCallback(MakeDeterministicNoFmaStepCallback());
    mgr_b.SetCustomStepCallback(MakeDeterministicNoFmaStepCallback());

    for (uint32_t p = 0; p < 2u; ++p) {
        mgr_a.RegisterPlayer(peer_a_fx.player_ids[p], FindWorldActorById(peer_a_fx.world, peer_a_fx.player_ids[p]));
        mgr_b.RegisterPlayer(peer_b_fx.player_ids[p], FindWorldActorById(peer_b_fx.world, peer_b_fx.player_ids[p]));
    }

    UVioNetDriver* drv_a = NewObject<UVioNetDriver>();
    UVioNetDriver* drv_b = NewObject<UVioNetDriver>();
    uint8_t stress_key[32]{};
    for (size_t i = 0; i < 32u; ++i) stress_key[i] = static_cast<uint8_t>(0x61u + i);
    drv_a->SetAllowUnapprovedDevelopmentTransport(true);
    drv_b->SetAllowUnapprovedDevelopmentTransport(true);
    drv_a->SetTransportRole(EVioNetDriverRole::Initiator);
    drv_b->SetTransportRole(EVioNetDriverRole::Responder);
    if (!drv_a->SetEncryptionKey(stress_key) || !drv_b->SetEncryptionKey(stress_key) ||
        !drv_a->BindUdp(0) || !drv_b->BindUdp(0)) {
        return rep;
    }
    const uint16_t port_a = drv_a->GetBoundUdpPort();
    const uint16_t port_b = drv_b->GetBoundUdpPort();
    if (port_a == 0u || port_b == 0u ||
        !drv_a->SetRemoteUdp("127.0.0.1", port_b) ||
        !drv_b->SetRemoteUdp("127.0.0.1", port_a)) {
        drv_a->CloseUdp();
        drv_b->CloseUdp();
        return rep;
    }

    struct QueuedUdpInput {
        uint32_t send_frame = 0;
        FVioPlayerFrameInput inp;
    };
    std::vector<QueuedUdpInput> pending_a_to_b;
    std::vector<QueuedUdpInput> pending_b_to_a;
    const uint32_t max_delay = std::min<uint32_t>(
        cfg.max_remote_delay_frames,
        std::max<uint32_t>(1u, cfg.max_rollback_frames / 2u));

    const Uuid7 rpc_target = MakeCanonicalRollbackWorldUuid();

    auto drainDriver = [&](UVioNetDriver* drv, FVioDeterministicRollbackManager& mgr) {
        std::vector<FVioRpcMessage> rpcs;
        drv->PollIncoming(rpcs, nullptr);
        for (const auto& rpc : rpcs) {
            if (rpc.function_name == "RollbackInput") {
                FVioPlayerFrameInput decoded{};
                if (DecodeInputRpc(rpc.payload, decoded)) {
                    ++rep.udp_packets_received;
                    mgr.SubmitRemoteInputAndRollbackIfNeeded(decoded);
                }
            }
        }
    };

    for (uint32_t f = 0; f < rep.frame_count; ++f) {
        const FVioPlayerFrameInput inp0 =
            GenerateDeterministicPlayerInput(cfg.seed, f, 0u, peer_a_fx.player_ids[0]);
        const FVioPlayerFrameInput inp1 =
            GenerateDeterministicPlayerInput(cfg.seed, f, 1u, peer_b_fx.player_ids[1]);

        mgr_a.StepLocalFrame({inp0});
        mgr_b.StepLocalFrame({inp1});

        const uint32_t delay_ab = (max_delay > 0u) ? ((f * 3u + 1u) % (max_delay + 1u)) : 0u;
        const uint32_t delay_ba = (max_delay > 0u) ? ((f * 5u + 2u) % (max_delay + 1u)) : 0u;
        pending_a_to_b.push_back(QueuedUdpInput{f + delay_ab, inp0});
        pending_b_to_a.push_back(QueuedUdpInput{f + delay_ba, inp1});

        auto flushDue = [&](std::vector<QueuedUdpInput>& q, UVioNetDriver* sender) {
            for (auto it = q.begin(); it != q.end(); ) {
                if (it->send_frame <= f) {
                    const std::vector<uint8_t> bytes = EncodeInputRpc(it->inp);
                    if (sender->SendRpc(rpc_target, "RollbackInput", bytes, false).IsValid()) {
                        ++rep.udp_packets_sent;
                    }
                    it = q.erase(it);
                } else {
                    ++it;
                }
            }
        };

        flushDue(pending_a_to_b, drv_a);
        flushDue(pending_b_to_a, drv_b);

        drainDriver(drv_a, mgr_a);
        drainDriver(drv_b, mgr_b);
    }

    // Flush remaining delayed packets over UDP and wait briefly for loopback delivery
    for (const auto& q : pending_a_to_b) {
        if (drv_a->SendRpc(rpc_target, "RollbackInput", EncodeInputRpc(q.inp), false).IsValid()) {
            ++rep.udp_packets_sent;
        }
    }
    for (const auto& q : pending_b_to_a) {
        if (drv_b->SendRpc(rpc_target, "RollbackInput", EncodeInputRpc(q.inp), false).IsValid()) {
            ++rep.udp_packets_sent;
        }
    }

    for (int wait_step = 0; wait_step < 40 && rep.udp_packets_received < rep.udp_packets_sent; ++wait_step) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        drainDriver(drv_a, mgr_a);
        drainDriver(drv_b, mgr_b);
    }

    drv_a->CloseUdp();
    drv_b->CloseUdp();

    const FVioRollbackStats& st_a = mgr_a.GetStats();
    const FVioRollbackStats& st_b = mgr_b.GetStats();
    rep.rollback_count = st_a.rollback_count + st_b.rollback_count;
    rep.max_rollback_depth = std::max(st_a.max_rollback_depth, st_b.max_rollback_depth);
    rep.resimulated_frames = st_a.total_resimulated_frames + st_b.total_resimulated_frames;
    rep.final_world_hash = mgr_a.GetFrameHash(rep.frame_count - 1u);
    rep.oracle_world_hash = mgr_b.GetFrameHash(rep.frame_count - 1u);
    rep.max_position_divergence_cm =
        ComputeMaxActorDivergenceCm(peer_a_fx.world, peer_b_fx.world, peer_a_fx.player_ids);

    bool ok = (!rep.final_world_hash.empty() && rep.final_world_hash == rep.oracle_world_hash);
    for (uint32_t tf : CheckpointFrameTargets(rep.frame_count)) {
        const std::string ha = mgr_a.GetFrameHash(tf - 1u);
        const std::string hb = mgr_b.GetFrameHash(tf - 1u);
        rep.checkpoint_hashes[tf] = ha;
        if (ha.empty() || ha != hb) ok = false;
    }
    rep.converged = ok && (rep.max_position_divergence_cm == 0.0) &&
                    (rep.udp_packets_received == rep.udp_packets_sent) &&
                    (rep.udp_packets_sent > 0u);

    const auto t1 = std::chrono::steady_clock::now();
    rep.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rep;
}

std::string SerializeRollbackReportJson(const FVioCrossOsRollbackReport& r) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{"
        << "\"arch\":\"" << Telemetry::EscapeJson(r.arch) << "\","
        << "\"os\":\"" << Telemetry::EscapeJson(r.os) << "\","
        << "\"compiler\":\"" << Telemetry::EscapeJson(r.compiler) << "\","
        << "\"fp_contract_disabled\":" << (r.fp_contract_disabled ? "true" : "false") << ","
        << "\"seed\":" << r.seed << ","
        << "\"frame_count\":" << r.frame_count << ","
        << "\"player_count\":" << r.player_count << ","
        << "\"rollback_count\":" << r.rollback_count << ","
        << "\"max_rollback_depth\":" << r.max_rollback_depth << ","
        << "\"resimulated_frames\":" << r.resimulated_frames << ","
        << "\"udp_packets_sent\":" << r.udp_packets_sent << ","
        << "\"udp_packets_received\":" << r.udp_packets_received << ","
        << "\"max_position_divergence_cm\":" << r.max_position_divergence_cm << ","
        << "\"elapsed_ms\":" << r.elapsed_ms << ","
        << "\"converged\":" << (r.converged ? "true" : "false") << ","
        << "\"final_world_hash\":\"" << Telemetry::EscapeJson(r.final_world_hash) << "\","
        << "\"oracle_world_hash\":\"" << Telemetry::EscapeJson(r.oracle_world_hash) << "\","
        << "\"checkpoint_hashes\":{";
    bool first = true;
    for (const auto& [frame, hash] : r.checkpoint_hashes) {
        if (!first) oss << ",";
        first = false;
        oss << "\"" << frame << "\":\"" << Telemetry::EscapeJson(hash) << "\"";
    }
    oss << "}}";
    return oss.str();
}

} // namespace ooo
