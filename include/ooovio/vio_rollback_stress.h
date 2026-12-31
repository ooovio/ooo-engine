#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_net_advanced.h"

#include <cstdint>
#include <map>
#include <string>

namespace ooovio {

struct FVioCrossOsRollbackConfig {
    uint64_t seed = 0x00017C05505ULL;
    uint32_t frame_count = 240u;
    uint32_t player_count = 4u;
    float fixed_dt = 1.0f / 60.0f;
    uint32_t max_rollback_frames = 64u;
    uint32_t max_remote_delay_frames = 6u;
    uint32_t reorder_every_n = 5u;
};

struct FVioCrossOsRollbackReport {
    std::string arch;
    std::string os;
    std::string compiler;
    bool fp_contract_disabled = true;

    uint64_t seed = 0;
    uint32_t frame_count = 0;
    uint32_t player_count = 0;

    uint32_t rollback_count = 0;
    uint32_t max_rollback_depth = 0;
    uint32_t resimulated_frames = 0;
    uint32_t udp_packets_sent = 0;
    uint32_t udp_packets_received = 0;

    double max_position_divergence_cm = 0.0;
    double elapsed_ms = 0.0;

    std::map<uint32_t, std::string> checkpoint_hashes;
    std::string final_world_hash;
    std::string oracle_world_hash;
    bool converged = false;
};

// Canonical RFC 9562 UUIDv7 helpers for deterministic cross-OS rollback scenarios
// (identical player/world UUIDv7 identifiers across macOS ARM64, Linux x64, and Windows x64).
Uuid7 MakeCanonicalRollbackWorldUuid();
Uuid7 MakeCanonicalRollbackPlayerUuid(uint32_t player_index);

// Canonical cross-OS deterministic rollback stress test (strict no-FMA, no-libm-drift IEEE-754 math).
// Compares a 0-delay oracle against an impaired peer receiving delayed & out-of-order remote inputs.
FVioCrossOsRollbackReport RunCanonicalRollbackStressScenario(
    const FVioCrossOsRollbackConfig& cfg = {});

// Live dual-peer loopback UDP rollback stress test over real UVioNetDriver sockets with
// injected packet delay and out-of-order delivery verifying bit-identical BLAKE3 convergence.
FVioCrossOsRollbackReport RunLoopbackUdpRollbackStress(
    const FVioCrossOsRollbackConfig& cfg = {});

// Serialize a cross-OS rollback report as canonical JSON for CI regression comparison.
std::string SerializeRollbackReportJson(const FVioCrossOsRollbackReport& report);

} // namespace ooovio
