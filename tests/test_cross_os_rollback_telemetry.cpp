#include "test_framework.h"

#include "ooovio/mcp_server.h"
#include "ooovio/vio_rollback_stress.h"

#include <cstdlib>
#include <fstream>
#include <string>

// ============================================================================
// Issue #17: Cross-OS Deterministic Rollback Stress & CI Telemetry Tests
// ============================================================================

OOOVIO_TEST(Issue17_CanonicalRollbackStressBitExactHash) {
    ooovio::FVioCrossOsRollbackConfig cfg{};
    cfg.seed = 0x00017C05505ULL;
    cfg.frame_count = 240u;
    cfg.player_count = 4u;
    cfg.max_rollback_frames = 64u;
    cfg.max_remote_delay_frames = 6u;
    cfg.reorder_every_n = 5u;

    const ooovio::FVioCrossOsRollbackReport rep =
        ooovio::RunCanonicalRollbackStressScenario(cfg);

    CHECK(rep.fp_contract_disabled);
    CHECK(rep.converged);
    CHECK(rep.rollback_count > 0u);
    CHECK(rep.resimulated_frames > 0u);
    CHECK_EQ(rep.max_position_divergence_cm, 0.0);
    CHECK(!rep.final_world_hash.empty());
    CHECK_EQ(rep.final_world_hash, rep.oracle_world_hash);
    CHECK_EQ(rep.checkpoint_hashes.size(), 4u);

    // Repeat with an independent delay/reorder schedule: final BLAKE3 hash must be bit-identical
    ooovio::FVioCrossOsRollbackConfig cfg_alt = cfg;
    cfg_alt.max_remote_delay_frames = 3u;
    cfg_alt.reorder_every_n = 3u;
    const ooovio::FVioCrossOsRollbackReport rep_alt =
        ooovio::RunCanonicalRollbackStressScenario(cfg_alt);
    CHECK(rep_alt.converged);
    CHECK_EQ(rep_alt.final_world_hash, rep.final_world_hash);
    CHECK(rep_alt.checkpoint_hashes == rep.checkpoint_hashes);

    // Emit JSON report when requested by scripts/ci_regression_telemetry.py
    if (const char* out_path = std::getenv("OOOVIO_ROLLBACK_TELEMETRY_OUT");
        out_path && out_path[0] != '\0') {
        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
        CHECK(ofs.good());
        ofs << ooovio::SerializeRollbackReportJson(rep) << "\n";
    }
}

OOOVIO_TEST(Issue17_MultiProcessLoopbackUdpRollbackConvergence) {
    ooovio::FVioCrossOsRollbackConfig cfg{};
    cfg.seed = 0x00017D00BEEFULL;
    cfg.frame_count = 120u;
    cfg.player_count = 2u;
    cfg.max_rollback_frames = 64u;
    cfg.max_remote_delay_frames = 5u;

    const ooovio::FVioCrossOsRollbackReport rep =
        ooovio::RunLoopbackUdpRollbackStress(cfg);

    CHECK(rep.udp_packets_sent >= 240u);
    CHECK_EQ(rep.udp_packets_received, rep.udp_packets_sent);
    CHECK(rep.rollback_count > 0u);
    CHECK(rep.resimulated_frames > 0u);
    CHECK(rep.converged);
    CHECK_EQ(rep.max_position_divergence_cm, 0.0);
    CHECK(!rep.final_world_hash.empty());
    CHECK_EQ(rep.final_world_hash, rep.oracle_world_hash);
}

OOOVIO_TEST(Issue17_McpPerfPassTimingsAndTelemetryContract) {
    ooovio::McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 180;

    ooovio::McpServer srv;
    CHECK(srv.Initialize(cfg));

    const std::string init_resp = srv.HandleJsonRpcMessage(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    CHECK(init_resp.find("\"protocolVersion\"") != std::string::npos);

    const std::string list_resp = srv.HandleJsonRpcMessage(
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}");
    CHECK(list_resp.find("\"profile_gpu_passes\"") != std::string::npos);
    CHECK(list_resp.find("\"profile_memory_breakdown\"") != std::string::npos);

    const std::string gpu_resp = srv.HandleJsonRpcMessage(
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\","
        "\"params\":{\"name\":\"profile_gpu_passes\",\"arguments\":{\"render_fresh_frame\":true}}}");
    CHECK(gpu_resp.find("\"error\"") == std::string::npos);
    CHECK(gpu_resp.find("\"id\":3") != std::string::npos);

    const std::string mem_resp = srv.HandleJsonRpcMessage(
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\","
        "\"params\":{\"name\":\"profile_memory_breakdown\",\"arguments\":{}}}");
    CHECK(mem_resp.find("\"error\"") == std::string::npos);
    CHECK(mem_resp.find("\"id\":4") != std::string::npos);

    const std::string swarm_resp = srv.HandleJsonRpcMessage(
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\","
        "\"params\":{\"name\":\"qa_run_autonomous_playtest_swarm\","
        "\"arguments\":{\"world_count\":4,\"steps_per_world\":10,\"seed\":17001}}}");
    CHECK(swarm_resp.find("\"error\"") == std::string::npos);
    CHECK(swarm_resp.find("\"id\":5") != std::string::npos);

    srv.Shutdown();
}
