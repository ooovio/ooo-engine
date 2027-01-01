#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace ooo;

namespace {

bool InitMcp112(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue112_test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp112(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
    const std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                            ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                            "\",\"arguments\":" + args_json + "}}";
    const std::string resp = srv.HandleJsonRpcMessage(req);
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(resp.c_str())), root) || !root) {
        return nullptr;
    }
    const TSharedPtr<FJsonObject>* result_obj = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), result_obj) || !result_obj || !(*result_obj)) {
        return nullptr;
    }
    const TArray<TSharedPtr<FJsonValue>>* content_arr = nullptr;
    if (!(*result_obj)->TryGetArrayField(TEXT("content"), content_arr) || !content_arr || content_arr->Num() == 0) {
        return nullptr;
    }
    FString text_payload;
    if (!(*content_arr)[0] || (*content_arr)[0]->Type != EJson::Object ||
        !(*content_arr)[0]->AsObject()->TryGetStringField(TEXT("text"), text_payload)) {
        return nullptr;
    }
    TSharedPtr<FJsonObject> parsed;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(text_payload), parsed)) {
        return nullptr;
    }
    return parsed;
}

bool FieldIsNull(const TSharedPtr<FJsonObject>& obj, const char* key) {
    if (!obj) return false;
    auto it = obj->Values.Find(FString(key));
    return (it != nullptr) && (*it != nullptr) && ((*it)->Type == EJson::Null);
}

bool FieldIsNumber(const TSharedPtr<FJsonObject>& obj, const char* key, double& out_val) {
    if (!obj) return false;
    auto it = obj->Values.Find(FString(key));
    if (!it || !(*it) || (*it)->Type != EJson::Number) return false;
    out_val = (*it)->AsNumber();
    return true;
}

const TSharedPtr<FJsonObject>* FindPassByName(const TArray<TSharedPtr<FJsonValue>>& passes, const char* name) {
    for (int32 i = 0; i < passes.Num(); ++i) {
        if (!passes[i] || passes[i]->Type != EJson::Object) continue;
        FString pname;
        if (passes[i]->AsObject()->TryGetStringField(TEXT("name"), pname) && pname.Std() == name) {
            return &passes[i]->AsObject();
        }
    }
    return nullptr;
}

} // namespace

// Cross-OS unit test covering paired CPU/GPU clock calibration (no command-buffer rescaling),
// TBDR vertex-to-fragment gaps, inter-pass work inside gaps, active overlap, multi-encoder passes,
// missing/invalid samples, and disabled/unsupported counter fallback with separately labeled estimates.
OOO_TEST(Issue112_StageTimingResolverClockGapsMissingSamplesMultiEncoderOverlap) {
    // 1. Paired CPU/GPU clock calibration: 24,000 GPU ticks = 1.0 ms (24 MHz clock, 1,000,000 ns)
    // Intentionally set command_buffer_gpu_ms = 5.0 ms (much larger than sampled passes) to prove
    // intervals are converted from paired CPU/GPU clocks and NEVER stretched to command_buffer_gpu_ms!
    constexpr uint64_t kTicksPerMs = 24000ULL;
    constexpr uint64_t kBaseTick   = 100000ULL;
    auto msTick = [](double ms) -> uint64_t {
        return kBaseTick + static_cast<uint64_t>(std::llround(ms * static_cast<double>(kTicksPerMs)));
    };

    // Scenario A: TBDR gap + Compute inside gap + Active overlap + Multi-encoder pass + Zero-encoder pass
    {
        // Raw sample table:
        // PassA (Render): vertex [0.0, 0.2], TBDR gap [0.2, 0.8], fragment [0.8, 1.0] -> active=0.4, span=1.0, gap=0.6
        // PassB (Compute): [0.3, 0.6] (runs completely inside PassA's TBDR gap -> active overlap 0.0, PassA span_overlap 0.3!)
        // PassC (Compute): [0.7, 0.9] (overlaps PassA's fragment [0.8, 0.9] by 0.1 ms; overlaps PassA's span [0.7, 0.9] by 0.2 ms!)
        // PassD (Multi-encoder: 2 render + 1 compute):
        //   Enc0 Render:  v=[1.2, 1.4], f=[1.5, 1.7] (v=0.2, f=0.2, gap=0.1)
        //   Enc1 Render:  v=[1.6, 1.8], f=[1.9, 2.0] (overlaps Enc0 fragment [1.6, 1.7] by 0.1!)
        //   Enc2 Compute: c=[2.1, 2.3] (c=0.2)
        //   Union of PassD active: [1.2, 1.4] (0.2) + [1.5, 1.8] (0.3) + [1.9, 2.0] (0.1) + [2.1, 2.3] (0.2) = 0.8 ms
        //   Sum of PassD stage durations: 0.2+0.2+0.2+0.1+0.2 = 0.9 ms -> intra_pass_overlap_ms = 0.1 ms!
        //   PassD span: [1.2, 2.3] = 1.1 ms -> stage_gap_ms = 1.1 - 0.8 = 0.3 ms!
        // PassE (NoGpuWork): 0 encoders
        std::vector<uint64_t> ts = {
            // PassA (0..3)
            msTick(0.0), msTick(0.2), msTick(0.8), msTick(1.0),
            // PassB (4..5)
            msTick(0.3), msTick(0.6),
            // PassC (6..7)
            msTick(0.7), msTick(0.9),
            // PassD Enc0 (8..11), Enc1 (12..15), Enc2 (16..17)
            msTick(1.2), msTick(1.4), msTick(1.5), msTick(1.7),
            msTick(1.6), msTick(1.8), msTick(1.9), msTick(2.0),
            msTick(2.1), msTick(2.3)
        };

        GpuStageTimingResolveInput in{};
        in.frame_sequence = 42u;
        in.stage_counters_supported = true;
        in.stage_counters_enabled = true;
        in.explicit_profiling_active = true;
        in.has_command_buffer_gpu_ms = true;
        in.command_buffer_gpu_ms = 5.0; // Deliberately != sampled span (2.3 ms)
        in.cpu_start_ns = 1000000000ULL;
        in.cpu_end_ns   = 1001000000ULL; // 1.0 ms
        in.gpu_start_ticks = 50000ULL;
        in.gpu_end_ticks   = 50000ULL + kTicksPerMs;
        in.raw_timestamps = ts.data();
        in.raw_timestamp_count = static_cast<uint32_t>(ts.size());
        in.passes = {
            {"PassA_RenderGap", 0.15, {{EGpuEncoderKind::Render, 0u, 1u, 2u, 3u}}},
            {"PassB_ComputeInGap", 0.10, {{EGpuEncoderKind::Compute, 4u, 5u, kInvalidCounterSampleIndex, kInvalidCounterSampleIndex}}},
            {"PassC_ComputeOverlap", 0.10, {{EGpuEncoderKind::Compute, 6u, 7u, kInvalidCounterSampleIndex, kInvalidCounterSampleIndex}}},
            {"PassD_MultiEncoder", 0.25, {
                {EGpuEncoderKind::Render, 8u, 9u, 10u, 11u},
                {EGpuEncoderKind::Render, 12u, 13u, 14u, 15u},
                {EGpuEncoderKind::Compute, 16u, 17u, kInvalidCounterSampleIndex, kInvalidCounterSampleIndex}
            }},
            {"PassE_Idle", 0.02, {}}
        };

        std::vector<PassTimingEntry> out;
        GpuFrameTimingSummary sum{};
        ResolveGpuStagePassTimings(in, out, sum);

        CHECK_EQ(out.size(), 5u);
        CHECK_EQ(sum.frame_sequence, 42u);
        CHECK_EQ(sum.source, EGpuPassTimingSource::HardwareStageCounters);
        CHECK_EQ(sum.coverage, EGpuPassTimingCoverage::Full);
        CHECK(sum.explicit_profiling_active);
        CHECK(sum.clock_calibration.valid);
        CHECK_EQ(sum.clock_calibration.method, std::string("paired_cpu_gpu_timestamps"));
        CHECK(std::fabs(sum.clock_calibration.ns_per_gpu_tick - (1e6 / 24000.0)) < 1e-6);
        CHECK_EQ(sum.encoders_total, 6u);
        CHECK_EQ(sum.encoders_sampled, 6u);
        CHECK_EQ(sum.encoders_complete, 6u);
        CHECK_EQ(sum.missing_sample_count, 0u);

        // PassA: vertex=0.2, fragment=0.2, active=0.4 (NOT stretched to 5.0!), span=1.0, gap=0.6
        // Active overlap with PassC ([0.8, 0.9]) = 0.1; span overlap with PassB ([0.3, 0.6]) + PassC ([0.7, 0.9]) = 0.5!
        const auto& pA = out[0];
        CHECK(pA.has_measured_gpu);
        CHECK(!pA.has_estimated_gpu);
        CHECK_EQ(pA.source, EGpuPassTimingSource::HardwareStageCounters);
        CHECK_EQ(pA.coverage, EGpuPassTimingCoverage::Full);
        CHECK(std::fabs(pA.vertex_ms - 0.2) < 1e-4);
        CHECK(std::fabs(pA.fragment_ms - 0.2) < 1e-4);
        CHECK(!pA.has_compute_ms);
        CHECK(std::fabs(pA.gpu_active_ms - 0.4) < 1e-4);
        CHECK(std::fabs(pA.gpu_ms - 0.4) < 1e-4);
        CHECK(std::fabs(pA.gpu_span_ms - 1.0) < 1e-4);
        CHECK(std::fabs(pA.stage_gap_ms - 0.6) < 1e-4);
        CHECK(std::fabs(pA.overlap_with_other_passes_ms - 0.1) < 1e-4);
        CHECK(std::fabs(pA.span_overlap_with_other_passes_ms - 0.5) < 1e-4);
        CHECK_EQ(pA.encoders.size(), 1u);
        CHECK(std::fabs(pA.encoders[0].stage_gap_ms - 0.6) < 1e-4);

        // PassB: compute=0.3 inside PassA's TBDR gap -> zero active overlap!
        const auto& pB = out[1];
        CHECK(pB.has_measured_gpu);
        CHECK(pB.has_compute_ms);
        CHECK(!pB.has_vertex_ms && !pB.has_fragment_ms);
        CHECK(std::fabs(pB.compute_ms - 0.3) < 1e-4);
        CHECK(std::fabs(pB.gpu_ms - 0.3) < 1e-4);
        CHECK(std::fabs(pB.overlap_with_other_passes_ms - 0.0) < 1e-4);

        // PassC: compute=0.2, overlaps PassA's fragment [0.8, 0.9] by 0.1 ms
        const auto& pC = out[2];
        CHECK(pC.has_measured_gpu);
        CHECK(std::fabs(pC.compute_ms - 0.2) < 1e-4);
        CHECK(std::fabs(pC.overlap_with_other_passes_ms - 0.1) < 1e-4);

        // PassD: multi-encoder (2 render + 1 compute), intra-pass overlap 0.1 ms
        const auto& pD = out[3];
        CHECK(pD.has_measured_gpu);
        CHECK_EQ(pD.encoders_total, 3u);
        CHECK_EQ(pD.encoders_complete, 3u);
        CHECK_EQ(pD.render_encoders, 2u);
        CHECK_EQ(pD.compute_encoders, 1u);
        CHECK(std::fabs(pD.vertex_ms - 0.4) < 1e-4);
        CHECK(std::fabs(pD.fragment_ms - 0.3) < 1e-4);
        CHECK(std::fabs(pD.compute_ms - 0.2) < 1e-4);
        CHECK(std::fabs(pD.gpu_active_ms - 0.8) < 1e-4);
        CHECK(std::fabs(pD.intra_pass_overlap_ms - 0.1) < 1e-4);
        CHECK(std::fabs(pD.gpu_span_ms - 1.1) < 1e-4);
        CHECK(std::fabs(pD.stage_gap_ms - 0.3) < 1e-4);
        CHECK_EQ(pD.encoders.size(), 3u);

        // PassE: zero encoders -> NoGpuWork, neither measured nor estimated!
        const auto& pE = out[4];
        CHECK_EQ(pE.source, EGpuPassTimingSource::NoGpuWork);
        CHECK_EQ(pE.coverage, EGpuPassTimingCoverage::None);
        CHECK(!pE.has_measured_gpu);
        CHECK(!pE.has_estimated_gpu);

        // Frame timeline summary:
        // Global span: [0.0, 2.3] = 2.3 ms
        // Union of all active: [0.0,0.2](0.2) + [0.3,0.6](0.3) + [0.7,1.0](0.3) + [1.2,1.4](0.2) + [1.5,1.8](0.3) + [1.9,2.0](0.1) + [2.1,2.3](0.2) = 1.6 ms
        // Sum of per-pass active: 0.4 + 0.3 + 0.2 + 0.8 = 1.7 ms -> inter_pass_overlap = 0.1 ms
        // Total timeline idle gap: 2.3 - 1.6 = 0.7 ms
        CHECK(sum.has_timeline_metrics);
        CHECK(std::fabs(sum.sampled_timeline_span_ms - 2.3) < 1e-4);
        CHECK(std::fabs(sum.sampled_active_union_ms - 1.6) < 1e-4);
        CHECK(std::fabs(sum.sum_pass_active_ms - 1.7) < 1e-4);
        CHECK(std::fabs(sum.total_inter_pass_overlap_ms - 0.1) < 1e-4);
        CHECK(std::fabs(sum.total_timeline_gap_ms - 0.7) < 1e-4);
    }

    // Scenario B: Missing / invalid samples (MTLCounterErrorValue and 0)
    {
        // Pass1 (Render): only vs and fe valid, ve & fs are kGpuCounterErrorValue -> Partial coverage, has_span=true, has_measured_gpu=false!
        // Pass2 (Multi-encoder): Enc0 full, Enc1 missing all 4 -> Partial coverage, has_measured_gpu=false, missing_sample_count=4!
        std::vector<uint64_t> ts = {
            msTick(0.0), kGpuCounterErrorValue, 0ULL, msTick(0.5),
            msTick(1.0), msTick(1.1), msTick(1.2), msTick(1.4),
            kGpuCounterErrorValue, kGpuCounterErrorValue, kGpuCounterErrorValue, kGpuCounterErrorValue
        };
        GpuStageTimingResolveInput in{};
        in.frame_sequence = 43u;
        in.stage_counters_supported = true;
        in.stage_counters_enabled = true;
        in.has_command_buffer_gpu_ms = true;
        in.command_buffer_gpu_ms = 2.0;
        in.cpu_start_ns = 2000000000ULL;
        in.cpu_end_ns   = 2001000000ULL;
        in.gpu_start_ticks = 50000ULL;
        in.gpu_end_ticks   = 50000ULL + kTicksPerMs;
        in.raw_timestamps = ts.data();
        in.raw_timestamp_count = static_cast<uint32_t>(ts.size());
        in.passes = {
            {"Pass_SpanOnlyMissingInner", 0.2, {{EGpuEncoderKind::Render, 0u, 1u, 2u, 3u}}},
            {"Pass_MultiPartialMissing", 0.3, {
                {EGpuEncoderKind::Render, 4u, 5u, 6u, 7u},
                {EGpuEncoderKind::Render, 8u, 9u, 10u, 11u}
            }}
        };

        std::vector<PassTimingEntry> out;
        GpuFrameTimingSummary sum{};
        ResolveGpuStagePassTimings(in, out, sum);

        CHECK_EQ(sum.coverage, EGpuPassTimingCoverage::Partial);
        CHECK_EQ(sum.encoders_total, 3u);
        CHECK_EQ(sum.encoders_sampled, 2u);
        CHECK_EQ(sum.encoders_complete, 1u);
        CHECK_EQ(sum.missing_sample_count, 6u);

        // Pass 1: span is 0.5 ms, but vertex/fragment/active/gpu_ms are unavailable (has_measured_gpu == false)!
        CHECK_EQ(out[0].coverage, EGpuPassTimingCoverage::Partial);
        CHECK(!out[0].has_measured_gpu);
        CHECK(!out[0].has_vertex_ms);
        CHECK(!out[0].has_fragment_ms);
        CHECK(out[0].has_span);
        CHECK(std::fabs(out[0].gpu_span_ms - 0.5) < 1e-4);
        CHECK_EQ(out[0].missing_sample_count, 2u);

        // Pass 2: Enc0 is Full, Enc1 is None -> Pass-level coverage is Partial & has_measured_gpu == false!
        CHECK_EQ(out[1].coverage, EGpuPassTimingCoverage::Partial);
        CHECK(!out[1].has_measured_gpu);
        CHECK_EQ(out[1].encoders_total, 2u);
        CHECK_EQ(out[1].encoders_complete, 1u);
        CHECK_EQ(out[1].missing_sample_count, 4u);
        CHECK_EQ(out[1].encoders[0].coverage, EGpuPassTimingCoverage::Full);
        CHECK_EQ(out[1].encoders[1].coverage, EGpuPassTimingCoverage::None);
    }

    // Scenario C: Counter collection disabled OR unsupported device -> measured gpu_ms unavailable, separate CPU-derived estimate only!
    for (int mode = 0; mode < 2; ++mode) {
        GpuStageTimingResolveInput in{};
        in.frame_sequence = 44u + static_cast<uint64_t>(mode);
        in.stage_counters_supported = (mode == 0);
        in.stage_counters_enabled = false;
        in.has_command_buffer_gpu_ms = true;
        in.command_buffer_gpu_ms = 2.0;
        in.passes = {
            {"GpuPass1", 1.0, {{EGpuEncoderKind::Render, kInvalidCounterSampleIndex, kInvalidCounterSampleIndex, kInvalidCounterSampleIndex, kInvalidCounterSampleIndex}}},
            {"GpuPass2", 3.0, {{EGpuEncoderKind::Compute, kInvalidCounterSampleIndex, kInvalidCounterSampleIndex, kInvalidCounterSampleIndex, kInvalidCounterSampleIndex}}},
            {"CpuOnlyNoEncoders", 6.0, {}}
        };

        std::vector<PassTimingEntry> out;
        GpuFrameTimingSummary sum{};
        ResolveGpuStagePassTimings(in, out, sum);

        CHECK_EQ(sum.source, EGpuPassTimingSource::CpuDerivedEstimate);
        CHECK_EQ(sum.coverage, EGpuPassTimingCoverage::None);
        CHECK(!sum.has_timeline_metrics);
        CHECK(!out[0].has_measured_gpu);
        CHECK(!out[1].has_measured_gpu);
        CHECK(!out[2].has_measured_gpu);

        // Estimate distributes 2.0 ms across ONLY GPU-active passes (1.0 / 4.0 = 0.5 ms and 3.0 / 4.0 = 1.5 ms)
        CHECK_EQ(out[0].source, EGpuPassTimingSource::CpuDerivedEstimate);
        CHECK(out[0].has_estimated_gpu);
        CHECK(std::fabs(out[0].estimated_gpu_ms - 0.5) < 1e-6);

        CHECK_EQ(out[1].source, EGpuPassTimingSource::CpuDerivedEstimate);
        CHECK(out[1].has_estimated_gpu);
        CHECK(std::fabs(out[1].estimated_gpu_ms - 1.5) < 1e-6);

        CHECK_EQ(out[2].source, EGpuPassTimingSource::NoGpuWork);
        CHECK(!out[2].has_estimated_gpu);
    }
}

// Live Apple Silicon Metal 3 + MCP end-to-end reproduction of Issue #112
OOO_TEST(Issue112_Metal3McpStageCountersDisabledFallbackAndPipelining) {
#if !defined(__APPLE__)
    OOO_SKIP_TEST("Issue112_Metal3McpStageCountersDisabledFallbackAndPipelining: Metal 3 host required");
#else
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 640;
    cfg.height = 360;
    if (!srv.Initialize(cfg) || !srv.GetRenderer() || !srv.GetRenderer()->Device() ||
        srv.GetRenderer()->Device()->BackendType() != RHIBackendType::Metal3) {
        srv.Shutdown();
        OOO_SKIP_TEST("Issue112_Metal3McpStageCountersDisabledFallbackAndPipelining: live Metal 3 device unavailable");
    }
    CHECK(InitMcp112(srv));

    int req_id = 10;
    // Public reproduction setup: default world + opaque sphere (per #108/#112)
    auto sp = CallMcp112(srv, ++req_id, "actor_spawn",
                         R"({"kind":"static_mesh","shape":"sphere","location":[0,0,100],"size_cm":80,"color":[0.75,0.75,0.75,1.0]})");
    CHECK(sp != nullptr);
    CHECK(CallMcp112(srv, ++req_id, "camera_set_view",
                     R"({"location":[-300,0,140],"look_at":[0,0,100],"fov_deg":50})") != nullptr);

    // Ensure counters start enabled
    CHECK(CallMcp112(srv, ++req_id, "console_set_cvar", R"({"name":"r.GpuTimestampCounters","int_val":1})") != nullptr);

    // 1. Warm renderer & run render_hardware_benchmark + profile_gpu_passes (explicit_profiling:true) + profiler_pass_breakdown
    auto bench = CallMcp112(srv, ++req_id, "render_hardware_benchmark",
                            R"({"frames":4,"warmup_frames":2,"explicit_profiling":true,"include_encoders":true})");
    CHECK(bench != nullptr);
    FString bench_src, bench_cov;
    CHECK(bench->TryGetStringField(TEXT("timing_source"), bench_src));
    CHECK(bench->TryGetStringField(TEXT("timing_coverage"), bench_cov));
    CHECK_EQ(bench_src.Std(), std::string("hardware_stage_counters"));
    CHECK(bench_cov.Std() == "full" || bench_cov.Std() == "partial");

    auto prof = CallMcp112(srv, ++req_id, "profile_gpu_passes",
                           R"({"render_fresh_frame":true,"explicit_profiling":true,"include_encoders":true})");
    CHECK(prof != nullptr);

    FString prof_src, prof_cov;
    bool exp_active = false;
    CHECK(prof->TryGetStringField(TEXT("timing_source"), prof_src));
    CHECK(prof->TryGetStringField(TEXT("timing_coverage"), prof_cov));
    CHECK(prof->TryGetBoolField(TEXT("explicit_profiling_active"), exp_active));
    CHECK_EQ(prof_src.Std(), std::string("hardware_stage_counters"));
    CHECK(exp_active);

    const TSharedPtr<FJsonObject>* sum_obj = nullptr;
    CHECK(prof->TryGetObjectField(TEXT("timing_summary"), sum_obj) && sum_obj && *sum_obj);
    const TSharedPtr<FJsonObject>* cal_obj = nullptr;
    CHECK((*sum_obj)->TryGetObjectField(TEXT("clock_calibration"), cal_obj) && cal_obj && *cal_obj);
    FString cal_method;
    bool cal_valid = false;
    double ns_per_tick = 0.0;
    CHECK((*cal_obj)->TryGetStringField(TEXT("method"), cal_method));
    CHECK((*cal_obj)->TryGetBoolField(TEXT("valid"), cal_valid));
    CHECK(FieldIsNumber(*cal_obj, "ns_per_gpu_tick", ns_per_tick));
    CHECK_EQ(cal_method.Std(), std::string("paired_cpu_gpu_timestamps"));
    CHECK(cal_valid);
    CHECK(ns_per_tick > 0.0);

    const TArray<TSharedPtr<FJsonValue>>* passes = nullptr;
    CHECK(prof->TryGetArrayField(TEXT("passes"), passes) && passes && passes->Num() >= 8);

    double sum_cb_ms = 0.0, sum_span_ms = 0.0, sum_union_ms = 0.0, sum_ov_ms = 0.0, sum_gap_ms = 0.0;
    CHECK(FieldIsNumber(*sum_obj, "command_buffer_gpu_ms", sum_cb_ms));
    CHECK(FieldIsNumber(*sum_obj, "sampled_timeline_span_ms", sum_span_ms));
    CHECK(FieldIsNumber(*sum_obj, "sampled_active_union_ms", sum_union_ms));
    CHECK(FieldIsNumber(*sum_obj, "total_inter_pass_overlap_ms", sum_ov_ms));
    CHECK(FieldIsNumber(*sum_obj, "total_timeline_gap_ms", sum_gap_ms));
    std::printf("  [Issue112 Metal3 Live] src=%s cov=%s ns_per_tick=%.4f passes=%d cb=%.4fms span=%.4fms active_union=%.4fms overlap=%.4fms gap=%.4fms\n",
                prof_src.Std().c_str(), prof_cov.Std().c_str(), ns_per_tick, passes->Num(),
                sum_cb_ms, sum_span_ms, sum_union_ms, sum_ov_ms, sum_gap_ms);

    bool saw_multi_encoder = false;
    bool saw_compute_measured = false;
    int full_measured_passes = 0;

    for (int32 i = 0; i < passes->Num(); ++i) {
        CHECK((*passes)[i] && (*passes)[i]->Type == EJson::Object);
        const auto po = (*passes)[i]->AsObject();
        FString pname, psrc, pcov;
        CHECK(po->TryGetStringField(TEXT("name"), pname));
        CHECK(po->TryGetStringField(TEXT("timing_source"), psrc));
        CHECK(po->TryGetStringField(TEXT("timing_coverage"), pcov));

        double encs_tot = 0.0;
        CHECK(FieldIsNumber(po, "encoders_total", encs_tot));
        if (encs_tot > 1.0) saw_multi_encoder = true;

        double comp_ms = 0.0;
        if (FieldIsNumber(po, "compute_ms", comp_ms)) saw_compute_measured = true;

        // With hardware stage counters active, estimated_gpu_ms MUST be null!
        CHECK(FieldIsNull(po, "estimated_gpu_ms"));

        if (psrc.Std() == "no_gpu_work") {
            CHECK(FieldIsNull(po, "gpu_ms"));
            CHECK(FieldIsNull(po, "gpu_active_ms"));
            CHECK(FieldIsNull(po, "gpu_span_ms"));
        } else if (pcov.Std() == "full") {
            full_measured_passes++;
            double g_ms = 0.0, act_ms = 0.0, span_ms = 0.0, gap_ms = 0.0, ov_ms = 0.0, sov_ms = 0.0;
            CHECK(FieldIsNumber(po, "gpu_ms", g_ms));
            CHECK(FieldIsNumber(po, "gpu_active_ms", act_ms));
            CHECK(FieldIsNumber(po, "gpu_span_ms", span_ms));
            CHECK(FieldIsNumber(po, "stage_gap_ms", gap_ms));
            CHECK(FieldIsNumber(po, "overlap_with_other_passes_ms", ov_ms));
            CHECK(FieldIsNumber(po, "span_overlap_with_other_passes_ms", sov_ms));
            CHECK(std::fabs(g_ms - act_ms) < 1e-6);
            CHECK(act_ms <= span_ms + 1e-5);
            CHECK(std::fabs((act_ms + gap_ms) - span_ms) < 1e-4);
            CHECK(ov_ms <= act_ms + 1e-5);
            CHECK(sov_ms <= span_ms + 1e-5);
        }
    }

    CHECK(full_measured_passes >= 4);
    CHECK(saw_multi_encoder);
    CHECK(saw_compute_measured);

    // Verify core render passes expose all 4 render stage boundaries!
    for (const char* core_render_pass : {"HdrGeometryMRT", "VioTAA_ACES_Tonemap"}) {
        const auto* po = FindPassByName(*passes, core_render_pass);
        CHECK(po != nullptr);
        if (po) {
            double v_ms = 0.0, f_ms = 0.0, a_ms = 0.0, s_ms = 0.0, gap_ms = 0.0;
            CHECK(FieldIsNumber(*po, "vertex_ms", v_ms));
            CHECK(FieldIsNumber(*po, "fragment_ms", f_ms));
            CHECK(FieldIsNumber(*po, "gpu_active_ms", a_ms));
            CHECK(FieldIsNumber(*po, "gpu_span_ms", s_ms));
            CHECK(FieldIsNumber(*po, "stage_gap_ms", gap_ms));
            const TArray<TSharedPtr<FJsonValue>>* encs = nullptr;
            CHECK((*po)->TryGetArrayField(TEXT("encoders"), encs) && encs && encs->Num() >= 1);
            bool found_render_4_bounds = false;
            for (int32 ei = 0; encs && ei < encs->Num(); ++ei) {
                if (!(*encs)[ei] || (*encs)[ei]->Type != EJson::Object) continue;
                const auto eo = (*encs)[ei]->AsObject();
                FString ekind;
                if (eo->TryGetStringField(TEXT("kind"), ekind) && ekind.Std() == "render") {
                    double vs = 0.0, ve = 0.0, fs = 0.0, fe = 0.0;
                    if (FieldIsNumber(eo, "vertex_start_ms", vs) &&
                        FieldIsNumber(eo, "vertex_end_ms", ve) &&
                        FieldIsNumber(eo, "fragment_start_ms", fs) &&
                        FieldIsNumber(eo, "fragment_end_ms", fe)) {
                        CHECK(ve >= vs);
                        CHECK(fe >= fs);
                        found_render_4_bounds = true;
                    }
                }
            }
            CHECK(found_render_4_bounds);
            std::printf("    %s: v=%.4f f=%.4f active=%.4f span=%.4f gap=%.4f\n",
                        core_render_pass, v_ms, f_ms, a_ms, s_ms, gap_ms);
        }
    }

    // Verify SkinningCompute (no skinned actors in scene) reports no_gpu_work & null gpu_ms
    if (const auto* skin_po = FindPassByName(*passes, "SkinningCompute")) {
        FString s_src;
        CHECK((*skin_po)->TryGetStringField(TEXT("timing_source"), s_src));
        CHECK_EQ(s_src.Std(), std::string("no_gpu_work"));
        CHECK(FieldIsNull(*skin_po, "gpu_ms"));
        CHECK(FieldIsNull(*skin_po, "estimated_gpu_ms"));
    }

    // Verify profiler_pass_breakdown agrees on timing_source & timing_summary
    auto pbd = CallMcp112(srv, ++req_id, "profiler_pass_breakdown", R"({"render_fresh_frame":false})");
    CHECK(pbd != nullptr);
    FString pbd_src;
    CHECK(pbd->TryGetStringField(TEXT("timing_source"), pbd_src));
    CHECK_EQ(pbd_src.Std(), std::string("hardware_stage_counters"));

    // 2. Disable hardware counter collection -> MUST report null for gpu_ms and separate estimated_gpu_ms!
    CHECK(CallMcp112(srv, ++req_id, "console_set_cvar", R"({"name":"r.GpuTimestampCounters","int_val":0})") != nullptr);
    auto prof_dis = CallMcp112(srv, ++req_id, "profile_gpu_passes",
                               R"({"render_fresh_frame":true,"include_encoders":true})");
    CHECK(prof_dis != nullptr);
    FString dis_src, dis_cov;
    CHECK(prof_dis->TryGetStringField(TEXT("timing_source"), dis_src));
    CHECK(prof_dis->TryGetStringField(TEXT("timing_coverage"), dis_cov));
    CHECK_EQ(dis_src.Std(), std::string("cpu_derived_estimate"));
    CHECK_EQ(dis_cov.Std(), std::string("none"));

    const TSharedPtr<FJsonObject>* dis_sum = nullptr;
    CHECK(prof_dis->TryGetObjectField(TEXT("timing_summary"), dis_sum) && dis_sum && *dis_sum);
    bool dis_enabled = true;
    CHECK((*dis_sum)->TryGetBoolField(TEXT("stage_boundary_counters_enabled"), dis_enabled));
    CHECK(!dis_enabled);

    const TArray<TSharedPtr<FJsonValue>>* dis_passes = nullptr;
    CHECK(prof_dis->TryGetArrayField(TEXT("passes"), dis_passes) && dis_passes && dis_passes->Num() >= 8);
    int estimated_passes = 0;
    for (int32 i = 0; i < dis_passes->Num(); ++i) {
        const auto po = (*dis_passes)[i]->AsObject();
        CHECK(FieldIsNull(po, "gpu_ms"));
        CHECK(FieldIsNull(po, "gpu_active_ms"));
        CHECK(FieldIsNull(po, "gpu_span_ms"));
        CHECK(FieldIsNull(po, "vertex_ms"));
        CHECK(FieldIsNull(po, "fragment_ms"));
        CHECK(FieldIsNull(po, "compute_ms"));
        FString psrc;
        CHECK(po->TryGetStringField(TEXT("timing_source"), psrc));
        if (psrc.Std() == "cpu_derived_estimate") {
            double est = 0.0;
            CHECK(FieldIsNumber(po, "estimated_gpu_ms", est));
            CHECK(est >= 0.0);
            estimated_passes++;
        } else {
            CHECK_EQ(psrc.Std(), std::string("no_gpu_work"));
            CHECK(FieldIsNull(po, "estimated_gpu_ms"));
        }
    }
    CHECK(estimated_passes >= 4);

    // 3. Re-enable counters & verify ordinary triple-buffered pipelining stays stall-free and resolves cleanly
    CHECK(CallMcp112(srv, ++req_id, "console_set_cvar", R"({"name":"r.GpuTimestampCounters","int_val":1})") != nullptr);
    const double t0 = FPlatformTime::Seconds();
    for (int f = 0; f < 12; ++f) {
        FrameMetrics fm{};
        CHECK(srv.GetRenderer()->RenderWorld(srv.World(), nullptr, nullptr, fm));
    }
    const double pipe_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
    srv.GetRenderer()->Device()->WaitForGpuPassTimings();
    const auto final_sum = srv.GetRenderer()->LastFrameTimingSummary();
    CHECK_EQ(final_sum.source, EGpuPassTimingSource::HardwareStageCounters);
    CHECK(!final_sum.explicit_profiling_active);
    CHECK(final_sum.clock_calibration.valid);
    CHECK(final_sum.encoders_sampled > 0u);
    std::printf("  [Issue112 Metal3 Pipelined] 12 frames=%.2f ms (%.2f ms/frame) final_src=%s cov=%s\n",
                pipe_ms, pipe_ms / 12.0,
                GpuPassTimingSourceName(final_sum.source),
                GpuPassTimingCoverageName(final_sum.coverage));

    srv.Shutdown();
#endif
}
