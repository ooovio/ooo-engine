#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace ooo;

namespace {

bool InitMcp114(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue114_test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp114(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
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

GpuRayTracingCapabilities MakeCaps(ERayTracingAccelerationTier tier) {
    GpuRayTracingCapabilities c{};
    c.api_supported = (tier != ERayTracingAccelerationTier::Unsupported);
    c.acceleration_tier = tier;
    c.api_name = (tier == ERayTracingAccelerationTier::Unsupported) ? "none" : "metal_raytracing";
    c.acceleration_reason = "synthetic_test";
    return c;
}

} // namespace

// Cross-OS unit test covering static boundary (zero hunting), transient spike vs sustained load burst,
// headroom recovery (via load drop & via target relaxation), immediate forced tiers & off/on reset,
// and DedicatedHardware 3-tier ladder stability.
OOO_TEST(Issue114_AutoRtHysteresisCooldownRejectedTierMemoryAndOverrides) {
    // 1. Static boundary on ShaderEmulated: Medium costs 5.0 ms, Low costs 2.4 ms, target = 4.0 ms.
    // Must demote ONCE to Low and NEVER oscillate back to Medium across 200 frames (3.32 seconds)!
    {
        GpuRtQualityControllerState st{};
        GpuRtBudgetInput in{};
        in.caps = MakeCaps(ERayTracingAccelerationTier::ShaderEmulated);
        in.rt_cvar_mode = 1;
        in.quality_override = -1;
        in.render_width = 1920u;
        in.render_height = 1080u;
        in.target_frame_ms = 4.0;

        double now_s = 10.0;
        GpuRtBudget last{};
        bool saw_low = false;
        int flips_back_to_med = 0;

        for (int f = 0; f < 200; ++f) {
            now_s += 0.0166;
            in.measured_gpu_ms = (st.initialized && st.current_tier == ERayTracingQualityTier::Low) ? 2.4 : 5.0;
            last = SelectRayTracingBudgetAdaptive(in, now_s, st);
            if (last.tier == ERayTracingQualityTier::Low) saw_low = true;
            if (saw_low && last.tier == ERayTracingQualityTier::Medium) flips_back_to_med++;
        }

        CHECK(saw_low);
        CHECK_EQ(flips_back_to_med, 0);
        CHECK_EQ(last.tier, ERayTracingQualityTier::Low);
        CHECK_EQ(last.resolution_divisor, 4u);
        CHECK_EQ(st.auto_transitions, 1u);
        CHECK_EQ(st.grid_resize_transitions, 1u);
        CHECK_EQ(last.selection_reason, std::string("auto_low_held_rejected_higher_tier_cost"));
        CHECK(st.tier_rejected[static_cast<uint8_t>(ERayTracingQualityTier::Medium)]);
        CHECK(std::fabs(st.rejected_tier_cost_ms[static_cast<uint8_t>(ERayTracingQualityTier::Medium)] - 5.0) < 1e-6);

        // 2. Headroom recovery via target relaxation (4.0 -> 16.6 ms while stationary at 2.4 ms):
        // After sustained headroom frames, must promote cleanly back to Medium!
        in.target_frame_ms = 16.6;
        for (int f = 0; f < 20; ++f) {
            now_s += 0.0166;
            in.measured_gpu_ms = (st.current_tier == ERayTracingQualityTier::Low) ? 2.4 : 5.0;
            last = SelectRayTracingBudgetAdaptive(in, now_s, st);
        }
        CHECK_EQ(last.tier, ERayTracingQualityTier::Medium);
        CHECK_EQ(st.auto_transitions, 2u);
        CHECK_EQ(st.grid_resize_transitions, 2u);
    }

    // 3. Single-frame spike ignored, sustained load burst demotes ONCE, then load drop recovers ONLY after cooldown + sustained headroom!
    {
        GpuRtQualityControllerState st{};
        GpuRtBudgetInput in{};
        in.caps = MakeCaps(ERayTracingAccelerationTier::ShaderEmulated);
        in.rt_cvar_mode = 1;
        in.quality_override = -1;
        in.render_width = 1920u;
        in.render_height = 1080u;
        in.target_frame_ms = 4.0;

        double now_s = 100.0;
        // Settle at Medium (2.5 ms)
        for (int f = 0; f < 6; ++f) {
            now_s += 0.0166;
            in.measured_gpu_ms = 2.5;
            auto b = SelectRayTracingBudgetAdaptive(in, now_s, st);
            CHECK_EQ(b.tier, ERayTracingQualityTier::Medium);
        }
        CHECK_EQ(st.auto_transitions, 0u);

        // Single-frame 12.0 ms spike -> MUST NOT demote!
        now_s += 0.0166;
        in.measured_gpu_ms = 12.0;
        auto b_spike = SelectRayTracingBudgetAdaptive(in, now_s, st);
        CHECK_EQ(b_spike.tier, ERayTracingQualityTier::Medium);
        CHECK_EQ(st.auto_transitions, 0u);

        // Back to steady 2.5 ms -> resets streak
        now_s += 0.0166;
        in.measured_gpu_ms = 2.5;
        auto b_ok = SelectRayTracingBudgetAdaptive(in, now_s, st);
        CHECK_EQ(b_ok.tier, ERayTracingQualityTier::Medium);
        CHECK_EQ(st.auto_transitions, 0u);

        // Multi-frame load burst (5.5 ms for 4 frames) -> demotes ONCE to Low
        GpuRtBudget b_burst{};
        for (int f = 0; f < 4; ++f) {
            now_s += 0.0166;
            in.measured_gpu_ms = 5.5;
            b_burst = SelectRayTracingBudgetAdaptive(in, now_s, st);
        }
        CHECK_EQ(b_burst.tier, ERayTracingQualityTier::Low);
        CHECK_EQ(st.auto_transitions, 1u);

        // Settle at Low (2.4 ms for 8 frames) so lower baseline is captured
        for (int f = 0; f < 8; ++f) {
            now_s += 0.0166;
            in.measured_gpu_ms = 2.4;
            auto b = SelectRayTracingBudgetAdaptive(in, now_s, st);
            CHECK_EQ(b.tier, ERayTracingQualityTier::Low);
        }
        CHECK(st.rejected_tier_lower_baseline_captured[static_cast<uint8_t>(ERayTracingQualityTier::Medium)]);

        // Now load burst ends completely -> Low drops to 1.0 ms (predicted Medium = 1.0 * (5.5/2.4) = 2.29 ms <= 0.90*4.0 = 3.6 ms!)
        // For the first 15 frames (~0.25s < 1.5s cooldown), MUST STILL HOLD Low (respecting cooldown!)
        for (int f = 0; f < 15; ++f) {
            now_s += 0.0166;
            in.measured_gpu_ms = 1.0;
            auto b = SelectRayTracingBudgetAdaptive(in, now_s, st);
            CHECK_EQ(b.tier, ERayTracingQualityTier::Low);
        }
        CHECK_EQ(st.auto_transitions, 1u);

        // Once cooldown (>=1.5s) elapses with sustained headroom, promotes cleanly back to Medium!
        now_s += 2.0;
        in.measured_gpu_ms = 1.0;
        auto b_rec = SelectRayTracingBudgetAdaptive(in, now_s, st);
        CHECK_EQ(b_rec.tier, ERayTracingQualityTier::Medium);
        CHECK_EQ(st.auto_transitions, 2u);
        CHECK_EQ(b_rec.selection_reason, std::string("auto_promoted_sustained_headroom_medium"));
    }

    // 4. Forced tiers (1, 2, 3, 0) & disabling/enabling (r.RayTracing=0/1) are IMMEDIATE (zero cooldown wait)
    // and explicit Off -> Auto resets rejected-tier memory cleanly!
    {
        GpuRtQualityControllerState st{};
        GpuRtBudgetInput in{};
        in.caps = MakeCaps(ERayTracingAccelerationTier::ShaderEmulated);
        in.rt_cvar_mode = 1;
        in.quality_override = -1;
        in.render_width = 1920u;
        in.render_height = 1080u;
        in.target_frame_ms = 4.0;

        double now_s = 200.0;
        // Demote Medium -> Low first
        for (int f = 0; f < 10; ++f) {
            now_s += 0.0166;
            in.measured_gpu_ms = 5.5;
            (void)SelectRayTracingBudgetAdaptive(in, now_s, st);
        }
        CHECK_EQ(st.current_tier, ERayTracingQualityTier::Low);
        CHECK(st.tier_rejected[static_cast<uint8_t>(ERayTracingQualityTier::Medium)]);

        // Immediate overrides 1, 2, 3, 0 within 1 ms (zero cooldown delay!)
        in.quality_override = 2;
        CHECK_EQ(SelectRayTracingBudgetAdaptive(in, now_s + 0.001, st).tier, ERayTracingQualityTier::Medium);
        in.quality_override = 3;
        CHECK_EQ(SelectRayTracingBudgetAdaptive(in, now_s + 0.002, st).tier, ERayTracingQualityTier::High);
        in.quality_override = 1;
        CHECK_EQ(SelectRayTracingBudgetAdaptive(in, now_s + 0.003, st).tier, ERayTracingQualityTier::Low);
        in.quality_override = 0;
        CHECK_EQ(SelectRayTracingBudgetAdaptive(in, now_s + 0.004, st).tier, ERayTracingQualityTier::Off);
        CHECK(!st.tier_rejected[static_cast<uint8_t>(ERayTracingQualityTier::Medium)]);

        // Re-enable Auto (-1) -> resumes immediately at Medium
        in.quality_override = -1;
        CHECK_EQ(SelectRayTracingBudgetAdaptive(in, now_s + 0.005, st).tier, ERayTracingQualityTier::Medium);

        // Disable via r.RayTracing = 0 -> immediate Off, re-enable -> immediate Medium
        in.rt_cvar_mode = 0;
        CHECK_EQ(SelectRayTracingBudgetAdaptive(in, now_s + 0.006, st).tier, ERayTracingQualityTier::Off);
        in.rt_cvar_mode = 1;
        CHECK_EQ(SelectRayTracingBudgetAdaptive(in, now_s + 0.007, st).tier, ERayTracingQualityTier::Medium);
    }

    // 5. DedicatedHardware 3-tier ladder: High -> Medium -> Low under overload, then Low -> Medium -> High on recovery
    {
        GpuRtQualityControllerState st{};
        GpuRtBudgetInput in{};
        in.caps = MakeCaps(ERayTracingAccelerationTier::DedicatedHardware);
        in.rt_cvar_mode = 1;
        in.quality_override = -1;
        in.render_width = 1920u;
        in.render_height = 1080u;
        in.target_frame_ms = 8.0;

        double now_s = 300.0;
        // Starts at High
        auto b0 = SelectRayTracingBudgetAdaptive(in, now_s, st);
        CHECK_EQ(b0.tier, ERayTracingQualityTier::High);

        // Overload High (10.5 ms > 8.0*1.10) -> demotes to Medium
        for (int f = 0; f < 8; ++f) {
            now_s += 0.0166;
            in.measured_gpu_ms = 10.5;
            b0 = SelectRayTracingBudgetAdaptive(in, now_s, st);
        }
        CHECK_EQ(b0.tier, ERayTracingQualityTier::Medium);

        // Still overloaded at Medium (10.5 ms > 8.0*1.15) -> demotes to Low
        for (int f = 0; f < 8; ++f) {
            now_s += 0.0166;
            in.measured_gpu_ms = 10.5;
            b0 = SelectRayTracingBudgetAdaptive(in, now_s, st);
        }
        CHECK_EQ(b0.tier, ERayTracingQualityTier::Low);

        // Huge headroom recovery (1.2 ms) across cooldown + sustained frames -> promotes Low -> Medium -> High
        for (int f = 0; f < 40; ++f) {
            now_s += 0.2;
            in.measured_gpu_ms = 1.2;
            b0 = SelectRayTracingBudgetAdaptive(in, now_s, st);
        }
        CHECK_EQ(b0.tier, ERayTracingQualityTier::High);
    }
}

// Live Apple Silicon Metal 3 1920x1080 MCP reproduction of Issue #114 minimal scene
OOO_TEST(Issue114_Metal3StationaryBoundaryNoOscillationAndControlRecovery) {
#if !defined(__APPLE__)
    OOO_SKIP_TEST("Issue114_Metal3StationaryBoundaryNoOscillationAndControlRecovery: Metal 3 host required");
#else
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 1920;
    cfg.height = 1080;
    if (!srv.Initialize(cfg) || !srv.GetRenderer() || !srv.GetRenderer()->Device() ||
        srv.GetRenderer()->Device()->BackendType() != RHIBackendType::Metal3) {
        srv.Shutdown();
        OOO_SKIP_TEST("Issue114_Metal3StationaryBoundaryNoOscillationAndControlRecovery: live Metal 3 device unavailable");
    }
    CHECK(InitMcp114(srv));

    int req_id = 10;
    // Exact minimal scene from Issue #114
    CHECK(CallMcp114(srv, ++req_id, "actor_spawn",
                     R"({"kind":"static_mesh","shape":"sphere","location":[0,0,285],"size_cm":94,"roughness":0.26,"metallic":0.35,"color":[0.41,0.22,0.08,1.0]})") != nullptr);
    CHECK(CallMcp114(srv, ++req_id, "camera_set_view",
                     R"({"location":[-180,0,285],"look_at":[0,0,285],"fov_deg":40,"exposure":0,"bloom":0,"vignette":0})") != nullptr);
    CHECK(CallMcp114(srv, ++req_id, "console_set_cvar", R"({"name":"r.RayTracing","int_val":1})") != nullptr);
    CHECK(CallMcp114(srv, ++req_id, "console_set_cvar", R"({"name":"r.RayTracing.TargetFrameMs","float_val":16.6})") != nullptr);

    auto getRtObj = [&]() -> TSharedPtr<FJsonObject> {
        auto intr = CallMcp114(srv, ++req_id, "introspect_runtime", "{}");
        if (!intr) return nullptr;
        const TSharedPtr<FJsonObject>* rhi = nullptr;
        const TSharedPtr<FJsonObject>* rt = nullptr;
        if (!intr->TryGetObjectField(TEXT("rhi"), rhi) || !rhi || !(*rhi)) return nullptr;
        if (!(*rhi)->TryGetObjectField(TEXT("ray_tracing"), rt) || !rt || !(*rt)) return nullptr;
        return *rt;
    };

    // 1. Verify immediate explicit overrides: 1 (low), 2 (medium), 3 (high), 0 (off), -1 (auto)
    const bool has_dedicated_hw = srv.GetRenderer()->Device()->GetRayTracingCapabilities().HasDedicatedAcceleration();
    const char* max_auto_tier_str = has_dedicated_hw ? "high" : "medium";
    auto tierRank = [](const std::string& t) -> int {
        if (t == "low") return 1;
        if (t == "medium") return 2;
        if (t == "high") return 3;
        return 0;
    };
    const int max_auto_rank = tierRank(max_auto_tier_str);
    const uint64_t max_expected_demotes = has_dedicated_hw ? 2u : 1u;

    double low_steady_ms = 0.0;
    double med_steady_ms = 0.0;
    {
        struct OverrideExpect { int q; const char* tier; int w; int h; };
        const OverrideExpect seq[] = {
            {1, "low",    480, 270},
            {2, "medium", 960, 540},
            {3, "high",   960, 540},
            {0, "off",      0,   0},
            {-1, max_auto_tier_str, 960, 540}
        };
        for (const auto& s : seq) {
            CHECK(CallMcp114(srv, ++req_id, "console_set_cvar",
                             "{\"name\":\"r.RayTracing.Quality\",\"int_val\":" + std::to_string(s.q) + "}") != nullptr);
            auto bm = CallMcp114(srv, ++req_id, "render_hardware_benchmark", R"({"frames":4,"warmup_frames":2})");
            CHECK(bm != nullptr);
            double avg_gpu = 0.0;
            bm->TryGetNumberField(TEXT("avg_gpu_ms"), avg_gpu);
            if (s.q == 1) low_steady_ms = avg_gpu;
            if (s.q == 2) med_steady_ms = avg_gpu;

            auto rt = getRtObj();
            CHECK(rt != nullptr);
            FString tier;
            double iw = -1.0, ih = -1.0;
            CHECK(rt->TryGetStringField(TEXT("quality_tier"), tier));
            CHECK(rt->TryGetNumberField(TEXT("internal_width"), iw));
            CHECK(rt->TryGetNumberField(TEXT("internal_height"), ih));
            CHECK_EQ(tier.Std(), std::string(s.tier));
            CHECK_EQ(static_cast<int>(iw), s.w);
            CHECK_EQ(static_cast<int>(ih), s.h);
        }
    }

    // 2. Measure live settled Medium smoothed GPU time, then pick a stress target strictly below Medium / 1.15
    // so live Metal 3 is guaranteed to demote Medium -> Low and prove ZERO oscillation across 32 iterations!
    auto rt_pre = getRtObj();
    CHECK(rt_pre != nullptr);
    double med_smoothed_ms = 0.0;
    rt_pre->TryGetNumberField(TEXT("measured_gpu_ms"), med_smoothed_ms);
    const double ref_med_ms = (med_smoothed_ms > 0.5) ? med_smoothed_ms : med_steady_ms;
    const double stress_target_ms = std::max(1.0, ref_med_ms * 0.72);

    CHECK(CallMcp114(srv, ++req_id, "console_set_cvar",
                     "{\"name\":\"r.RayTracing.TargetFrameMs\",\"float_val\":" + std::to_string(stress_target_ms) + "}") != nullptr);

    auto rt_before = getRtObj();
    CHECK(rt_before != nullptr);
    double auto_tr_before = 0.0, resize_before = 0.0;
    CHECK(rt_before->TryGetNumberField(TEXT("auto_transition_count"), auto_tr_before));
    CHECK(rt_before->TryGetNumberField(TEXT("grid_resize_count"), resize_before));

    int min_tier_rank = max_auto_rank;
    int oscillations_after_demote = 0;
    std::string final_stress_tier;
    std::string final_stress_reason;
    for (int iter = 0; iter < 32; ++iter) {
        CHECK(CallMcp114(srv, ++req_id, "render_hardware_benchmark", R"({"frames":2,"warmup_frames":0})") != nullptr);
        auto rt = getRtObj();
        CHECK(rt != nullptr);
        FString tier, reason;
        CHECK(rt->TryGetStringField(TEXT("quality_tier"), tier));
        CHECK(rt->TryGetStringField(TEXT("quality_reason"), reason));
        const int rk = tierRank(tier.Std());
        if (rk < min_tier_rank) min_tier_rank = rk;
        else if (rk > min_tier_rank) oscillations_after_demote++;
        final_stress_tier = tier.Std();
        final_stress_reason = reason.Std();
    }

    auto rt_after_stress = getRtObj();
    CHECK(rt_after_stress != nullptr);
    double auto_tr_after_stress = 0.0, resize_after_stress = 0.0, rej_cost_after_stress = 0.0;
    CHECK(rt_after_stress->TryGetNumberField(TEXT("auto_transition_count"), auto_tr_after_stress));
    CHECK(rt_after_stress->TryGetNumberField(TEXT("grid_resize_count"), resize_after_stress));
    CHECK(rt_after_stress->TryGetNumberField(TEXT("rejected_higher_tier_cost_ms"), rej_cost_after_stress));

    const uint64_t stress_auto_delta = static_cast<uint64_t>(auto_tr_after_stress - auto_tr_before);
    const uint64_t stress_resize_delta = static_cast<uint64_t>(resize_after_stress - resize_before);

    std::printf("  [Issue114 Metal3 1920x1080] low=%.2fms med=%.2fms(ema=%.2fms) target=%.2fms -> final=%s (%s) rej=%.2fms auto_tr=%llu resizes=%llu osc=%d\n",
                low_steady_ms, med_steady_ms, med_smoothed_ms, stress_target_ms,
                final_stress_tier.c_str(), final_stress_reason.c_str(), rej_cost_after_stress,
                static_cast<unsigned long long>(stress_auto_delta),
                static_cast<unsigned long long>(stress_resize_delta),
                oscillations_after_demote);

    if (ref_med_ms > 1.20) {
        CHECK(min_tier_rank < max_auto_rank);
        CHECK_EQ(tierRank(final_stress_tier), min_tier_rank);
        CHECK(stress_auto_delta >= 1u && stress_auto_delta <= max_expected_demotes);
        if (final_stress_tier == "low") {
            CHECK_EQ(stress_resize_delta, 1u);
        } else {
            CHECK_EQ(stress_resize_delta, 0u);
        }
        CHECK(rej_cost_after_stress > stress_target_ms);
    }
    CHECK_EQ(oscillations_after_demote, 0);
    CHECK(stress_auto_delta <= max_expected_demotes);
    CHECK(stress_resize_delta <= 1u);

    // 3. Control at 16.6 ms: must promote back up once sustained headroom is observed and stay rock-solid!
    CHECK(CallMcp114(srv, ++req_id, "console_set_cvar", R"({"name":"r.RayTracing.TargetFrameMs","float_val":16.6})") != nullptr);
    for (int iter = 0; iter < 12; ++iter) {
        CHECK(CallMcp114(srv, ++req_id, "render_hardware_benchmark", R"({"frames":2,"warmup_frames":0})") != nullptr);
    }
    auto rt_ctrl = getRtObj();
    CHECK(rt_ctrl != nullptr);
    FString ctrl_tier;
    double ctrl_auto_tr = 0.0;
    CHECK(rt_ctrl->TryGetStringField(TEXT("quality_tier"), ctrl_tier));
    CHECK(rt_ctrl->TryGetNumberField(TEXT("auto_transition_count"), ctrl_auto_tr));
    if (!has_dedicated_hw) {
        CHECK_EQ(ctrl_tier.Std(), std::string("medium"));
    } else {
        CHECK(tierRank(ctrl_tier.Std()) >= 2);
        if (min_tier_rank < max_auto_rank) {
            CHECK(tierRank(ctrl_tier.Std()) > min_tier_rank);
        }
    }

    // Confirm profiler_pass_breakdown also exposes the transition & churn counters
    auto pbd = CallMcp114(srv, ++req_id, "profiler_pass_breakdown", R"({"render_fresh_frame":false})");
    CHECK(pbd != nullptr);
    const TSharedPtr<FJsonObject>* pbd_rt = nullptr;
    CHECK(pbd->TryGetObjectField(TEXT("ray_tracing"), pbd_rt) && pbd_rt && *pbd_rt);
    double pbd_auto_tr = -1.0, pbd_resizes = -1.0;
    FString pbd_last_reason;
    CHECK((*pbd_rt)->TryGetNumberField(TEXT("auto_transition_count"), pbd_auto_tr));
    CHECK((*pbd_rt)->TryGetNumberField(TEXT("grid_resize_count"), pbd_resizes));
    CHECK((*pbd_rt)->TryGetStringField(TEXT("last_transition_reason"), pbd_last_reason));
    CHECK(pbd_auto_tr == ctrl_auto_tr);
    CHECK(!pbd_last_reason.IsEmpty());

    srv.Shutdown();
#endif
}
