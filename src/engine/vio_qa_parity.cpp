#include "ooovio/vio_qa_parity.h"
#include "ooovio/telemetry.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace ooovio {

bool ParseCompositionLightingJson(const std::string& json_text, FVioCompositionLightingMetrics& out) {
    out = FVioCompositionLightingMetrics{};
    if (json_text.empty()) return false;

    TSharedPtr<FJsonObject> obj;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(json_text)), obj) || !obj.IsValid()) {
        return false;
    }

    bool ok = false;
    if (!obj->TryGetBoolField(TEXT("ok"), ok) || !ok) return false;

    FString str;
    double num = 0.0;
    if (obj->TryGetStringField(TEXT("backend"), str)) out.backend = str.Std();
    if (obj->TryGetStringField(TEXT("device_name"), str)) out.device_name = str.Std();
    if (obj->TryGetNumberField(TEXT("width"), num)) out.width = static_cast<int>(std::llround(num));
    if (obj->TryGetNumberField(TEXT("height"), num)) out.height = static_cast<int>(std::llround(num));
    if (obj->TryGetNumberField(TEXT("mean_luminance"), num)) out.mean_luminance = num;
    if (obj->TryGetNumberField(TEXT("luma_stddev"), num)) out.luma_stddev = num;
    if (obj->TryGetNumberField(TEXT("michelson_contrast"), num)) out.michelson_contrast = num;
    if (obj->TryGetNumberField(TEXT("total_world_actors"), num)) out.total_world_actors = static_cast<int>(std::llround(num));
    if (obj->TryGetNumberField(TEXT("visible_actors_framed"), num)) out.visible_actors_framed = static_cast<int>(std::llround(num));
    if (obj->TryGetStringField(TEXT("recommendation"), str)) out.recommendation = str.Std();
    if (obj->TryGetStringField(TEXT("frame_blake3"), str)) out.frame_blake3 = str.Std();

    const TSharedPtr<FJsonObject>* hist = nullptr;
    if (obj->TryGetObjectField(TEXT("exposure_histogram"), hist) && hist && hist->IsValid()) {
        if ((*hist)->TryGetNumberField(TEXT("underexposed_pct"), num)) out.underexposed_pct = num;
        if ((*hist)->TryGetNumberField(TEXT("midtone_pct"), num)) out.midtone_pct = num;
        if ((*hist)->TryGetNumberField(TEXT("highlight_clipped_pct"), num)) out.highlight_clipped_pct = num;
    }

    const TArray<TSharedPtr<FJsonValue>>* framing = nullptr;
    if (obj->TryGetArrayField(TEXT("actor_framing"), framing) && framing) {
        for (int32 i = 0; i < framing->Num(); ++i) {
            const TSharedPtr<FJsonObject> entry = (*framing)[i].IsValid() ? (*framing)[i]->AsObject() : nullptr;
            if (!entry.IsValid()) continue;
            FString aid_str;
            double cov = 0.0;
            if (entry->TryGetStringField(TEXT("actor_id"), aid_str) &&
                entry->TryGetNumberField(TEXT("screen_coverage_pct"), cov)) {
                Uuid7 aid;
                if (Uuid7::FromString(aid_str.Std(), aid) && aid.IsValid()) {
                    out.actor_coverage_by_id[aid] = cov;
                }
            }
        }
    }
    return out.width > 0 && out.height > 0;
}

bool ParseQaSwarmJson(const std::string& json_text, FVioQaSwarmMetrics& out) {
    out = FVioQaSwarmMetrics{};
    if (json_text.empty()) return false;

    TSharedPtr<FJsonObject> obj;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(json_text)), obj) || !obj.IsValid()) {
        return false;
    }

    bool ok = false;
    if (!obj->TryGetBoolField(TEXT("ok"), ok) || !ok) return false;

    FString str;
    double num = 0.0;
    if (obj->TryGetStringField(TEXT("backend"), str)) out.backend = str.Std();
    if (obj->TryGetStringField(TEXT("batch_id"), str)) {
        Uuid7 bid;
        if (Uuid7::FromString(str.Std(), bid)) out.batch_id = bid;
    }
    if (obj->TryGetNumberField(TEXT("worlds_run"), num)) out.worlds_run = static_cast<int>(std::llround(num));
    if (obj->TryGetNumberField(TEXT("steps_per_world"), num)) out.steps_per_world = static_cast<int>(std::llround(num));
    if (obj->TryGetNumberField(TEXT("passed"), num)) out.passed = static_cast<int>(std::llround(num));
    if (obj->TryGetNumberField(TEXT("failed"), num)) out.failed = static_cast<int>(std::llround(num));
    if (obj->TryGetStringField(TEXT("swarm_hash"), str)) out.swarm_hash = str.Std();
    if (obj->TryGetStringField(TEXT("failure_reason"), str)) out.failure_reason = str.Std();

    const TArray<TSharedPtr<FJsonValue>>* wh = nullptr;
    if (obj->TryGetArrayField(TEXT("world_hashes"), wh) && wh) {
        out.world_hashes.reserve(static_cast<size_t>(wh->Num()));
        for (int32 i = 0; i < wh->Num(); ++i) {
            if ((*wh)[i].IsValid()) {
                out.world_hashes.push_back((*wh)[i]->AsString().Std());
            }
        }
    }
    return out.worlds_run > 0;
}

double ComputeRgbaSsim(const uint8_t* rgba_a, const uint8_t* rgba_b, int width, int height) {
    if (!rgba_a || !rgba_b || width <= 0 || height <= 0) return 0.0;
    const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
    double mu_a = 0.0;
    double mu_b = 0.0;
    std::vector<double> la(n);
    std::vector<double> lb(n);
    for (size_t i = 0; i < n; ++i) {
        la[i] = 0.299 * rgba_a[i * 4u + 0u] + 0.587 * rgba_a[i * 4u + 1u] + 0.114 * rgba_a[i * 4u + 2u];
        lb[i] = 0.299 * rgba_b[i * 4u + 0u] + 0.587 * rgba_b[i * 4u + 1u] + 0.114 * rgba_b[i * 4u + 2u];
        mu_a += la[i];
        mu_b += lb[i];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    mu_a *= inv_n;
    mu_b *= inv_n;

    double va = 0.0;
    double vb = 0.0;
    double cov = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double da = la[i] - mu_a;
        const double db = lb[i] - mu_b;
        va += da * da;
        vb += db * db;
        cov += da * db;
    }
    va *= inv_n;
    vb *= inv_n;
    cov *= inv_n;

    const double c1 = (0.01 * 255.0) * (0.01 * 255.0);
    const double c2 = (0.03 * 255.0) * (0.03 * 255.0);
    const double denom = (mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2);
    if (denom <= 1e-12) return 1.0;
    return ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / denom;
}

FVioCrossBackendDiffReport CompareCrossBackendQaReports(
    const FVioCompositionLightingMetrics& baseline_comp,
    const FVioCompositionLightingMetrics& candidate_comp,
    const FVioQaSwarmMetrics& baseline_swarm,
    const FVioQaSwarmMetrics& candidate_swarm,
    double image_ssim,
    const FVioCrossBackendDiffThresholds& thresholds) {
    FVioCrossBackendDiffReport rep;
    rep.baseline_backend = !baseline_comp.backend.empty() ? baseline_comp.backend : baseline_swarm.backend;
    rep.candidate_backend = !candidate_comp.backend.empty() ? candidate_comp.backend : candidate_swarm.backend;
    rep.image_ssim = image_ssim;

    if (baseline_comp.width > 0 && candidate_comp.width > 0 &&
        (baseline_comp.width != candidate_comp.width || baseline_comp.height != candidate_comp.height)) {
        std::ostringstream ss;
        ss << "resolution_mismatch: baseline=" << baseline_comp.width << "x" << baseline_comp.height
           << " candidate=" << candidate_comp.width << "x" << candidate_comp.height;
        rep.regressions.push_back(ss.str());
    }

    if (image_ssim >= 0.0 && image_ssim < thresholds.min_ssim) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4)
           << "ssim_regression: actual=" << image_ssim << " < min=" << thresholds.min_ssim;
        rep.regressions.push_back(ss.str());
    }

    rep.luma_delta = std::fabs(candidate_comp.mean_luminance - baseline_comp.mean_luminance);
    if (rep.luma_delta > thresholds.max_luma_delta) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4)
           << "mean_luminance_drift: delta=" << rep.luma_delta << " > max=" << thresholds.max_luma_delta;
        rep.regressions.push_back(ss.str());
    }

    rep.stddev_delta = std::fabs(candidate_comp.luma_stddev - baseline_comp.luma_stddev);
    if (rep.stddev_delta > thresholds.max_stddev_delta) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4)
           << "luma_stddev_drift: delta=" << rep.stddev_delta << " > max=" << thresholds.max_stddev_delta;
        rep.regressions.push_back(ss.str());
    }

    rep.contrast_delta = std::fabs(candidate_comp.michelson_contrast - baseline_comp.michelson_contrast);
    if (rep.contrast_delta > thresholds.max_contrast_delta) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4)
           << "michelson_contrast_drift: delta=" << rep.contrast_delta << " > max=" << thresholds.max_contrast_delta;
        rep.regressions.push_back(ss.str());
    }

    const double d_under = std::fabs(candidate_comp.underexposed_pct - baseline_comp.underexposed_pct);
    const double d_mid = std::fabs(candidate_comp.midtone_pct - baseline_comp.midtone_pct);
    const double d_over = std::fabs(candidate_comp.highlight_clipped_pct - baseline_comp.highlight_clipped_pct);
    rep.max_histogram_delta = std::max({d_under, d_mid, d_over});
    if (rep.max_histogram_delta > thresholds.max_histogram_pct_delta) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(2)
           << "exposure_histogram_drift: max_delta_pct=" << rep.max_histogram_delta
           << " > max=" << thresholds.max_histogram_pct_delta;
        rep.regressions.push_back(ss.str());
    }

    rep.visible_actor_delta = std::abs(candidate_comp.visible_actors_framed - baseline_comp.visible_actors_framed);
    if (rep.visible_actor_delta > thresholds.max_visible_actor_delta) {
        std::ostringstream ss;
        ss << "visible_actor_framing_drift: delta=" << rep.visible_actor_delta
           << " > max=" << thresholds.max_visible_actor_delta;
        rep.regressions.push_back(ss.str());
    }

    if (thresholds.require_zero_swarm_failures && candidate_swarm.failed > 0) {
        std::ostringstream ss;
        ss << "qa_swarm_failures: failed=" << candidate_swarm.failed;
        if (!candidate_swarm.failure_reason.empty()) {
            ss << " reason=" << candidate_swarm.failure_reason;
        }
        rep.regressions.push_back(ss.str());
    }

    if (baseline_swarm.worlds_run > 0 && candidate_swarm.worlds_run > 0 &&
        baseline_swarm.worlds_run != candidate_swarm.worlds_run) {
        std::ostringstream ss;
        ss << "qa_swarm_world_count_mismatch: baseline=" << baseline_swarm.worlds_run
           << " candidate=" << candidate_swarm.worlds_run;
        rep.regressions.push_back(ss.str());
    }

    const bool both_hashes = !baseline_swarm.swarm_hash.empty() && !candidate_swarm.swarm_hash.empty();
    rep.swarm_hash_matched = both_hashes ? (baseline_swarm.swarm_hash == candidate_swarm.swarm_hash) : true;
    if (thresholds.require_swarm_hash_match && both_hashes && !rep.swarm_hash_matched) {
        rep.regressions.push_back("qa_swarm_determinism_mismatch: swarm_hash diverged across backends");
    }

    rep.passed = rep.regressions.empty();
    return rep;
}

std::string FVioCrossBackendDiffReport::ToJson() const {
    std::ostringstream ss;
    ss << "{\"report_id\":\"" << report_id.ToString() << "\""
       << ",\"passed\":" << (passed ? "true" : "false")
       << ",\"baseline_backend\":\"" << Telemetry::EscapeJson(baseline_backend) << "\""
       << ",\"candidate_backend\":\"" << Telemetry::EscapeJson(candidate_backend) << "\""
       << ",\"image_ssim\":" << image_ssim
       << ",\"luma_delta\":" << luma_delta
       << ",\"stddev_delta\":" << stddev_delta
       << ",\"contrast_delta\":" << contrast_delta
       << ",\"max_histogram_delta\":" << max_histogram_delta
       << ",\"visible_actor_delta\":" << visible_actor_delta
       << ",\"swarm_hash_matched\":" << (swarm_hash_matched ? "true" : "false")
       << ",\"regressions\":[";
    for (size_t i = 0; i < regressions.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "\"" << Telemetry::EscapeJson(regressions[i]) << "\"";
    }
    ss << "]}";
    return ss.str();
}

} // namespace ooovio
