#pragma once

#include "ooovio/uuid7.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooovio {

struct FVioCompositionLightingMetrics {
    std::string backend;
    std::string device_name;
    int width = 0;
    int height = 0;
    double mean_luminance = 0.0;
    double luma_stddev = 0.0;
    double michelson_contrast = 0.0;
    double underexposed_pct = 0.0;
    double midtone_pct = 0.0;
    double highlight_clipped_pct = 0.0;
    int total_world_actors = 0;
    int visible_actors_framed = 0;
    std::string recommendation;
    std::string frame_blake3;
    std::unordered_map<Uuid7, double> actor_coverage_by_id;
};

struct FVioQaSwarmMetrics {
    std::string backend;
    Uuid7 batch_id;
    int worlds_run = 0;
    int steps_per_world = 0;
    int passed = 0;
    int failed = 0;
    std::string swarm_hash;
    std::string failure_reason;
    std::vector<std::string> world_hashes;
};

struct FVioCrossBackendDiffThresholds {
    double max_luma_delta = 0.08;
    double max_stddev_delta = 0.08;
    double max_contrast_delta = 0.12;
    double max_histogram_pct_delta = 8.0;
    double min_ssim = 0.92;
    int max_visible_actor_delta = 2;
    bool require_zero_swarm_failures = true;
    bool require_swarm_hash_match = true;
};

struct FVioCrossBackendDiffReport {
    Uuid7 report_id;
    bool passed = false;
    std::string baseline_backend;
    std::string candidate_backend;
    double image_ssim = -1.0;
    double luma_delta = 0.0;
    double stddev_delta = 0.0;
    double contrast_delta = 0.0;
    double max_histogram_delta = 0.0;
    int visible_actor_delta = 0;
    bool swarm_hash_matched = false;
    std::vector<std::string> regressions;

    FVioCrossBackendDiffReport() : report_id(Uuid7::New()) {}

    std::string ToJson() const;
};

bool ParseCompositionLightingJson(const std::string& json_text, FVioCompositionLightingMetrics& out);
bool ParseQaSwarmJson(const std::string& json_text, FVioQaSwarmMetrics& out);

// Exact BT.601 luminance SSIM matching engine visual assertions.
double ComputeRgbaSsim(const uint8_t* rgba_a, const uint8_t* rgba_b, int width, int height);

// Compare two cross-backend MCP QA swarm + composition/lighting captures and report regressions.
// Pass image_ssim < 0.0 to skip image SSIM gating when comparing headless metrics only.
FVioCrossBackendDiffReport CompareCrossBackendQaReports(
    const FVioCompositionLightingMetrics& baseline_comp,
    const FVioCompositionLightingMetrics& candidate_comp,
    const FVioQaSwarmMetrics& baseline_swarm,
    const FVioQaSwarmMetrics& candidate_swarm,
    double image_ssim = -1.0,
    const FVioCrossBackendDiffThresholds& thresholds = {});

} // namespace ooovio
