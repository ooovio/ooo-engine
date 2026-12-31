#include "test_framework.h"

#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ue/Engine/World.h"

#include <cstdint>
#include <string>
#include <vector>

// ============================================================================
// Issue #12: Bare-Metal Apple Silicon Metal 3 CI Lane & Explicit SKIP Coverage
// ============================================================================

OOOVIO_TEST(Metal3CiLane_BareMetalHardwareAndRenderSmoke) {
#if !defined(__APPLE__)
    const ooovio::GpuDeviceCapabilitySummary probe = ooovio::ProbeMetalDeviceCapabilities();
    CHECK(!probe.available);
    CHECK(!probe.supports_metal3);
    OOOVIO_SKIP_TEST("macOS Metal 3 bare-metal check only applies on Apple platforms");
#else
    const ooovio::GpuDeviceCapabilitySummary probe = ooovio::ProbeMetalDeviceCapabilities();
    if (!probe.available) {
        OOOVIO_SKIP_TEST("Metal device unavailable in current execution environment");
    }
    if (probe.is_paravirtual) {
        OOOVIO_SKIP_TEST("Apple Paravirtual VM GPU detected (" + probe.device_name + ")");
    }
    if (!probe.supports_metal3) {
        OOOVIO_SKIP_TEST("Metal 3 GPU family unsupported (" + probe.device_name + ")");
    }

    CHECK(!probe.device_name.empty());
    CHECK_EQ(probe.backend_name, std::string("Metal 3"));
    CHECK(probe.supports_indirect_draw);
    CHECK(probe.supports_visibility_buffer);

    ooovio::Renderer renderer;
    const bool init_ok = renderer.Initialize(256, 144, true, nullptr);
    CHECK(init_ok);
    if (!init_ok || !renderer.Device()) {
        return;
    }

    const ooovio::GpuDeviceCapabilitySummary cap = renderer.Device()->GetCapabilitySummary();
    CHECK(cap.available);
    CHECK(!cap.is_paravirtual);
    CHECK(cap.supports_metal3);
    CHECK_EQ(cap.backend_name, std::string("Metal 3"));
    CHECK_EQ(cap.device_name, probe.device_name);
    CHECK(cap.supports_indirect_draw);
    CHECK(cap.supports_visibility_buffer);

    UWorld* world = NewObject<UWorld>();
    ooovio::FrameMetrics metrics{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, metrics));

    std::vector<uint8_t> rgba;
    int out_w = 0;
    int out_h = 0;
    CHECK(renderer.Device()->ReadbackColorRGBA8(rgba, out_w, out_h));
    CHECK_EQ(out_w, 256);
    CHECK_EQ(out_h, 144);
    CHECK_EQ(rgba.size(), static_cast<size_t>(256u * 144u * 4u));
#endif
}

OOOVIO_TEST(Metal3CiLane_ExplicitSkipJsonReporting) {
    // Verify that tests skipped due to paravirtual/missing GPU emit explicit SKIP
    // outcomes with skip_reason in JSON output rather than silently reporting PASS.
    std::vector<ooovio_test::TestCase> synthetic;
    synthetic.push_back({
        "Synthetic_CpuBaseline",
        "unit",
        []() { CHECK_EQ(2 + 2, 4); },
    });
    synthetic.push_back({
        "Synthetic_ParavirtualMetalSkip",
        "gpu",
        []() { OOOVIO_SKIP_TEST("Apple Paravirtual VM GPU detected"); },
    });

    ooovio_test::TestRunOptions opts{};
    opts.quiet = true;
    ooovio_test::TestRunSummary summary{};
    const int rc = ooovio_test::RunRegisteredTests(synthetic, opts, &summary);
    CHECK_EQ(rc, 0);
    CHECK_EQ(summary.matched, 2);
    CHECK_EQ(summary.passed, 1);
    CHECK_EQ(summary.skipped, 1);
    CHECK_EQ(summary.failed, 0);
    CHECK(!summary.unmatched_filter);

    const std::string json = ooovio_test::FormatTestRunJson(summary);
    CHECK(json.find("\"outcome\":\"PASS\"") != std::string::npos);
    CHECK(json.find("\"outcome\":\"SKIP\"") != std::string::npos);
    CHECK(json.find("Apple Paravirtual VM GPU detected") != std::string::npos);
}
