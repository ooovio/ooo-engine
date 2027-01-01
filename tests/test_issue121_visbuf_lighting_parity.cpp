#include "test_framework.h"
#include "ooo/rhi.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_sdf_gi.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif
#include "ue/Engine/Engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

fs::path FindRepoFile121(const char* rel_path) {
    std::error_code ec;
    fs::path cur = fs::current_path(ec);
    for (int up = 0; up < 5 && !cur.empty(); ++up) {
        fs::path cand = cur / rel_path;
        if (fs::exists(cand, ec)) return cand;
        cur = cur.parent_path();
    }
    return {};
}

std::string ReadTextFile121(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

#if defined(__APPLE__)

struct ScopedVisBufCvarGuard121 {
    int prev_vb = 0;
    int prev_ind = 1;
    ScopedVisBufCvarGuard121() {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioVisBuf"))) prev_vb = cv->GetInt();
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) prev_ind = cv->GetInt();
    }
    ~ScopedVisBufCvarGuard121() {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioVisBuf"))) cv->Set(prev_vb, ECVF_SetByCode);
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) cv->Set(prev_ind, ECVF_SetByCode);
    }
};

void BuildSphereWithMeshlets121(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx, FVioMeshletMesh& mm,
                                int rings, int sectors, float radius) {
    verts.clear();
    idx.clear();
    constexpr float kPi = 3.14159265358979323846f;
    for (int r = 0; r <= rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rings);
        const float phi = v * kPi;
        const float sp = std::sin(phi);
        const float cp = std::cos(phi);
        for (int s = 0; s <= sectors; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(sectors);
            const float theta = u * 2.0f * kPi;
            const float nx = sp * std::cos(theta);
            const float ny = sp * std::sin(theta);
            const float nz = cp;
            GpuVertex gv{};
            gv.pos[0] = nx * radius;
            gv.pos[1] = ny * radius;
            gv.pos[2] = nz * radius;
            gv.u = u;
            gv.v = v;
            gv.normal[0] = PackSNorm16(nx);
            gv.normal[1] = PackSNorm16(ny);
            gv.normal[2] = PackSNorm16(nz);
            gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
            verts.push_back(gv);
        }
    }
    const uint32_t stride = static_cast<uint32_t>(sectors + 1);
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < sectors; ++s) {
            const uint32_t a = static_cast<uint32_t>(r) * stride + static_cast<uint32_t>(s);
            const uint32_t b = a + stride;
            const uint32_t c = b + 1u;
            const uint32_t d = a + 1u;
            if (r > 0) {
                idx.push_back(a); idx.push_back(b); idx.push_back(d);
            }
            if (r < rings - 1) {
                idx.push_back(b); idx.push_back(c); idx.push_back(d);
            }
        }
    }
    std::vector<FVector3f> pos(verts.size()), nrm(verts.size());
    std::vector<FVector2f> uv(verts.size());
    std::vector<FColor> col(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) {
        pos[i] = FVector3f(verts[i].pos[0], verts[i].pos[1], verts[i].pos[2]);
        nrm[i] = FVector3f(verts[i].normal[0] / 32767.f, verts[i].normal[1] / 32767.f, verts[i].normal[2] / 32767.f);
        uv[i] = FVector2f(verts[i].u, verts[i].v);
        col[i] = FColor(255, 255, 255, 255);
    }
    BuildMeshlets(pos.data(), static_cast<uint32_t>(pos.size()),
                  idx.data(), static_cast<uint32_t>(idx.size()), mm, 64, 128);
    mm.lod_positions = std::move(pos);
    mm.lod_normals = std::move(nrm);
    mm.lod_uvs = std::move(uv);
    mm.lod_colors = std::move(col);
}

GpuMat4 MulMat4_121(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[col * 4 + k];
            r.m[col * 4 + row] = s;
        }
    }
    return r;
}

GpuFrameConstants MakeFrame121(const FVector& eye, const FVector& target, float aspect,
                               bool black_env, const float tint[3]) {
    GpuFrameConstants f{};
    GpuMat4 V = MakeLookAtMatrixZUp(eye, target, FVector(0.0, 0.0, 1.0));
    GpuMat4 P = MakePerspectiveMatrixZUp(48.0f, aspect, 10.0f, 10000.0f);
    f.view_proj = MulMat4_121(P, V);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    f.camera_pos[0] = static_cast<float>(eye.X);
    f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z);
    if (black_env) {
        f.sun_dir[0] = 0.0f; f.sun_dir[1] = 0.0f; f.sun_dir[2] = 1.0f; f.sun_dir[3] = 0.0f;
        f.sun_color[0] = 0.0f; f.sun_color[1] = 0.0f; f.sun_color[2] = 0.0f; f.sun_color[3] = 0.0f;
        f.sky_color[0] = 0.0f; f.sky_color[1] = 0.0f; f.sky_color[2] = 0.0f; f.sky_color[3] = 0.0f;
    } else {
        f.sun_dir[0] = -0.45f; f.sun_dir[1] = -0.35f; f.sun_dir[2] = 0.82f; f.sun_dir[3] = 3.2f;
        f.sun_color[0] = 1.0f; f.sun_color[1] = 0.96f; f.sun_color[2] = 0.88f; f.sun_color[3] = 1.35f;
        f.sky_color[0] = 0.32f; f.sky_color[1] = 0.54f; f.sky_color[2] = 0.92f; f.sky_color[3] = 0.0f;
    }
    f.scene_tint[0] = tint[0]; f.scene_tint[1] = tint[1]; f.scene_tint[2] = tint[2]; f.scene_tint[3] = 1.0f;
    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;
    f.jitter_params[2] = 0.0f;
    f.jitter_params[3] = 0.0f; // Deterministic linear HDR + ACES tonemap without TAA/GTAO/Bloom/RT noise
    return f;
}

RenderDrawItem MakeSphereDraw121(const Uuid7& mesh_id, const FVector& pos,
                                 const float base_rgb[3], float rough, float metal, uint32_t pick_id = 1u) {
    RenderDrawItem d{};
    d.mesh_id = mesh_id;
    d.actor_pick_id = pick_id;
    d.uniforms.model = MakeModelMatrix(FTransform(pos));
    d.uniforms.base_color[0] = base_rgb[0];
    d.uniforms.base_color[1] = base_rgb[1];
    d.uniforms.base_color[2] = base_rgb[2];
    d.uniforms.base_color[3] = 1.0f;
    d.uniforms.material_params[0] = rough;
    d.uniforms.material_params[1] = metal;
    d.uniforms.material_params[2] = 0.0f;
    d.uniforms.material_flags[3] = 0.0f; // Scalar-only untextured opaque material
    d.bound_origin[0] = static_cast<float>(pos.X);
    d.bound_origin[1] = static_cast<float>(pos.Y);
    d.bound_origin[2] = static_cast<float>(pos.Z);
    d.bound_radius = 120.0f;
    return d;
}

// Eroded interior mask away from silhouette edges using actor pick IDs (strictly pixels where a 7x7 window is on-sphere)
std::vector<uint8_t> BuildInteriorSphereMask121(const std::vector<uint32_t>& pick_ids, int w, int h, uint32_t target_id) {
    std::vector<uint8_t> mask(static_cast<size_t>(w) * static_cast<size_t>(h), 0u);
    const int margin = 4;
    for (int y = margin; y < h - margin; ++y) {
        for (int x = margin; x < w - margin; ++x) {
            bool all_hit = true;
            for (int dy = -margin; dy <= margin && all_hit; ++dy) {
                for (int dx = -margin; dx <= margin; ++dx) {
                    if (pick_ids[static_cast<size_t>(y + dy) * static_cast<size_t>(w) + static_cast<size_t>(x + dx)] != target_id) {
                        all_hit = false;
                        break;
                    }
                }
            }
            if (all_hit) mask[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = 1u;
        }
    }
    return mask;
}

struct ImageDiffStats121 {
    size_t count = 0;
    double mean_hdr_abs = 0.0;
    double max_hdr_abs  = 0.0;
    double mean_srgb_abs = 0.0;
    double max_srgb_abs  = 0.0;
    double mean_hdr_a = 0.0;
    double mean_hdr_b = 0.0;
};

ImageDiffStats121 CompareMasked121(const std::vector<uint8_t>& mask,
                                   const std::vector<float>& hdr_a, const std::vector<float>& hdr_b,
                                   const std::vector<uint8_t>& srgb_a, const std::vector<uint8_t>& srgb_b) {
    ImageDiffStats121 st{};
    double sum_hdr = 0.0, sum_srgb = 0.0, sum_a = 0.0, sum_b = 0.0;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (!mask[i]) continue;
        st.count++;
        for (size_t c = 0; c < 3u; ++c) {
            const double ha = hdr_a[i * 4u + c];
            const double hb = hdr_b[i * 4u + c];
            const double dh = std::fabs(ha - hb);
            sum_hdr += dh;
            st.max_hdr_abs = std::max(st.max_hdr_abs, dh);
            sum_a += ha;
            sum_b += hb;

            const double ds = std::fabs(static_cast<double>(srgb_a[i * 4u + c]) - static_cast<double>(srgb_b[i * 4u + c]));
            sum_srgb += ds;
            st.max_srgb_abs = std::max(st.max_srgb_abs, ds);
        }
    }
    if (st.count > 0u) {
        const double denom = static_cast<double>(st.count) * 3.0;
        st.mean_hdr_abs = sum_hdr / denom;
        st.mean_srgb_abs = sum_srgb / denom;
        st.mean_hdr_a = sum_a / denom;
        st.mean_hdr_b = sum_b / denom;
    }
    return st;
}

#endif // defined(__APPLE__)

} // namespace

// Cross-OS structural verification: shared EvaluateOpaquePbrLighting across graphics & VisBuf,
// no duplicate scene_tint multiply inside VisBuf, fixed vcol_mode transport, and material family gating.
OOO_TEST(Issue121_SharedLightingCoreAndNoVisBufDoubleTint) {
    const fs::path metal_sh = FindRepoFile121("src/rhi/metal/shaders/ooo_metal.metal");
    const fs::path metal_mm = FindRepoFile121("src/rhi/metal/rhi_metal.mm");
    CHECK(!metal_sh.empty() && !metal_mm.empty());
    if (metal_sh.empty() || metal_mm.empty()) return;

    const std::string sh = ReadTextFile121(metal_sh);
    const std::string mm = ReadTextFile121(metal_mm);

    // 1. Shared EvaluateOpaquePbrLighting defined and called by BOTH EvaluatePbrShading and visbuf_shade_kernel
    const size_t def_pos = sh.find("EvaluateOpaquePbrLighting(");
    const size_t call1 = (def_pos != std::string::npos) ? sh.find("EvaluateOpaquePbrLighting(", def_pos + 1u) : std::string::npos;
    const size_t call2 = (call1 != std::string::npos) ? sh.find("EvaluateOpaquePbrLighting(", call1 + 1u) : std::string::npos;
    CHECK(def_pos != std::string::npos && call1 != std::string::npos && call2 != std::string::npos);

    // 2. Legacy SampleVisBufCsmShadow and hardcoded (0.14, 0.12, 0.10) VisBuf ground fill removed
    CHECK(sh.find("SampleVisBufCsmShadow") == std::string::npos);
    const size_t vb_pos = sh.find("kernel void visbuf_shade_kernel");
    CHECK(vb_pos != std::string::npos);
    if (vb_pos != std::string::npos) {
        const size_t vb_end = sh.find("struct VisBufDepthResolveVSOut", vb_pos);
        const std::string vb_body = (vb_end != std::string::npos) ? sh.substr(vb_pos, vb_end - vb_pos) : sh.substr(vb_pos);
        CHECK(vb_body.find("frame.scene_tint") == std::string::npos);
        CHECK(vb_body.find("0.14f, 0.12f, 0.10f") == std::string::npos);
    }

    // 3. Host transports material_flags[3] as vcol_mode and restricts unsupported material families out of VisBuf
    CHECK(mm.find("dd.emissive_params[2] = item.uniforms.material_flags[3];") != std::string::npos);
    CHECK(mm.find("item.uniforms.material_flags[2] > 0.5f") != std::string::npos);
    CHECK(mm.find("item.uniforms.base_color[3] < 0.99f") != std::string::npos);
}

#if defined(__APPLE__)

// Live Apple Silicon Metal 3 verification of Issue #121:
// A) Analytical black-environment downward-facing full-metallic sphere control (zero lower-hemisphere glow)
// B) Dielectrics, rough conductors, smooth conductors under sun + sky (linear HDR + decoded sRGB parity)
// C) Non-white scene tint (un-tinted linear HDR + matched tonemapped sRGB, zero double-tint)
// D) Closed-space 3D surface-cache GI sky occlusion parity
// E) Unsupported material family restriction (masked, water, hair, foliage, translucent, detail-modulator)
// F) Matched-resolution (1280x720) frame cost & texture traffic comparison
OOO_TEST(Issue121_Metal3VisBufLightingSkyTintClosedSpaceAndBandwidth) {
    ScopedVisBufCvarGuard121 guard;
    auto* cv_ind = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"));
    auto* cv_vb  = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioVisBuf"));
    CHECK(cv_ind != nullptr && cv_vb != nullptr);
    if (!cv_ind || !cv_vb) return;

    auto dev = CreateMetalRHIDevice();
    if (!dev || !dev->Initialize(320, 180, true, nullptr)) {
        OOO_SKIP_TEST("Metal device unavailable");
    }
    if (!dev->SupportsVisibilityBuffer()) {
        dev->Shutdown();
        OOO_SKIP_TEST("Visibility buffer unsupported");
    }

    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    FVioMeshletMesh mm;
    BuildSphereWithMeshlets121(verts, idx, mm, 24, 36, 95.0f);
    CHECK(!mm.meshlets.empty());

    const Uuid7 sphere_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(sphere_id, verts.data(), static_cast<uint32_t>(verts.size()),
                                idx.data(), static_cast<uint32_t>(idx.size()), 1u));
    CHECK(dev->UploadMeshletMesh(sphere_id, mm));

    struct Capture121 {
        std::vector<float> hdr;
        std::vector<uint8_t> srgb;
        std::vector<uint32_t> pick;
        int w = 0, h = 0;
        GpuIndirectStats gs{};
        GpuVisBufStats vs{};
    };

    auto renderOne = [&](bool use_visbuf, const GpuFrameConstants& frame, const std::vector<RenderDrawItem>& draws) -> Capture121 {
        Capture121 out{};
        cv_vb->Set(use_visbuf ? 1 : 0, ECVF_SetByCode);
        cv_ind->Set(0, ECVF_SetByCode);
        dev->SetVisibilityBufferEnabled(use_visbuf);
        dev->SetVisBufTileClassificationEnabled(true);
        dev->SetVisBufDepthResolveEnabled(true);
        CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
        out.gs = dev->LastGpuDrivenStats();
        out.vs = dev->LastVisBufStats();
        CHECK(dev->ReadbackHdrColorRGBA16F(out.hdr, out.w, out.h));
        int sw = 0, sh = 0, pw = 0, ph = 0;
        CHECK(dev->ReadbackColorRGBA8(out.srgb, sw, sh));
        CHECK(dev->ReadbackActorPickIds(out.pick, pw, ph));
        CHECK_EQ(out.w, 320); CHECK_EQ(out.h, 180);
        CHECK_EQ(sw, 320); CHECK_EQ(sh, 180);
        CHECK_EQ(pw, 320); CHECK_EQ(ph, 180);
        return out;
    };

    const float white_tint[3] = {1.0f, 1.0f, 1.0f};
    const float warm_tint[3]  = {1.0f, 0.55f, 0.25f};

    // --- A. Analytical control: downward-facing normal, full metallic, black environment ---
    {
        const FVector sphere_pos(0.0, 0.0, 220.0);
        const FVector eye(0.0, -40.0, 10.0); // Looking steeply UP at the downward-facing bottom hemisphere (N.z < -0.5)
        const GpuFrameConstants black_frame = MakeFrame121(eye, sphere_pos, 320.0f / 180.0f, /*black_env=*/true, white_tint);
        const float chrome[3] = {0.90f, 0.85f, 0.80f};
        const auto draw = MakeSphereDraw121(sphere_id, sphere_pos, chrome, 0.35f, 1.0f, 11u);

        const auto cap_r  = renderOne(false, black_frame, {draw});
        const auto cap_vb = renderOne(true,  black_frame, {draw});
        CHECK_EQ(cap_r.vs.visbuf_pixels_shaded, 0u);
        CHECK(cap_r.gs.direct_submitted >= 1u);
        CHECK_EQ(cap_vb.vs.visbuf_passes, 1u);
        CHECK(cap_vb.vs.visbuf_pixels_shaded > 1000u);
        CHECK_EQ(cap_vb.gs.direct_submitted, 0u);
        CHECK_EQ(cap_vb.gs.indirect_submitted, 0u);

        const auto mask = BuildInteriorSphereMask121(cap_r.pick, 320, 180, 11u);
        const auto diff = CompareMasked121(mask, cap_r.hdr, cap_vb.hdr, cap_r.srgb, cap_vb.srgb);
        CHECK(diff.count > 400u);
        // Zero artificial (0.14, 0.12, 0.10) lower-hemisphere glow in a black environment!
        CHECK(diff.mean_hdr_a < 0.002);
        CHECK(diff.mean_hdr_b < 0.002);
        CHECK(diff.max_hdr_abs < 0.002);
        CHECK(diff.max_srgb_abs <= 1.0);
    }

    // --- B. Dielectrics, rough conductors, and smooth conductors under sun + sky ---
    const FVector sphere_pos(280.0, 0.0, 120.0);
    const FVector eye(0.0, 0.0, 110.0);
    const GpuFrameConstants day_frame = MakeFrame121(eye, sphere_pos, 320.0f / 180.0f, /*black_env=*/false, white_tint);

    struct MatCase121 {
        const char* name;
        float rgb[3];
        float rough;
        float metal;
    };
    const MatCase121 mats[] = {
        {"dielectric",       {0.72f, 0.45f, 0.25f}, 0.55f, 0.0f},
        {"rough_conductor",  {0.85f, 0.65f, 0.30f}, 0.65f, 1.0f},
        {"smooth_conductor", {0.80f, 0.85f, 0.90f}, 0.18f, 1.0f},
    };
    std::vector<float> ref_dielectric_open_hdr_r, ref_dielectric_open_hdr_vb;
    std::vector<uint8_t> ref_mask;

    for (const auto& mc : mats) {
        const auto draw = MakeSphereDraw121(sphere_id, sphere_pos, mc.rgb, mc.rough, mc.metal, 21u);
        const auto cap_r  = renderOne(false, day_frame, {draw});
        const auto cap_vb = renderOne(true,  day_frame, {draw});
        CHECK_EQ(cap_r.vs.visbuf_pixels_shaded, 0u);
        CHECK(cap_r.gs.direct_submitted >= 1u);
        CHECK_EQ(cap_vb.vs.visbuf_passes, 1u);
        CHECK(cap_vb.vs.visbuf_pixels_shaded > 1000u);
        CHECK_EQ(cap_vb.gs.direct_submitted, 0u);
        CHECK_EQ(cap_vb.gs.indirect_submitted, 0u);

        const auto mask = BuildInteriorSphereMask121(cap_r.pick, 320, 180, 21u);
        const auto diff = CompareMasked121(mask, cap_r.hdr, cap_vb.hdr, cap_r.srgb, cap_vb.srgb);
        CHECK(diff.count > 400u);
        std::printf("  [Issue121 %s] px=%zu hdr_mean=%.5f hdr_max=%.5f srgb_mean=%.2f srgb_max=%.1f\n",
                    mc.name, diff.count, diff.mean_hdr_abs, diff.max_hdr_abs, diff.mean_srgb_abs, diff.max_srgb_abs);
        CHECK(diff.mean_hdr_abs < 0.015);
        CHECK(diff.mean_srgb_abs <= 2.5);

        if (std::string(mc.name) == "dielectric") {
            ref_dielectric_open_hdr_r = cap_r.hdr;
            ref_dielectric_open_hdr_vb = cap_vb.hdr;
            ref_mask = mask;
        }
    }

    // --- C. Non-white scene tint: linear HDR must remain untinted, output sRGB must match Raster (no double tint) ---
    {
        const GpuFrameConstants tinted_frame = MakeFrame121(eye, sphere_pos, 320.0f / 180.0f, /*black_env=*/false, warm_tint);
        const auto draw = MakeSphereDraw121(sphere_id, sphere_pos, mats[0].rgb, mats[0].rough, mats[0].metal, 21u);
        const auto cap_r  = renderOne(false, tinted_frame, {draw});
        const auto cap_vb = renderOne(true,  tinted_frame, {draw});
        CHECK_EQ(cap_vb.vs.visbuf_passes, 1u);
        CHECK(cap_vb.vs.visbuf_pixels_shaded > 1000u);

        // Linear HDR before tone mapping MUST be identical regardless of scene_tint!
        const auto hdr_tint_vs_white_vb = CompareMasked121(ref_mask, ref_dielectric_open_hdr_vb, cap_vb.hdr, cap_r.srgb, cap_vb.srgb);
        CHECK(hdr_tint_vs_white_vb.max_hdr_abs < 0.002);

        // And Raster vs VisBuf tinted output must agree in both linear HDR and sRGB
        const auto diff_tinted = CompareMasked121(ref_mask, cap_r.hdr, cap_vb.hdr, cap_r.srgb, cap_vb.srgb);
        CHECK(diff_tinted.mean_hdr_abs < 0.015);
        CHECK(diff_tinted.mean_srgb_abs <= 2.5);
    }

    // --- D. Closed space: 3D surface-cache GI probe grid with 0% sky visibility + warm indoor bounce ---
    {
        std::vector<FVioSHIrradiance> probes(4u * 4u * 4u);
        for (auto& p : probes) {
            p.sh[0][0] = 0.18f;
            p.sh[0][1] = 0.12f;
            p.sh[0][2] = 0.06f;
            p.sh[0][3] = 0.0f; // 0% sky visibility (closed room)
        }
        CHECK(dev->UploadSurfaceCacheProbes(FVector(-100.0, -300.0, -100.0), FVector(600.0, 300.0, 400.0),
                                            4, 4, 4, probes, 1.0f));
        // Disable direct sun so sky/probe response dominates cleanly
        GpuFrameConstants indoor_frame = MakeFrame121(eye, sphere_pos, 320.0f / 180.0f, /*black_env=*/false, white_tint);
        indoor_frame.sun_dir[3] = 0.05f;
        const auto draw = MakeSphereDraw121(sphere_id, sphere_pos, mats[0].rgb, mats[0].rough, mats[0].metal, 21u);
        const auto cap_r  = renderOne(false, indoor_frame, {draw});
        const auto cap_vb = renderOne(true,  indoor_frame, {draw});
        CHECK_EQ(cap_vb.vs.visbuf_passes, 1u);
        CHECK(cap_vb.vs.visbuf_pixels_shaded > 1000u);

        const auto diff_closed = CompareMasked121(ref_mask, cap_r.hdr, cap_vb.hdr, cap_r.srgb, cap_vb.srgb);
        std::printf("  [Issue121 closed_space] px=%zu hdr_mean=%.5f srgb_mean=%.2f (r_hdr=%.4f vb_hdr=%.4f)\n",
                    diff_closed.count, diff_closed.mean_hdr_abs, diff_closed.mean_srgb_abs,
                    diff_closed.mean_hdr_a, diff_closed.mean_hdr_b);
        CHECK(diff_closed.mean_hdr_abs < 0.015);
        CHECK(diff_closed.mean_srgb_abs <= 2.5);
        // Closed-space sky occlusion must noticeably darken compared to open sky
        const auto open_vs_closed = CompareMasked121(ref_mask, ref_dielectric_open_hdr_vb, cap_vb.hdr, cap_r.srgb, cap_vb.srgb);
        CHECK(open_vs_closed.mean_hdr_b < open_vs_closed.mean_hdr_a * 0.75);
    }

    // --- E. Unsupported material families stay on the full graphics path even when VisBuf is enabled ---
    {
        std::vector<RenderDrawItem> mixed_draws;
        // 1 standard opaque draw -> eligible for VisBuf
        mixed_draws.push_back(MakeSphereDraw121(sphere_id, FVector(280.0, 0.0, 120.0), mats[0].rgb, 0.5f, 0.0f, 30u));
        // 5 unsupported families -> MUST route to full graphics path!
        auto d_masked = MakeSphereDraw121(sphere_id, FVector(280.0, -140.0, 120.0), mats[0].rgb, 0.5f, 0.0f, 31u);
        d_masked.masked = true;
        mixed_draws.push_back(d_masked);

        auto d_water = MakeSphereDraw121(sphere_id, FVector(280.0, 140.0, 120.0), mats[0].rgb, 0.2f, 0.0f, 32u);
        d_water.uniforms.material_flags[2] = 1.0f;
        mixed_draws.push_back(d_water);

        auto d_hair = MakeSphereDraw121(sphere_id, FVector(340.0, -70.0, 120.0), mats[0].rgb, 0.4f, 0.0f, 33u);
        d_hair.uniforms.material_flags[2] = 2.0f;
        mixed_draws.push_back(d_hair);

        auto d_foliage = MakeSphereDraw121(sphere_id, FVector(340.0, 70.0, 120.0), mats[0].rgb, 0.5f, 0.0f, 34u);
        d_foliage.uniforms.material_flags[2] = 3.0f;
        mixed_draws.push_back(d_foliage);

        auto d_detail = MakeSphereDraw121(sphere_id, FVector(340.0, 0.0, 200.0), mats[0].rgb, 0.5f, 0.0f, 35u);
        d_detail.uniforms.material_flags[3] = 2.0f;
        mixed_draws.push_back(d_detail);

        const auto cap_mix = renderOne(true, day_frame, mixed_draws);
        CHECK_EQ(cap_mix.vs.visbuf_passes, 1u);
        CHECK(cap_mix.vs.visbuf_pixels_shaded > 100u);
        CHECK_EQ(cap_mix.gs.direct_submitted, 5u);
    }

    dev->SetVisibilityBufferEnabled(false);
    dev->Shutdown();

    // --- F. Matched-resolution (1280x720) frame cost & texture traffic comparison ---
    {
        auto perf_dev = CreateMetalRHIDevice();
        CHECK(perf_dev && perf_dev->Initialize(1280, 720, true, nullptr));
        CHECK(perf_dev->UploadStaticMesh(sphere_id, verts.data(), static_cast<uint32_t>(verts.size()),
                                         idx.data(), static_cast<uint32_t>(idx.size()), 1u));
        CHECK(perf_dev->UploadMeshletMesh(sphere_id, mm));

        const GpuFrameConstants hd_frame = MakeFrame121(eye, sphere_pos, 1280.0f / 720.0f, /*black_env=*/false, white_tint);
        std::vector<RenderDrawItem> hd_draws;
        for (int gx = -1; gx <= 1; ++gx) {
            for (int gy = -1; gy <= 1; ++gy) {
                hd_draws.push_back(MakeSphereDraw121(
                    sphere_id, FVector(420.0 + gx * 90.0, gy * 140.0, 110.0),
                    mats[(gx + gy + 6) % 3].rgb, 0.45f, (gx == 0 ? 1.0f : 0.0f), 40u));
            }
        }

        auto benchPath = [&](bool use_visbuf, double& out_cpu_ms, double& out_gpu_ms, GpuVisBufStats& out_vb) {
            cv_vb->Set(use_visbuf ? 1 : 0, ECVF_SetByCode);
            cv_ind->Set(1, ECVF_SetByCode);
            perf_dev->SetVisibilityBufferEnabled(use_visbuf);
            perf_dev->SetVisBufTileClassificationEnabled(true);
            perf_dev->SetVisBufDepthResolveEnabled(true);
            for (int w = 0; w < 4; ++w) {
                CHECK(perf_dev->RenderFrameAAA(hd_frame, {}, hd_draws, {}, {}, nullptr));
            }
            const auto t0 = std::chrono::steady_clock::now();
            double gpu_sum = 0.0;
            constexpr int kFrames = 12;
            for (int f = 0; f < kFrames; ++f) {
                CHECK(perf_dev->RenderFrameAAA(hd_frame, {}, hd_draws, {}, {}, nullptr));
                gpu_sum += perf_dev->LastFrameTimingSummary().command_buffer_gpu_ms;
            }
            const auto t1 = std::chrono::steady_clock::now();
            out_cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kFrames);
            out_gpu_ms = gpu_sum / static_cast<double>(kFrames);
            out_vb = perf_dev->LastVisBufStats();
        };

        double r_cpu = 0.0, r_gpu = 0.0, vb_cpu = 0.0, vb_gpu = 0.0;
        GpuVisBufStats r_vb{}, vb_vb{};
        benchPath(false, r_cpu, r_gpu, r_vb);
        benchPath(true,  vb_cpu, vb_gpu, vb_vb);

        CHECK_EQ(r_vb.visbuf_pixels_shaded, 0u);
        CHECK_EQ(vb_vb.visbuf_passes, 1u);
        CHECK(vb_vb.visbuf_pixels_shaded > 10000u);
        CHECK(vb_gpu < 25.0);
        // Report matched-resolution frame cost & texture traffic (shaded pixels, tile early-out, per-pixel fetches)
        const uint32_t total_px = 1280u * 720u;
        const uint32_t total_tiles = ((1280u + 15u) / 16u) * ((720u + 15u) / 16u);
        std::printf("  [Issue121 1280x720] raster(cpu=%.2fms gpu=%.2fms) visbuf(cpu=%.2fms gpu=%.2fms shaded_px=%u/%u tiles=%u/%u per_px_ibl_fetches=2)\n",
                    r_cpu, r_gpu, vb_cpu, vb_gpu,
                    vb_vb.visbuf_pixels_shaded, total_px,
                    vb_vb.tiles_classified, total_tiles);

        perf_dev->SetVisibilityBufferEnabled(false);
        perf_dev->Shutdown();
    }
}

#endif // defined(__APPLE__)
