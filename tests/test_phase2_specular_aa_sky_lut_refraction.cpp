#include "test_framework.h"
#include "ooo/material_compiler.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/rhi_dx12.h"
#include "ooo/rhi_vulkan.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif
#include "ue/Engine/Engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarIntP2 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarIntP2(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarIntP2() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

static std::string ReadTextFileP2(const char* path) {
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static GpuMat4 MakeLookAtP2(const float eye[3], const float at[3], const float up_in[3]) {
    float fx = at[0] - eye[0], fy = at[1] - eye[1], fz = at[2] - eye[2];
    const float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    fx /= fl; fy /= fl; fz /= fl;
    float rx = fy * up_in[2] - fz * up_in[1];
    float ry = fz * up_in[0] - fx * up_in[2];
    float rz = fx * up_in[1] - fy * up_in[0];
    const float rl = std::sqrt(rx * rx + ry * ry + rz * rz);
    rx /= rl; ry /= rl; rz /= rl;
    const float ux = ry * fz - rz * fy;
    const float uy = rz * fx - rx * fz;
    const float uz = rx * fy - ry * fx;

    GpuMat4 m{};
    m.m[0] = rx; m.m[4] = ry; m.m[8]  = rz; m.m[12] = -(rx * eye[0] + ry * eye[1] + rz * eye[2]);
    m.m[1] = ux; m.m[5] = uy; m.m[9]  = uz; m.m[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
    m.m[2] = fx; m.m[6] = fy; m.m[10] = fz; m.m[14] = -(fx * eye[0] + fy * eye[1] + fz * eye[2]);
    m.m[3] = 0;  m.m[7] = 0;  m.m[11] = 0;  m.m[15] = 1.0f;
    return m;
}

static GpuMat4 MakePerspectiveP2(float vfov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(vfov_deg * 0.5f * 3.14159265359f / 180.0f);
    GpuMat4 m{};
    m.m[0] = f / aspect;
    m.m[5] = f;
    m.m[10] = zf / (zf - zn);
    m.m[11] = 1.0f;
    m.m[14] = -(zn * zf) / (zf - zn);
    return m;
}

static GpuMat4 MulMat4P2(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            r.m[c * 4 + row] =
                a.m[0 * 4 + row] * b.m[c * 4 + 0] +
                a.m[1 * 4 + row] * b.m[c * 4 + 1] +
                a.m[2 * 4 + row] * b.m[c * 4 + 2] +
                a.m[3 * 4 + row] * b.m[c * 4 + 3];
        }
    }
    return r;
}

static GpuMat4 InvertMat4P2(const GpuMat4& m) {
    double a[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) a[r][c] = m.m[c * 4 + r];
        a[r][4 + r] = 1.0;
    }
    for (int i = 0; i < 4; ++i) {
        int piv = i;
        for (int r = i + 1; r < 4; ++r)
            if (std::fabs(a[r][i]) > std::fabs(a[piv][i])) piv = r;
        for (int c = 0; c < 8; ++c) std::swap(a[i][c], a[piv][c]);
        const double inv = 1.0 / (std::fabs(a[i][i]) > 1e-12 ? a[i][i] : 1e-12);
        for (int c = 0; c < 8; ++c) a[i][c] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == i) continue;
            const double f = a[r][i];
            for (int c = 0; c < 8; ++c) a[r][c] -= f * a[i][c];
        }
    }
    GpuMat4 inv{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            inv.m[c * 4 + r] = static_cast<float>(a[r][4 + c]);
    return inv;
}

static GpuMat4 MakeIdentityP2() {
    GpuMat4 m{};
    m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    return m;
}

static GpuMat4 MakeTranslationP2(float x, float y, float z) {
    GpuMat4 m = MakeIdentityP2();
    m.m[12] = x; m.m[13] = y; m.m[14] = z;
    return m;
}

static void AppendQuadUvP2(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx,
                           const float p0[3], const float p1[3], const float p2[3], const float p3[3],
                           const float n[3], float u_max = 1.0f, float v_max = 1.0f) {
    const uint32_t base = static_cast<uint32_t>(verts.size());
    const float* pts[4] = {p0, p1, p2, p3};
    const float us[4] = {0.0f, u_max, u_max, 0.0f};
    const float vs[4] = {0.0f, 0.0f, v_max, v_max};
    for (int k = 0; k < 4; ++k) {
        GpuVertex v{};
        v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
        v.u = us[k]; v.v = vs[k];
        v.normal[0] = PackSNorm16(n[0]);
        v.normal[1] = PackSNorm16(n[1]);
        v.normal[2] = PackSNorm16(n[2]);
        v.normal[3] = 0;
        v.color[0] = v.color[1] = v.color[2] = v.color[3] = 255u;
        verts.push_back(v);
    }
    idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
    idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
}

static void BuildHorizontalQuadP2(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx,
                                  float hx, float hy, float z, float uv_scale = 1.0f) {
    verts.clear(); idx.clear();
    const float p0[3] = {-hx, -hy, z};
    const float p1[3] = { hx, -hy, z};
    const float p2[3] = { hx,  hy, z};
    const float p3[3] = {-hx,  hy, z};
    const float n[3]  = {0.0f, 0.0f, 1.0f};
    AppendQuadUvP2(verts, idx, p0, p1, p2, p3, n, uv_scale, uv_scale);
}

static GpuFrameConstants MakeBasicFrameP2(int w, int h,
                                          const float eye[3], const float at[3],
                                          const float sun_dir_in[3], float sun_inten,
                                          float sky_inten, uint32_t aaa_flags,
                                          float jitter_x = 0.0f, float jitter_y = 0.0f,
                                          float taa_blend = 0.0f) {
    GpuFrameConstants fc{};
    const float up[3] = {0.0f, 0.0f, 1.0f};
    const float zn = 10.0f, zf = 20000.0f;
    GpuMat4 view = MakeLookAtP2(eye, at, up);
    GpuMat4 proj = MakePerspectiveP2(55.0f, static_cast<float>(w) / static_cast<float>(h), zn, zf);
    fc.view_proj = MulMat4P2(proj, view);
    fc.inv_view_proj = InvertMat4P2(fc.view_proj);
    fc.prev_view_proj = fc.view_proj;
    // Note: Metal 3 / DX12 / Vulkan apply jitter_params.xy in vertex shader clip space;
    // view_proj stays unjittered matching renderer.cpp!

    float sl = std::sqrt(sun_dir_in[0] * sun_dir_in[0] + sun_dir_in[1] * sun_dir_in[1] + sun_dir_in[2] * sun_dir_in[2]);
    sl = std::max(sl, 1e-5f);
    fc.sun_dir[0] = sun_dir_in[0] / sl;
    fc.sun_dir[1] = sun_dir_in[1] / sl;
    fc.sun_dir[2] = sun_dir_in[2] / sl;
    fc.sun_dir[3] = sun_inten;

    fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.96f; fc.sun_color[2] = 0.88f; fc.sun_color[3] = sky_inten;
    fc.sky_color[0] = 0.42f; fc.sky_color[1] = 0.62f; fc.sky_color[2] = 0.95f; fc.sky_color[3] = 0.0f;
    fc.camera_pos[0] = eye[0]; fc.camera_pos[1] = eye[1]; fc.camera_pos[2] = eye[2]; fc.camera_pos[3] = 1.0f;
    fc.prev_camera_pos[0] = eye[0]; fc.prev_camera_pos[1] = eye[1]; fc.prev_camera_pos[2] = eye[2]; fc.prev_camera_pos[3] = 0.0f;
    fc.post_params[0] = 1.0f; // exposure
    fc.post_params[1] = 0.0f; // bloom
    fc.post_params[2] = zn;
    fc.post_params[3] = 0.0f; // vignette
    fc.scene_tint[0] = 1.0f; fc.scene_tint[1] = 1.0f; fc.scene_tint[2] = 1.0f; fc.scene_tint[3] = 1.0f;
    fc.shadow_params[0] = 0.002f; fc.shadow_params[1] = 1.0f; fc.shadow_params[2] = 0.0f; fc.shadow_params[3] = 0.0f;
    fc.jitter_params[0] = jitter_x;
    fc.jitter_params[1] = jitter_y;
    fc.jitter_params[2] = taa_blend;
    fc.jitter_params[3] = static_cast<float>(aaa_flags);
    fc.proj_depth_params[0] = zf / (zf - zn);
    fc.proj_depth_params[1] = -(zn * zf) / (zf - zn);
    fc.proj_depth_params[2] = zn;
    fc.proj_depth_params[3] = zf;
    fc.pp_grade[0] = 1.0f; fc.pp_grade[1] = 1.0f; fc.pp_grade[2] = 0.0f; fc.pp_grade[3] = 0.0f;
    fc.gi_sh[0][3] = 1.0f / 60.0f;
    return fc;
}

static void PatchStatsP2(const std::vector<uint8_t>& rgba, int w, int h,
                         int x0, int y0, int x1, int y1,
                         double& out_r, double& out_g, double& out_b,
                         double& out_luma_mean, double& out_luma_std) {
    x0 = std::clamp(x0, 0, w - 1); x1 = std::clamp(x1, x0 + 1, w);
    y0 = std::clamp(y0, 0, h - 1); y1 = std::clamp(y1, y0 + 1, h);
    double sr = 0.0, sg = 0.0, sb = 0.0, sl = 0.0, sl2 = 0.0;
    int cnt = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            const double r = rgba[i + 0], g = rgba[i + 1], b = rgba[i + 2];
            const double l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            sr += r; sg += g; sb += b; sl += l; sl2 += l * l;
            ++cnt;
        }
    }
    const double n = static_cast<double>(std::max(1, cnt));
    out_r = sr / n; out_g = sg / n; out_b = sb / n;
    out_luma_mean = sl / n;
    out_luma_std = std::sqrt(std::max(0.0, sl2 / n - out_luma_mean * out_luma_mean));
}

static double PatchMadP2(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                         int w, int h, int x0, int y0, int x1, int y1) {
    x0 = std::clamp(x0, 0, w - 1); x1 = std::clamp(x1, x0 + 1, w);
    y0 = std::clamp(y0, 0, h - 1); y1 = std::clamp(y1, y0 + 1, h);
    double sum = 0.0;
    int cnt = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            sum += (std::abs(int(a[i + 0]) - int(b[i + 0])) +
                    std::abs(int(a[i + 1]) - int(b[i + 1])) +
                    std::abs(int(a[i + 2]) - int(b[i + 2]))) / 3.0;
            ++cnt;
        }
    }
    return sum / static_cast<double>(std::max(1, cnt));
}

static bool VerifyHillaireSkyLutsOnDevice(IRHIDevice* dev, const char* tag) {
    const int W = 320, H = 180;
    std::vector<GpuSkinDispatchItem> no_skin;
    std::vector<RenderDrawItem> no_draws;
    std::vector<GpuDecalItem> no_decals;
    std::vector<GpuHudQuad> no_hud;

    // 1. Midday sky looking gently upward toward horizon + zenith
    const float eye[3] = {0.0f, 0.0f, 200.0f};
    const float at_mid[3] = {1000.0f, 0.0f, 520.0f};
    const float sun_mid[3] = {0.35f, 0.20f, 0.91f};
    GpuFrameConstants fc_mid = MakeBasicFrameP2(W, H, eye, at_mid, sun_mid, 3.0f, 1.8f, kRhiAaaFlagSpecularAA);
    CHECK(dev->RenderFrameAAA(fc_mid, no_skin, no_draws, no_decals, no_hud, nullptr));

    GpuSkyAtmosphereLutSnapshot luts_mid{};
    CHECK(dev->ReadbackSkyAtmosphereLuts(luts_mid));
    CHECK(luts_mid.valid);
    CHECK(luts_mid.trans_w == 256u && luts_mid.trans_h == 64u);
    CHECK(luts_mid.ms_w == 32u && luts_mid.ms_h == 32u);
    CHECK(luts_mid.aerial_w == 32u && luts_mid.aerial_h == 32u && luts_mid.aerial_d == 32u);
    CHECK(luts_mid.transmittance_rgba.size() == 256u * 64u * 4u);
    CHECK(luts_mid.multiscatter_rgba.size() == 32u * 32u * 4u);
    CHECK(luts_mid.aerial_rgba.size() == 32u * 32u * 32u * 4u);

    // Transmittance LUT checks (all finite in [0,1], zenith > horizon, blue attenuates faster than red near horizon)
    for (float v : luts_mid.transmittance_rgba) {
        CHECK(std::isfinite(v) && v >= -1e-4f && v <= 1.001f);
    }
    auto sampleTrans = [&](uint32_t x, uint32_t y, float out_rgb[3]) {
        const size_t idx = (static_cast<size_t>(y) * luts_mid.trans_w + x) * 4u;
        out_rgb[0] = luts_mid.transmittance_rgba[idx + 0];
        out_rgb[1] = luts_mid.transmittance_rgba[idx + 1];
        out_rgb[2] = luts_mid.transmittance_rgba[idx + 2];
    };
    // Bruneton/Hillaire transmittance parameterization:
    // y=1 (sea level): u=0 (x=4) is zenith (shortest path -> max transmittance),
    //                  u=1 (x=248) is horizon (longest grazing path -> near-zero transmittance).
    float t_zen[3], t_mid_u[3], t_hor[3];
    sampleTrans(4u,   1u, t_zen);
    sampleTrans(128u, 1u, t_mid_u);
    sampleTrans(248u, 1u, t_hor);
    CHECK(t_zen[2] > t_hor[2] + 0.35f);
    CHECK(t_zen[0] >= t_mid_u[0] && t_mid_u[0] >= t_hor[0]);
    CHECK(t_zen[2] >= t_mid_u[2] && t_mid_u[2] >= t_hor[2]);
    // Near horizon/sunset (moderate-high u), Rayleigh scattering attenuates blue much faster than red (T.r > T.g > T.b)
    float t_sunset[3];
    sampleTrans(96u, 1u, t_sunset);
    CHECK(t_sunset[0] > t_sunset[1] && t_sunset[1] > t_sunset[2]);

    // Multi-Scattering LUT checks (> 0 everywhere, finite, positive sea-level boost)
    float min_ms = 1e9f, max_ms = 0.0f;
    for (size_t i = 0; i < 32u * 32u; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float v = luts_mid.multiscatter_rgba[i * 4u + c];
            CHECK(std::isfinite(v) && v > 0.0f);
            min_ms = std::min(min_ms, v);
            max_ms = std::max(max_ms, v);
        }
    }
    CHECK(max_ms > 0.01f);

    // Aerial Perspective 3D LUT checks: monotonic transmittance decay across depth slices, increasing in-scattering
    auto sampleAerial = [&](uint32_t x, uint32_t y, uint32_t z, float out_rgba[4]) {
        const size_t idx = ((static_cast<size_t>(z) * luts_mid.aerial_h + y) * luts_mid.aerial_w + x) * 4u;
        for (int c = 0; c < 4; ++c) out_rgba[c] = luts_mid.aerial_rgba[idx + c];
    };
    float ae0[4], ae15[4], ae31[4];
    sampleAerial(16u, 16u, 0u, ae0);
    sampleAerial(16u, 16u, 15u, ae15);
    sampleAerial(16u, 16u, 31u, ae31);
    CHECK(ae0[3] > ae15[3] && ae15[3] > ae31[3]);
    const float sc0 = ae0[0] + ae0[1] + ae0[2];
    const float sc31 = ae31[0] + ae31[1] + ae31[2];
    CHECK(sc31 > sc0 + 0.005f);

    // Midday rendered sky zenith is visibly blue (B > R)
    std::vector<uint8_t> rgba_mid;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(rgba_mid, rw, rh));
    double mr, mg, mb, ml, ms;
    PatchStatsP2(rgba_mid, rw, rh, 110, 10, 210, 60, mr, mg, mb, ml, ms);
    CHECK(mb > mr + 10.0);

    // 2. Sunset sky looking toward low sun on horizon: warm golden/orange glow (R > B)
    const float at_sun[3] = {1000.0f, 0.0f, 260.0f};
    const float sun_low[3] = {0.998f, 0.0f, 0.045f};
    GpuFrameConstants fc_sun = MakeBasicFrameP2(W, H, eye, at_sun, sun_low, 3.0f, 1.8f, kRhiAaaFlagSpecularAA);
    CHECK(dev->RenderFrameAAA(fc_sun, no_skin, no_draws, no_decals, no_hud, nullptr));
    GpuSkyAtmosphereLutSnapshot luts_toward{};
    CHECK(dev->ReadbackSkyAtmosphereLuts(luts_toward));
    std::vector<uint8_t> rgba_sun;
    CHECK(dev->ReadbackColorRGBA8(rgba_sun, rw, rh));
    double sr, sg, sb, sl, ss;
    PatchStatsP2(rgba_sun, rw, rh, 130, 70, 190, 110, sr, sg, sb, sl, ss);
    CHECK(sr > sb + 8.0);

    // 2b. Pure camera yaw rotation (180 deg away from sun) must immediately invalidate & recompute Aerial 3D LUT!
    const float at_anti[3] = {-1000.0f, 0.0f, 260.0f};
    GpuFrameConstants fc_anti = MakeBasicFrameP2(W, H, eye, at_anti, sun_low, 3.0f, 1.8f, kRhiAaaFlagSpecularAA);
    CHECK(dev->RenderFrameAAA(fc_anti, no_skin, no_draws, no_decals, no_hud, nullptr));
    GpuSkyAtmosphereLutSnapshot luts_away{};
    CHECK(dev->ReadbackSkyAtmosphereLuts(luts_away));
    const size_t mid_ae_idx = ((static_cast<size_t>(24u) * 32u + 16u) * 32u + 16u) * 4u;
    const float ae_toward_l = luts_toward.aerial_rgba[mid_ae_idx + 0] + luts_toward.aerial_rgba[mid_ae_idx + 1] + luts_toward.aerial_rgba[mid_ae_idx + 2];
    const float ae_away_l   = luts_away.aerial_rgba[mid_ae_idx + 0] + luts_away.aerial_rgba[mid_ae_idx + 1] + luts_away.aerial_rgba[mid_ae_idx + 2];
    // Mie forward scattering looking toward low sun MUST exceed looking 180 deg away!
    CHECK(ae_toward_l > ae_away_l * 1.4f);

    // 3. Issue #147 Invariant: sky_intensity == 0 && sun_intensity == 0 => exact 0.00 aerial in-scattering
    //    AND below-horizon sky dome must render exact 0.00 (no residual warm/deep ground glow)!
    const float at_down[3] = {1000.0f, 0.0f, -400.0f};
    GpuFrameConstants fc_zero = MakeBasicFrameP2(W, H, eye, at_down, sun_mid, 0.0f, 0.0f, kRhiAaaFlagSpecularAA);
    fc_zero.sun_color[0] = 0.0f; fc_zero.sun_color[1] = 0.0f; fc_zero.sun_color[2] = 0.0f;
    fc_zero.sky_color[0] = 0.0f; fc_zero.sky_color[1] = 0.0f; fc_zero.sky_color[2] = 0.0f;
    CHECK(dev->RenderFrameAAA(fc_zero, no_skin, no_draws, no_decals, no_hud, nullptr));
    GpuSkyAtmosphereLutSnapshot luts_zero{};
    CHECK(dev->ReadbackSkyAtmosphereLuts(luts_zero));
    CHECK(luts_zero.valid);
    float max_zero_rgb = 0.0f;
    for (size_t i = 0; i < 32u * 32u * 32u; ++i) {
        for (int c = 0; c < 3; ++c) {
            max_zero_rgb = std::max(max_zero_rgb, std::fabs(luts_zero.aerial_rgba[i * 4u + c]));
        }
    }
    CHECK(max_zero_rgb <= 1e-5f);
    std::vector<uint8_t> rgba_zero;
    CHECK(dev->ReadbackColorRGBA8(rgba_zero, rw, rh));
    double zr, zg, zb, zl, zs;
    PatchStatsP2(rgba_zero, rw, rh, 80, 90, 240, 170, zr, zg, zb, zl, zs);
    CHECK(zl <= 1.0);

    std::printf("  [Phase2 SkyLUT %s] T(hor=%.3f,zen=%.3f) sunsetT=(%.3f,%.3f,%.3f) ms_max=%.4f aerialT=(%.3f->%.3f->%.3f) zeroMax=%.6f zeroGndLuma=%.2f midSky=(%.1f,%.1f,%.1f) sunSky=(%.1f,%.1f,%.1f)\n",
                tag, t_hor[2], t_zen[2], t_sunset[0], t_sunset[1], t_sunset[2],
                max_ms, ae0[3], ae15[3], ae31[3], max_zero_rgb, zl, mr, mg, mb, sr, sg, sb);
    return true;
}

} // namespace

// ============================================================================
// Phase 2 Contract Check: CVars, MaterialCompiler, and Cross-Platform Shaders
// ============================================================================
OOO_TEST(Phase2_CrossPlatformShaderAndCvarContracts) {
    auto* cv_spec_aa = IConsoleManager::Get().FindConsoleVariable("r.SpecularAA");
    auto* cv_native_aa = IConsoleManager::Get().FindConsoleVariable("r.MetalFX.NativeAA");
    CHECK(cv_spec_aa != nullptr);
    CHECK(cv_native_aa != nullptr);
    CHECK(cv_spec_aa->GetInt() == 1);

    const std::string msl_common = ReadTextFileP2("src/rhi/metal/shaders/ooo_metal_common.metal");
    const std::string msl = ReadTextFileP2("src/rhi/metal/shaders/ooo_metal.metal");
    const std::string hlsl = ReadTextFileP2("src/rhi/dx12/shaders/ooo_dx12.hlsl");
    const std::string glsl = ReadTextFileP2("src/rhi/vulkan/shaders/ooo_vulkan.glsl");

    CHECK(msl_common.find("ApplyGeometricSpecularAA") != std::string::npos);
    CHECK(msl.find("sky_transmittance_lut_kernel") != std::string::npos);
    CHECK(msl.find("sky_multiscatter_lut_kernel") != std::string::npos);
    CHECK(msl.find("sky_aerial_lut_kernel") != std::string::npos);
    CHECK(msl.find("pbr_translucent_rt_fs") != std::string::npos);
    CHECK(msl.find("TraceRefractedRayMsl") != std::string::npos);

    CHECK(hlsl.find("ApplyGeometricSpecularAA") != std::string::npos);
    CHECK(hlsl.find("sky_transmittance_lut_cs") != std::string::npos);
    CHECK(hlsl.find("sky_multiscatter_lut_cs") != std::string::npos);
    CHECK(hlsl.find("sky_aerial_lut_cs") != std::string::npos);
    CHECK(hlsl.find("EvaluatePhysicalSkyRadianceLut") != std::string::npos);

    CHECK(glsl.find("ApplyGeometricSpecularAA") != std::string::npos);
    CHECK(glsl.find("OOO_STAGE_LIVE_SKY_TRANSMITTANCE_CS") != std::string::npos);
    CHECK(glsl.find("OOO_STAGE_LIVE_SKY_MULTISCATTER_CS") != std::string::npos);
    CHECK(glsl.find("OOO_STAGE_LIVE_SKY_AERIAL_CS") != std::string::npos);
    CHECK(glsl.find("VkEvalSkyRadianceLut") != std::string::npos);

    // Verify MaterialCompiler emits Specular AA across MSL, HLSL, and GLSL custom material shaders
    UMaterialGraph g{};
    g.name = "Phase2SpecAATestMat";
    FMaterialExprNode c_node{};
    c_node.kind = EMaterialExprKind::Constant3;
    c_node.vec3_value[0] = 0.7f; c_node.vec3_value[1] = 0.7f; c_node.vec3_value[2] = 0.7f;
    g.BaseColor = g.AddNode(c_node);
    FMaterialExprNode r_node{};
    r_node.kind = EMaterialExprKind::Constant;
    r_node.scalar_value = 0.08f;
    g.Roughness = g.AddNode(r_node);

    auto out_msl = CompileMaterialGraphFullPbrMsl(g);
    CHECK(out_msl.ok);
    CHECK(out_msl.source.find("ApplyGeometricSpecularAA") != std::string::npos);
    auto out_glsl = CompileMaterialGraphFullPbrGlsl(g);
    CHECK(out_glsl.ok);
    CHECK(out_glsl.source.find("ApplyGeometricSpecularAA") != std::string::npos);
    auto out_hlsl = CompileMaterialGraphFullPbrHlsl(g);
    CHECK(out_hlsl.ok);
    CHECK(out_hlsl.source.find("ApplyGeometricSpecularAA") != std::string::npos);
}

// ============================================================================
// Phase 2 Test A: Geometric Specular Antialiasing (Kaplanyan-Hill)
// Proves high-frequency normal-mapped metallic grazing shimmer drops sharply
// with r.SpecularAA=1 while flat planes retain exact 0.00 sRGB parity (Issue #93).
// ============================================================================
OOO_TEST(Phase2_GeometricSpecularAA) {
#if !defined(__APPLE__)
    OOO_SKIP_TEST("Phase2_GeometricSpecularAA: requires Apple Metal 3 hardware");
#else
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        OOO_SKIP_TEST("Phase2_GeometricSpecularAA: no bare-metal Apple Silicon GPU");
    }
    auto dev = CreateMetalRHIDevice();
    const int W = 320, H = 180;
    CHECK(dev && dev->Initialize(W, H, true, nullptr));

    // Build grazing horizontal quad with UV tiling right at Nyquist specular aliasing frequency
    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    BuildHorizontalQuadP2(verts, idx, 600.0f, 600.0f, 0.0f, 24.0f);
    const Uuid7 mesh_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()), idx.data(), static_cast<uint32_t>(idx.size()), 1u));

    // Upload high-frequency micro-ripple normal map (+/-13 deg curved ridges at Nyquist frequency:
    // without SpecAA, rough=0.04 produces severe pixel-to-pixel specular firefly popping across the highlight band;
    // with SpecAA, Kaplanyan-Hill variance filtering widens roughness cleanly to cover the micro-ripple footprint!)
    const int TW = 64, TH = 64;
    std::vector<uint8_t> hf_nrm(static_cast<size_t>(TW) * TH * 4u, 255u);
    for (int y = 0; y < TH; ++y) {
        for (int x = 0; x < TW; ++x) {
            const float ax = (static_cast<float>(x) / static_cast<float>(TW)) * 2.0f * 3.14159265f * 8.0f;
            const float ay = (static_cast<float>(y) / static_cast<float>(TH)) * 2.0f * 3.14159265f * 8.0f;
            const float sx = 0.22f * std::sin(ax);
            const float sy = 0.22f * std::sin(ay);
            const float sz = std::sqrt(std::max(0.05f, 1.0f - sx * sx - sy * sy));
            const size_t i = (static_cast<size_t>(y) * TW + x) * 4u;
            hf_nrm[i + 0] = static_cast<uint8_t>(std::clamp(int((sx * 0.5f + 0.5f) * 255.0f), 0, 255));
            hf_nrm[i + 1] = static_cast<uint8_t>(std::clamp(int((sy * 0.5f + 0.5f) * 255.0f), 0, 255));
            hf_nrm[i + 2] = static_cast<uint8_t>(std::clamp(int((sz * 0.5f + 0.5f) * 255.0f), 0, 255));
            hf_nrm[i + 3] = 255u;
        }
    }
    const Uuid7 nrm_tex = Uuid7::New();
    CHECK(dev->UploadTextureRGBA8Ex(nrm_tex, TW, TH, hf_nrm.data(), false));

    std::vector<GpuSkinDispatchItem> no_skin;
    std::vector<GpuDecalItem> no_decals;
    std::vector<GpuHudQuad> no_hud;

    auto renderQuad = [&](bool enable_spec_aa, bool use_normal_map, float cam_shift_y) -> std::vector<uint8_t> {
        // Grazing view & sun positioned right at specular reflection angle
        const float eye[3] = {-420.0f, cam_shift_y, 75.0f};
        const float at[3]  = { 150.0f, cam_shift_y,  0.0f};
        const float sun[3] = { 0.96f,  0.0f,  0.22f};
        const uint32_t flags = enable_spec_aa ? kRhiAaaFlagSpecularAA : 0u;
        GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 4.5f, 0.35f, flags);
        RenderDrawItem item{};
        item.mesh_id = mesh_id;
        item.index_count = static_cast<uint32_t>(idx.size());
        item.vertex_count = static_cast<uint32_t>(verts.size());
        item.uniforms.model = MakeIdentityP2();
        item.uniforms.base_color[0] = 0.85f;
        item.uniforms.base_color[1] = 0.85f;
        item.uniforms.base_color[2] = 0.88f;
        item.uniforms.base_color[3] = 1.0f;
        item.uniforms.material_params[0] = 0.04f; // sharp glossy metal
        item.uniforms.material_params[1] = 0.90f; // metallic
        if (use_normal_map) {
            item.normal_texture_id = nrm_tex;
            item.uniforms.material_flags[0] = 1.0f;
        }
        std::vector<RenderDrawItem> draws = {item};
        CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
        std::vector<uint8_t> out;
        int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(out, rw, rh));
        return out;
    };

    // Part 1: High-frequency curved metallic railings (thin glossy cylinders — textbook Kaplanyan-Hill geometric specular AA!)
    // + normal-mapped grazing glossy dielectric (metallic=0, dark albedo so specular fireflies dominate!)
    std::vector<GpuVertex> cyl_v;
    std::vector<uint32_t> cyl_i;
    {
        const int kRods = 12;
        const int kSegs = 24;
        const float rod_r = 2.2f; // thin 4.4cm wrought-iron railings at grazing distance -> huge dN/dx curvature!
        for (int ri = 0; ri < kRods; ++ri) {
            const float yc = (static_cast<float>(ri) - (kRods - 1) * 0.5f) * 14.0f;
            for (int si = 0; si < kSegs; ++si) {
                const float a0 = (static_cast<float>(si) / kSegs) * 2.0f * 3.14159265f;
                const float a1 = (static_cast<float>(si + 1) / kSegs) * 2.0f * 3.14159265f;
                const float ny0 = std::cos(a0), nz0 = std::sin(a0);
                const float ny1 = std::cos(a1), nz1 = std::sin(a1);
                const float nmid[3] = {0.0f, 0.5f * (ny0 + ny1), 0.5f * (nz0 + nz1)};
                const uint32_t base = static_cast<uint32_t>(cyl_v.size());
                const float pts[4][3] = {
                    {-220.0f, yc + rod_r * ny0, 20.0f + rod_r * nz0},
                    { 220.0f, yc + rod_r * ny0, 20.0f + rod_r * nz0},
                    { 220.0f, yc + rod_r * ny1, 20.0f + rod_r * nz1},
                    {-220.0f, yc + rod_r * ny1, 20.0f + rod_r * nz1}
                };
                const float ns[4][3] = {
                    {0.0f, ny0, nz0}, {0.0f, ny0, nz0}, {0.0f, ny1, nz1}, {0.0f, ny1, nz1}
                };
                (void)nmid;
                for (int k = 0; k < 4; ++k) {
                    GpuVertex v{};
                    v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
                    v.u = (k == 1 || k == 2) ? 1.0f : 0.0f;
                    v.v = (k >= 2) ? 1.0f : 0.0f;
                    v.normal[0] = PackSNorm16(ns[k][0]);
                    v.normal[1] = PackSNorm16(ns[k][1]);
                    v.normal[2] = PackSNorm16(ns[k][2]);
                    v.color[0] = v.color[1] = v.color[2] = v.color[3] = 255u;
                    cyl_v.push_back(v);
                }
                cyl_i.push_back(base + 0); cyl_i.push_back(base + 1); cyl_i.push_back(base + 2);
                cyl_i.push_back(base + 0); cyl_i.push_back(base + 2); cyl_i.push_back(base + 3);
            }
        }
    }
    const Uuid7 cyl_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(cyl_id, cyl_v.data(), static_cast<uint32_t>(cyl_v.size()), cyl_i.data(), static_cast<uint32_t>(cyl_i.size()), 1u));

    auto renderRailing = [&](bool enable_spec_aa, float cam_shift_y, std::vector<float>& out_hdr) -> std::vector<uint8_t> {
        const float eye[3] = {-320.0f, cam_shift_y, 125.0f};
        const float at[3]  = {   0.0f, cam_shift_y,  20.0f};
        const float sun[3] = {  0.88f, 0.0f, 0.47f};
        const uint32_t flags = enable_spec_aa ? kRhiAaaFlagSpecularAA : 0u;
        // Realistic dielectric light level: rough=0.04 spikes to HDR>50 (sRGB 255 fireflies + bloom shimmer),
        // while Kaplanyan-Hill SpecAA widens roughness to smooth satin (~HDR 0.5, zero fireflies!).
        GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 0.65f, 0.12f, flags);
        RenderDrawItem item{};
        item.mesh_id = cyl_id;
        item.index_count = static_cast<uint32_t>(cyl_i.size());
        item.vertex_count = static_cast<uint32_t>(cyl_v.size());
        item.uniforms.model = MakeIdentityP2();
        item.uniforms.base_color[0] = 0.05f; item.uniforms.base_color[1] = 0.05f;
        item.uniforms.base_color[2] = 0.06f; item.uniforms.base_color[3] = 1.0f;
        item.uniforms.material_params[0] = 0.04f; // sharp glossy dark wrought iron
        item.uniforms.material_params[1] = 0.0f;
        std::vector<RenderDrawItem> draws = {item};
        CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
        std::vector<uint8_t> out;
        int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(out, rw, rh));
        int hw = 0, hh = 0;
        CHECK(dev->ReadbackHdrColorRGBA16F(out_hdr, hw, hh));
        return out;
    };

    auto hdrPatchMetrics = [&](const std::vector<float>& h0, const std::vector<float>& h1,
                               int x0, int y0, int x1, int y1,
                               double& out_max, double& out_std, double& out_shimmer) {
        double sum = 0.0, sum2 = 0.0, shim = 0.0, mx = 0.0;
        int cnt = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const size_t i = (static_cast<size_t>(y) * W + x) * 4u;
                const double l0 = 0.2126 * h0[i] + 0.7152 * h0[i + 1] + 0.0722 * h0[i + 2];
                const double l1 = 0.2126 * h1[i] + 0.7152 * h1[i + 1] + 0.0722 * h1[i + 2];
                if (std::isfinite(l0) && std::isfinite(l1)) {
                    mx = std::max(mx, l0);
                    sum += l0;
                    sum2 += l0 * l0;
                    shim += std::fabs(l0 - l1);
                    ++cnt;
                }
            }
        }
        const double n = static_cast<double>(std::max(1, cnt));
        const double mean = sum / n;
        out_max = mx;
        out_std = std::sqrt(std::max(0.0, sum2 / n - mean * mean));
        out_shimmer = shim / n;
    };

    auto countHdrFireflies = [&](const std::vector<float>& h, int x0, int y0, int x1, int y1) -> int {
        int hot = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const size_t i = (static_cast<size_t>(y) * W + x) * 4u;
                const double l = 0.2126 * h[i] + 0.7152 * h[i + 1] + 0.0722 * h[i + 2];
                if (std::isfinite(l) && l > 3.0) ++hot;
            }
        }
        return hot;
    };

    std::vector<float> hdr_off0, hdr_off1, hdr_on0, hdr_on1;
    auto rail_off0 = renderRailing(false, 0.0f, hdr_off0);
    auto rail_off1 = renderRailing(false, 0.6f, hdr_off1);
    auto rail_on0  = renderRailing(true,  0.0f, hdr_on0);
    auto rail_on1  = renderRailing(true,  0.6f, hdr_on1);

    double hmax_off = 0.0, hstd_off = 0.0, hshim_off = 0.0;
    double hmax_on  = 0.0, hstd_on  = 0.0, hshim_on  = 0.0;
    hdrPatchMetrics(hdr_off0, hdr_off1, 80, 60, 240, 140, hmax_off, hstd_off, hshim_off);
    hdrPatchMetrics(hdr_on0,  hdr_on1,  80, 60, 240, 140, hmax_on,  hstd_on,  hshim_on);
    const int hdr_hot_off = countHdrFireflies(hdr_off0, 80, 60, 240, 140);
    const int hdr_hot_on  = countHdrFireflies(hdr_on0,  80, 60, 240, 140);

    // Also verify high-frequency normal-mapped quad triggers SpecAA cleanly
    auto nm_off0 = renderQuad(false, true, 0.0f);
    auto nm_on0  = renderQuad(true,  true, 0.0f);
    const double nm_diff = PatchMadP2(nm_off0, nm_on0, W, H, 60, 100, 260, 165);

    std::printf("  [Phase2 SpecAA Railings HDR] peak: %.2f->%.2f | std: %.3f->%.3f | shimmer: %.3f->%.3f | HDR_fireflies(>3.0): %d->%d | nmMAD=%.2f\n",
                hmax_off, hmax_on, hstd_off, hstd_on, hshim_off, hshim_on, hdr_hot_off, hdr_hot_on, nm_diff);
    // Kaplanyan-Hill Specular AA dramatically suppresses HDR specular firefly peaks, variance, and shimmer!
    CHECK(hmax_off > 15.0);
    CHECK(hmax_on < hmax_off * 0.15);
    CHECK(hstd_on < hstd_off * 0.30);
    CHECK(hshim_on < hshim_off * 0.70);
    CHECK(hdr_hot_off >= 5 && hdr_hot_on == 0);
    CHECK(nm_diff > 5.0);

    // Part 2: Flat analytic surface (dNdx == dNdy == 0) => exact 0.00 sRGB parity (Issue #93 invariant!)
    auto flat_off = renderQuad(false, false, 0.0f);
    auto flat_on  = renderQuad(true,  false, 0.0f);
    const double flat_mad = PatchMadP2(flat_off, flat_on, W, H, 40, 100, 280, 170);
    std::printf("  [Phase2 SpecAA FlatPlane] flat_mad=%.4f (must be 0.0000)\n", flat_mad);
    CHECK(flat_mad <= 0.01);

    dev->Shutdown();
#endif
}

// ============================================================================
// Phase 2 Test B: Native-Res MetalFX Temporal AA (r.MetalFX.NativeAA=1) + Upgraded VioTAA
// Verifies 1.0x MTLFXTemporalScaler + reactive mask renders cleanly with
// MTL_DEBUG_LAYER=1, sharp edges, and zero camera-cut ghosting (Issue #143).
// ============================================================================
OOO_TEST(Phase2_MetalFXNativeAA_And_UpgradedVioTAA) {
#if !defined(__APPLE__)
    OOO_SKIP_TEST("Phase2_MetalFXNativeAA_And_UpgradedVioTAA: requires Apple Metal 3 hardware");
#else
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        OOO_SKIP_TEST("Phase2_MetalFXNativeAA_And_UpgradedVioTAA: no bare-metal Apple Silicon GPU");
    }
    auto dev = CreateMetalRHIDevice();
    const int W = 320, H = 180;
    CHECK(dev && dev->Initialize(W, H, true, nullptr));

    // Build two distinct high-contrast scenes: scene A (bright cyan floor + checkerboard) vs scene B (warm red floor)
    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    BuildHorizontalQuadP2(verts, idx, 400.0f, 400.0f, 0.0f, 12.0f);
    const Uuid7 mesh_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()), idx.data(), static_cast<uint32_t>(idx.size()), 1u));

    const int TW = 64, TH = 64;
    std::vector<uint8_t> checker(static_cast<size_t>(TW) * TH * 4u, 255u);
    for (int y = 0; y < TH; ++y) {
        for (int x = 0; x < TW; ++x) {
            const bool hi = (((x / 8) + (y / 8)) & 1) != 0;
            const size_t i = (static_cast<size_t>(y) * TW + x) * 4u;
            checker[i + 0] = hi ? 240u : 28u;
            checker[i + 1] = hi ? 240u : 28u;
            checker[i + 2] = hi ? 240u : 28u;
            checker[i + 3] = 255u;
        }
    }
    const Uuid7 chk_tex = Uuid7::New();
    CHECK(dev->UploadTextureRGBA8Ex(chk_tex, TW, TH, checker.data(), true));

    static constexpr float kHaltonX[8] = {0.5f, 0.25f, 0.75f, 0.125f, 0.625f, 0.375f, 0.875f, 0.0625f};
    static constexpr float kHaltonY[8] = {0.3333f, 0.6667f, 0.1111f, 0.4444f, 0.7778f, 0.2222f, 0.5556f, 0.8889f};
    std::vector<GpuSkinDispatchItem> no_skin;
    std::vector<GpuDecalItem> no_decals;
    std::vector<GpuHudQuad> no_hud;

    // Measure baseline unstabilized jitter MAD (TAA off) to verify both Upgraded VioTAA and MetalFX NativeAA dramatically reduce flicker
    double baseline_jitter_mad = 0.0;
    {
        dev->SetNativeTemporalAAEnabled(false);
        const float eye_a[3] = {-240.0f, 0.0f, 150.0f};
        const float at_a[3]  = {  60.0f, 0.0f,   0.0f};
        const float sun[3]   = {  0.3f,  0.2f, 0.93f};
        RenderDrawItem draw_a{};
        draw_a.mesh_id = mesh_id; draw_a.texture_id = chk_tex;
        draw_a.index_count = static_cast<uint32_t>(idx.size());
        draw_a.vertex_count = static_cast<uint32_t>(verts.size());
        draw_a.uniforms.model = MakeIdentityP2();
        draw_a.uniforms.base_color[0] = 0.85f; draw_a.uniforms.base_color[1] = 0.95f;
        draw_a.uniforms.base_color[2] = 1.0f;  draw_a.uniforms.base_color[3] = 1.0f;
        draw_a.uniforms.material_params[0] = 0.35f; draw_a.uniforms.material_params[3] = 2.0f;
        std::vector<uint8_t> b6, b7;
        for (int f = 6; f <= 7; ++f) {
            const float jx = (kHaltonX[f] - 0.5f) * (2.0f / W);
            const float jy = (kHaltonY[f] - 0.5f) * (2.0f / H);
            GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye_a, at_a, sun, 2.8f, 1.4f, kRhiAaaFlagSpecularAA, jx, jy, 0.0f);
            std::vector<RenderDrawItem> draws = {draw_a};
            CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
            int rw = 0, rh = 0;
            CHECK(dev->ReadbackColorRGBA8(f == 6 ? b6 : b7, rw, rh));
        }
        baseline_jitter_mad = PatchMadP2(b6, b7, W, H, 60, 95, 260, 165);
    }

    auto runTaaMode = [&](bool native_metalfx, const char* label, double max_stab_mad) {
        dev->SetNativeTemporalAAEnabled(native_metalfx);
        CHECK(dev->IsNativeTemporalAAEnabled() == native_metalfx);

        const float eye_a[3] = {-240.0f, 0.0f, 150.0f};
        const float at_a[3]  = {  60.0f, 0.0f,   0.0f};
        const float sun[3]   = {  0.3f,  0.2f, 0.93f};

        RenderDrawItem draw_a{};
        draw_a.mesh_id = mesh_id;
        draw_a.texture_id = chk_tex;
        draw_a.index_count = static_cast<uint32_t>(idx.size());
        draw_a.vertex_count = static_cast<uint32_t>(verts.size());
        draw_a.uniforms.model = MakeIdentityP2();
        draw_a.uniforms.base_color[0] = 0.85f; draw_a.uniforms.base_color[1] = 0.95f;
        draw_a.uniforms.base_color[2] = 1.0f;  draw_a.uniforms.base_color[3] = 1.0f;
        draw_a.uniforms.material_params[0] = 0.35f;
        draw_a.uniforms.material_params[3] = 2.0f;

        std::vector<uint8_t> f6, f7;
        for (int f = 0; f < 8; ++f) {
            const float jx = (kHaltonX[f] - 0.5f) * (2.0f / W);
            const float jy = (kHaltonY[f] - 0.5f) * (2.0f / H);
            uint32_t flags = 8u | kRhiAaaFlagSpecularAA | (f == 0 ? kRhiAaaFlagCameraCut : 0u);
            GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye_a, at_a, sun, 2.8f, 1.4f, flags, jx, jy, 0.85f);
            std::vector<RenderDrawItem> draws = {draw_a};
            CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
            if (f == 6) { int rw = 0, rh = 0; CHECK(dev->ReadbackColorRGBA8(f6, rw, rh)); }
            if (f == 7) { int rw = 0, rh = 0; CHECK(dev->ReadbackColorRGBA8(f7, rw, rh)); }
        }
        double r, g, b, lm, lstd;
        PatchStatsP2(f7, W, H, 60, 95, 260, 165, r, g, b, lm, lstd);
        const double stab_mad = PatchMadP2(f6, f7, W, H, 60, 95, 260, 165);
        CHECK(lm > 20.0 && lm < 245.0);
        CHECK(lstd > 15.0);               // Crisp checkerboard edge contrast preserved!
        CHECK(stab_mad < max_stab_mad);   // Temporally stable across jittered frames!
        CHECK(stab_mad < baseline_jitter_mad * 0.55); // >45% shimmer reduction vs unstabilized!

        // Camera cut to completely different red surface -> must reset history cleanly with zero ghosting!
        RenderDrawItem draw_b = draw_a;
        draw_b.texture_id = Uuid7{};
        draw_b.uniforms.base_color[0] = 0.90f; draw_b.uniforms.base_color[1] = 0.12f;
        draw_b.uniforms.base_color[2] = 0.10f;
        draw_b.uniforms.material_params[3] = 0.0f;
        const float eye_b[3] = {240.0f, 0.0f, 160.0f};
        const float at_b[3]  = {-40.0f, 0.0f,   0.0f};

        std::vector<uint8_t> cut_f1, cut_steady;
        for (int f = 0; f < 6; ++f) {
            const float jx = (kHaltonX[f] - 0.5f) * (2.0f / W);
            const float jy = (kHaltonY[f] - 0.5f) * (2.0f / H);
            uint32_t flags = 8u | kRhiAaaFlagSpecularAA | (f == 0 ? kRhiAaaFlagCameraCut : 0u);
            GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye_b, at_b, sun, 2.8f, 1.4f, flags, jx, jy, 0.85f);
            std::vector<RenderDrawItem> draws = {draw_b};
            CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
            int rw = 0, rh = 0;
            if (f == 0) CHECK(dev->ReadbackColorRGBA8(cut_f1, rw, rh));
            if (f == 5) CHECK(dev->ReadbackColorRGBA8(cut_steady, rw, rh));
        }
        const double cut_mad = PatchMadP2(cut_f1, cut_steady, W, H, 80, 100, 240, 160);
        double cr, cg, cb, cl, cs;
        PatchStatsP2(cut_f1, W, H, 80, 100, 240, 160, cr, cg, cb, cl, cs);
        std::printf("  [Phase2 %s] mean=%.1f std=%.1f stabMAD=%.2f cutMAD=%.2f cutRGB=(%.1f,%.1f,%.1f)\n",
                    label, lm, lstd, stab_mad, cut_mad, cr, cg, cb);
        CHECK(cr > cb + 50.0);
        CHECK(cut_mad < 4.5);
    };

    std::printf("  [Phase2 TAA BaselineNoTAA] jitterMAD=%.2f\n", baseline_jitter_mad);
    CHECK(baseline_jitter_mad > 20.0);
    runTaaMode(false, "UpgradedVioTAA", 15.0);
    runTaaMode(true,  "MetalFX_NativeAA_1.0x", 4.0);

    // Mid-session TAA disable -> re-enable while NativeAA=1 (without CameraCut flag!):
    // MetalFX must cleanly reset history rather than ghosting the pre-disable bright cyan frame!
    {
        const float eye_a[3] = {-240.0f, 0.0f, 150.0f};
        const float at_a[3]  = {  60.0f, 0.0f,   0.0f};
        const float sun[3]   = {  0.3f,  0.2f, 0.93f};
        RenderDrawItem d_cyan{};
        d_cyan.mesh_id = mesh_id; d_cyan.index_count = static_cast<uint32_t>(idx.size()); d_cyan.vertex_count = static_cast<uint32_t>(verts.size());
        d_cyan.uniforms.model = MakeIdentityP2();
        d_cyan.uniforms.base_color[0] = 0.05f; d_cyan.uniforms.base_color[1] = 0.90f; d_cyan.uniforms.base_color[2] = 0.95f; d_cyan.uniforms.base_color[3] = 1.0f;
        d_cyan.uniforms.material_params[0] = 0.50f;
        for (int f = 0; f < 4; ++f) {
            GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye_a, at_a, sun, 2.8f, 1.4f, 8u | kRhiAaaFlagSpecularAA | (f == 0 ? kRhiAaaFlagCameraCut : 0u), 0.0f, 0.0f, 0.85f);
            CHECK(dev->RenderFrameAAA(fc, no_skin, {d_cyan}, no_decals, no_hud, nullptr));
        }
        // 1 frame with TAA disabled (bit 8 off) on a red surface
        RenderDrawItem d_red = d_cyan;
        d_red.uniforms.base_color[0] = 0.92f; d_red.uniforms.base_color[1] = 0.08f; d_red.uniforms.base_color[2] = 0.06f;
        GpuFrameConstants fc_off = MakeBasicFrameP2(W, H, eye_a, at_a, sun, 2.8f, 1.4f, kRhiAaaFlagSpecularAA, 0.0f, 0.0f, 0.0f);
        CHECK(dev->RenderFrameAAA(fc_off, no_skin, {d_red}, no_decals, no_hud, nullptr));
        // Re-enable TAA WITHOUT CameraCut flag -> must reset MetalFX (no cyan ghost!)
        GpuFrameConstants fc_on = MakeBasicFrameP2(W, H, eye_a, at_a, sun, 2.8f, 1.4f, 8u | kRhiAaaFlagSpecularAA, 0.0f, 0.0f, 0.85f);
        CHECK(dev->RenderFrameAAA(fc_on, no_skin, {d_red}, no_decals, no_hud, nullptr));
        std::vector<uint8_t> re_rgba; int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(re_rgba, rw, rh));
        double rr, rg, rb, rl, rs;
        PatchStatsP2(re_rgba, rw, rh, 80, 100, 240, 160, rr, rg, rb, rl, rs);
        CHECK(rr > rb + 80.0 && rr > rg + 60.0);

        // Dynamic Resize + RenderScale toggle while NativeAA=1 (must stay validation-clean!)
        dev->Resize(400, 224);
        dev->SetRenderScale(0.75f);
        GpuFrameConstants fc_rs = MakeBasicFrameP2(400, 224, eye_a, at_a, sun, 2.8f, 1.4f, 8u | kRhiAaaFlagSpecularAA, 0.0f, 0.0f, 0.85f);
        CHECK(dev->RenderFrameAAA(fc_rs, no_skin, {d_red}, no_decals, no_hud, nullptr));
        dev->SetRenderScale(1.0f);
        CHECK(dev->RenderFrameAAA(fc_rs, no_skin, {d_red}, no_decals, no_hud, nullptr));
    }

    dev->SetNativeTemporalAAEnabled(false);
    dev->Shutdown();
#endif
}

// ============================================================================
// Phase 2 Test C: Ray-Traced Water & Glass Refraction + Physical Beer-Lambert Absorption
// Proves shallow vs deep water absorbs red fastest (turquoise shift), thin clear
// window glass preserves Bistro storefront clarity, and thick tinted glass absorbs.
// ============================================================================
OOO_TEST(Phase2_RTWaterGlassBeerLambertRefraction) {
#if !defined(__APPLE__)
    OOO_SKIP_TEST("Phase2_RTWaterGlassBeerLambertRefraction: requires Apple Metal 3 hardware");
#else
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        OOO_SKIP_TEST("Phase2_RTWaterGlassBeerLambertRefraction: no bare-metal Apple Silicon GPU");
    }
    auto dev = CreateMetalRHIDevice();
    const int W = 320, H = 180;
    CHECK(dev && dev->Initialize(W, H, true, nullptr));

    std::vector<GpuVertex> floor_v, water_v;
    std::vector<uint32_t> floor_i, water_i;
    BuildHorizontalQuadP2(floor_v, floor_i, 600.0f, 600.0f, 0.0f, 1.0f);
    BuildHorizontalQuadP2(water_v, water_i, 500.0f, 500.0f, 0.0f, 4.0f);
    const Uuid7 floor_id = Uuid7::New();
    const Uuid7 water_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(floor_id, floor_v.data(), static_cast<uint32_t>(floor_v.size()), floor_i.data(), static_cast<uint32_t>(floor_i.size()), 1u));
    CHECK(dev->UploadStaticMesh(water_id, water_v.data(), static_cast<uint32_t>(water_v.size()), water_i.data(), static_cast<uint32_t>(water_i.size()), 1u));

    const GpuRayTracingCapabilities rt_caps = dev->GetRayTracingCapabilities();
    const bool rt_api_supported = rt_caps.api_supported;
    const char* rt_accel_tier_label = "Unavailable";
    if (rt_api_supported) {
        switch (rt_caps.acceleration_tier) {
            case ERayTracingAccelerationTier::DedicatedHardware: rt_accel_tier_label = "DedicatedHardware"; break;
            case ERayTracingAccelerationTier::ShaderEmulated:    rt_accel_tier_label = "ShaderEmulated";    break;
            case ERayTracingAccelerationTier::Unknown:           rt_accel_tier_label = "Unknown";           break;
            case ERayTracingAccelerationTier::Unsupported:
            default:                                             rt_accel_tier_label = "Unavailable";       break;
        }
    }
    if (rt_api_supported) {
        CHECK(dev->BuildRayTracingBLAS(floor_id));
    }

    std::vector<GpuSkinDispatchItem> no_skin;
    std::vector<GpuDecalItem> no_decals;
    std::vector<GpuHudQuad> no_hud;

    // Issue #154: Dedicated TLAS-only refracted target fixture that proves the ray path is genuinely active
    // and that BuildRayTracingTLAS({}) clears stale TLAS state (cannot be satisfied by screen-space fallback!).
    bool ray_path_active = false;
    if (rt_api_supported) {
        std::vector<GpuVertex> target_v;
        std::vector<uint32_t> target_i;
        BuildHorizontalQuadP2(target_v, target_i, 420.0f, 420.0f, 0.0f, 1.0f);
        const Uuid7 target_id = Uuid7::New();
        CHECK(dev->UploadStaticMesh(target_id, target_v.data(), static_cast<uint32_t>(target_v.size()),
                                    target_i.data(), static_cast<uint32_t>(target_i.size()), 1u));
        CHECK(dev->BuildRayTracingBLAS(target_id));

        enum class TlasProbeMode { Populated, ClearedEmpty, ClearedInvalidOnly };
        auto runTlasOnlyProbe = [&](bool request_rt_flag, TlasProbeMode tlas_mode,
                                    double& out_r, double& out_g, double& out_b) {
            const float eye[3] = {-110.0f, 0.0f, 285.0f};
            const float at[3]  = {  35.0f, 0.0f, 175.0f};
            const float sun[3] = {  0.15f, 0.10f, 0.98f};

            // Dark neutral rasterized floor at z=0 (ONLY floor + water are rasterized; target is NOT in draws!)
            RenderDrawItem fl{};
            fl.mesh_id = floor_id;
            fl.index_count = static_cast<uint32_t>(floor_i.size());
            fl.vertex_count = static_cast<uint32_t>(floor_v.size());
            fl.uniforms.model = MakeIdentityP2();
            fl.uniforms.base_color[0] = 0.04f; fl.uniforms.base_color[1] = 0.04f;
            fl.uniforms.base_color[2] = 0.04f; fl.uniforms.base_color[3] = 1.0f;
            fl.uniforms.material_params[0] = 0.85f;

            RenderDrawItem wa{};
            wa.mesh_id = water_id;
            wa.translucent = true;
            wa.index_count = static_cast<uint32_t>(water_i.size());
            wa.vertex_count = static_cast<uint32_t>(water_v.size());
            wa.uniforms.model = MakeTranslationP2(0.0f, 0.0f, 200.0f);
            wa.uniforms.base_color[0] = 0.05f; wa.uniforms.base_color[1] = 0.22f;
            wa.uniforms.base_color[2] = 0.30f; wa.uniforms.base_color[3] = 0.72f;
            wa.uniforms.material_params[0] = 0.05f;
            wa.uniforms.material_flags[2] = 1.0f; // water domain

            if (tlas_mode == TlasProbeMode::Populated) {
                RtInstanceDesc fl_inst{};
                fl_inst.mesh_id = floor_id;
                fl_inst.transform = MakeIdentityP2();
                fl_inst.albedo[0] = 0.04f; fl_inst.albedo[1] = 0.04f; fl_inst.albedo[2] = 0.04f;
                fl_inst.roughness = 0.85f;
                fl_inst.first_index = 0u;
                fl_inst.index_count = static_cast<uint32_t>(floor_i.size());

                // Distinctive bright magenta emissive target placed ONLY in RT TLAS beneath water (z=175)
                RtInstanceDesc tgt_inst{};
                tgt_inst.mesh_id = target_id;
                tgt_inst.transform = MakeTranslationP2(0.0f, 0.0f, 175.0f);
                tgt_inst.albedo[0] = 0.95f; tgt_inst.albedo[1] = 0.10f; tgt_inst.albedo[2] = 0.90f;
                tgt_inst.emissive[0] = 5.0f; tgt_inst.emissive[1] = 0.3f; tgt_inst.emissive[2] = 4.0f;
                tgt_inst.roughness = 0.40f;
                tgt_inst.first_index = 0u;
                tgt_inst.index_count = static_cast<uint32_t>(target_i.size());

                CHECK(dev->BuildRayTracingTLAS({fl_inst, tgt_inst}));
                CHECK(dev->HasRayTracingTLAS());
            } else if (tlas_mode == TlasProbeMode::ClearedEmpty) {
                CHECK(!dev->BuildRayTracingTLAS({}));
                CHECK(!dev->HasRayTracingTLAS());
            } else {
                RtInstanceDesc bad_inst{};
                bad_inst.mesh_id = Uuid7::New(); // never uploaded / no BLAS
                bad_inst.transform = MakeIdentityP2();
                CHECK(!dev->BuildRayTracingTLAS({bad_inst}));
                CHECK(!dev->HasRayTracingTLAS());
            }

            const uint32_t flags = kRhiAaaFlagSpecularAA | (request_rt_flag ? 64u : 0u);
            GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 3.2f, 1.4f, flags);
            std::vector<RenderDrawItem> draws = {fl, wa};
            CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
            std::vector<uint8_t> rgba;
            int rw = 0, rh = 0;
            CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
            double lm, ls;
            PatchStatsP2(rgba, rw, rh, 110, 75, 210, 135, out_r, out_g, out_b, lm, ls);
        };

        double rt_r = 0.0, rt_g = 0.0, rt_b = 0.0;
        double ss_r = 0.0, ss_g = 0.0, ss_b = 0.0;
        double clr_r = 0.0, clr_g = 0.0, clr_b = 0.0;
        double inv_r = 0.0, inv_g = 0.0, inv_b = 0.0;
        // (a) Ray path enabled + populated TLAS containing TLAS-only magenta target
        runTlasOnlyProbe(true,  TlasProbeMode::Populated,          rt_r,  rt_g,  rt_b);
        // (b) Screen-space fallback (flag 64u OFF, even with TLAS populated) -> target MUST NOT appear
        runTlasOnlyProbe(false, TlasProbeMode::Populated,          ss_r,  ss_g,  ss_b);
        // (c) Ray path requested (flag 64u ON) + BuildRayTracingTLAS({}) -> target MUST be LOST!
        runTlasOnlyProbe(true,  TlasProbeMode::ClearedEmpty,       clr_r, clr_g, clr_b);
        // (d) Re-populate TLAS, then pass non-empty invalid-mesh list -> stale TLAS MUST ALSO be cleared!
        double repop_r = 0.0, repop_g = 0.0, repop_b = 0.0;
        runTlasOnlyProbe(true,  TlasProbeMode::Populated,          repop_r, repop_g, repop_b);
        runTlasOnlyProbe(true,  TlasProbeMode::ClearedInvalidOnly, inv_r,   inv_g,   inv_b);

        ray_path_active = (rt_r > ss_r + 35.0) && (rt_b > ss_b + 25.0);
        std::printf("  [Phase2 Water RT Probe] requested_ray_path=true ray_path_active=%s acceleration_tier=%s | (a)RT_TLAS=(%.1f,%.1f,%.1f) (b)ScreenSpace=(%.1f,%.1f,%.1f) (c)RT_ClearedTLAS=(%.1f,%.1f,%.1f) (d)RT_InvalidCleared=(%.1f,%.1f,%.1f)\n",
                    ray_path_active ? "true" : "false", rt_accel_tier_label,
                    rt_r, rt_g, rt_b, ss_r, ss_g, ss_b, clr_r, clr_g, clr_b, inv_r, inv_g, inv_b);

        // Strict Issue #154 assertions:
        CHECK(ray_path_active);
        CHECK(rt_r > ss_r + 35.0);
        CHECK(rt_b > ss_b + 25.0);
        CHECK(repop_r > ss_r + 35.0);
        CHECK(ss_r < rt_r - 35.0);
        CHECK(clr_r < rt_r - 35.0);
        CHECK(clr_b < rt_b - 25.0);
        CHECK(std::abs(clr_r - ss_r) < 5.0);
        CHECK(std::abs(clr_g - ss_g) < 5.0);
        CHECK(std::abs(clr_b - ss_b) < 5.0);
        CHECK(inv_r < rt_r - 35.0);
        CHECK(std::abs(inv_r - ss_r) < 5.0);
        CHECK(std::abs(inv_g - ss_g) < 5.0);
        CHECK(std::abs(inv_b - ss_b) < 5.0);
    } else {
        std::printf("  [Phase2 Water RT Probe] requested_ray_path=false ray_path_active=false acceleration_tier=%s (ray-traced refraction skipped: RT API unsupported)\n",
                    rt_accel_tier_label);
    }

    auto renderWaterDepth = [&](float water_z_cm, bool use_rt, double& out_r, double& out_g, double& out_b) {
        const float eye[3] = {-180.0f, 0.0f, water_z_cm + 220.0f};
        const float at[3]  = {  60.0f, 0.0f, water_z_cm - 20.0f};
        const float sun[3] = {  0.15f, 0.10f, 0.98f};

        RenderDrawItem fl{};
        fl.mesh_id = floor_id;
        fl.index_count = static_cast<uint32_t>(floor_i.size());
        fl.vertex_count = static_cast<uint32_t>(floor_v.size());
        fl.uniforms.model = MakeIdentityP2();
        fl.uniforms.base_color[0] = 0.95f; fl.uniforms.base_color[1] = 0.95f;
        fl.uniforms.base_color[2] = 0.95f; fl.uniforms.base_color[3] = 1.0f;
        fl.uniforms.material_params[0] = 0.80f;

        RenderDrawItem wa{};
        wa.mesh_id = water_id;
        wa.translucent = true;
        wa.index_count = static_cast<uint32_t>(water_i.size());
        wa.vertex_count = static_cast<uint32_t>(water_v.size());
        wa.uniforms.model = MakeTranslationP2(0.0f, 0.0f, water_z_cm);
        wa.uniforms.base_color[0] = 0.06f; wa.uniforms.base_color[1] = 0.30f;
        wa.uniforms.base_color[2] = 0.38f; wa.uniforms.base_color[3] = 0.72f;
        wa.uniforms.material_params[0] = 0.06f;
        wa.uniforms.material_flags[2] = 1.0f; // water domain

        if (rt_api_supported) {
            if (use_rt) {
                RtInstanceDesc inst{};
                inst.mesh_id = floor_id;
                inst.transform = MakeIdentityP2();
                inst.albedo[0] = 0.95f; inst.albedo[1] = 0.95f; inst.albedo[2] = 0.95f;
                inst.roughness = 0.80f;
                inst.first_index = 0u;
                inst.index_count = static_cast<uint32_t>(floor_i.size());
                CHECK(dev->BuildRayTracingTLAS({inst}));
            } else {
                CHECK(!dev->BuildRayTracingTLAS({}));
            }
        }
        // Bit 6 (64u) enables RT TLAS (NOT bit 4 / 16u which is fog!)
        const uint32_t flags = kRhiAaaFlagSpecularAA | (use_rt && rt_api_supported ? 64u : 0u);
        GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 3.2f, 1.4f, flags);
        std::vector<RenderDrawItem> draws = {fl, wa};
        CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
        std::vector<float> hdr;
        int hw = 0, hh = 0;
        CHECK(dev->ReadbackHdrColorRGBA16F(hdr, hw, hh));
        for (float v : hdr) {
            CHECK(std::isfinite(v));
        }
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
        double lm, ls;
        PatchStatsP2(rgba, rw, rh, 110, 75, 210, 135, out_r, out_g, out_b, lm, ls);
    };

    // Test both RT refraction ray path (when supported) and screen-space depth-buffer fallback!
    for (int mode = 0; mode < (rt_api_supported ? 2 : 1); ++mode) {
        const bool use_rt = (mode == 1);
        double sr, sg, sb, dr, dg, db;
        renderWaterDepth(15.0f,  use_rt, sr, sg, sb);  // shallow 0.15 m
        renderWaterDepth(420.0f, use_rt, dr, dg, db);  // deep 4.20 m
        const double shallow_br = sb - sr;
        const double deep_br    = db - dr;
        const double shallow_ratio = sb / std::max(sr, 1.0);
        const double deep_ratio    = db / std::max(dr, 1.0);
        std::printf("  [Phase2 Water requested_ray_path=%s ray_path_active=%s acceleration_tier=%s] shallow(0.15m)=(%.1f,%.1f,%.1f) deep(4.20m)=(%.1f,%.1f,%.1f) B/R: %.2f -> %.2f\n",
                    use_rt ? "true" : "false",
                    (use_rt && ray_path_active) ? "true" : "false",
                    rt_accel_tier_label,
                    sr, sg, sb, dr, dg, db, shallow_ratio, deep_ratio);
        // Beer-Lambert: deep water absorbs red much faster than blue!
        CHECK(dr < sr - 20.0);
        CHECK(deep_br > shallow_br + 12.0);
        CHECK(deep_ratio > shallow_ratio * 1.35);
    }

    // Physical Snell IOR 1.333 refraction shift + Phase 1 bindless textured underwater floor:
    // A bright white bar at z=0 viewed obliquely through water at z=120cm MUST shift upward on screen
    // (smaller screen Y -> shallower apparent depth, exact Snell sin(theta2) = sin(theta1) / 1.333)!
    {
        const int TW = 64, TH = 64;
        std::vector<uint8_t> stripe_tex(static_cast<size_t>(TW) * TH * 4u, 255u);
        for (int y = 0; y < TH; ++y) {
            for (int x = 0; x < TW; ++x) {
                // Bright vertical stripe in U around u=0.50 (maps to x around 0 on the -600..600 floor)
                const bool bright = (x >= 28 && x <= 35);
                const size_t i = (static_cast<size_t>(y) * TW + x) * 4u;
                const uint8_t c = bright ? 250u : 22u;
                stripe_tex[i + 0] = c; stripe_tex[i + 1] = c; stripe_tex[i + 2] = c; stripe_tex[i + 3] = 255u;
            }
        }
        const Uuid7 stripe_id = Uuid7::New();
        CHECK(dev->UploadTextureRGBA8Ex(stripe_id, TW, TH, stripe_tex.data(), true));

        auto measureStripeCentroidY = [&](bool with_water, bool use_rt) -> double {
            const float eye[3] = {-240.0f, 0.0f, 290.0f};
            const float at[3]  = {  60.0f, 0.0f,  40.0f};
            const float sun[3] = {  0.10f, 0.05f, 0.99f};

            RenderDrawItem fl{};
            fl.mesh_id = floor_id;
            fl.texture_id = stripe_id;
            fl.index_count = static_cast<uint32_t>(floor_i.size());
            fl.vertex_count = static_cast<uint32_t>(floor_v.size());
            fl.uniforms.model = MakeIdentityP2();
            fl.uniforms.base_color[0] = 1.0f; fl.uniforms.base_color[1] = 1.0f;
            fl.uniforms.base_color[2] = 1.0f; fl.uniforms.base_color[3] = 1.0f;
            fl.uniforms.material_params[0] = 0.85f;
            fl.uniforms.material_params[3] = 2.0f;

            std::vector<RenderDrawItem> draws = {fl};
            if (with_water) {
                RenderDrawItem wa{};
                wa.mesh_id = water_id;
                wa.translucent = true;
                wa.index_count = static_cast<uint32_t>(water_i.size());
                wa.vertex_count = static_cast<uint32_t>(water_v.size());
                wa.uniforms.model = MakeTranslationP2(0.0f, 0.0f, 110.0f);
                wa.uniforms.base_color[0] = 0.05f; wa.uniforms.base_color[1] = 0.25f;
                wa.uniforms.base_color[2] = 0.32f; wa.uniforms.base_color[3] = 0.65f;
                wa.uniforms.material_params[0] = 0.05f;
                wa.uniforms.material_flags[2] = 1.0f;
                draws.push_back(wa);
            }
            if (rt_api_supported) {
                if (use_rt) {
                    RtInstanceDesc inst{};
                    inst.mesh_id = floor_id;
                    inst.transform = MakeIdentityP2();
                    inst.albedo[0] = 1.0f; inst.albedo[1] = 1.0f; inst.albedo[2] = 1.0f;
                    inst.texture_id = stripe_id;
                    inst.tex_is_srgb = true;
                    inst.roughness = 0.85f;
                    inst.index_count = static_cast<uint32_t>(floor_i.size());
                    CHECK(dev->BuildRayTracingTLAS({inst}));
                } else {
                    CHECK(!dev->BuildRayTracingTLAS({}));
                }
            }
            const uint32_t flags = kRhiAaaFlagSpecularAA | (use_rt && rt_api_supported ? 64u : 0u);
            GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 3.2f, 1.0f, flags);
            CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
            std::vector<uint8_t> rgba; int rw = 0, rh = 0;
            CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
            // Compute vertical centroid of bright band in central column strip [130..190], rows [35..170]
            double wsum = 0.0, ysum = 0.0;
            double min_g = 255.0;
            for (int y = 35; y < 170; ++y) {
                double row_g = 0.0;
                for (int x = 130; x < 190; ++x) row_g += rgba[(static_cast<size_t>(y) * rw + x) * 4u + 1u];
                min_g = std::min(min_g, row_g / 60.0);
            }
            for (int y = 35; y < 170; ++y) {
                double row_g = 0.0;
                for (int x = 130; x < 190; ++x) row_g += rgba[(static_cast<size_t>(y) * rw + x) * 4u + 1u];
                row_g /= 60.0;
                const double excess = std::max(0.0, row_g - (min_g + 25.0));
                ysum += excess * static_cast<double>(y);
                wsum += excess;
            }
            CHECK(wsum > 100.0);
            return ysum / std::max(wsum, 1e-6);
        };

        const double y_air = measureStripeCentroidY(false, false);
        const double y_ss  = measureStripeCentroidY(true,  false);
        const double y_rt  = rt_api_supported ? measureStripeCentroidY(true, true) : y_ss;
        std::printf("  [Phase2 Snell IOR 1.333 Shift Metal3 acceleration_tier=%s] airY=%.2f -> ssWaterY=%.2f (dY=%.2f) rtWaterY=%.2f (dY=%.2f)\n",
                    rt_accel_tier_label, y_air, y_ss, y_ss - y_air, y_rt, y_rt - y_air);
        // Snell's law makes submerged objects appear shallower (higher on screen = smaller Y)!
        CHECK(y_ss < y_air - 2.0);
        if (rt_api_supported) {
            CHECK(y_rt < y_air - 2.0);
        }
    }

    // Also verify Thin Clear Window Glass (alpha < 0.30) vs Thick Tinted Glass (alpha >= 0.30)
    auto renderGlass = [&](float tint_r, float tint_g, float tint_b, float alpha, double& out_r, double& out_g, double& out_b) {
        const float eye[3] = {-180.0f, 0.0f, 240.0f};
        const float at[3]  = {  60.0f, 0.0f,  20.0f};
        const float sun[3] = {  0.15f, 0.10f, 0.98f};
        RenderDrawItem fl{};
        fl.mesh_id = floor_id;
        fl.index_count = static_cast<uint32_t>(floor_i.size());
        fl.vertex_count = static_cast<uint32_t>(floor_v.size());
        fl.uniforms.model = MakeIdentityP2();
        fl.uniforms.base_color[0] = 0.92f; fl.uniforms.base_color[1] = 0.92f;
        fl.uniforms.base_color[2] = 0.92f; fl.uniforms.base_color[3] = 1.0f;
        fl.uniforms.material_params[0] = 0.80f;

        RenderDrawItem gl{};
        gl.mesh_id = water_id;
        gl.translucent = true;
        gl.index_count = static_cast<uint32_t>(water_i.size());
        gl.vertex_count = static_cast<uint32_t>(water_v.size());
        gl.uniforms.model = MakeTranslationP2(0.0f, 0.0f, 120.0f);
        gl.uniforms.base_color[0] = tint_r; gl.uniforms.base_color[1] = tint_g;
        gl.uniforms.base_color[2] = tint_b; gl.uniforms.base_color[3] = alpha;
        gl.uniforms.material_params[0] = 0.05f;
        gl.uniforms.material_flags[2] = 0.0f; // glass / generic translucent

        GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 3.0f, 1.4f, kRhiAaaFlagSpecularAA);
        std::vector<RenderDrawItem> draws = {fl, gl};
        CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
        double lm, ls;
        PatchStatsP2(rgba, rw, rh, 110, 75, 210, 135, out_r, out_g, out_b, lm, ls);
    };

    double cr, cg, cb, tr, tg, tb;
    renderGlass(0.95f, 0.97f, 1.0f, 0.14f, cr, cg, cb);  // thin clear architectural window glass
    renderGlass(0.12f, 0.85f, 0.25f, 0.60f, tr, tg, tb); // thick emerald-tinted glass
    std::printf("  [Phase2 Glass] thinClear=(%.1f,%.1f,%.1f) thickEmerald=(%.1f,%.1f,%.1f)\n",
                cr, cg, cb, tr, tg, tb);
    // Thin clear glass stays bright & nearly colorless; thick emerald glass absorbs red/blue via Beer-Lambert!
    CHECK(cr > 160.0 && cg > 160.0 && cb > 160.0);
    CHECK(tg > tr + 25.0 && tg > tb + 20.0);

    dev->Shutdown();
#endif
}

// ============================================================================
// Phase 2 Test D: Precomputed Hillaire 2020 Sky Atmosphere LUTs
// Runs live on BOTH Metal 3 AND MoltenVK Vulkan 1.3 (when ICD present).
// ============================================================================
OOO_TEST(Phase2_PrecomputedHillaireSkyAtmosphereLuts) {
    bool ran_any = false;
#if defined(__APPLE__)
    const auto cap = ProbeMetalDeviceCapabilities();
    if (cap.available && !cap.is_paravirtual) {
        auto mdev = CreateMetalRHIDevice();
        CHECK(mdev && mdev->Initialize(320, 180, true, nullptr));
        CHECK(VerifyHillaireSkyLutsOnDevice(mdev.get(), "Metal3"));
        mdev->Shutdown();
        ran_any = true;
    }
#endif
    const auto vk_info = QueryVulkanDeviceInfo();
    if (vk_info.available) {
        auto vdev = CreateVulkanRHIDevice();
        if (vdev && vdev->Initialize(320, 180, true, nullptr)) {
            if (GetVulkanRuntimeStats(vdev.get()).spirv_modules_compiled > 0u) {
                CHECK(VerifyHillaireSkyLutsOnDevice(vdev.get(), "Vulkan13"));
                ran_any = true;
            }
            vdev->Shutdown();
        }
    }
    if (!ran_any) {
        OOO_SKIP_TEST("Phase2_PrecomputedHillaireSkyAtmosphereLuts: no live Metal 3 or Vulkan 1.3 GPU on host");
    }
}

// ============================================================================
// Phase 2 Test E: Vulkan 1.3 16x Anisotropy & Uncompressed RGBA8 Mipmaps
// ============================================================================
OOO_TEST(Phase2_Vulkan13_Anisotropy16x_And_Rgba8Mipmaps) {
    const auto vk_info = QueryVulkanDeviceInfo();
    if (!vk_info.available) {
        OOO_SKIP_TEST("Phase2_Vulkan13_Anisotropy16x_And_Rgba8Mipmaps: no live Vulkan ICD on host");
    }
    const int W = 320, H = 180;
    auto vdev = CreateVulkanRHIDevice();
    if (!vdev || !vdev->Initialize(W, H, true, nullptr) ||
        GetVulkanRuntimeStats(vdev.get()).spirv_modules_compiled == 0u) {
        if (vdev) vdev->Shutdown();
        OOO_SKIP_TEST("Phase2_Vulkan13_Anisotropy16x_And_Rgba8Mipmaps: live Vulkan 1.3 SPIR-V runtime unavailable");
    }

    const float max_aniso = vdev->GetMaxSamplerAnisotropy();
    std::printf("  [Phase2 Vulkan13] maxSamplerAnisotropy=%.1f (device=%s)\n",
                max_aniso, vdev->DeviceName().c_str());
    CHECK(max_aniso >= 4.0f);

    // Upload a high-frequency 256x256 RGBA8 sRGB black/white checkerboard (2px squares -> strong mip averaging at distance)
    const int TW = 256, TH = 256;
    std::vector<uint8_t> chk(static_cast<size_t>(TW) * TH * 4u, 255u);
    for (int y = 0; y < TH; ++y) {
        for (int x = 0; x < TW; ++x) {
            const bool white = (((x / 2) + (y / 2)) & 1) != 0;
            const size_t i = (static_cast<size_t>(y) * TW + x) * 4u;
            const uint8_t c = white ? 255u : 0u;
            chk[i + 0] = c; chk[i + 1] = c; chk[i + 2] = c; chk[i + 3] = 255u;
        }
    }
    const Uuid7 tex_srgb = Uuid7::New();
    const Uuid7 tex_lin  = Uuid7::New();
    CHECK(vdev->UploadTextureRGBA8Ex(tex_srgb, TW, TH, chk.data(), true));
    CHECK(vdev->UploadTextureRGBA8Ex(tex_lin,  TW, TH, chk.data(), false));

    // Large oblique floor plane stretching far into the horizon (exercises mip chain + 16x anisotropic filtering)
    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    BuildHorizontalQuadP2(verts, idx, 4000.0f, 4000.0f, 0.0f, 32.0f);
    const Uuid7 mesh_id = Uuid7::New();
    CHECK(vdev->UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()), idx.data(), static_cast<uint32_t>(idx.size()), 1u));

    const float eye[3] = {-500.0f, 0.0f, 65.0f};
    const float at[3]  = { 800.0f, 0.0f,  0.0f};
    const float sun[3] = { 0.30f,  0.20f, 0.93f};
    GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 3.0f, 1.4f, kRhiAaaFlagSpecularAA);

    RenderDrawItem item{};
    item.mesh_id = mesh_id;
    item.texture_id = tex_srgb;
    item.index_count = static_cast<uint32_t>(idx.size());
    item.vertex_count = static_cast<uint32_t>(verts.size());
    item.uniforms.model = MakeIdentityP2();
    item.uniforms.base_color[0] = 1.0f; item.uniforms.base_color[1] = 1.0f;
    item.uniforms.base_color[2] = 1.0f; item.uniforms.base_color[3] = 1.0f;
    item.uniforms.material_params[0] = 0.85f;
    item.uniforms.material_params[3] = 2.0f;

    std::vector<GpuSkinDispatchItem> no_skin;
    std::vector<RenderDrawItem> draws = {item};
    std::vector<GpuDecalItem> no_decals;
    std::vector<GpuHudQuad> no_hud;
    CHECK(vdev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));

    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(vdev->ReadbackColorRGBA8(rgba, rw, rh));

    // Far oblique strip (just below horizon) should smoothly mip-filter to low variance (no harsh 0/255 aliasing!)
    double fr, fg, fb, fl, fstd;
    PatchStatsP2(rgba, rw, rh, 80, 96, 240, 114, fr, fg, fb, fl, fstd);
    // Near foreground should still show clear filtered checkerboard contrast
    double nr, ng, nb, nl, nstd;
    PatchStatsP2(rgba, rw, rh, 80, 148, 240, 174, nr, ng, nb, nl, nstd);
    std::printf("  [Phase2 Vulkan13 Mips] far(mean=%.1f,std=%.2f) near(mean=%.1f,std=%.2f)\n",
                fl, fstd, nl, nstd);
    CHECK(fl > 60.0 && fl < 220.0);
    CHECK(fstd < 18.0); // Smooth mipmapped far plane (unmipped checkerboard produces std > 55!)
    CHECK(nl > 40.0 && nl < 230.0);

    vdev->Shutdown();
}

// ============================================================================
// Phase 2 Review Adversarial Test 1: Metal 3 Custom Material + Standard PBR &
// Translucent RT Binding Isolation (Slot 22 texture3d vs texture2d<uint>, Buffer 11/12 RT TLAS)
// ============================================================================
OOO_TEST(Phase2_Metal3_CustomMaterialAndTranslucentRtBindingSafety) {
#if !defined(__APPLE__)
    OOO_SKIP_TEST("Phase2_Metal3_CustomMaterialAndTranslucentRtBindingSafety: requires Apple Metal 3");
#else
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual) {
        OOO_SKIP_TEST("Phase2_Metal3_CustomMaterialAndTranslucentRtBindingSafety: no bare-metal GPU");
    }
    auto dev = CreateMetalRHIDevice();
    const int W = 320, H = 180;
    CHECK(dev && dev->Initialize(W, H, true, nullptr));

    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    BuildHorizontalQuadP2(verts, idx, 300.0f, 300.0f, 0.0f, 2.0f);
    const Uuid7 mesh_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()), idx.data(), static_cast<uint32_t>(idx.size()), 1u));

    const bool hw_rt = dev->GetRayTracingCapabilities().api_supported;
    if (hw_rt) {
        CHECK(dev->BuildRayTracingBLAS(mesh_id));
        RtInstanceDesc inst{};
        inst.mesh_id = mesh_id;
        inst.transform = MakeIdentityP2();
        inst.albedo[0] = 0.8f; inst.albedo[1] = 0.8f; inst.albedo[2] = 0.8f;
        inst.roughness = 0.6f;
        inst.index_count = static_cast<uint32_t>(idx.size());
        CHECK(dev->BuildRayTracingTLAS({inst}));
    }

    // Compile a real custom material shader via MaterialCompiler
    UMaterialGraph g{};
    g.name = "Phase2SlotSafetyCustomMat";
    FMaterialExprNode col{};
    col.kind = EMaterialExprKind::Constant3;
    col.vec3_value[0] = 0.85f; col.vec3_value[1] = 0.35f; col.vec3_value[2] = 0.15f;
    g.BaseColor = g.AddNode(col);
    FMaterialExprNode rgh{};
    rgh.kind = EMaterialExprKind::Constant;
    rgh.scalar_value = 0.25f;
    g.Roughness = g.AddNode(rgh);
    auto compiled = CompileMaterialGraphFullPbrMsl(g);
    CHECK(compiled.ok);
    const Uuid7 custom_id = Uuid7::New();
    CHECK(dev->CompileCustomMaterialShader(custom_id, compiled.source));

    const float eye[3] = {-240.0f, 0.0f, 180.0f};
    const float at[3]  = {  60.0f, 0.0f,  20.0f};
    const float sun[3] = {  0.3f,  0.2f, 0.93f};
    // Enable fog (16u) + HW RT (64u) + SpecularAA so both sky_aerial_lut and pbr_translucent_rt_pso_ are active!
    GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 3.0f, 1.4f, 16u | 64u | kRhiAaaFlagSpecularAA);

    // Draw 0: Opaque custom material; Draw 1: Standard opaque PBR (must NOT collide on sky_aerial_lut slot!)
    RenderDrawItem d_custom_op{};
    d_custom_op.mesh_id = mesh_id;
    d_custom_op.custom_shader_id = custom_id;
    d_custom_op.index_count = static_cast<uint32_t>(idx.size());
    d_custom_op.vertex_count = static_cast<uint32_t>(verts.size());
    d_custom_op.uniforms.model = MakeTranslationP2(-120.0f, 0.0f, 0.0f);
    d_custom_op.uniforms.base_color[0] = 1.0f; d_custom_op.uniforms.base_color[1] = 1.0f;
    d_custom_op.uniforms.base_color[2] = 1.0f; d_custom_op.uniforms.base_color[3] = 1.0f;
    d_custom_op.uniforms.material_params[0] = 0.25f;

    RenderDrawItem d_std_op = d_custom_op;
    d_std_op.custom_shader_id = Uuid7{};
    d_std_op.uniforms.model = MakeTranslationP2(120.0f, 0.0f, 0.0f);
    d_std_op.uniforms.base_color[0] = 0.9f; d_std_op.uniforms.base_color[1] = 0.9f;
    d_std_op.uniforms.base_color[2] = 0.9f; d_std_op.uniforms.base_color[3] = 1.0f;

    // Draw 2: Translucent custom material; Draw 3: Translucent water using pbr_translucent_rt_pso_ (must NOT collide on RT buffers!)
    RenderDrawItem d_custom_tr = d_custom_op;
    d_custom_tr.translucent = true;
    d_custom_tr.uniforms.model = MakeTranslationP2(-120.0f, 0.0f, 40.0f);
    d_custom_tr.uniforms.base_color[3] = 0.55f;

    RenderDrawItem d_water_rt = d_std_op;
    d_water_rt.translucent = true;
    d_water_rt.uniforms.model = MakeTranslationP2(120.0f, 0.0f, 55.0f);
    d_water_rt.uniforms.base_color[0] = 0.08f; d_water_rt.uniforms.base_color[1] = 0.32f;
    d_water_rt.uniforms.base_color[2] = 0.40f; d_water_rt.uniforms.base_color[3] = 0.72f;
    d_water_rt.uniforms.material_params[0] = 0.06f;
    d_water_rt.uniforms.material_flags[2] = 1.0f;

    std::vector<GpuSkinDispatchItem> no_skin;
    std::vector<RenderDrawItem> draws = {d_custom_op, d_std_op, d_custom_tr, d_water_rt};
    std::vector<GpuDecalItem> no_decals;
    std::vector<GpuHudQuad> no_hud;
    CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK(rw == W && rh == H && rgba.size() == static_cast<size_t>(W) * H * 4u);
    dev->Shutdown();
#endif
}

// ============================================================================
// Phase 2 Review Adversarial Test 2: Vulkan 1.3 Live Water/Glass Beer-Lambert
// Refraction (including large near-clipped water plane!) under Validation Layers
// ============================================================================
OOO_TEST(Phase2_Vulkan13_WaterGlassBeerLambertRefraction) {
    const auto vk_info = QueryVulkanDeviceInfo();
    if (!vk_info.available) {
        OOO_SKIP_TEST("Phase2_Vulkan13_WaterGlassBeerLambertRefraction: no live Vulkan ICD");
    }
    const int W = 320, H = 180;
    auto dev = CreateVulkanRHIDevice();
    if (!dev || !dev->Initialize(W, H, true, nullptr) ||
        GetVulkanRuntimeStats(dev.get()).spirv_modules_compiled == 0u) {
        if (dev) dev->Shutdown();
        OOO_SKIP_TEST("Phase2_Vulkan13_WaterGlassBeerLambertRefraction: live Vulkan 1.3 unavailable");
    }

    std::vector<GpuVertex> floor_v, water_v;
    std::vector<uint32_t> floor_i, water_i;
    BuildHorizontalQuadP2(floor_v, floor_i, 600.0f, 600.0f, 0.0f, 1.0f);
    // Large quad extending BEHIND the camera at x=-180 so near vertices have clip.w < 0 (catches v_ndc post-divide bugs!)
    BuildHorizontalQuadP2(water_v, water_i, 500.0f, 500.0f, 0.0f, 4.0f);
    const Uuid7 floor_id = Uuid7::New();
    const Uuid7 water_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(floor_id, floor_v.data(), static_cast<uint32_t>(floor_v.size()), floor_i.data(), static_cast<uint32_t>(floor_i.size()), 1u));
    CHECK(dev->UploadStaticMesh(water_id, water_v.data(), static_cast<uint32_t>(water_v.size()), water_i.data(), static_cast<uint32_t>(water_i.size()), 1u));

    std::vector<GpuSkinDispatchItem> no_skin;
    std::vector<GpuDecalItem> no_decals;
    std::vector<GpuHudQuad> no_hud;

    auto renderWaterVk = [&](float water_z_cm, double& out_r, double& out_g, double& out_b) {
        const float eye[3] = {-180.0f, 0.0f, water_z_cm + 220.0f};
        const float at[3]  = {  60.0f, 0.0f, water_z_cm - 20.0f};
        const float sun[3] = {  0.15f, 0.10f, 0.98f};

        RenderDrawItem fl{};
        fl.mesh_id = floor_id;
        fl.index_count = static_cast<uint32_t>(floor_i.size());
        fl.vertex_count = static_cast<uint32_t>(floor_v.size());
        fl.uniforms.model = MakeIdentityP2();
        fl.uniforms.base_color[0] = 0.95f; fl.uniforms.base_color[1] = 0.95f;
        fl.uniforms.base_color[2] = 0.95f; fl.uniforms.base_color[3] = 1.0f;
        fl.uniforms.material_params[0] = 0.80f;

        RenderDrawItem wa{};
        wa.mesh_id = water_id;
        wa.translucent = true;
        wa.index_count = static_cast<uint32_t>(water_i.size());
        wa.vertex_count = static_cast<uint32_t>(water_v.size());
        wa.uniforms.model = MakeTranslationP2(0.0f, 0.0f, water_z_cm);
        wa.uniforms.base_color[0] = 0.06f; wa.uniforms.base_color[1] = 0.30f;
        wa.uniforms.base_color[2] = 0.38f; wa.uniforms.base_color[3] = 0.72f;
        wa.uniforms.material_params[0] = 0.06f;
        wa.uniforms.material_flags[2] = 1.0f;

        GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 3.2f, 1.4f, kRhiAaaFlagSpecularAA);
        std::vector<RenderDrawItem> draws = {fl, wa};
        CHECK(dev->RenderFrameAAA(fc, no_skin, draws, no_decals, no_hud, nullptr));
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
        double lm, ls;
        PatchStatsP2(rgba, rw, rh, 110, 75, 210, 135, out_r, out_g, out_b, lm, ls);
    };

    double sr, sg, sb, dr, dg, db;
    renderWaterVk(15.0f,  sr, sg, sb);
    renderWaterVk(420.0f, dr, dg, db);
    const double s_ratio = sb / std::max(sr, 1.0);
    const double d_ratio = db / std::max(dr, 1.0);
    std::printf("  [Phase2 Water Vulkan13] shallow(0.15m)=(%.1f,%.1f,%.1f) deep(4.20m)=(%.1f,%.1f,%.1f) B/R: %.2f -> %.2f\n",
                sr, sg, sb, dr, dg, db, s_ratio, d_ratio);
    CHECK(dr < sr - 20.0);
    CHECK((db - dr) > (sb - sr) + 12.0);
    CHECK(d_ratio > s_ratio * 1.35);

    // Also verify thin clear vs thick emerald glass Beer-Lambert on Vulkan 1.3
    auto renderGlassVk = [&](float tr, float tg, float tb, float alpha, double& out_r, double& out_g, double& out_b) {
        const float eye[3] = {-180.0f, 0.0f, 240.0f};
        const float at[3]  = {  60.0f, 0.0f,  20.0f};
        const float sun[3] = {  0.15f, 0.10f, 0.98f};
        RenderDrawItem fl{};
        fl.mesh_id = floor_id; fl.index_count = static_cast<uint32_t>(floor_i.size()); fl.vertex_count = static_cast<uint32_t>(floor_v.size());
        fl.uniforms.model = MakeIdentityP2();
        fl.uniforms.base_color[0] = 0.92f; fl.uniforms.base_color[1] = 0.92f; fl.uniforms.base_color[2] = 0.92f; fl.uniforms.base_color[3] = 1.0f;
        fl.uniforms.material_params[0] = 0.80f;

        RenderDrawItem gl{};
        gl.mesh_id = water_id; gl.translucent = true;
        gl.index_count = static_cast<uint32_t>(water_i.size()); gl.vertex_count = static_cast<uint32_t>(water_v.size());
        gl.uniforms.model = MakeTranslationP2(0.0f, 0.0f, 120.0f);
        gl.uniforms.base_color[0] = tr; gl.uniforms.base_color[1] = tg; gl.uniforms.base_color[2] = tb; gl.uniforms.base_color[3] = alpha;
        gl.uniforms.material_params[0] = 0.05f; gl.uniforms.material_flags[2] = 0.0f;

        GpuFrameConstants fc = MakeBasicFrameP2(W, H, eye, at, sun, 3.0f, 1.4f, kRhiAaaFlagSpecularAA);
        CHECK(dev->RenderFrameAAA(fc, no_skin, {fl, gl}, no_decals, no_hud, nullptr));
        std::vector<uint8_t> rgba; int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
        double lm, ls;
        PatchStatsP2(rgba, rw, rh, 110, 75, 210, 135, out_r, out_g, out_b, lm, ls);
    };
    double cr, cg, cb, er, eg, eb;
    renderGlassVk(0.95f, 0.97f, 1.0f, 0.14f, cr, cg, cb);
    renderGlassVk(0.12f, 0.85f, 0.25f, 0.60f, er, eg, eb);
    std::printf("  [Phase2 Glass Vulkan13] thinClear=(%.1f,%.1f,%.1f) thickEmerald=(%.1f,%.1f,%.1f)\n",
                cr, cg, cb, er, eg, eb);
    CHECK(cr > 160.0 && cg > 160.0 && cb > 160.0);
    CHECK(eg > er + 25.0 && eg > eb + 20.0);

    // Issue #154: Verify Vulkan BuildRayTracingTLAS({}) AND invalid-only lists actively clear stale TLAS state.
    {
        CHECK(dev->BuildRayTracingBLAS(floor_id));
        RtInstanceDesc inst{};
        inst.mesh_id = floor_id;
        inst.transform = MakeIdentityP2();
        inst.albedo[0] = 0.9f; inst.albedo[1] = 0.9f; inst.albedo[2] = 0.9f;
        inst.roughness = 0.8f;
        inst.index_count = static_cast<uint32_t>(floor_i.size());
        CHECK(dev->BuildRayTracingTLAS({inst}));
        CHECK(dev->HasRayTracingTLAS());
        CHECK(!dev->BuildRayTracingTLAS({}));
        CHECK(!dev->HasRayTracingTLAS());

        CHECK(dev->BuildRayTracingTLAS({inst}));
        CHECK(dev->HasRayTracingTLAS());
        RtInstanceDesc bad_inst{};
        bad_inst.mesh_id = Uuid7::New();
        bad_inst.transform = MakeIdentityP2();
        CHECK(!dev->BuildRayTracingTLAS({bad_inst}));
        CHECK(!dev->HasRayTracingTLAS());
    }

    dev->Shutdown();
}
