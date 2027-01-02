#include "test_framework.h"
#include "ooo/rhi.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/texture_decode.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_qa_parity.h"
#include "ooo/vio_texture_stream.h"
#include "ue/Engine/Engine.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedIntCVar {
    IConsoleVariable* var = nullptr;
    int prev = 0;
    ScopedIntCVar(const char* name, int value) {
        var = IConsoleManager::Get().FindConsoleVariable(name);
        if (var) {
            prev = var->GetInt();
            var->Set(value);
        }
    }
    ~ScopedIntCVar() {
        if (var) var->Set(prev);
    }
};

struct ScopedFloatCVar {
    IConsoleVariable* var = nullptr;
    float prev = 0.0f;
    ScopedFloatCVar(const char* name, float value) {
        var = IConsoleManager::Get().FindConsoleVariable(name);
        if (var) {
            prev = var->GetFloat();
            var->Set(value);
        }
    }
    ~ScopedFloatCVar() {
        if (var) var->Set(prev);
    }
};

void BuildQuadWithMeshletP4(std::vector<GpuVertex>& verts,
                            std::vector<uint32_t>& idx,
                            FVioMeshletMesh& mm,
                            float half_y,
                            float half_z) {
    verts.clear();
    idx.clear();
    mm = FVioMeshletMesh{};
    mm.lod_count = 1u;

    const float ys[4] = {-half_y, half_y, half_y, -half_y};
    const float zs[4] = {-half_z, -half_z, half_z, half_z};
    const float us[4] = {0.0f, 1.0f, 1.0f, 0.0f};
    const float vs[4] = {0.0f, 0.0f, 1.0f, 1.0f};
    const FVector3f n(-1.0f, 0.0f, 0.0f);

    for (int k = 0; k < 4; ++k) {
        GpuVertex gv{};
        gv.pos[0] = 0.0f;
        gv.pos[1] = ys[k];
        gv.pos[2] = zs[k];
        gv.u = us[k];
        gv.v = vs[k];
        gv.normal[0] = PackSNorm16(n.X);
        gv.normal[1] = PackSNorm16(n.Y);
        gv.normal[2] = PackSNorm16(n.Z);
        gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
        verts.push_back(gv);

        mm.lod_positions.push_back(FVector3f(0.0f, ys[k], zs[k]));
        mm.lod_normals.push_back(n);
        mm.lod_uvs.push_back(FVector2f(us[k], vs[k]));
        mm.lod_colors.push_back(FColor(255, 255, 255, 255));
    }
    idx = {0u, 2u, 1u, 0u, 3u, 2u};

    FVioMeshlet ml{};
    ml.vertex_offset = 0u;
    ml.vertex_count = 4u;
    ml.triangle_offset = 0u;
    ml.triangle_count = 2u;
    ml.bound_center[0] = 0.0f;
    ml.bound_center[1] = 0.0f;
    ml.bound_center[2] = 0.0f;
    ml.bound_radius = std::sqrt(half_y * half_y + half_z * half_z);
    ml.cone_axis[0] = n.X;
    ml.cone_axis[1] = n.Y;
    ml.cone_axis[2] = n.Z;
    ml.cone_cutoff = 1.0f;
    ml.lod_error = 0.0f;
    ml.parent_error = 1e30f;
    ml.lod_level = 0u;
    ml.group_id = 0u;
    mm.meshlets.push_back(ml);
    mm.meshlet_vertices = {0u, 1u, 2u, 3u};
    mm.meshlet_triangles = {0u, 2u, 1u, 0u, 3u, 2u};

    FVioMeshletGroup grp{};
    grp.parent_bound_radius = ml.bound_radius;
    grp.parent_error = 1e30f;
    grp.first_meshlet = 0u;
    grp.meshlet_count = 1u;
    mm.groups.push_back(grp);
}

void BuildSubdividedWavyMeshP4(std::vector<GpuVertex>& verts,
                              std::vector<uint32_t>& idx,
                              FVioMeshletMesh& mm,
                              int segs_y,
                              int segs_z,
                              float half_y,
                              float half_z) {
    verts.clear();
    idx.clear();
    std::vector<FVector3f> pos;
    std::vector<FVector3f> nrm;
    std::vector<FVector2f> uvs;
    std::vector<FColor> cols;

    const int vy = segs_y + 1;
    const int vz = segs_z + 1;
    pos.reserve(static_cast<size_t>(vy) * vz);
    nrm.reserve(static_cast<size_t>(vy) * vz);
    uvs.reserve(static_cast<size_t>(vy) * vz);
    cols.reserve(static_cast<size_t>(vy) * vz);
    verts.reserve(static_cast<size_t>(vy) * vz);

    for (int iz = 0; iz < vz; ++iz) {
        const float tz = static_cast<float>(iz) / static_cast<float>(segs_z);
        const float z = -half_z + tz * (2.0f * half_z);
        for (int iy = 0; iy < vy; ++iy) {
            const float ty = static_cast<float>(iy) / static_cast<float>(segs_y);
            const float y = -half_y + ty * (2.0f * half_y);
            const float wave = 6.0f * std::sin(ty * 12.56637f) * std::cos(tz * 12.56637f);
            const float dw_dy = 6.0f * (12.56637f / (2.0f * half_y)) * std::cos(ty * 12.56637f) * std::cos(tz * 12.56637f);
            const float dw_dz = -6.0f * (12.56637f / (2.0f * half_z)) * std::sin(ty * 12.56637f) * std::sin(tz * 12.56637f);
            FVector3f n(-1.0f, dw_dy, dw_dz);
            const float nl = std::sqrt(n.X * n.X + n.Y * n.Y + n.Z * n.Z);
            if (nl > 1e-5f) { n.X /= nl; n.Y /= nl; n.Z /= nl; }

            pos.emplace_back(wave, y, z);
            nrm.push_back(n);
            uvs.emplace_back(ty, tz);
            cols.emplace_back(255, 255, 255, 255);

            GpuVertex gv{};
            gv.pos[0] = wave; gv.pos[1] = y; gv.pos[2] = z;
            gv.u = ty; gv.v = tz;
            gv.normal[0] = PackSNorm16(n.X);
            gv.normal[1] = PackSNorm16(n.Y);
            gv.normal[2] = PackSNorm16(n.Z);
            gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
            verts.push_back(gv);
        }
    }

    idx.reserve(static_cast<size_t>(segs_y) * segs_z * 6u);
    for (int iz = 0; iz < segs_z; ++iz) {
        for (int iy = 0; iy < segs_y; ++iy) {
            const uint32_t v00 = static_cast<uint32_t>(iz * vy + iy);
            const uint32_t v10 = v00 + 1u;
            const uint32_t v01 = v00 + static_cast<uint32_t>(vy);
            const uint32_t v11 = v01 + 1u;
            idx.push_back(v00); idx.push_back(v11); idx.push_back(v10);
            idx.push_back(v00); idx.push_back(v01); idx.push_back(v11);
        }
    }

    BuildMeshletLodHierarchy(pos.data(), nrm.data(), uvs.data(),
                             static_cast<uint32_t>(pos.size()),
                             idx.data(), static_cast<uint32_t>(idx.size()),
                             mm, 4u, cols.data());
}

std::vector<uint8_t> MakeDistinctPatternRGBA8(int w, int h, int seed) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4u, 255u);
    const float hue = std::fmod(seed * 0.6180339887f, 1.0f);
    const float h6 = hue * 6.0f;
    const float x = 1.0f - std::fabs(std::fmod(h6, 2.0f) - 1.0f);
    float r = 0.0f, g = 0.0f, b = 0.0f;
    if (h6 < 1.0f) { r = 1.0f; g = x; }
    else if (h6 < 2.0f) { r = x; g = 1.0f; }
    else if (h6 < 3.0f) { g = 1.0f; b = x; }
    else if (h6 < 4.0f) { g = x; b = 1.0f; }
    else if (h6 < 5.0f) { r = x; b = 1.0f; }
    else { r = 1.0f; b = x; }

    // Ensure rich, distinctly non-white, non-black saturated base colors
    const uint8_t cr = static_cast<uint8_t>(std::clamp(45.0f + r * 185.0f, 35.0f, 235.0f));
    const uint8_t cg = static_cast<uint8_t>(std::clamp(35.0f + g * 180.0f, 25.0f, 225.0f));
    const uint8_t cb = static_cast<uint8_t>(std::clamp(40.0f + b * 185.0f, 30.0f, 230.0f));
    const int freq = 4 + (seed % 5) * 2;
    const int cell = std::max(4, w / freq);

    for (int y = 0; y < h; ++y) {
        for (int x_i = 0; x_i < w; ++x_i) {
            const bool alt = (((x_i / cell) + (y / cell)) & 1) != 0;
            const size_t o = (static_cast<size_t>(y) * w + x_i) * 4u;
            if (alt) {
                px[o + 0] = cr;
                px[o + 1] = cg;
                px[o + 2] = cb;
            } else {
                px[o + 0] = static_cast<uint8_t>(cr * 55 / 100);
                px[o + 1] = static_cast<uint8_t>(cg * 55 / 100);
                px[o + 2] = static_cast<uint8_t>(cb * 55 / 100);
            }
            px[o + 3] = 255u;
        }
    }
    return px;
}

std::vector<uint8_t> MakeDistinctNormalMapRGBA8(int w, int h, int seed) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4u, 255u);
    const float f = 2.0f + static_cast<float>(seed % 4);
    for (int y = 0; y < h; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(std::max(1, h));
        for (int x = 0; x < w; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(std::max(1, w));
            const float nx = 0.35f * std::sin(u * 6.2831853f * f + static_cast<float>(seed));
            const float ny = 0.35f * std::cos(v * 6.2831853f * f - static_cast<float>(seed));
            const float nz = std::sqrt(std::max(0.01f, 1.0f - nx * nx - ny * ny));
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            px[o + 0] = static_cast<uint8_t>(std::clamp((nx * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            px[o + 1] = static_cast<uint8_t>(std::clamp((ny * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            px[o + 2] = static_cast<uint8_t>(std::clamp((nz * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            px[o + 3] = 255u;
        }
    }
    return px;
}

GpuFrameConstants MakeFrameP4(int w, int h, float cam_x = 0.0f, uint32_t aaa_flags = kRhiAaaFlagSpecularAA) {
    GpuFrameConstants f{};
    const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1, h));
    const GpuMat4 view = MakeLookAtMatrixZUp(FVector(cam_x, 0.0, 0.0), FVector(cam_x + 200.0, 0.0, 0.0), FVector(0.0, 0.0, 1.0));
    const GpuMat4 proj = MakePerspectiveMatrixZUp(60.0f, aspect, 10.0f, 20000.0f);
    f.view_proj = MultiplyMat4(proj, view);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    f.camera_pos[0] = cam_x; f.camera_pos[1] = 0.0f; f.camera_pos[2] = 0.0f; f.camera_pos[3] = 1.0f;
    const double eye[3] = {static_cast<double>(cam_x), 0.0, 0.0};
    SetFrameCameraRelativeProjection(f, proj, eye, proj, eye);

    f.sun_dir[0] = -0.68f; f.sun_dir[1] = 0.34f; f.sun_dir[2] = 0.65f; f.sun_dir[3] = 2.6f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 0.96f; f.sun_color[2] = 0.90f; f.sun_color[3] = 1.4f;
    f.sky_color[0] = 0.16f; f.sky_color[1] = 0.34f; f.sky_color[2] = 0.78f; f.sky_color[3] = 0.0f;
    f.scene_tint[0] = f.scene_tint[1] = f.scene_tint[2] = f.scene_tint[3] = 1.0f;
    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;
    f.pp_fade_color[3] = 1.0f;
    f.post_params[2] = 10.0f;
    f.jitter_params[3] = static_cast<float>(aaa_flags);
    return f;
}

bool ReadbackFb(IRHIDevice* dev, std::vector<uint8_t>& out) {
    int rw = 0, rh = 0;
    return dev && dev->ReadbackColorRGBA8(out, rw, rh) && rw > 0 && rh > 0 &&
           out.size() == static_cast<size_t>(rw) * static_cast<size_t>(rh) * 4u;
}

double ComputeRgbaMad(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return 255.0;
    const size_t n = a.size() / 4u;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += std::fabs(static_cast<double>(a[i * 4 + 0]) - static_cast<double>(b[i * 4 + 0]));
        sum += std::fabs(static_cast<double>(a[i * 4 + 1]) - static_cast<double>(b[i * 4 + 1]));
        sum += std::fabs(static_cast<double>(a[i * 4 + 2]) - static_cast<double>(b[i * 4 + 2]));
    }
    return sum / (static_cast<double>(n) * 3.0);
}

bool SamplePatchMeanRgb(const std::vector<uint8_t>& fb, int w, int h,
                        int x0, int y0, int x1, int y1,
                        double& out_r, double& out_g, double& out_b) {
    x0 = std::clamp(x0, 0, w - 1); x1 = std::clamp(x1, x0 + 1, w);
    y0 = std::clamp(y0, 0, h - 1); y1 = std::clamp(y1, y0 + 1, h);
    double sr = 0.0, sg = 0.0, sb = 0.0;
    size_t cnt = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            sr += fb[o + 0]; sg += fb[o + 1]; sb += fb[o + 2];
            ++cnt;
        }
    }
    if (cnt == 0) return false;
    out_r = sr / cnt; out_g = sg / cnt; out_b = sb / cnt;
    return true;
}

} // namespace

// ============================================================================
// Test 1: Pillar 4A — Studio-Scale VisBuf (>32 Bindless Textures -> 60 Textures),
//         Per-Tile Material-Class Binning, Exact Raster-vs-VisBuf Parity & Cluster LOD Error Cut
// ============================================================================
OOO_TEST(Phase4_VisBuf_LargeBindlessTableMaterialBinningAndExactParity_Metal) {
#if !defined(__APPLE__)
    OOO_SKIP_TEST("Metal 3 live GPU test requires macOS Apple Silicon");
#else
    // Verify Phase 4 CVars are registered with exact expected defaults
    auto* cv_mip_stream = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Streaming.MipStreaming"));
    auto* cv_mip_bias   = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Streaming.MipBias"));
    auto* cv_max_up     = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Streaming.MaxUploadsPerFrame"));
    auto* cv_async      = IConsoleManager::Get().FindConsoleVariable(TEXT("r.AsyncCompute"));
    auto* cv_cluster_px = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioVisBuf.ClusterErrorPx"));
    CHECK(cv_mip_stream != nullptr && cv_mip_stream->GetInt() == 1);
    CHECK(cv_mip_bias != nullptr && cv_mip_bias->GetInt() == 0);
    CHECK(cv_max_up != nullptr && cv_max_up->GetInt() == 8);
    CHECK(cv_async != nullptr && cv_async->GetInt() == 1);
    CHECK(cv_cluster_px != nullptr && std::fabs(cv_cluster_px->GetFloat() - 1.0f) < 1e-4f);

    const int W = 640, H = 360;
    auto dev = CreateMetalRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(W, H, true, nullptr));

    // Upload 48 distinct textured meshes (8x6 grid with sky margin around borders -> empty tiles > 0)
    // plus 12 distinct normal maps -> 60 total unique bindless textures (well above old 32-tex cap!)
    const int kCols = 8, kRows = 6;
    const int kCount = kCols * kRows; // 48
    std::vector<GpuVertex> qverts;
    std::vector<uint32_t> qidx;
    FVioMeshletMesh qmm;
    BuildQuadWithMeshletP4(qverts, qidx, qmm, 16.0f, 12.0f);

    std::vector<Uuid7> mesh_ids(kCount);
    std::vector<Uuid7> alb_ids(kCount);
    std::vector<Uuid7> nrm_ids(12);
    for (int ni = 0; ni < 12; ++ni) {
        nrm_ids[ni] = Uuid7::New();
        auto nrm_px = MakeDistinctNormalMapRGBA8(64, 64, 200 + ni);
        CHECK(dev->UploadTextureRGBA8Ex(nrm_ids[ni], 64, 64, nrm_px.data(), false));
    }

    std::vector<RenderDrawItem> draws;
    draws.reserve(kCount);
    for (int i = 0; i < kCount; ++i) {
        mesh_ids[i] = Uuid7::New();
        alb_ids[i]  = Uuid7::New();
        CHECK(dev->UploadStaticMesh(mesh_ids[i], qverts.data(), static_cast<uint32_t>(qverts.size()),
                                    qidx.data(), static_cast<uint32_t>(qidx.size()), 1u));
        CHECK(dev->UploadMeshletMesh(mesh_ids[i], qmm));
        auto alb_px = MakeDistinctPatternRGBA8(64, 64, i + 1);
        const bool srgb = (i % 2 == 0);
        CHECK(dev->UploadTextureRGBA8Ex(alb_ids[i], 64, 64, alb_px.data(), srgb));

        const int col = i % kCols;
        const int row = i / kCols;
        const float px = 380.0f;
        const float py = (static_cast<float>(col) - 3.5f) * 38.0f;
        const float pz = (static_cast<float>(row) - 2.5f) * 28.0f;

        RenderDrawItem d{};
        d.mesh_id = mesh_ids[i];
        d.meshlet_id = mesh_ids[i];
        d.use_meshlet_shader = true;
        d.texture_id = alb_ids[i];
        if (i % 4 == 1) {
            d.normal_texture_id = nrm_ids[(i / 4) % 12];
        }
        d.uniforms.model = MakeModelMatrix(FTransform(FVector(px, py, pz)));
        d.prev_model = d.uniforms.model;
        d.uniforms.base_color[0] = 1.0f; d.uniforms.base_color[1] = 1.0f;
        d.uniforms.base_color[2] = 1.0f; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = (i % 4 == 2) ? 0.25f : 0.65f; // roughness
        d.uniforms.material_params[1] = (i % 4 == 2) ? 0.85f : 0.0f;  // metallic
        d.uniforms.extra_params[2]    = (i % 4 == 3) ? 0.45f : 0.0f;  // emissive
        d.uniforms.material_flags[3]  = (i % 8 == 2) ? 0.40f : 0.0f;  // clearcoat
        d.bound_origin[0] = px; d.bound_origin[1] = py; d.bound_origin[2] = pz;
        d.bound_radius = 22.0f;
        d.cast_shadow = false;
        draws.push_back(d);
    }

    const GpuFrameConstants frame = MakeFrameP4(W, H, 0.0f, kRhiAaaFlagSpecularAA);

    // 1. Reference raster path (r.VioVisBuf = 0)
    dev->SetVisibilityBufferEnabled(false);
    CHECK(dev->RenderFrame(frame, draws, {}, nullptr));
    std::vector<uint8_t> raster_fb;
    CHECK(ReadbackFb(dev.get(), raster_fb));

    // 2. Studio-scale VisBuf path (r.VioVisBuf = 1)
    dev->SetVisibilityBufferEnabled(true);
    CHECK(dev->RenderFrame(frame, draws, {}, nullptr));
    std::vector<uint8_t> visbuf_fb;
    CHECK(ReadbackFb(dev.get(), visbuf_fb));

    const GpuVisBufStats vbs = dev->LastVisBufStats();
    const double mad = ComputeRgbaMad(raster_fb, visbuf_fb);
    const double ssim = ComputeRgbaSsim(raster_fb.data(), visbuf_fb.data(), W, H);
    std::printf("  [Phase4A VisBuf Metal3] bindless_tex=%u binned_tiles=%u empty_tiles=%u buckets=%u rerouted=%u dropped=%u MAD=%.3f SSIM=%.5f\n",
                vbs.bindless_texture_count, vbs.binned_tile_count, vbs.empty_tile_count,
                vbs.material_buckets_active, vbs.draws_rerouted_overflow, vbs.tasks_dropped_overflow,
                mad, ssim);

    CHECK(vbs.bindless_texture_count >= 60u);
    CHECK(vbs.binned_tile_count > 0u);
    CHECK(vbs.empty_tile_count > 0u);
    CHECK(vbs.material_buckets_active >= 4u);
    CHECK_EQ(vbs.draws_rerouted_overflow, 0u);
    CHECK_EQ(vbs.tasks_dropped_overflow, 0u);
    CHECK(mad < 1.5);
    CHECK(ssim > 0.99);

    // 3. Test r.VioVisBuf.ClusterErrorPx screen-space LOD selection (near vs far camera distance)
    std::vector<GpuVertex> lod_verts;
    std::vector<uint32_t> lod_idx;
    FVioMeshletMesh lod_mm;
    BuildSubdividedWavyMeshP4(lod_verts, lod_idx, lod_mm, 44, 44, 60.0f, 60.0f);
    CHECK(lod_mm.lod_count >= 2u);

    const Uuid7 lod_mesh_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(lod_mesh_id, lod_verts.data(), static_cast<uint32_t>(lod_verts.size()),
                                lod_idx.data(), static_cast<uint32_t>(lod_idx.size()), 1u));
    CHECK(dev->UploadMeshletMesh(lod_mesh_id, lod_mm));

    RenderDrawItem lod_draw{};
    lod_draw.mesh_id = lod_mesh_id;
    lod_draw.meshlet_id = lod_mesh_id;
    lod_draw.use_meshlet_shader = true;
    lod_draw.texture_id = alb_ids[0];
    lod_draw.uniforms.model = MakeModelMatrix(FTransform(FVector(220.0f, 0.0f, 0.0f)));
    lod_draw.prev_model = lod_draw.uniforms.model;
    lod_draw.uniforms.base_color[0] = 0.85f; lod_draw.uniforms.base_color[1] = 0.55f;
    lod_draw.uniforms.base_color[2] = 0.25f; lod_draw.uniforms.base_color[3] = 1.0f;
    lod_draw.uniforms.material_params[0] = 0.55f;
    lod_draw.bound_origin[0] = 220.0f; lod_draw.bound_radius = 90.0f;

    ScopedFloatCVar err_guard("r.VioVisBuf.ClusterErrorPx", 1.5f);
    const GpuFrameConstants near_frame = MakeFrameP4(W, H, 0.0f, kRhiAaaFlagSpecularAA);
    CHECK(dev->RenderFrame(near_frame, {lod_draw}, {}, nullptr));
    const GpuVisBufStats near_s = dev->LastVisBufStats();
    const uint32_t near_emitted = near_s.meshlets_hw + near_s.meshlets_sw;

    // Move camera far back so screen-space projected error drops well below threshold -> coarser LOD!
    const GpuFrameConstants far_frame = MakeFrameP4(W, H, -4200.0f, kRhiAaaFlagSpecularAA);
    CHECK(dev->RenderFrame(far_frame, {lod_draw}, {}, nullptr));
    const GpuVisBufStats far_s = dev->LastVisBufStats();
    const uint32_t far_emitted = far_s.meshlets_hw + far_s.meshlets_sw;

    std::printf("  [Phase4A ClusterLOD Metal3] lod_levels=%u near_emitted=%u (culled=%u) far_emitted=%u (culled=%u)\n",
                lod_mm.lod_count, near_emitted, near_s.culled_cluster_count,
                far_emitted, far_s.culled_cluster_count);
    CHECK(near_emitted > 0u);
    CHECK(far_emitted > 0u);
    CHECK(far_emitted < near_emitted);
    CHECK(far_s.culled_cluster_count > 0u);

    // 4. Stress-test VisBuf Pool LRU compaction under MTL_DEBUG_LAYER=1:
    //    upload & render 36 transient meshlet meshes, release them, then render the 48-quad scene again
    //    and verify pool_compactions >= 1 with zero visual corruption or validation errors!
    {
        std::vector<Uuid7> churn_ids(36);
        std::vector<RenderDrawItem> churn_draws;
        churn_draws.reserve(36);
        for (int ci = 0; ci < 36; ++ci) {
            churn_ids[ci] = Uuid7::New();
            CHECK(dev->UploadStaticMesh(churn_ids[ci], qverts.data(), static_cast<uint32_t>(qverts.size()),
                                        qidx.data(), static_cast<uint32_t>(qidx.size()), 1u));
            CHECK(dev->UploadMeshletMesh(churn_ids[ci], qmm));
            RenderDrawItem cd = draws[ci % kCount];
            cd.mesh_id = churn_ids[ci];
            cd.meshlet_id = churn_ids[ci];
            churn_draws.push_back(cd);
        }
        CHECK(dev->RenderFrame(frame, churn_draws, {}, nullptr));
        for (const Uuid7& cid : churn_ids) {
            dev->ReleaseMeshBuffer(cid);
        }
        CHECK(dev->RenderFrame(frame, draws, {}, nullptr));
        std::vector<uint8_t> post_compact_fb;
        CHECK(ReadbackFb(dev.get(), post_compact_fb));
        const GpuVisBufStats compact_s = dev->LastVisBufStats();
        const double compact_mad = ComputeRgbaMad(raster_fb, post_compact_fb);
        std::printf("  [Phase4A PoolCompact Metal3] compactions=%u persistent_meshes=%u MAD=%.3f\n",
                    compact_s.pool_compactions, compact_s.persistent_pool_meshes, compact_mad);
        CHECK(compact_s.pool_compactions >= 1u);
        CHECK(compact_mad < 1.5);

        // Steady-state next frame must NOT thrash-compact again when no new stale releases exist!
        CHECK(dev->RenderFrame(frame, draws, {}, nullptr));
        CHECK_EQ(dev->LastVisBufStats().pool_compactions, compact_s.pool_compactions);
    }

    dev->Shutdown();
#endif
}

// ============================================================================
// Test 2: Pillar 4B — Demand-Driven GPU Mip Streaming (RGBA8 + BC7 Active Trim & Promote, Metal 3)
// ============================================================================
OOO_TEST(Phase4_DemandDrivenMipStreaming_ActiveTrimAndPromote_Metal) {
#if !defined(__APPLE__)
    OOO_SKIP_TEST("Metal 3 live GPU test requires macOS Apple Silicon");
#else
    const int W = 320, H = 180;
    auto dev = CreateMetalRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(W, H, true, nullptr));

    // Edge-case contract checks on TrimTextureTopMips
    uint64_t dummy_bytes = 0;
    CHECK(!dev->TrimTextureTopMips(Uuid7{}, 1u, &dummy_bytes));
    CHECK_EQ(dev->GetTextureResidentMipCount(Uuid7{}), 0u);

    // Upload a tiny 16x16 texture: TrimTextureTopMips must refuse to drop below >=16x16 floor
    const Uuid7 tiny_id = Uuid7::New();
    auto tiny_px = MakeDistinctPatternRGBA8(16, 16, 99);
    CHECK(dev->UploadTextureRGBA8Ex(tiny_id, 16, 16, tiny_px.data(), true));
    CHECK(!dev->TrimTextureTopMips(tiny_id, 1u, &dummy_bytes));
    dev->ReleaseTexture(tiny_id);

    // Upload 16 high-res 1024x1024 mipmapped textures: 8 RGBA8 + 8 BC7 compressed!
    const int kTexSize = 1024;
    const int kFullMips = 11; // 1024 -> 1
    const int kTexCount = 16;
    std::vector<GpuVertex> qverts;
    std::vector<uint32_t> qidx;
    FVioMeshletMesh qmm;
    BuildQuadWithMeshletP4(qverts, qidx, qmm, 20.0f, 14.0f);
    const Uuid7 quad_mesh_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(quad_mesh_id, qverts.data(), static_cast<uint32_t>(qverts.size()),
                                qidx.data(), static_cast<uint32_t>(qidx.size()), 1u));

    std::vector<Uuid7> tex_ids(kTexCount);
    std::vector<std::vector<uint8_t>> raw_rgba(kTexCount);
    std::vector<std::vector<CompressedMipLevel>> bc7_mips(kTexCount);
    std::vector<bool> is_bc7(kTexCount, false);
    std::vector<RenderDrawItem> draws;
    draws.reserve(kTexCount);

    // Tight 16 MB texture pool budget when 8x RGBA8(5.33MB) + 8x BC7(1.33MB) ~= 53.3 MB!
    FVioTextureStreamingPool pool(16u);
    const uint64_t gpu_bytes_before_tex = dev->AllocatedGpuBytes();

    for (int i = 0; i < kTexCount; ++i) {
        tex_ids[i] = Uuid7::New();
        raw_rgba[i] = MakeDistinctPatternRGBA8(kTexSize, kTexSize, 30 + i);
        is_bc7[i] = (i >= 8);
        uint64_t tex_bytes = 0;
        if (is_bc7[i]) {
            CHECK(BuildCompressedMipChain(ECompressedTexFormat::BC7, kTexSize, kTexSize,
                                          raw_rgba[i].data(), bc7_mips[i]));
            CHECK(dev->UploadTextureCompressedEx(tex_ids[i], ECompressedTexFormat::BC7,
                                                 kTexSize, kTexSize, bc7_mips[i], true));
            for (const auto& ml : bc7_mips[i]) tex_bytes += ml.data.size();
        } else {
            CHECK(dev->UploadTextureRGBA8Ex(tex_ids[i], kTexSize, kTexSize, raw_rgba[i].data(), true));
            for (int m = 0; m < kFullMips; ++m) {
                const uint64_t mw = static_cast<uint64_t>(std::max(1, kTexSize >> m));
                const uint64_t mh = static_cast<uint64_t>(std::max(1, kTexSize >> m));
                tex_bytes += mw * mh * 4u;
            }
        }
        CHECK_EQ(dev->GetTextureResidentMipCount(tex_ids[i]), static_cast<uint32_t>(kFullMips));
        pool.RegisterTexture(tex_ids[i], tex_bytes, kTexSize, kTexSize, kFullMips, 1u, is_bc7[i]);

        const int col = i % 4;
        const int row = i / 4;
        const float px = 320.0f;
        const float py = (static_cast<float>(col) - 1.5f) * 46.0f;
        const float pz = (static_cast<float>(row) - 1.5f) * 34.0f;

        RenderDrawItem d{};
        d.mesh_id = quad_mesh_id;
        d.texture_id = tex_ids[i];
        d.uniforms.model = MakeModelMatrix(FTransform(FVector(px, py, pz)));
        d.prev_model = d.uniforms.model;
        d.uniforms.base_color[0] = d.uniforms.base_color[1] = d.uniforms.base_color[2] = d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.70f;
        d.bound_origin[0] = px; d.bound_origin[1] = py; d.bound_origin[2] = pz;
        d.bound_radius = 28.0f;
        draws.push_back(d);
    }

    const uint64_t peak_gpu_bytes = dev->AllocatedGpuBytes();
    const uint64_t peak_tex_bytes = peak_gpu_bytes - gpu_bytes_before_tex;
    const GpuFrameConstants frame = MakeFrameP4(W, H, 0.0f, kRhiAaaFlagSpecularAA);

    // Baseline render before trimming (all 16 textures visible simultaneously!)
    CHECK(dev->RenderFrame(frame, draws, {}, nullptr));
    std::vector<uint8_t> pre_trim_fb;
    CHECK(ReadbackFb(dev.get(), pre_trim_fb));

    // Verify 8-frame hysteresis: frames 1..7 must NOT prematurely trim
    for (uint64_t f = 1u; f <= 7u; ++f) {
        for (int i = 0; i < kTexCount; ++i) {
            const int desired = FVioTextureStreamingPool::ComputeDesiredTopMipFromScreenSize(80.0f, kTexSize, kTexSize, kFullMips, 0);
            pool.RecordTextureDemand(tex_ids[i], desired, 1.0f + static_cast<float>(i) * 0.05f, f);
        }
        pool.EnforceBudgetWithMipTrimming(dev.get(), f, true, 8u);
    }
    CHECK_EQ(pool.GetStats().mip_trim_count, 0u);

    // Frames 8..16: over-budget hysteresis passes -> active GPU mip trimming converges under 16 MB!
    std::vector<Uuid7> trimmed_ids;
    for (uint64_t f = 8u; f <= 16u; ++f) {
        for (int i = 0; i < kTexCount; ++i) {
            const int desired = FVioTextureStreamingPool::ComputeDesiredTopMipFromScreenSize(80.0f, kTexSize, kTexSize, kFullMips, 0);
            pool.RecordTextureDemand(tex_ids[i], desired, 1.0f + static_cast<float>(i) * 0.05f, f);
        }
        pool.EnforceBudgetWithMipTrimming(dev.get(), f, true, 8u, nullptr, &trimmed_ids);
    }

    const FVioTextureStreamStats st_after_trim = pool.GetStats();
    const uint64_t trimmed_gpu_bytes = dev->AllocatedGpuBytes();
    const uint64_t trimmed_tex_bytes = trimmed_gpu_bytes - gpu_bytes_before_tex;

    // Also test explicit BC7 top-mip trim directly to guarantee BC7 GPU blit path is validated under MTL_DEBUG_LAYER=1
    uint64_t bc7_after_bytes = 0;
    const uint32_t bc7_mips_before = dev->GetTextureResidentMipCount(tex_ids[15]);
    if (bc7_mips_before == static_cast<uint32_t>(kFullMips)) {
        CHECK(dev->TrimTextureTopMips(tex_ids[15], 2u, &bc7_after_bytes));
        CHECK_EQ(dev->GetTextureResidentMipCount(tex_ids[15]), static_cast<uint32_t>(kFullMips - 2));
        CHECK(bc7_after_bytes > 0u);
    }

    // Re-render ALL 16 visible quads after trimming (must remain textured, NOT white/evicted fallback!)
    CHECK(dev->RenderFrame(frame, draws, {}, nullptr));
    std::vector<uint8_t> post_trim_fb;
    CHECK(ReadbackFb(dev.get(), post_trim_fb));
    const double trim_mad = ComputeRgbaMad(pre_trim_fb, post_trim_fb);

    // Sample interior center pixels across the 4x4 grid to prove non-white colored textures survived trim
    double mean_sat_diff = 0.0;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            const int cx = W / 2 + static_cast<int>((col - 1.5f) * 44.0f);
            const int cy = H / 2 - static_cast<int>((row - 1.5f) * 32.0f);
            double r = 0, g = 0, b = 0;
            SamplePatchMeanRgb(post_trim_fb, W, H, cx - 4, cy - 4, cx + 4, cy + 4, r, g, b);
            const double cmax = std::max({r, g, b});
            const double cmin = std::min({r, g, b});
            mean_sat_diff += (cmax - cmin);
            // Must NOT be blown-out white fallback (255,255,255) or solid black (0,0,0)
            CHECK(cmax > 25.0);
            CHECK(cmin < 225.0);
        }
    }
    mean_sat_diff /= 16.0;

    std::printf("  [Phase4B MipStream Metal3] peak_tex=%.2fMB -> trimmed_tex=%.2fMB (budget=16.00MB) trims=%llu trimmed_cnt=%u saved=%.2fMB trim_MAD=%.2f chroma=%.1f\n",
                peak_tex_bytes / (1024.0 * 1024.0), trimmed_tex_bytes / (1024.0 * 1024.0),
                static_cast<unsigned long long>(st_after_trim.mip_trim_count),
                st_after_trim.trimmed_texture_count,
                st_after_trim.saved_vram_bytes / (1024.0 * 1024.0),
                trim_mad, mean_sat_diff);

    CHECK(st_after_trim.mip_trim_count > 0u);
    CHECK(st_after_trim.trimmed_texture_count > 0u);
    CHECK(st_after_trim.saved_vram_bytes > 0u);
    CHECK(st_after_trim.resident_bytes <= pool.BudgetBytes());
    CHECK(trimmed_tex_bytes <= pool.BudgetBytes() + 2ULL * 1024ULL * 1024ULL);
    CHECK(trimmed_gpu_bytes < peak_gpu_bytes);
    CHECK(trim_mad < 12.0);
    CHECK(mean_sat_diff > 15.0);

    // Verify non-power-of-two RGBA8 and BC7 GPU TrimTextureTopMips under MTL_DEBUG_LAYER=1
    {
        const Uuid7 npot_rgba_id = Uuid7::New();
        auto npot_px = MakeDistinctPatternRGBA8(600, 400, 88);
        CHECK(dev->UploadTextureRGBA8Ex(npot_rgba_id, 600, 400, npot_px.data(), true));
        const uint32_t npot_mips0 = dev->GetTextureResidentMipCount(npot_rgba_id);
        uint64_t npot_after = 0u;
        CHECK(dev->TrimTextureTopMips(npot_rgba_id, 2u, &npot_after));
        CHECK_EQ(dev->GetTextureResidentMipCount(npot_rgba_id), npot_mips0 - 2u);
        CHECK(npot_after > 0u);
        dev->ReleaseTexture(npot_rgba_id);

        const Uuid7 npot_bc7_id = Uuid7::New();
        std::vector<CompressedMipLevel> npot_bc7;
        CHECK(BuildCompressedMipChain(ECompressedTexFormat::BC7, 600, 400, npot_px.data(), npot_bc7));
        CHECK(dev->UploadTextureCompressedEx(npot_bc7_id, ECompressedTexFormat::BC7, 600, 400, npot_bc7, true));
        const uint32_t bc7_npot_mips0 = dev->GetTextureResidentMipCount(npot_bc7_id);
        uint64_t bc7_npot_after = 0u;
        CHECK(dev->TrimTextureTopMips(npot_bc7_id, 1u, &bc7_npot_after)); // 600x400 -> 300x200 (4x4 aligned!)
        CHECK_EQ(dev->GetTextureResidentMipCount(npot_bc7_id), bc7_npot_mips0 - 1u);
        CHECK(bc7_npot_after > 0u);
        dev->ReleaseTexture(npot_bc7_id);
    }

    // Verify anti-oscillation cooldown: immediately after trimming under the same 16 MB budget,
    // PlanMipPromotions must NOT bounce freshly-trimmed textures back up on the same frame!
    {
        std::vector<FVioMipPromotionRequest> immediate_promos;
        for (int i = 0; i < kTexCount; ++i) {
            pool.RecordTextureDemand(tex_ids[i], 0, 500.0f, 16u);
        }
        const uint32_t osc_cnt = pool.PlanMipPromotions(16u, 8u, immediate_promos);
        CHECK_EQ(osc_cnt, 0u);
    }

    // Simulate moving trimmed textures close to camera + raising budget -> verify unpromotable textures
    // never starve promotable ones and smooth mip promotion restores full resolution!
    int promote_idx = -1;
    int unpromotable_idx = -1;
    for (int i = 0; i < kTexCount; ++i) {
        FVioTextureStreamEntry e{};
        if (pool.GetEntry(tex_ids[i], e) && e.resident_top_mip > 0) {
            if (unpromotable_idx < 0) unpromotable_idx = i;
            else if (promote_idx < 0) { promote_idx = i; break; }
        }
    }
    if (promote_idx < 0) { promote_idx = unpromotable_idx; unpromotable_idx = -1; }
    CHECK(promote_idx >= 0);
    if (promote_idx >= 0) {
        if (unpromotable_idx >= 0) {
            pool.MarkTexturePromotable(tex_ids[unpromotable_idx], false);
            pool.RecordTextureDemand(tex_ids[unpromotable_idx], 0, 9999.0f, 17u); // highest prio, must be skipped!
        }
        pool.SetBudgetMB(32u); // Raising budget clears trim cooldowns & gives promotion headroom
        pool.RecordTextureDemand(tex_ids[promote_idx], 0, 1000.0f, 17u);
        std::vector<FVioMipPromotionRequest> promos;
        const uint32_t planned = pool.PlanMipPromotions(17u, 1u, promos);
        CHECK_EQ(planned, 1u);
        if (unpromotable_idx >= 0) {
            CHECK(promos[0].texture_id != tex_ids[unpromotable_idx]);
        }

        bool promoted_target = false;
        for (const auto& req : promos) {
            for (int i = 0; i < kTexCount; ++i) {
                if (tex_ids[i] == req.texture_id) {
                    uint64_t full_bytes = 0;
                    if (is_bc7[i]) {
                        CHECK(dev->UploadTextureCompressedEx(tex_ids[i], ECompressedTexFormat::BC7,
                                                             kTexSize, kTexSize, bc7_mips[i], true));
                        for (const auto& ml : bc7_mips[i]) full_bytes += ml.data.size();
                    } else {
                        CHECK(dev->UploadTextureRGBA8Ex(tex_ids[i], kTexSize, kTexSize, raw_rgba[i].data(), true));
                        for (int m = 0; m < kFullMips; ++m) {
                            full_bytes += static_cast<uint64_t>(std::max(1, kTexSize >> m)) *
                                          static_cast<uint64_t>(std::max(1, kTexSize >> m)) * 4u;
                        }
                    }
                    pool.NotifyTexturePromoted(tex_ids[i], 0, full_bytes, kTexSize, kTexSize, kFullMips, 17u);
                    if (i == promote_idx) promoted_target = true;
                }
            }
        }
        CHECK(promoted_target);
        CHECK(pool.GetStats().mip_promote_count > 0u);
        CHECK_EQ(dev->GetTextureResidentMipCount(tex_ids[promote_idx]), static_cast<uint32_t>(kFullMips));

        // Final render after promotion
        CHECK(dev->RenderFrame(frame, draws, {}, nullptr));
    }

    dev->Shutdown();
#endif
}

// ============================================================================
// Test 3: Pillar 4B + 4A — Live Vulkan 1.3 Mip Trimming & Bindless VisBuf
//         (MoltenVK + VK_LAYER_KHRONOS_validation + VK_LAYER_VALIDATE_SYNC=1)
// ============================================================================
OOO_TEST(Phase4_DemandDrivenMipStreaming_Vulkan13) {
    const int W = 320, H = 180;
    auto dev = CreateVulkanRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(W, H, true, nullptr));
    const std::string dname = dev->DeviceName();
    if (dname.find("Software Parity") != std::string::npos) {
        dev->Shutdown();
        OOO_SKIP_TEST("No live Vulkan 1.3 ICD available on host");
    }

    std::vector<GpuVertex> qverts;
    std::vector<uint32_t> qidx;
    FVioMeshletMesh qmm;
    BuildQuadWithMeshletP4(qverts, qidx, qmm, 28.0f, 22.0f);
    const Uuid7 quad_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(quad_id, qverts.data(), static_cast<uint32_t>(qverts.size()),
                                qidx.data(), static_cast<uint32_t>(qidx.size()), 1u));

    const int kTexSize = 1024;
    const int kFullMips = 11;
    const int kTexCount = 4;
    const uint64_t base_gpu_bytes = dev->AllocatedGpuBytes();

    std::vector<Uuid7> tex_ids(kTexCount);
    std::vector<RenderDrawItem> draws;
    for (int i = 0; i < kTexCount; ++i) {
        tex_ids[i] = Uuid7::New();
        auto rgba = MakeDistinctPatternRGBA8(kTexSize, kTexSize, 70 + i);
        CHECK(dev->UploadTextureRGBA8Ex(tex_ids[i], kTexSize, kTexSize, rgba.data(), true));
        CHECK_EQ(dev->GetTextureResidentMipCount(tex_ids[i]), static_cast<uint32_t>(kFullMips));

        const int col = i % 2;
        const int row = i / 2;
        RenderDrawItem d{};
        d.mesh_id = quad_id;
        d.texture_id = tex_ids[i];
        d.uniforms.model = MakeModelMatrix(FTransform(FVector(240.0f, (col - 0.5f) * 68.0f, (row - 0.5f) * 52.0f)));
        d.prev_model = d.uniforms.model;
        d.uniforms.base_color[0] = d.uniforms.base_color[1] = d.uniforms.base_color[2] = d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.65f;
        d.bound_origin[0] = 240.0f; d.bound_origin[1] = (col - 0.5f) * 68.0f; d.bound_origin[2] = (row - 0.5f) * 52.0f;
        d.bound_radius = 40.0f;
        draws.push_back(d);
    }

    const uint64_t pre_trim_total = dev->AllocatedGpuBytes();
    const uint64_t pre_trim_tex = pre_trim_total - base_gpu_bytes;

    const GpuFrameConstants frame = MakeFrameP4(W, H, 0.0f, kRhiAaaFlagSpecularAA);
    CHECK(dev->RenderFrame(frame, draws, {}, nullptr));
    std::vector<uint8_t> pre_fb;
    CHECK(ReadbackFb(dev.get(), pre_fb));

    // Trim top 2 mips on GPU via vkCmdCopyImage (1024x1024 -> 256x256, ~93.75% texture VRAM reduction!)
    for (int i = 0; i < kTexCount; ++i) {
        uint64_t new_bytes = 0;
        CHECK(dev->TrimTextureTopMips(tex_ids[i], 2u, &new_bytes));
        CHECK_EQ(dev->GetTextureResidentMipCount(tex_ids[i]), static_cast<uint32_t>(kFullMips - 2));
        CHECK(new_bytes > 0u);
    }

    const uint64_t post_trim_total = dev->AllocatedGpuBytes();
    const uint64_t post_trim_tex = post_trim_total - base_gpu_bytes;
    const double drop_pct = 100.0 * (1.0 - static_cast<double>(post_trim_total) / static_cast<double>(std::max<uint64_t>(1u, pre_trim_total)));

    // Re-render after trim -> crisp non-white sampling with 0 Vulkan validation/sync errors!
    CHECK(dev->RenderFrame(frame, draws, {}, nullptr));
    std::vector<uint8_t> post_fb;
    CHECK(ReadbackFb(dev.get(), post_fb));
    const double mad = ComputeRgbaMad(pre_fb, post_fb);

    std::printf("  [Phase4B MipStream Vulkan13] total=%.2fMB -> %.2fMB (drop=%.1f%%, tex=%.2fMB->%.2fMB) MAD=%.2f\n",
                pre_trim_total / (1024.0 * 1024.0), post_trim_total / (1024.0 * 1024.0),
                drop_pct, pre_trim_tex / (1024.0 * 1024.0), post_trim_tex / (1024.0 * 1024.0), mad);

    CHECK(drop_pct >= 60.0);
    CHECK(mad < 12.0);
    // Verify rendered quads remain distinctly colored (not white fallback)
    double r = 0, g = 0, b = 0;
    SamplePatchMeanRgb(post_fb, W, H, W / 2 - 42, H / 2 - 28, W / 2 - 22, H / 2 - 12, r, g, b);
    CHECK(std::max({r, g, b}) > 25.0);
    CHECK(std::min({r, g, b}) < 225.0);

    // Verify Vulkan 1.3 safe mip promotion re-upload (create-before-destroy) + BC7 compressed TrimTextureTopMips
    {
        auto promo_rgba = MakeDistinctPatternRGBA8(kTexSize, kTexSize, 70);
        CHECK(dev->UploadTextureRGBA8Ex(tex_ids[0], kTexSize, kTexSize, promo_rgba.data(), true));
        CHECK_EQ(dev->GetTextureResidentMipCount(tex_ids[0]), static_cast<uint32_t>(kFullMips));
        CHECK(dev->RenderFrame(frame, draws, {}, nullptr));

        const Uuid7 vk_bc7_id = Uuid7::New();
        std::vector<CompressedMipLevel> vk_bc7_mips;
        CHECK(BuildCompressedMipChain(ECompressedTexFormat::BC7, 512, 512,
                                      MakeDistinctPatternRGBA8(512, 512, 177).data(), vk_bc7_mips));
        CHECK(dev->UploadTextureCompressedEx(vk_bc7_id, ECompressedTexFormat::BC7, 512, 512, vk_bc7_mips, true));
        const uint32_t bc7_m0 = dev->GetTextureResidentMipCount(vk_bc7_id);
        uint64_t bc7_trimmed = 0u;
        CHECK(dev->TrimTextureTopMips(vk_bc7_id, 2u, &bc7_trimmed));
        CHECK_EQ(dev->GetTextureResidentMipCount(vk_bc7_id), bc7_m0 - 2u);
        CHECK(bc7_trimmed > 0u);
        dev->ReleaseTexture(vk_bc7_id);
    }

    // Also verify Vulkan 1.3 bindless VisBuf with >= 48 textures, tile binning, rendered color sanity, and Cluster LOD!
    const int kVkVbCount = 48;
    std::vector<Uuid7> vb_meshes(kVkVbCount), vb_texs(kVkVbCount);
    std::vector<RenderDrawItem> vb_draws;
    std::vector<GpuVertex> sqv; std::vector<uint32_t> sqi; FVioMeshletMesh sqmm;
    BuildQuadWithMeshletP4(sqv, sqi, sqmm, 12.0f, 9.0f);
    for (int i = 0; i < kVkVbCount; ++i) {
        vb_meshes[i] = Uuid7::New();
        vb_texs[i] = Uuid7::New();
        CHECK(dev->UploadStaticMesh(vb_meshes[i], sqv.data(), static_cast<uint32_t>(sqv.size()),
                                    sqi.data(), static_cast<uint32_t>(sqi.size()), 1u));
        CHECK(dev->UploadMeshletMesh(vb_meshes[i], sqmm));
        auto px = MakeDistinctPatternRGBA8(32, 32, 300 + i);
        CHECK(dev->UploadTextureRGBA8Ex(vb_texs[i], 32, 32, px.data(), true));
        RenderDrawItem d{};
        d.mesh_id = vb_meshes[i]; d.meshlet_id = vb_meshes[i]; d.use_meshlet_shader = true;
        d.texture_id = vb_texs[i];
        d.uniforms.model = MakeModelMatrix(FTransform(FVector(360.0f, (static_cast<float>(i % 8) - 3.5f) * 32.0f, (static_cast<float>(i / 8) - 2.5f) * 22.0f)));
        d.prev_model = d.uniforms.model;
        d.uniforms.base_color[0] = d.uniforms.base_color[1] = d.uniforms.base_color[2] = d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.6f;
        d.bound_origin[0] = 360.0f; d.bound_origin[1] = (static_cast<float>(i % 8) - 3.5f) * 32.0f; d.bound_origin[2] = (static_cast<float>(i / 8) - 2.5f) * 22.0f;
        d.bound_radius = 18.0f;
        vb_draws.push_back(d);
    }
    dev->SetVisibilityBufferEnabled(true);
    CHECK(dev->RenderFrame(frame, vb_draws, {}, nullptr));
    std::vector<uint8_t> vk_vb_fb;
    CHECK(ReadbackFb(dev.get(), vk_vb_fb));
    const GpuVisBufStats vk_vbs = dev->LastVisBufStats();
    double vbr = 0, vbg = 0, vbb = 0;
    SamplePatchMeanRgb(vk_vb_fb, W, H, W / 2 - 40, H / 2 - 20, W / 2 + 40, H / 2 + 20, vbr, vbg, vbb);
    std::printf("  [Phase4A VisBuf Vulkan13] bindless_tex=%u binned_tiles=%u empty_tiles=%u sw_tris=%u shaded_px=%u center_rgb=(%.1f,%.1f,%.1f)\n",
                vk_vbs.bindless_texture_count, vk_vbs.binned_tile_count, vk_vbs.empty_tile_count,
                vk_vbs.sw_tris_rasterized, vk_vbs.visbuf_pixels_shaded, vbr, vbg, vbb);
    CHECK(vk_vbs.bindless_texture_count >= 48u);
    CHECK(vk_vbs.binned_tile_count > 0u);
    CHECK(vk_vbs.empty_tile_count > 0u);
    CHECK(vk_vbs.visbuf_pixels_shaded > 0u);
    CHECK(std::max({vbr, vbg, vbb}) > 25.0);

    // Verify Vulkan 1.3 Cluster LOD selection (r.VioVisBuf.ClusterErrorPx)
    {
        std::vector<GpuVertex> lv; std::vector<uint32_t> li; FVioMeshletMesh lmm;
        BuildSubdividedWavyMeshP4(lv, li, lmm, 36, 36, 50.0f, 50.0f);
        const Uuid7 lmid = Uuid7::New();
        CHECK(dev->UploadStaticMesh(lmid, lv.data(), static_cast<uint32_t>(lv.size()),
                                    li.data(), static_cast<uint32_t>(li.size()), 1u));
        CHECK(dev->UploadMeshletMesh(lmid, lmm));
        RenderDrawItem ld{};
        ld.mesh_id = lmid; ld.meshlet_id = lmid; ld.use_meshlet_shader = true;
        ld.texture_id = vb_texs[0];
        ld.uniforms.model = MakeModelMatrix(FTransform(FVector(220.0f, 0.0f, 0.0f)));
        ld.prev_model = ld.uniforms.model;
        ld.uniforms.base_color[0] = ld.uniforms.base_color[1] = ld.uniforms.base_color[2] = ld.uniforms.base_color[3] = 1.0f;
        ld.uniforms.material_params[0] = 0.6f;
        ld.bound_origin[0] = 220.0f; ld.bound_radius = 80.0f;
        ScopedFloatCVar vk_err("r.VioVisBuf.ClusterErrorPx", 1.5f);
        CHECK(dev->RenderFrame(MakeFrameP4(W, H, 0.0f, kRhiAaaFlagSpecularAA), {ld}, {}, nullptr));
        const uint32_t vk_near_ml = dev->LastVisBufStats().lod_selected_cluster_count;
        CHECK(dev->RenderFrame(MakeFrameP4(W, H, -4200.0f, kRhiAaaFlagSpecularAA), {ld}, {}, nullptr));
        const uint32_t vk_far_ml = dev->LastVisBufStats().lod_selected_cluster_count;
        CHECK(vk_near_ml > 0u);
        CHECK(vk_far_ml > 0u);
        CHECK(vk_far_ml < vk_near_ml);
    }

    dev->Shutdown();
}

// ============================================================================
// Test 4: Pillar 4C — Async Compute Overlap & GPU-Driven Indirect Draw Parity
//         (Live Metal 3 MTL_DEBUG_LAYER=1 + Live Vulkan 1.3 Validation+Sync Layers)
// ============================================================================
OOO_TEST(Phase4_AsyncComputeOverlapAndIndirectDrawParity_Metal_Vulkan) {
    const int W = 320, H = 180;
    std::vector<GpuVertex> qverts;
    std::vector<uint32_t> qidx;
    FVioMeshletMesh qmm;
    BuildQuadWithMeshletP4(qverts, qidx, qmm, 24.0f, 18.0f);

    // Local clustered lights to actively exercise async compute clustered light culling!
    std::vector<GpuClusteredLight> lights;
    {
        GpuClusteredLight l0{};
        l0.pos_radius[0] = 200.0f; l0.pos_radius[1] = -40.0f; l0.pos_radius[2] = 25.0f; l0.pos_radius[3] = 240.0f;
        l0.color_inten[0] = 1.0f; l0.color_inten[1] = 0.45f; l0.color_inten[2] = 0.15f; l0.color_inten[3] = 6000.0f;
        lights.push_back(l0);

        GpuClusteredLight l1{};
        l1.pos_radius[0] = 210.0f; l1.pos_radius[1] = 45.0f; l1.pos_radius[2] = -20.0f; l1.pos_radius[3] = 240.0f;
        l1.color_inten[0] = 0.20f; l1.color_inten[1] = 0.65f; l1.color_inten[2] = 1.0f; l1.color_inten[3] = 6000.0f;
        lights.push_back(l1);
    }

    auto populateScene = [&](IRHIDevice* dev, std::vector<RenderDrawItem>& draws) {
        draws.clear();
        const Uuid7 mesh_id = Uuid7::New();
        CHECK(dev->UploadStaticMesh(mesh_id, qverts.data(), static_cast<uint32_t>(qverts.size()),
                                    qidx.data(), static_cast<uint32_t>(qidx.size()), 1u));
        // 12 visible textured draws + 4 offscreen frustum-culled draws
        for (int i = 0; i < 16; ++i) {
            const Uuid7 tid = Uuid7::New();
            auto px = MakeDistinctPatternRGBA8(64, 64, 500 + i);
            CHECK(dev->UploadTextureRGBA8Ex(tid, 64, 64, px.data(), true));
            RenderDrawItem d{};
            d.mesh_id = mesh_id;
            d.texture_id = tid;
            const bool offscreen = (i >= 12);
            const float x = offscreen ? -500.0f : (250.0f + static_cast<float>(i % 3) * 18.0f);
            const float y = offscreen ? 900.0f  : ((static_cast<float>(i % 4) - 1.5f) * 52.0f);
            const float z = offscreen ? 0.0f    : ((static_cast<float>(i / 4) - 1.0f) * 42.0f);
            d.uniforms.model = MakeModelMatrix(FTransform(FVector(x, y, z)));
            d.prev_model = d.uniforms.model;
            d.uniforms.base_color[0] = d.uniforms.base_color[1] = d.uniforms.base_color[2] = d.uniforms.base_color[3] = 1.0f;
            d.uniforms.material_params[0] = 0.45f;
            d.uniforms.material_params[1] = (i % 3 == 0) ? 0.7f : 0.0f;
            d.bound_origin[0] = x; d.bound_origin[1] = y; d.bound_origin[2] = z;
            d.bound_radius = 32.0f;
            draws.push_back(d);
        }
        dev->UploadClusteredLights(lights);
    };

    const GpuFrameConstants frame = MakeFrameP4(W, H, 0.0f, kRhiAaaFlagSpecularAA);

#if defined(__APPLE__)
    // --- Metal 3: Async Compute Overlap & Indirect Draw Parity ---
    {
        auto mdev = CreateMetalRHIDevice();
        CHECK(mdev != nullptr);
        CHECK(mdev->Initialize(W, H, true, nullptr));
        CHECK(mdev->SupportsAsyncCompute());
        CHECK(mdev->GetCapabilitySummary().supports_async_compute);

        std::vector<RenderDrawItem> draws;
        populateScene(mdev.get(), draws);

        std::vector<uint8_t> fb_async1_ind1, fb_async0_ind1, fb_async1_ind0;
        GpuIndirectStats st_a1_i1{}, st_a0_i1{}, st_a1_i0{};

        {
            ScopedIntCVar g_async("r.AsyncCompute", 1);
            ScopedIntCVar g_ind("r.GpuDriven.IndirectDraw", 1);
            // Warm up 1 frame so sky LUTs & steady-state async clustered light dispatch are exercised cleanly
            CHECK(mdev->RenderFrame(frame, draws, {}, nullptr));
            CHECK(mdev->RenderFrame(frame, draws, {}, nullptr));
            st_a1_i1 = mdev->LastGpuDrivenStats();
            CHECK(ReadbackFb(mdev.get(), fb_async1_ind1));
        }
        {
            ScopedIntCVar g_async("r.AsyncCompute", 0);
            ScopedIntCVar g_ind("r.GpuDriven.IndirectDraw", 1);
            CHECK(mdev->RenderFrame(frame, draws, {}, nullptr));
            st_a0_i1 = mdev->LastGpuDrivenStats();
            CHECK(ReadbackFb(mdev.get(), fb_async0_ind1));
        }
        {
            ScopedIntCVar g_async("r.AsyncCompute", 1);
            ScopedIntCVar g_ind("r.GpuDriven.IndirectDraw", 0);
            CHECK(mdev->RenderFrame(frame, draws, {}, nullptr));
            st_a1_i0 = mdev->LastGpuDrivenStats();
            CHECK(ReadbackFb(mdev.get(), fb_async1_ind0));
        }

        const double mad_async = ComputeRgbaMad(fb_async1_ind1, fb_async0_ind1);
        const double mad_ind   = ComputeRgbaMad(fb_async1_ind1, fb_async1_ind0);
        std::printf("  [Phase4C Metal3] async1(active=%d dispatches=%u ind=%u vis=%u cull=%u) async0(active=%d dispatches=%u) ind0(direct=%u) MAD_async=%.4f MAD_indirect=%.4f\n",
                    st_a1_i1.async_compute_active ? 1 : 0, st_a1_i1.async_compute_dispatches,
                    st_a1_i1.indirect_submitted, st_a1_i1.indirect_visible, st_a1_i1.indirect_culled,
                    st_a0_i1.async_compute_active ? 1 : 0, st_a0_i1.async_compute_dispatches,
                    st_a1_i0.direct_submitted, mad_async, mad_ind);

        CHECK(st_a1_i1.async_compute_active);
        CHECK(st_a1_i1.async_compute_dispatches > 0u);
        CHECK(!st_a0_i1.async_compute_active);
        CHECK_EQ(st_a0_i1.async_compute_dispatches, 0u);
        CHECK_EQ(st_a1_i1.indirect_submitted, 16u);
        CHECK_EQ(st_a1_i1.indirect_visible, 12u);
        CHECK_EQ(st_a1_i1.indirect_culled, 4u);
        CHECK(st_a1_i0.direct_submitted > 0u);
        CHECK(mad_async < 0.5);
        CHECK(mad_ind < 0.5);

        mdev->Shutdown();
    }
#endif

    // --- Vulkan 1.3 (MoltenVK): GPU Compute Indirect Draw Culling & Async Toggle Parity ---
    {
        auto vdev = CreateVulkanRHIDevice();
        CHECK(vdev != nullptr);
        CHECK(vdev->Initialize(W, H, true, nullptr));
        const std::string dname = vdev->DeviceName();
        if (dname.find("Software Parity") != std::string::npos) {
            vdev->Shutdown();
            OOO_SKIP_TEST("No live Vulkan 1.3 ICD available on host");
        }

        std::vector<RenderDrawItem> draws;
        populateScene(vdev.get(), draws);
        // Add a shadow_only draw to verify indirect_submitted excludes shadow_only draws cleanly
        RenderDrawItem shadow_only_d = draws[0];
        shadow_only_d.shadow_only = true;
        draws.push_back(shadow_only_d);

        std::vector<uint8_t> vk_ind1_a1, vk_ind1_a0, vk_ind0_a0;
        GpuIndirectStats vst_i1_a1{}, vst_i0_a0{};

        {
            ScopedIntCVar g_async("r.AsyncCompute", 1);
            ScopedIntCVar g_ind("r.GpuDriven.IndirectDraw", 1);
            CHECK(vdev->RenderFrame(frame, draws, {}, nullptr));
            vst_i1_a1 = vdev->LastGpuDrivenStats();
            CHECK(ReadbackFb(vdev.get(), vk_ind1_a1));
        }
        {
            ScopedIntCVar g_async("r.AsyncCompute", 0);
            ScopedIntCVar g_ind("r.GpuDriven.IndirectDraw", 1);
            CHECK(vdev->RenderFrame(frame, draws, {}, nullptr));
            CHECK(ReadbackFb(vdev.get(), vk_ind1_a0));
        }
        {
            ScopedIntCVar g_async("r.AsyncCompute", 0);
            ScopedIntCVar g_ind("r.GpuDriven.IndirectDraw", 0);
            CHECK(vdev->RenderFrame(frame, draws, {}, nullptr));
            vst_i0_a0 = vdev->LastGpuDrivenStats();
            CHECK(ReadbackFb(vdev.get(), vk_ind0_a0));
        }

        const double vk_mad_async = ComputeRgbaMad(vk_ind1_a1, vk_ind1_a0);
        const double vk_mad_ind   = ComputeRgbaMad(vk_ind1_a1, vk_ind0_a0);
        std::printf("  [Phase4C Vulkan13] ind1(sub=%u vis=%u culled=%u dedicated_async=%d) ind0(direct=%u) MAD_async=%.4f MAD_indirect=%.4f\n",
                    vst_i1_a1.indirect_submitted, vst_i1_a1.indirect_visible, vst_i1_a1.indirect_culled,
                    vdev->SupportsAsyncCompute() ? 1 : 0, vst_i0_a0.direct_submitted,
                    vk_mad_async, vk_mad_ind);

        CHECK_EQ(vst_i1_a1.indirect_submitted, 16u);
        CHECK_EQ(vst_i1_a1.indirect_visible, 12u);
        CHECK_EQ(vst_i1_a1.indirect_culled, 4u);
        CHECK_EQ(vst_i0_a0.direct_submitted, 12u);
        CHECK(vk_mad_async < 0.5);
        CHECK(vk_mad_ind < 0.5);

        vdev->Shutdown();
    }
}
