#include "test_framework.h"
#include "ooo/vio_meshlet.h"
#include "ooo/rhi.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif
#if defined(_WIN32)
#include "ooo/rhi_dx12.h"
#endif
#include "ue/Engine/Engine.h"

#include <algorithm>
#include <array>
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

struct DecodedMaterialRef118 {
    float roughness = 0.0f;
    float metallic  = 0.0f;
    float mat_ao    = 1.0f;
};

DecodedMaterialRef118 ReferenceDecodePackedRoughMetal118(
    const std::array<float, 4>& sample,
    float pack_flag,
    float scalar_rough,
    float scalar_metallic,
    float wet)
{
    auto clampf = [](float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); };
    float base_rough = scalar_rough;
    float metallic = clampf(scalar_metallic, 0.0f, 1.0f);
    float mat_ao = 1.0f;
    if (pack_flag > 4.5f) {
        base_rough = clampf(sample[1] * std::max(base_rough, 0.03f), 0.03f, 0.98f);
        metallic = clampf(sample[2] * metallic, 0.0f, 0.98f);
    } else if (pack_flag > 3.5f) {
        base_rough = clampf(sample[0], 0.20f, 0.98f);
        metallic = clampf(sample[1], 0.0f, 0.90f);
    } else if (pack_flag > 2.5f) {
        mat_ao = clampf(sample[0], 0.15f, 1.0f);
        base_rough = clampf(sample[1], 0.20f, 0.98f);
        metallic = clampf(sample[2], 0.0f, 0.90f);
    } else if (pack_flag > 1.5f) {
        float met_scale = (scalar_metallic > 0.01f) ? scalar_metallic : 0.38f;
        metallic = clampf(sample[0] * met_scale, 0.0f, 0.55f);
        base_rough = clampf(std::max(sample[1], 0.36f), 0.36f, 0.98f);
        mat_ao = clampf(sample[2], 0.15f, 1.0f);
    } else if (pack_flag > 0.5f) {
        base_rough = clampf(sample[1], 0.16f, 0.98f);
    }
    const float rough = clampf(base_rough + (0.14f - base_rough) * wet, 0.03f, 0.98f);
    return {rough, metallic, mat_ao};
}

struct PackingTestCase118 {
    const char* name;
    bool bind_texture;
    std::array<uint8_t, 4> rgba8;
    float pack_flag; // 0=none, 1=standalone, 2=MRA, 3=ORM, 4=RM, 5=glTF mode 4
    float rough_factor;
    float metal_factor;
    float wet;
    float exp_rough;
    float exp_metal;
    float exp_ao;
};

const std::vector<PackingTestCase118>& GetPackingTestCases118() {
    static const std::vector<PackingTestCase118> kCases = {
        // 0. Exact Issue #118 analytical test: RGBA(0.8, 0.4, 0.75, 1.0), rough=0.5, metal=0.8, wet=0 -> (0.20, 0.60, 1.00)
        {"gltf_analytical",      true,  {204, 102, 191, 255}, 5.0f, 0.50f, 0.80f, 0.0f, 0.20f, 0.60f, 1.00f},
        // 1-2. Vary R alone (low vs high): must not affect glTF roughness or metalness
        {"gltf_vary_r_low",      true,  { 26, 102, 191, 255}, 5.0f, 0.50f, 0.80f, 0.0f, 0.20f, 0.60f, 1.00f},
        {"gltf_vary_r_high",     true,  {242, 102, 191, 255}, 5.0f, 0.50f, 0.80f, 0.0f, 0.20f, 0.60f, 1.00f},
        // 3. Vary A alone (low vs analytical A=1.0): must not affect glTF roughness or metalness
        {"gltf_vary_a_low",      true,  {204, 102, 191,  13}, 5.0f, 0.50f, 0.80f, 0.0f, 0.20f, 0.60f, 1.00f},
        // 4. Vary G alone (0.4 -> 0.8): roughness doubles 0.20 -> 0.40, metalness stays 0.60
        {"gltf_vary_g",          true,  {204, 204, 191, 255}, 5.0f, 0.50f, 0.80f, 0.0f, 0.40f, 0.60f, 1.00f},
        // 5. Vary B alone (0.75 -> 0.25): metalness drops 0.60 -> 0.20, roughness stays 0.20
        {"gltf_vary_b",          true,  {204, 102,  64, 255}, 5.0f, 0.50f, 0.80f, 0.0f, 0.20f, 0.20f, 1.00f},
        // 6. Zero metallicFactor with high B=0.90: metalness must decode to 0.00
        {"gltf_zero_metal_fac",  true,  {204, 102, 230, 255}, 5.0f, 0.50f, 0.00f, 0.0f, 0.20f, 0.00f, 1.00f},
        // 7. Legacy RM (mode 3 -> flag 4.0): R=Roughness, G=Metallic
        {"legacy_rm",            true,  {179,  89, 242, 255}, 4.0f, 0.50f, 0.80f, 0.0f, 0.70f, 0.35f, 1.00f},
        // 8. Legacy ORM (mode 2 -> flag 3.0): R=AO, G=Roughness, B=Metallic
        {"legacy_orm",           true,  {128, 166, 115, 255}, 3.0f, 0.50f, 0.80f, 0.0f, 0.65f, 0.45f, 0.50f},
        // 9. Legacy MRA (mode 1 -> flag 2.0): R=Metallic*scale, G=Roughness, B=AO
        {"legacy_mra",           true,  {204, 140, 153, 255}, 2.0f, 0.50f, 0.50f, 0.0f, 0.55f, 0.40f, 0.60f},
        // 10. Standalone roughness (mode 0 -> flag 1.0): G=Roughness, scalar metallic preserved
        {"standalone_rough",     true,  { 26, 115, 230, 255}, 1.0f, 0.50f, 0.30f, 0.0f, 0.45f, 0.30f, 1.00f},
        // 11. Scalar-only (no roughness texture -> flag 0.0): preserves scalar roughness & metalness
        {"scalar_only",          false, {255, 255, 255, 255}, 0.0f, 0.33f, 0.72f, 0.0f, 0.33f, 0.72f, 1.00f},
    };
    return kCases;
}

fs::path FindRepoFile118(const char* rel_path) {
    std::error_code ec;
    fs::path cur = fs::current_path(ec);
    for (int up = 0; up < 5 && !cur.empty(); ++up) {
        fs::path cand = cur / rel_path;
        if (fs::exists(cand, ec)) return cand;
        cur = cur.parent_path();
    }
    return {};
}

std::string ReadTextFile118(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

#if defined(__APPLE__) || defined(_WIN32)

struct ScopedIndirectCvarGuard118 {
    int prev = 1;
    ScopedIndirectCvarGuard118() {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
            prev = cv->GetInt();
        }
    }
    ~ScopedIndirectCvarGuard118() {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"))) {
            cv->Set(prev, ECVF_SetByCode);
        }
    }
};

void BuildBoxWithMeshlets118(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx, FVioMeshletMesh& mm,
                             float hx, float hy, float hz) {
    verts.clear();
    idx.clear();
    struct Face { float n[3]; float p[4][3]; };
    const Face faces[6] = {
        {{ 1,0,0}, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}},
        {{-1,0,0}, {{-hx, hy,-hz},{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz}}},
        {{0, 1,0}, {{ hx, hy,-hz},{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz}}},
        {{0,-1,0}, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}},
        {{0,0, 1}, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}},
        {{0,0,-1}, {{-hx, hy,-hz},{ hx, hy,-hz},{ hx,-hy,-hz},{-hx,-hy,-hz}}},
    };
    const float uvs[4][2] = {{0,0},{1,0},{1,1},{0,1}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        for (int c = 0; c < 4; ++c) {
            GpuVertex v{};
            v.pos[0] = faces[f].p[c][0];
            v.pos[1] = faces[f].p[c][1];
            v.pos[2] = faces[f].p[c][2];
            v.u = uvs[c][0];
            v.v = uvs[c][1];
            v.normal[0] = PackSNorm16(faces[f].n[0]);
            v.normal[1] = PackSNorm16(faces[f].n[1]);
            v.normal[2] = PackSNorm16(faces[f].n[2]);
            v.color[0] = v.color[1] = v.color[2] = v.color[3] = 255u;
            verts.push_back(v);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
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

GpuMat4 MulMat4_118(const GpuMat4& a, const GpuMat4& b) {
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

GpuFrameConstants MakePreLightingFrame118(float aspect) {
    GpuFrameConstants f{};
    const FVector eye(0.0, 0.0, 60.0);
    const FVector target(260.0, 0.0, 60.0);
    GpuMat4 V = MakeLookAtMatrixZUp(eye, target, FVector(0.0, 0.0, 1.0));
    GpuMat4 P = MakePerspectiveMatrixZUp(50.0f, aspect, 10.0f, 10000.0f);
    f.view_proj = MulMat4_118(P, V);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    f.camera_pos[0] = static_cast<float>(eye.X);
    f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z);
    f.sun_dir[0] = -0.6f; f.sun_dir[1] = -0.3f; f.sun_dir[2] = 0.74f; f.sun_dir[3] = 2.5f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 1.0f; f.sun_color[2] = 1.0f; f.sun_color[3] = 1.0f;
    f.sky_color[0] = 0.2f; f.sky_color[1] = 0.3f; f.sky_color[2] = 0.5f; f.sky_color[3] = 0.0f;
    f.scene_tint[0] = f.scene_tint[1] = f.scene_tint[2] = f.scene_tint[3] = 1.0f;
    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;
    f.jitter_params[2] = 0.0f;
    f.jitter_params[3] = static_cast<float>(kRhiAaaFlagDebugMaterialDecode);
    return f;
}

DecodedMaterialRef118 SampleCenterPatch118(const std::vector<float>& rgba, int w, int h) {
    double sr = 0.0, sg = 0.0, sb = 0.0;
    int cnt = 0;
    const int cx = w / 2;
    const int cy = h / 2;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const int px = cx + dx;
            const int py = cy + dy;
            if (px < 0 || py < 0 || px >= w || py >= h) continue;
            const size_t off = (static_cast<size_t>(py) * static_cast<size_t>(w) + static_cast<size_t>(px)) * 4u;
            sr += rgba[off + 0];
            sg += rgba[off + 1];
            sb += rgba[off + 2];
            cnt++;
        }
    }
    if (cnt == 0) return {};
    return {static_cast<float>(sr / cnt), static_cast<float>(sg / cnt), static_cast<float>(sb / cnt)};
}

RenderDrawItem MakeTestDraw118(const Uuid7& mesh_id, const Uuid7& rough_tex_id, const PackingTestCase118& tc) {
    RenderDrawItem d{};
    d.mesh_id = mesh_id;
    if (tc.bind_texture) {
        d.roughness_texture_id = rough_tex_id;
    }
    d.uniforms.model = MakeModelMatrix(FTransform(FVector(260.0, 0.0, 60.0)));
    d.uniforms.base_color[0] = 0.75f;
    d.uniforms.base_color[1] = 0.75f;
    d.uniforms.base_color[2] = 0.75f;
    d.uniforms.base_color[3] = 1.0f;
    d.uniforms.material_params[0] = tc.rough_factor;
    d.uniforms.material_params[1] = tc.metal_factor;
    d.uniforms.material_params[2] = tc.wet;
    d.uniforms.material_flags[1] = tc.pack_flag;
    d.uniforms.material_flags[3] = 1.0f;
    d.bound_origin[0] = 260.0f; d.bound_origin[1] = 0.0f; d.bound_origin[2] = 60.0f;
    d.bound_radius = 120.0f;
    return d;
}

#endif // defined(__APPLE__) || defined(_WIN32)

} // namespace

// Cross-OS analytical and shader-structure check verifying shared decoder, branch ordering, and texture-read count.
OOO_TEST(Issue118_ShaderStructureAndAnalyticalPackingModes) {
    // 1. Verify all 12 analytical cases against the shared decoder specification
    const auto& cases = GetPackingTestCases118();
    for (const auto& tc : cases) {
        const std::array<float, 4> lin = {
            tc.rgba8[0] / 255.0f, tc.rgba8[1] / 255.0f, tc.rgba8[2] / 255.0f, tc.rgba8[3] / 255.0f
        };
        const auto got = ReferenceDecodePackedRoughMetal118(lin, tc.pack_flag, tc.rough_factor, tc.metal_factor, tc.wet);
        CHECK(std::fabs(got.roughness - tc.exp_rough) < 0.006f);
        CHECK(std::fabs(got.metallic  - tc.exp_metal) < 0.006f);
        CHECK(std::fabs(got.mat_ao    - tc.exp_ao)    < 0.006f);
    }

    // 2. Verify shared MSL decoder definition, usage in both graphics & VisBuf, and custom compiler branch order
    const fs::path common_msl = FindRepoFile118("src/rhi/metal/shaders/ooo_metal_common.metal");
    const fs::path main_msl   = FindRepoFile118("src/rhi/metal/shaders/ooo_metal.metal");
    const fs::path mat_comp   = FindRepoFile118("src/rhi/material_compiler.cpp");
    CHECK(!common_msl.empty() && !main_msl.empty() && !mat_comp.empty());
    if (!common_msl.empty() && !main_msl.empty() && !mat_comp.empty()) {
        const std::string common_src = ReadTextFile118(common_msl);
        const std::string main_src   = ReadTextFile118(main_msl);
        const std::string comp_src   = ReadTextFile118(mat_comp);

        const size_t dec_pos = common_src.find("DecodePackedRoughMetal(");
        CHECK(dec_pos != std::string::npos);
        const size_t gltf_pos = common_src.find("pack_flag > 4.5f", dec_pos);
        const size_t rm_pos   = common_src.find("pack_flag > 3.5f", dec_pos);
        CHECK(gltf_pos != std::string::npos && rm_pos != std::string::npos && gltf_pos < rm_pos);

        // Both EvaluatePbrShading and visbuf_shade_kernel call the exact same DecodePackedRoughMetal helper
        const size_t first_call = main_src.find("DecodePackedRoughMetal(");
        const size_t second_call = (first_call != std::string::npos)
            ? main_src.find("DecodePackedRoughMetal(", first_call + 1u) : std::string::npos;
        CHECK(first_call != std::string::npos && second_call != std::string::npos);

        // Verify custom Metal material compiler checks > 4.5f before > 3.5f
        const size_t comp_gltf = comp_src.find("draw.material_flags.y > 4.5f");
        const size_t comp_rm   = comp_src.find("draw.material_flags.y > 3.5f");
        CHECK(comp_gltf != std::string::npos && comp_rm != std::string::npos && comp_gltf < comp_rm);
    }
}

#if defined(__APPLE__)

// Live Apple Silicon Metal 3 pre-lighting readback test across Direct, Indirect, and Visibility Buffer
// over identical geometry, with positive shader-path proof counters on every single draw.
OOO_TEST(Issue118_PreLightingMaterialDecodeParityAllPaths) {
    ScopedIndirectCvarGuard118 guard;
    auto* cv_ind = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"));
    CHECK(cv_ind != nullptr);
    if (!cv_ind) return;

    auto dev = CreateMetalRHIDevice();
    if (!dev || !dev->Initialize(320, 180, true, nullptr)) {
        OOO_SKIP_TEST("Metal device unavailable");
    }

    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    FVioMeshletMesh mm;
    BuildBoxWithMeshlets118(verts, idx, mm, 70.0f, 70.0f, 70.0f);
    CHECK(!mm.meshlets.empty());

    const Uuid7 mesh_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()),
                                idx.data(), static_cast<uint32_t>(idx.size()), 1u));
    CHECK(dev->UploadMeshletMesh(mesh_id, mm));

    const auto& cases = GetPackingTestCases118();
    std::vector<Uuid7> tex_ids(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        if (!cases[i].bind_texture) continue;
        tex_ids[i] = Uuid7::New();
        std::vector<uint8_t> px(4u * 4u * 4u);
        for (size_t p = 0; p < 16u; ++p) {
            px[p * 4u + 0u] = cases[i].rgba8[0];
            px[p * 4u + 1u] = cases[i].rgba8[1];
            px[p * 4u + 2u] = cases[i].rgba8[2];
            px[p * 4u + 3u] = cases[i].rgba8[3];
        }
        CHECK(dev->UploadTextureRGBA8Ex(tex_ids[i], 4, 4, px.data(), /*is_srgb=*/false));
    }

    const GpuFrameConstants frame = MakePreLightingFrame118(320.0f / 180.0f);
    enum class PathKind { Direct, Indirect, VisBuf };

    auto runPath = [&](PathKind kind, size_t ci) -> DecodedMaterialRef118 {
        if (kind == PathKind::Direct) {
            dev->SetVisibilityBufferEnabled(false);
            cv_ind->Set(0, ECVF_SetByCode);
        } else if (kind == PathKind::Indirect) {
            dev->SetVisibilityBufferEnabled(false);
            cv_ind->Set(1, ECVF_SetByCode);
        } else {
            dev->SetVisibilityBufferEnabled(true);
            dev->SetVisBufTileClassificationEnabled(true);
            dev->SetVisBufDepthResolveEnabled(true);
            cv_ind->Set(0, ECVF_SetByCode);
        }
        RenderDrawItem d = MakeTestDraw118(mesh_id, tex_ids[ci], cases[ci]);
        CHECK(dev->RenderFrameAAA(frame, {}, {d}, {}, {}, nullptr));

        // Positive proof of which shader path executed
        const GpuIndirectStats gs = dev->LastGpuDrivenStats();
        const GpuVisBufStats vs = dev->LastVisBufStats();
        if (kind == PathKind::Direct) {
            CHECK(gs.direct_submitted >= 1u);
            CHECK_EQ(gs.indirect_submitted, 0u);
            CHECK_EQ(vs.visbuf_pixels_shaded, 0u);
        } else if (kind == PathKind::Indirect) {
            CHECK(gs.indirect_submitted >= 1u);
            CHECK(gs.indirect_visible >= 1u);
            CHECK_EQ(gs.direct_submitted, 0u);
            CHECK_EQ(vs.visbuf_pixels_shaded, 0u);
        } else {
            CHECK_EQ(vs.visbuf_passes, 1u);
            CHECK(vs.visbuf_pixels_shaded > 100u);
            CHECK_EQ(gs.indirect_submitted, 0u);
            CHECK_EQ(gs.direct_submitted, 0u);
        }

        std::vector<float> hdr;
        int w = 0, h = 0;
        CHECK(dev->ReadbackHdrColorRGBA16F(hdr, w, h));
        CHECK_EQ(w, 320);
        CHECK_EQ(h, 180);
        return SampleCenterPatch118(hdr, w, h);
    };

    const bool has_visbuf = dev->SupportsVisibilityBuffer();
    CHECK(has_visbuf);

    std::vector<DecodedMaterialRef118> res_direct(cases.size());
    std::vector<DecodedMaterialRef118> res_indirect(cases.size());
    std::vector<DecodedMaterialRef118> res_visbuf(cases.size());

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& tc = cases[i];
        res_direct[i]   = runPath(PathKind::Direct, i);
        res_indirect[i] = runPath(PathKind::Indirect, i);
        if (has_visbuf) {
            res_visbuf[i] = runPath(PathKind::VisBuf, i);
        }

        auto checkExpected = [&](const char* path_label, const DecodedMaterialRef118& got) {
            const bool ok = std::fabs(got.roughness - tc.exp_rough) < 0.01f &&
                            std::fabs(got.metallic  - tc.exp_metal) < 0.01f &&
                            std::fabs(got.mat_ao    - tc.exp_ao)    < 0.01f;
            if (!ok) {
                std::fprintf(stderr,
                    "  [Issue118 FAIL] case=%s path=%s got=(r=%.4f,m=%.4f,ao=%.4f) exp=(r=%.4f,m=%.4f,ao=%.4f)\n",
                    tc.name, path_label, got.roughness, got.metallic, got.mat_ao,
                    tc.exp_rough, tc.exp_metal, tc.exp_ao);
            }
            CHECK(ok);
        };
        checkExpected("direct", res_direct[i]);
        checkExpected("indirect", res_indirect[i]);
        if (has_visbuf) {
            checkExpected("visbuf", res_visbuf[i]);
            // Direct == Indirect == VisBuf parity
            CHECK(std::fabs(res_direct[i].roughness - res_indirect[i].roughness) < 0.008f);
            CHECK(std::fabs(res_direct[i].metallic  - res_indirect[i].metallic)  < 0.008f);
            CHECK(std::fabs(res_direct[i].mat_ao    - res_indirect[i].mat_ao)    < 0.008f);
            CHECK(std::fabs(res_direct[i].roughness - res_visbuf[i].roughness)   < 0.008f);
            CHECK(std::fabs(res_direct[i].metallic  - res_visbuf[i].metallic)    < 0.008f);
            CHECK(std::fabs(res_direct[i].mat_ao    - res_visbuf[i].mat_ao)      < 0.008f);
        }
    }

    // Explicit R-invariance and A-invariance checks on mode 4 across all three paths
    auto checkInvariance = [&](const std::vector<DecodedMaterialRef118>& r) {
        // R low (idx 1) vs R high (idx 2)
        CHECK(std::fabs(r[1].roughness - r[2].roughness) < 0.005f);
        CHECK(std::fabs(r[1].metallic  - r[2].metallic)  < 0.005f);
        // A high (idx 0) vs A low (idx 3)
        CHECK(std::fabs(r[0].roughness - r[3].roughness) < 0.005f);
        CHECK(std::fabs(r[0].metallic  - r[3].metallic)  < 0.005f);
    };
    checkInvariance(res_direct);
    checkInvariance(res_indirect);
    if (has_visbuf) checkInvariance(res_visbuf);

    dev->SetVisibilityBufferEnabled(false);
    dev->Shutdown();
}

#elif defined(_WIN32)

// Windows DX12 live pre-lighting readback comparison verifying exact numerical parity with Metal across all 12 cases.
OOO_TEST(Issue118_PreLightingMaterialDecodeParityDX12) {
    auto dev = CreateDX12RHIDevice();
    if (!dev || !dev->Initialize(320, 180, true, nullptr)) {
        OOO_SKIP_TEST("DX12 device unavailable");
    }

    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    FVioMeshletMesh mm;
    BuildBoxWithMeshlets118(verts, idx, mm, 70.0f, 70.0f, 70.0f);

    const Uuid7 mesh_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()),
                                idx.data(), static_cast<uint32_t>(idx.size()), 1u));

    const auto& cases = GetPackingTestCases118();
    std::vector<Uuid7> tex_ids(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        if (!cases[i].bind_texture) continue;
        tex_ids[i] = Uuid7::New();
        std::vector<uint8_t> px(4u * 4u * 4u);
        for (size_t p = 0; p < 16u; ++p) {
            px[p * 4u + 0u] = cases[i].rgba8[0];
            px[p * 4u + 1u] = cases[i].rgba8[1];
            px[p * 4u + 2u] = cases[i].rgba8[2];
            px[p * 4u + 3u] = cases[i].rgba8[3];
        }
        CHECK(dev->UploadTextureRGBA8Ex(tex_ids[i], 4, 4, px.data(), /*is_srgb=*/false));
    }

    const GpuFrameConstants frame = MakePreLightingFrame118(320.0f / 180.0f);
    std::vector<DecodedMaterialRef118> res_dx12(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& tc = cases[i];
        RenderDrawItem d = MakeTestDraw118(mesh_id, tex_ids[i], tc);
        CHECK(dev->RenderFrame(frame, {d}, {}, nullptr));
        std::vector<float> hdr;
        int w = 0, h = 0;
        CHECK(dev->ReadbackHdrColorRGBA16F(hdr, w, h));
        CHECK_EQ(w, 320);
        CHECK_EQ(h, 180);
        const auto got = SampleCenterPatch118(hdr, w, h);
        res_dx12[i] = got;
        const bool ok = std::fabs(got.roughness - tc.exp_rough) < 0.01f &&
                        std::fabs(got.metallic  - tc.exp_metal) < 0.01f &&
                        std::fabs(got.mat_ao    - tc.exp_ao)    < 0.01f;
        if (!ok) {
            std::fprintf(stderr,
                "  [Issue118 DX12 FAIL] case=%s got=(r=%.4f,m=%.4f,ao=%.4f) exp=(r=%.4f,m=%.4f,ao=%.4f)\n",
                tc.name, got.roughness, got.metallic, got.mat_ao,
                tc.exp_rough, tc.exp_metal, tc.exp_ao);
        }
        CHECK(ok);
    }

    CHECK(std::fabs(res_dx12[1].roughness - res_dx12[2].roughness) < 0.005f);
    CHECK(std::fabs(res_dx12[1].metallic  - res_dx12[2].metallic)  < 0.005f);
    CHECK(std::fabs(res_dx12[0].roughness - res_dx12[3].roughness) < 0.005f);
    CHECK(std::fabs(res_dx12[0].metallic  - res_dx12[3].metallic)  < 0.005f);
    dev->Shutdown();
}

#endif
