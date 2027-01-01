#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/rhi.h"
#include "ooo/vio_meshlet.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

struct Float2Ref93 { float x, y; };
struct Float3Ref93 { float r, g, b; };

Float2Ref93 PackRecvRgb565ToRG8Cpu93(Float3Ref93 c) {
    const float sr = std::sqrt(std::clamp(c.r, 0.0f, 1.0f));
    const float sg = std::sqrt(std::clamp(c.g, 0.0f, 1.0f));
    const float sb = std::sqrt(std::clamp(c.b, 0.0f, 1.0f));
    const uint32_t r5 = std::min<uint32_t>(31u, static_cast<uint32_t>(std::lround(sr * 31.0f)));
    const uint32_t g6 = std::min<uint32_t>(63u, static_cast<uint32_t>(std::lround(sg * 63.0f)));
    const uint32_t b5 = std::min<uint32_t>(31u, static_cast<uint32_t>(std::lround(sb * 31.0f)));
    const uint32_t w16 = (r5 << 11u) | (g6 << 5u) | b5;
    return {
        static_cast<float>(w16 & 0xFFu) / 255.0f,
        static_cast<float>((w16 >> 8u) & 0xFFu) / 255.0f
    };
}

Float3Ref93 UnpackRecvRgb565FromRG8Cpu93(Float2Ref93 rg) {
    const uint32_t lo = std::min<uint32_t>(255u, static_cast<uint32_t>(std::lround(std::clamp(rg.x, 0.0f, 1.0f) * 255.0f)));
    const uint32_t hi = std::min<uint32_t>(255u, static_cast<uint32_t>(std::lround(std::clamp(rg.y, 0.0f, 1.0f) * 255.0f)));
    const uint32_t w16 = lo | (hi << 8u);
    const float sr = static_cast<float>((w16 >> 11u) & 31u) / 31.0f;
    const float sg = static_cast<float>((w16 >> 5u)  & 63u) / 63.0f;
    const float sb = static_cast<float>(w16          & 31u) / 31.0f;
    return {sr * sr, sg * sg, sb * sb};
}

#if defined(__APPLE__)
struct ScopedCvarInt93 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt93(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt93() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

bool InitMcp93(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue93-test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp93(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
    const std::string req =
        "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
        ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + tool +
        "\",\"arguments\":" + args_json + "}}";
    const std::string resp = srv.HandleJsonRpcMessage(req);
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(resp.c_str())), root) || !root) return nullptr;
    const TSharedPtr<FJsonObject>* result = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), result) || !result || !*result) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*result)->TryGetArrayField(TEXT("content"), content) || !content || content->Num() == 0) return nullptr;
    FString txt;
    if (!(*content)[0] || (*content)[0]->Type != EJson::Object ||
        !(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
    TSharedPtr<FJsonObject> payload;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), payload)) return nullptr;
    return payload;
}

std::string MakePanelGltfJson93(const char* name, float r, float g, float b, float metal, float rough) {
    char buf[1600];
    std::snprintf(buf, sizeof(buf),
        R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":0}]}],"materials":[{"name":"%s","doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[%.4f,%.4f,%.4f,1.0],"metallicFactor":%.3f,"roughnessFactor":%.3f}}],"buffers":[{"byteLength":108,"uri":"data:application/octet-stream;base64,AAAAAAAAoMIAAKDCAAAAAAAAoMIAAKBCAAAAAAAAoEIAAKBCAAAAAAAAoEIAAKDCAACAvwAAAAAAAAAAAACAvwAAAAAAAAAAAACAvwAAAAAAAAAAAACAvwAAAAAAAAAAAAABAAIAAAACAAMA"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":48,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":96,"byteLength":12,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,-80,-80],"max":[0,80,80]},{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}]})",
        name, r, g, b, metal, rough);
    return std::string(buf);
}

void BuildPanelQuad93(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx, FVioMeshletMesh* out_mm,
                      float half_y, float half_z) {
    verts.clear();
    idx.clear();
    const float ys[4] = {-half_y, half_y, half_y, -half_y};
    const float zs[4] = {-half_z, -half_z, half_z, half_z};
    const float us[4] = {0.f, 1.f, 1.f, 0.f};
    const float vs[4] = {0.f, 0.f, 1.f, 1.f};
    for (int k = 0; k < 4; ++k) {
        GpuVertex gv{};
        gv.pos[0] = 0.0f; gv.pos[1] = ys[k]; gv.pos[2] = zs[k];
        gv.u = us[k]; gv.v = vs[k];
        gv.normal[0] = PackSNorm16(-1.0f);
        gv.normal[1] = 0;
        gv.normal[2] = 0;
        gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
        verts.push_back(gv);
    }
    idx = {0u, 2u, 1u, 0u, 3u, 2u, 0u, 1u, 2u, 0u, 2u, 3u};

    if (out_mm) {
        *out_mm = FVioMeshletMesh{};
        out_mm->lod_count = 1u;
        for (int k = 0; k < 4; ++k) {
            out_mm->lod_positions.push_back(FVector3f(0.0f, ys[k], zs[k]));
            out_mm->lod_normals.push_back(FVector3f(-1.0f, 0.0f, 0.0f));
            out_mm->lod_uvs.push_back(FVector2f(us[k], vs[k]));
            out_mm->lod_colors.push_back(FColor(255, 255, 255, 255));
            out_mm->meshlet_vertices.push_back(static_cast<uint32_t>(k));
        }
        out_mm->meshlet_triangles = {0u, 2u, 1u, 0u, 3u, 2u};
        FVioMeshlet ml{};
        ml.vertex_offset = 0u;
        ml.vertex_count = 4u;
        ml.triangle_offset = 0u;
        ml.triangle_count = 2u;
        ml.bound_radius = std::sqrt(half_y * half_y + half_z * half_z);
        ml.cone_axis[0] = -1.0f;
        ml.cone_cutoff = 1.0f;
        ml.parent_error = 1e30f;
        ml.lod_level = 0u;
        out_mm->meshlets.push_back(ml);
        FVioMeshletGroup g{};
        g.parent_bound_radius = ml.bound_radius;
        g.parent_error = 1e30f;
        g.first_meshlet = 0u;
        g.meshlet_count = 1u;
        out_mm->groups.push_back(g);
    }
}

struct PatchRgb93 {
    double r = 0.0, g = 0.0, b = 0.0;
};

PatchRgb93 SampleRgba8Patch93(const std::vector<uint8_t>& img, int w, int h, int cx, int cy, int half_w, int half_h) {
    PatchRgb93 out{};
    size_t n = 0;
    for (int y = std::max(0, cy - half_h); y < std::min(h, cy + half_h); ++y) {
        for (int x = std::max(0, cx - half_w); x < std::min(w, cx + half_w); ++x) {
            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            out.r += img[o + 0];
            out.g += img[o + 1];
            out.b += img[o + 2];
            n++;
        }
    }
    if (n > 0) {
        out.r /= static_cast<double>(n);
        out.g /= static_cast<double>(n);
        out.b /= static_cast<double>(n);
    }
    return out;
}

GpuFrameConstants MakeFrame93(int w, int h, const FVector& eye, const FVector& tgt,
                              float fov_deg, uint32_t aaa_flags, float sky_inten = 1.4f,
                              float sun_inten = 3.2f) {
    GpuFrameConstants f{};
    const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1, h));
    const GpuMat4 view = MakeLookAtMatrixZUp(eye, tgt, FVector(0.0, 0.0, 1.0));
    const GpuMat4 proj = MakePerspectiveMatrixZUp(fov_deg, aspect, 10.0f, 20000.0f);
    f.view_proj = MultiplyMat4(proj, view);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    f.camera_pos[0] = static_cast<float>(eye.X);
    f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z);
    f.camera_pos[3] = 1.0f;
    f.sun_dir[0] = -0.55f; f.sun_dir[1] = -0.35f; f.sun_dir[2] = 0.76f; f.sun_dir[3] = sun_inten;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 0.96f; f.sun_color[2] = 0.88f; f.sun_color[3] = sky_inten;
    f.sky_color[0] = 0.65f * sky_inten;
    f.sky_color[1] = 0.80f * sky_inten;
    f.sky_color[2] = 1.00f * sky_inten;
    f.sky_color[3] = 0.0f;
    f.scene_tint[0] = f.scene_tint[1] = f.scene_tint[2] = f.scene_tint[3] = 1.0f;
    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;
    f.pp_fade_color[3] = 1.0f;
    f.post_params[2] = 2.0f;
    f.jitter_params[2] = 1.0f;
    f.jitter_params[3] = static_cast<float>(aaa_flags);
    return f;
}

RenderDrawItem MakePanelDraw93(const Uuid7& mesh_id, const FTransform& xf,
                               float r, float g, float b, float metal, float rough,
                               bool use_meshlet = false, float emissive_strength = 0.0f) {
    RenderDrawItem d{};
    d.mesh_id = mesh_id;
    d.meshlet_id = use_meshlet ? mesh_id : Uuid7{};
    d.use_meshlet_shader = use_meshlet;
    d.uniforms.model = MakeModelMatrix(xf);
    d.prev_model = d.uniforms.model;
    d.uniforms.base_color[0] = r;
    d.uniforms.base_color[1] = g;
    d.uniforms.base_color[2] = b;
    d.uniforms.base_color[3] = 1.0f;
    d.uniforms.material_params[0] = rough;
    d.uniforms.material_params[1] = metal;
    d.uniforms.material_params[2] = 0.0f;
    d.uniforms.material_flags[3] = 0.0f;
    d.uniforms.extra_params[2] = emissive_strength;
    d.bound_origin[0] = static_cast<float>(xf.GetLocation().X);
    d.bound_origin[1] = static_cast<float>(xf.GetLocation().Y);
    d.bound_origin[2] = static_cast<float>(xf.GetLocation().Z);
    d.bound_radius = 400.0f;
    d.cast_shadow = false;
    return d;
}

RtInstanceDesc MakeRtInst93(const Uuid7& mesh_id, const FTransform& xf,
                            float r, float g, float b, float rough,
                            float er = 0.0f, float eg = 0.0f, float eb = 0.0f) {
    RtInstanceDesc inst{};
    inst.mesh_id = mesh_id;
    inst.transform = MakeModelMatrix(xf);
    inst.mask = 0xFFu;
    inst.albedo[0] = r; inst.albedo[1] = g; inst.albedo[2] = b;
    inst.roughness = rough;
    inst.emissive[0] = er; inst.emissive[1] = eg; inst.emissive[2] = eb;
    return inst;
}
#endif

} // namespace

OOO_TEST(Issue93_Rgb565SqrtReceiverPackingRoundTripAndLowLight) {
    // 1. Exhaustive round-trip stability across all 65,536 RGB565 code words
    for (uint32_t w16 = 0u; w16 < 65536u; ++w16) {
        const Float2Ref93 rg_in{
            static_cast<float>(w16 & 0xFFu) / 255.0f,
            static_cast<float>((w16 >> 8u) & 0xFFu) / 255.0f
        };
        const Float3Ref93 lin = UnpackRecvRgb565FromRG8Cpu93(rg_in);
        const Float2Ref93 rg_out = PackRecvRgb565ToRG8Cpu93(lin);
        const uint32_t lo = static_cast<uint32_t>(std::lround(rg_out.x * 255.0f));
        const uint32_t hi = static_cast<uint32_t>(std::lround(rg_out.y * 255.0f));
        CHECK_EQ(lo | (hi << 8u), w16);
    }

    // 2. Exact zero preservation for black conductor
    {
        const Float3Ref93 z = UnpackRecvRgb565FromRG8Cpu93(PackRecvRgb565ToRG8Cpu93({0.0f, 0.0f, 0.0f}));
        CHECK_EQ(z.r, 0.0f);
        CHECK_EQ(z.g, 0.0f);
        CHECK_EQ(z.b, 0.0f);
    }

    // 3. Monotonic low-light ramp with fine dark resolution (sqrt encoding beats linear 8-bit near zero)
    float prev_r = -1.0f;
    for (int i = 0; i <= 100; ++i) {
        const float v = static_cast<float>(i) * 0.002f; // 0.000 .. 0.200
        const Float3Ref93 u = UnpackRecvRgb565FromRG8Cpu93(PackRecvRgb565ToRG8Cpu93({v, v, v}));
        CHECK(u.r >= prev_r);
        prev_r = u.r;
    }

    // 4. Dark colored conductor & saturated orange accuracy
    {
        const Float3Ref93 dark_cu{0.18f, 0.02f, 0.01f};
        const Float3Ref93 u = UnpackRecvRgb565FromRG8Cpu93(PackRecvRgb565ToRG8Cpu93(dark_cu));
        CHECK_NEAR(u.r, dark_cu.r, 0.015f);
        CHECK_NEAR(u.g, dark_cu.g, 0.006f);
        CHECK_NEAR(u.b, dark_cu.b, 0.005f);
        CHECK(u.r > u.b * 10.0f);
    }
}

#if defined(__APPLE__)
OOO_TEST(Issue93_Metal3_ThreePanelGltfReproAmbientSweepConductorsGrazingAndRoutes) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3 || !cap.supports_raytracing_api) {
        return;
    }

    // ------------------------------------------------------------------------
    // Part 1: Original 3-panel glTF repro via McpServer (RT 1 -> 0 -> 1 + Low/Med/High)
    // ------------------------------------------------------------------------
    {
        ScopedCvarInt93 cv_ae("r.AutoExposure", 0);
        ScopedCvarInt93 cv_bl("r.Bloom", 0);
        ScopedCvarInt93 cv_rt("r.RayTracing", 1);
        ScopedCvarInt93 cv_rq("r.RayTracing.Quality", 2);

        const fs::path tmp_dir = fs::path(ooo_test::ArtifactDir()) / ("issue93_" + Uuid7::New().ToString());
        std::error_code ec;
        fs::create_directories(tmp_dir, ec);
        const fs::path p_black  = tmp_dir / "panel_black.gltf";
        const fs::path p_orange = tmp_dir / "panel_orange.gltf";
        const fs::path p_gray   = tmp_dir / "panel_gray.gltf";
        {
            std::ofstream(p_black)  << MakePanelGltfJson93("Black",  0.0f,  0.0f,   0.0f,   1.0f, 0.80f);
            std::ofstream(p_orange) << MakePanelGltfJson93("Orange", 0.78f, 0.042f, 0.014f, 0.0f, 0.64f);
            std::ofstream(p_gray)   << MakePanelGltfJson93("Gray",   0.21f, 0.21f,  0.21f,  0.0f, 0.64f);
        }

        McpServerConfig cfg;
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 360;
        cfg.rhi_backend = RHIBackendPreference::Metal3;

        McpServer srv;
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcp93(srv));
        int req_id = 10;

        auto importPanel = [&](const fs::path& p, float y_pos) {
            const std::string args = "{\"path\":\"" + ooo_test::NormalizeSlashes(p.string()) +
                                     "\",\"spawn_into_world\":true,\"location\":[0," + std::to_string(y_pos) + ",300]}";
            auto r = CallMcp93(srv, ++req_id, "asset_import", args);
            bool ok = false;
            CHECK(r && r->TryGetBoolField(TEXT("ok"), ok) && ok);
        };
        importPanel(p_black,  1020.0f);
        importPanel(p_orange, 1200.0f);
        importPanel(p_gray,   1380.0f);

        auto cam_r = CallMcp93(srv, ++req_id, "camera_set_view",
            R"({"location":[-800,1200,300],"look_at":[0,1200,300],"fov":48,"exposure":0,"bloom":0,"vignette":0})");
        CHECK(cam_r != nullptr);

        auto measurePanels = [&](int rt_mode, int q_tier, PatchRgb93& out_blk, PatchRgb93& out_org, PatchRgb93& out_gry) {
            IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing"))->Set(rt_mode, ECVF_SetByCode);
            IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.Quality"))->Set(q_tier, ECVF_SetByCode);
            CHECK(CallMcp93(srv, ++req_id, "render_hardware_benchmark", R"({"frames":6,"warmup_frames":4})") != nullptr);
            std::vector<uint8_t> rgba;
            int rw = 0, rh = 0;
            CHECK(srv.GetRenderer() && srv.GetRenderer()->Device());
            CHECK(srv.GetRenderer()->Device()->ReadbackColorRGBA8(rgba, rw, rh) && rw == 640 && rh == 360);
            // Scaled 1/3 coordinates from 1920x1080 centers (470, 960, 1450; Y=540) -> (157, 320, 483; Y=180)
            out_blk = SampleRgba8Patch93(rgba, rw, rh, 157, 180, 18, 20);
            out_org = SampleRgba8Patch93(rgba, rw, rh, 320, 180, 18, 20);
            out_gry = SampleRgba8Patch93(rgba, rw, rh, 483, 180, 18, 20);
        };

        PatchRgb93 blk_on1, org_on1, gry_on1;
        PatchRgb93 blk_off, org_off, gry_off;
        PatchRgb93 blk_on2, org_on2, gry_on2;
        PatchRgb93 blk_low, org_low, gry_low;
        PatchRgb93 blk_hi,  org_hi,  gry_hi;

        measurePanels(1, 2, blk_on1, org_on1, gry_on1);
        measurePanels(0, 2, blk_off, org_off, gry_off);
        measurePanels(1, 2, blk_on2, org_on2, gry_on2);
        measurePanels(1, 1, blk_low, org_low, gry_low);
        measurePanels(1, 3, blk_hi,  org_hi,  gry_hi);

        // Black metallic conductor MUST NOT turn blue-gray on ANY RT tier (Low, Medium, High)!
        CHECK(blk_on1.r <= 6.0 && blk_on1.g <= 6.0 && blk_on1.b <= 6.0);
        CHECK(blk_on2.r <= 6.0 && blk_on2.g <= 6.0 && blk_on2.b <= 6.0);
        CHECK(blk_low.r <= 6.0 && blk_low.g <= 6.0 && blk_low.b <= 6.0);
        CHECK(blk_hi.r  <= 6.0 && blk_hi.g  <= 6.0 && blk_hi.b  <= 6.0);
        CHECK(std::abs(blk_on1.b - blk_off.b) <= 3.0);
        CHECK(std::abs(blk_low.b - blk_off.b) <= 3.0);

        // Saturated orange dielectric MUST preserve saturation (no blue washout!)
        CHECK(org_on1.r > 180.0);
        CHECK(org_on1.r - org_on1.b > 130.0);
        CHECK(std::abs(org_on1.b - org_off.b) <= 18.0);
        CHECK(std::abs(org_on1.g - org_off.g) <= 18.0);
        CHECK(std::abs(org_on1.b - org_on2.b) <= 3.0);

        // Neutral gray stays balanced and tracks RT-off response without washout
        CHECK(std::abs(gry_on1.r - gry_off.r) <= 12.0);
        CHECK(std::abs(gry_on1.g - gry_off.g) <= 12.0);
        CHECK(std::abs(gry_on1.b - gry_off.b) <= 12.0);
        CHECK(std::abs(gry_on1.b - gry_on2.b) <= 3.0);

        std::printf("  [Issue93 MCP 3-Panel] RT_off: blk=(%.1f,%.1f,%.1f) org=(%.1f,%.1f,%.1f) gry=(%.1f,%.1f,%.1f)\n",
                    blk_off.r, blk_off.g, blk_off.b, org_off.r, org_off.g, org_off.b, gry_off.r, gry_off.g, gry_off.b);
        std::printf("  [Issue93 MCP 3-Panel] RT_med: blk=(%.1f,%.1f,%.1f) org=(%.1f,%.1f,%.1f) gry=(%.1f,%.1f,%.1f) low_blk=(%.1f,%.1f,%.1f) hi_blk=(%.1f,%.1f,%.1f)\n",
                    blk_on1.r, blk_on1.g, blk_on1.b, org_on1.r, org_on1.g, org_on1.b, gry_on1.r, gry_on1.g, gry_on1.b,
                    blk_low.r, blk_low.g, blk_low.b, blk_hi.r, blk_hi.g, blk_hi.b);

        srv.Shutdown();
        fs::remove_all(tmp_dir, ec);
    }

    // ------------------------------------------------------------------------
    // Part 2 & 3: Direct Metal 3 RHI tests:
    //  - Constant material with varying ambient intensity (intrinsic vs proxy separation)
    //  - Dark colored conductor (red copper/crimson metal)
    //  - Bright grazing-angle dielectric control (real Fresnel reflections preserved!)
    //  - Conventional raster vs Skinned mesh vs Visibility Buffer parity
    // ------------------------------------------------------------------------
    {
        auto dev = CreateMetalRHIDevice();
        CHECK(dev != nullptr);
        const int W = 320, H = 180;
        CHECK(dev->Initialize(W, H, true, nullptr));

        const Uuid7 id_quad = Uuid7::New();
        const Uuid7 id_wall = Uuid7::New();
        const Uuid7 id_skin_asset = Uuid7::New();
        const Uuid7 id_skin_inst_blk = Uuid7::New();
        const Uuid7 id_skin_inst_org = Uuid7::New();

        std::vector<GpuVertex> qv, wv;
        std::vector<uint32_t> qi, wi;
        FVioMeshletMesh qmm;
        BuildPanelQuad93(qv, qi, &qmm, 75.0f, 75.0f);
        BuildPanelQuad93(wv, wi, nullptr, 900.0f, 700.0f);
        CHECK(dev->UploadStaticMesh(id_quad, qv.data(), static_cast<uint32_t>(qv.size()), qi.data(), static_cast<uint32_t>(qi.size()), 1u));
        CHECK(dev->UploadMeshletMesh(id_quad, qmm));
        CHECK(dev->BuildRayTracingBLAS(id_quad));
        CHECK(dev->UploadStaticMesh(id_wall, wv.data(), static_cast<uint32_t>(wv.size()), wi.data(), static_cast<uint32_t>(wi.size()), 1u));
        CHECK(dev->BuildRayTracingBLAS(id_wall));

        // Upload skinned asset version of the same panel quad
        std::vector<GpuSkinVertex> skv(qv.size());
        for (size_t i = 0; i < qv.size(); ++i) {
            skv[i].pos[0] = qv[i].pos[0]; skv[i].pos[1] = qv[i].pos[1]; skv[i].pos[2] = qv[i].pos[2];
            skv[i].normal[0] = qv[i].normal[0]; skv[i].normal[1] = qv[i].normal[1]; skv[i].normal[2] = qv[i].normal[2];
            skv[i].u = qv[i].u; skv[i].v = qv[i].v;
            skv[i].color[0] = skv[i].color[1] = skv[i].color[2] = skv[i].color[3] = 255u;
            skv[i].bone_indices[0] = 0u;
            skv[i].bone_weights[0] = 255u;
        }
        CHECK(dev->UploadSkinnedAsset(id_skin_asset, skv.data(), static_cast<uint32_t>(skv.size()), qi.data(), static_cast<uint32_t>(qi.size())));
        const GpuMat4 identity_bone = MakeModelMatrix(FTransform::Identity);

        // 2a. Ambient-intensity sweep + Dark colored conductor (0.18, 0.02, 0.01, metal=1, rough=0.55)
        // Place a bright neutral emissive wall behind the camera so RT rays return bright neutral bounce light
        // even when sky/ambient intensity is dropped very low!
        {
            const FVector eye(-400.0, 0.0, 0.0);
            const FVector tgt(0.0, 0.0, 0.0);
            const FTransform xf_panel(FVector(0.0, 0.0, 0.0));
            const FTransform xf_wall(FVector(-650.0, 0.0, 0.0));

            const std::vector<RenderDrawItem> draws = {
                MakePanelDraw93(id_quad, xf_panel, 0.18f, 0.02f, 0.01f, 1.0f, 0.55f, false),
                MakePanelDraw93(id_wall, xf_wall,  1.0f,  1.0f,  1.0f,  0.0f, 0.80f, false, 2.5f)
            };
            const std::vector<RtInstanceDesc> rt_insts = {
                MakeRtInst93(id_quad, xf_panel, 0.18f, 0.02f, 0.01f, 0.55f),
                MakeRtInst93(id_wall, xf_wall,  1.0f,  1.0f,  1.0f,  0.80f, 2.5f, 2.5f, 2.5f)
            };
            CHECK(dev->BuildRayTracingTLAS(rt_insts));
            dev->SetVisibilityBufferEnabled(false);
            dev->SetRayTracingResolutionDivisor(2u);
            dev->SetRayTracingDispatchLimits({1u, 1u});

            auto runAmbient = [&](float sky_i, bool rt_on) -> PatchRgb93 {
                const uint32_t flags = rt_on ? (64u | 512u) : 0u;
                const GpuFrameConstants fc = MakeFrame93(W, H, eye, tgt, 48.0f, flags, sky_i, 0.0f);
                for (int i = 0; i < 2; ++i) CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
                dev->WaitForGpuPassTimings();
                std::vector<uint8_t> rgba;
                int rw = 0, rh = 0;
                CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
                return SampleRgba8Patch93(rgba, rw, rh, W / 2, H / 2, 20, 20);
            };

            const PatchRgb93 cu_dim_off = runAmbient(0.08f, false);
            const PatchRgb93 cu_dim_on  = runAmbient(0.08f, true);
            const PatchRgb93 cu_bri_off = runAmbient(1.40f, false);
            const PatchRgb93 cu_bri_on  = runAmbient(1.40f, true);

            // Under dim ambient with a bright emissive bounce wall, RT MUST still deliver strong RED metallic
            // bounce (proving intrinsic receiver response is independent of low ambient radiance!)
            const double dim_dr = cu_dim_on.r - cu_dim_off.r;
            const double dim_db = cu_dim_on.b - cu_dim_off.b;
            const double bri_dr = cu_bri_on.r - cu_bri_off.r;
            const double bri_db = cu_bri_on.b - cu_bri_off.b;
            CHECK(dim_dr > 20.0);
            CHECK(dim_dr > dim_db * 2.5);
            CHECK(bri_dr > 10.0);
            CHECK(bri_dr > bri_db * 2.5);
            std::printf("  [Issue93 DarkConductor AmbientSweep] dim_dRGB=(%.1f,%.1f,%.1f) bright_dRGB=(%.1f,%.1f,%.1f)\n",
                        dim_dr, cu_dim_on.g - cu_dim_off.g, dim_db,
                        bri_dr, cu_bri_on.g - cu_bri_off.g, bri_db);
        }

        // 2b. Bright grazing-angle dielectric control (albedo=0.02, metal=0, rough=0.12 at ~80° grazing angle!)
        // Must receive a real bright white Fresnel grazing reflection with RT ON (catching accidental reflection loss!)
        {
            const FVector eye(-400.0, 0.0, 0.0);
            const FVector tgt(0.0, 0.0, 0.0);
            // Rotate panel by 79 deg around Z so N·V ≈ cos(79°) ≈ 0.19 (grazing incidence!)
            const FTransform xf_graz(FRotator(0.0, 79.0, 0.0), FVector(0.0, 0.0, 0.0), FVector(1.0, 3.5, 1.5));
            const FTransform xf_bright(FRotator(0.0, -90.0, 0.0), FVector(0.0, 420.0, 0.0), FVector(1.0, 1.0, 1.0));
            const FTransform xf_bright2(FRotator(0.0, 90.0, 0.0), FVector(0.0, -420.0, 0.0), FVector(1.0, 1.0, 1.0));

            const std::vector<RenderDrawItem> draws = {
                MakePanelDraw93(id_quad, xf_graz, 0.02f, 0.02f, 0.02f, 0.0f, 0.12f, false)
            };
            const std::vector<RtInstanceDesc> rt_insts = {
                MakeRtInst93(id_quad, xf_graz, 0.02f, 0.02f, 0.02f, 0.12f),
                MakeRtInst93(id_wall, xf_bright,  1.0f, 1.0f, 1.0f, 0.8f, 3.5f, 3.5f, 3.5f),
                MakeRtInst93(id_wall, xf_bright2, 1.0f, 1.0f, 1.0f, 0.8f, 3.5f, 3.5f, 3.5f)
            };
            CHECK(dev->BuildRayTracingTLAS(rt_insts));
            dev->SetVisibilityBufferEnabled(false);

            const GpuFrameConstants fc_off = MakeFrame93(W, H, eye, tgt, 48.0f, 0u, 0.10f, 0.0f);
            const GpuFrameConstants fc_on  = MakeFrame93(W, H, eye, tgt, 48.0f, 64u | 512u, 0.10f, 0.0f);
            CHECK(dev->RenderFrameAAA(fc_off, {}, draws, {}, {}, nullptr));
            dev->WaitForGpuPassTimings();
            std::vector<uint8_t> img_off, img_on;
            int rw = 0, rh = 0;
            CHECK(dev->ReadbackColorRGBA8(img_off, rw, rh));
            CHECK(dev->RenderFrameAAA(fc_on, {}, draws, {}, {}, nullptr));
            dev->WaitForGpuPassTimings();
            CHECK(dev->ReadbackColorRGBA8(img_on, rw, rh));

            const PatchRgb93 g_off = SampleRgba8Patch93(img_off, rw, rh, W / 2, H / 2, 14, 18);
            const PatchRgb93 g_on  = SampleRgba8Patch93(img_on,  rw, rh, W / 2, H / 2, 14, 18);
            CHECK(g_on.r > g_off.r + 18.0);
            CHECK(g_on.g > g_off.g + 18.0);
            CHECK(g_on.b > g_off.b + 18.0);
            std::printf("  [Issue93 GrazingDielectric] off=(%.1f,%.1f,%.1f) on=(%.1f,%.1f,%.1f)\n",
                        g_off.r, g_off.g, g_off.b, g_on.r, g_on.g, g_on.b);
        }

        // 3. Route parity: Conventional Raster, Skinned Mesh, and Visibility Buffer
        {
            const FVector eye(-460.0, 0.0, 0.0);
            const FVector tgt(0.0, 0.0, 0.0);
            const FTransform xf_blk(FVector(0.0, -90.0, 0.0));
            const FTransform xf_org(FVector(0.0,  90.0, 0.0));
            const std::vector<RtInstanceDesc> rt_insts = {
                MakeRtInst93(id_quad, xf_blk, 0.0f,  0.0f,   0.0f,   0.80f),
                MakeRtInst93(id_quad, xf_org, 0.78f, 0.042f, 0.014f, 0.64f)
            };
            CHECK(dev->BuildRayTracingTLAS(rt_insts));
            const GpuFrameConstants fc_rt = MakeFrame93(W, H, eye, tgt, 48.0f, 64u | 512u, 1.4f, 3.0f);

            auto checkRoute = [&](const char* label, bool use_vb, bool use_skin) {
                dev->SetVisibilityBufferEnabled(use_vb);
                std::vector<GpuSkinDispatchItem> skins;
                std::vector<RenderDrawItem> draws;
                if (use_skin) {
                    GpuSkinDispatchItem s0{};
                    s0.asset_id = id_skin_asset;
                    s0.instance_mesh_id = id_skin_inst_blk;
                    s0.vertex_count = static_cast<uint32_t>(skv.size());
                    s0.bone_matrices = &identity_bone;
                    s0.bone_count = 1u;
                    GpuSkinDispatchItem s1 = s0;
                    s1.instance_mesh_id = id_skin_inst_org;
                    skins = {s0, s1};
                    draws = {
                        MakePanelDraw93(id_skin_inst_blk, xf_blk, 0.0f,  0.0f,   0.0f,   1.0f, 0.80f, false),
                        MakePanelDraw93(id_skin_inst_org, xf_org, 0.78f, 0.042f, 0.014f, 0.0f, 0.64f, false)
                    };
                } else {
                    draws = {
                        MakePanelDraw93(id_quad, xf_blk, 0.0f,  0.0f,   0.0f,   1.0f, 0.80f, use_vb),
                        MakePanelDraw93(id_quad, xf_org, 0.78f, 0.042f, 0.014f, 0.0f, 0.64f, use_vb)
                    };
                }
                CHECK(dev->RenderFrameAAA(fc_rt, skins, draws, {}, {}, nullptr));
                dev->WaitForGpuPassTimings();
                if (use_vb) {
                    CHECK(dev->LastVisBufStats().visbuf_pixels_shaded > 1000u);
                }
                std::vector<uint8_t> rgba;
                int rw = 0, rh = 0;
                CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
                const PatchRgb93 blk = SampleRgba8Patch93(rgba, rw, rh, 98,  90, 18, 20);
                const PatchRgb93 org = SampleRgba8Patch93(rgba, rw, rh, 222, 90, 18, 20);
                CHECK(blk.r <= 5.0 && blk.g <= 5.0 && blk.b <= 5.0);
                CHECK(org.r > 180.0 && (org.r - org.b) > 125.0);
                std::printf("  [Issue93 Route %s] blk=(%.1f,%.1f,%.1f) org=(%.1f,%.1f,%.1f)\n",
                            label, blk.r, blk.g, blk.b, org.r, org.g, org.b);
            };

            checkRoute("Raster",  false, false);
            checkRoute("Skinned", false, true);
            checkRoute("VisBuf",  true,  false);
        }

        dev->Shutdown();
    }

    // ------------------------------------------------------------------------
    // Part 4: 1920x1080 GPU cost & compact RG8Unorm (3.96 MiB) memory measurement
    // ------------------------------------------------------------------------
    {
        auto dev = CreateMetalRHIDevice();
        CHECK(dev != nullptr);
        CHECK(dev->Initialize(1920, 1080, true, nullptr));

        const Uuid7 id_q = Uuid7::New();
        std::vector<GpuVertex> qv;
        std::vector<uint32_t> qi;
        BuildPanelQuad93(qv, qi, nullptr, 80.0f, 80.0f);
        CHECK(dev->UploadStaticMesh(id_q, qv.data(), static_cast<uint32_t>(qv.size()), qi.data(), static_cast<uint32_t>(qi.size()), 1u));
        CHECK(dev->BuildRayTracingBLAS(id_q));

        const FVector eye(-800.0, 1200.0, 300.0);
        const FVector tgt(0.0, 1200.0, 300.0);
        const FTransform x0(FVector(0.0, 1020.0, 300.0));
        const FTransform x1(FVector(0.0, 1200.0, 300.0));
        const FTransform x2(FVector(0.0, 1380.0, 300.0));
        const std::vector<RenderDrawItem> draws = {
            MakePanelDraw93(id_q, x0, 0.0f,  0.0f,   0.0f,   1.0f, 0.80f),
            MakePanelDraw93(id_q, x1, 0.78f, 0.042f, 0.014f, 0.0f, 0.64f),
            MakePanelDraw93(id_q, x2, 0.21f, 0.21f,  0.21f,  0.0f, 0.64f)
        };
        const std::vector<RtInstanceDesc> insts = {
            MakeRtInst93(id_q, x0, 0.0f,  0.0f,   0.0f,   0.80f),
            MakeRtInst93(id_q, x1, 0.78f, 0.042f, 0.014f, 0.64f),
            MakeRtInst93(id_q, x2, 0.21f, 0.21f,  0.21f,  0.64f)
        };
        CHECK(dev->BuildRayTracingTLAS(insts));
        dev->SetRayTracingResolutionDivisor(2u);
        dev->SetRayTracingDispatchLimits({1u, 1u});

        auto benchMs = [&](uint32_t flags) -> double {
            const GpuFrameConstants fc = MakeFrame93(1920, 1080, eye, tgt, 48.0f, flags);
            for (int w = 0; w < 3; ++w) CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
            dev->WaitForGpuPassTimings();
            const uint64_t s0 = dev->SubmittedFrameSequence() + 1u;
            for (int f = 0; f < 6; ++f) CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
            const uint64_t s1 = dev->SubmittedFrameSequence();
            std::vector<double> gts;
            CHECK(dev->CollectCompletedGpuFrameTimes(s0, s1, gts) && !gts.empty());
            double sum = 0.0;
            for (double t : gts) sum += t;
            return sum / static_cast<double>(gts.size());
        };

        const double ms_off = benchMs(0u);
        const double ms_on  = benchMs(64u | 512u | 1024u);
        const double gpu_mb = static_cast<double>(dev->AllocatedGpuBytes()) / (1024.0 * 1024.0);
        CHECK(ms_off > 0.0 && ms_on > 0.0);
        std::printf("  [Issue93 1920x1080 Bench] rt_off=%.2fms rt_med_denoise=%.2fms total_gpu_mb=%.2fMB (rt_recv_RG8=3.96MB)\n",
                    ms_off, ms_on, gpu_mb);

        dev->Shutdown();
    }
}
#endif
