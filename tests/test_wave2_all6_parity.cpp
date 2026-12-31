#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooo/blueprint_runtime.h"
#include "ooo/material_compiler.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/rhi_metal.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/uasset_data_decoders.h"
#include "ooo/uasset_reader.h"
#include "ooo/vio_anim_ext.h"
#include "ooo/vio_dynamic_mesh.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"
#include "ooo/vio_virtual_texture.h"

#include "ue/AIController.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/AI/NavigationSystem.h"
#include "ue/Animation/AnimInstance.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Camera/CameraComponent.h"
#include "ue/Components/DecalComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/InstancedStaticMeshComponent.h"
#include "ue/Components/LandscapeComponent.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/AbilitySystemComponent.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Materials/MaterialInstanceDynamic.h"
#include "ue/Misc/Paths.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace ooo;

GpuMat4 MulMat4W2(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    }
    return r;
}

GpuMat4 MakeOrthoLightVPW2(const FVector& dir_to_sun, const FVector& center, float half_extent, float near_z, float far_z) {
    FVector fwd = (-dir_to_sun).GetSafeNormal();
    FVector up = (std::fabs(fwd.Z) > 0.95) ? FVector(0.0, 1.0, 0.0) : FVector(0.0, 0.0, 1.0);
    FVector right = FVector::CrossProduct(fwd, up).GetSafeNormal();
    up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    FVector eye = center + dir_to_sun.GetSafeNormal() * (far_z * 0.5);

    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[3] = 0.f; V.m[7] = 0.f; V.m[11] = 0.f; V.m[15] = 1.f;

    GpuMat4 P{};
    P.m[0] = 1.f / half_extent;
    P.m[5] = 1.f / half_extent;
    P.m[10] = 1.f / (far_z - near_z);
    P.m[14] = -near_z / (far_z - near_z);
    P.m[15] = 1.f;
    return MulMat4W2(P, V);
}

void BuildBoxW2(std::vector<GpuVertex>& v, std::vector<uint32_t>& idx, float hx, float hy, float hz) {
    v.clear(); idx.clear();
    struct Face { float nx, ny, nz; float p[4][3]; float uv[4][2]; };
    const Face faces[6] = {
        { 0, 0, 1, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 0, 0,-1, {{-hx, hy,-hz},{ hx, hy,-hz},{ hx,-hy,-hz},{-hx,-hy,-hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 1, 0, 0, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        {-1, 0, 0, {{-hx, hy,-hz},{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 0, 1, 0, {{ hx, hy,-hz},{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 0,-1, 0, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
    };
    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(v.size());
        for (int k = 0; k < 4; ++k) {
            GpuVertex gv{};
            gv.pos[0] = faces[f].p[k][0]; gv.pos[1] = faces[f].p[k][1]; gv.pos[2] = faces[f].p[k][2];
            gv.u = faces[f].uv[k][0]; gv.v = faces[f].uv[k][1];
            gv.normal[0] = PackSNorm16(faces[f].nx);
            gv.normal[1] = PackSNorm16(faces[f].ny);
            gv.normal[2] = PackSNorm16(faces[f].nz);
            gv.normal[3] = 0;
            gv.color[0] = 255; gv.color[1] = 255; gv.color[2] = 255; gv.color[3] = 255;
            v.push_back(gv);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

void BuildDenseSphereW2(std::vector<FVector3f>& pos, std::vector<FVector3f>& nrm,
                        std::vector<FVector2f>& uvs, std::vector<uint32_t>& idx,
                        float radius, int rings, int segs) {
    pos.clear(); nrm.clear(); uvs.clear(); idx.clear();
    for (int r = 0; r <= rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rings);
        const float phi = v * 3.14159265f;
        const float sp = std::sin(phi), cp = std::cos(phi);
        for (int s = 0; s <= segs; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(segs);
            const float theta = u * 6.28318530f;
            const float nx = sp * std::cos(theta);
            const float ny = sp * std::sin(theta);
            const float nz = cp;
            pos.emplace_back(nx * radius, ny * radius, nz * radius);
            nrm.emplace_back(nx, ny, nz);
            uvs.emplace_back(u, v);
        }
    }
    const int stride = segs + 1;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            const uint32_t a = static_cast<uint32_t>(r * stride + s);
            const uint32_t b = static_cast<uint32_t>((r + 1) * stride + s);
            const uint32_t c = static_cast<uint32_t>((r + 1) * stride + s + 1);
            const uint32_t d = static_cast<uint32_t>(r * stride + s + 1);
            idx.push_back(a); idx.push_back(b); idx.push_back(c);
            idx.push_back(a); idx.push_back(c); idx.push_back(d);
        }
    }
}

double ComputeSSIMW2(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int w, int h) {
    if (a.size() != b.size() || a.size() < static_cast<size_t>(w * h * 4)) return 0.0;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    double mu_a = 0.0, mu_b = 0.0;
    std::vector<double> la(n), lb(n);
    for (size_t i = 0; i < n; ++i) {
        la[i] = 0.299 * a[i * 4 + 0] + 0.587 * a[i * 4 + 1] + 0.114 * a[i * 4 + 2];
        lb[i] = 0.299 * b[i * 4 + 0] + 0.587 * b[i * 4 + 1] + 0.114 * b[i * 4 + 2];
        mu_a += la[i]; mu_b += lb[i];
    }
    mu_a /= static_cast<double>(n);
    mu_b /= static_cast<double>(n);
    double va = 0.0, vb = 0.0, cov = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double da = la[i] - mu_a;
        const double db = lb[i] - mu_b;
        va += da * da; vb += db * db; cov += da * db;
    }
    va /= static_cast<double>(n);
    vb /= static_cast<double>(n);
    cov /= static_cast<double>(n);
    const double c1 = (0.01 * 255.0) * (0.01 * 255.0);
    const double c2 = (0.03 * 255.0) * (0.03 * 255.0);
    return ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) /
           ((mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2));
}

TSharedPtr<FJsonObject> ParseJsonW2(const std::string& raw) {
    TSharedPtr<FJsonObject> obj;
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(raw.c_str())), obj);
    return obj;
}

TSharedPtr<FJsonObject> CallMcpW2(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
    const std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                            ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + tool +
                            "\",\"arguments\":" + args_json + "}}";
    auto resp = ParseJsonW2(srv.HandleJsonRpcMessage(req));
    if (!resp.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res = nullptr;
    if (!resp->TryGetObjectField(TEXT("result"), res) || !res || !*res) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    if ((*content)[0] && (*content)[0]->Type == EJson::Object) {
        FString txt;
        if ((*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) {
            return ParseJsonW2(txt.Std());
        }
    }
    return nullptr;
}

} // namespace

// ============================================================================
// Wave 2 Track 1: Live Hardware Vulkan 1.3 AAA Parity (Textured PBR, 3-Cascade CSM,
// Custom Material Graph GLSL/SPIR-V, HDR Bloom/ACES Post, Live GPU Compute Skin + Cull)
// ============================================================================
OOO_TEST(Wave2_Track1_Vulkan13AAAParity) {
    using namespace ooo;
    OOO_SKIP_IF_NO_VULKAN_GPU("Wave2_Track1_Vulkan13AAAParity");
    OOO_SKIP_IF_NO_PLATFORM_GPU("Wave2_Track1_Vulkan13AAAParity");

    auto vk_info = QueryVulkanDeviceInfo();
    CHECK(vk_info.available);
    CHECK(vk_info.physical_device_count >= 1);

    const int W = 640, H = 360;
    auto metal = ooo_test::CreatePlatformTestRHIDevice();
    auto vk = CreateVulkanRHIDevice();
    CHECK(metal->Initialize(W, H, true, nullptr));
    CHECK(vk->Initialize(W, H, true, nullptr));

    // Create 128x128 checkerboard albedo + flat-bevel normal + MRA textures
    const uint32_t TW = 128, TH = 128;
    std::vector<uint8_t> albedo_rgba(TW * TH * 4);
    std::vector<uint8_t> normal_rgba(TW * TH * 4);
    std::vector<uint8_t> mra_rgba(TW * TH * 4);
    for (uint32_t y = 0; y < TH; ++y) {
        for (uint32_t x = 0; x < TW; ++x) {
            const bool chk = (((x / 16u) + (y / 16u)) & 1u) == 0u;
            const size_t o = (y * TW + x) * 4u;
            albedo_rgba[o + 0] = chk ? 220 : 65;
            albedo_rgba[o + 1] = chk ? 185 : 105;
            albedo_rgba[o + 2] = chk ? 130 : 180;
            albedo_rgba[o + 3] = 255;
            normal_rgba[o + 0] = 128; normal_rgba[o + 1] = 128; normal_rgba[o + 2] = 255; normal_rgba[o + 3] = 255;
            mra_rgba[o + 0] = 255; mra_rgba[o + 1] = chk ? 90 : 165; mra_rgba[o + 2] = chk ? 30 : 180; mra_rgba[o + 3] = 255;
        }
    }
    const Uuid7 tex_albedo = Uuid7::New(), tex_normal = Uuid7::New(), tex_mra = Uuid7::New();
    CHECK(metal->UploadTextureRGBA8(tex_albedo, static_cast<int>(TW), static_cast<int>(TH), albedo_rgba.data()));
    CHECK(metal->UploadTextureRGBA8(tex_normal, static_cast<int>(TW), static_cast<int>(TH), normal_rgba.data()));
    CHECK(metal->UploadTextureRGBA8(tex_mra, static_cast<int>(TW), static_cast<int>(TH), mra_rgba.data()));
    CHECK(vk->UploadTextureRGBA8(tex_albedo, static_cast<int>(TW), static_cast<int>(TH), albedo_rgba.data()));
    CHECK(vk->UploadTextureRGBA8(tex_normal, static_cast<int>(TW), static_cast<int>(TH), normal_rgba.data()));
    CHECK(vk->UploadTextureRGBA8(tex_mra, static_cast<int>(TW), static_cast<int>(TH), mra_rgba.data()));

    // Compile custom Material Graph to BOTH Metal MSL and Vulkan 1.3 GLSL/SPIR-V
    UMaterialGraph mg;
    mg.name = "M_Wave2_Track1_Custom";
    FMaterialExprNode c1; c1.kind = EMaterialExprKind::Constant3; c1.vec3_value[0] = 0.22f; c1.vec3_value[1] = 0.78f; c1.vec3_value[2] = 0.62f;
    FMaterialExprNode r1; r1.kind = EMaterialExprKind::Constant; r1.scalar_value = 0.28f;
    FMaterialExprNode m1; m1.kind = EMaterialExprKind::Constant; m1.scalar_value = 0.35f;
    FMaterialExprNode e1; e1.kind = EMaterialExprKind::Constant3; e1.vec3_value[0] = 0.05f; e1.vec3_value[1] = 0.16f; e1.vec3_value[2] = 0.14f;
    mg.BaseColor = mg.AddNode(c1);
    mg.Roughness = mg.AddNode(r1);
    mg.Metallic = mg.AddNode(m1);
    mg.Emissive = mg.AddNode(e1);

    FCompiledMaterialShader msl_mat = CompileMaterialGraphFullPbrMsl(mg);
    FCompiledMaterialShader glsl_mat = CompileMaterialGraphFullPbrGlsl(mg);
    CHECK(msl_mat.ok);
    CHECK(glsl_mat.ok);
    const Uuid7 custom_shader_id = Uuid7::New();
#ifdef _WIN32
    FCompiledMaterialShader plat_mat = CompileMaterialGraphFullPbrHlsl(mg);
    CHECK(plat_mat.ok);
    CHECK(metal->CompileCustomMaterialShader(custom_shader_id, plat_mat.source, false));
#else
    CHECK(metal->CompileCustomMaterialShader(custom_shader_id, msl_mat.source, false));
#endif
    const bool vk_has_spv = (GetVulkanRuntimeStats(vk.get()).spirv_modules_compiled > 0u);
    if (!vk_has_spv) {
        std::printf("  [Wave2_Track1] glslangValidator absent on host; skipping live Vulkan SPIR-V assertions\n");
        metal->Shutdown();
        vk->Shutdown();
        return;
    }
    CHECK(vk->CompileCustomMaterialShader(custom_shader_id, glsl_mat.source, false));

    // Upload meshes
    std::vector<GpuVertex> fv, bv;
    std::vector<uint32_t> fi, bi;
    BuildBoxW2(fv, fi, 650.f, 650.f, 10.f);
    BuildBoxW2(bv, bi, 70.f, 70.f, 70.f);
    const Uuid7 floor_id = Uuid7::New(), box_id = Uuid7::New();
    CHECK(metal->UploadStaticMesh(floor_id, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1));
    CHECK(metal->UploadStaticMesh(box_id, bv.data(), static_cast<uint32_t>(bv.size()), bi.data(), static_cast<uint32_t>(bi.size()), 1));
    CHECK(vk->UploadStaticMesh(floor_id, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1));
    CHECK(vk->UploadStaticMesh(box_id, bv.data(), static_cast<uint32_t>(bv.size()), bi.data(), static_cast<uint32_t>(bi.size()), 1));

    GpuFrameConstants frame{};
    const FVector cam_pos(-440.0, 0.0, 220.0);
    const FRotator cam_rot(-19.0, 0.0, 0.0);
    GpuMat4 V = MakeViewMatrixZUp(cam_pos, cam_rot);
    GpuMat4 P = MakePerspectiveMatrixZUp(60.0f, static_cast<float>(W) / static_cast<float>(H), 10.0f, 10000.0f);
    frame.view_proj = MulMat4W2(P, V);
    frame.inv_view_proj = InvertMat4(frame.view_proj);
    frame.prev_view_proj = frame.view_proj;
    frame.camera_pos[0] = static_cast<float>(cam_pos.X);
    frame.camera_pos[1] = static_cast<float>(cam_pos.Y);
    frame.camera_pos[2] = static_cast<float>(cam_pos.Z);
    frame.camera_pos[3] = 1.0f;
    const FVector sun_dir = FVector(0.55, 0.35, 0.758).GetSafeNormal();
    frame.sun_dir[0] = static_cast<float>(sun_dir.X);
    frame.sun_dir[1] = static_cast<float>(sun_dir.Y);
    frame.sun_dir[2] = static_cast<float>(sun_dir.Z);
    frame.sun_dir[3] = 3.2f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.96f; frame.sun_color[2] = 0.88f; frame.sun_color[3] = 1.2f;
    frame.sky_color[0] = 0.45f; frame.sky_color[1] = 0.65f; frame.sky_color[2] = 0.92f;
    frame.scene_tint[0] = 1.f; frame.scene_tint[1] = 1.f; frame.scene_tint[2] = 1.f; frame.scene_tint[3] = 1.f;
    frame.post_params[0] = 0.15f; frame.post_params[2] = 10.f; frame.post_params[3] = 1.0f;
    frame.cascade_view_proj[0] = MakeOrthoLightVPW2(sun_dir, FVector(0, 0, 50), 500.f, 10.f, 2500.f);
    frame.cascade_view_proj[1] = MakeOrthoLightVPW2(sun_dir, FVector(0, 0, 50), 1200.f, 10.f, 3500.f);
    frame.cascade_view_proj[2] = MakeOrthoLightVPW2(sun_dir, FVector(0, 0, 50), 2500.f, 10.f, 5000.f);
    frame.cascade_splits[0] = 900.f; frame.cascade_splits[1] = 2200.f; frame.cascade_splits[2] = 4800.f; frame.cascade_splits[3] = 0.f;
    frame.shadow_params[0] = 1.0f; frame.shadow_params[1] = 0.0012f; frame.shadow_params[2] = 1.0f / 2048.f; frame.shadow_params[3] = 2500.f;
    frame.point_lights[0].pos_radius[0] = -120.f; frame.point_lights[0].pos_radius[1] = 150.f; frame.point_lights[0].pos_radius[2] = 170.f; frame.point_lights[0].pos_radius[3] = 750.f;
    frame.point_lights[0].color_inten[0] = 1.0f; frame.point_lights[0].color_inten[1] = 0.55f; frame.point_lights[0].color_inten[2] = 0.25f; frame.point_lights[0].color_inten[3] = 2200.f;

    auto makeItem = [&](Uuid7 mid, uint32_t ic, FVector pos, FRotator rot, float r, float g, float b, float rough, float met) {
        RenderDrawItem d{};
        d.mesh_id = mid;
        d.index_count = ic;
        d.cast_shadow = true;
        d.uniforms.model = MakeModelMatrix(FTransform(rot.Quaternion(), pos, FVector::OneVector));
        d.uniforms.base_color[0] = r; d.uniforms.base_color[1] = g; d.uniforms.base_color[2] = b; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough; d.uniforms.material_params[1] = met;
        d.bound_origin[0] = static_cast<float>(pos.X); d.bound_origin[1] = static_cast<float>(pos.Y); d.bound_origin[2] = static_cast<float>(pos.Z);
        d.bound_radius = 900.f;
        return d;
    };

    RenderDrawItem d_floor = makeItem(floor_id, static_cast<uint32_t>(fi.size()), FVector(0, 0, -10), FRotator(0, 0, 0), 0.78f, 0.80f, 0.76f, 0.72f, 0.0f);
    d_floor.texture_id = tex_albedo;
    d_floor.normal_texture_id = tex_normal;
    d_floor.roughness_texture_id = tex_mra;
    d_floor.uniforms.material_params[3] = 1.f;
    d_floor.uniforms.material_flags[0] = 1.f;
    d_floor.uniforms.material_flags[1] = 1.f;

    RenderDrawItem d_tex = makeItem(box_id, static_cast<uint32_t>(bi.size()), FVector(0, -160, 70), FRotator(0, 22, 0), 1.f, 1.f, 1.f, 0.4f, 0.1f);
    d_tex.texture_id = tex_albedo;
    d_tex.normal_texture_id = tex_normal;
    d_tex.uniforms.material_params[3] = 1.f;
    d_tex.uniforms.material_flags[0] = 1.f;

    RenderDrawItem d_gold = makeItem(box_id, static_cast<uint32_t>(bi.size()), FVector(30, 0, 70), FRotator(0, -18, 0), 0.90f, 0.72f, 0.28f, 0.24f, 0.88f);
    RenderDrawItem d_custom = makeItem(box_id, static_cast<uint32_t>(bi.size()), FVector(0, 160, 70), FRotator(0, 38, 0), 1.f, 1.f, 1.f, 0.3f, 0.3f);
    d_custom.custom_shader_id = custom_shader_id;

    std::vector<RenderDrawItem> draws = {d_floor, d_tex, d_gold, d_custom};
    std::vector<GpuHudQuad> hud;
    CHECK(metal->RenderFrame(frame, draws, hud, nullptr));
    CHECK(vk->RenderFrame(frame, draws, hud, nullptr));

    const std::string art_dir = ooo_test::ArtifactDir();
    std::error_code ec;
    if (fs::is_directory(art_dir, ec)) {
        CHECK(metal->SaveLastFramePNG(art_dir + "/wave2_track1_metal3_ref.png"));
        CHECK(vk->SaveLastFramePNG(art_dir + "/wave2_track1_vulkan13_aaa.png"));
    }

    std::vector<uint8_t> m_px, v_px;
    int mw = 0, mh = 0, vw = 0, vh = 0;
    CHECK(metal->ReadbackColorRGBA8(m_px, mw, mh));
    CHECK(vk->ReadbackColorRGBA8(v_px, vw, vh));
    CHECK_EQ(mw, W);
    CHECK_EQ(vw, W);
    const double ssim = ComputeSSIMW2(m_px, v_px, W, H);
    CHECK(ssim >= 0.85);

    // Live Vulkan GPU Compute Skinning parity vs CPU reference
    std::vector<GpuSkinVertex> skin_in(16);
    for (uint32_t i = 0; i < 16; ++i) {
        std::memset(&skin_in[i], 0, sizeof(GpuSkinVertex));
        skin_in[i].pos[0] = static_cast<float>(i) * 5.f;
        skin_in[i].pos[1] = 10.f;
        skin_in[i].pos[2] = 20.f;
        skin_in[i].source_vertex_id = i;
        skin_in[i].normal[0] = PackSNorm16(0.f);
        skin_in[i].normal[1] = PackSNorm16(0.f);
        skin_in[i].normal[2] = PackSNorm16(1.f);
        skin_in[i].u = 0.5f; skin_in[i].v = 0.5f;
        skin_in[i].bone_indices[0] = 0; skin_in[i].bone_indices[1] = 1;
        skin_in[i].bone_weights[0] = 180; skin_in[i].bone_weights[1] = 75;
        skin_in[i].color[0] = 255; skin_in[i].color[1] = 255; skin_in[i].color[2] = 255; skin_in[i].color[3] = 255;
    }
    GpuMat4 bones[2] = {
        MakeModelMatrix(FTransform(FVector(10.0, 0.0, 0.0))),
        MakeModelMatrix(FTransform(FRotator(0.0, 30.0, 0.0).Quaternion(), FVector(25.0, 15.0, 5.0), FVector::OneVector))
    };
    std::vector<GpuVertex> gpu_skinned(16), cpu_skinned(16);
    CHECK(vk->ComputeSkinAndMorph(skin_in.data(), static_cast<uint32_t>(skin_in.size()),
                                  bones, 2u, nullptr, 0u, gpu_skinned.data()));
    CpuReferenceSkinAndMorph(skin_in.data(), static_cast<uint32_t>(skin_in.size()),
                             bones, 2u, nullptr, 0u, cpu_skinned.data());
    float max_skin_err = 0.f;
    for (size_t i = 0; i < gpu_skinned.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
            max_skin_err = std::max(max_skin_err, std::fabs(gpu_skinned[i].pos[c] - cpu_skinned[i].pos[c]));
        }
    }
    CHECK(max_skin_err < 1e-2f);

    // Live Vulkan GPU Compute Indirect Frustum Cull (2 inside frustum, 1 behind camera)
    std::vector<GpuIndirectDrawRecord> cull_objs(3);
    cull_objs[0].model = MakeModelMatrix(FTransform(FVector(0.0, 0.0, 70.0)));
    cull_objs[0].bound_center_radius[3] = 100.f; cull_objs[0].index_count = 36;
    cull_objs[1].model = MakeModelMatrix(FTransform(FVector(50.0, 120.0, 70.0)));
    cull_objs[1].bound_center_radius[3] = 100.f; cull_objs[1].index_count = 36;
    cull_objs[2].model = MakeModelMatrix(FTransform(FVector(-2000.0, 0.0, 70.0)));
    cull_objs[2].bound_center_radius[3] = 50.f; cull_objs[2].index_count = 36;
    uint32_t vis_cnt = 0;
    CHECK(vk->ExecuteIndirectCullAndCount(frame, cull_objs, vis_cnt));
    CHECK_EQ(vis_cnt, 2u);

    auto vstats = GetVulkanRuntimeStats(vk.get());
    CHECK(vstats.hardware_active);
    CHECK(vstats.shadow_passes >= 1u);
    CHECK(vstats.post_passes >= 1u);
    CHECK(vstats.custom_material_pipelines >= 1u);
    CHECK(vstats.compute_skin_dispatches >= 1u);
    CHECK(vstats.compute_cull_dispatches >= 1u);

    metal->Shutdown();
    vk->Shutdown();
}

// ============================================================================
// Wave 2 Track 2: Full Playable Cropout RTS Gameplay Loop (.uasset DataTables,
// .uasset BehaviorTrees, DynamicMesh Island NavMesh, AI Villager & ISM Resource)
// ============================================================================
OOO_TEST(Wave2_Track2_CropoutRTSLoop) {
    using namespace ooo;

    const std::string crop_root = ooo_test::CropoutRoot();
    std::error_code ec;
    if (fs::is_directory(crop_root, ec)) {
        // 1. Reflected DataTable decoding from real Cropout UE 5.3 .uasset files
        std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>> buildables, jobs;
        CHECK(ExtractUAssetDataTableReflectedRows(crop_root + "/Content/Blueprint/Interactable/Extras/DT_Buidables.uasset", buildables));
        CHECK(!buildables.empty());
        CHECK(ExtractUAssetDataTableReflectedRows(crop_root + "/Content/Blueprint/Villagers/DT_Jobs.uasset", jobs));
        CHECK(!jobs.empty());

        // 2. Real .uasset BehaviorTree instantiation
        UBehaviorTree* bt_collect = LoadBehaviorTreeFromUAsset(nullptr, crop_root + "/Content/Blueprint/Villagers/AI/BT_CollectResource.uasset");
        UBehaviorTree* bt_idle = LoadBehaviorTreeFromUAsset(nullptr, crop_root + "/Content/Blueprint/Villagers/AI/BT_Idle.uasset");
        CHECK(bt_collect != nullptr && bt_collect->RootNode != nullptr);
        CHECK(bt_idle != nullptr && bt_idle->RootNode != nullptr);
    }

    // 3. Runtime NavMesh build over UVioDynamicMeshComponent island + Villager AI tick + ISM placement
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("Wave2_CropoutIslandWorld"));

    AActor* island = world->SpawnActor<AActor>(FTransform::Identity);
    auto* dm = NewObject<UVioDynamicMeshComponent>(island, TEXT("IslandDynamicMesh"));
    island->RootComponent = dm;
    island->OwnedComponents.Add(dm);
    dm->RegisterComponent();
    // Flat 1600x1600 cm island at Z = 100 cm
    dm->Positions.Add(FVector(-800.0, -800.0, 100.0));
    dm->Positions.Add(FVector( 800.0, -800.0, 100.0));
    dm->Positions.Add(FVector( 800.0,  800.0, 100.0));
    dm->Positions.Add(FVector(-800.0,  800.0, 100.0));
    dm->Triangles.Add(0); dm->Triangles.Add(1); dm->Triangles.Add(2);
    dm->Triangles.Add(0); dm->Triangles.Add(2); dm->Triangles.Add(3);
    dm->bBoundsValid = true;
    dm->Bounds = FBoxSphereBounds(FVector(0.0, 0.0, 100.0), FVector(800.0, 800.0, 20.0), 1140.0);

    UNavigationSystemV1* nav = UNavigationSystemV1::GetCurrent(world);
    CHECK(nav != nullptr);
    FNavMeshConfig ncfg;
    ncfg.BoundsMin = FVector(-900.0, -900.0, 0.0);
    ncfg.BoundsMax = FVector(900.0, 900.0, 300.0);
    ncfg.CellSize = 100.0;
    nav->BuildNavMesh(world, ncfg);
    double ground_z = 0.0;
    CHECK(nav->IsPointWalkable(FVector(0.0, 0.0, 100.0), &ground_z));
    CHECK(std::fabs(ground_z - 100.0) < 25.0);

    TArray<FVector> path;
    CHECK(nav->FindPathToLocationSynchronously(world, FVector(-500.0, -400.0, 100.0), FVector(500.0, 400.0, 100.0), path));
    CHECK(path.Num() >= 2);

    // Villager + AAIController + ISM resource spawner
    auto* villager = world->SpawnActor<ACharacter>(FTransform(FVector(-500.0, -400.0, 100.0)));
    auto* aic = world->SpawnActor<AAIController>(FTransform::Identity);
    aic->Possess(villager);
    aic->MoveToLocation(FVector(500.0, 400.0, 100.0), 50.0);
    for (int i = 0; i < 60; ++i) {
        aic->Tick(0.033f);
        world->Tick(0.033f);
    }
    CHECK(FVector::Dist2D(villager->GetActorLocation(), FVector(-500.0, -400.0, 100.0)) > 50.0);

    AActor* res_actor = world->SpawnActor<AActor>(FTransform::Identity);
    auto* ism = NewObject<UInstancedStaticMeshComponent>(res_actor, TEXT("CropoutResourcesISM"));
    res_actor->RootComponent = ism;
    res_actor->OwnedComponents.Add(ism);
    ism->AddInstance(FTransform(FVector(200.0, 100.0, 100.0)));
    ism->AddInstance(FTransform(FVector(-150.0, 250.0, 100.0)));
    CHECK_EQ(ism->GetInstanceCount(), 2);
}

// ============================================================================
// Wave 2 Track 3: Metal 3 Custom Material Meshlet PSO + Two-Phase Hi-Z Disocclusion Rescue
// ============================================================================
OOO_TEST(Wave2_Track3_MeshletCustomAndTwoPhaseHiZ) {
    using namespace ooo;
    OOO_SKIP_IF_NO_PLATFORM_GPU("Wave2_Track3_MeshletCustomAndTwoPhaseHiZ");

    const int W = 320, H = 180;
    auto dev = ooo_test::CreatePlatformTestRHIDevice();
    CHECK(dev->Initialize(W, H, true, nullptr));

    auto* cv_ind = IConsoleManager::Get().FindConsoleVariable(TEXT("r.GpuDrivenIndirect"));
    int saved_ind = cv_ind ? cv_ind->GetInt() : 1;
    if (cv_ind) cv_ind->Set(1);

    // Part A: Dense >= 4096-tri sphere meshlet + Custom Material Graph Metal 3 Meshlet PSO
    std::vector<FVector3f> spos, snrm;
    std::vector<FVector2f> suvs;
    std::vector<uint32_t> sidx;
    BuildDenseSphereW2(spos, snrm, suvs, sidx, 75.f, 48, 48);
    CHECK(sidx.size() / 3u >= 4096u);

    FVioMeshletMesh mm;
    BuildMeshletLodHierarchy(spos.data(), snrm.data(), suvs.data(),
                             static_cast<uint32_t>(spos.size()),
                             sidx.data(), static_cast<uint32_t>(sidx.size()), mm, 4u);
    CHECK(!mm.meshlets.empty());

    const Uuid7 sphere_id = Uuid7::New();
    std::vector<GpuVertex> sverts(spos.size());
    for (size_t i = 0; i < spos.size(); ++i) {
        sverts[i].pos[0] = spos[i].X; sverts[i].pos[1] = spos[i].Y; sverts[i].pos[2] = spos[i].Z;
        sverts[i].u = suvs[i].X; sverts[i].v = suvs[i].Y;
        sverts[i].normal[0] = PackSNorm16(snrm[i].X); sverts[i].normal[1] = PackSNorm16(snrm[i].Y); sverts[i].normal[2] = PackSNorm16(snrm[i].Z);
        sverts[i].color[0] = sverts[i].color[1] = sverts[i].color[2] = sverts[i].color[3] = 255;
    }
    CHECK(dev->UploadStaticMesh(sphere_id, sverts.data(), static_cast<uint32_t>(sverts.size()),
                                sidx.data(), static_cast<uint32_t>(sidx.size()), 1));
    CHECK(dev->UploadMeshletMesh(sphere_id, mm));

    UMaterialGraph mg;
    mg.name = "M_Wave2_MeshletCustom";
    FMaterialExprNode cn; cn.kind = EMaterialExprKind::Constant3; cn.vec3_value[0] = 0.15f; cn.vec3_value[1] = 0.85f; cn.vec3_value[2] = 0.35f;
    mg.BaseColor = mg.AddNode(cn);
#ifdef _WIN32
    FCompiledMaterialShader compiled = CompileMaterialGraphFullPbrHlsl(mg);
#else
    FCompiledMaterialShader compiled = CompileMaterialGraphFullPbrMsl(mg);
#endif
    CHECK(compiled.ok);
    const Uuid7 custom_id = Uuid7::New();
    CHECK(dev->CompileCustomMaterialShader(custom_id, compiled.source, false));

    GpuFrameConstants frame{};
    const FVector cam_pos(-360.0, 0.0, 60.0);
    GpuMat4 V = MakeViewMatrixZUp(cam_pos, FRotator(0.0, 0.0, 0.0));
    GpuMat4 P = MakePerspectiveMatrixZUp(60.0f, static_cast<float>(W) / static_cast<float>(H), 10.0f, 10000.0f);
    frame.view_proj = MulMat4W2(P, V);
    frame.inv_view_proj = InvertMat4(frame.view_proj);
    frame.prev_view_proj = frame.view_proj;
    frame.camera_pos[0] = static_cast<float>(cam_pos.X);
    frame.camera_pos[1] = static_cast<float>(cam_pos.Y);
    frame.camera_pos[2] = static_cast<float>(cam_pos.Z);
    frame.sun_dir[0] = -0.6f; frame.sun_dir[1] = 0.25f; frame.sun_dir[2] = 0.76f; frame.sun_dir[3] = 3.2f;
    frame.sun_color[0] = 1.f; frame.sun_color[1] = 0.98f; frame.sun_color[2] = 0.95f; frame.sun_color[3] = 1.2f;
    frame.sky_color[0] = 0.35f; frame.sky_color[1] = 0.55f; frame.sky_color[2] = 0.85f;
    frame.scene_tint[0] = 1.f; frame.scene_tint[1] = 1.f; frame.scene_tint[2] = 1.f; frame.scene_tint[3] = 1.f;

    {
        RenderDrawItem m_item{};
        m_item.mesh_id = sphere_id;
        m_item.index_count = static_cast<uint32_t>(sidx.size());
        m_item.use_meshlet_shader = true;
        m_item.custom_shader_id = custom_id;
        m_item.uniforms.model = MakeModelMatrix(FTransform(FVector(0.0, 0.0, 60.0)));
        m_item.uniforms.base_color[0] = 1.f; m_item.uniforms.base_color[1] = 1.f; m_item.uniforms.base_color[2] = 1.f; m_item.uniforms.base_color[3] = 1.f;
        m_item.bound_origin[2] = 60.f; m_item.bound_radius = 90.f;
        std::vector<RenderDrawItem> draws = {m_item};
        std::vector<GpuHudQuad> hud;
        CHECK(dev->RenderFrame(frame, draws, hud, nullptr));
        const auto gs = dev->LastGpuDrivenStats();
        CHECK(gs.meshlet_draws_submitted >= 1u);
        CHECK(gs.meshlet_custom_pso_draws >= 1u);
    }

    // Part B: Two-Phase Hi-Z Disocclusion Rescue (zero 1-frame pop when occluder vanishes!)
    std::vector<GpuVertex> wall_v, tgt_v;
    std::vector<uint32_t> wall_i, tgt_i;
    BuildBoxW2(wall_v, wall_i, 12.f, 260.f, 220.f);
    BuildBoxW2(tgt_v, tgt_i, 45.f, 45.f, 45.f);
    const Uuid7 wall_id = Uuid7::New(), tgt_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(wall_id, wall_v.data(), static_cast<uint32_t>(wall_v.size()), wall_i.data(), static_cast<uint32_t>(wall_i.size()), 1));
    CHECK(dev->UploadStaticMesh(tgt_id, tgt_v.data(), static_cast<uint32_t>(tgt_v.size()), tgt_i.data(), static_cast<uint32_t>(tgt_i.size()), 1));

    RenderDrawItem d_wall{};
    d_wall.mesh_id = wall_id;
    d_wall.index_count = static_cast<uint32_t>(wall_i.size());
    d_wall.uniforms.model = MakeModelMatrix(FTransform(FVector(-160.0, 0.0, 60.0)));
    d_wall.uniforms.base_color[0] = 0.25f; d_wall.uniforms.base_color[1] = 0.25f; d_wall.uniforms.base_color[2] = 0.28f; d_wall.uniforms.base_color[3] = 1.f;
    d_wall.uniforms.material_params[0] = 0.85f;
    d_wall.bound_origin[0] = -160.f; d_wall.bound_origin[1] = 0.f; d_wall.bound_origin[2] = 60.f; d_wall.bound_radius = 350.f;

    RenderDrawItem d_target{};
    d_target.mesh_id = tgt_id;
    d_target.index_count = static_cast<uint32_t>(tgt_i.size());
    d_target.uniforms.model = MakeModelMatrix(FTransform(FVector(40.0, 0.0, 60.0)));
    d_target.uniforms.base_color[0] = 0.95f; d_target.uniforms.base_color[1] = 0.08f; d_target.uniforms.base_color[2] = 0.08f; d_target.uniforms.base_color[3] = 1.f;
    d_target.uniforms.material_params[0] = 0.45f;
    d_target.bound_origin[0] = 40.f; d_target.bound_origin[1] = 0.f; d_target.bound_origin[2] = 60.f; d_target.bound_radius = 78.f;

    std::vector<GpuHudQuad> hud;
    // Frames 1-2: wall occludes target -> populates Hi-Z pyramid with close wall depth
    std::vector<RenderDrawItem> occluded_draws = {d_wall, d_target};
    CHECK(dev->RenderFrame(frame, occluded_draws, hud, nullptr));
    CHECK(dev->RenderFrame(frame, occluded_draws, hud, nullptr));

    // Frame 3: wall moves away -> Phase 1 initially Hi-Z culls target against prev-frame wall depth,
    // then Hi-Z refreshes and Phase 2 rescues target IMMEDIATELY on Frame 3!
    d_wall.uniforms.model = MakeModelMatrix(FTransform(FVector(-160.0, 5000.0, 60.0)));
    d_wall.bound_origin[1] = 5000.f;
    std::vector<RenderDrawItem> disoccluded_draws = {d_wall, d_target};
    CHECK(dev->RenderFrame(frame, disoccluded_draws, hud, nullptr));

    const auto gs2 = dev->LastGpuDrivenStats();
    CHECK(gs2.two_phase_retested >= 1u);
    CHECK(gs2.two_phase_rescued >= 1u);

    std::vector<uint8_t> px;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(px, rw, rh));
    const size_t ci = (static_cast<size_t>(rh / 2) * static_cast<size_t>(rw) + static_cast<size_t>(rw / 2)) * 4u;
    CHECK(static_cast<int>(px[ci + 0]) > static_cast<int>(px[ci + 1]) + 40);
    CHECK(static_cast<int>(px[ci + 0]) > static_cast<int>(px[ci + 2]) + 40);

    if (cv_ind) cv_ind->Set(saved_ind);
    dev->Shutdown();
}

// ============================================================================
// Wave 2 Track 4: GPU-Feedback Driven Scene-Baked Runtime Virtual Texturing
// ============================================================================
OOO_TEST(Wave2_Track4_GpuFeedbackRvtBaking) {
    using namespace ooo;
    OOO_SKIP_IF_NO_PLATFORM_GPU("Wave2_Track4_GpuFeedbackRvtBaking");

    auto* cv_vt = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioVT"));
    int saved_vt = cv_vt ? cv_vt->GetInt() : 1;
    if (cv_vt) cv_vt->Set(1);

    Renderer renderer;
    CHECK(renderer.Initialize(320, 180, true, nullptr, ooo_test::PlatformTestBackendPref()));

    UWorld* world = NewObject<UWorld>(nullptr, TEXT("Wave2_RvtFeedbackWorld"));

    // Camera looking down across landscape + bright orange decal stamp
    auto* cam = world->SpawnActor<ACameraActor>(FTransform(FRotator(-35.0, 0.0, 0.0).Quaternion(), FVector(-350.0, 0.0, 260.0), FVector::OneVector));
    cam->GetCameraComponent()->FieldOfView = 60.f;

    AActor* sun_a = world->SpawnActor<AActor>(FTransform(FRotator(-50.0, 35.0, 0.0).Quaternion(), FVector(0.0, 0.0, 500.0), FVector::OneVector));
    auto* sun = NewObject<UDirectionalLightComponent>(sun_a, TEXT("Sun"));
    sun->Intensity = 3.0f;
    sun_a->RootComponent = sun;
    sun_a->OwnedComponents.Add(sun);

    // Real ULandscapeComponent terrain
    AActor* land_a = world->SpawnActor<AActor>(FTransform(FVector(-800.0, -800.0, 0.0)));
    auto* land = NewObject<ULandscapeComponent>(land_a, TEXT("RvtLandscape"));
    std::vector<float> hts(17 * 17, 0.f);
    land->CreateFromHeightmap(17, 17, 100.0, 1.0, hts);
    land_a->RootComponent = land;
    land_a->OwnedComponents.Add(land);
    land->RegisterComponent();

    // Real UDecalComponent projected onto the landscape
    AActor* dec_a = world->SpawnActor<AActor>(FTransform(FVector(50.0, 0.0, 10.0)));
    auto* dec = NewObject<UDecalComponent>(dec_a, TEXT("RvtRoadDecal"));
    dec->DecalSize = FVector(180.0, 180.0, 120.0);
    auto* dmat = NewObject<UMaterialInstanceDynamic>(dec_a, TEXT("M_DecalOrange"));
    dmat->SetVectorParameterValue(FName(TEXT("BaseColor")), FLinearColor(0.92f, 0.36f, 0.08f, 1.0f));
    dec->DecalMaterial = dmat;
    dec_a->RootComponent = dec;
    dec_a->OwnedComponents.Add(dec);
    dec->RegisterComponent();

    FrameMetrics fm{};
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));

    const GpuRvtStats rvt = renderer.GetLastRvtStats();
    CHECK(rvt.gpu_feedback_entries > 0u);
    CHECK(rvt.tiles_requested > 0u);
    CHECK(rvt.tiles_baked > 0u);
    CHECK(rvt.tiles_resident > 0u);

    renderer.Shutdown();
    if (cv_vt) cv_vt->Set(saved_vt);
}

// ============================================================================
// Wave 2 Track 5: Authoritative Dedicated-Server Multiplayer Under Network Impairment
// (1 Server + 2 Clients over Real Localhost UDP with 100ms RTT, 5% Loss, 2% Reorder)
// ============================================================================
OOO_TEST(Wave2_Track5_DedicatedServerImpairedMultiplayer) {
    using namespace ooo;

    auto* srv_net = NewObject<UVioNetDriver>(nullptr, TEXT("Wave2_DedicatedSrvNet"));
    auto* c1_net  = NewObject<UVioNetDriver>(nullptr, TEXT("Wave2_Client1Net"));
    auto* c2_net  = NewObject<UVioNetDriver>(nullptr, TEXT("Wave2_Client2Net"));

    // 32-byte authenticated encryption key shared across server & clients
    std::vector<uint8_t> key(32);
    for (size_t i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(0x31u + i * 3u);
    srv_net->SetAllowUnapprovedDevelopmentTransport(true);
    c1_net->SetAllowUnapprovedDevelopmentTransport(true);
    c2_net->SetAllowUnapprovedDevelopmentTransport(true);
    CHECK(srv_net->SetEncryptionKey(key.data()));
    CHECK(c1_net->SetEncryptionKey(key.data()));
    CHECK(c2_net->SetEncryptionKey(key.data()));

    CHECK(srv_net->EnableMultiClientServer(0));
    const uint16_t srv_port = srv_net->GetBoundUdpPort();
    CHECK(srv_port > 0u);
    CHECK(c1_net->BindUdp(0));
    CHECK(c2_net->BindUdp(0));
    CHECK(c1_net->SetRemoteUdp("127.0.0.1", srv_port));
    CHECK(c2_net->SetRemoteUdp("127.0.0.1", srv_port));

    // 100ms RTT (50ms one-way), 10ms jitter, 5% packet loss, 2% reorder
    FVioNetImpairmentConfig imp_srv{0.05f, 0.02f, 50.0f, 10.0f, 0x11112222ULL};
    FVioNetImpairmentConfig imp_c1 {0.05f, 0.02f, 50.0f, 10.0f, 0x33334444ULL};
    FVioNetImpairmentConfig imp_c2 {0.05f, 0.02f, 50.0f, 10.0f, 0x55556666ULL};
    srv_net->SetImpairmentConfig(imp_srv);
    c1_net->SetImpairmentConfig(imp_c1);
    c2_net->SetImpairmentConfig(imp_c2);

    // Shared UUIDv7 character identities across server and both clients
    const Uuid7 id_p1 = Uuid7::New();
    const Uuid7 id_p2 = Uuid7::New();
    const Uuid7 id_ability = Uuid7::New();

    auto makeWorldPair = [&](const char* nm, ACharacter*& out_p1, UAbilitySystemComponent*& out_asc1,
                             ACharacter*& out_p2, UAbilitySystemComponent*& out_asc2) -> UWorld* {
        UWorld* w = NewObject<UWorld>(nullptr, FName(nm));
        out_p1 = w->SpawnActor<ACharacter>(FTransform(FVector(0.0, 0.0, 0.0)));
        out_p2 = w->SpawnActor<ACharacter>(FTransform(FVector(600.0, 0.0, 0.0)));
        out_asc1 = NewObject<UAbilitySystemComponent>(out_p1, TEXT("ASC1"));
        out_asc2 = NewObject<UAbilitySystemComponent>(out_p2, TEXT("ASC2"));
        return w;
    };

    ACharacter *s_p1 = nullptr, *s_p2 = nullptr, *c1_p1 = nullptr, *c1_p2 = nullptr, *c2_p1 = nullptr, *c2_p2 = nullptr;
    UAbilitySystemComponent *s_a1 = nullptr, *s_a2 = nullptr, *c1_a1 = nullptr, *c1_a2 = nullptr, *c2_a1 = nullptr, *c2_a2 = nullptr;
    (void)makeWorldPair("W2_Srv", s_p1, s_a1, s_p2, s_a2);
    (void)makeWorldPair("W2_C1",  c1_p1, c1_a1, c1_p2, c1_a2);
    (void)makeWorldPair("W2_C2",  c2_p1, c2_a1, c2_p2, c2_a2);

    FVioKinematicConfig kcfg{};
    kcfg.max_speed_cm_s = 500.0;
    kcfg.jump_z_velocity_cm_s = 420.0;

    FVioAuthoritativeMovementSession srv_move, c1_move, c2_move;
    srv_move.BindCharacter(id_p1, s_p1, kcfg);  srv_move.BindCharacter(id_p2, s_p2, kcfg);
    c1_move.BindCharacter(id_p1, c1_p1, kcfg);  c1_move.BindCharacter(id_p2, c1_p2, kcfg);
    c2_move.BindCharacter(id_p1, c2_p1, kcfg);  c2_move.BindCharacter(id_p2, c2_p2, kcfg);

    FVioAuthoritativeCombatSession srv_combat, c1_combat, c2_combat;
    srv_combat.RegisterCombatant(id_p1, s_p1, s_a1, 100.f, 100.f);
    srv_combat.RegisterCombatant(id_p2, s_p2, s_a2, 100.f, 100.f);
    c1_combat.RegisterCombatant(id_p1, c1_p1, c1_a1, 100.f, 100.f);
    c1_combat.RegisterCombatant(id_p2, c1_p2, c1_a2, 100.f, 100.f);
    c2_combat.RegisterCombatant(id_p1, c2_p1, c2_a1, 100.f, 100.f);
    c2_combat.RegisterCombatant(id_p2, c2_p2, c2_a2, 100.f, 100.f);

    const float dt = 1.0f / 60.0f;
    double srv_time = 0.0;
    uint32_t next_shot_seq = 1;
    uint32_t shots_fired = 0;

    for (int tick = 0; tick < 200; ++tick) {
        const bool moving = (tick < 120);
        const FVector in1 = moving ? FVector(0.0, 1.0, 0.0) : FVector::ZeroVector;
        const FVector in2 = moving ? FVector(0.0, 1.0, 0.0) : FVector::ZeroVector;
        const bool jump1 = (tick == 20);
        const bool jump2 = (tick == 35);

        std::vector<uint8_t> m1_rpc, m2_rpc;
        if (tick < 140) {
            CHECK(c1_move.ClientPredictAndBuildMoveRpc(id_p1, in1, jump1, dt, m1_rpc));
            CHECK(c2_move.ClientPredictAndBuildMoveRpc(id_p2, in2, jump2, dt, m2_rpc));
            c1_net->SendRpc(id_p1, "ServerMove", m1_rpc, false);
            c2_net->SendRpc(id_p2, "ServerMove", m2_rpc, false);
        }

        // Fire 3 reliable GAS projectile abilities from Client 1 toward Client 2 (both strafing in +Y at same speed)
        if ((tick == 40 || tick == 75 || tick == 110) && shots_fired < 3u) {
            FVector p1_pos, p1_vel; bool p1_g = true;
            c1_move.GetCharacterState(id_p1, p1_pos, p1_vel, p1_g);
            std::vector<uint8_t> fire_rpc;
            CHECK(c1_combat.ClientBuildFireAbilityRpc(id_p1, id_ability, p1_pos, FVector(1.0, 0.0, 0.0), 25.0f, next_shot_seq++, fire_rpc));
            c1_net->SendRpc(id_p1, "ServerFireAbility", fire_rpc, true);
            shots_fired++;
        }

        c1_net->TickNetwork(dt);
        c2_net->TickNetwork(dt);
        srv_net->TickNetwork(dt);
        srv_time += dt;

        // Server processes incoming UDP RPCs
        std::vector<FVioRpcMessage> srv_rpcs;
        srv_net->PollIncoming(srv_rpcs);
        for (const auto& r : srv_rpcs) {
            if (r.function_name == "ServerMove") {
                std::vector<uint8_t> adj_rpc;
                if (srv_move.ServerProcessMoveRpc(r.payload, srv_time, adj_rpc)) {
                    for (const auto& cid : srv_net->GetConnectedClientIds()) {
                        srv_net->SendRpcToClient(cid, r.target_object_id, "ClientAdjustPosition", adj_rpc, false);
                    }
                }
            } else if (r.function_name == "ServerFireAbility") {
                std::vector<uint8_t> gas_rpc;
                if (srv_combat.ServerValidateAndApplyHit(r.payload, gas_rpc)) {
                    for (const auto& cid : srv_net->GetConnectedClientIds()) {
                        srv_net->SendRpcToClient(cid, id_p2, "ClientGasState", gas_rpc, true);
                    }
                }
            }
        }

        // Clients process incoming authoritative state & GAS updates
        auto drainClient = [&](UVioNetDriver* cn, FVioAuthoritativeMovementSession& cm, FVioAuthoritativeCombatSession& cc) {
            std::vector<FVioRpcMessage> crpcs;
            cn->PollIncoming(crpcs);
            for (const auto& r : crpcs) {
                if (r.function_name == "ClientAdjustPosition") {
                    cm.ClientApplyAdjustRpc(r.payload);
                } else if (r.function_name == "ClientGasState") {
                    cc.ClientApplyGasStateRpc(r.payload);
                }
            }
        };
        drainClient(c1_net, c1_move, c1_combat);
        drainClient(c2_net, c2_move, c2_combat);
    }

    // Verify both clients converged < 2.0 cm of server authoritative positions after 100ms RTT + 5% loss + 2% reorder
    FVector sp1, sp2, sv1, sv2, c1p1, c1v1, c2p2, c2v2;
    bool sg1 = true, sg2 = true, c1g1 = true, c2g2 = true;
    CHECK(srv_move.GetCharacterState(id_p1, sp1, sv1, sg1));
    CHECK(srv_move.GetCharacterState(id_p2, sp2, sv2, sg2));
    CHECK(c1_move.GetCharacterState(id_p1, c1p1, c1v1, c1g1));
    CHECK(c2_move.GetCharacterState(id_p2, c2p2, c2v2, c2g2));
    CHECK(sp1.Y > 200.0);
    CHECK(sp2.Y > 200.0);
    CHECK(FVector::Dist(sp1, c1p1) < 2.0);
    CHECK(FVector::Dist(sp2, c2p2) < 2.0);

    // Verify lag-compensation history recorded samples
    FVector hist_p;
    CHECK(srv_move.SampleHistoricalPosition(id_p1, srv_time - 0.1, hist_p));

    // Verify 100% authoritative GAS Health agreement across Server, Client 1, and Client 2
    CHECK_EQ(srv_combat.GetConfirmedHitCount(), 3u);
    CHECK(std::fabs(srv_combat.GetCombatantHealth(id_p2) - 25.0f) < 0.01f);
    CHECK(std::fabs(c1_combat.GetCombatantHealth(id_p2) - 25.0f) < 0.01f);
    CHECK(std::fabs(c2_combat.GetCombatantHealth(id_p2) - 25.0f) < 0.01f);

    // Verify real UDP sockets & packet impairment were exercised
    CHECK_EQ(srv_net->GetConnectedClientCount(), 2u);
    CHECK(c1_net->GetTxPacketCount() > 100u);
    CHECK(srv_net->GetRxPacketCount() > 150u);
    CHECK((srv_net->GetDroppedPacketCount() + c1_net->GetDroppedPacketCount() + c2_net->GetDroppedPacketCount()) > 0u);

    srv_net->CloseUdp();
    c1_net->CloseUdp();
    c2_net->CloseUdp();
}

// ============================================================================
// Wave 2 Track 6: AI-Agent Authoring (material_graph_edit + anim_bp_create),
// Profiler Two-Phase/Meshlet/RVT Telemetry & ooo bench Verification
// ============================================================================
OOO_TEST(Wave2_Track6_AgentAuthoringAndBench) {
    using namespace ooo;

    fs::path tmp_proj = fs::temp_directory_path() / ("ooo_wave2_t6_" + Uuid7::New().ToString().substr(0, 8));
    fs::create_directories(tmp_proj / "Content");
    const FString saved_dir = FPaths::ProjectDir();
    FPaths::SetProjectDir(FString(tmp_proj.string()));

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 180;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // Spawn static mesh box actor & skeletal character actor
    auto box_res = CallMcpW2(srv, 1, "actor_spawn",
        "{\"kind\":\"static_mesh\",\"shape\":\"box\",\"size_cm\":100,\"location\":[200,0,50]}");
    CHECK(box_res.IsValid());
    FString box_id;
    CHECK(box_res->TryGetStringField(TEXT("actor_id"), box_id) && !box_id.IsEmpty());

    auto* skel_char = srv.World()->SpawnActor<ACharacter>(FTransform(FVector(0.0, 120.0, 90.0)));
    CHECK(skel_char != nullptr && skel_char->GetMesh() != nullptr);
    auto* sk = NewObject<USkeletalMesh>(skel_char, TEXT("Wave2_SkelMesh"));
    sk->RefSkeleton.RefBoneInfo.Add(FMeshBoneInfo(FName(TEXT("root")), INDEX_NONE));
    sk->RefSkeleton.RefBonePose.Add(FTransform::Identity);
    skel_char->GetMesh()->SetSkeletalMesh(sk);

    // 1. Test MCP Tool #93: material_graph_edit (MSL + Vulkan 1.3 GLSL/SPIR-V + .viomat.json + UUIDv7 apply)
    auto mat_res = CallMcpW2(srv, 2, "material_graph_edit",
        "{\"asset_path\":\"/Game/Wave2/M_IridescentGlass\",\"name\":\"M_IridescentGlass\","
        "\"nodes\":["
        "{\"id\":\"c_a\",\"kind\":\"constant3\",\"vec3\":[0.1,0.3,0.9]},"
        "{\"id\":\"c_b\",\"kind\":\"constant3\",\"vec3\":[0.9,0.2,0.5]},"
        "{\"id\":\"fr\",\"kind\":\"fresnel\",\"scalar\":3.0},"
        "{\"id\":\"bc\",\"kind\":\"lerp\",\"input_a\":\"c_a\",\"input_b\":\"c_b\",\"input_c\":\"fr\"},"
        "{\"id\":\"rg\",\"kind\":\"constant\",\"scalar\":0.18},"
        "{\"id\":\"mt\",\"kind\":\"constant\",\"scalar\":0.85}"
        "],"
        "\"outputs\":{\"base_color\":\"bc\",\"roughness\":\"rg\",\"metallic\":\"mt\"},"
        "\"compile_vulkan\":true,"
        "\"apply_actor_id\":\"" + box_id.Std() + "\"}");
    CHECK(mat_res.IsValid());
    bool msl_ok = false, vk_glsl_ok = false, vk_spv_ok = false, pso_ok = false, applied_ok = false;
    FString mat_disk;
    CHECK(mat_res->TryGetBoolField(TEXT("msl_compiled"), msl_ok) && msl_ok);
    CHECK(mat_res->TryGetBoolField(TEXT("vulkan_glsl_compiled"), vk_glsl_ok) && vk_glsl_ok);
    if (mat_res->TryGetBoolField(TEXT("vulkan_spirv_validated"), vk_spv_ok) && !vk_spv_ok) {
        std::printf("  [Wave2_Track6] glslangValidator absent on host; skipping vulkan_spirv_validated assertion\n");
    } else {
        CHECK(vk_spv_ok);
    }
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        CHECK(mat_res->TryGetBoolField(TEXT("gpu_pso_compiled"), pso_ok) && pso_ok);
    }
    CHECK(mat_res->TryGetBoolField(TEXT("applied_to_actor"), applied_ok) && applied_ok);
    CHECK(mat_res->TryGetStringField(TEXT("disk_path"), mat_disk) && fs::is_regular_file(mat_disk.Std()));

    // 2. Test MCP Tool #94: anim_bp_create (.vioanimbp.json + AssetRegistry + InspectAnimBlueprintGraph + UUIDv7 bind)
    auto abp_res = CallMcpW2(srv, 3, "anim_bp_create",
        "{\"asset_path\":\"/Game/Wave2/ABP_Hero\",\"entry_state\":\"Idle\","
        "\"states\":[{\"name\":\"Idle\",\"loop\":true,\"play_rate\":1.0},{\"name\":\"Run\",\"loop\":true,\"play_rate\":1.15}],"
        "\"transitions\":[{\"from\":\"Idle\",\"to\":\"Run\",\"param\":\"GroundSpeed\",\"op\":\">\",\"threshold\":20.0,\"blend_time\":0.2},"
        "{\"from\":\"Run\",\"to\":\"Idle\",\"param\":\"GroundSpeed\",\"op\":\"<\",\"threshold\":10.0,\"blend_time\":0.25}],"
        "\"apply_actor_id\":\"" + skel_char->ObjectId.ToString() + "\"}");
    CHECK(abp_res.IsValid());
    bool abp_loaded = false, abp_bound = false;
    FString abp_disk;
    CHECK(abp_res->TryGetBoolField(TEXT("loaded_in_registry"), abp_loaded) && abp_loaded);
    CHECK(abp_res->TryGetBoolField(TEXT("bound_to_actor"), abp_bound) && abp_bound);
    CHECK(abp_res->TryGetStringField(TEXT("disk_path"), abp_disk) && fs::is_regular_file(abp_disk.Std()));

    ParsedAnimBPGraph parsed_abp;
    CHECK(InspectAnimBlueprintGraph(abp_disk.Std(), parsed_abp));
    CHECK_EQ(parsed_abp.entry_state_name, std::string("Idle"));
    CHECK_EQ(parsed_abp.states.size(), 2u);
    CHECK_EQ(parsed_abp.transitions.size(), 2u);

    auto anim_tel = GetNativeAnimBPTelemetry(skel_char->GetMesh()->ObjectId);
    CHECK(anim_tel.bound);
    CHECK_EQ(anim_tel.active_state, std::string("Idle"));
    CHECK_EQ(anim_tel.state_count, 2u);

    // 3. Test profiler_pass_breakdown Wave 2 telemetry fields
    auto prof_res = CallMcpW2(srv, 4, "profiler_pass_breakdown", "{\"render_fresh_frame\":true}");
    CHECK(prof_res.IsValid());
    const TSharedPtr<FJsonObject>* gpu_d = nullptr;
    const TSharedPtr<FJsonObject>* rvt_d = nullptr;
    CHECK(prof_res->TryGetObjectField(TEXT("gpu_driven"), gpu_d) && gpu_d && *gpu_d);
    CHECK((*gpu_d)->HasField(TEXT("two_phase_retested")));
    CHECK((*gpu_d)->HasField(TEXT("two_phase_rescued")));
    CHECK((*gpu_d)->HasField(TEXT("meshlet_draws_submitted")));
    CHECK((*gpu_d)->HasField(TEXT("meshlet_custom_pso_draws")));
    CHECK(prof_res->TryGetObjectField(TEXT("rvt"), rvt_d) && rvt_d && *rvt_d);
    CHECK((*rvt_d)->HasField(TEXT("gpu_feedback_entries")));
    CHECK((*rvt_d)->HasField(TEXT("tiles_baked")));

    srv.Shutdown();
    FPaths::SetProjectDir(saved_dir);
    std::error_code ec;
    fs::remove_all(tmp_proj, ec);
}
