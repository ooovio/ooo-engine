#include "test_framework.h"
#include "ooo/engine_paths.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/rhi_dx12.h"
#include "ooo/vio_meshlet.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

struct Vec3d106 { double x, y, z; };
struct Vec4f106 { float x, y, z, w; };
struct Vec4d106 { double x, y, z, w; };

Vec4f106 ProjectCameraRelativeCpu106(const GpuMat4& model,
                                     const float local_pos[3],
                                     const float eye[3],
                                     const GpuMat4& vp,
                                     float sz,
                                     float near_eq,
                                     const float eye_clip[4]) {
    const float ox = model.m[12] - eye[0];
    const float oy = model.m[13] - eye[1];
    const float oz = model.m[14] - eye[2];
    const float lx = model.m[0] * local_pos[0] + model.m[4] * local_pos[1] + model.m[8]  * local_pos[2];
    const float ly = model.m[1] * local_pos[0] + model.m[5] * local_pos[1] + model.m[9]  * local_pos[2];
    const float lz = model.m[2] * local_pos[0] + model.m[6] * local_pos[1] + model.m[10] * local_pos[2];
    const float rx = ox + lx;
    const float ry = oy + ly;
    const float rz = oz + lz;
    const float cx = vp.m[0] * rx + vp.m[4] * ry + vp.m[8]  * rz;
    const float cy = vp.m[1] * rx + vp.m[5] * ry + vp.m[9]  * rz;
    const float cz = vp.m[2] * rx + vp.m[6] * ry + vp.m[10] * rz;
    const float cw = vp.m[3] * rx + vp.m[7] * ry + vp.m[11] * rz;
    if (std::fabs(sz) > 1e-6f) {
        return {cx, cy, (cw - near_eq) * sz, cw};
    }
    return {cx + eye_clip[0], cy + eye_clip[1], cz + eye_clip[2], cw + eye_clip[3]};
}

Vec4d106 MulMat4Double106(const double m[16], const Vec4d106& v) {
    return {
        m[0] * v.x + m[4] * v.y + m[8]  * v.z + m[12] * v.w,
        m[1] * v.x + m[5] * v.y + m[9]  * v.z + m[13] * v.w,
        m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14] * v.w,
        m[3] * v.x + m[7] * v.y + m[11] * v.z + m[15] * v.w
    };
}

void BuildLookAtViewDouble106(const FVector& eye, const FVector& target, double out_V[16]) {
    const FVector fwd = (target - eye).GetSafeNormal();
    const FVector up_ref = (std::fabs(fwd.Z) > 0.99) ? FVector(0.0, 1.0, 0.0) : FVector(0.0, 0.0, 1.0);
    const FVector right = FVector::CrossProduct(up_ref, fwd).GetSafeNormal();
    const FVector up = FVector::CrossProduct(fwd, right).GetSafeNormal();
    std::memset(out_V, 0, sizeof(double) * 16);
    out_V[0] = right.X; out_V[4] = right.Y; out_V[8]  = right.Z; out_V[12] = -FVector::DotProduct(right, eye);
    out_V[1] = up.X;    out_V[5] = up.Y;    out_V[9]  = up.Z;    out_V[13] = -FVector::DotProduct(up, eye);
    out_V[2] = fwd.X;   out_V[6] = fwd.Y;   out_V[10] = fwd.Z;   out_V[14] = -FVector::DotProduct(fwd, eye);
    out_V[15] = 1.0;
}

void MulMat4Mat4Double106(const double A[16], const double B[16], double out[16]) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) s += A[k * 4 + r] * B[c * 4 + k];
            out[c * 4 + r] = s;
        }
    }
}

GpuMat4 ToGpuMat4_106(const double M[16]) {
    GpuMat4 g{};
    for (int i = 0; i < 16; ++i) g.m[i] = static_cast<float>(M[i]);
    return g;
}

std::string ReadEngineTextFile106(const char* rel_path) {
    const std::string full = ResolveEngineFilePath(rel_path);
    std::ifstream ifs(full);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

#if defined(__APPLE__)
struct ScopedCvarInt106 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt106(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt106() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

bool InitMcp106(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue106-test","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

TSharedPtr<FJsonObject> CallMcp106(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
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

struct DiskStats106 {
    uint32_t disk_pixels = 0u;
    uint32_t blue_breakthrough = 0u;
    uint32_t red_pixels = 0u;
    uint32_t unique_pick_ids = 0u;
    uint32_t dominant_pick_id = 0u;
    uint32_t dominant_pick_count = 0u;
    uint32_t minority_pick_count = 0u;
};

DiskStats106 MeasureCentralDisk106(const std::vector<uint8_t>& rgba, int w, int h,
                                   const std::vector<uint32_t>& picks, int pw, int ph,
                                   int cx, int cy, int radius_px) {
    DiskStats106 st{};
    const int64_t r2 = static_cast<int64_t>(radius_px) * static_cast<int64_t>(radius_px);
    std::unordered_map<uint32_t, uint32_t> id_hist;
    for (int y = std::max(0, cy - radius_px); y <= std::min(h - 1, cy + radius_px); ++y) {
        const int64_t dy = static_cast<int64_t>(y - cy);
        for (int x = std::max(0, cx - radius_px); x <= std::min(w - 1, cx + radius_px); ++x) {
            const int64_t dx = static_cast<int64_t>(x - cx);
            if (dx * dx + dy * dy >= r2) continue;
            st.disk_pixels++;
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            const int r = static_cast<int>(rgba[idx + 0u]);
            const int b = static_cast<int>(rgba[idx + 2u]);
            if (b > r + 22) st.blue_breakthrough++;
            if (r > b + 22) st.red_pixels++;
            if (!picks.empty() && pw == w && ph == h) {
                const uint32_t pid = picks[static_cast<size_t>(y) * static_cast<size_t>(pw) + static_cast<size_t>(x)];
                id_hist[pid]++;
            }
        }
    }
    st.unique_pick_ids = static_cast<uint32_t>(id_hist.size());
    for (const auto& kv : id_hist) {
        if (kv.second > st.dominant_pick_count) {
            st.dominant_pick_count = kv.second;
            st.dominant_pick_id = kv.first;
        }
    }
    st.minority_pick_count = (st.disk_pixels >= st.dominant_pick_count) ? (st.disk_pixels - st.dominant_pick_count) : 0u;
    return st;
}

void BuildSphereMesh106(float radius_cm, int rings, int sectors,
                        std::vector<GpuVertex>& out_verts,
                        std::vector<uint32_t>& out_indices,
                        std::vector<GpuSkinVertex>* out_skin = nullptr,
                        FVioMeshletMesh* out_mm = nullptr) {
    out_verts.clear();
    out_indices.clear();
    if (out_skin) out_skin->clear();

    for (int r = 0; r <= rings; ++r) {
        const double phi = PI * static_cast<double>(r) / static_cast<double>(rings);
        const double sp = std::sin(phi);
        const double cp = std::cos(phi);
        for (int s = 0; s <= sectors; ++s) {
            const double theta = 2.0 * PI * static_cast<double>(s) / static_cast<double>(sectors);
            const float nx = static_cast<float>(sp * std::cos(theta));
            const float ny = static_cast<float>(sp * std::sin(theta));
            const float nz = static_cast<float>(cp);
            GpuVertex gv{};
            gv.pos[0] = nx * radius_cm;
            gv.pos[1] = ny * radius_cm;
            gv.pos[2] = nz * radius_cm;
            gv.u = static_cast<float>(s) / static_cast<float>(sectors);
            gv.v = static_cast<float>(r) / static_cast<float>(rings);
            gv.normal[0] = PackSNorm16(nx);
            gv.normal[1] = PackSNorm16(ny);
            gv.normal[2] = PackSNorm16(nz);
            gv.normal[3] = 0;
            gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
            const uint32_t vid = static_cast<uint32_t>(out_verts.size());
            out_verts.push_back(gv);
            if (out_skin) {
                GpuSkinVertex sv{};
                sv.pos[0] = gv.pos[0]; sv.pos[1] = gv.pos[1]; sv.pos[2] = gv.pos[2];
                sv.source_vertex_id = vid;
                std::memcpy(sv.normal, gv.normal, sizeof(sv.normal));
                sv.u = gv.u; sv.v = gv.v;
                std::memcpy(sv.color, gv.color, sizeof(sv.color));
                sv.bone_indices[0] = 0u;
                sv.bone_weights[0] = 255u;
                out_skin->push_back(sv);
            }
        }
    }
    const int stride = sectors + 1;
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < sectors; ++s) {
            const uint32_t a = static_cast<uint32_t>(r * stride + s);
            const uint32_t b = static_cast<uint32_t>((r + 1) * stride + s);
            const uint32_t c = static_cast<uint32_t>((r + 1) * stride + s + 1);
            const uint32_t d = static_cast<uint32_t>(r * stride + s + 1);
            if (r > 0) {
                out_indices.push_back(a); out_indices.push_back(b); out_indices.push_back(d);
            }
            if (r + 1 < rings) {
                out_indices.push_back(b); out_indices.push_back(c); out_indices.push_back(d);
            }
        }
    }

    if (out_mm) {
        std::vector<FVector3f> pos(out_verts.size());
        std::vector<FVector3f> nrm(out_verts.size());
        std::vector<FVector2f> uv(out_verts.size());
        std::vector<FColor> col(out_verts.size());
        for (size_t i = 0; i < out_verts.size(); ++i) {
            pos[i] = FVector3f(out_verts[i].pos[0], out_verts[i].pos[1], out_verts[i].pos[2]);
            nrm[i] = FVector3f(UnpackSNorm16(out_verts[i].normal[0]),
                               UnpackSNorm16(out_verts[i].normal[1]),
                               UnpackSNorm16(out_verts[i].normal[2]));
            uv[i] = FVector2f(out_verts[i].u, out_verts[i].v);
            col[i] = FColor(255, 255, 255, 255);
        }
        *out_mm = FVioMeshletMesh{};
        BuildMeshletLodHierarchy(pos.data(), nrm.data(), uv.data(), static_cast<uint32_t>(pos.size()),
                                 out_indices.data(), static_cast<uint32_t>(out_indices.size()),
                                 *out_mm, 1u, col.data());
    }
}

GpuFrameConstants MakeCameraFrame106(const FVector& eye, const FVector& target,
                                     float hfov_deg, float aspect,
                                     const FVector& prev_eye, const GpuMat4* prev_vp, const GpuMat4* prev_proj,
                                     uint32_t aaa_flags, float taa_blend,
                                     float jx = 0.0f, float jy = 0.0f) {
    GpuFrameConstants f{};
    double V[16] = {}, P[16] = {}, VP[16] = {};
    BuildLookAtViewDouble106(eye, target, V);
    const double half_hfov = static_cast<double>(hfov_deg) * 0.5 * (PI / 180.0);
    const double sx = 1.0 / std::max(1e-4, std::tan(half_hfov));
    const double sy = sx * std::max(0.1, static_cast<double>(aspect));
    const double near_z = 2.0;
    const double far_z = 250000.0;
    P[0] = sx;
    P[5] = sy;
    P[10] = far_z / (far_z - near_z);
    P[11] = 1.0;
    P[14] = -(near_z * far_z) / (far_z - near_z);
    MulMat4Mat4Double106(P, V, VP);

    const GpuMat4 proj_g = ToGpuMat4_106(P);
    f.view_proj = ToGpuMat4_106(VP);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = prev_vp ? *prev_vp : f.view_proj;
    f.camera_pos[0] = static_cast<float>(eye.X);
    f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z);
    f.camera_pos[3] = 0.0f;
    f.sun_dir[0] = 0.35f; f.sun_dir[1] = 0.55f; f.sun_dir[2] = 0.75f; f.sun_dir[3] = 3.0f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 0.96f; f.sun_color[2] = 0.90f; f.sun_color[3] = 1.2f;
    f.sky_color[0] = 0.72f; f.sky_color[1] = 0.85f; f.sky_color[2] = 1.0f; f.sky_color[3] = 0.0f;
    f.post_params[0] = 0.0f; f.post_params[1] = 0.0f; f.post_params[2] = 2.0f; f.post_params[3] = 0.0f;
    f.scene_tint[0] = 1.0f; f.scene_tint[1] = 1.0f; f.scene_tint[2] = 1.0f; f.scene_tint[3] = 1.0f;
    f.shadow_params[0] = 0.0f;
    f.jitter_params[0] = jx; f.jitter_params[1] = jy; f.jitter_params[2] = taa_blend;
    f.jitter_params[3] = static_cast<float>(aaa_flags);
    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;

    const double curr_eye_d[3] = {eye.X, eye.Y, eye.Z};
    const double prev_eye_d[3] = {prev_eye.X, prev_eye.Y, prev_eye.Z};
    SetFrameCameraRelativeProjection(f, proj_g, curr_eye_d, prev_proj ? *prev_proj : proj_g, prev_eye_d);
    return f;
}
#endif

} // namespace

OOO_TEST(Issue106_CameraRelativeProjectionAndArbitraryMatrixParity) {
    CHECK_EQ(sizeof(GpuFrameConstants), 2304u);

    // 1. Standard perspective at all three Issue #106 world centers with 0.2mm concentric separation
    const FVector centers[3] = {
        FVector(5.0, 5.0, 275.0),
        FVector(-27500.0, 53400.0, 1034.0),
        FVector(72000.0, -50000.0, 410.0)
    };
    const FVector cam_offset(33.0, 57.0, 11.0);
    const double aspect = 1920.0 / 1080.0;
    const double near_z = 2.0;
    const double far_z = 250000.0;

    for (const FVector& C : centers) {
        const FVector eye = C - cam_offset;
        double V[16] = {}, P[16] = {}, VP[16] = {};
        BuildLookAtViewDouble106(eye, C, V);
        const double half_hfov = 13.0 * 0.5 * (PI / 180.0);
        const double sx = 1.0 / std::tan(half_hfov);
        const double sy = sx * aspect;
        P[0] = sx; P[5] = sy;
        P[10] = far_z / (far_z - near_z);
        P[11] = 1.0;
        P[14] = -(near_z * far_z) / (far_z - near_z);
        MulMat4Mat4Double106(P, V, VP);

        GpuFrameConstants frame{};
        frame.view_proj = ToGpuMat4_106(VP);
        frame.prev_view_proj = frame.view_proj;
        frame.camera_pos[0] = static_cast<float>(eye.X);
        frame.camera_pos[1] = static_cast<float>(eye.Y);
        frame.camera_pos[2] = static_cast<float>(eye.Z);
        const double eye_d[3] = {eye.X, eye.Y, eye.Z};
        const GpuMat4 proj_g = ToGpuMat4_106(P);
        SetFrameCameraRelativeProjection(frame, proj_g, eye_d, proj_g, eye_d);

        CHECK(std::fabs(frame.proj_depth_params[0] - static_cast<float>(P[10])) < 1e-6f);
        CHECK(std::fabs(frame.proj_depth_params[1] - 2.0f) < 1e-5f);

        // Front-facing point on outer (r=4.50cm) vs inner (r=4.48cm) sphere along camera-to-center ray
        const FVector dir_to_cam = (eye - C).GetSafeNormal();
        const float outer_local[3] = {
            static_cast<float>(dir_to_cam.X * 4.50),
            static_cast<float>(dir_to_cam.Y * 4.50),
            static_cast<float>(dir_to_cam.Z * 4.50)
        };
        const float inner_local[3] = {
            static_cast<float>(dir_to_cam.X * 4.48),
            static_cast<float>(dir_to_cam.Y * 4.48),
            static_cast<float>(dir_to_cam.Z * 4.48)
        };
        const GpuMat4 model = MakeModelMatrix(FTransform(C));

        const Vec4f106 c_outer = ProjectCameraRelativeCpu106(
            model, outer_local, frame.camera_pos, frame.view_proj,
            frame.proj_depth_params[0], frame.proj_depth_params[1], frame.curr_eye_clip);
        const Vec4f106 c_inner = ProjectCameraRelativeCpu106(
            model, inner_local, frame.camera_pos, frame.view_proj,
            frame.proj_depth_params[0], frame.proj_depth_params[1], frame.curr_eye_clip);
        const float d_outer = c_outer.z / c_outer.w;
        const float d_inner = c_inner.z / c_inner.w;

        // Exact double-precision reference
        const Vec4d106 ref_outer = MulMat4Double106(VP, {C.X + outer_local[0], C.Y + outer_local[1], C.Z + outer_local[2], 1.0});
        const Vec4d106 ref_inner = MulMat4Double106(VP, {C.X + inner_local[0], C.Y + inner_local[1], C.Z + inner_local[2], 1.0});
        const double ref_d_outer = ref_outer.z / ref_outer.w;
        const double ref_d_inner = ref_inner.z / ref_inner.w;

        CHECK(d_outer < d_inner);
        CHECK((d_inner - d_outer) > 5e-6f);
        CHECK(std::fabs(static_cast<double>(d_outer) - ref_d_outer) < 5e-7);
        CHECK(std::fabs(static_cast<double>(d_inner) - ref_d_inner) < 5e-7);
        CHECK(std::fabs(static_cast<double>(c_outer.x / c_outer.w) - (ref_outer.x / ref_outer.w)) < 1e-5);
        CHECK(std::fabs(static_cast<double>(c_outer.y / c_outer.w) - (ref_outer.y / ref_outer.w)) < 1e-5);
    }

    // 2. Arbitrary projections at translated offset (-27500, 53400, 1034):
    //    (a) Asymmetric/off-center frustum, (b) Finite reverse-Z, (c) Infinite reverse-Z,
    //    (d) Orthographic, (e) Oblique near-clip plane.
    const FVector C(-27500.0, 53400.0, 1034.0);
    const FVector eye = C - cam_offset;
    double V[16] = {};
    BuildLookAtViewDouble106(eye, C, V);
    const double eye_d[3] = {eye.X, eye.Y, eye.Z};
    const GpuMat4 model = MakeModelMatrix(FTransform(C));
    const float pt_local[3] = {1.5f, -2.2f, 3.1f};

    auto checkArbitraryProj = [&](const double P[16], bool expect_eye_depth_mode) {
        double VP[16] = {};
        MulMat4Mat4Double106(P, V, VP);
        GpuFrameConstants f{};
        f.view_proj = ToGpuMat4_106(VP);
        f.prev_view_proj = f.view_proj;
        f.camera_pos[0] = static_cast<float>(eye.X);
        f.camera_pos[1] = static_cast<float>(eye.Y);
        f.camera_pos[2] = static_cast<float>(eye.Z);
        const GpuMat4 pg = ToGpuMat4_106(P);
        SetFrameCameraRelativeProjection(f, pg, eye_d, pg, eye_d);
        CHECK_EQ(std::fabs(f.proj_depth_params[0]) > 1e-6f, expect_eye_depth_mode);

        const Vec4f106 got = ProjectCameraRelativeCpu106(
            model, pt_local, f.camera_pos, f.view_proj,
            f.proj_depth_params[0], f.proj_depth_params[1], f.curr_eye_clip);
        const Vec4d106 ref = MulMat4Double106(VP, {C.X + pt_local[0], C.Y + pt_local[1], C.Z + pt_local[2], 1.0});
        CHECK(std::fabs(static_cast<double>(got.x) - ref.x) < 1e-3);
        CHECK(std::fabs(static_cast<double>(got.y) - ref.y) < 1e-3);
        CHECK(std::fabs(static_cast<double>(got.z) - ref.z) < 1e-3);
        CHECK(std::fabs(static_cast<double>(got.w) - ref.w) < 1e-3);
    };

    // (a) Off-center / asymmetric perspective frustum
    {
        double P[16] = {};
        P[0] = 2.5; P[5] = 4.0;
        P[8] = 0.25; P[9] = -0.15;
        P[10] = 50000.0 / (50000.0 - 5.0);
        P[11] = 1.0;
        P[14] = -(5.0 * 50000.0) / (50000.0 - 5.0);
        checkArbitraryProj(P, true);
    }
    // (b) Finite reverse-Z perspective (near -> 1, far -> 0)
    {
        double P[16] = {};
        P[0] = 2.0; P[5] = 3.5;
        P[10] = -2.0 / (100000.0 - 2.0);
        P[11] = 1.0;
        P[14] = (2.0 * 100000.0) / (100000.0 - 2.0);
        checkArbitraryProj(P, true);
    }
    // (c) Infinite reverse-Z perspective (sz == 0, tz == +near)
    {
        double P[16] = {};
        P[0] = 2.0; P[5] = 3.5;
        P[10] = 0.0;
        P[11] = 1.0;
        P[14] = 2.0;
        checkArbitraryProj(P, false);
    }
    // (d) Orthographic projection
    {
        double P[16] = {};
        P[0] = 1.0 / 50.0;
        P[5] = 1.0 / 50.0;
        P[10] = 1.0 / (1000.0 - 1.0);
        P[14] = -1.0 / (1000.0 - 1.0);
        P[15] = 1.0;
        checkArbitraryProj(P, false);
    }
    // (e) Oblique near-clip-plane perspective (row 2 tilted relative to row 3)
    {
        double P[16] = {};
        P[0] = 2.0; P[5] = 3.5;
        P[2] = 0.35; P[6] = -0.22; P[10] = 1.01;
        P[11] = 1.0;
        P[14] = -3.2;
        checkArbitraryProj(P, false);
    }

    // 3. Direct-RHI FinalizeFrameCameraRelativeProjection fallback when caller omits prev_camera_pos / camera_pos
    {
        double P[16] = {}, VP[16] = {};
        P[0] = 2.0; P[5] = 3.5; P[10] = 10000.0 / 9998.0; P[11] = 1.0; P[14] = -20000.0 / 9998.0;
        MulMat4Mat4Double106(P, V, VP);

        // Static frame with camera_pos set, prev_camera_pos unset -> auto-copies camera_pos & derives perspective params
        GpuFrameConstants f_auto{};
        f_auto.view_proj = ToGpuMat4_106(VP);
        f_auto.prev_view_proj = f_auto.view_proj;
        f_auto.camera_pos[0] = static_cast<float>(eye.X);
        f_auto.camera_pos[1] = static_cast<float>(eye.Y);
        f_auto.camera_pos[2] = static_cast<float>(eye.Z);
        FinalizeFrameCameraRelativeProjection(f_auto);
        CHECK_NEAR(f_auto.prev_camera_pos[0], f_auto.camera_pos[0], 1e-4f);
        CHECK_NEAR(f_auto.prev_camera_pos[1], f_auto.camera_pos[1], 1e-4f);
        CHECK_NEAR(f_auto.prev_camera_pos[2], f_auto.camera_pos[2], 1e-4f);
        CHECK(f_auto.proj_depth_params[0] > 0.99f);
        CHECK_NEAR(f_auto.proj_depth_params[2], f_auto.proj_depth_params[0], 1e-6f);

        // Synthetic test that left camera_pos = (0,0,0) while view_proj has non-zero eye -> cleanly uses eye_clip
        GpuFrameConstants f_unpop{};
        f_unpop.view_proj = ToGpuMat4_106(VP);
        f_unpop.prev_view_proj = f_unpop.view_proj;
        FinalizeFrameCameraRelativeProjection(f_unpop);
        CHECK_EQ(f_unpop.proj_depth_params[0], 0.0f);
        const Vec4f106 got = ProjectCameraRelativeCpu106(
            model, pt_local, f_unpop.camera_pos, f_unpop.view_proj,
            f_unpop.proj_depth_params[0], f_unpop.proj_depth_params[1], f_unpop.curr_eye_clip);
        const Vec4d106 ref = MulMat4Double106(VP, {C.X + pt_local[0], C.Y + pt_local[1], C.Z + pt_local[2], 1.0});
        CHECK(std::fabs(static_cast<double>(got.x) - ref.x) < 1.0);
        CHECK(std::fabs(static_cast<double>(got.w) - ref.w) < 1.0);
    }
}

OOO_TEST(Issue106_MetalAndDx12ShaderCameraRelativeParity) {
    // 1. DX12 HLSL static parity verifier must pass with updated 2304B GpuFrameConstants
    std::string dx12_report;
    CHECK(ValidateDX12ShaderParity(&dx12_report));

    // 2. Verify Metal shader & material compiler camera-relative projection across ALL paths
    const std::string msl_common = ReadEngineTextFile106("src/rhi/metal/shaders/ooo_metal_common.metal");
    const std::string msl_main   = ReadEngineTextFile106("src/rhi/metal/shaders/ooo_metal.metal");
    const std::string mat_comp   = ReadEngineTextFile106("src/rhi/material_compiler.cpp");
    CHECK(msl_common.find("ProjectCameraRelativeOffset") != std::string::npos);
    CHECK(msl_common.find("ProjectModelVertexCurrCameraRelative") != std::string::npos);
    CHECK(msl_common.find("ProjectModelVertexPrevCameraRelative") != std::string::npos);
    CHECK(msl_common.find("prev_camera_pos") != std::string::npos);
    CHECK(msl_common.find("proj_depth_params") != std::string::npos);

    auto checkFuncCalls = [](const std::string& src, const char* fn_sig, const char* needle) -> bool {
        const size_t pos = src.find(fn_sig);
        if (pos == std::string::npos) return false;
        const size_t end = std::min(src.size(), pos + 6500u);
        return src.substr(pos, end - pos).find(needle) != std::string::npos;
    };

    CHECK(checkFuncCalls(msl_main, "vertex PbrVSOut pbr_vs(", "ProjectModelVertexCurrCameraRelative"));
    CHECK(checkFuncCalls(msl_main, "vertex PbrVSOut pbr_instanced_vs(", "ProjectModelVertexCurrCameraRelative"));
    CHECK(checkFuncCalls(msl_main, "vertex PbrIndirectVSOut pbr_indirect_vs(", "ProjectModelVertexCurrCameraRelative"));
    CHECK(checkFuncCalls(msl_main, "[[mesh]] void meshlet_mesh_stage(", "ProjectModelVertexCurrCameraRelative"));
    CHECK(checkFuncCalls(msl_main, "vertex VisBufHwOut visbuf_hw_vs(", "ProjectModelVertexCurrCameraRelative"));
    CHECK(checkFuncCalls(msl_main, "kernel void visbuf_sw_raster_kernel(", "ProjectModelVertexCurrCameraRelative"));
    CHECK(checkFuncCalls(msl_main, "kernel void visbuf_shade_kernel(", "ComputeModelVertexCameraRelative"));
    CHECK(checkFuncCalls(msl_main, "vertex ObjectVelPickVSOut object_vel_pick_vs(", "ProjectModelVertexPrevCameraRelative"));
    CHECK(checkFuncCalls(msl_main, "vertex ObjectVelPickVSOut object_vel_pick_instanced_vs(", "ProjectModelVertexPrevCameraRelative"));
    CHECK(checkFuncCalls(mat_comp, "vertex PbrVSOut custom_pbr_vs(", "ProjectCameraRelativeOffset"));

    // 3. Verify DX12 HLSL & inline auxiliary pick/velocity shaders use camera-relative projection
    const std::string hlsl = ReadEngineTextFile106("src/rhi/dx12/shaders/ooo_dx12.hlsl");
    const std::string dx12_inl = ReadEngineTextFile106("src/rhi/dx12/rhi_dx12_win32.inl");
    CHECK(hlsl.find("ProjectCameraRelativeOffset") != std::string::npos);
    CHECK(hlsl.find("ProjectModelVertexCurrCameraRelative") != std::string::npos);
    CHECK(hlsl.find("ProjectModelVertexPrevCameraRelative") != std::string::npos);
    CHECK(checkFuncCalls(hlsl, "PbrVSOut pbr_vs(", "ProjectModelVertexCurrCameraRelative"));
    CHECK(checkFuncCalls(hlsl, "PbrVSOut pbr_instanced_vs(", "ProjectModelVertexCurrCameraRelative"));
    CHECK(checkFuncCalls(hlsl, "void meshlet_ms(", "ProjectModelVertexCurrCameraRelative"));
    CHECK(checkFuncCalls(hlsl, "PbrVSOut pbr_wpo_vs(", "ProjectCameraRelativeOffset"));
    CHECK(checkFuncCalls(hlsl, "static void VisBufSwRasterImpl(", "ComputeModelVertexCameraRelative"));
    CHECK(checkFuncCalls(hlsl, "static void VisBufShadeImpl(", "ComputeModelVertexCameraRelative"));
    CHECK(checkFuncCalls(dx12_inl, "VSOut aux_vs(", "ProjectAuxCamRel"));
    CHECK(checkFuncCalls(dx12_inl, "VSOut aux_skin_vs(", "ProjectAuxCamRel"));
}

#if defined(__APPLE__)
OOO_TEST(Issue106_StockMcpConcentricSpheresBothOrdersAndPickBuffer) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3) {
        return;
    }

    ScopedCvarInt106 cv_rt("r.RayTracing", 0);
    ScopedCvarInt106 cv_taa("r.VioTAA", 0);
    ScopedCvarInt106 cv_bl("r.Bloom", 0);
    ScopedCvarInt106 cv_gtao("r.GTAO", 0);
    ScopedCvarInt106 cv_gi("r.VioGI", 0);
    ScopedCvarInt106 cv_ae("r.AutoExposure", 0);
    ScopedCvarInt106 cv_sh("r.Shadow.Enable", 0);

    struct CenterCase { double x, y, z; const char* label; };
    const CenterCase centers[3] = {
        {     5.0,      5.0,  275.0, "near_origin"},
        {-27500.0,  53400.0, 1034.0, "translated_neg"},
        { 72000.0, -50000.0,  410.0, "translated_pos"}
    };

    const fs::path tmp_dir = fs::temp_directory_path() / "ooo_issue106_mcp_test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    // Run BOTH spawn orders in fresh MCP sessions: order=0 (outer first), order=1 (inner first)
    for (int spawn_order = 0; spawn_order < 2; ++spawn_order) {
        McpServerConfig cfg{};
        cfg.headless = true;
        cfg.width = 1920;
        cfg.height = 1080;
        cfg.rhi_backend = RHIBackendPreference::Metal3;
        McpServer srv;
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcp106(srv));
        CHECK(srv.GetRenderer() && srv.GetRenderer()->Device());

        int req_id = 10;
        // Disable all post/GI/RT/shadow CVars via MCP just like the issue repro
        const char* zero_cvars[] = {
            "r.RayTracing", "r.VioTAA", "r.Bloom", "r.GTAO",
            "r.VioGI", "r.AutoExposure", "r.Shadow.Enable"
        };
        for (const char* cname : zero_cvars) {
            auto r = CallMcp106(srv, req_id++, "console_set_cvar",
                                std::string("{\"name\":\"") + cname + "\",\"value\":\"0\"}");
            CHECK(r != nullptr);
        }

        for (int ci = 0; ci < 3; ++ci) {
            const auto& C = centers[ci];
            char cam_args[512];
            std::snprintf(cam_args, sizeof(cam_args),
                "{\"location\":[%.3f,%.3f,%.3f],\"look_at\":[%.3f,%.3f,%.3f],\"fov\":13,\"exposure\":0,\"bloom\":0,\"vignette\":0}",
                C.x - 33.0, C.y - 57.0, C.z - 11.0, C.x, C.y, C.z);
            auto cam_r = CallMcp106(srv, req_id++, "camera_set_view", cam_args);
            CHECK(cam_r && cam_r->GetBoolField(TEXT("ok")));

            char outer_args[512];
            std::snprintf(outer_args, sizeof(outer_args),
                "{\"kind\":\"static_mesh\",\"shape\":\"sphere\",\"location\":[%.3f,%.3f,%.3f],\"size_cm\":9,\"roughness\":0.8,\"color\":[1,0.017,0.009,1]}",
                C.x, C.y, C.z);
            char inner_args[512];
            std::snprintf(inner_args, sizeof(inner_args),
                "{\"kind\":\"static_mesh\",\"shape\":\"sphere\",\"location\":[%.3f,%.3f,%.3f],\"size_cm\":8.96,\"roughness\":0.8,\"color\":[0.003,0.035,1,1]}",
                C.x, C.y, C.z);

            std::string outer_id, inner_id;
            if (spawn_order == 0) {
                auto so = CallMcp106(srv, req_id++, "actor_spawn", outer_args);
                CHECK(so && so->GetBoolField(TEXT("ok")));
                outer_id = so->GetStringField(TEXT("actor_id")).Std();

                // Baseline outer-only check on order 0
                auto b0 = CallMcp106(srv, req_id++, "render_hardware_benchmark",
                                     "{\"warmup_frames\":3,\"measured_frames\":6,\"width\":1920,\"height\":1080}");
                CHECK(b0 && b0->GetBoolField(TEXT("ok")));
                const std::string p0 = (tmp_dir / (std::string("outer_only_") + C.label + ".png")).string();
                auto c0 = CallMcp106(srv, req_id++, "render_frame_and_capture",
                                     "{\"width\":1920,\"height\":1080,\"output_path\":\"" + p0 + "\"}");
                CHECK(c0 && c0->GetBoolField(TEXT("ok")));

                std::vector<uint8_t> rgba0; int w0 = 0, h0 = 0;
                std::vector<uint32_t> picks0; int pw0 = 0, ph0 = 0;
                CHECK(srv.GetRenderer()->Device()->ReadbackColorRGBA8(rgba0, w0, h0) && w0 == 1920 && h0 == 1080);
                CHECK(srv.GetRenderer()->Device()->ReadbackActorPickIds(picks0, pw0, ph0) && pw0 == 1920 && ph0 == 1080);
                const DiskStats106 st0 = MeasureCentralDisk106(rgba0, w0, h0, picks0, pw0, ph0, 960, 540, 439);
                CHECK_EQ(st0.disk_pixels, 605377u);
                CHECK_EQ(st0.blue_breakthrough, 0u);
                CHECK(st0.red_pixels > 550000u);
                CHECK_EQ(st0.unique_pick_ids, 1u);
                CHECK(st0.dominant_pick_id != 0u);
                const uint32_t outer_pick_id = st0.dominant_pick_id;

                // Now add hidden inner sphere
                auto si = CallMcp106(srv, req_id++, "actor_spawn", inner_args);
                CHECK(si && si->GetBoolField(TEXT("ok")));
                inner_id = si->GetStringField(TEXT("actor_id")).Std();

                auto b1 = CallMcp106(srv, req_id++, "render_hardware_benchmark",
                                     "{\"warmup_frames\":3,\"measured_frames\":6,\"width\":1920,\"height\":1080}");
                CHECK(b1 && b1->GetBoolField(TEXT("ok")));
                const std::string p1 = (tmp_dir / (std::string("both_order0_") + C.label + ".png")).string();
                auto c1 = CallMcp106(srv, req_id++, "render_frame_and_capture",
                                     "{\"width\":1920,\"height\":1080,\"output_path\":\"" + p1 + "\"}");
                CHECK(c1 && c1->GetBoolField(TEXT("ok")));
                const std::string seg1 = (tmp_dir / (std::string("seg_order0_") + C.label + ".png")).string();
                auto sg1 = CallMcp106(srv, req_id++, "render_capture_segmentation_mask",
                                      "{\"output_path\":\"" + seg1 + "\",\"render_first\":false}");
                CHECK(sg1 && sg1->GetBoolField(TEXT("ok")));

                std::vector<uint8_t> rgba1; int w1 = 0, h1 = 0;
                std::vector<uint32_t> picks1; int pw1 = 0, ph1 = 0;
                CHECK(srv.GetRenderer()->Device()->ReadbackColorRGBA8(rgba1, w1, h1) && w1 == 1920 && h1 == 1080);
                CHECK(srv.GetRenderer()->Device()->ReadbackActorPickIds(picks1, pw1, ph1) && pw1 == 1920 && ph1 == 1080);
                const DiskStats106 st1 = MeasureCentralDisk106(rgba1, w1, h1, picks1, pw1, ph1, 960, 540, 439);
                std::printf("  [Issue106 MCP order=0 %s] disk=%u blue=%u unique_ids=%u dom_id=%u min_id_px=%u\n",
                            C.label, st1.disk_pixels, st1.blue_breakthrough, st1.unique_pick_ids,
                            st1.dominant_pick_id, st1.minority_pick_count);
                CHECK_EQ(st1.disk_pixels, 605377u);
                CHECK_EQ(st1.blue_breakthrough, 0u);
                CHECK(st1.red_pixels > 550000u);
                CHECK_EQ(st1.unique_pick_ids, 1u);
                CHECK_EQ(st1.dominant_pick_id, outer_pick_id);
                CHECK_EQ(st1.minority_pick_count, 0u);
            } else {
                // Reverse spawn order: spawn inner blue sphere FIRST, then outer red sphere SECOND
                auto si = CallMcp106(srv, req_id++, "actor_spawn", inner_args);
                CHECK(si && si->GetBoolField(TEXT("ok")));
                inner_id = si->GetStringField(TEXT("actor_id")).Std();

                auto so = CallMcp106(srv, req_id++, "actor_spawn", outer_args);
                CHECK(so && so->GetBoolField(TEXT("ok")));
                outer_id = so->GetStringField(TEXT("actor_id")).Std();

                auto b1 = CallMcp106(srv, req_id++, "render_hardware_benchmark",
                                     "{\"warmup_frames\":3,\"measured_frames\":6,\"width\":1920,\"height\":1080}");
                CHECK(b1 && b1->GetBoolField(TEXT("ok")));
                const std::string p1 = (tmp_dir / (std::string("both_order1_") + C.label + ".png")).string();
                auto c1 = CallMcp106(srv, req_id++, "render_frame_and_capture",
                                     "{\"width\":1920,\"height\":1080,\"output_path\":\"" + p1 + "\"}");
                CHECK(c1 && c1->GetBoolField(TEXT("ok")));

                std::vector<uint8_t> rgba1; int w1 = 0, h1 = 0;
                std::vector<uint32_t> picks1; int pw1 = 0, ph1 = 0;
                CHECK(srv.GetRenderer()->Device()->ReadbackColorRGBA8(rgba1, w1, h1) && w1 == 1920 && h1 == 1080);
                CHECK(srv.GetRenderer()->Device()->ReadbackActorPickIds(picks1, pw1, ph1) && pw1 == 1920 && ph1 == 1080);
                const DiskStats106 st1 = MeasureCentralDisk106(rgba1, w1, h1, picks1, pw1, ph1, 960, 540, 439);
                std::printf("  [Issue106 MCP order=1 %s] disk=%u blue=%u unique_ids=%u dom_id=%u min_id_px=%u\n",
                            C.label, st1.disk_pixels, st1.blue_breakthrough, st1.unique_pick_ids,
                            st1.dominant_pick_id, st1.minority_pick_count);
                CHECK_EQ(st1.disk_pixels, 605377u);
                CHECK_EQ(st1.blue_breakthrough, 0u);
                CHECK(st1.red_pixels > 550000u);
                CHECK_EQ(st1.unique_pick_ids, 1u);
                CHECK(st1.dominant_pick_id != 0u);
                CHECK_EQ(st1.minority_pick_count, 0u);
            }

            // Destroy pair before next center
            if (!outer_id.empty()) CallMcp106(srv, req_id++, "actor_destroy", "{\"actor_id\":\"" + outer_id + "\"}");
            if (!inner_id.empty()) CallMcp106(srv, req_id++, "actor_destroy", "{\"actor_id\":\"" + inner_id + "\"}");
        }
    }

    fs::remove_all(tmp_dir, ec);
}

OOO_TEST(Issue106_TranslatedMovingCameraSkinnedInsertInstancesAndVisBuf) {
    const auto cap = ProbeMetalDeviceCapabilities();
    if (!cap.available || cap.is_paravirtual || !cap.supports_metal3) {
        return;
    }

    const int W = 640, H = 360;
    const float aspect = static_cast<float>(W) / static_cast<float>(H);
    const int cx = W / 2, cy = H / 2;
    const int disk_r = 130; // well inside the 13-deg sphere interior at 640x360

    std::vector<GpuVertex> outer_v, inner_v;
    std::vector<uint32_t> outer_i, inner_i;
    std::vector<GpuSkinVertex> outer_sv, inner_sv;
    FVioMeshletMesh outer_mm, inner_mm;
    BuildSphereMesh106(4.50f, 32, 48, outer_v, outer_i, &outer_sv, &outer_mm);
    BuildSphereMesh106(4.48f, 32, 48, inner_v, inner_i, &inner_sv, &inner_mm);

    auto dev = CreateMetalRHIDevice();
    CHECK(dev && dev->Initialize(W, H, true, nullptr));

    const Uuid7 outer_mesh = Uuid7::New();
    const Uuid7 inner_mesh = Uuid7::New();
    const Uuid7 outer_skin_asset = Uuid7::New();
    const Uuid7 inner_skin_asset = Uuid7::New();
    const Uuid7 outer_skin_inst = Uuid7::New();
    const Uuid7 inner_skin_inst = Uuid7::New();

    CHECK(dev->UploadStaticMesh(outer_mesh, outer_v.data(), static_cast<uint32_t>(outer_v.size()),
                                outer_i.data(), static_cast<uint32_t>(outer_i.size()), 1u));
    CHECK(dev->UploadStaticMesh(inner_mesh, inner_v.data(), static_cast<uint32_t>(inner_v.size()),
                                inner_i.data(), static_cast<uint32_t>(inner_i.size()), 1u));
    CHECK(dev->UploadMeshletMesh(outer_mesh, outer_mm));
    CHECK(dev->UploadMeshletMesh(inner_mesh, inner_mm));
    CHECK(dev->UploadSkinnedAsset(outer_skin_asset, outer_sv.data(), static_cast<uint32_t>(outer_sv.size()),
                                  outer_i.data(), static_cast<uint32_t>(outer_i.size())));
    CHECK(dev->UploadSkinnedAsset(inner_skin_asset, inner_sv.data(), static_cast<uint32_t>(inner_sv.size()),
                                  inner_i.data(), static_cast<uint32_t>(inner_i.size())));

    auto makeDraw = [](const Uuid7& mid, const FTransform& xf, const FTransform& prev_xf,
                       float r, float g, float b, uint32_t pick_id, uint32_t icnt) {
        RenderDrawItem d{};
        d.mesh_id = mid;
        d.meshlet_id = mid;
        d.uniforms.model = MakeModelMatrix(xf);
        d.prev_model = MakeModelMatrix(prev_xf);
        d.has_prev_model = true;
        d.uniforms.base_color[0] = r;
        d.uniforms.base_color[1] = g;
        d.uniforms.base_color[2] = b;
        d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = 0.8f;
        d.uniforms.material_params[1] = 0.0f;
        d.index_count = icnt;
        d.actor_pick_id = pick_id;
        d.bound_origin[0] = static_cast<float>(xf.GetTranslation().X);
        d.bound_origin[1] = static_cast<float>(xf.GetTranslation().Y);
        d.bound_origin[2] = static_cast<float>(xf.GetTranslation().Z);
        d.bound_radius = 6.0f;
        return d;
    };

    const FVector C_neg(-27500.0, 53400.0, 1034.0);
    const FVector C_pos(72000.0, -50000.0, 410.0);
    const FVector base_off(33.0, 57.0, 11.0);

    // ------------------------------------------------------------------------
    // 1. Translated Moving Camera (with TAA + Halton jitter) + Camera Cut Reset
    // ------------------------------------------------------------------------
    {
        dev->SetVisibilityBufferEnabled(false);
        GpuMat4 prev_vp{};
        GpuMat4 prev_proj{};
        FVector prev_eye = C_neg - base_off;
        bool has_prev = false;

        const FVector cam_path[5] = {
            C_neg - FVector(33.0, 57.0, 11.0),
            C_neg - FVector(31.2, 58.1, 10.4),
            C_neg - FVector(29.5, 59.0,  9.8),
            C_neg - FVector(34.7, 55.6, 12.1),
            C_pos - FVector(33.0, 57.0, 11.0) // Camera cut jump to C_pos!
        };
        const FVector target_path[5] = {C_neg, C_neg, C_neg, C_neg, C_pos};

        for (int fi = 0; fi < 5; ++fi) {
            const bool is_cut = (!has_prev) || ((cam_path[fi] - prev_eye).SizeSquared() > 250000.0);
            const FVector cur_C = target_path[fi];
            const float jx = is_cut ? 0.0f : (((fi & 1) ? 0.25f : -0.25f) / static_cast<float>(W));
            const float jy = is_cut ? 0.0f : (((fi & 2) ? 0.25f : -0.25f) / static_cast<float>(H));
            GpuFrameConstants frame = MakeCameraFrame106(
                cam_path[fi], cur_C, 13.0f, aspect,
                is_cut ? cam_path[fi] : prev_eye,
                is_cut ? nullptr : &prev_vp,
                is_cut ? nullptr : &prev_proj,
                /*aaa_flags=*/8u, is_cut ? 0.0f : 0.78f, jx, jy);

            std::vector<RenderDrawItem> draws = {
                makeDraw(inner_mesh, FTransform(cur_C), FTransform(cur_C), 0.003f, 0.035f, 1.0f, 202u, static_cast<uint32_t>(inner_i.size())),
                makeDraw(outer_mesh, FTransform(cur_C), FTransform(cur_C), 1.0f, 0.017f, 0.009f, 101u, static_cast<uint32_t>(outer_i.size()))
            };
            CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
            std::vector<uint8_t> rgba; int rw = 0, rh = 0;
            std::vector<uint32_t> picks; int pw = 0, ph = 0;
            CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh) && rw == W && rh == H);
            CHECK(dev->ReadbackActorPickIds(picks, pw, ph) && pw == W && ph == H);
            const DiskStats106 st = MeasureCentralDisk106(rgba, rw, rh, picks, pw, ph, cx, cy, disk_r);
            CHECK(st.disk_pixels > 50000u);
            CHECK_EQ(st.blue_breakthrough, 0u);
            CHECK(st.red_pixels > st.disk_pixels * 9u / 10u);
            CHECK_EQ(st.unique_pick_ids, 1u);
            CHECK_EQ(st.dominant_pick_id, 101u);

            prev_vp = frame.view_proj;
            prev_proj = MakePerspectiveMatrixZUp(13.0f, aspect, 2.0f, 250000.0f);
            prev_eye = cam_path[fi];
            has_prev = true;
        }
    }

    // ------------------------------------------------------------------------
    // 2. Close GPU-Skinned Insert (concentric animated skinned shells at C_neg)
    // ------------------------------------------------------------------------
    {
        dev->SetVisibilityBufferEnabled(false);
        GpuMat4 prev_vp{};
        GpuMat4 prev_proj{};
        FVector prev_eye = C_neg - base_off;

        for (int fi = 0; fi < 3; ++fi) {
            const FVector eye = C_neg - FVector(33.0 - fi * 0.8, 57.0 + fi * 0.6, 11.0);
            const bool is_cut = (fi == 0);
            GpuFrameConstants frame = MakeCameraFrame106(
                eye, C_neg, 13.0f, aspect,
                is_cut ? eye : prev_eye,
                is_cut ? nullptr : &prev_vp,
                is_cut ? nullptr : &prev_proj,
                0u, 0.0f);

            // Animated rotation bone matrix applied identically to both concentric skinned shells
            const FTransform bone_xf(FRotator(0.0, 12.0 * fi, 0.0), FVector(0.0, 0.0, 0.0), FVector::OneVector);
            const FTransform prev_bone_xf(FRotator(0.0, 12.0 * std::max(0, fi - 1), 0.0), FVector(0.0, 0.0, 0.0), FVector::OneVector);
            const GpuMat4 bone_mat = MakeModelMatrix(bone_xf);
            const GpuMat4 prev_bone_mat = MakeModelMatrix(prev_bone_xf);
            std::vector<GpuSkinDispatchItem> skins(2);
            skins[0].asset_id = inner_skin_asset;
            skins[0].instance_mesh_id = inner_skin_inst;
            skins[0].vertex_count = static_cast<uint32_t>(inner_sv.size());
            skins[0].bone_matrices = &bone_mat;
            skins[0].prev_bone_matrices = &prev_bone_mat;
            skins[0].bone_count = 1u;
            skins[1].asset_id = outer_skin_asset;
            skins[1].instance_mesh_id = outer_skin_inst;
            skins[1].vertex_count = static_cast<uint32_t>(outer_sv.size());
            skins[1].bone_matrices = &bone_mat;
            skins[1].prev_bone_matrices = &prev_bone_mat;
            skins[1].bone_count = 1u;

            std::vector<RenderDrawItem> draws = {
                makeDraw(inner_skin_inst, FTransform(C_neg), FTransform(C_neg), 0.003f, 0.035f, 1.0f, 402u, static_cast<uint32_t>(inner_i.size())),
                makeDraw(outer_skin_inst, FTransform(C_neg), FTransform(C_neg), 1.0f, 0.017f, 0.009f, 301u, static_cast<uint32_t>(outer_i.size()))
            };
            CHECK(dev->RenderFrameAAA(frame, skins, draws, {}, {}, nullptr));
            std::vector<uint8_t> rgba; int rw = 0, rh = 0;
            std::vector<uint32_t> picks; int pw = 0, ph = 0;
            CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
            CHECK(dev->ReadbackActorPickIds(picks, pw, ph));
            const DiskStats106 st = MeasureCentralDisk106(rgba, rw, rh, picks, pw, ph, cx, cy, disk_r);
            CHECK_EQ(st.blue_breakthrough, 0u);
            CHECK(st.red_pixels > st.disk_pixels * 9u / 10u);
            CHECK_EQ(st.unique_pick_ids, 1u);
            CHECK_EQ(st.dominant_pick_id, 301u);

            prev_vp = frame.view_proj;
            prev_proj = MakePerspectiveMatrixZUp(13.0f, aspect, 2.0f, 250000.0f);
            prev_eye = eye;
        }
    }

    // ------------------------------------------------------------------------
    // 3. Hardware Instances (instance_models at C_neg and C_pos)
    // ------------------------------------------------------------------------
    {
        dev->SetVisibilityBufferEnabled(false);
        const GpuMat4 inst_mats[2] = {MakeModelMatrix(FTransform(C_neg)), MakeModelMatrix(FTransform(C_pos))};
        for (int ci = 0; ci < 2; ++ci) {
            const FVector cur_C = (ci == 0) ? C_neg : C_pos;
            const FVector eye = cur_C - base_off;
            GpuFrameConstants frame = MakeCameraFrame106(eye, cur_C, 13.0f, aspect, eye, nullptr, nullptr, 0u, 0.0f);

            RenderDrawItem d_in = makeDraw(inner_mesh, FTransform(cur_C), FTransform(cur_C),
                                           0.003f, 0.035f, 1.0f, 602u, static_cast<uint32_t>(inner_i.size()));
            d_in.instance_models = inst_mats;
            d_in.instance_count = 2u;

            RenderDrawItem d_out = makeDraw(outer_mesh, FTransform(cur_C), FTransform(cur_C),
                                            1.0f, 0.017f, 0.009f, 501u, static_cast<uint32_t>(outer_i.size()));
            d_out.instance_models = inst_mats;
            d_out.instance_count = 2u;

            std::vector<RenderDrawItem> draws = {d_in, d_out};
            CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
            std::vector<uint8_t> rgba; int rw = 0, rh = 0;
            std::vector<uint32_t> picks; int pw = 0, ph = 0;
            CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
            CHECK(dev->ReadbackActorPickIds(picks, pw, ph));
            const DiskStats106 st = MeasureCentralDisk106(rgba, rw, rh, picks, pw, ph, cx, cy, disk_r);
            CHECK_EQ(st.blue_breakthrough, 0u);
            CHECK(st.red_pixels > st.disk_pixels * 9u / 10u);
            CHECK_EQ(st.unique_pick_ids, 1u);
            CHECK_EQ(st.dominant_pick_id, 501u);
        }
    }

    // ------------------------------------------------------------------------
    // 4. Visibility Buffer Path (r.VioVisBuf = 1) at translated world offset
    // ------------------------------------------------------------------------
    {
        dev->SetVisibilityBufferEnabled(true);
        const FVector eye = C_neg - base_off;
        GpuFrameConstants frame = MakeCameraFrame106(eye, C_neg, 13.0f, aspect, eye, nullptr, nullptr, 0u, 0.0f);
        std::vector<RenderDrawItem> draws = {
            makeDraw(inner_mesh, FTransform(C_neg), FTransform(C_neg), 0.003f, 0.035f, 1.0f, 802u, static_cast<uint32_t>(inner_i.size())),
            makeDraw(outer_mesh, FTransform(C_neg), FTransform(C_neg), 1.0f, 0.017f, 0.009f, 701u, static_cast<uint32_t>(outer_i.size()))
        };
        // Render 2 frames so GPU VisBuf stats latch cleanly
        CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
        CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
        std::vector<uint8_t> rgba; int rw = 0, rh = 0;
        std::vector<uint32_t> picks; int pw = 0, ph = 0;
        CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
        CHECK(dev->ReadbackActorPickIds(picks, pw, ph));
        const DiskStats106 st = MeasureCentralDisk106(rgba, rw, rh, picks, pw, ph, cx, cy, disk_r);
        const GpuVisBufStats vb = dev->LastVisBufStats();
        std::printf("  [Issue106 VisBuf C_neg] shaded_px=%u blue=%u unique_ids=%u dom_id=%u\n",
                    vb.visbuf_pixels_shaded, st.blue_breakthrough, st.unique_pick_ids, st.dominant_pick_id);
        CHECK(vb.visbuf_pixels_shaded > 0u);
        CHECK_EQ(st.blue_breakthrough, 0u);
        CHECK(st.red_pixels > st.disk_pixels * 9u / 10u);
        CHECK_EQ(st.unique_pick_ids, 1u);
        CHECK_EQ(st.dominant_pick_id, 701u);
        dev->SetVisibilityBufferEnabled(false);
    }

    dev->Shutdown();
}
#endif
