#include "ooo/renderer.h"
#include "ooo/rhi_metal.h"
#include "ooo/rhi_dx12.h"
#include "ooo/rhi_cuda.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/vio_font.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/vio_framework_ext.h"
#include "ooo/vio_groom.h"
#include "ooo/vio_sim_ext.h"
#include "ooo/vio_particles.h"
#include "ooo/audio.h"
#include "ooo/material_compiler.h"
#include "ooo/vio_virtual_texture.h"
#include "ooo/vio_texture_stream.h"
#include "ooo/vio_anim_ext.h"
#include "ooo/job_system.h"
#include "ooo/texture_decode.h"
#include "ooo/ddc.h"
#include "ooo/uasset_reader.h"
#include "ooo/telemetry.h"
#include "ue/Engine/Engine.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Camera/CameraComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Components/InstancedStaticMeshComponent.h"
#include "ue/Components/PoseableMeshComponent.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/LightPostExt.h"
#include "ue/Components/DecalComponent.h"
#include "ue/Components/LandscapeComponent.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/GameFramework/GameplayFrameworkExt.h"
#include "ue/ProceduralMeshComponent.h"
#include "ooo/vio_dynamic_mesh.h"
#include "ue/UI/UserWidget.h"
#include "ue/UnrealClient.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <zlib.h>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#endif

namespace ooo {

// ============================================================================
// Shared Column-Major 4x4 Matrix Math (LH Z-up -> Clip space [0..1] Z)
// ============================================================================
GpuMat4 MakeModelMatrix(const FTransform& xf) {
    const FVector& s = xf.Scale3D;
    const FVector& t = xf.Translation;
    double qx = xf.Rotation.X;
    double qy = xf.Rotation.Y;
    double qz = xf.Rotation.Z;
    double qw = xf.Rotation.W;
    const double len2 = qx * qx + qy * qy + qz * qz + qw * qw;
    if (len2 > 1e-16) {
        if (std::fabs(len2 - 1.0) > 1e-6) {
            const double inv_len = 1.0 / std::sqrt(len2);
            qx *= inv_len;
            qy *= inv_len;
            qz *= inv_len;
            qw *= inv_len;
        }
    } else {
        qx = 0.0; qy = 0.0; qz = 0.0; qw = 1.0;
    }

    const double xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const double xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const double wx = qw * qx, wy = qw * qy, wz = qw * qz;

    GpuMat4 M{};
    M.m[0]  = static_cast<float>((1.0 - 2.0 * (yy + zz)) * s.X);
    M.m[1]  = static_cast<float>(2.0 * (xy + wz) * s.X);
    M.m[2]  = static_cast<float>(2.0 * (xz - wy) * s.X);
    M.m[3]  = 0.f;
    M.m[4]  = static_cast<float>(2.0 * (xy - wz) * s.Y);
    M.m[5]  = static_cast<float>((1.0 - 2.0 * (xx + zz)) * s.Y);
    M.m[6]  = static_cast<float>(2.0 * (yz + wx) * s.Y);
    M.m[7]  = 0.f;
    M.m[8]  = static_cast<float>(2.0 * (xz + wy) * s.Z);
    M.m[9]  = static_cast<float>(2.0 * (yz - wx) * s.Z);
    M.m[10] = static_cast<float>((1.0 - 2.0 * (xx + yy)) * s.Z);
    M.m[11] = 0.f;
    M.m[12] = static_cast<float>(t.X);
    M.m[13] = static_cast<float>(t.Y);
    M.m[14] = static_cast<float>(t.Z);
    M.m[15] = 1.f;
    return M;
}

GpuMat4 MakeViewMatrixZUp(const FVector& eye, const FRotator& rot) {
    // Camera axes: Forward=+X, Right=+Y, Up=+Z
    // Map to view space: vx = Right, vy = Up, vz = Forward (+depth into screen)
    const FQuat q = rot.Quaternion();
    const FVector fwd = q.RotateVector(FVector::ForwardVector).GetSafeNormal();
    const FVector right = q.RotateVector(FVector::RightVector).GetSafeNormal();
    const FVector up = q.RotateVector(FVector::UpVector).GetSafeNormal();

    GpuMat4 V{};
    V.m[0]  = static_cast<float>(right.X); V.m[4]  = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z);  V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1]  = static_cast<float>(up.X);    V.m[5]  = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);     V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2]  = static_cast<float>(fwd.X);   V.m[6]  = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);    V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[3]  = 0.f;                         V.m[7]  = 0.f;                         V.m[11] = 0.f;                          V.m[15] = 1.f;
    return V;
}

GpuMat4 MakePerspectiveMatrixZUp(float fov_deg, float aspect, float near_z, float far_z) {
    // Horizontal FOV -> NDC x[-1,1], y[-1,1], z[0,1] (forward = +z in view space)
    const float safe_fov_deg = ClampSafeHorizontalFovDeg(fov_deg);
    float half_hfov = safe_fov_deg * 0.5f * static_cast<float>(PI / 180.0);
    float sx = 1.f / std::max(1e-4f, std::tan(half_hfov));
    float sy = sx * std::max(0.1f, aspect);
    float sz = far_z / (far_z - near_z);
    float tz = -(near_z * far_z) / (far_z - near_z);
    GpuMat4 P{};
    P.m[0] = sx;
    P.m[5] = sy;
    P.m[10] = sz;
    P.m[11] = 1.f;
    P.m[14] = tz;
    return P;
}

GpuMat4 MakeOrthoMatrixZUp(float half_extent, float near_z, float far_z) {
    float inv_e = 1.f / std::max(1e-3f, half_extent);
    float inv_z = 1.f / std::max(1e-3f, far_z - near_z);
    GpuMat4 P{};
    P.m[0] = inv_e;
    P.m[5] = inv_e;
    P.m[10] = inv_z;
    P.m[14] = -near_z * inv_z;
    P.m[15] = 1.f;
    return P;
}

GpuMat4 MakeLookAtMatrixZUp(const FVector& eye, const FVector& target, const FVector& up) {
    const FVector fwd = (target - eye).GetSafeNormal();
    const FVector ref_up = (std::fabs(FVector::DotProduct(fwd, up)) > 0.99) ? FVector(0.0, 1.0, 0.0) : up;
    const FVector right = FVector::CrossProduct(ref_up, fwd).GetSafeNormal();
    const FVector true_up = FVector::CrossProduct(fwd, right).GetSafeNormal();

    GpuMat4 V{};
    V.m[0]  = static_cast<float>(right.X);   V.m[4]  = static_cast<float>(right.Y);   V.m[8]  = static_cast<float>(right.Z);   V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1]  = static_cast<float>(true_up.X); V.m[5]  = static_cast<float>(true_up.Y); V.m[9]  = static_cast<float>(true_up.Z); V.m[13] = static_cast<float>(-FVector::DotProduct(true_up, eye));
    V.m[2]  = static_cast<float>(fwd.X);     V.m[6]  = static_cast<float>(fwd.Y);     V.m[10] = static_cast<float>(fwd.Z);     V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[3]  = 0.f;                           V.m[7]  = 0.f;                           V.m[11] = 0.f;                           V.m[15] = 1.f;
    return V;
}

GpuMat4 MultiplyMat4(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.f;
            for (int k = 0; k < 4; ++k) sum += a.m[k * 4 + row] * b.m[col * 4 + k];
            r.m[col * 4 + row] = sum;
        }
    }
    return r;
}

GpuMat4 InvertMat4(const GpuMat4& m) {
    double a[16];
    for (int i = 0; i < 16; ++i) a[i] = static_cast<double>(m.m[i]);
    double inv[16];
    inv[0] = a[5]*a[10]*a[15] - a[5]*a[11]*a[14] - a[9]*a[6]*a[15] + a[9]*a[7]*a[14] + a[13]*a[6]*a[11] - a[13]*a[7]*a[10];
    inv[4] = -a[4]*a[10]*a[15] + a[4]*a[11]*a[14] + a[8]*a[6]*a[15] - a[8]*a[7]*a[14] - a[12]*a[6]*a[11] + a[12]*a[7]*a[10];
    inv[8] = a[4]*a[9]*a[15] - a[4]*a[11]*a[13] - a[8]*a[5]*a[15] + a[8]*a[7]*a[13] + a[12]*a[5]*a[11] - a[12]*a[7]*a[9];
    inv[12] = -a[4]*a[9]*a[14] + a[4]*a[10]*a[13] + a[8]*a[5]*a[14] - a[8]*a[6]*a[13] - a[12]*a[5]*a[10] + a[12]*a[6]*a[9];
    inv[1] = -a[1]*a[10]*a[15] + a[1]*a[11]*a[14] + a[9]*a[2]*a[15] - a[9]*a[3]*a[14] - a[13]*a[2]*a[11] + a[13]*a[3]*a[10];
    inv[5] = a[0]*a[10]*a[15] - a[0]*a[11]*a[14] - a[8]*a[2]*a[15] + a[8]*a[3]*a[14] + a[12]*a[2]*a[11] - a[12]*a[3]*a[10];
    inv[9] = -a[0]*a[9]*a[15] + a[0]*a[11]*a[13] + a[8]*a[1]*a[15] - a[8]*a[3]*a[13] - a[12]*a[1]*a[11] + a[12]*a[3]*a[9];
    inv[13] = a[0]*a[9]*a[14] - a[0]*a[10]*a[13] - a[8]*a[1]*a[14] + a[8]*a[2]*a[13] + a[12]*a[1]*a[10] - a[12]*a[2]*a[9];
    inv[2] = a[1]*a[6]*a[15] - a[1]*a[7]*a[14] - a[5]*a[2]*a[15] + a[5]*a[3]*a[14] + a[13]*a[2]*a[7] - a[13]*a[3]*a[6];
    inv[6] = -a[0]*a[6]*a[15] + a[0]*a[7]*a[14] + a[4]*a[2]*a[15] - a[4]*a[3]*a[14] - a[12]*a[2]*a[7] + a[12]*a[3]*a[6];
    inv[10] = a[0]*a[5]*a[15] - a[0]*a[7]*a[13] - a[4]*a[1]*a[15] + a[4]*a[3]*a[13] + a[12]*a[1]*a[7] - a[12]*a[3]*a[5];
    inv[14] = -a[0]*a[5]*a[14] + a[0]*a[6]*a[13] + a[4]*a[1]*a[14] - a[4]*a[2]*a[13] - a[12]*a[1]*a[6] + a[12]*a[2]*a[5];
    inv[3] = -a[1]*a[6]*a[11] + a[1]*a[7]*a[10] + a[5]*a[2]*a[11] - a[5]*a[3]*a[10] - a[9]*a[2]*a[7] + a[9]*a[3]*a[6];
    inv[7] = a[0]*a[6]*a[11] - a[0]*a[7]*a[10] - a[4]*a[2]*a[11] + a[4]*a[3]*a[10] + a[8]*a[2]*a[7] - a[8]*a[3]*a[6];
    inv[11] = -a[0]*a[5]*a[11] + a[0]*a[7]*a[9] + a[4]*a[1]*a[11] - a[4]*a[3]*a[9] - a[8]*a[1]*a[7] + a[8]*a[3]*a[5];
    inv[15] = a[0]*a[5]*a[10] - a[0]*a[6]*a[9] - a[4]*a[1]*a[10] + a[4]*a[2]*a[9] + a[8]*a[1]*a[6] - a[8]*a[2]*a[5];

    double det = a[0]*inv[0] + a[1]*inv[4] + a[2]*inv[8] + a[3]*inv[12];
    GpuMat4 out{};
    if (std::fabs(det) < 1e-18) {
        out.m[0] = out.m[5] = out.m[10] = out.m[15] = 1.f;
        return out;
    }
    double inv_det = 1.0 / det;
    for (int i = 0; i < 16; ++i) out.m[i] = static_cast<float>(inv[i] * inv_det);
    return out;
}

void CpuReferenceSkinAndMorph(const GpuSkinVertex* in_verts, uint32_t vertex_count,
                              const GpuMat4* bone_matrices, uint32_t bone_count,
                              const GpuMorphDelta* morph_deltas, uint32_t morph_delta_count,
                              GpuVertex* out_verts) {
    for (uint32_t vid = 0; vid < vertex_count; ++vid) {
        const auto& sv = in_verts[vid];
        float p[3] = {sv.pos[0], sv.pos[1], sv.pos[2]};
        float n[3] = {UnpackSNorm16(sv.normal[0]), UnpackSNorm16(sv.normal[1]), UnpackSNorm16(sv.normal[2])};
        float n0len = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
        float n0[3] = {n0len > 1e-7f ? n[0] / n0len : 0.f, n0len > 1e-7f ? n[1] / n0len : 0.f, n0len > 1e-7f ? n[2] / n0len : 1.f};
        float tan_v[3] = {0.f, 0.f, 0.f};
        float tan_s = 0.f;
        const bool has_tan = UnpackTangentAngleSNorm16(n0[0], n0[1], n0[2], sv.normal[3], tan_v[0], tan_v[1], tan_v[2], tan_s);

        for (uint32_t i = 0; i < morph_delta_count; ++i) {
            if (morph_deltas[i].source_vertex_id == sv.source_vertex_id) {
                float w = morph_deltas[i].weight;
                p[0] += morph_deltas[i].pos_delta[0] * w;
                p[1] += morph_deltas[i].pos_delta[1] * w;
                p[2] += morph_deltas[i].pos_delta[2] * w;
                n[0] += morph_deltas[i].norm_delta[0] * w;
                n[1] += morph_deltas[i].norm_delta[1] * w;
                n[2] += morph_deltas[i].norm_delta[2] * w;
            }
        }

        float sp[3] = {0, 0, 0}, sn[3] = {0, 0, 0}, st[3] = {0, 0, 0}, tw = 0.f;
        for (int k = 0; k < 8; ++k) {
            float w = static_cast<float>(sv.bone_weights[k]) * (1.f / 255.f);
            if (w <= 0.f) continue;
            uint32_t bi = sv.bone_indices[k];
            if (bi < bone_count) {
                const auto& m = bone_matrices[bi].m;
                sp[0] += (m[0]*p[0] + m[4]*p[1] + m[8]*p[2] + m[12]) * w;
                sp[1] += (m[1]*p[0] + m[5]*p[1] + m[9]*p[2] + m[13]) * w;
                sp[2] += (m[2]*p[0] + m[6]*p[1] + m[10]*p[2] + m[14]) * w;
                sn[0] += (m[0]*n[0] + m[4]*n[1] + m[8]*n[2]) * w;
                sn[1] += (m[1]*n[0] + m[5]*n[1] + m[9]*n[2]) * w;
                sn[2] += (m[2]*n[0] + m[6]*n[1] + m[10]*n[2]) * w;
                if (has_tan) {
                    st[0] += (m[0]*tan_v[0] + m[4]*tan_v[1] + m[8]*tan_v[2]) * w;
                    st[1] += (m[1]*tan_v[0] + m[5]*tan_v[1] + m[9]*tan_v[2]) * w;
                    st[2] += (m[2]*tan_v[0] + m[6]*tan_v[1] + m[10]*tan_v[2]) * w;
                }
                tw += w;
            }
        }
        if (tw > 1e-5f) {
            float inv = 1.f / tw;
            p[0] = sp[0] * inv; p[1] = sp[1] * inv; p[2] = sp[2] * inv;
            n[0] = sn[0] * inv; n[1] = sn[1] * inv; n[2] = sn[2] * inv;
            if (has_tan) { tan_v[0] = st[0] * inv; tan_v[1] = st[1] * inv; tan_v[2] = st[2] * inv; }
        }
        float nlen = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
        if (nlen > 1e-7f) { n[0] /= nlen; n[1] /= nlen; n[2] /= nlen; }

        GpuVertex ov{};
        ov.pos[0] = p[0]; ov.pos[1] = p[1]; ov.pos[2] = p[2]; ov.u = sv.u;
        ov.normal[0] = PackSNorm16(n[0]);
        ov.normal[1] = PackSNorm16(n[1]);
        ov.normal[2] = PackSNorm16(n[2]);
        ov.normal[3] = has_tan ? PackTangentAngleSNorm16(n[0], n[1], n[2], tan_v[0], tan_v[1], tan_v[2], tan_s) : 0;
        ov.v = sv.v;
        std::memcpy(ov.color, sv.color, 4);
        out_verts[vid] = ov;
    }
}

// ============================================================================
// Renderer — Zero Duplicate CPU Buffers, 6-Plane Frustum Culling, Batched GPU Skinning
// ============================================================================
namespace {

struct FrustumPlane {
    float nx, ny, nz, d;
};

static void ExtractFrustumPlanes(const GpuMat4& vp, FrustumPlane out[6]) {
    auto row = [&](int r, float& x, float& y, float& z, float& w) {
        x = vp.m[0 * 4 + r];
        y = vp.m[1 * 4 + r];
        z = vp.m[2 * 4 + r];
        w = vp.m[3 * 4 + r];
    };
    float r0x, r0y, r0z, r0w; row(0, r0x, r0y, r0z, r0w);
    float r1x, r1y, r1z, r1w; row(1, r1x, r1y, r1z, r1w);
    float r2x, r2y, r2z, r2w; row(2, r2x, r2y, r2z, r2w);
    float r3x, r3y, r3z, r3w; row(3, r3x, r3y, r3z, r3w);

    // Clip space: -w <= x <= w, -w <= y <= w, 0 <= z <= w
    out[0] = {r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w}; // Left
    out[1] = {r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w}; // Right
    out[2] = {r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w}; // Bottom
    out[3] = {r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w}; // Top
    out[4] = {r2x,       r2y,       r2z,       r2w};       // Near (z >= 0)
    out[5] = {r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w}; // Far  (z <= w)

    for (int i = 0; i < 6; ++i) {
        float len = std::sqrt(out[i].nx * out[i].nx + out[i].ny * out[i].ny + out[i].nz * out[i].nz);
        if (len > 1e-7f) {
            float inv = 1.f / len;
            out[i].nx *= inv; out[i].ny *= inv; out[i].nz *= inv; out[i].d *= inv;
        }
    }
}

static bool IsBoundsInFrustum(const FrustumPlane planes[6], const FBoxSphereBounds& b) {
    const float ox = static_cast<float>(b.Origin.X);
    const float oy = static_cast<float>(b.Origin.Y);
    const float oz = static_cast<float>(b.Origin.Z);
    const float ex = static_cast<float>(b.BoxExtent.X);
    const float ey = static_cast<float>(b.BoxExtent.Y);
    const float ez = static_cast<float>(b.BoxExtent.Z);
    for (int i = 0; i < 6; ++i) {
        const float d = planes[i].nx * ox + planes[i].ny * oy + planes[i].nz * oz + planes[i].d;
        const float r = std::fabs(planes[i].nx) * ex + std::fabs(planes[i].ny) * ey + std::fabs(planes[i].nz) * ez;
        if (d < -r) return false;
    }
    return true;
}

static FBoxSphereBounds TransformLocalBoxToBounds(const FBox& local, const FTransform& xf) {
    FBox wb;
    const double xs[2] = {local.Min.X, local.Max.X};
    const double ys[2] = {local.Min.Y, local.Max.Y};
    const double zs[2] = {local.Min.Z, local.Max.Z};
    for (int ix = 0; ix < 2; ++ix)
        for (int iy = 0; iy < 2; ++iy)
            for (int iz = 0; iz < 2; ++iz)
                wb += xf.TransformPosition(FVector(xs[ix], ys[iy], zs[iz]));
    return FBoxSphereBounds(wb);
}

static bool IsWaterMaterial(const UMaterialInterface* mat) {
    while (mat) {
        std::string n = mat->GetName().Std();
        for (char& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (n.find("water") != std::string::npos || n.find("river") != std::string::npos ||
            n.find("current") != std::string::npos || n.find("pond") != std::string::npos ||
            n.find("stream") != std::string::npos) {
            return true;
        }
        mat = mat->ParentMaterial;
    }
    return false;
}

static bool IsFoliageMaterial(const UMaterialInterface* mat) {
    while (mat) {
        if (mat->ExpressionGraph && mat->ExpressionGraph->shading_model == EMaterialShadingModel::Subsurface) {
            return true;
        }
        std::string n = mat->GetName().Std();
        for (char& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (n.find("leaves") != std::string::npos || n.find("leaf") != std::string::npos ||
            n.find("foliage") != std::string::npos || n.find("sedge") != std::string::npos ||
            n.find("sprig") != std::string::npos || n.find("bush") != std::string::npos ||
            n.find("fern") != std::string::npos || n.find("canopy") != std::string::npos ||
            n.find("culm") != std::string::npos || n.find("grass") != std::string::npos) {
            return true;
        }
        mat = mat->ParentMaterial;
    }
    return false;
}

static bool ShouldCompileCustomMaterialGraph(const UMaterialGraph& g) {
    if (!g.WorldPositionOffset.IsNil()) return true;
    if (g.shading_model != EMaterialShadingModel::DefaultLit) return true;
    for (const auto& node : g.nodes) {
        switch (node.kind) {
            case EMaterialExprKind::WorldTriplanarGrid:
            case EMaterialExprKind::Panner:
            case EMaterialExprKind::Time:
            case EMaterialExprKind::Fresnel:
            case EMaterialExprKind::WorldPosition:
            case EMaterialExprKind::Sin:
            case EMaterialExprKind::Cos:
            case EMaterialExprKind::CustomCode:
            case EMaterialExprKind::CollectionParameter:
            case EMaterialExprKind::ParallaxOcclusion:
            case EMaterialExprKind::StaticSwitchParam:
            case EMaterialExprKind::WorldAlignedTexture:
            case EMaterialExprKind::BlackBody:
            case EMaterialExprKind::Noise:
            case EMaterialExprKind::SphereMask:
            case EMaterialExprKind::SmoothStep:
            case EMaterialExprKind::Desaturation:
            case EMaterialExprKind::Rotator:
            case EMaterialExprKind::BumpOffset:
            case EMaterialExprKind::DepthFade:
            case EMaterialExprKind::If:
            case EMaterialExprKind::Switch:
            case EMaterialExprKind::LandscapeLayerBlend:
            case EMaterialExprKind::PerInstanceRandom:
            case EMaterialExprKind::VertexInterpolator:
            case EMaterialExprKind::MaterialAttributesPass:
            case EMaterialExprKind::RuntimeVirtualTextureSample:
            case EMaterialExprKind::ConstantBiasScale:
            case EMaterialExprKind::ObjectBounds:
            case EMaterialExprKind::RotateAboutAxis:
                return true;
            default:
                break;
        }
    }
    uint32_t tex_nodes = 0;
    for (const auto& node : g.nodes) {
        if (node.kind == EMaterialExprKind::TextureSample) {
            if (++tex_nodes >= 2u) return true;
        }
    }
    if (g.nodes.size() >= 2u && !g.BaseColor.IsNil()) {
        if (const FMaterialExprNode* bc = g.FindNode(g.BaseColor)) {
            switch (bc->kind) {
                case EMaterialExprKind::Lerp:
                case EMaterialExprKind::Multiply:
                case EMaterialExprKind::Add:
                case EMaterialExprKind::Subtract:
                case EMaterialExprKind::Divide:
                case EMaterialExprKind::Clamp:
                case EMaterialExprKind::OneMinus:
                case EMaterialExprKind::Saturate:
                case EMaterialExprKind::ComponentMask:
                case EMaterialExprKind::Power:
                case EMaterialExprKind::Min:
                case EMaterialExprKind::Max:
                case EMaterialExprKind::Abs:
                case EMaterialExprKind::Floor:
                case EMaterialExprKind::Frac:
                case EMaterialExprKind::Ceil:
                case EMaterialExprKind::Constant3:
                case EMaterialExprKind::VectorParam:
                    return true;
                default:
                    break;
            }
        }
    }
    return false;
}

// Only bind-pose skeleton transforms + optional coarse LOD section ranges cached on CPU (~4 KB per asset)
struct SkinnedRefPoseCache {
    std::vector<FTransform> ref_cs;
    std::vector<FTransform> ref_inv_cs;
    uint32_t vertex_count = 0;
    uint32_t index_count = 0;
};

struct ColdPrewarmEntry {
    Uuid7 mat_id;
    Uuid7 root_id;
    std::string source;
    std::vector<FCompiledTextureSlot> texture_slots;
    std::vector<FCompiledMaterialParamSlot> param_slots;
    bool translucent = false;
    bool pso_ok = false;
};

struct ReadyAsyncShader {
    Uuid7 mat_id;
    Uuid7 root_id;
    bool pso_ok = false;
    std::vector<FCompiledTextureSlot> texture_slots;
    std::vector<FCompiledMaterialParamSlot> param_slots;
};

struct AsyncMeshletJobInput {
    Uuid7 asset_id;           // UStaticMesh::ObjectId or procedural section key
    Uuid7 owner_component_id; // UProceduralMeshComponent::ObjectId for procedural meshes
    int32_t proc_section_index = -1;
    Uuid7 world_id;
    uint64_t world_epoch = 0;
    uint64_t revision = 0;
    uint64_t job_token = 0;
    bool is_procedural = false;
    bool is_multi_material = false;
    bool ddc_enabled = true;
    FVioMeshletBuildSettings settings{};

    // Immutable geometry snapshot (copied on render thread, or loaded from DDC/disk by worker if empty)
    std::vector<FVector3f> positions;
    std::vector<FVector3f> normals;
    std::vector<FVector2f> uvs;
    std::vector<FColor>    colors;
    std::vector<uint32_t>  indices;
    std::vector<VioMeshletMaterialSection> sections; // material_slot holds section_index (0..N-1)
    std::vector<uint32_t> section_mat_slots;         // maps section_index -> FMeshSectionRange::MaterialIndex

    // Optional immutable reload locators when CPU render streams were already released
    std::string ddc_mesh_key;
    std::string source_disk_path;

    std::shared_ptr<std::atomic<bool>> cancel_flag;
};

struct AsyncMeshletJobResult {
    Uuid7 asset_id;
    Uuid7 owner_component_id;
    int32_t proc_section_index = -1;
    Uuid7 world_id;
    uint64_t world_epoch = 0;
    uint64_t revision = 0;
    uint64_t job_token = 0;
    bool is_procedural = false;
    bool is_multi_material = false;
    bool ok = false;
    bool from_ddc = false;
    std::string ddc_key;
    FVioMeshletMesh single_mesh;
    struct MultiSlotMesh {
        uint32_t section_index = 0;
        uint32_t material_slot = 0;
        uint32_t first_index = 0;
        uint32_t index_count = 0;
        FVioMeshletMesh mesh;
    };
    std::vector<MultiSlotMesh> multi_slots;
};

struct ActiveAsyncMeshletJob {
    uint64_t revision = 0;
    uint64_t job_token = 0;
    uint64_t world_epoch = 0;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
};

struct PublishedMeshletState {
    uint64_t revision = 0;
    std::string ddc_key;
    bool failed = false;
};

struct MultiMatMeshletSlotEntry {
    uint32_t section_index = 0;
    uint32_t material_slot = 0;
    Uuid7    meshlet_id;
    uint32_t first_index = 0;
    uint32_t index_count = 0;
};

struct AsyncMeshletManager {
    mutable std::mutex mu;
    std::condition_variable cv;
    std::condition_variable idle_cv;
    std::vector<std::thread> workers;
    std::deque<AsyncMeshletJobInput> pending_queue;
    std::unordered_map<Uuid7, ActiveAsyncMeshletJob> active_jobs;
    std::deque<AsyncMeshletJobResult> ready_results;
    std::atomic<uint32_t> ready_count{0};
    std::unordered_set<Uuid7> scratch_live_static_meshes;
    std::unordered_set<Uuid7> scratch_live_proc_comps;
    size_t in_flight_workers = 0;
    uint64_t next_job_token = 1;
    uint64_t world_epoch = 1;
    bool stopping = false;
    std::atomic<uint64_t> published_count{0};
    std::atomic<uint64_t> cancelled_count{0};
};

// Issue #157: Cached IConsoleVariable* lookup slot (zero per-frame string/map hashing, 100% live CVar reads).
struct CachedCVarSlot {
    const TCHAR* name = nullptr;
    IConsoleVariable* ptr = nullptr;

    explicit CachedCVarSlot(const TCHAR* in_name) : name(in_name) {}

    inline IConsoleVariable* Resolve() {
        if (!ptr) ptr = IConsoleManager::Get().FindConsoleVariable(name);
        return ptr;
    }
    inline int GetInt(int fallback) {
        IConsoleVariable* cv = Resolve();
        return cv ? cv->GetInt() : fallback;
    }
    inline float GetFloat(float fallback) {
        IConsoleVariable* cv = Resolve();
        return cv ? cv->GetFloat() : fallback;
    }
    inline bool Enabled(int fallback = 1) {
        return GetInt(fallback) != 0;
    }
};

struct RendererCachedCVars {
    CachedCVarSlot max_ml_pub{TEXT("r.VioMeshlet.MaxPublicationsPerFrame")};
    CachedCVarSlot vio_taa{TEXT("r.VioTAA")};
    CachedCVarSlot screen_pct{TEXT("r.ScreenPercentage")};
    CachedCVarSlot metalfx{TEXT("r.MetalFX")};
    CachedCVarSlot metalfx_native_aa{TEXT("r.MetalFX.NativeAA")};
    CachedCVarSlot stream_pool_mb{TEXT("r.Streaming.PoolSizeMB")};
    CachedCVarSlot gpu_ts_counters{TEXT("r.GpuTimestampCounters")};
    CachedCVarSlot gpu_pass_prof{TEXT("r.GpuPassProfiling")};
    CachedCVarSlot rt_mode{TEXT("r.RayTracing")};
    CachedCVarSlot rt_quality{TEXT("r.RayTracing.Quality")};
    CachedCVarSlot rt_target_ms{TEXT("r.RayTracing.TargetFrameMs")};
    CachedCVarSlot rt_multibounce{TEXT("r.RayTracing.MultiBounce")};
    CachedCVarSlot rt_restir{TEXT("r.RayTracing.ReSTIR")};
    CachedCVarSlot rt_denoise{TEXT("r.RayTracing.Denoise")};
    CachedCVarSlot vsm_mode{TEXT("r.Shadow.Virtual")};
    CachedCVarSlot rt_sun_angle{TEXT("r.RayTracing.SoftShadows.SunAngleDeg")};
    CachedCVarSlot rt_soft_shadows{TEXT("r.RayTracing.SoftShadows")};
    CachedCVarSlot rt_restir_di{TEXT("r.RayTracing.ReSTIR.DI")};
    CachedCVarSlot gtao{TEXT("r.GTAO")};
    CachedCVarSlot vio_gi{TEXT("r.VioGI")};
    CachedCVarSlot bloom{TEXT("r.Bloom")};
    CachedCVarSlot vol_fog{TEXT("r.VolumetricFog")};
    CachedCVarSlot auto_exposure{TEXT("r.AutoExposure")};
    CachedCVarSlot vol_fog_froxels{TEXT("r.VolumetricFog.Froxels")};
    CachedCVarSlot vol_clouds{TEXT("r.VolumetricClouds")};
    CachedCVarSlot contact_shadows{TEXT("r.ContactShadows")};
    CachedCVarSlot specular_aa{TEXT("r.SpecularAA")};
    CachedCVarSlot shadow_enable{TEXT("r.Shadow.Enable")};
    CachedCVarSlot clustered_lights{TEXT("r.ClusteredLights")};
    CachedCVarSlot viogi_dyn_sdf{TEXT("r.VioGI.DynamicSDF")};
    CachedCVarSlot viogi_surf_cache{TEXT("r.VioGI.SurfaceCache")};
    CachedCVarSlot tex_gpu_compress{TEXT("r.Texture.GpuCompression")};
    CachedCVarSlot ddc_enable{TEXT("r.DDC.Enable")};
    CachedCVarSlot min_screen_px{TEXT("r.Primitive.MinScreenRadiusPx")};
    CachedCVarSlot vio_meshlet{TEXT("r.VioMeshlet")};
    CachedCVarSlot vio_meshlet_autobuild{TEXT("r.VioMeshlet.AutoBuild")};
    CachedCVarSlot vio_meshlet_autothresh{TEXT("r.VioMeshlet.AutoThresholdTris")};
    CachedCVarSlot rt_max_new_blas{TEXT("r.RayTracing.MaxNewBlasPerFrame")};
    CachedCVarSlot rt_max_new_blas_tris{TEXT("r.RayTracing.MaxNewBlasTrisPerFrame")};
    CachedCVarSlot rt_max_blas_ms{TEXT("r.RayTracing.MaxBlasBuildMs")};
    CachedCVarSlot rt_max_tlas_insts{TEXT("r.RayTracing.MaxTlasInstances")};
    CachedCVarSlot rt_max_blas_dist{TEXT("r.RayTracing.MaxBlasDistCm")};
    CachedCVarSlot vio_visbuf{TEXT("r.VioVisBuf")};
    CachedCVarSlot mip_streaming{TEXT("r.Streaming.MipStreaming")};
    CachedCVarSlot mip_bias{TEXT("r.Streaming.MipBias")};
    CachedCVarSlot stream_max_uploads{TEXT("r.Streaming.MaxUploadsPerFrame")};
};

// Issue #157: Compact open-addressed Uuid7 -> V hash table with backward-shift delete (zero per-node mallocs).
template <typename V>
class FlatUuid7Map {
public:
    size_t Size() const { return count_; }
    bool Empty() const { return count_ == 0u; }

    void Clear() {
        for (auto& sl : slots_) sl.occupied = false;
        count_ = 0u;
    }

    void Reserve(size_t expected) {
        size_t cap = 64u;
        const size_t min_cap = std::max<size_t>(expected * 2u + 16u, 64u);
        while (cap < min_cap) cap <<= 1u;
        if (cap > slots_.size()) Rehash(cap);
    }

    V* Find(const Uuid7& key) {
        if (count_ == 0u || slots_.empty()) return nullptr;
        const size_t mask = slots_.size() - 1u;
        size_t idx = static_cast<size_t>(key.Hash()) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) return &slots_[idx].val;
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }

    const V* Find(const Uuid7& key) const {
        if (count_ == 0u || slots_.empty()) return nullptr;
        const size_t mask = slots_.size() - 1u;
        size_t idx = static_cast<size_t>(key.Hash()) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) return &slots_[idx].val;
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }

    V& Upsert(const Uuid7& key, const V& val, bool* out_inserted = nullptr) {
        if (slots_.empty()) Rehash(256u);
        else if ((count_ + 1u) * 10u >= slots_.size() * 7u) Rehash(slots_.size() * 2u);
        const size_t mask = slots_.size() - 1u;
        size_t idx = static_cast<size_t>(key.Hash()) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) {
                slots_[idx].val = val;
                if (out_inserted) *out_inserted = false;
                return slots_[idx].val;
            }
            idx = (idx + 1u) & mask;
        }
        slots_[idx].key = key;
        slots_[idx].val = val;
        slots_[idx].occupied = true;
        ++count_;
        if (out_inserted) *out_inserted = true;
        return slots_[idx].val;
    }

    bool Erase(const Uuid7& key) {
        if (count_ == 0u || slots_.empty()) return false;
        const size_t mask = slots_.size() - 1u;
        size_t idx = static_cast<size_t>(key.Hash()) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) {
                size_t hole = idx;
                size_t cur = (hole + 1u) & mask;
                while (slots_[cur].occupied) {
                    const size_t ideal = static_cast<size_t>(slots_[cur].key.Hash()) & mask;
                    const size_t dist_cur = (cur - ideal) & mask;
                    const size_t dist_hole = (cur - hole) & mask;
                    if (dist_cur >= dist_hole) {
                        slots_[hole] = slots_[cur];
                        hole = cur;
                    }
                    cur = (cur + 1u) & mask;
                }
                slots_[hole].occupied = false;
                --count_;
                return true;
            }
            idx = (idx + 1u) & mask;
        }
        return false;
    }

private:
    struct Slot {
        Uuid7 key{};
        V val{};
        bool occupied = false;
    };

    void Rehash(size_t new_cap) {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(new_cap, Slot{});
        const size_t mask = new_cap - 1u;
        for (const auto& sl : old) {
            if (!sl.occupied) continue;
            size_t idx = static_cast<size_t>(sl.key.Hash()) & mask;
            while (slots_[idx].occupied) idx = (idx + 1u) & mask;
            slots_[idx] = sl;
        }
    }

    std::vector<Slot> slots_;
    size_t count_ = 0u;
};

// Issue #157: Per-frame deduplicated texture touch + mip-demand table (replaces 2,400+ per-draw mutex locks with ~100 unique calls).
struct FrameTexDemandEntry {
    Uuid7 id{};
    float max_projected_px = 0.0f;
    float max_prio = 0.0f;
    uint32_t gen = 0u;
    bool touched = false;
    bool has_demand = false;
};

class FrameTexDemandTable {
public:
    void Reset() {
        if (slots_.empty()) {
            slots_.assign(512u, FrameTexDemandEntry{});
            gen_ = 1u;
        } else {
            ++gen_;
            if (gen_ == 0u) {
                for (auto& sl : slots_) sl.gen = 0u;
                gen_ = 1u;
            }
        }
        active_indices_.clear();
    }

    inline void Touch(const Uuid7& id) {
        if (!id.IsValid()) return;
        FrameTexDemandEntry& e = FindOrInsert(id);
        e.touched = true;
    }

    inline void RecordDemand(const Uuid7& id, float projected_px, float prio) {
        if (!id.IsValid()) return;
        FrameTexDemandEntry& e = FindOrInsert(id);
        if (!e.has_demand) {
            e.has_demand = true;
            e.max_projected_px = projected_px;
            e.max_prio = prio;
        } else {
            if (projected_px > e.max_projected_px) e.max_projected_px = projected_px;
            if (prio > e.max_prio) e.max_prio = prio;
        }
    }

    const std::vector<uint32_t>& ActiveIndices() const { return active_indices_; }
    const FrameTexDemandEntry& EntryAt(uint32_t idx) const { return slots_[idx]; }

private:
    inline FrameTexDemandEntry& FindOrInsert(const Uuid7& id) {
        if ((active_indices_.size() + 1u) * 10u >= slots_.size() * 7u) {
            Grow();
        }
        const size_t mask = slots_.size() - 1u;
        size_t idx = static_cast<size_t>(id.Hash()) & mask;
        while (slots_[idx].gen == gen_) {
            if (slots_[idx].id == id) return slots_[idx];
            idx = (idx + 1u) & mask;
        }
        auto& sl = slots_[idx];
        sl.id = id;
        sl.max_projected_px = 0.0f;
        sl.max_prio = 0.0f;
        sl.gen = gen_;
        sl.touched = false;
        sl.has_demand = false;
        active_indices_.push_back(static_cast<uint32_t>(idx));
        return sl;
    }

    void Grow() {
        const uint32_t old_gen = gen_;
        std::vector<FrameTexDemandEntry> old = std::move(slots_);
        const size_t new_cap = std::max<size_t>(old.size() * 2u, 512u);
        slots_.assign(new_cap, FrameTexDemandEntry{});
        gen_ = 1u;
        active_indices_.clear();
        const size_t mask = new_cap - 1u;
        for (const auto& sl : old) {
            if (sl.gen != old_gen) continue;
            size_t idx = static_cast<size_t>(sl.id.Hash()) & mask;
            while (slots_[idx].gen == gen_) idx = (idx + 1u) & mask;
            slots_[idx] = sl;
            slots_[idx].gen = gen_;
            active_indices_.push_back(static_cast<uint32_t>(idx));
        }
    }

    std::vector<FrameTexDemandEntry> slots_;
    std::vector<uint32_t> active_indices_;
    uint32_t gen_ = 1u;
};

// Issue #157: Persistent material name/shading-model classification cache (eliminates per-draw std::string lowercasing & substring scans).
static constexpr uint8_t kMatFlagWater        = 1u << 0u;
static constexpr uint8_t kMatFlagFoliage      = 1u << 1u;
static constexpr uint8_t kMatFlagEmissiveName = 1u << 2u;

struct CachedMatNameFlags {
    uint64_t chain_sig = 0u;
    uint32_t chain_depth = 0u;
    uint8_t flags = 0u;
};

// Issue #157: Per-frame resolved material binding cache (resolves each unique UMaterialInterface* ONCE per frame).
struct ResolvedMaterialBind {
    float base_color[4] = {1.f, 1.f, 1.f, 1.f};
    float material_params[4] = {0.65f, 0.f, 0.f, 0.f};
    float material_flags[4] = {0.f, 0.f, 0.f, 1.f};
    float extra_params[4] = {0.f, 0.f, 0.f, 0.f};
    Uuid7 texture_id;
    Uuid7 normal_texture_id;
    Uuid7 roughness_texture_id;
    Uuid7 custom_shader_id;
    Uuid7 custom_texture_ids[RenderDrawItem::kMaxCustomMaterialTextures]{};
    GpuCustomMaterialParams custom_mat_params{};
    bool has_custom_mat_params = false;
    bool translucent = false;
    bool masked = false;
    float opacity_mask_clip = 0.3333f;

    // Lightweight offscreen shadow-only binding cache (does not trigger normal/roughness upload or custom shader compile).
    float sh_base_color[4] = {1.f, 1.f, 1.f, 1.f};
    float sh_roughness = 0.65f;
    float sh_extra_params[4] = {0.f, 0.f, 0.f, 0.f};
    Uuid7 sh_texture_id;
    bool sh_translucent = false;
    bool sh_masked = false;
    float sh_opacity_mask_clip = 0.3333f;

    bool has_full = false;
    bool has_shadow_no_em = false;
    bool has_shadow_with_em = false;
};

struct FrameMatCacheSlot {
    const UMaterialInterface* key = nullptr;
    uint32_t gen = 0u;
    ResolvedMaterialBind val{};
};

class FrameMatCache {
public:
    void Reset() {
        if (slots_.empty()) {
            slots_.assign(256u, FrameMatCacheSlot{});
            gen_ = 1u;
        } else {
            ++gen_;
            if (gen_ == 0u) {
                for (auto& sl : slots_) sl.gen = 0u;
                gen_ = 1u;
            }
        }
        count_ = 0u;
    }

    inline ResolvedMaterialBind& GetOrCreate(const UMaterialInterface* mat) {
        if ((count_ + 1u) * 10u >= slots_.size() * 7u) {
            Grow();
        }
        const size_t mask = slots_.size() - 1u;
        size_t idx = HashPtr(mat) & mask;
        while (slots_[idx].gen == gen_) {
            if (slots_[idx].key == mat) return slots_[idx].val;
            idx = (idx + 1u) & mask;
        }
        auto& sl = slots_[idx];
        sl.key = mat;
        sl.gen = gen_;
        sl.val.has_full = false;
        sl.val.has_shadow_no_em = false;
        sl.val.has_shadow_with_em = false;
        sl.val.has_custom_mat_params = false;
        ++count_;
        return sl.val;
    }

private:
    static inline size_t HashPtr(const void* p) {
        uintptr_t v = reinterpret_cast<uintptr_t>(p);
        v ^= v >> 16;
        v *= 0x45d9f3bULL;
        v ^= v >> 16;
        return static_cast<size_t>(v);
    }

    void Grow() {
        const uint32_t old_gen = gen_;
        std::vector<FrameMatCacheSlot> old = std::move(slots_);
        const size_t new_cap = std::max<size_t>(old.size() * 2u, 256u);
        slots_.assign(new_cap, FrameMatCacheSlot{});
        gen_ = 1u;
        const size_t mask = new_cap - 1u;
        for (const auto& sl : old) {
            if (sl.gen != old_gen) continue;
            size_t idx = HashPtr(sl.key) & mask;
            while (slots_[idx].gen == gen_) idx = (idx + 1u) & mask;
            slots_[idx] = sl;
            slots_[idx].gen = gen_;
        }
    }

    std::vector<FrameMatCacheSlot> slots_;
    uint32_t gen_ = 1u;
    size_t count_ = 0u;
};

// Issue #157: Per-frame StaticMesh residency & meshlet status cache (avoids redundant HasStaticMesh/HasMeshletMesh per instance).
struct FrameStaticMeshEntry {
    uint8_t static_state = 0u;  // 0=unchecked, 1=ready, 2=failed
    uint8_t meshlet_state = 0u; // 0=unchecked, 1=single_ready, 2=multi_ready, 3=not_ready
    const std::vector<MultiMatMeshletSlotEntry>* multi_entries = nullptr;
};

struct FrameStaticMeshSlot {
    const UStaticMesh* key = nullptr;
    uint32_t gen = 0u;
    FrameStaticMeshEntry val{};
};

class FrameStaticMeshCache {
public:
    void Reset() {
        if (slots_.empty()) {
            slots_.assign(512u, FrameStaticMeshSlot{});
            gen_ = 1u;
        } else {
            ++gen_;
            if (gen_ == 0u) {
                for (auto& sl : slots_) sl.gen = 0u;
                gen_ = 1u;
            }
        }
        count_ = 0u;
    }

    inline FrameStaticMeshEntry& GetOrCreate(const UStaticMesh* sm) {
        if ((count_ + 1u) * 10u >= slots_.size() * 7u) {
            Grow();
        }
        const size_t mask = slots_.size() - 1u;
        size_t idx = HashPtr(sm) & mask;
        while (slots_[idx].gen == gen_) {
            if (slots_[idx].key == sm) return slots_[idx].val;
            idx = (idx + 1u) & mask;
        }
        auto& sl = slots_[idx];
        sl.key = sm;
        sl.gen = gen_;
        sl.val = FrameStaticMeshEntry{};
        ++count_;
        return sl.val;
    }

private:
    static inline size_t HashPtr(const void* p) {
        uintptr_t v = reinterpret_cast<uintptr_t>(p);
        v ^= v >> 16;
        v *= 0x45d9f3bULL;
        v ^= v >> 16;
        return static_cast<size_t>(v);
    }

    void Grow() {
        const uint32_t old_gen = gen_;
        std::vector<FrameStaticMeshSlot> old = std::move(slots_);
        const size_t new_cap = std::max<size_t>(old.size() * 2u, 512u);
        slots_.assign(new_cap, FrameStaticMeshSlot{});
        gen_ = 1u;
        const size_t mask = new_cap - 1u;
        for (const auto& sl : old) {
            if (sl.gen != old_gen) continue;
            size_t idx = HashPtr(sl.key) & mask;
            while (slots_[idx].gen == gen_) idx = (idx + 1u) & mask;
            slots_[idx] = sl;
            slots_[idx].gen = gen_;
        }
    }

    std::vector<FrameStaticMeshSlot> slots_;
    uint32_t gen_ = 1u;
    size_t count_ = 0u;
};

// Issue #157: Fast inheritance-accurate UClass* classifiers (replaces ~10,000+ per-frame dynamic_cast calls).
static constexpr uint16_t kScRoleNone        = 0u;
static constexpr uint16_t kScRoleDirLight    = 1u << 0u;
static constexpr uint16_t kScRoleSkyLight    = 1u << 1u;
static constexpr uint16_t kScRoleSpotLight   = 1u << 2u;
static constexpr uint16_t kScRoleRectLight   = 1u << 3u;
static constexpr uint16_t kScRolePointLight  = 1u << 4u;
static constexpr uint16_t kScRoleHeightFog   = 1u << 5u;
static constexpr uint16_t kScRoleReflCapture = 1u << 6u;
static constexpr uint16_t kScRoleWidget      = 1u << 7u;
static constexpr uint16_t kScRoleDecal       = 1u << 8u;

static inline uint16_t ClassifySceneCompClass(const UClass* cls) {
    static const UClass* const kSmcCls = UStaticMeshComponent::StaticClass();
    static const UClass* const kScCls  = USceneComponent::StaticClass();
    if (!cls || cls == kSmcCls || cls == kScCls) return kScRoleNone;

    struct Entry { const UClass* cls; uint16_t mask; };
    thread_local Entry kLinearCache[32]{};
    thread_local uint32_t kLinearCount = 0u;
    for (uint32_t i = 0u; i < kLinearCount; ++i) {
        if (kLinearCache[i].cls == cls) return kLinearCache[i].mask;
    }

    thread_local std::unordered_map<const UClass*, uint16_t> kOverflowCache;
    if (kLinearCount >= 32u) {
        auto it = kOverflowCache.find(cls);
        if (it != kOverflowCache.end()) return it->second;
    }

    uint16_t mask = kScRoleNone;
    if (cls->IsChildOf(UDirectionalLightComponent::StaticClass()))        mask |= kScRoleDirLight;
    if (cls->IsChildOf(USkyLightComponent::StaticClass()))                mask |= kScRoleSkyLight;
    if (cls->IsChildOf(USpotLightComponent::StaticClass()))               mask |= kScRoleSpotLight;
    if (cls->IsChildOf(URectLightComponent::StaticClass()))               mask |= kScRoleRectLight;
    if (cls->IsChildOf(UPointLightComponent::StaticClass()))              mask |= kScRolePointLight;
    if (cls->IsChildOf(UExponentialHeightFogComponent::StaticClass()))    mask |= kScRoleHeightFog;
    if (cls->IsChildOf(USphereReflectionCaptureComponent::StaticClass())) mask |= kScRoleReflCapture;
    if (cls->IsChildOf(UWidgetComponent::StaticClass()))                  mask |= kScRoleWidget;
    if (cls->IsChildOf(UDecalComponent::StaticClass()))                   mask |= kScRoleDecal;

    if (kLinearCount < 32u) {
        kLinearCache[kLinearCount++] = {cls, mask};
    } else {
        kOverflowCache.emplace(cls, mask);
    }
    return mask;
}

static inline bool IsPostProcessVolumeClass(const UClass* cls) {
    static const UClass* const kActorCls = AActor::StaticClass();
    static const UClass* const kPpCls    = APostProcessVolume::StaticClass();
    if (!cls || cls == kActorCls) return false;
    if (cls == kPpCls) return true;

    struct Entry { const UClass* cls; bool is_pp; };
    thread_local Entry kLinearCache[32]{};
    thread_local uint32_t kLinearCount = 0u;
    for (uint32_t i = 0u; i < kLinearCount; ++i) {
        if (kLinearCache[i].cls == cls) return kLinearCache[i].is_pp;
    }

    thread_local std::unordered_map<const UClass*, bool> kOverflowCache;
    if (kLinearCount >= 32u) {
        auto it = kOverflowCache.find(cls);
        if (it != kOverflowCache.end()) return it->second;
    }

    const bool res = cls->IsChildOf(kPpCls);
    if (kLinearCount < 32u) {
        kLinearCache[kLinearCount++] = {cls, res};
    } else {
        kOverflowCache.emplace(cls, res);
    }
    return res;
}

static inline bool IsRvtProcPrimClass(const UClass* cls) {
    static const UClass* const kPmcCls = UProceduralMeshComponent::StaticClass();
    static const UClass* const kLcCls  = ULandscapeComponent::StaticClass();
    static const UClass* const kDmCls  = UVioDynamicMeshComponent::StaticClass();
    if (!cls || cls == kPmcCls) return false;
    if (cls == kLcCls || cls == kDmCls) return true;
    return cls->IsChildOf(kLcCls) || cls->IsChildOf(kDmCls);
}

struct PointShadowCand {
    uint32_t pl_index;
    FVector pos;
    float radius;
    double dist_sq;
    bool in_frustum;
};

struct PendingSkin {
    Uuid7 asset_id;
    Uuid7 instance_mesh_id;
    uint32_t vertex_count;
    size_t bone_offset;
    size_t prev_bone_offset;
    bool has_prev_bones;
    uint32_t bone_count;
    size_t delta_offset;
    uint32_t delta_count;
    bool reset_motion_history;
};

struct PendingInstRef {
    size_t draw_index;
    size_t inst_offset;
    uint32_t inst_count;
};

static inline uint64_t MakeDrawSortKey(float dist_sq, uint32_t idx, bool translucent) {
    const float clamped = (dist_sq > 0.0f) ? dist_sq : 0.0f;
    uint32_t bits = 0u;
    std::memcpy(&bits, &clamped, sizeof(bits));
    bits &= 0x7FFFFFFFu;
    if (!translucent) {
        return (static_cast<uint64_t>(bits) << 32) | static_cast<uint64_t>(idx);
    }
    return (1ULL << 63) | (static_cast<uint64_t>((~bits) & 0x7FFFFFFFu) << 32) | static_cast<uint64_t>(idx);
}

struct RtDrawCandidate {
    const RenderDrawItem* draw = nullptr;
    float dist_cm = 0.0f;
};

// Issue #157: Fast offset-span copy/reset for RenderDrawItem (1040 B total; skips 640 B of unused
// custom_texture_ids + custom_mat_params on standard materials while remaining 100% bit-exact).
static_assert(std::is_trivially_copyable_v<RenderDrawItem>, "RenderDrawItem must be trivially copyable");
static_assert(std::is_standard_layout_v<RenderDrawItem>, "RenderDrawItem must be standard-layout for portable offsetof");
static_assert(offsetof(RenderDrawItem, custom_texture_ids) + sizeof(RenderDrawItem::custom_texture_ids) ==
              offsetof(RenderDrawItem, vertices), "Unexpected RenderDrawItem layout around custom_texture_ids");
static_assert(offsetof(RenderDrawItem, custom_mat_params) + sizeof(RenderDrawItem::custom_mat_params) ==
              offsetof(RenderDrawItem, has_custom_mat_params), "Unexpected RenderDrawItem layout around custom_mat_params");

static inline void CopyDrawItemFast(RenderDrawItem& dst, const RenderDrawItem& src) {
    constexpr size_t kOffCustomTex   = offsetof(RenderDrawItem, custom_texture_ids);
    constexpr size_t kOffAfterTex    = offsetof(RenderDrawItem, vertices);
    constexpr size_t kOffCustomParam = offsetof(RenderDrawItem, custom_mat_params);
    constexpr size_t kOffAfterParam  = offsetof(RenderDrawItem, has_custom_mat_params);

    const bool dst_had_tex = dst.custom_shader_id.IsValid();
    const bool src_has_tex = src.custom_shader_id.IsValid();
    const bool dst_had_par = dst.has_custom_mat_params;
    const bool src_has_par = src.has_custom_mat_params;

    auto* d = reinterpret_cast<uint8_t*>(&dst);
    const auto* s = reinterpret_cast<const uint8_t*>(&src);
    std::memcpy(d, s, kOffCustomTex);
    if (src_has_tex) {
        std::memcpy(d + kOffCustomTex, s + kOffCustomTex, kOffAfterTex - kOffCustomTex);
    } else if (dst_had_tex) {
        std::memset(d + kOffCustomTex, 0, kOffAfterTex - kOffCustomTex);
    }
    std::memcpy(d + kOffAfterTex, s + kOffAfterTex, kOffCustomParam - kOffAfterTex);
    if (src_has_par) {
        std::memcpy(d + kOffCustomParam, s + kOffCustomParam, kOffAfterParam - kOffCustomParam);
    } else if (dst_had_par) {
        std::memset(d + kOffCustomParam, 0, kOffAfterParam - kOffCustomParam);
    }
    std::memcpy(d + kOffAfterParam, s + kOffAfterParam, sizeof(RenderDrawItem) - kOffAfterParam);
}

static inline void ResetDrawItemFast(RenderDrawItem& dst) {
    static const RenderDrawItem kDefaultDrawItem{};
    CopyDrawItemFast(dst, kDefaultDrawItem);
}

class FastDrawVector {
public:
    void clear() { size_ = 0u; }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0u; }
    size_t capacity() const { return storage_.capacity(); }
    void reserve(size_t n) { storage_.reserve(n); }
    RenderDrawItem& operator[](size_t i) { return storage_[i]; }
    const RenderDrawItem& operator[](size_t i) const { return storage_[i]; }
    RenderDrawItem& emplace_back() {
        if (size_ == storage_.size()) {
            storage_.emplace_back();
            return storage_[size_++];
        }
        RenderDrawItem& dst = storage_[size_++];
        ResetDrawItemFast(dst);
        return dst;
    }
    void push_back(const RenderDrawItem& src) {
        if (size_ == storage_.size()) {
            storage_.push_back(src);
            ++size_;
            return;
        }
        CopyDrawItemFast(storage_[size_++], src);
    }
private:
    std::vector<RenderDrawItem> storage_;
    size_t size_ = 0u;
};

struct RendererCacheState {
    std::unordered_map<Uuid7, SkinnedRefPoseCache> skinned_refs;
    std::unordered_set<Uuid7> skinned_inst_ready;
    std::unordered_map<Uuid7, Uuid7> skinned_bound_asset;
    std::unordered_map<Uuid7, uint64_t> skinned_last_used_frame;
    std::unordered_map<Uuid7, uint64_t> static_revisions;
    std::unordered_map<Uuid7, PublishedMeshletState> meshlet_publish_state;
    AsyncMeshletManager async_meshlets;
    Uuid7 last_world_id;
    std::unordered_set<Uuid7> failed_custom_shaders;
    std::mutex async_shader_mu;
    std::vector<std::thread> async_shader_threads;
    std::vector<std::shared_ptr<std::vector<ColdPrewarmEntry>>> queued_cold_batches;
    std::atomic<uint32_t> queued_cold_batch_count{0};
    std::unordered_set<Uuid7> in_flight_custom_shaders;
    std::vector<ReadyAsyncShader> ready_async_shaders;
    std::atomic<uint32_t> ready_async_shader_count{0};
    std::atomic<size_t> pending_async_shaders{0};
    std::atomic<bool> shutting_down{false};
    std::unordered_set<Uuid7> rt_blas_built;
    std::unordered_map<Uuid7, std::array<float, 3>> tex_mean_albedo;
    struct TexStreamAssetMeta {
        Uuid7 obj_id;
        std::string ddc_tex_key;
        std::string ddc_bc_v2_key;
        std::string source_disk_path;
        ECompressedTexFormat compressed_fmt = ECompressedTexFormat::BC1_DXT1;
        bool is_srgb = false;
        bool is_compressed = false;
        int full_w = 0;
        int full_h = 0;
        int full_mips = 1;
    };
    std::unordered_map<Uuid7, TexStreamAssetMeta> tex_stream_assets;
    uint64_t last_rt_hash = 0;
    uint32_t last_rt_tlas_instances = 0;
    bool pt_shadow_slot_used[4] = {false, false, false, false};
    FVector pt_shadow_slot_pos[4]{};
    float pt_shadow_slot_rad[4] = {0.f, 0.f, 0.f, 0.f};
    FlatUuid7Map<GpuMat4> prev_comp_models;
    std::unordered_map<Uuid7, std::vector<GpuMat4>> prev_comp_bones;
    std::unordered_set<Uuid7> prev_comp_bones_moved;
    std::unordered_map<Uuid7, std::vector<MultiMatMeshletSlotEntry>> multi_mat_meshlet_keys;
    Uuid7 pick_world_id;
    std::vector<Uuid7> pick_id_to_actor_vec; // 1-indexed (index 0 = Nil)
    FlatUuid7Map<uint32_t> actor_to_pick_id;
    FVioTextureStreamingPool streaming_pool{1024};
    int last_synced_pool_mb = -1;
    RendererCachedCVars cvars{};
    std::unordered_map<const UMaterialInterface*, CachedMatNameFlags> mat_name_flags;
    FrameMatCache frame_mat_cache;
    FrameStaticMeshCache frame_sm_cache;
    FrameTexDemandTable frame_tex_demands;
    double cached_rss_mb = 0.0;
    double cached_gpu_mb = 0.0;
    // Reusable per-frame scratch buffers (eliminates per-frame 2MB+ heap allocs/frees & mmap page faults)
    std::vector<APostProcessVolume*> scratch_pp_vols;
    std::vector<GpuClusteredLight> scratch_clustered_lights;
    std::vector<GpuClusteredLight> scratch_restir_lights;
    std::vector<PointShadowCand> scratch_pt_shadow_cands;
    std::vector<UWidgetComponent*> scratch_widgets;
    std::vector<UDecalComponent*> scratch_visible_decals;
    std::vector<GpuDecalItem> scratch_decals;
    std::vector<GpuHudQuad> scratch_hud_quads;
    FastDrawVector scratch_draws_unsorted;
    std::vector<RenderDrawItem> scratch_draws;
    std::vector<uint64_t> scratch_draw_sort_keys;
    std::vector<PendingSkin> scratch_pending_skins;
    std::vector<GpuSkinDispatchItem> scratch_skin_dispatches;
    std::vector<GpuMat4> scratch_bone_pool;
    std::vector<GpuMat4> scratch_prev_bone_pool;
    std::vector<GpuMorphDelta> scratch_delta_pool;
    std::vector<GpuMat4> scratch_inst_pool;
    std::vector<PendingInstRef> scratch_inst_refs;
    std::vector<RtDrawCandidate> scratch_rt_cands;
    std::vector<RtInstanceDesc> scratch_rt_instances;
    std::vector<Uuid7> scratch_blas_batch;
    std::vector<Uuid7> scratch_blas_built;
    std::vector<Uuid7> scratch_evicted_ids;
    std::vector<Uuid7> scratch_trimmed_ids;
    std::vector<FVioMipPromotionRequest> scratch_promos;
    FVioVirtualTexturePool rvt_pool{8, 8, 64};
    Uuid7 rvt_world_id;
    Uuid7 rvt_id;
    uint64_t rvt_scene_hash = 0;
    GpuRvtUniforms rvt_uniforms{};
    GpuRvtStats rvt_stats{};
    struct SceneRvtCell {
        float r = 0.25f, g = 0.42f, b = 0.18f, weight = 0.0f;
        float max_z = -1e9f;
    };
    static constexpr uint32_t kRvtSceneGrid = 64u;
    std::vector<SceneRvtCell> rvt_scene_grid;
    struct SceneRvtDecalStamp {
        float cx = 0.f, cy = 0.f, inv_rx = 0.01f, inv_ry = 0.01f;
        float r = 1.f, g = 1.f, b = 1.f, alpha = 0.f;
    };
    std::vector<SceneRvtDecalStamp> rvt_decals;
    GpuRtStats rt_stats{};
    GpuRtQualityControllerState rt_quality_ctrl{};
    uint32_t rt_ema_reset_countdown = 0u;
    double smoothed_gpu_ms = 0.0;
    bool has_rendered_frame = false;
    Uuid7 uploaded_sdf_id;
    Uuid7 uploaded_probe_grid_id;
    float uploaded_probe_scale = 1.0f;
    std::unordered_map<std::string, UTexture2D*> default_slot_tex_cache;
    std::vector<FVioSHIrradiance> dynamic_gi_probes;
    FVector gi_bmin = FVector::ZeroVector;
    FVector gi_bmax = FVector::ZeroVector;
    int gi_nx = 8, gi_ny = 8, gi_nz = 3;
    uint64_t last_gi_frame = 0;
    uint64_t last_gi_global_hash = 0;
    uint64_t last_gi_light_hash = 0;
    uint64_t frame_counter = 0;
    uint32_t prev_frame_tris = 0;
    bool rt_blas_backlog = false;
    bool has_prev_vp = false;
    bool has_prev_world_time = false;
    double prev_world_time = 0.0;
    GpuMat4 prev_view_proj{};
    GpuMat4 prev_proj{};
    FVector prev_cam_pos{};
    FRotator prev_cam_rot{};
    FQuat prev_cam_quat = FQuat::Identity;
    // Reusable scratch staging vectors (never retain per-mesh CPU vertex buffers!)
    std::vector<GpuVertex> tmp_verts;
    std::vector<GpuSkinVertex> tmp_skin_verts;
    std::vector<uint32_t> tmp_indices;
    std::vector<FVector3f> tmp_p_pos;
    std::vector<FColor> tmp_p_col;
    std::vector<uint32> tmp_p_idx;
    std::vector<FVector3f> tmp_g_pos;
    std::vector<FVector3f> tmp_g_tan;
    std::vector<FVector2f> tmp_g_uv;
    std::vector<FColor> tmp_g_col;
    std::vector<uint32> tmp_g_idx;
    std::vector<GpuParticleState> tmp_gpu_particles;
};

static RendererCacheState& CacheState() {
    static RendererCacheState S;
    return S;
}

static void DrainReadyAsyncShaders(RendererCacheState& cs) {
    if (cs.ready_async_shader_count.load(std::memory_order_acquire) == 0u) return;
    std::vector<ReadyAsyncShader> batch;
    {
        std::lock_guard<std::mutex> lk(cs.async_shader_mu);
        if (cs.ready_async_shaders.empty()) {
            cs.ready_async_shader_count.store(0u, std::memory_order_release);
            return;
        }
        batch.swap(cs.ready_async_shaders);
        cs.ready_async_shader_count.store(0u, std::memory_order_release);
    }
    for (auto& r : batch) {
        UMaterialInterface* mat = Cast<UMaterialInterface>(ObjectRegistry::Get().FindObjectById(r.mat_id));
        if (r.pso_ok && mat) {
            mat->CustomShaderId = mat->ObjectId;
            mat->CustomTextureSlots.clear();
            for (const auto& sl : r.texture_slots) {
                mat->CustomTextureSlots.emplace_back(sl.param_name, sl.default_texture_path);
            }
            mat->CustomParamSlots.clear();
            for (const auto& ps : r.param_slots) {
                UMaterialInterface::FCustomMatParamSlotDesc d;
                d.Name = ps.original_name;
                d.Slot = ps.slot_index;
                d.bIsVector = ps.is_vector;
                std::memcpy(d.Defaults, ps.default_vals, sizeof(d.Defaults));
                mat->CustomParamSlots.push_back(std::move(d));
            }
        } else if (!r.pso_ok) {
            cs.failed_custom_shaders.insert(r.mat_id);
            if (r.root_id.IsValid()) cs.failed_custom_shaders.insert(r.root_id);
        }
        {
            std::lock_guard<std::mutex> lk(cs.async_shader_mu);
            cs.in_flight_custom_shaders.erase(r.mat_id);
            if (r.root_id.IsValid()) cs.in_flight_custom_shaders.erase(r.root_id);
        }
    }
}

static void LaunchQueuedAsyncShaders(RendererCacheState& cs, IRHIDevice* dev) {
    if (!dev || cs.shutting_down.load(std::memory_order_acquire)) return;
    if (cs.queued_cold_batch_count.load(std::memory_order_acquire) == 0u) return;
    std::vector<std::shared_ptr<std::vector<ColdPrewarmEntry>>> batches;
    {
        std::lock_guard<std::mutex> lk(cs.async_shader_mu);
        if (cs.queued_cold_batches.empty()) {
            cs.queued_cold_batch_count.store(0u, std::memory_order_release);
            return;
        }
        batches.swap(cs.queued_cold_batches);
        cs.queued_cold_batch_count.store(0u, std::memory_order_release);
    }
    for (auto& cold_entries : batches) {
        if (!cold_entries || cold_entries->empty()) continue;
        std::thread manager([dev, cold_entries]() {
            auto& st = CacheState();
            std::atomic<size_t> next_idx{0};
            std::atomic<uint32_t> any_ok{0};
            const unsigned hw = std::thread::hardware_concurrency();
            const size_t n_workers = std::min<size_t>(
                cold_entries->size(),
                std::min<size_t>(6u, std::max<size_t>(2u, hw / 3u)));
            auto worker_fn = [&]() {
                while (true) {
                    if (st.shutting_down.load(std::memory_order_acquire)) break;
                    const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= cold_entries->size()) break;
                    auto& ce = (*cold_entries)[idx];
                    ce.pso_ok = dev->CompileCustomMaterialShader(ce.mat_id, ce.source, ce.translucent);
                    if (ce.pso_ok) any_ok.fetch_add(1u, std::memory_order_relaxed);
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(n_workers);
            for (size_t w = 0; w < n_workers; ++w) pool.emplace_back(worker_fn);
            for (auto& th : pool) if (th.joinable()) th.join();

            if (any_ok.load(std::memory_order_relaxed) > 0u && !st.shutting_down.load(std::memory_order_acquire)) {
                dev->FlushShaderCache();
            }
            {
                std::lock_guard<std::mutex> lk(st.async_shader_mu);
                for (auto& ce : *cold_entries) {
                    ReadyAsyncShader r;
                    r.mat_id = ce.mat_id;
                    r.root_id = ce.root_id;
                    r.pso_ok = ce.pso_ok;
                    r.texture_slots = std::move(ce.texture_slots);
                    r.param_slots = std::move(ce.param_slots);
                    st.ready_async_shaders.push_back(std::move(r));
                }
                st.ready_async_shader_count.store(static_cast<uint32_t>(st.ready_async_shaders.size()), std::memory_order_release);
                const size_t n = cold_entries->size();
                size_t cur = st.pending_async_shaders.load(std::memory_order_acquire);
                while (cur > 0u && !st.pending_async_shaders.compare_exchange_weak(
                    cur, (cur >= n ? cur - n : 0u), std::memory_order_acq_rel)) {}
            }
        });
        std::lock_guard<std::mutex> lk(cs.async_shader_mu);
        cs.async_shader_threads.push_back(std::move(manager));
    }
}

static void JoinAsyncShaderThreads(RendererCacheState& cs, bool mark_shutdown) {
    if (mark_shutdown) {
        cs.shutting_down.store(true, std::memory_order_release);
    }
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(cs.async_shader_mu);
        if (mark_shutdown) {
            cs.queued_cold_batches.clear();
            cs.queued_cold_batch_count.store(0u, std::memory_order_release);
        }
        to_join.swap(cs.async_shader_threads);
    }
    for (auto& t : to_join) {
        if (t.joinable()) t.join();
    }
    DrainReadyAsyncShaders(cs);
    if (mark_shutdown) {
        std::lock_guard<std::mutex> lk(cs.async_shader_mu);
        cs.in_flight_custom_shaders.clear();
        cs.ready_async_shaders.clear();
        cs.ready_async_shader_count.store(0u, std::memory_order_release);
        cs.pending_async_shaders.store(0u, std::memory_order_release);
    }
}

static void ExecuteAsyncMeshletJob(AsyncMeshletJobInput& job, AsyncMeshletJobResult& out) {
    out.asset_id           = job.asset_id;
    out.owner_component_id = job.owner_component_id;
    out.proc_section_index = job.proc_section_index;
    out.world_id           = job.world_id;
    out.world_epoch        = job.world_epoch;
    out.revision           = job.revision;
    out.job_token          = job.job_token;
    out.is_procedural      = job.is_procedural;
    out.is_multi_material  = job.is_multi_material;
    out.ok                 = false;

    const std::atomic<bool>* cflag = job.cancel_flag.get();
    auto isCancelled = [&]() -> bool {
        return cflag && cflag->load(std::memory_order_acquire);
    };
    if (isCancelled()) return;

    // Reload streams off the render thread if CPU buffers were already trimmed before enqueue
    if (job.positions.empty() && (!job.ddc_mesh_key.empty() || !job.source_disk_path.empty())) {
        ParsedUAsset streamed;
        if (LoadMeshFromDdcOrDisk(job.ddc_mesh_key, job.source_disk_path, streamed) &&
            !streamed.mesh.positions.empty() && streamed.mesh.indices.size() >= 3u) {
            job.positions = std::move(streamed.mesh.positions);
            job.normals   = std::move(streamed.mesh.normals);
            job.uvs       = std::move(streamed.mesh.uvs);
            job.colors    = std::move(streamed.mesh.colors);
            job.indices   = std::move(streamed.mesh.indices);
            if (job.is_multi_material && job.sections.empty() && !streamed.mesh.sections.empty()) {
                for (size_t si = 0; si < streamed.mesh.sections.size(); ++si) {
                    const auto& s = streamed.mesh.sections[si];
                    if (s.index_count >= 3u) {
                        job.sections.push_back({static_cast<uint32_t>(si), s.first_index, s.index_count});
                        job.section_mat_slots.push_back(s.material_index);
                    }
                }
            }
        }
    }
    if (isCancelled() || job.positions.empty() || job.indices.size() < 3u) return;

    const uint32_t nv = static_cast<uint32_t>(job.positions.size());
    const uint32_t ni = static_cast<uint32_t>(job.indices.size());
    const char* domain = job.is_procedural
        ? "proc_meshlet_v2"
        : (job.is_multi_material ? "meshlet_multi_dag_v3" : "meshlet_dag_v3");

    out.ddc_key = ComputeMeshletDdcKey(
        domain,
        job.positions.data(), nv,
        job.normals.empty() ? nullptr : job.normals.data(), static_cast<uint32_t>(job.normals.size()),
        job.uvs.empty() ? nullptr : job.uvs.data(), static_cast<uint32_t>(job.uvs.size()),
        job.colors.empty() ? nullptr : job.colors.data(), static_cast<uint32_t>(job.colors.size()),
        job.indices.data(), ni,
        job.sections.empty() ? nullptr : job.sections.data(), static_cast<uint32_t>(job.sections.size()),
        job.settings);

    if (isCancelled()) return;

    FVioMeshletMesh built;
    bool ready = false;
    if (job.ddc_enabled && !out.ddc_key.empty()) {
        std::vector<uint8_t> blob;
        if (DerivedDataCache::Get().Get(out.ddc_key, blob)) {
            ready = DeserializeMeshletMesh(blob.data(), blob.size(), built);
            if (ready) out.from_ddc = true;
        }
    }

    if (isCancelled()) return;

    if (!ready) {
        if (job.is_multi_material && !job.sections.empty()) {
            std::vector<GpuVertex> gverts(nv);
            for (uint32_t i = 0u; i < nv; ++i) {
                auto& g = gverts[i];
                g.pos[0] = job.positions[i].X; g.pos[1] = job.positions[i].Y; g.pos[2] = job.positions[i].Z;
                g.u = i < job.uvs.size() ? job.uvs[i].X : 0.f;
                g.v = i < job.uvs.size() ? job.uvs[i].Y : 0.f;
                FVector3f n = i < job.normals.size() ? job.normals[i] : FVector3f(0.f, 0.f, 1.f);
                g.normal[0] = PackSNorm16(n.X); g.normal[1] = PackSNorm16(n.Y); g.normal[2] = PackSNorm16(n.Z);
                g.normal[3] = 0;
                FColor c = i < job.colors.size() ? job.colors[i] : FColor::White;
                g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
            }
            VioMeshletHierarchy hier = BuildMultiMaterialMeshletLodHierarchy(
                gverts, job.indices, job.sections, job.settings.max_lods, cflag);
            if (isCancelled()) return;
            built = std::move(hier.gpu_mesh);
        } else {
            BuildMeshletLodHierarchy(
                job.positions.data(),
                job.normals.size() >= nv ? job.normals.data() : nullptr,
                job.uvs.size() >= nv ? job.uvs.data() : nullptr,
                nv,
                job.indices.data(),
                ni,
                built,
                job.settings.max_lods,
                job.colors.size() >= nv ? job.colors.data() : nullptr,
                cflag);
            if (isCancelled()) return;
        }
        ready = !built.meshlets.empty();
        if (ready && job.ddc_enabled && !out.ddc_key.empty() && !isCancelled()) {
            std::vector<uint8_t> blob;
            if (SerializeMeshletMesh(built, blob) && !isCancelled()) {
                DerivedDataCache::Get().Put(out.ddc_key, blob.data(), blob.size());
            }
        }
    }

    if (isCancelled() || !ready) return;

    if (job.is_multi_material) {
        std::vector<FVioMultiMaterialSlotMesh> slots;
        PartitionMeshletMeshByMaterial(built, slots);
        if (isCancelled() || slots.empty()) return;
        out.multi_slots.reserve(slots.size());
        for (auto& smSlot : slots) {
            const uint32_t sec_idx = smSlot.material_slot;
            if (sec_idx >= job.sections.size()) continue;
            AsyncMeshletJobResult::MultiSlotMesh entry;
            entry.section_index = sec_idx;
            entry.material_slot = (sec_idx < job.section_mat_slots.size())
                ? job.section_mat_slots[sec_idx] : sec_idx;
            entry.first_index   = job.sections[sec_idx].first_index;
            entry.index_count   = job.sections[sec_idx].index_count;
            entry.mesh          = std::move(smSlot.mesh);
            out.multi_slots.push_back(std::move(entry));
        }
        out.ok = !out.multi_slots.empty();
    } else {
        out.single_mesh = std::move(built);
        out.ok = true;
    }
}

static void EnsureAsyncMeshletWorkersStarted(AsyncMeshletManager& mgr) {
    // Caller holds mgr.mu
    if (!mgr.workers.empty() || mgr.stopping) return;
    int worker_cnt = 2;
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.AsyncWorkers"))) {
        worker_cnt = std::clamp(cv->GetInt(), 1, 4);
    }
    mgr.workers.reserve(static_cast<size_t>(worker_cnt));
    for (int w = 0; w < worker_cnt; ++w) {
        mgr.workers.emplace_back([&mgr]() {
            while (true) {
                AsyncMeshletJobInput job;
                {
                    std::unique_lock<std::mutex> lk(mgr.mu);
                    mgr.cv.wait(lk, [&]() { return mgr.stopping || !mgr.pending_queue.empty(); });
                    if (mgr.stopping) break;
                    job = std::move(mgr.pending_queue.front());
                    mgr.pending_queue.pop_front();
                    if (job.cancel_flag && job.cancel_flag->load(std::memory_order_acquire)) {
                        mgr.cancelled_count.fetch_add(1u, std::memory_order_relaxed);
                        if (mgr.pending_queue.empty() && mgr.in_flight_workers == 0u) {
                            mgr.idle_cv.notify_all();
                        }
                        continue;
                    }
                    mgr.in_flight_workers++;
                }

                AsyncMeshletJobResult res;
                ExecuteAsyncMeshletJob(job, res);

                {
                    std::lock_guard<std::mutex> lk(mgr.mu);
                    if (mgr.in_flight_workers > 0u) mgr.in_flight_workers--;
                    const bool was_cancelled = (job.cancel_flag && job.cancel_flag->load(std::memory_order_acquire));
                    auto ait = mgr.active_jobs.find(job.asset_id);
                    const bool still_current = (!mgr.stopping && !was_cancelled &&
                                                job.world_epoch == mgr.world_epoch &&
                                                ait != mgr.active_jobs.end() &&
                                                ait->second.job_token == job.job_token);
                    if (still_current) {
                        mgr.ready_results.push_back(std::move(res));
                        mgr.ready_count.store(static_cast<uint32_t>(mgr.ready_results.size()), std::memory_order_release);
                    } else {
                        if (was_cancelled || job.world_epoch != mgr.world_epoch) {
                            mgr.cancelled_count.fetch_add(1u, std::memory_order_relaxed);
                        }
                        if (ait != mgr.active_jobs.end() && ait->second.job_token == job.job_token) {
                            mgr.active_jobs.erase(ait);
                        }
                    }
                    if (mgr.pending_queue.empty() && mgr.in_flight_workers == 0u) {
                        mgr.idle_cv.notify_all();
                    }
                }
            }
        });
    }
}

static bool EnqueueAsyncMeshletJob(AsyncMeshletManager& mgr, AsyncMeshletJobInput&& job) {
    int max_q = 64;
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.MaxQueueSize"))) {
        max_q = std::clamp(cv->GetInt(), 4, 512);
    }
    std::lock_guard<std::mutex> lk(mgr.mu);
    if (mgr.stopping) return false;

    auto ait = mgr.active_jobs.find(job.asset_id);
    if (ait != mgr.active_jobs.end()) {
        if (ait->second.revision == job.revision && ait->second.world_epoch == mgr.world_epoch) {
            return false; // Deduplicated: identical asset/revision already queued, in-flight, or ready
        }
        // Revision changed or stale epoch: cancel the superseded job immediately
        if (ait->second.cancel_flag) ait->second.cancel_flag->store(true, std::memory_order_release);
        const uint64_t old_tok = ait->second.job_token;
        mgr.active_jobs.erase(ait);
        for (auto it = mgr.pending_queue.begin(); it != mgr.pending_queue.end(); ) {
            if (it->asset_id == job.asset_id && it->job_token == old_tok) {
                mgr.cancelled_count.fetch_add(1u, std::memory_order_relaxed);
                it = mgr.pending_queue.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = mgr.ready_results.begin(); it != mgr.ready_results.end(); ) {
            if (it->asset_id == job.asset_id && it->job_token == old_tok) {
                mgr.cancelled_count.fetch_add(1u, std::memory_order_relaxed);
                it = mgr.ready_results.erase(it);
            } else {
                ++it;
            }
        }
        mgr.ready_count.store(static_cast<uint32_t>(mgr.ready_results.size()), std::memory_order_release);
    }

    if (mgr.pending_queue.size() >= static_cast<size_t>(max_q)) {
        return false; // Bounded queue full; asset continues rendering via indexed path and retries next frame
    }

    EnsureAsyncMeshletWorkersStarted(mgr);
    job.world_epoch = mgr.world_epoch;
    job.job_token = mgr.next_job_token++;
    job.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    mgr.active_jobs[job.asset_id] = ActiveAsyncMeshletJob{job.revision, job.job_token, job.world_epoch, job.cancel_flag};
    mgr.pending_queue.push_back(std::move(job));
    mgr.cv.notify_one();
    return true;
}

static void CancelAllAsyncMeshletJobs(AsyncMeshletManager& mgr) {
    std::lock_guard<std::mutex> lk(mgr.mu);
    mgr.world_epoch++;
    for (auto& [id, aj] : mgr.active_jobs) {
        if (aj.cancel_flag) aj.cancel_flag->store(true, std::memory_order_release);
    }
    const size_t dropped_pending = mgr.pending_queue.size();
    const size_t dropped_ready = mgr.ready_results.size();
    mgr.pending_queue.clear();
    mgr.ready_results.clear();
    mgr.ready_count.store(0u, std::memory_order_release);
    mgr.active_jobs.clear();
    if (dropped_pending + dropped_ready > 0u) {
        mgr.cancelled_count.fetch_add(static_cast<uint64_t>(dropped_pending + dropped_ready), std::memory_order_relaxed);
    }
}

static void CancelAsyncMeshletJobForAsset(AsyncMeshletManager& mgr, const Uuid7& asset_id) {
    std::lock_guard<std::mutex> lk(mgr.mu);
    auto ait = mgr.active_jobs.find(asset_id);
    if (ait != mgr.active_jobs.end()) {
        if (ait->second.cancel_flag) ait->second.cancel_flag->store(true, std::memory_order_release);
        mgr.active_jobs.erase(ait);
    }
    for (auto it = mgr.pending_queue.begin(); it != mgr.pending_queue.end(); ) {
        if (it->asset_id == asset_id) {
            mgr.cancelled_count.fetch_add(1u, std::memory_order_relaxed);
            it = mgr.pending_queue.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = mgr.ready_results.begin(); it != mgr.ready_results.end(); ) {
        if (it->asset_id == asset_id) {
            mgr.cancelled_count.fetch_add(1u, std::memory_order_relaxed);
            it = mgr.ready_results.erase(it);
        } else {
            ++it;
        }
    }
    mgr.ready_count.store(static_cast<uint32_t>(mgr.ready_results.size()), std::memory_order_release);
}

static void StopAsyncMeshletWorkers(AsyncMeshletManager& mgr) {
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(mgr.mu);
        mgr.stopping = true;
        mgr.world_epoch++;
        for (auto& [id, aj] : mgr.active_jobs) {
            if (aj.cancel_flag) aj.cancel_flag->store(true, std::memory_order_release);
        }
        mgr.pending_queue.clear();
        mgr.ready_results.clear();
        mgr.ready_count.store(0u, std::memory_order_release);
        mgr.active_jobs.clear();
        to_join.swap(mgr.workers);
    }
    mgr.cv.notify_all();
    for (auto& th : to_join) {
        if (th.joinable()) th.join();
    }
    {
        std::lock_guard<std::mutex> lk(mgr.mu);
        mgr.stopping = false;
        mgr.in_flight_workers = 0;
    }
}

static void ReleaseMultiMatSlotMeshlets(RendererCacheState& cs, IRHIDevice* dev, const Uuid7& asset_id) {
    auto it = cs.multi_mat_meshlet_keys.find(asset_id);
    if (it == cs.multi_mat_meshlet_keys.end()) return;
    if (dev) {
        for (const auto& entry : it->second) {
            if (entry.meshlet_id.IsValid()) dev->ReleaseMeshBuffer(entry.meshlet_id);
        }
    }
    cs.multi_mat_meshlet_keys.erase(it);
}

static void DrainReadyAsyncMeshlets(RendererCacheState& cs, UWorld* world, IRHIDevice* dev, int max_pub_per_frame) {
    if (!world || !dev) return;
    auto& mgr = cs.async_meshlets;

    // Detect world reload / switch: cancel any in-flight work from previous worlds immediately
    if (cs.last_world_id.IsValid() && cs.last_world_id != world->ObjectId) {
        CancelAllAsyncMeshletJobs(mgr);
        for (const auto& [aid, entries] : cs.multi_mat_meshlet_keys) {
            for (const auto& e : entries) {
                if (e.meshlet_id.IsValid()) dev->ReleaseMeshBuffer(e.meshlet_id);
            }
        }
        cs.multi_mat_meshlet_keys.clear();
        cs.meshlet_publish_state.clear();
        cs.dynamic_gi_probes.clear();
        cs.last_gi_global_hash = 0;
        cs.last_gi_light_hash = 0;
    }
    cs.last_world_id = world->ObjectId;

    // Lock-free fast path: 0 mutex / 0 heap overhead when nothing is ready
    if (mgr.ready_count.load(std::memory_order_acquire) == 0u) return;
    {
        std::lock_guard<std::mutex> lk(mgr.mu);
        if (mgr.ready_results.empty()) {
            mgr.ready_count.store(0u, std::memory_order_release);
            return;
        }
    }

    // Build live reference sets for the current world only when ready results exist
    auto& live_static_meshes = mgr.scratch_live_static_meshes;
    auto& live_proc_comps = mgr.scratch_live_proc_comps;
    live_static_meshes.clear();
    live_proc_comps.clear();
    for (UPrimitiveComponent* pc : world->PrimitiveComponents) {
        if (!pc || !IsValid(pc)) continue;
        if (pc->PrimitiveKind == EPrimitiveKind::StaticMesh) {
            if (auto* smc = static_cast<UStaticMeshComponent*>(pc); smc->GetStaticMesh()) {
                live_static_meshes.insert(smc->GetStaticMesh()->ObjectId);
            }
        } else if (pc->PrimitiveKind == EPrimitiveKind::ProceduralMesh) {
            live_proc_comps.insert(pc->ObjectId);
        }
    }

    int published_this_frame = 0;
    const int budget = std::max(1, max_pub_per_frame);
    while (published_this_frame < budget) {
        AsyncMeshletJobResult res;
        uint64_t cur_epoch = 0;
        {
            std::lock_guard<std::mutex> lk(mgr.mu);
            if (mgr.ready_results.empty()) {
                mgr.ready_count.store(0u, std::memory_order_release);
                break;
            }
            res = std::move(mgr.ready_results.front());
            mgr.ready_results.pop_front();
            mgr.ready_count.store(static_cast<uint32_t>(mgr.ready_results.size()), std::memory_order_release);
            cur_epoch = mgr.world_epoch;
            auto ait = mgr.active_jobs.find(res.asset_id);
            if (ait != mgr.active_jobs.end() && ait->second.job_token == res.job_token) {
                mgr.active_jobs.erase(ait);
            }
        }

        // Strict epoch, world, liveness, and revision validation before accepting GPU publication
        bool valid_target = (res.world_epoch == cur_epoch && res.world_id == world->ObjectId);
        if (valid_target) {
            if (!res.is_procedural) {
                auto* sm = Cast<UStaticMesh>(ObjectRegistry::Get().FindObjectById(res.asset_id));
                if (!sm || !IsValid(sm) || live_static_meshes.find(res.asset_id) == live_static_meshes.end()) {
                    valid_target = false;
                } else {
                    const uint64_t cur_rev = std::max<uint64_t>(1u, sm->GeometryRevision);
                    if (cur_rev != res.revision) valid_target = false;
                }
            } else {
                auto* pmc = Cast<UProceduralMeshComponent>(ObjectRegistry::Get().FindObjectById(res.owner_component_id));
                if (!pmc || !IsValid(pmc) || live_proc_comps.find(res.owner_component_id) == live_proc_comps.end() ||
                    res.proc_section_index < 0 || res.proc_section_index >= pmc->GetNumSections()) {
                    valid_target = false;
                } else if ((pmc->GeometryRevision + 1u) != res.revision) {
                    valid_target = false;
                }
            }
        }

        if (!valid_target) {
            mgr.cancelled_count.fetch_add(1u, std::memory_order_relaxed);
            continue; // Discarded stale result does not consume per-frame publication budget
        }

        if (!res.ok) {
            cs.meshlet_publish_state[res.asset_id] = PublishedMeshletState{res.revision, res.ddc_key, true};
            continue;
        }

        if (res.is_multi_material) {
            ReleaseMultiMatSlotMeshlets(cs, dev, res.asset_id);
            std::vector<MultiMatMeshletSlotEntry> entries;
            entries.reserve(res.multi_slots.size());
            for (const auto& s : res.multi_slots) {
                Uuid7 skey = Uuid7::New();
                if (dev->UploadMeshletMesh(skey, s.mesh)) {
                    entries.push_back(MultiMatMeshletSlotEntry{
                        s.section_index, s.material_slot, skey, s.first_index, s.index_count});
                }
            }
            if (!entries.empty()) {
                cs.multi_mat_meshlet_keys[res.asset_id] = std::move(entries);
                cs.meshlet_publish_state[res.asset_id] = PublishedMeshletState{res.revision, res.ddc_key, false};
                mgr.published_count.fetch_add(1u, std::memory_order_relaxed);
                published_this_frame++;
            } else {
                cs.meshlet_publish_state[res.asset_id] = PublishedMeshletState{res.revision, res.ddc_key, true};
            }
        } else {
            if (dev->UploadMeshletMesh(res.asset_id, res.single_mesh)) {
                cs.meshlet_publish_state[res.asset_id] = PublishedMeshletState{res.revision, res.ddc_key, false};
                mgr.published_count.fetch_add(1u, std::memory_order_relaxed);
                published_this_frame++;
            } else {
                cs.meshlet_publish_state[res.asset_id] = PublishedMeshletState{res.revision, res.ddc_key, true};
            }
        }
    }
}

static void AppendTextQuads(std::vector<GpuHudQuad>& out, const FString& text,
                            float x, float y, float scale, const FLinearColor& color) {
    const auto& atlas = FVioFontAtlas::GetDefault();
    const float cellH = 16.f * scale;
    const float cellW = cellH;
    float cx = x;
    for (char ch : text) {
        int code = static_cast<unsigned char>(ch);
        if (code < 32 || code > 127) code = 32;
        const FVioGlyphMetrics gm = atlas.GetGlyph(code);
        if (code != 32) {
            out.push_back({cx, y, cellW, cellH, color.R, color.G, color.B, color.A,
                           gm.u0, gm.v0, gm.u1, gm.v1, 2u});
        }
        cx += gm.advance_ratio * cellH;
    }
}

} // namespace

Renderer::~Renderer() { Shutdown(); }

bool Renderer::Initialize(int width, int height, bool headless, void* native_handle,
                          RHIBackendPreference backend_pref) {
    last_init_error_.clear();
    auto& cs = CacheState();
    JoinAsyncShaderThreads(cs, true);
    StopAsyncMeshletWorkers(cs.async_meshlets);
    cs.shutting_down.store(false, std::memory_order_release);
    width_ = width;
    height_ = height;
    switch (backend_pref) {
        case RHIBackendPreference::Metal3:
#if defined(__APPLE__)
            device_ = CreateMetalRHIDevice();
#else
            device_.reset();
#endif
            break;
        case RHIBackendPreference::DirectX12:
            device_ = CreateDX12RHIDevice();
            break;
        case RHIBackendPreference::CUDA:
            device_ = CreateCudaRHIDevice();
            break;
        case RHIBackendPreference::Vulkan:
            device_ = CreateVulkanRHIDevice();
            break;
        case RHIBackendPreference::Auto:
        default:
#if defined(__APPLE__)
            device_ = CreateMetalRHIDevice();
#elif defined(_WIN32)
            device_ = CreateDX12RHIDevice();
#else
            device_ = CreateCudaRHIDevice();
#endif
            break;
    }
    if (!device_) {
        last_init_error_ = "Requested RHI backend is unavailable on this host";
        return false;
    }
    cs.skinned_refs.clear();
    cs.skinned_inst_ready.clear();
    cs.skinned_bound_asset.clear();
    cs.skinned_last_used_frame.clear();
    cs.static_revisions.clear();
    pending_custom_skinned_inputs_.clear();
    custom_skinned_asset_revs_.clear();
    cs.meshlet_publish_state.clear();
    cs.multi_mat_meshlet_keys.clear();
    cs.last_world_id = Uuid7::Nil();
    cs.async_meshlets.published_count.store(0u, std::memory_order_release);
    cs.async_meshlets.cancelled_count.store(0u, std::memory_order_release);
    cs.prev_comp_models.Clear();
    cs.prev_comp_bones.clear();
    cs.prev_comp_bones_moved.clear();
    cs.pick_world_id = Uuid7::Nil();
    cs.pick_id_to_actor_vec.clear();
    cs.actor_to_pick_id.Clear();
    cs.mat_name_flags.clear();
    cs.frame_mat_cache.Reset();
    cs.frame_sm_cache.Reset();
    cs.frame_tex_demands.Reset();
    cs.cvars = RendererCachedCVars{};
    cs.last_synced_pool_mb = -1;
    cs.cached_rss_mb = 0.0;
    cs.cached_gpu_mb = 0.0;
    cs.failed_custom_shaders.clear();
    cs.rt_blas_built.clear();
    cs.tex_mean_albedo.clear();
    cs.tex_stream_assets.clear();
    cs.last_rt_hash = 0;
    cs.rt_stats = {};
    cs.rt_quality_ctrl = {};
    cs.rt_ema_reset_countdown = 0u;
    cs.smoothed_gpu_ms = 0.0;
    cs.has_rendered_frame = false;
    last_submitted_rt_metadata_ = FVioCaptureRtMetadata{};
    last_synced_ts_cvar_ = 1;
    last_synced_prof_cvar_ = 0;
    cs.streaming_pool.Clear();
    cs.uploaded_sdf_id = Uuid7::Nil();
    cs.uploaded_probe_grid_id = Uuid7::Nil();
    cs.uploaded_probe_scale = 1.0f;
    cs.default_slot_tex_cache.clear();
    cs.dynamic_gi_probes.clear();
    cs.last_gi_frame = 0;
    cs.last_gi_global_hash = 0;
    cs.last_gi_light_hash = 0;
    cs.frame_counter = 0;
    cs.prev_frame_tris = 0;
    cs.rt_blas_backlog = false;
    cs.has_prev_vp = false;
    cs.has_prev_world_time = false;
    cs.prev_world_time = 0.0;
    cs.prev_cam_quat = FQuat::Identity;
    for (uint32_t s = 0; s < 4u; ++s) cs.pt_shadow_slot_used[s] = false;
    last_synced_ts_cvar_ = 1;
    last_synced_prof_cvar_ = 0;

    if (!device_->Initialize(width, height, headless, native_handle)) {
        last_init_error_ = device_->LastInitError();
        if (last_init_error_.empty()) {
            last_init_error_ = "GPU renderer backend failed to initialize";
        }
        device_.reset();
        return false;
    }
    return true;
}

void Renderer::Resize(int width, int height) {
    width_ = width;
    height_ = height;
    if (device_) device_->Resize(width, height);
}

void Renderer::AttachWorld(UWorld* world) {
    if (!world || !device_) return;
    if (bound_sim_world_id_.IsValid() && bound_sim_world_id_ != world->ObjectId) {
        if (auto* prev_w = Cast<UWorld>(ObjectRegistry::Get().FindObjectById(bound_sim_world_id_))) {
            if (prev_w->GpuSimDevice == device_.get()) prev_w->GpuSimDevice = nullptr;
        }
    }
    world->GpuSimDevice = device_.get();
    bound_sim_world_id_ = world->ObjectId;
}

void Renderer::Shutdown() {
    if (bound_sim_world_id_.IsValid()) {
        if (auto* prev_w = Cast<UWorld>(ObjectRegistry::Get().FindObjectById(bound_sim_world_id_))) {
            if (prev_w->GpuSimDevice == device_.get()) prev_w->GpuSimDevice = nullptr;
        }
        bound_sim_world_id_ = Uuid7::Nil();
    }
    auto& cs = CacheState();
    JoinAsyncShaderThreads(cs, true);
    StopAsyncMeshletWorkers(cs.async_meshlets);
    cs.skinned_refs.clear();
    cs.skinned_inst_ready.clear();
    cs.skinned_bound_asset.clear();
    cs.skinned_last_used_frame.clear();
    cs.static_revisions.clear();
    pending_custom_skinned_inputs_.clear();
    custom_skinned_asset_revs_.clear();
    cs.meshlet_publish_state.clear();
    cs.multi_mat_meshlet_keys.clear();
    cs.last_world_id = Uuid7::Nil();
    cs.prev_comp_models.Clear();
    cs.prev_comp_bones.clear();
    cs.prev_comp_bones_moved.clear();
    cs.pick_world_id = Uuid7::Nil();
    cs.pick_id_to_actor_vec.clear();
    cs.actor_to_pick_id.Clear();
    cs.mat_name_flags.clear();
    cs.frame_mat_cache.Reset();
    cs.frame_sm_cache.Reset();
    cs.frame_tex_demands.Reset();
    cs.cvars = RendererCachedCVars{};
    cs.last_synced_pool_mb = -1;
    cs.cached_rss_mb = 0.0;
    cs.cached_gpu_mb = 0.0;
    cs.failed_custom_shaders.clear();
    cs.rt_blas_built.clear();
    cs.tex_mean_albedo.clear();
    cs.tex_stream_assets.clear();
    cs.last_rt_hash = 0;
    cs.rt_stats = {};
    cs.rt_quality_ctrl = {};
    cs.rt_ema_reset_countdown = 0u;
    cs.smoothed_gpu_ms = 0.0;
    cs.has_rendered_frame = false;
    last_submitted_rt_metadata_ = FVioCaptureRtMetadata{};
    last_synced_ts_cvar_ = 1;
    last_synced_prof_cvar_ = 0;
    cs.streaming_pool.Clear();
    cs.uploaded_sdf_id = Uuid7::Nil();
    cs.uploaded_probe_grid_id = Uuid7::Nil();
    cs.uploaded_probe_scale = 1.0f;
    cs.default_slot_tex_cache.clear();
    cs.dynamic_gi_probes.clear();
    cs.last_gi_frame = 0;
    cs.last_gi_global_hash = 0;
    cs.last_gi_light_hash = 0;
    cs.frame_counter = 0;
    cs.prev_frame_tris = 0;
    cs.rt_blas_backlog = false;
    cs.has_prev_vp = false;
    cs.has_prev_world_time = false;
    cs.prev_world_time = 0.0;
    cs.prev_cam_quat = FQuat::Identity;
    for (uint32_t s = 0; s < 4u; ++s) cs.pt_shadow_slot_used[s] = false;
    cs.tmp_verts.clear();
    cs.tmp_skin_verts.clear();
    cs.tmp_indices.clear();
    if (device_) {
        device_->Shutdown();
        device_.reset();
    }
}

GpuRayTracingCapabilities ClassifyRayTracingCapabilities(const GpuRayTracingProbeInput& in) {
    GpuRayTracingCapabilities out{};
    if (!in.available) {
        out.acceleration_reason = "device_unavailable";
        return out;
    }
    if (in.is_paravirtual) {
        out.acceleration_reason = "paravirtual_gpu_unsupported";
        return out;
    }
    if (in.is_software_adapter) {
        out.acceleration_reason = "software_adapter_unsupported";
        return out;
    }

    auto toLower = [](const std::string& s) {
        std::string r = s;
        for (char& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return r;
    };
    const std::string lname = toLower(in.device_name);
    auto hasSub = [&](const char* needle) { return lname.find(needle) != std::string::npos; };

    auto classifyVendorDevice = [&](const char* api_prefix) -> std::pair<ERayTracingAccelerationTier, std::string> {
        const bool is_nvidia = (in.vendor_id == 0x10DEu) || hasSub("nvidia") || hasSub("geforce") || hasSub("quadro");
        const bool is_amd    = (in.vendor_id == 0x1002u) || hasSub("amd") || hasSub("radeon");
        const bool is_intel  = (in.vendor_id == 0x8086u) || hasSub("intel");
        if (is_nvidia) {
            if (hasSub("rtx") || hasSub("l40") || hasSub(" l4") || hasSub("a40") || hasSub("a10") ||
                hasSub("a16") || hasSub("a6000") || hasSub("a5000") || hasSub("a4000") || hasSub("a2000")) {
                return {ERayTracingAccelerationTier::DedicatedHardware, std::string(api_prefix) + "_nvidia_rtx_dedicated"};
            }
            if (hasSub("gtx")) {
                return {ERayTracingAccelerationTier::ShaderEmulated, std::string(api_prefix) + "_nvidia_gtx_shader_emulated"};
            }
            return {ERayTracingAccelerationTier::Unknown, std::string(api_prefix) + "_nvidia_unrecognized_unknown"};
        }
        if (is_amd) {
            if (hasSub("rx 6") || hasSub("rx 7") || hasSub("rx 8") || hasSub("rx 9") ||
                hasSub("w6") || hasSub("w7") || hasSub("pro w")) {
                return {ERayTracingAccelerationTier::DedicatedHardware, std::string(api_prefix) + "_amd_rdna_dedicated"};
            }
            return {ERayTracingAccelerationTier::Unknown, std::string(api_prefix) + "_amd_unrecognized_unknown"};
        }
        if (is_intel) {
            if (hasSub("arc")) {
                return {ERayTracingAccelerationTier::DedicatedHardware, std::string(api_prefix) + "_intel_arc_dedicated"};
            }
            return {ERayTracingAccelerationTier::Unknown, std::string(api_prefix) + "_intel_unrecognized_unknown"};
        }
        return {ERayTracingAccelerationTier::Unknown, std::string(api_prefix) + "_unrecognized_adapter_unknown"};
    };

    switch (in.backend) {
        case RHIBackendType::Metal3: {
            if (!in.api_supported) {
                out.acceleration_reason = "metal_raytracing_api_unsupported";
                return out;
            }
            out.api_supported = true;
            out.api_name = "metal_raytracing";
            if (in.supports_apple9_plus) {
                out.acceleration_tier = ERayTracingAccelerationTier::DedicatedHardware;
                out.acceleration_reason = "metal_apple9_dedicated_intersector";
            } else if (in.is_apple_gpu) {
                out.acceleration_tier = ERayTracingAccelerationTier::ShaderEmulated;
                out.acceleration_reason = "metal_pre_apple9_shader_intersection";
            } else {
                out.acceleration_tier = ERayTracingAccelerationTier::Unknown;
                out.acceleration_reason = "metal_unrecognized_gpu_family_unknown";
            }
            return out;
        }
        case RHIBackendType::DirectX12: {
            if (!in.api_supported || in.dxr_tier < 11u) {
                out.acceleration_reason = (in.dxr_tier == 10u) ? "dxr_1_0_inline_rayquery_unsupported" : "dxr_api_unsupported";
                return out;
            }
            out.api_supported = true;
            out.api_name = "dxr_1_1";
            const auto [tier, reason] = classifyVendorDevice("dxr_1_1");
            out.acceleration_tier = tier;
            out.acceleration_reason = reason;
            return out;
        }
        case RHIBackendType::Vulkan: {
            if (!in.api_supported) {
                out.acceleration_reason = "vulkan_rt_extensions_unsupported";
                return out;
            }
            out.api_supported = true;
            out.api_name = "vulkan_khr_ray_query";
            if (in.supports_apple9_plus) {
                out.acceleration_tier = ERayTracingAccelerationTier::DedicatedHardware;
                out.acceleration_reason = "vulkan_apple9_dedicated_intersector";
            } else if (in.is_apple_gpu) {
                out.acceleration_tier = ERayTracingAccelerationTier::ShaderEmulated;
                out.acceleration_reason = "vulkan_pre_apple9_shader_intersection";
            } else {
                const auto [tier, reason] = classifyVendorDevice("vulkan_khr_ray_query");
                out.acceleration_tier = tier;
                out.acceleration_reason = reason;
            }
            return out;
        }
        case RHIBackendType::CUDA: {
            out.acceleration_reason = "cuda_rt_unsupported";
            return out;
        }
    }
    return out;
}

static void PopulateRtBudgetForTier(GpuRtBudget& b, const GpuRtBudgetInput& in) {
    if (b.tier == ERayTracingQualityTier::Off) {
        b.resolution_divisor                   = 0u;
        b.internal_width                       = 0u;
        b.internal_height                      = 0u;
        b.sky_visibility_rays_per_sample       = 0u;
        b.short_ao_rays_per_sample             = 0u;
        b.shadow_rays_per_px                   = 0u;
        b.refl_rays_per_px                     = 0u;
        b.max_reflection_bounces               = 0u;
        b.gi_candidates_per_px                 = 0u;
        b.secondary_visibility_rays_per_sample = 0u;
        b.max_rays_per_internal_sample         = 0u;
        b.max_rays_per_pixel                   = 0u;
        b.max_rays_per_display_pixel_avg       = 0.0;
        b.max_bounces                          = 0u;
        b.multibounce_enabled                  = false;
        b.restir_enabled                       = false;
        b.denoise_enabled                      = false;
        return;
    }
    const uint32_t rw = std::max(1u, in.render_width);
    const uint32_t rh = std::max(1u, in.render_height);
    if (b.tier == ERayTracingQualityTier::Low) {
        b.resolution_divisor                   = 4u;
        b.internal_width                       = std::max(1u, rw / 4u);
        b.internal_height                      = std::max(1u, rh / 4u);
        b.sky_visibility_rays_per_sample       = 1u;
        b.short_ao_rays_per_sample             = 1u;
        b.shadow_rays_per_px                   = b.sky_visibility_rays_per_sample + b.short_ao_rays_per_sample;
        b.refl_rays_per_px                     = 1u;
        b.max_reflection_bounces               = 1u;
        b.gi_candidates_per_px                 = 0u;
        b.secondary_visibility_rays_per_sample = 0u;
        b.max_bounces                          = 1u;
        b.multibounce_enabled                  = false;
        b.restir_enabled                       = false;
        b.denoise_enabled                      = in.allow_denoise;
    } else if (b.tier == ERayTracingQualityTier::Medium) {
        b.resolution_divisor                   = 2u;
        b.internal_width                       = std::max(1u, rw / 2u);
        b.internal_height                      = std::max(1u, rh / 2u);
        b.sky_visibility_rays_per_sample       = 1u;
        b.short_ao_rays_per_sample             = 1u;
        b.shadow_rays_per_px                   = b.sky_visibility_rays_per_sample + b.short_ao_rays_per_sample;
        b.refl_rays_per_px                     = 1u;
        b.max_reflection_bounces               = 1u;
        b.gi_candidates_per_px                 = in.allow_multibounce ? 1u : 0u;
        b.secondary_visibility_rays_per_sample = in.allow_multibounce ? (1u + b.gi_candidates_per_px) : 0u;
        b.max_bounces                          = 1u;
        b.multibounce_enabled                  = in.allow_multibounce;
        b.restir_enabled                       = false;
        b.denoise_enabled                      = in.allow_denoise;
    } else {
        b.resolution_divisor                   = 2u;
        b.internal_width                       = std::max(1u, rw / 2u);
        b.internal_height                      = std::max(1u, rh / 2u);
        b.sky_visibility_rays_per_sample       = 1u;
        b.short_ao_rays_per_sample             = 1u;
        b.shadow_rays_per_px                   = b.sky_visibility_rays_per_sample + b.short_ao_rays_per_sample;
        b.refl_rays_per_px                     = in.allow_multibounce ? 2u : 1u;
        b.max_reflection_bounces               = in.allow_multibounce ? 2u : 1u;
        b.gi_candidates_per_px                 = in.allow_multibounce ? (in.allow_restir ? 2u : 1u) : 0u;
        b.secondary_visibility_rays_per_sample = in.allow_multibounce ? (1u + b.gi_candidates_per_px) : 0u;
        b.max_bounces                          = b.max_reflection_bounces;
        b.multibounce_enabled                  = in.allow_multibounce;
        b.restir_enabled                       = in.allow_multibounce && in.allow_restir;
        b.denoise_enabled                      = in.allow_denoise;
    }
    b.max_rays_per_internal_sample = b.sky_visibility_rays_per_sample +
                                     b.short_ao_rays_per_sample +
                                     b.refl_rays_per_px +
                                     b.gi_candidates_per_px +
                                     b.secondary_visibility_rays_per_sample;
    b.max_rays_per_pixel = b.max_rays_per_internal_sample;
    const double disp_px = static_cast<double>(static_cast<uint64_t>(rw) * static_cast<uint64_t>(rh));
    const double rt_samples = static_cast<double>(static_cast<uint64_t>(b.internal_width) * static_cast<uint64_t>(b.internal_height));
    b.max_rays_per_display_pixel_avg = (disp_px > 0.0)
        ? (static_cast<double>(b.max_rays_per_internal_sample) * rt_samples / disp_px)
        : 0.0;
}

GpuRtBudget SelectRayTracingBudget(const GpuRtBudgetInput& in) {
    GpuRtBudget b{};
    if (!in.caps.api_supported ||
        in.caps.acceleration_tier == ERayTracingAccelerationTier::Unsupported) {
        b.tier = ERayTracingQualityTier::Off;
        b.selection_reason = "backend_rt_api_unsupported";
        PopulateRtBudgetForTier(b, in);
        return b;
    }
    if (in.rt_cvar_mode <= 0) {
        b.tier = ERayTracingQualityTier::Off;
        b.selection_reason = "disabled_by_r_raytracing_0";
        PopulateRtBudgetForTier(b, in);
        return b;
    }
    if (in.quality_override == 0) {
        b.tier = ERayTracingQualityTier::Off;
        b.selection_reason = "disabled_by_r_raytracing_quality_0";
        PopulateRtBudgetForTier(b, in);
        return b;
    }

    const double target_ms = std::max(1.0, in.target_frame_ms);
    if (in.quality_override >= 1 && in.quality_override <= 3) {
        if (in.quality_override == 1) {
            b.tier = ERayTracingQualityTier::Low;
            b.selection_reason = "user_quality_override_low";
        } else if (in.quality_override == 2) {
            b.tier = ERayTracingQualityTier::Medium;
            b.selection_reason = "user_quality_override_medium";
        } else {
            b.tier = ERayTracingQualityTier::High;
            b.selection_reason = "user_quality_override_high";
        }
    } else if (in.rt_cvar_mode >= 2) {
        b.tier = in.allow_multibounce ? ERayTracingQualityTier::High : ERayTracingQualityTier::Medium;
        b.selection_reason = "user_forced_r_raytracing_override";
    } else {
        switch (in.caps.acceleration_tier) {
            case ERayTracingAccelerationTier::DedicatedHardware:
                if (in.measured_gpu_ms > target_ms * 1.50) {
                    b.tier = ERayTracingQualityTier::Low;
                    b.selection_reason = "auto_dedicated_hw_heavy_frame_time_low";
                } else if (in.measured_gpu_ms > target_ms * 1.05) {
                    b.tier = ERayTracingQualityTier::Medium;
                    b.selection_reason = "auto_dedicated_hw_over_budget_medium";
                } else {
                    b.tier = ERayTracingQualityTier::High;
                    b.selection_reason = "auto_dedicated_hw_within_budget_high";
                }
                break;
            case ERayTracingAccelerationTier::ShaderEmulated:
                if (in.measured_gpu_ms > target_ms * 1.15) {
                    b.tier = ERayTracingQualityTier::Low;
                    b.selection_reason = "auto_shader_emulated_over_budget_low";
                } else {
                    b.tier = ERayTracingQualityTier::Medium;
                    b.selection_reason = "auto_shader_emulated_within_budget_medium";
                }
                break;
            case ERayTracingAccelerationTier::Unknown:
                b.tier = ERayTracingQualityTier::Low;
                b.selection_reason = (in.measured_gpu_ms > target_ms)
                    ? "auto_unknown_hw_over_budget_low"
                    : "auto_unknown_hw_conservative_low";
                break;
            case ERayTracingAccelerationTier::Unsupported:
                b.tier = ERayTracingQualityTier::Off;
                b.selection_reason = "backend_rt_api_unsupported";
                PopulateRtBudgetForTier(b, in);
                return b;
        }
    }

    PopulateRtBudgetForTier(b, in);
    return b;
}

GpuRtBudget SelectRayTracingBudgetAdaptive(const GpuRtBudgetInput& in,
                                           double now_s,
                                           GpuRtQualityControllerState& state) {
    state.tier_changed_this_frame = false;
    state.frame_index++;

    auto clearRejectedMemory = [&]() {
        for (int i = 0; i < 4; ++i) {
            state.tier_rejected[i] = false;
            state.rejected_tier_cost_ms[i] = 0.0;
            state.rejected_tier_lower_baseline_ms[i] = 0.0;
            state.rejected_tier_lower_baseline_captured[i] = false;
            state.rejected_tier_time_s[i] = -1e9;
            state.lower_settle_frames[i] = 0u;
        }
    };

    auto recordTransition = [&](GpuRtBudget& b, bool is_auto) {
        const ERayTracingQualityTier prev_tier = state.current_tier;
        const bool tier_changed = state.initialized && (b.tier != prev_tier);
        if (tier_changed) {
            state.total_transitions++;
            state.tier_changed_this_frame = true;
            if (is_auto && state.current_is_auto) {
                state.auto_transitions++;
            }
            if (b.tier != ERayTracingQualityTier::Off &&
                state.last_resolution_divisor != 0u &&
                b.resolution_divisor != state.last_resolution_divisor) {
                state.grid_resize_transitions++;
            }
            state.last_transition_reason = b.selection_reason;
        } else if (!state.initialized) {
            state.last_transition_reason = b.selection_reason;
        }
        state.initialized = true;
        state.current_tier = b.tier;
        state.current_is_auto = is_auto;
        if (b.tier != ERayTracingQualityTier::Off && b.resolution_divisor > 0u) {
            state.last_resolution_divisor = b.resolution_divisor;
        }
    };

    const bool is_explicit_non_auto =
        !in.caps.api_supported ||
        in.caps.acceleration_tier == ERayTracingAccelerationTier::Unsupported ||
        in.rt_cvar_mode <= 0 ||
        in.rt_cvar_mode >= 2 ||
        (in.quality_override >= 0 && in.quality_override <= 3);

    if (is_explicit_non_auto) {
        GpuRtBudget b = SelectRayTracingBudget(in);
        state.over_budget_streak = 0u;
        state.headroom_streak = 0u;
        state.settle_frames_remaining = 0u;
        if (b.tier == ERayTracingQualityTier::Off) {
            clearRejectedMemory();
        }
        state.last_target_frame_ms = std::max(1.0, in.target_frame_ms);
        state.last_render_width = in.render_width;
        state.last_render_height = in.render_height;
        recordTransition(b, false);
        return b;
    }

    // Automatic mode: asymmetric hysteresis, sustained headroom, cooldown, and rejected-tier cost memory
    const double target_ms = std::max(1.0, in.target_frame_ms);
    ERayTracingQualityTier max_auto_tier = ERayTracingQualityTier::Low;
    if (in.caps.acceleration_tier == ERayTracingAccelerationTier::DedicatedHardware) {
        max_auto_tier = ERayTracingQualityTier::High;
    } else if (in.caps.acceleration_tier == ERayTracingAccelerationTier::ShaderEmulated) {
        max_auto_tier = ERayTracingQualityTier::Medium;
    }

    auto stepDown = [](ERayTracingQualityTier t) -> ERayTracingQualityTier {
        if (t == ERayTracingQualityTier::High) return ERayTracingQualityTier::Medium;
        return ERayTracingQualityTier::Low;
    };
    auto stepUp = [](ERayTracingQualityTier t, ERayTracingQualityTier max_t) -> ERayTracingQualityTier {
        ERayTracingQualityTier next = t;
        if (t == ERayTracingQualityTier::Low) next = ERayTracingQualityTier::Medium;
        else if (t == ERayTracingQualityTier::Medium) next = ERayTracingQualityTier::High;
        return (static_cast<uint8_t>(next) <= static_cast<uint8_t>(max_t)) ? next : max_t;
    };

    // Entering automatic mode fresh or resuming from explicit override / off
    if (!state.initialized || !state.current_is_auto || state.current_tier == ERayTracingQualityTier::Off) {
        GpuRtBudget b{};
        b.tier = max_auto_tier;
        b.selection_reason = std::string(state.initialized ? "auto_resumed_" : "auto_initial_") +
                             RayTracingQualityTierName(b.tier);
        PopulateRtBudgetForTier(b, in);
        state.over_budget_streak = 0u;
        state.headroom_streak = 0u;
        state.settle_frames_remaining = 3u;
        state.last_auto_switch_time_s = now_s - 10.0;
        state.frames_since_auto_switch = 12u;
        state.last_target_frame_ms = target_ms;
        state.last_render_width = in.render_width;
        state.last_render_height = in.render_height;
        recordTransition(b, true);
        return b;
    }

    // Relax cooldown when target frame budget explicitly increases or render area drops noticeably
    const uint64_t cur_area = static_cast<uint64_t>(in.render_width) * static_cast<uint64_t>(in.render_height);
    const uint64_t prev_area = static_cast<uint64_t>(state.last_render_width) * static_cast<uint64_t>(state.last_render_height);
    if (target_ms > state.last_target_frame_ms * 1.10 ||
        (prev_area > 0u && cur_area * 10u < prev_area * 8u)) {
        state.last_auto_switch_time_s = now_s - 10.0;
        state.frames_since_auto_switch = 12u;
    }
    state.last_target_frame_ms = target_ms;
    state.last_render_width = in.render_width;
    state.last_render_height = in.render_height;

    ERayTracingQualityTier cur = state.current_tier;
    if (static_cast<uint8_t>(cur) > static_cast<uint8_t>(max_auto_tier)) {
        cur = max_auto_tier;
    }
    state.frames_since_auto_switch++;

    // Post-transition settle window so stale triple-buffered GPU timings don't trigger immediate churn
    if (state.settle_frames_remaining > 0u) {
        state.settle_frames_remaining--;
        GpuRtBudget b{};
        b.tier = cur;
        b.selection_reason = std::string("auto_settling_") + RayTracingQualityTierName(cur);
        PopulateRtBudgetForTier(b, in);
        recordTransition(b, true);
        return b;
    }

    constexpr uint32_t kDemoteConsecutiveFrames = 3u;
    constexpr uint32_t kSevereDemoteConsecutiveFrames = 2u;
    constexpr uint32_t kPromoteConsecutiveFrames = 12u;
    constexpr uint64_t kMinFramesBetweenAutoSwitches = 12u;
    constexpr double   kMinAutoSwitchCooldownSec = 1.5;
    constexpr double   kPromoteHeadroomRatio = 0.72;
    constexpr double   kPredictedHigherSafetyRatio = 0.90;

    // Capture settled lower-tier baseline cost for a recently rejected next-higher tier
    const ERayTracingQualityTier next_tier = stepUp(cur, max_auto_tier);
    const uint8_t next_idx = static_cast<uint8_t>(next_tier);
    if (next_tier != cur &&
        state.tier_rejected[next_idx] &&
        !state.rejected_tier_lower_baseline_captured[next_idx] &&
        in.measured_gpu_ms > 0.0) {
        state.lower_settle_frames[next_idx]++;
        if (state.lower_settle_frames[next_idx] >= 3u) {
            state.rejected_tier_lower_baseline_ms[next_idx] = in.measured_gpu_ms;
            state.rejected_tier_lower_baseline_captured[next_idx] = true;
        }
    }

    // 1. Demotion check (sustained overload above demotion threshold; ignores 1-frame spikes)
    if (cur != ERayTracingQualityTier::Low && in.measured_gpu_ms > 0.0) {
        const double demote_ratio = (cur == ERayTracingQualityTier::High) ? 1.10 : 1.15;
        if (in.measured_gpu_ms > target_ms * demote_ratio) {
            state.over_budget_streak++;
            state.headroom_streak = 0u;
            const uint32_t need_streak = (in.measured_gpu_ms > target_ms * 1.50)
                ? kSevereDemoteConsecutiveFrames : kDemoteConsecutiveFrames;
            if (state.over_budget_streak >= need_streak) {
                const uint8_t cur_idx = static_cast<uint8_t>(cur);
                state.tier_rejected[cur_idx] = true;
                state.rejected_tier_cost_ms[cur_idx] = in.measured_gpu_ms;
                state.rejected_tier_lower_baseline_ms[cur_idx] = 0.0;
                state.rejected_tier_lower_baseline_captured[cur_idx] = false;
                state.lower_settle_frames[cur_idx] = 0u;
                state.rejected_tier_time_s[cur_idx] = now_s;

                const ERayTracingQualityTier lower = stepDown(cur);
                state.over_budget_streak = 0u;
                state.headroom_streak = 0u;
                state.settle_frames_remaining = 3u;
                state.last_auto_switch_time_s = now_s;
                state.frames_since_auto_switch = 0u;

                GpuRtBudget b{};
                b.tier = lower;
                b.selection_reason = std::string("auto_demoted_sustained_overload_") + RayTracingQualityTierName(lower);
                PopulateRtBudgetForTier(b, in);
                recordTransition(b, true);
                return b;
            }
            GpuRtBudget b{};
            b.tier = cur;
            b.selection_reason = std::string("auto_") + RayTracingQualityTierName(cur) + "_over_budget_confirming";
            PopulateRtBudgetForTier(b, in);
            recordTransition(b, true);
            return b;
        } else {
            state.over_budget_streak = 0u;
        }
    } else {
        state.over_budget_streak = 0u;
    }

    // 2. Promotion check (sustained headroom + cooldown + remembered rejected-tier cost guard)
    if (next_tier != cur && in.measured_gpu_ms > 0.0) {
        double predicted_higher_ms = in.measured_gpu_ms * 1.25;
        if (state.tier_rejected[next_idx]) {
            if (state.rejected_tier_lower_baseline_captured[next_idx] &&
                state.rejected_tier_lower_baseline_ms[next_idx] > 1e-3) {
                const double ratio = std::clamp(
                    state.rejected_tier_cost_ms[next_idx] / state.rejected_tier_lower_baseline_ms[next_idx],
                    1.25, 4.0);
                predicted_higher_ms = in.measured_gpu_ms * ratio;
            } else {
                predicted_higher_ms = std::max(state.rejected_tier_cost_ms[next_idx], in.measured_gpu_ms * 1.6);
            }
        }

        const bool below_headroom = (in.measured_gpu_ms <= target_ms * kPromoteHeadroomRatio);
        const bool predicted_fits = (predicted_higher_ms <= target_ms * kPredictedHigherSafetyRatio);
        if (below_headroom && predicted_fits) {
            state.headroom_streak++;
            const bool cooldown_ok =
                ((now_s - state.last_auto_switch_time_s) >= kMinAutoSwitchCooldownSec) &&
                (state.frames_since_auto_switch >= kMinFramesBetweenAutoSwitches);
            if (cooldown_ok && state.headroom_streak >= kPromoteConsecutiveFrames) {
                state.tier_rejected[next_idx] = false;
                state.rejected_tier_cost_ms[next_idx] = 0.0;
                state.rejected_tier_lower_baseline_ms[next_idx] = 0.0;
                state.rejected_tier_lower_baseline_captured[next_idx] = false;
                state.lower_settle_frames[next_idx] = 0u;
                state.over_budget_streak = 0u;
                state.headroom_streak = 0u;
                state.settle_frames_remaining = 3u;
                state.last_auto_switch_time_s = now_s;
                state.frames_since_auto_switch = 0u;

                GpuRtBudget b{};
                b.tier = next_tier;
                b.selection_reason = std::string("auto_promoted_sustained_headroom_") + RayTracingQualityTierName(next_tier);
                PopulateRtBudgetForTier(b, in);
                recordTransition(b, true);
                return b;
            }
            GpuRtBudget b{};
            b.tier = cur;
            b.selection_reason = std::string("auto_") + RayTracingQualityTierName(cur) + "_waiting_headroom_cooldown";
            PopulateRtBudgetForTier(b, in);
            recordTransition(b, true);
            return b;
        } else {
            state.headroom_streak = 0u;
            GpuRtBudget b{};
            b.tier = cur;
            if (state.tier_rejected[next_idx] && below_headroom && !predicted_fits) {
                b.selection_reason = std::string("auto_") + RayTracingQualityTierName(cur) + "_held_rejected_higher_tier_cost";
            } else {
                b.selection_reason = std::string("auto_") + RayTracingQualityTierName(cur) + "_steady";
            }
            PopulateRtBudgetForTier(b, in);
            recordTransition(b, true);
            return b;
        }
    }

    GpuRtBudget b{};
    b.tier = cur;
    b.selection_reason = std::string("auto_") + RayTracingQualityTierName(cur) + "_steady";
    PopulateRtBudgetForTier(b, in);
    recordTransition(b, true);
    return b;
}

void ResolveGpuStagePassTimings(const GpuStageTimingResolveInput& in,
                                std::vector<PassTimingEntry>& out_passes,
                                GpuFrameTimingSummary& out_summary) {
    out_passes.clear();
    out_passes.reserve(in.passes.size());
    out_summary = GpuFrameTimingSummary{};
    out_summary.frame_sequence = in.frame_sequence;
    out_summary.explicit_profiling_active = in.explicit_profiling_active;
    out_summary.stage_boundary_counters_supported = in.stage_counters_supported;
    out_summary.stage_boundary_counters_enabled = in.stage_counters_enabled;
    out_summary.pending_gpu_completion = false;
    out_summary.has_command_buffer_gpu_ms = in.has_command_buffer_gpu_ms && (in.command_buffer_gpu_ms > 0.0);
    out_summary.command_buffer_gpu_ms = out_summary.has_command_buffer_gpu_ms ? in.command_buffer_gpu_ms : 0.0;

    GpuClockCalibration cal{};
    if (in.gpu_end_ticks > in.gpu_start_ticks && in.cpu_end_ns > in.cpu_start_ns) {
        cal.valid = true;
        cal.method = "paired_cpu_gpu_timestamps";
        cal.cpu_start_ns = in.cpu_start_ns;
        cal.cpu_end_ns = in.cpu_end_ns;
        cal.gpu_start_ticks = in.gpu_start_ticks;
        cal.gpu_end_ticks = in.gpu_end_ticks;
        cal.ns_per_gpu_tick = static_cast<double>(in.cpu_end_ns - in.cpu_start_ns) /
                              static_cast<double>(in.gpu_end_ticks - in.gpu_start_ticks);
    }
    out_summary.clock_calibration = cal;
    const double ms_per_tick = cal.valid ? (cal.ns_per_gpu_tick * 1e-6) : 0.0;

    const bool counters_usable = in.stage_counters_supported && in.stage_counters_enabled &&
                                 cal.valid && in.raw_timestamps != nullptr && in.raw_timestamp_count > 0u;

    auto readValidTs = [&](uint32_t idx, uint64_t& out_ts) -> bool {
        if (!counters_usable || idx == kInvalidCounterSampleIndex || idx >= in.raw_timestamp_count) {
            return false;
        }
        const uint64_t v = in.raw_timestamps[idx];
        if (v == kGpuCounterErrorValue || v == 0ULL) return false;
        out_ts = v;
        return true;
    };

    uint64_t frame_origin_ticks = UINT64_MAX;
    if (counters_usable) {
        for (const auto& p : in.passes) {
            for (const auto& e : p.encoders) {
                const uint32_t slots[4] = {e.s0, e.s1, e.s2, e.s3};
                const uint32_t nslots = (e.kind == EGpuEncoderKind::Render) ? 4u : 2u;
                for (uint32_t k = 0u; k < nslots; ++k) {
                    uint64_t ts = 0ULL;
                    if (readValidTs(slots[k], ts)) {
                        frame_origin_ticks = std::min(frame_origin_ticks, ts);
                    }
                }
            }
        }
    }

    auto toFrameMs = [&](uint64_t ts) -> double {
        if (frame_origin_ticks == UINT64_MAX || ts < frame_origin_ticks) return 0.0;
        return static_cast<double>(ts - frame_origin_ticks) * ms_per_tick;
    };

    struct TimeInterval {
        double a = 0.0;
        double b = 0.0;
    };
    auto mergeIntervals = [](std::vector<TimeInterval> ivs) -> std::vector<TimeInterval> {
        if (ivs.empty()) return {};
        std::sort(ivs.begin(), ivs.end(), [](const TimeInterval& x, const TimeInterval& y) {
            return (x.a != y.a) ? (x.a < y.a) : (x.b < y.b);
        });
        std::vector<TimeInterval> out;
        out.reserve(ivs.size());
        for (const auto& iv : ivs) {
            if (iv.b < iv.a) continue;
            if (out.empty() || iv.a > out.back().b) {
                out.push_back(iv);
            } else {
                out.back().b = std::max(out.back().b, iv.b);
            }
        }
        return out;
    };
    auto totalLength = [](const std::vector<TimeInterval>& merged) -> double {
        double sum = 0.0;
        for (const auto& iv : merged) sum += std::max(0.0, iv.b - iv.a);
        return sum;
    };
    auto intersectLength = [](const std::vector<TimeInterval>& a, const std::vector<TimeInterval>& b) -> double {
        size_t i = 0u, j = 0u;
        double overlap = 0.0;
        while (i < a.size() && j < b.size()) {
            const double lo = std::max(a[i].a, b[j].a);
            const double hi = std::min(a[i].b, b[j].b);
            if (hi > lo) overlap += (hi - lo);
            if (a[i].b < b[j].b) ++i;
            else ++j;
        }
        return overlap;
    };

    double gpu_active_passes_cpu_total = 0.0;
    for (const auto& p : in.passes) {
        if (!p.encoders.empty() && p.cpu_ms > 0.0) {
            gpu_active_passes_cpu_total += p.cpu_ms;
        }
    }

    std::vector<std::vector<TimeInterval>> pass_active_merged(in.passes.size());
    bool global_has_span = false;
    double global_min_ms = std::numeric_limits<double>::max();
    double global_max_ms = 0.0;
    bool any_cpu_estimate = false;

    for (size_t pi = 0u; pi < in.passes.size(); ++pi) {
        const auto& raw = in.passes[pi];
        PassTimingEntry pe{};
        pe.name = raw.name;
        pe.cpu_ms = raw.cpu_ms;
        pe.gpu_ms = 0.0;
        pe.encoders_total = static_cast<uint32_t>(raw.encoders.size());
        pe.encoders.reserve(raw.encoders.size());

        std::vector<TimeInterval> pass_active_raw;
        double sum_stage_durations = 0.0;
        bool pass_has_span = false;
        double pass_min_ms = std::numeric_limits<double>::max();
        double pass_max_ms = 0.0;

        for (uint32_t ei = 0u; ei < static_cast<uint32_t>(raw.encoders.size()); ++ei) {
            const auto& re = raw.encoders[ei];
            PassEncoderTiming et{};
            et.kind = re.kind;
            et.encoder_index = ei;

            if (re.kind == EGpuEncoderKind::Render) {
                pe.render_encoders++;
                uint64_t vs = 0ULL, ve = 0ULL, fs = 0ULL, fe = 0ULL;
                const bool has_vs = readValidTs(re.s0, vs);
                const bool has_ve = readValidTs(re.s1, ve);
                const bool has_fs = readValidTs(re.s2, fs);
                const bool has_fe = readValidTs(re.s3, fe);

                const bool v_reversed = has_vs && has_ve && (ve < vs);
                const bool f_reversed = has_fs && has_fe && (fe < fs);
                const bool v_valid = has_vs && has_ve && !v_reversed;
                const bool f_valid = has_fs && has_fe && !f_reversed;

                uint32_t missing = 0u;
                if (!has_vs) missing++;
                if (!has_ve) missing++;
                if (!has_fs) missing++;
                if (!has_fe) missing++;
                if (v_reversed) missing += 2u;
                if (f_reversed) missing += 2u;
                et.missing_samples = missing;

                std::vector<TimeInterval> enc_active;
                std::vector<double> valid_points;
                valid_points.reserve(4);
                if (has_vs && !v_reversed) valid_points.push_back(toFrameMs(vs));
                if (has_ve && !v_reversed) valid_points.push_back(toFrameMs(ve));
                if (has_fs && !f_reversed) valid_points.push_back(toFrameMs(fs));
                if (has_fe && !f_reversed) valid_points.push_back(toFrameMs(fe));

                if (v_valid) {
                    et.has_vertex = true;
                    et.vertex_start_ms = toFrameMs(vs);
                    et.vertex_end_ms = toFrameMs(ve);
                    et.vertex_ms = std::max(0.0, et.vertex_end_ms - et.vertex_start_ms);
                    enc_active.push_back({et.vertex_start_ms, et.vertex_end_ms});
                    pass_active_raw.push_back({et.vertex_start_ms, et.vertex_end_ms});
                    sum_stage_durations += et.vertex_ms;
                    pe.has_vertex_ms = true;
                    pe.vertex_ms += et.vertex_ms;
                }
                if (f_valid) {
                    et.has_fragment = true;
                    et.fragment_start_ms = toFrameMs(fs);
                    et.fragment_end_ms = toFrameMs(fe);
                    et.fragment_ms = std::max(0.0, et.fragment_end_ms - et.fragment_start_ms);
                    enc_active.push_back({et.fragment_start_ms, et.fragment_end_ms});
                    pass_active_raw.push_back({et.fragment_start_ms, et.fragment_end_ms});
                    sum_stage_durations += et.fragment_ms;
                    pe.has_fragment_ms = true;
                    pe.fragment_ms += et.fragment_ms;
                }

                if (valid_points.size() >= 2u) {
                    const double lo = *std::min_element(valid_points.begin(), valid_points.end());
                    const double hi = *std::max_element(valid_points.begin(), valid_points.end());
                    et.has_span = true;
                    et.span_start_ms = lo;
                    et.span_end_ms = hi;
                    et.span_ms = std::max(0.0, hi - lo);
                    pass_has_span = true;
                    pass_min_ms = std::min(pass_min_ms, lo);
                    pass_max_ms = std::max(pass_max_ms, hi);
                }

                if (v_valid && f_valid) {
                    et.coverage = EGpuPassTimingCoverage::Full;
                    et.has_stage_gap = true;
                    et.stage_gap_ms = std::max(0.0, et.fragment_start_ms - et.vertex_end_ms);
                    const double ov_lo = std::max(et.vertex_start_ms, et.fragment_start_ms);
                    const double ov_hi = std::min(et.vertex_end_ms, et.fragment_end_ms);
                    et.stage_overlap_ms = std::max(0.0, ov_hi - ov_lo);
                    et.has_active = true;
                    et.active_ms = totalLength(mergeIntervals(enc_active));
                    pe.encoders_sampled++;
                    pe.encoders_complete++;
                } else if (!valid_points.empty()) {
                    et.coverage = EGpuPassTimingCoverage::Partial;
                    pe.encoders_sampled++;
                } else {
                    et.coverage = EGpuPassTimingCoverage::None;
                }
            } else {
                pe.compute_encoders++;
                uint64_t cs = 0ULL, ce = 0ULL;
                const bool has_cs = readValidTs(re.s0, cs);
                const bool has_ce = readValidTs(re.s1, ce);
                const bool reversed = has_cs && has_ce && (ce < cs);
                const bool c_valid = has_cs && has_ce && !reversed;
                if (c_valid) {
                    et.coverage = EGpuPassTimingCoverage::Full;
                    et.missing_samples = 0u;
                    et.has_compute = true;
                    et.compute_start_ms = toFrameMs(cs);
                    et.compute_end_ms = toFrameMs(ce);
                    et.compute_ms = std::max(0.0, et.compute_end_ms - et.compute_start_ms);
                    et.has_span = true;
                    et.span_start_ms = et.compute_start_ms;
                    et.span_end_ms = et.compute_end_ms;
                    et.span_ms = et.compute_ms;
                    et.has_active = true;
                    et.active_ms = et.compute_ms;
                    pass_active_raw.push_back({et.compute_start_ms, et.compute_end_ms});
                    sum_stage_durations += et.compute_ms;
                    pe.has_compute_ms = true;
                    pe.compute_ms += et.compute_ms;
                    pass_has_span = true;
                    pass_min_ms = std::min(pass_min_ms, et.span_start_ms);
                    pass_max_ms = std::max(pass_max_ms, et.span_end_ms);
                    pe.encoders_sampled++;
                    pe.encoders_complete++;
                } else {
                    et.coverage = EGpuPassTimingCoverage::None;
                    et.missing_samples = reversed ? 2u : (static_cast<uint32_t>(!has_cs) + static_cast<uint32_t>(!has_ce));
                }
            }

            pe.missing_sample_count += et.missing_samples;
            pe.encoders.push_back(std::move(et));
        }

        pass_active_merged[pi] = mergeIntervals(std::move(pass_active_raw));
        const double active_union = totalLength(pass_active_merged[pi]);

        if (pass_has_span && pass_max_ms >= pass_min_ms) {
            pe.has_span = true;
            pe.span_start_ms = pass_min_ms;
            pe.span_end_ms = pass_max_ms;
            pe.gpu_span_ms = std::max(0.0, pass_max_ms - pass_min_ms);
            global_has_span = true;
            global_min_ms = std::min(global_min_ms, pass_min_ms);
            global_max_ms = std::max(global_max_ms, pass_max_ms);
        }

        if (pe.encoders_total == 0u) {
            pe.source = EGpuPassTimingSource::NoGpuWork;
            pe.coverage = EGpuPassTimingCoverage::None;
            pe.has_measured_gpu = false;
            pe.has_estimated_gpu = false;
        } else if (pe.encoders_complete == pe.encoders_total) {
            pe.source = EGpuPassTimingSource::HardwareStageCounters;
            pe.coverage = EGpuPassTimingCoverage::Full;
            pe.has_measured_gpu = true;
            pe.has_stage_breakdown = true;
            pe.gpu_active_ms = active_union;
            pe.gpu_ms = active_union;
            pe.has_stage_gap_ms = pe.has_span;
            pe.stage_gap_ms = pe.has_span ? std::max(0.0, pe.gpu_span_ms - active_union) : 0.0;
            pe.intra_pass_overlap_ms = std::max(0.0, sum_stage_durations - active_union);
        } else if (pe.encoders_sampled > 0u) {
            pe.source = EGpuPassTimingSource::HardwareStageCounters;
            pe.coverage = EGpuPassTimingCoverage::Partial;
            pe.has_measured_gpu = false;
            pe.gpu_ms = 0.0;
            pe.gpu_active_ms = active_union;
            pe.has_stage_breakdown = (pe.has_vertex_ms || pe.has_fragment_ms || pe.has_compute_ms);
            pe.has_stage_gap_ms = false;
            pe.intra_pass_overlap_ms = std::max(0.0, sum_stage_durations - active_union);
        } else {
            pe.coverage = EGpuPassTimingCoverage::None;
            pe.has_measured_gpu = false;
            pe.gpu_ms = 0.0;
            if (out_summary.has_command_buffer_gpu_ms && gpu_active_passes_cpu_total > 1e-6 && raw.cpu_ms >= 0.0) {
                pe.source = EGpuPassTimingSource::CpuDerivedEstimate;
                pe.has_estimated_gpu = true;
                pe.estimated_gpu_ms = out_summary.command_buffer_gpu_ms * (raw.cpu_ms / gpu_active_passes_cpu_total);
                any_cpu_estimate = true;
            } else {
                pe.source = EGpuPassTimingSource::Unavailable;
                pe.has_estimated_gpu = false;
            }
        }

        out_summary.encoders_total += pe.encoders_total;
        out_summary.encoders_sampled += pe.encoders_sampled;
        out_summary.encoders_complete += pe.encoders_complete;
        out_summary.missing_sample_count += pe.missing_sample_count;
        out_passes.push_back(std::move(pe));
    }

    // Inter-pass overlap and global frame GPU timeline summary
    std::vector<TimeInterval> all_active_raw;
    double sum_pass_active_all = 0.0;
    double sum_pass_span_all = 0.0;
    for (size_t i = 0u; i < out_passes.size(); ++i) {
        for (const auto& iv : pass_active_merged[i]) all_active_raw.push_back(iv);
        sum_pass_active_all += totalLength(pass_active_merged[i]);
        if (out_passes[i].has_span) sum_pass_span_all += out_passes[i].gpu_span_ms;

        if (!pass_active_merged[i].empty() || out_passes[i].has_span) {
            std::vector<TimeInterval> others_raw;
            for (size_t j = 0u; j < out_passes.size(); ++j) {
                if (j == i) continue;
                for (const auto& iv : pass_active_merged[j]) others_raw.push_back(iv);
            }
            const auto others_merged = mergeIntervals(std::move(others_raw));
            out_passes[i].overlap_with_other_passes_ms = intersectLength(pass_active_merged[i], others_merged);
            if (out_passes[i].has_span) {
                std::vector<TimeInterval> span_iv = {{out_passes[i].span_start_ms, out_passes[i].span_end_ms}};
                out_passes[i].span_overlap_with_other_passes_ms = intersectLength(span_iv, others_merged);
            }
            out_passes[i].has_overlap_metrics = true;
        }
    }

    const auto all_active_merged = mergeIntervals(std::move(all_active_raw));
    if (global_has_span || !all_active_merged.empty()) {
        out_summary.has_timeline_metrics = true;
        out_summary.sampled_timeline_span_ms = global_has_span ? std::max(0.0, global_max_ms - global_min_ms) : 0.0;
        out_summary.sampled_active_union_ms = totalLength(all_active_merged);
        out_summary.sum_pass_active_ms = sum_pass_active_all;
        out_summary.sum_pass_span_ms = sum_pass_span_all;
        out_summary.total_inter_pass_overlap_ms = std::max(0.0, sum_pass_active_all - out_summary.sampled_active_union_ms);
        out_summary.total_timeline_gap_ms = std::max(0.0, out_summary.sampled_timeline_span_ms - out_summary.sampled_active_union_ms);
    }

    if (out_summary.encoders_total > 0u && out_summary.encoders_complete == out_summary.encoders_total) {
        out_summary.coverage = EGpuPassTimingCoverage::Full;
    } else if (out_summary.encoders_sampled > 0u) {
        out_summary.coverage = EGpuPassTimingCoverage::Partial;
    } else {
        out_summary.coverage = EGpuPassTimingCoverage::None;
    }

    if (out_summary.encoders_sampled > 0u) {
        out_summary.source = EGpuPassTimingSource::HardwareStageCounters;
    } else if (any_cpu_estimate) {
        out_summary.source = EGpuPassTimingSource::CpuDerivedEstimate;
    } else if (out_summary.encoders_total == 0u && !out_passes.empty()) {
        out_summary.source = EGpuPassTimingSource::NoGpuWork;
    } else {
        out_summary.source = EGpuPassTimingSource::Unavailable;
    }
}

bool Renderer::ShouldUseClusteredLights(int cluster_mode, uint32_t clustered_light_count) {
    return (cluster_mode >= 2 && clustered_light_count > 0u) ||
           (cluster_mode == 1 && clustered_light_count > kMaxRenderDirectPointLights);
}

void HiZPyramidCpu::BuildFromDepthMip0(uint32_t w, uint32_t h, const std::vector<float>& mip0, uint32_t max_mips) {
    width = w;
    height = h;
    mip_w.clear();
    mip_h.clear();
    mips.clear();
    if (w == 0u || h == 0u || mip0.size() < static_cast<size_t>(w) * static_cast<size_t>(h)) return;

    mip_w.push_back(w);
    mip_h.push_back(h);
    mips.emplace_back(mip0.begin(), mip0.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(w) * static_cast<size_t>(h)));

    uint32_t sw = w;
    uint32_t sh = h;
    while ((sw > 1u || sh > 1u) && (max_mips == 0u || mips.size() < max_mips)) {
        const uint32_t dw = std::max(1u, sw >> 1u);
        const uint32_t dh = std::max(1u, sh >> 1u);
        const auto& src = mips.back();
        std::vector<float> dst(static_cast<size_t>(dw) * static_cast<size_t>(dh), 0.0f);
        auto sampleSrc = [&](uint32_t sx, uint32_t sy) -> float {
            return src[static_cast<size_t>(sy) * static_cast<size_t>(sw) + static_cast<size_t>(sx)];
        };
        for (uint32_t y = 0u; y < dh; ++y) {
            const uint32_t y0 = std::min(y * 2u, sh - 1u);
            const uint32_t y1 = std::min(y * 2u + 1u, sh - 1u);
            const uint32_t y2 = std::min(y * 2u + 2u, sh - 1u);
            const bool odd_y = ((sh & 1u) != 0u) && (y + 1u == dh) && (sh > 1u);
            for (uint32_t x = 0u; x < dw; ++x) {
                const uint32_t x0 = std::min(x * 2u, sw - 1u);
                const uint32_t x1 = std::min(x * 2u + 1u, sw - 1u);
                const uint32_t x2 = std::min(x * 2u + 2u, sw - 1u);
                const bool odd_x = ((sw & 1u) != 0u) && (x + 1u == dw) && (sw > 1u);
                float max_d = std::max(std::max(sampleSrc(x0, y0), sampleSrc(x1, y0)),
                                       std::max(sampleSrc(x0, y1), sampleSrc(x1, y1)));
                if (odd_x) {
                    max_d = std::max(max_d, std::max(sampleSrc(x2, y0), sampleSrc(x2, y1)));
                }
                if (odd_y) {
                    max_d = std::max(max_d, std::max(sampleSrc(x0, y2), sampleSrc(x1, y2)));
                }
                if (odd_x && odd_y) {
                    max_d = std::max(max_d, sampleSrc(x2, y2));
                }
                dst[static_cast<size_t>(y) * static_cast<size_t>(dw) + static_cast<size_t>(x)] = max_d;
            }
        }
        mip_w.push_back(dw);
        mip_h.push_back(dh);
        mips.push_back(std::move(dst));
        sw = dw;
        sh = dh;
    }
}

bool TestProjectedRectHiZOccludedCpu(const HiZPyramidCpu& pyr,
                                     float px_min_x, float px_min_y,
                                     float px_max_x, float px_max_y,
                                     float min_ndc_z,
                                     float depth_bias,
                                     uint32_t* out_mip,
                                     uint32_t* out_cells_read) {
    if (out_mip) *out_mip = 0u;
    if (out_cells_read) *out_cells_read = 0u;
    if (pyr.mips.empty() || pyr.width == 0u || pyr.height == 0u) return false;
    if (min_ndc_z <= 0.0f || min_ndc_z >= 1.0f) return false;
    if (px_max_x < 0.0f || px_min_x > static_cast<float>(pyr.width) ||
        px_max_y < 0.0f || px_min_y > static_cast<float>(pyr.height)) {
        return false;
    }

    const int max_ix = static_cast<int>(pyr.width) - 1;
    const int max_iy = static_cast<int>(pyr.height) - 1;
    uint32_t x0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(px_min_x)), 0, max_ix));
    uint32_t y0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(px_min_y)), 0, max_iy));
    uint32_t x1 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(px_max_x)), 0, max_ix));
    uint32_t y1 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(px_max_y)), 0, max_iy));
    if (x1 < x0) std::swap(x0, x1);
    if (y1 < y0) std::swap(y0, y1);

    const uint32_t max_mip = static_cast<uint32_t>(pyr.mips.size() - 1u);
    uint32_t mw = pyr.width;
    uint32_t mh = pyr.height;
    uint32_t mip = 0u;
    while ((x1 - x0 > 1u || y1 - y0 > 1u) && mip < max_mip) {
        ++mip;
        mw = std::max(1u, mw >> 1u);
        mh = std::max(1u, mh >> 1u);
        x0 = std::min(x0 >> 1u, mw - 1u);
        x1 = std::min(x1 >> 1u, mw - 1u);
        y0 = std::min(y0 >> 1u, mh - 1u);
        y1 = std::min(y1 >> 1u, mh - 1u);
    }

    if (out_mip) *out_mip = mip;
    const auto& level = pyr.mips[mip];
    const uint32_t lw = pyr.mip_w[mip];
    float max_hiz = 0.0f;
    uint32_t reads = 0u;
    for (uint32_t cy = y0; cy <= y1; ++cy) {
        for (uint32_t cx = x0; cx <= x1; ++cx) {
            const float d = level[static_cast<size_t>(cy) * static_cast<size_t>(lw) + static_cast<size_t>(cx)];
            reads++;
            if (d >= 0.9995f || min_ndc_z <= d + depth_bias) {
                if (out_cells_read) *out_cells_read = reads;
                return false;
            }
            max_hiz = std::max(max_hiz, d);
        }
    }
    if (out_cells_read) *out_cells_read = reads;
    return (max_hiz < 0.9995f && min_ndc_z > max_hiz + depth_bias);
}

bool Renderer::IsSceneComponentEffectivelyVisible(const USceneComponent* sc) {
    if (!sc || !sc->IsVisible()) return false;
    const AActor* owner = sc->GetOwner();
    if (owner && (owner->IsHidden() || owner->IsActorBeingDestroyed())) return false;
    return true;
}

FWorldLightInventory Renderer::InspectWorldLights(const UWorld* world) {
    FWorldLightInventory inv{};
    int cluster_mode = 1;
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.ClusteredLights"))) {
        cluster_mode = cv->GetInt();
    }
    inv.clustered_lights_mode = cluster_mode;
    if (!world) return inv;

    uint32_t direct_points     = 0u;
    uint32_t direct_spots      = 0u;
    uint32_t kept_shadow_spots = 0u;
    uint32_t rect_used         = 0u;
    uint32_t clustered_points  = 0u;
    uint32_t clustered_spots   = 0u;
    uint32_t clustered_used    = 0u;

    for (USceneComponent* sc : world->SceneComponents) {
        if (!sc) continue;
        const bool visible = IsSceneComponentEffectivelyVisible(sc);
        // Check most-specific derived light classes first (USpotLightComponent derives from UPointLightComponent)
        // so every light component is classified accurately and counted exactly once.
        if (auto* spot = Cast<USpotLightComponent>(sc)) {
            inv.world.spot++;
            if (visible) {
                if (clustered_used < kMaxRenderClusteredLights && !spot->bCastShadows) {
                    clustered_used++;
                    clustered_spots++;
                }
                if (direct_spots < kMaxRenderDirectSpotLights) {
                    if (spot->bCastShadows && kept_shadow_spots < kMaxRenderLocalSpotShadows) {
                        kept_shadow_spots++;
                    }
                    direct_spots++;
                }
            }
        } else if (Cast<UPointLightComponent>(sc)) {
            inv.world.point++;
            if (visible) {
                if (clustered_used < kMaxRenderClusteredLights) {
                    clustered_used++;
                    clustered_points++;
                }
                if (direct_points < kMaxRenderDirectPointLights) {
                    direct_points++;
                }
            }
        } else if (Cast<URectLightComponent>(sc)) {
            inv.world.rect++;
            if (visible && rect_used < kMaxRenderRectLights) {
                rect_used++;
                inv.active_render.rect++;
            }
        } else if (Cast<UDirectionalLightComponent>(sc)) {
            inv.world.directional++;
            if (visible && inv.active_render.directional < kMaxRenderDirectionalLights) {
                inv.active_render.directional++;
            }
        } else if (Cast<USkyLightComponent>(sc)) {
            inv.world.sky++;
            if (visible && inv.active_render.sky < kMaxRenderSkyLights) {
                inv.active_render.sky++;
            }
        }
    }

    const bool use_clustered = ShouldUseClusteredLights(cluster_mode, clustered_used);
    inv.clustered_lights_active = use_clustered;
    inv.active_render.point = use_clustered ? clustered_points : direct_points;
    inv.active_render.spot  = use_clustered ? (clustered_spots + kept_shadow_spots) : direct_spots;
    return inv;
}

bool Renderer::RenderWorld(UWorld* world, AHUD* hud, void* drawable_layer, FrameMetrics& out_metrics) {
    if (!device_ || !world) {
        pending_custom_skinned_inputs_.clear();
        return false;
    }
    AttachWorld(world);
    OOO_TRACE_SCOPE("Renderer::RenderWorld", "render");
    double t0 = FPlatformTime::Seconds();
    auto& cs = CacheState();
    auto& cv = cs.cvars;
    cs.frame_mat_cache.Reset();
    cs.frame_sm_cache.Reset();
    cs.frame_tex_demands.Reset();
    DrainReadyAsyncShaders(cs);
    {
        const int max_ml_pub = std::clamp(cv.max_ml_pub.GetInt(1), 1, 16);
        DrainReadyAsyncMeshlets(cs, world, device_.get(), max_ml_pub);
    }
    cs.frame_counter++;

    // Wave 8 Track 5: Incrementally sync persistent UUIDv7-keyed GPU-Resident Scene SoA table
    gpu_scene_.SyncFromWorld(world);
    if (device_ && gpu_scene_.DirtyCount() > 0u) {
        device_->SyncGpuSceneBuffer(gpu_scene_);
    }

    // 1. Resolve active camera
    FVector cam_pos(0.0, 0.0, 200.0);
    FRotator cam_rot(0.0, 0.0, 0.0);
    float fov = 78.f;
    FPostProcessSettings pp{};
    APlayerController* active_pc = world->GetFirstPlayerController();
    if (active_pc) {
        if (ACameraActor* ca = Cast<ACameraActor>(active_pc->GetViewTarget())) {
            cam_pos = ca->GetActorLocation();
            cam_rot = ca->GetActorRotation();
            if (UCameraComponent* cc = ca->GetCameraComponent()) {
                fov = cc->FieldOfView;
                pp = cc->PostProcessSettings;
            }
        }
    }

    // Apply active camera shakes & fade from UWorld::CameraModifiers
    const float requested_fov = fov;
    float fov_offset = 0.0f;
    float cam_fade_alpha = 0.0f;
    FLinearColor cam_fade_color = FLinearColor::Black;
    if (world->CameraModifiers) {
        FVioCameraModifierResult cm = world->CameraModifiers->Evaluate();
        cam_pos += cm.LocationOffset;
        cam_rot.Pitch += cm.RotationOffset.Pitch;
        cam_rot.Yaw += cm.RotationOffset.Yaw;
        cam_rot.Roll += cm.RotationOffset.Roll;
        fov_offset = cm.FovOffset;
        cam_fade_alpha = cm.FadeAlpha;
        cam_fade_color = cm.FadeColor;
    }
    // Issue #130: Apply ONE consistent safe horizontal FOV policy unconditionally regardless
    // of whether world->CameraModifiers has been instantiated.
    fov = ClampSafeHorizontalFovDeg(requested_fov + fov_offset);
    last_requested_fov_deg_ = requested_fov;
    last_effective_fov_deg_ = fov;

    const FQuat cam_q = cam_rot.Quaternion();
    const FVector cam_fwd = cam_q.RotateVector(FVector::ForwardVector).GetSafeNormal();
    const FVector cam_right = cam_q.RotateVector(FVector::RightVector).GetSafeNormal();
    const FVector cam_up = cam_q.RotateVector(FVector::UpVector).GetSafeNormal();

    // Sync 3D spatial audio listener with active camera
    AudioEngine::Get().SetListenerTransform(cam_pos, cam_right);

    // 2. Build Frame Constants & Lights (double-precision VP/InvVP + camera-relative projection + Halton TAA jitter)
    GpuFrameConstants frame{};
    const double aspect_d = static_cast<double>(width_) / std::max(1.0, static_cast<double>(height_));
    const float aspect = static_cast<float>(aspect_d);
    const double near_z_d = 2.0;
    const double far_z_d = 250000.0;
    last_near_clip_cm_ = static_cast<float>(near_z_d);
    last_far_clip_cm_ = static_cast<float>(far_z_d);
    GpuMat4 view_mat{};
    GpuMat4 proj{};
    {
        double V[16] = {};
        V[0]  = cam_right.X; V[4]  = cam_right.Y; V[8]  = cam_right.Z;  V[12] = -FVector::DotProduct(cam_right, cam_pos);
        V[1]  = cam_up.X;    V[5]  = cam_up.Y;    V[9]  = cam_up.Z;     V[13] = -FVector::DotProduct(cam_up, cam_pos);
        V[2]  = cam_fwd.X;   V[6]  = cam_fwd.Y;   V[10] = cam_fwd.Z;    V[14] = -FVector::DotProduct(cam_fwd, cam_pos);
        V[15] = 1.0;
        for (int i = 0; i < 16; ++i) view_mat.m[i] = static_cast<float>(V[i]);

        const double half_hfov = static_cast<double>(fov) * 0.5 * (PI / 180.0);
        const double sx = 1.0 / std::max(1e-4, std::tan(half_hfov));
        const double sy = sx * std::max(0.1, aspect_d);
        const double sz = far_z_d / (far_z_d - near_z_d);
        const double tz = -(near_z_d * far_z_d) / (far_z_d - near_z_d);
        double P[16] = {};
        P[0] = sx;
        P[5] = sy;
        P[10] = sz;
        P[11] = 1.0;
        P[14] = tz;
        for (int i = 0; i < 16; ++i) proj.m[i] = static_cast<float>(P[i]);

        double VP[16] = {};
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                double sum = 0.0;
                for (int k = 0; k < 4; ++k) sum += P[k * 4 + row] * V[col * 4 + k];
                VP[col * 4 + row] = sum;
                frame.view_proj.m[col * 4 + row] = static_cast<float>(sum);
            }
        }
        double inv[16];
        inv[0] = VP[5]*VP[10]*VP[15] - VP[5]*VP[11]*VP[14] - VP[9]*VP[6]*VP[15] + VP[9]*VP[7]*VP[14] + VP[13]*VP[6]*VP[11] - VP[13]*VP[7]*VP[10];
        inv[4] = -VP[4]*VP[10]*VP[15] + VP[4]*VP[11]*VP[14] + VP[8]*VP[6]*VP[15] - VP[8]*VP[7]*VP[14] - VP[12]*VP[6]*VP[11] + VP[12]*VP[7]*VP[10];
        inv[8] = VP[4]*VP[9]*VP[15] - VP[4]*VP[11]*VP[13] - VP[8]*VP[5]*VP[15] + VP[8]*VP[7]*VP[13] + VP[12]*VP[5]*VP[11] - VP[12]*VP[7]*VP[9];
        inv[12] = -VP[4]*VP[9]*VP[14] + VP[4]*VP[10]*VP[13] + VP[8]*VP[5]*VP[14] - VP[8]*VP[6]*VP[13] - VP[12]*VP[5]*VP[10] + VP[12]*VP[6]*VP[9];
        inv[1] = -VP[1]*VP[10]*VP[15] + VP[1]*VP[11]*VP[14] + VP[9]*VP[2]*VP[15] - VP[9]*VP[3]*VP[14] - VP[13]*VP[2]*VP[11] + VP[13]*VP[3]*VP[10];
        inv[5] = VP[0]*VP[10]*VP[15] - VP[0]*VP[11]*VP[14] - VP[8]*VP[2]*VP[15] + VP[8]*VP[3]*VP[14] + VP[12]*VP[2]*VP[11] - VP[12]*VP[3]*VP[10];
        inv[9] = -VP[0]*VP[9]*VP[15] + VP[0]*VP[11]*VP[13] + VP[8]*VP[1]*VP[15] - VP[8]*VP[3]*VP[13] - VP[12]*VP[1]*VP[11] + VP[12]*VP[3]*VP[9];
        inv[13] = VP[0]*VP[9]*VP[14] - VP[0]*VP[10]*VP[13] - VP[8]*VP[1]*VP[14] + VP[8]*VP[2]*VP[13] + VP[12]*VP[1]*VP[10] - VP[12]*VP[2]*VP[9];
        inv[2] = VP[1]*VP[6]*VP[15] - VP[1]*VP[7]*VP[14] - VP[5]*VP[2]*VP[15] + VP[5]*VP[3]*VP[14] + VP[13]*VP[2]*VP[7] - VP[13]*VP[3]*VP[6];
        inv[6] = -VP[0]*VP[6]*VP[15] + VP[0]*VP[7]*VP[14] + VP[4]*VP[2]*VP[15] - VP[4]*VP[3]*VP[14] - VP[12]*VP[2]*VP[7] + VP[12]*VP[3]*VP[6];
        inv[10] = VP[0]*VP[5]*VP[15] - VP[0]*VP[7]*VP[13] - VP[4]*VP[1]*VP[15] + VP[4]*VP[3]*VP[13] + VP[12]*VP[1]*VP[7] - VP[12]*VP[3]*VP[5];
        inv[14] = -VP[0]*VP[5]*VP[14] + VP[0]*VP[6]*VP[13] + VP[4]*VP[1]*VP[14] - VP[4]*VP[2]*VP[13] - VP[12]*VP[1]*VP[6] + VP[12]*VP[2]*VP[5];
        inv[3] = -VP[1]*VP[6]*VP[11] + VP[1]*VP[7]*VP[10] + VP[5]*VP[2]*VP[11] - VP[5]*VP[3]*VP[10] - VP[9]*VP[2]*VP[7] + VP[9]*VP[3]*VP[6];
        inv[7] = VP[0]*VP[6]*VP[11] - VP[0]*VP[7]*VP[10] - VP[4]*VP[2]*VP[11] + VP[4]*VP[3]*VP[10] + VP[8]*VP[2]*VP[7] - VP[8]*VP[3]*VP[6];
        inv[11] = -VP[0]*VP[5]*VP[11] + VP[0]*VP[7]*VP[9] + VP[4]*VP[1]*VP[11] - VP[4]*VP[3]*VP[9] - VP[8]*VP[1]*VP[7] + VP[8]*VP[3]*VP[5];
        inv[15] = VP[0]*VP[5]*VP[10] - VP[0]*VP[6]*VP[9] - VP[4]*VP[1]*VP[10] + VP[4]*VP[2]*VP[9] + VP[8]*VP[1]*VP[6] - VP[8]*VP[2]*VP[5];
        const double det = VP[0]*inv[0] + VP[1]*inv[4] + VP[2]*inv[8] + VP[3]*inv[12];
        if (std::fabs(det) < 1e-18) {
            frame.inv_view_proj.m[0] = frame.inv_view_proj.m[5] = frame.inv_view_proj.m[10] = frame.inv_view_proj.m[15] = 1.f;
        } else {
            const double inv_det = 1.0 / det;
            for (int i = 0; i < 16; ++i) frame.inv_view_proj.m[i] = static_cast<float>(inv[i] * inv_det);
        }
    }
    SetActiveViewportProjection(frame.view_proj, width_, height_);

    // Issue #87: Build per-view extension context & fire OnPreRenderView hooks.
    FVioViewHookContext view_hook_ctx{};
    view_hook_ctx.renderer = this;
    view_hook_ctx.world = world;
    view_hook_ctx.frame_index = cs.frame_counter;
    view_hook_ctx.viewport_width = width_;
    view_hook_ctx.viewport_height = height_;
    view_hook_ctx.horizontal_fov_deg = fov;
    view_hook_ctx.near_clip_cm = static_cast<float>(near_z_d);
    view_hook_ctx.far_clip_cm = static_cast<float>(far_z_d);
    view_hook_ctx.camera_location = cam_pos;
    view_hook_ctx.camera_rotation = cam_rot;
    view_hook_ctx.camera_forward = cam_fwd;
    view_hook_ctx.camera_right = cam_right;
    view_hook_ctx.camera_up = cam_up;
    view_hook_ctx.view_matrix = view_mat;
    view_hook_ctx.projection_matrix = proj;
    view_hook_ctx.view_projection_matrix = frame.view_proj;
    view_hook_ctx.inv_view_projection_matrix = frame.inv_view_proj;
    if (!view_extensions_.empty()) {
        auto active_exts = view_extensions_;
        for (const auto& ext : active_exts) {
            if (ext) ext->OnPreRenderView(view_hook_ctx);
        }
    }

    // Extract 6 view-frustum planes early so both light shadow selection and draw culling can use them
    FrustumPlane frustum[6];
    ExtractFrustumPlanes(frame.view_proj, frustum);

    auto halton = [](uint32_t index, uint32_t base) -> float {
        float f = 1.f, r = 0.f;
        uint32_t i = index;
        while (i > 0u) {
            f /= static_cast<float>(base);
            r += f * static_cast<float>(i % base);
            i /= base;
        }
        return r;
    };
    auto normalizeQuat = [](const FQuat& q) -> FQuat {
        const double len2 = q.X * q.X + q.Y * q.Y + q.Z * q.Z + q.W * q.W;
        if (len2 <= 1e-18) return FQuat::Identity;
        const double inv = 1.0 / std::sqrt(len2);
        return FQuat(q.X * inv, q.Y * inv, q.Z * inv, q.W * inv);
    };
    const FQuat cam_q_norm = normalizeQuat(cam_q);
    const FQuat prev_q_norm = normalizeQuat(cs.prev_cam_quat);
    const double qdot = std::clamp(
        std::fabs(cam_q_norm.X * prev_q_norm.X + cam_q_norm.Y * prev_q_norm.Y +
                  cam_q_norm.Z * prev_q_norm.Z + cam_q_norm.W * prev_q_norm.W),
        0.0, 1.0);
    // Shortest-arc rotation threshold: 2 * acos(qdot) > 25 deg <=> qdot < cos(12.5 deg)
    static const double kCosHalfCutAngle = std::cos(12.5 * PI / 180.0);
    const bool camera_cut = !cs.has_prev_vp ||
        ((cam_pos - cs.prev_cam_pos).SizeSquared() > 250000.0) ||
        (qdot < kCosHalfCutAngle);
    const bool cam_moved_this_frame = !cs.has_prev_vp ||
        ((cam_pos - cs.prev_cam_pos).SizeSquared() > 1.0) ||
        (qdot < 0.999999);
    const bool taa_enabled = cv.vio_taa.Enabled(1);
    GpuMat4 prev_proj_for_frame = proj;
    FVector prev_cam_pos_for_frame = cam_pos;
    if (camera_cut) {
        frame.prev_view_proj = frame.view_proj;
        frame.jitter_params[0] = 0.f;
        frame.jitter_params[1] = 0.f;
        frame.jitter_params[2] = 0.f; // Reset temporal history on frame 0 / teleport / cut
    } else {
        frame.prev_view_proj = cs.prev_view_proj;
        prev_proj_for_frame = cs.prev_proj;
        prev_cam_pos_for_frame = cs.prev_cam_pos;
        if (taa_enabled) {
            uint32_t hidx = static_cast<uint32_t>((cs.frame_counter % 16u) + 1u);
            const float rscale = device_ ? std::clamp(device_->GetRenderScale(), 0.25f, 1.0f) : 1.0f;
            const float rw = std::max(1.f, std::floor(static_cast<float>(width_) * rscale + 0.5f));
            const float rh = std::max(1.f, std::floor(static_cast<float>(height_) * rscale + 0.5f));
            float jx = (halton(hidx, 2u) - 0.5f) * (2.f / rw);
            float jy = (halton(hidx, 3u) - 0.5f) * (2.f / rh);
            frame.jitter_params[0] = jx;
            frame.jitter_params[1] = jy;
        } else {
            frame.jitter_params[0] = 0.f;
            frame.jitter_params[1] = 0.f;
        }
        frame.jitter_params[2] = 0.78f;
    }
    // Sync MetalFX / dynamic render scale & streaming VRAM budget from CVars before RT budget sizing
    {
        const int sp = std::clamp(cv.screen_pct.GetInt(100), 50, 100);
        const bool mfx_on = cv.metalfx.Enabled(1);
        const bool mfx_native_aa = mfx_on && cv.metalfx_native_aa.Enabled(0);
        const float desired_scale = (mfx_on && sp < 100) ? (static_cast<float>(sp) / 100.0f) : 1.0f;
        device_->SetRenderScale(desired_scale);
        device_->SetNativeTemporalAAEnabled(mfx_native_aa);

        const int pool_mb = std::max(8, cv.stream_pool_mb.GetInt(1024));
        if (pool_mb != cs.last_synced_pool_mb) {
            cs.streaming_pool.SetBudgetMB(static_cast<uint64_t>(pool_mb));
            cs.last_synced_pool_mb = pool_mb;
        }

        const int ts_cvar = cv.gpu_ts_counters.GetInt(1);
        if (ts_cvar != last_synced_ts_cvar_) {
            device_->SetGpuTimestampCountersEnabled(ts_cvar != 0);
            last_synced_ts_cvar_ = ts_cvar;
        }
        const int prof_cvar = cv.gpu_pass_prof.GetInt(0);
        if (prof_cvar != last_synced_prof_cvar_) {
            device_->SetExplicitGpuProfiling(prof_cvar != 0);
            last_synced_prof_cvar_ = prof_cvar;
        }
    }

    const int rt_mode = cv.rt_mode.GetInt(1);
    const int rt_quality_override = cv.rt_quality.GetInt(-1);
    const double rt_target_ms = std::max(1.0, static_cast<double>(cv.rt_target_ms.GetFloat(16.6f)));
    const GpuRayTracingCapabilities rt_cap = device_->GetRayTracingCapabilities();
    const float cur_rscale = std::clamp(device_->GetRenderScale(), 0.25f, 1.0f);
    GpuRtBudgetInput rt_budget_in{};
    rt_budget_in.caps              = rt_cap;
    rt_budget_in.rt_cvar_mode      = rt_mode;
    rt_budget_in.quality_override  = rt_quality_override;
    rt_budget_in.allow_multibounce = cv.rt_multibounce.Enabled(1);
    rt_budget_in.allow_restir      = cv.rt_restir.Enabled(1);
    rt_budget_in.allow_denoise     = cv.rt_denoise.Enabled(1);
    rt_budget_in.render_width      = static_cast<uint32_t>(std::max(1.0f, std::floor(static_cast<float>(width_) * cur_rscale + 0.5f)));
    rt_budget_in.render_height     = static_cast<uint32_t>(std::max(1.0f, std::floor(static_cast<float>(height_) * cur_rscale + 0.5f)));
    rt_budget_in.measured_gpu_ms   = cs.smoothed_gpu_ms;
    rt_budget_in.target_frame_ms   = rt_target_ms;
    const GpuRtBudget rt_budget    = SelectRayTracingBudgetAdaptive(rt_budget_in, t0, cs.rt_quality_ctrl);
    if (cs.rt_quality_ctrl.tier_changed_this_frame) {
        cs.rt_ema_reset_countdown = 2u;
    }

    const int vsm_mode = cv.vsm_mode.GetInt(1);
    const bool within_auto_budget = (cs.prev_frame_tris <= 2000000u);
    const bool enable_rt_now = (rt_budget.tier != ERayTracingQualityTier::Off);
    if (enable_rt_now) {
        device_->SetRayTracingResolutionDivisor(rt_budget.resolution_divisor);
        GpuRtDispatchLimits rt_limits{};
        rt_limits.max_reflection_bounces   = rt_budget.max_reflection_bounces;
        rt_limits.gi_candidates_per_sample = rt_budget.gi_candidates_per_px;
        device_->SetRayTracingDispatchLimits(rt_limits);
        const float sun_angle_deg = std::clamp(cv.rt_sun_angle.GetFloat(0.55f), 0.1f, 8.0f);
        device_->SetRayTracingSunAngularRadius(std::tan(sun_angle_deg * 0.5f * static_cast<float>(PI / 180.0)));
    }
    const bool enable_rt_soft_shadows = enable_rt_now && cv.rt_soft_shadows.Enabled(1);
    const bool enable_rt_restir_di    = enable_rt_now && cv.rt_restir_di.Enabled(1);
    const bool enable_vsm_now = (vsm_mode >= 2) || (vsm_mode == 1 && within_auto_budget);
    uint32_t aaa_flags = 0u;
    if (cv.gtao.Enabled(1))                           aaa_flags |= 1u;
    if (cv.vio_gi.Enabled(1))                         aaa_flags |= 2u;
    if (cv.bloom.Enabled(1))                          aaa_flags |= 4u;
    if (taa_enabled)                                  aaa_flags |= 8u;
    if (cv.vol_fog.Enabled(1))                        aaa_flags |= 16u;
    if (cv.auto_exposure.Enabled(1))                  aaa_flags |= 32u;
    if (enable_rt_now)                                aaa_flags |= 64u;
    if (cv.vol_fog_froxels.Enabled(0))                aaa_flags |= 128u;
    if (cv.vol_clouds.Enabled(1))                     aaa_flags |= 256u;
    if (enable_rt_now && rt_budget.multibounce_enabled)    aaa_flags |= 512u;
    if (enable_rt_now && rt_budget.denoise_enabled)        aaa_flags |= 1024u;
    if (enable_vsm_now)                               aaa_flags |= 2048u;
    if (cv.contact_shadows.Enabled(1))                aaa_flags |= 4096u;
    if (enable_rt_now && rt_budget.restir_enabled)         aaa_flags |= 8192u;
    if (enable_rt_soft_shadows)                       aaa_flags |= kRhiAaaFlagRtSoftShadows;
    if (enable_rt_restir_di)                          aaa_flags |= kRhiAaaFlagRtRestirDI;
    if (camera_cut)                                   aaa_flags |= kRhiAaaFlagCameraCut;
    if (cv.specular_aa.Enabled(1))                    aaa_flags |= kRhiAaaFlagSpecularAA;
    if (enable_rt_now && rt_budget_in.allow_multibounce && rt_budget.gi_candidates_per_px == 0u)
                                                      aaa_flags |= kRhiAaaFlagRtDiffuseFillPreserve;
    if ((aaa_flags & 8u) == 0u) {
        frame.jitter_params[0] = 0.f;
        frame.jitter_params[1] = 0.f;
        frame.jitter_params[2] = 0.f;
    }
    frame.jitter_params[3] = static_cast<float>(aaa_flags);

    frame.camera_pos[0] = static_cast<float>(cam_pos.X);
    frame.camera_pos[1] = static_cast<float>(cam_pos.Y);
    frame.camera_pos[2] = static_cast<float>(cam_pos.Z);
    frame.camera_pos[3] = static_cast<float>(world->GetTimeSeconds());
    {
        const double curr_eye_d[3] = {cam_pos.X, cam_pos.Y, cam_pos.Z};
        const double prev_eye_d[3] = {prev_cam_pos_for_frame.X, prev_cam_pos_for_frame.Y, prev_cam_pos_for_frame.Z};
        SetFrameCameraRelativeProjection(frame, proj, curr_eye_d, prev_proj_for_frame, prev_eye_d);
    }

    FVector sun_dir = FRotator(-49.0, -49.0, 0.0).Vector() * -1.0;
    frame.sun_dir[0] = static_cast<float>(sun_dir.X);
    frame.sun_dir[1] = static_cast<float>(sun_dir.Y);
    frame.sun_dir[2] = static_cast<float>(sun_dir.Z);
    frame.sun_dir[3] = 3.45f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.96f; frame.sun_color[2] = 0.88f; frame.sun_color[3] = 1.5f;
    frame.sky_color[0] = 0.72f; frame.sky_color[1] = 0.85f; frame.sky_color[2] = 1.0f;
    frame.sky_color[3] = pp.bOverride_AutoExposureBias ? pp.AutoExposureBias : 0.0f;
    frame.post_params[0] = pp.bOverride_VignetteIntensity ? pp.VignetteIntensity : 0.f;
    frame.post_params[1] = pp.bOverride_BloomIntensity ? pp.BloomIntensity : 0.f;
    frame.post_params[2] = 2.f;
    frame.scene_tint[0] = pp.bOverride_SceneColorTint ? pp.SceneColorTint.R : 1.f;
    frame.scene_tint[1] = pp.bOverride_SceneColorTint ? pp.SceneColorTint.G : 1.f;
    frame.scene_tint[2] = pp.bOverride_SceneColorTint ? pp.SceneColorTint.B : 1.f;
    frame.scene_tint[3] = 1.f;
    // Neutral defaults for extended post-process / height fog / reflection / GI (zero visual impact when unset!)
    frame.pp_grade[1] = 1.0f; // Saturation
    frame.pp_grade[2] = 1.0f; // Contrast
    frame.pp_fade_sss[0] = cam_fade_alpha;
    frame.pp_fade_color[0] = cam_fade_color.R;
    frame.pp_fade_color[1] = cam_fade_color.G;
    frame.pp_fade_color[2] = cam_fade_color.B;
    frame.pp_fade_color[3] = 1.0f;

    // Blend active APostProcessVolumes by Priority and camera distance (fast UClass* filter, zero per-actor dynamic_cast)
    auto& pp_vols = cs.scratch_pp_vols;
    pp_vols.clear();
    for (AActor* act : world->Actors) {
        if (!act || act->bHidden) continue;
        if (IsPostProcessVolumeClass(act->GetClass())) {
            auto* pv = static_cast<APostProcessVolume*>(act);
            if (pv->bEnabled) pp_vols.push_back(pv);
        }
    }
    if (pp_vols.size() > 1u) {
        std::sort(pp_vols.begin(), pp_vols.end(), [](const APostProcessVolume* a, const APostProcessVolume* b) {
            return a->Priority < b->Priority;
        });
    }
    for (const APostProcessVolume* pv : pp_vols) {
        const float w = pv->ComputeBlendWeight(cam_pos);
        if (w <= 1e-4f) continue;
        const auto& s = pv->Settings;
        if (s.DepthOfFieldStrength > 0.0f && s.DepthOfFieldFocalDistance > 0.0f) {
            frame.pp_dof_mb[0] = FMath::Lerp(frame.pp_dof_mb[0] > 0.f ? frame.pp_dof_mb[0] : s.DepthOfFieldFocalDistance, s.DepthOfFieldFocalDistance, w);
            frame.pp_dof_mb[1] = FMath::Lerp(frame.pp_dof_mb[1] > 0.f ? frame.pp_dof_mb[1] : s.DepthOfFieldFocalRegion, s.DepthOfFieldFocalRegion, w);
            frame.pp_dof_mb[2] = FMath::Lerp(frame.pp_dof_mb[2], s.DepthOfFieldStrength, w);
        }
        frame.pp_dof_mb[3] = FMath::Lerp(frame.pp_dof_mb[3], s.MotionBlurAmount, w);
        frame.pp_grade[0] = FMath::Lerp(frame.pp_grade[0], s.ChromaticAberrationIntensity, w);
        frame.pp_grade[1] = FMath::Lerp(frame.pp_grade[1], s.ColorSaturation, w);
        frame.pp_grade[2] = FMath::Lerp(frame.pp_grade[2], s.ColorContrast, w);
        frame.pp_grade[3] = FMath::Lerp(frame.pp_grade[3], s.FilmGrainIntensity, w);
        frame.pp_fade_sss[1] = FMath::Lerp(frame.pp_fade_sss[1], s.SubsurfaceScatteringStrength, w);
        frame.pp_fade_sss[2] = FMath::Lerp(frame.pp_fade_sss[2], s.GlobalGIProbeIntensity, w);
        if (s.bOverrideExposure) frame.sky_color[3] = FMath::Lerp(frame.sky_color[3], s.ExposureBias, w);
        if (s.bOverrideVignette) frame.post_params[0] = FMath::Lerp(frame.post_params[0], s.VignetteIntensity, w);
        if (s.bOverrideBloom) frame.post_params[1] = FMath::Lerp(frame.post_params[1], s.BloomIntensity, w);
        if (s.bOverrideSceneTint) {
            frame.scene_tint[0] = FMath::Lerp(frame.scene_tint[0], s.SceneColorTint.R, w);
            frame.scene_tint[1] = FMath::Lerp(frame.scene_tint[1], s.SceneColorTint.G, w);
            frame.scene_tint[2] = FMath::Lerp(frame.scene_tint[2], s.SceneColorTint.B, w);
        }
    }

    uint32_t pl_cnt = 0;
    uint32_t sl_cnt = 0;
    uint32_t rl_cnt = 0;
    uint32_t local_shadow_cnt = 0;
    float best_refl_w = 0.0f;
    const bool shadows_enabled_global = cv.shadow_enable.Enabled(1);
    auto& clustered_lights = cs.scratch_clustered_lights;
    clustered_lights.clear();
    auto& restir_lights = cs.scratch_restir_lights;
    restir_lights.clear();
    auto& point_shadow_cands = cs.scratch_pt_shadow_cands;
    point_shadow_cands.clear();
    auto& visible_widgets = cs.scratch_widgets;
    visible_widgets.clear();
    auto& visible_decals = cs.scratch_visible_decals;
    visible_decals.clear();
    bool has_any_dir_light = false, has_visible_dir_light = false;
    bool has_any_sky_light = false, has_visible_sky_light = false;
    // Single-pass UClass*-classified scan over world->SceneComponents (collects lights, fog, reflection probes, widgets & decals; zero dynamic_cast on StaticMeshComponents)
    for (USceneComponent* sc : world->SceneComponents) {
        if (!sc) continue;
        const uint16_t roles = ClassifySceneCompClass(sc->GetClass());
        if (roles == kScRoleNone) continue;
        if (roles & kScRoleDirLight) has_any_dir_light = true;
        else if (roles & kScRoleSkyLight) has_any_sky_light = true;
        if (!IsSceneComponentEffectivelyVisible(sc)) continue;
        if (roles & kScRoleDirLight) {
            auto* dl = static_cast<UDirectionalLightComponent*>(sc);
            has_visible_dir_light = true;
            sun_dir = -dl->GetComponentRotation().Vector().GetSafeNormal();
            frame.sun_dir[0] = static_cast<float>(sun_dir.X);
            frame.sun_dir[1] = static_cast<float>(sun_dir.Y);
            frame.sun_dir[2] = static_cast<float>(sun_dir.Z);
            frame.sun_dir[3] = dl->Intensity;
            frame.sun_color[0] = dl->LightColor.R;
            frame.sun_color[1] = dl->LightColor.G;
            frame.sun_color[2] = dl->LightColor.B;
        } else if (roles & kScRoleSkyLight) {
            auto* sl = static_cast<USkyLightComponent*>(sc);
            has_visible_sky_light = true;
            frame.sun_color[3] = sl->Intensity;
            frame.sky_color[0] = sl->LightColor.R;
            frame.sky_color[1] = sl->LightColor.G;
            frame.sky_color[2] = sl->LightColor.B;
        } else if (roles & kScRoleSpotLight) {
            auto* spot = static_cast<USpotLightComponent*>(sc);
            FVector p = spot->GetComponentLocation();
            FVector d = spot->GetComponentRotation().Vector().GetSafeNormal();
            float cos_outer = std::cos(spot->OuterConeAngle * static_cast<float>(PI / 180.0));
            float cos_inner = std::cos(spot->InnerConeAngle * static_cast<float>(PI / 180.0));
            if (clustered_lights.size() < kMaxRenderClusteredLights && !spot->bCastShadows) {
                GpuClusteredLight cl{};
                cl.pos_radius[0] = static_cast<float>(p.X);
                cl.pos_radius[1] = static_cast<float>(p.Y);
                cl.pos_radius[2] = static_cast<float>(p.Z);
                cl.pos_radius[3] = spot->AttenuationRadius;
                cl.color_inten[0] = spot->LightColor.R;
                cl.color_inten[1] = spot->LightColor.G;
                cl.color_inten[2] = spot->LightColor.B;
                cl.color_inten[3] = spot->Intensity;
                cl.dir_cos_outer[0] = static_cast<float>(d.X);
                cl.dir_cos_outer[1] = static_cast<float>(d.Y);
                cl.dir_cos_outer[2] = static_cast<float>(d.Z);
                cl.dir_cos_outer[3] = cos_outer;
                cl.type_cos_inner[0] = 1.0f; // spot light
                cl.type_cos_inner[1] = cos_inner;
                cl.type_cos_inner[2] = 0.0f;
                cl.type_cos_inner[3] = std::max(spot->SourceRadius, 0.0f);
                clustered_lights.push_back(cl);
            }
            if (restir_lights.size() < kMaxRenderClusteredLights) {
                GpuClusteredLight rsl{};
                rsl.pos_radius[0] = static_cast<float>(p.X);
                rsl.pos_radius[1] = static_cast<float>(p.Y);
                rsl.pos_radius[2] = static_cast<float>(p.Z);
                rsl.pos_radius[3] = spot->AttenuationRadius;
                rsl.color_inten[0] = spot->LightColor.R;
                rsl.color_inten[1] = spot->LightColor.G;
                rsl.color_inten[2] = spot->LightColor.B;
                rsl.color_inten[3] = spot->Intensity;
                rsl.dir_cos_outer[0] = static_cast<float>(d.X);
                rsl.dir_cos_outer[1] = static_cast<float>(d.Y);
                rsl.dir_cos_outer[2] = static_cast<float>(d.Z);
                rsl.dir_cos_outer[3] = cos_outer;
                rsl.type_cos_inner[0] = 1.0f; // spot light
                rsl.type_cos_inner[1] = cos_inner;
                rsl.type_cos_inner[2] = (spot->bCastShadows && shadows_enabled_global) ? 1.0f : 0.0f;
                rsl.type_cos_inner[3] = std::max(spot->SourceRadius, 0.0f);
                restir_lights.push_back(rsl);
            }
            if (sl_cnt < kMaxRenderDirectSpotLights) {
                frame.spot_lights[sl_cnt].pos_radius[0] = static_cast<float>(p.X);
                frame.spot_lights[sl_cnt].pos_radius[1] = static_cast<float>(p.Y);
                frame.spot_lights[sl_cnt].pos_radius[2] = static_cast<float>(p.Z);
                frame.spot_lights[sl_cnt].pos_radius[3] = spot->AttenuationRadius;
                frame.spot_lights[sl_cnt].dir_cos_outer[0] = static_cast<float>(d.X);
                frame.spot_lights[sl_cnt].dir_cos_outer[1] = static_cast<float>(d.Y);
                frame.spot_lights[sl_cnt].dir_cos_outer[2] = static_cast<float>(d.Z);
                frame.spot_lights[sl_cnt].dir_cos_outer[3] = cos_outer;
                frame.spot_lights[sl_cnt].color_inten[0] = spot->LightColor.R;
                frame.spot_lights[sl_cnt].color_inten[1] = spot->LightColor.G;
                frame.spot_lights[sl_cnt].color_inten[2] = spot->LightColor.B;
                frame.spot_lights[sl_cnt].color_inten[3] = spot->Intensity;
                frame.spot_lights[sl_cnt].cos_inner_pad[0] = cos_inner;
                frame.spot_lights[sl_cnt].cos_inner_pad[1] = -1.0f;
                if (spot->bCastShadows && local_shadow_cnt < kMaxRenderLocalSpotShadows) {
                    float fov_spot = std::clamp(spot->OuterConeAngle * 2.0f, 15.0f, 150.0f);
                    GpuMat4 sv = MakeLookAtMatrixZUp(p, p + d * 100.0, FVector::UpVector);
                    GpuMat4 sp = MakePerspectiveMatrixZUp(fov_spot, 1.0f, 10.0f, std::max(50.0f, spot->AttenuationRadius));
                    frame.spot_shadow_vp[local_shadow_cnt] = MultiplyMat4(sp, sv);
                    frame.spot_lights[sl_cnt].cos_inner_pad[1] = static_cast<float>(local_shadow_cnt);
                    local_shadow_cnt++;
                }
                sl_cnt++;
            }
        } else if (roles & kScRoleRectLight) {
            auto* rl = static_cast<URectLightComponent*>(sc);
            FVector p = rl->GetComponentLocation();
            FVector r_ax = rl->GetRightVector().GetSafeNormal();
            FVector u_ax = rl->GetUpVector().GetSafeNormal();
            FVector f_ax = rl->GetForwardVector().GetSafeNormal();
            const uint32_t this_rl_idx = rl_cnt;
            if (rl_cnt < kMaxRenderRectLights) {
                frame.rect_lights[rl_cnt].pos_radius[0] = static_cast<float>(p.X);
                frame.rect_lights[rl_cnt].pos_radius[1] = static_cast<float>(p.Y);
                frame.rect_lights[rl_cnt].pos_radius[2] = static_cast<float>(p.Z);
                frame.rect_lights[rl_cnt].pos_radius[3] = rl->AttenuationRadius;
                frame.rect_lights[rl_cnt].right_width[0] = static_cast<float>(r_ax.X);
                frame.rect_lights[rl_cnt].right_width[1] = static_cast<float>(r_ax.Y);
                frame.rect_lights[rl_cnt].right_width[2] = static_cast<float>(r_ax.Z);
                frame.rect_lights[rl_cnt].right_width[3] = rl->SourceWidth * 0.5f;
                frame.rect_lights[rl_cnt].up_height[0] = static_cast<float>(u_ax.X);
                frame.rect_lights[rl_cnt].up_height[1] = static_cast<float>(u_ax.Y);
                frame.rect_lights[rl_cnt].up_height[2] = static_cast<float>(u_ax.Z);
                frame.rect_lights[rl_cnt].up_height[3] = rl->SourceHeight * 0.5f;
                frame.rect_lights[rl_cnt].color_inten[0] = rl->LightColor.R;
                frame.rect_lights[rl_cnt].color_inten[1] = rl->LightColor.G;
                frame.rect_lights[rl_cnt].color_inten[2] = rl->LightColor.B;
                frame.rect_lights[rl_cnt].color_inten[3] = rl->Intensity;
                rl_cnt++;
            }
            if (restir_lights.size() < kMaxRenderClusteredLights) {
                GpuClusteredLight rrl{};
                rrl.pos_radius[0] = static_cast<float>(p.X);
                rrl.pos_radius[1] = static_cast<float>(p.Y);
                rrl.pos_radius[2] = static_cast<float>(p.Z);
                rrl.pos_radius[3] = rl->AttenuationRadius;
                rrl.color_inten[0] = rl->LightColor.R;
                rrl.color_inten[1] = rl->LightColor.G;
                rrl.color_inten[2] = rl->LightColor.B;
                rrl.color_inten[3] = rl->Intensity;
                rrl.dir_cos_outer[0] = static_cast<float>(f_ax.X);
                rrl.dir_cos_outer[1] = static_cast<float>(f_ax.Y);
                rrl.dir_cos_outer[2] = static_cast<float>(f_ax.Z);
                rrl.dir_cos_outer[3] = rl->SourceWidth * 0.5f;
                rrl.type_cos_inner[0] = 2.0f; // rect light
                rrl.type_cos_inner[1] = rl->SourceHeight * 0.5f;
                rrl.type_cos_inner[2] = (rl->bCastShadows && shadows_enabled_global) ? 1.0f : 0.0f;
                rrl.type_cos_inner[3] = (this_rl_idx < kMaxRenderRectLights) ? static_cast<float>(this_rl_idx) : -1.0f;
                restir_lights.push_back(rrl);
            }
        } else if (roles & kScRoleHeightFog) {
            auto* fog = static_cast<UExponentialHeightFogComponent*>(sc);
            if (fog->bEnabled) {
                frame.fog_params[0] = fog->FogDensity * 0.022f;
                frame.fog_params[1] = fog->FogHeightFalloff * 0.001f;
                frame.fog_params[2] = fog->FogMaxOpacity;
                frame.fog_params[3] = fog->StartDistance;
                frame.fog_color[0] = fog->FogInscatteringColor.R;
                frame.fog_color[1] = fog->FogInscatteringColor.G;
                frame.fog_color[2] = fog->FogInscatteringColor.B;
            }
        } else if (roles & kScRoleReflCapture) {
            auto* rc = static_cast<USphereReflectionCaptureComponent*>(sc);
            float rw = rc->ComputeInfluenceWeight(cam_pos);
            if (rw > best_refl_w) {
                best_refl_w = rw;
                frame.reflection_probe[0] = rc->CaptureTint.R;
                frame.reflection_probe[1] = rc->CaptureTint.G;
                frame.reflection_probe[2] = rc->CaptureTint.B;
                frame.reflection_probe[3] = rw;
                frame.pp_fade_color[3] = rc->Brightness;
            }
        } else if (roles & kScRolePointLight) {
            auto* pl = static_cast<UPointLightComponent*>(sc);
            FVector p = pl->GetComponentLocation();
            constexpr float kInvFourPi = 1.0f / (4.0f * 3.14159265f);
            constexpr float kUnitlessToCd = 16.0f / (100.0f * 100.0f); // UE5 legacy Unitless = 16 / cm^2 -> 0.0016 cd
            const float eff_cd = (pl->IntensityUnits == 1u) ? pl->Intensity
                               : ((pl->IntensityUnits == 2u) ? (pl->Intensity * kInvFourPi)
                                                             : (pl->Intensity * kUnitlessToCd));
            // Unified cross-backend GPU intensity ABI: all shaders scale color_inten.w * 0.0005 to recover eff_cd.
            const float gpu_inten = eff_cd * 2000.0f;
            if (clustered_lights.size() < kMaxRenderClusteredLights) {
                GpuClusteredLight cl{};
                cl.pos_radius[0] = static_cast<float>(p.X);
                cl.pos_radius[1] = static_cast<float>(p.Y);
                cl.pos_radius[2] = static_cast<float>(p.Z);
                cl.pos_radius[3] = pl->AttenuationRadius;
                cl.color_inten[0] = pl->LightColor.R;
                cl.color_inten[1] = pl->LightColor.G;
                cl.color_inten[2] = pl->LightColor.B;
                cl.color_inten[3] = gpu_inten;
                cl.type_cos_inner[0] = 0.0f; // point light
                cl.type_cos_inner[2] = pl->bCastShadows ? 1.0f : 0.0f;
                cl.type_cos_inner[3] = std::max(pl->SourceRadius, 0.0f);
                clustered_lights.push_back(cl);
            }
            if (restir_lights.size() < kMaxRenderClusteredLights) {
                GpuClusteredLight rpl{};
                rpl.pos_radius[0] = static_cast<float>(p.X);
                rpl.pos_radius[1] = static_cast<float>(p.Y);
                rpl.pos_radius[2] = static_cast<float>(p.Z);
                rpl.pos_radius[3] = pl->AttenuationRadius;
                rpl.color_inten[0] = pl->LightColor.R;
                rpl.color_inten[1] = pl->LightColor.G;
                rpl.color_inten[2] = pl->LightColor.B;
                rpl.color_inten[3] = gpu_inten;
                rpl.type_cos_inner[0] = 0.0f; // point light
                rpl.type_cos_inner[2] = (pl->bCastShadows && shadows_enabled_global) ? 1.0f : 0.0f;
                rpl.type_cos_inner[3] = std::max(pl->SourceRadius, 0.0f);
                restir_lights.push_back(rpl);
            }
            if (pl_cnt < kMaxRenderDirectPointLights) {
                frame.point_lights[pl_cnt].pos_radius[0] = static_cast<float>(p.X);
                frame.point_lights[pl_cnt].pos_radius[1] = static_cast<float>(p.Y);
                frame.point_lights[pl_cnt].pos_radius[2] = static_cast<float>(p.Z);
                frame.point_lights[pl_cnt].pos_radius[3] = pl->AttenuationRadius;
                frame.point_lights[pl_cnt].color_inten[0] = pl->LightColor.R;
                frame.point_lights[pl_cnt].color_inten[1] = pl->LightColor.G;
                frame.point_lights[pl_cnt].color_inten[2] = pl->LightColor.B;
                frame.point_lights[pl_cnt].color_inten[3] = gpu_inten;
                if (pl->bCastShadows && pl->AttenuationRadius > 15.f) {
                    FBoxSphereBounds lb(p, FVector(pl->AttenuationRadius), pl->AttenuationRadius);
                    const bool vis = IsBoundsInFrustum(frustum, lb);
                    point_shadow_cands.push_back({pl_cnt, p, pl->AttenuationRadius, (p - cam_pos).SizeSquared(), vis});
                }
                pl_cnt++;
            }
        }
        if (roles & kScRoleWidget) {
            auto* wc = static_cast<UWidgetComponent*>(sc);
            if (wc->Widget && wc->Widget->RootWidget) {
                visible_widgets.push_back(wc);
            }
        }
        if (roles & kScRoleDecal) {
            visible_decals.push_back(static_cast<UDecalComponent*>(sc));
        }
    }
    if (has_any_dir_light && !has_visible_dir_light) {
        frame.sun_dir[3] = 0.0f;
    }
    if (has_any_sky_light && !has_visible_sky_light) {
        frame.sun_color[3] = 0.0f;
    }

    // Build omnidirectional point-light shadow cubemap face matrices (up to 4 nearest shadow-casting point lights)
    struct ActivePtShadowSphere { FVector pos; float radius = 0.f; };
    ActivePtShadowSphere active_pt_shadow_spheres[4]{};
    uint32_t active_pt_shadow_count = 0u;
    {
        constexpr float kPtShadowNear = 15.0f;
        GpuPointShadowInfo ps_info{};
        GpuPointShadowFaceMatrices ps_mats{};
        ps_info.near_far_cnt[0] = kPtShadowNear;
        ps_info.near_far_cnt[1] = 0.004f; // linear view-space bias slope (cm/cm, floor 1.5 cm)
        ps_info.near_far_cnt[2] = 0.f;
        for (int i = 0; i < 16; ++i) ps_info.light_to_slot[i] = -1;

        if (!point_shadow_cands.empty() && shadows_enabled_global) {
            std::sort(point_shadow_cands.begin(), point_shadow_cands.end(),
                      [](const PointShadowCand& a, const PointShadowCand& b) {
                          if (a.in_frustum != b.in_frustum) return a.in_frustum;
                          return a.dist_sq < b.dist_sq;
                      });
            const uint32_t nps = std::min<uint32_t>(static_cast<uint32_t>(point_shadow_cands.size()), 4u);
            active_pt_shadow_count = nps;
            ps_info.near_far_cnt[2] = static_cast<float>(nps);
            // Sticky PointShadow slot allocation with frustum/distance hysteresis:
            // Keep resident lights pinned to their existing slots and evict at most 1 slot/frame
            // during continuous camera motion so flythroughs do not storm all 4 cubemaps (24 faces).
            int slot_to_cand[4] = {-1, -1, -1, -1};
            std::vector<bool> cand_assigned(point_shadow_cands.size(), false);
            for (uint32_t s = 0; s < nps; ++s) {
                if (!cs.pt_shadow_slot_used[s]) continue;
                for (size_t ci = 0; ci < point_shadow_cands.size(); ++ci) {
                    if (cand_assigned[ci]) continue;
                    const auto& c = point_shadow_cands[ci];
                    if ((c.pos - cs.pt_shadow_slot_pos[s]).SizeSquared() < 1.0 &&
                        std::fabs(c.radius - cs.pt_shadow_slot_rad[s]) < 1.0f) {
                        slot_to_cand[s] = static_cast<int>(ci);
                        cand_assigned[ci] = true;
                        break;
                    }
                }
            }
            // Fill any empty slots first with the highest-priority unassigned candidates
            for (uint32_t s = 0; s < nps; ++s) {
                if (slot_to_cand[s] >= 0) continue;
                for (size_t ci = 0; ci < point_shadow_cands.size(); ++ci) {
                    if (!cand_assigned[ci]) {
                        slot_to_cand[s] = static_cast<int>(ci);
                        cand_assigned[ci] = true;
                        break;
                    }
                }
            }
            // Consider evicting a resident slot only when a strictly better unassigned candidate clears hysteresis
            const uint32_t max_evictions = (!camera_cut && cam_moved_this_frame) ? 1u : 4u;
            uint32_t evictions_done = 0u;
            for (size_t ci = 0; ci < point_shadow_cands.size() && evictions_done < max_evictions; ++ci) {
                if (cand_assigned[ci]) continue;
                const auto& cand = point_shadow_cands[ci];
                int worst_slot = -1;
                for (uint32_t s = 0; s < nps; ++s) {
                    if (slot_to_cand[s] < 0) continue;
                    const auto& res_c = point_shadow_cands[static_cast<size_t>(slot_to_cand[s])];
                    bool better_with_hyst = false;
                    if (cand.in_frustum && !res_c.in_frustum) {
                        better_with_hyst = true;
                    } else if (cand.in_frustum == res_c.in_frustum && cand.dist_sq < res_c.dist_sq * 0.64) {
                        better_with_hyst = true;
                    }
                    if (better_with_hyst) {
                        if (worst_slot < 0) {
                            worst_slot = static_cast<int>(s);
                        } else {
                            const auto& ws_c = point_shadow_cands[static_cast<size_t>(slot_to_cand[worst_slot])];
                            if (ws_c.in_frustum && !res_c.in_frustum) {
                                worst_slot = static_cast<int>(s);
                            } else if (ws_c.in_frustum == res_c.in_frustum && res_c.dist_sq > ws_c.dist_sq) {
                                worst_slot = static_cast<int>(s);
                            }
                        }
                    }
                }
                if (worst_slot >= 0) {
                    cand_assigned[static_cast<size_t>(slot_to_cand[worst_slot])] = false;
                    slot_to_cand[worst_slot] = static_cast<int>(ci);
                    cand_assigned[ci] = true;
                    evictions_done++;
                }
            }
            for (uint32_t s = 0; s < 4u; ++s) {
                cs.pt_shadow_slot_used[s] = false;
            }
            // Exact right-handed orthonormal bases matching Metal/DX12 cubemap face directions (+X,-X,+Y,-Y,+Z,-Z)
            static const float kFaceRight[6][3] = {
                { 0, 0,-1}, { 0, 0, 1}, { 1, 0, 0}, { 1, 0, 0}, { 1, 0, 0}, {-1, 0, 0}
            };
            static const float kFaceUp[6][3] = {
                { 0, 1, 0}, { 0, 1, 0}, { 0, 0,-1}, { 0, 0, 1}, { 0, 1, 0}, { 0, 1, 0}
            };
            static const float kFaceFwd[6][3] = {
                { 1, 0, 0}, {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}, { 0, 0, 1}, { 0, 0,-1}
            };
            for (uint32_t slot = 0; slot < nps; ++slot) {
                if (slot_to_cand[slot] < 0) continue;
                const auto& c = point_shadow_cands[static_cast<size_t>(slot_to_cand[slot])];
                cs.pt_shadow_slot_used[slot] = true;
                cs.pt_shadow_slot_pos[slot] = c.pos;
                cs.pt_shadow_slot_rad[slot] = c.radius;
                active_pt_shadow_spheres[slot] = {c.pos, c.radius};
                ps_info.pos_radius[slot][0] = static_cast<float>(c.pos.X);
                ps_info.pos_radius[slot][1] = static_cast<float>(c.pos.Y);
                ps_info.pos_radius[slot][2] = static_cast<float>(c.pos.Z);
                ps_info.pos_radius[slot][3] = c.radius;
                if (c.pl_index < 16u) ps_info.light_to_slot[c.pl_index] = static_cast<int32_t>(slot);
                GpuMat4 proj90 = MakePerspectiveMatrixZUp(90.0f, 1.0f, kPtShadowNear, std::max(50.0f, c.radius));
                for (uint32_t f = 0; f < 6u; ++f) {
                    const float rx = kFaceRight[f][0], ry = kFaceRight[f][1], rz = kFaceRight[f][2];
                    const float ux = kFaceUp[f][0],    uy = kFaceUp[f][1],    uz = kFaceUp[f][2];
                    const float fx = kFaceFwd[f][0],   fy = kFaceFwd[f][1],   fz = kFaceFwd[f][2];
                    const float ex = static_cast<float>(c.pos.X);
                    const float ey = static_cast<float>(c.pos.Y);
                    const float ez = static_cast<float>(c.pos.Z);
                    GpuMat4 fv{};
                    fv.m[0]  = rx; fv.m[4]  = ry; fv.m[8]  = rz; fv.m[12] = -(rx*ex + ry*ey + rz*ez);
                    fv.m[1]  = ux; fv.m[5]  = uy; fv.m[9]  = uz; fv.m[13] = -(ux*ex + uy*ey + uz*ez);
                    fv.m[2]  = fx; fv.m[6]  = fy; fv.m[10] = fz; fv.m[14] = -(fx*ex + fy*ey + fz*ez);
                    fv.m[15] = 1.0f;
                    ps_mats.face_vp[slot][f] = MultiplyMat4(proj90, fv);
                }
            }
        } else {
            for (uint32_t s = 0; s < 4u; ++s) {
                cs.pt_shadow_slot_used[s] = false;
            }
        }
        device_->UploadPointShadowInfo(ps_info, ps_mats);
    }
    const int cluster_mode = cv.clustered_lights.GetInt(1);
    const bool use_clustered = ShouldUseClusteredLights(cluster_mode, static_cast<uint32_t>(clustered_lights.size()));
    if (use_clustered) {
        device_->UploadClusteredLights(clustered_lights);
        uint32_t kept_spots = 0;
        for (uint32_t i = 0; i < sl_cnt; ++i) {
            if (frame.spot_lights[i].cos_inner_pad[1] >= 0.0f) {
                if (kept_spots != i) frame.spot_lights[kept_spots] = frame.spot_lights[i];
                kept_spots++;
            }
        }
        sl_cnt = kept_spots;
    } else {
        device_->UploadClusteredLights({});
    }
    frame.post_params[3] = static_cast<float>(pl_cnt);
    frame.fog_color[3] = static_cast<float>(rl_cnt);
    frame.pp_fade_sss[3] = static_cast<float>(local_shadow_cnt);

    // Upload Global SDF + trace dynamic GI probes + upload 3D Surface-Cache GI volume using actual scene lights
    if (world->GlobalSDF && world->GlobalSDF->IsBuilt()) {
        if (cs.uploaded_sdf_id != world->GlobalSDF->VolumeId()) {
            if (device_->UploadGlobalSDF(*world->GlobalSDF)) {
                cs.uploaded_sdf_id = world->GlobalSDF->VolumeId();
                cs.gi_bmin = world->GlobalSDF->BoundsMin();
                cs.gi_bmax = world->GlobalSDF->BoundsMax();
                cs.dynamic_gi_probes.clear();
            }
        }
        if (cv.viogi_dyn_sdf.Enabled(1)) {
            auto mixHash = [](uint64_t& h, const void* ptr, size_t n) {
                const auto* b = static_cast<const uint8_t*>(ptr);
                for (size_t i = 0; i < n; ++i) {
                    h ^= static_cast<uint64_t>(b[i]);
                    h *= 1099511628211ULL;
                }
            };
            // Split global sun/sky/SDF hash (immediate update for #147 sky/sun changes; excludes
            // frame.sky_color[3] post-process ExposureBias) from local point-light hash (throttled
            // so camera flythroughs do not synchronously stall the GPU every frame).
            uint64_t global_gi_hash = 14695981039346656037ULL;
            mixHash(global_gi_hash, &cs.uploaded_sdf_id, sizeof(cs.uploaded_sdf_id));
            mixHash(global_gi_hash, frame.sun_dir, sizeof(frame.sun_dir));
            mixHash(global_gi_hash, frame.sun_color, sizeof(frame.sun_color));
            mixHash(global_gi_hash, frame.sky_color, 3u * sizeof(float));

            uint64_t point_gi_hash = 14695981039346656037ULL;
            mixHash(point_gi_hash, &pl_cnt, sizeof(pl_cnt));
            for (uint32_t pi = 0u; pi < pl_cnt; ++pi) {
                mixHash(point_gi_hash, &frame.point_lights[pi], sizeof(frame.point_lights[pi]));
            }
            const bool global_changed = (global_gi_hash != cs.last_gi_global_hash);
            const bool point_changed = (point_gi_hash != cs.last_gi_light_hash) &&
                                       ((cs.frame_counter - cs.last_gi_frame) >= 16u);
            if (cs.dynamic_gi_probes.empty() || global_changed || point_changed) {
                if (device_->UpdateDynamicGIProbes(frame, cs.gi_bmin, cs.gi_bmax,
                                                   cs.gi_nx, cs.gi_ny, cs.gi_nz, &cs.dynamic_gi_probes)) {
                    cs.last_gi_frame = cs.frame_counter;
                    cs.last_gi_global_hash = global_gi_hash;
                    cs.last_gi_light_hash = point_gi_hash;
                }
            }
        }
    }
    const float static_sky_norm = std::max(frame.sun_color[3], 0.0f) * (1.0f / 1.8f);
    const float static_sun_norm = std::clamp(frame.sun_dir[3] / 3.45f, 0.0f, 1.0f);
    const float static_gi_scale = (frame.sun_color[3] <= 0.0f && frame.sun_dir[3] <= 0.0f)
        ? 0.0f
        : ((frame.sun_dir[3] <= 0.0f) ? static_sky_norm : std::max(static_sky_norm, static_sun_norm));
    const bool surface_cache_on = cv.viogi_surf_cache.Enabled(1);
    if (!surface_cache_on) {
        device_->UploadSurfaceCacheProbes(FVector::ZeroVector, FVector::ZeroVector, 0, 0, 0, {}, 0.0f);
        cs.uploaded_probe_grid_id = Uuid7::Nil();
    } else if (world->IrradianceGrid && world->IrradianceGrid->IsBuilt() &&
               cs.dynamic_gi_probes.empty()) {
        if (static_gi_scale <= 1e-4f) {
            if (cs.uploaded_probe_grid_id.IsValid()) {
                device_->UploadSurfaceCacheProbes(FVector::ZeroVector, FVector::ZeroVector, 0, 0, 0, {}, 0.0f);
                cs.uploaded_probe_grid_id = Uuid7::Nil();
                cs.uploaded_probe_scale = 0.0f;
            }
        } else if (cs.uploaded_probe_grid_id != world->IrradianceGrid->GridId() ||
                   std::fabs(cs.uploaded_probe_scale - static_gi_scale) > 1e-3f) {
            const auto& raw_probes = world->IrradianceGrid->Probes();
            std::vector<FVioSHIrradiance> scaled_probes;
            const std::vector<FVioSHIrradiance>* upload_ptr = &raw_probes;
            if (std::fabs(static_gi_scale - 1.0f) > 1e-3f) {
                scaled_probes = raw_probes;
                for (auto& pr : scaled_probes) {
                    for (int b = 0; b < 4; ++b) {
                        for (int c = 0; c < 3; ++c) pr.sh[b][c] *= static_gi_scale;
                    }
                }
                upload_ptr = &scaled_probes;
            }
            if (device_->UploadSurfaceCacheProbes(world->IrradianceGrid->BoundsMin(),
                                                  world->IrradianceGrid->BoundsMax(),
                                                  world->IrradianceGrid->DimX(),
                                                  world->IrradianceGrid->DimY(),
                                                  world->IrradianceGrid->DimZ(),
                                                  *upload_ptr,
                                                  0.85f)) {
                cs.uploaded_probe_grid_id = world->IrradianceGrid->GridId();
                cs.uploaded_probe_scale = static_gi_scale;
            }
        }
    }

    if (!cs.dynamic_gi_probes.empty() && cs.dynamic_gi_probes.size() == static_cast<size_t>(cs.gi_nx * cs.gi_ny * cs.gi_nz)) {
        FVector ext = cs.gi_bmax - cs.gi_bmin;
        auto clamp01 = [](double v) { return std::clamp(v, 0.0, 1.0); };
        double fx = clamp01((cam_pos.X - cs.gi_bmin.X) / std::max(ext.X, 1.0)) * (cs.gi_nx - 1);
        double fy = clamp01((cam_pos.Y - cs.gi_bmin.Y) / std::max(ext.Y, 1.0)) * (cs.gi_ny - 1);
        double fz = clamp01((cam_pos.Z - cs.gi_bmin.Z) / std::max(ext.Z, 1.0)) * (cs.gi_nz - 1);
        int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy), z0 = static_cast<int>(fz);
        int x1 = std::min(x0 + 1, cs.gi_nx - 1), y1 = std::min(y0 + 1, cs.gi_ny - 1), z1 = std::min(z0 + 1, cs.gi_nz - 1);
        float tx = static_cast<float>(fx - x0), ty = static_cast<float>(fy - y0), tz = static_cast<float>(fz - z0);
        auto at = [&](int x, int y, int z) -> const FVioSHIrradiance& {
            return cs.dynamic_gi_probes[static_cast<size_t>((z * cs.gi_ny + y) * cs.gi_nx + x)];
        };
        for (int b = 0; b < 4; ++b) {
            for (int c = 0; c < 4; ++c) {
                float c000 = at(x0,y0,z0).sh[b][c], c100 = at(x1,y0,z0).sh[b][c];
                float c010 = at(x0,y1,z0).sh[b][c], c110 = at(x1,y1,z0).sh[b][c];
                float c001 = at(x0,y0,z1).sh[b][c], c101 = at(x1,y0,z1).sh[b][c];
                float c011 = at(x0,y1,z1).sh[b][c], c111 = at(x1,y1,z1).sh[b][c];
                float c00 = c000 + (c100 - c000) * tx, c10 = c010 + (c110 - c010) * tx;
                float c01 = c001 + (c101 - c001) * tx, c11 = c011 + (c111 - c011) * tx;
                float c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
                frame.gi_sh[b][c] = c0 + (c1 - c0) * tz;
            }
        }
        if (frame.pp_fade_sss[2] <= 0.001f) frame.pp_fade_sss[2] = 0.22f;
    } else if (world->IrradianceGrid && world->IrradianceGrid->IsBuilt()) {
        if (static_gi_scale > 1e-4f) {
            FVioSHIrradiance sh = world->IrradianceGrid->SampleSH(cam_pos);
            for (int b = 0; b < 4; ++b) {
                for (int c = 0; c < 3; ++c) frame.gi_sh[b][c] = sh.sh[b][c] * static_gi_scale;
                frame.gi_sh[b][3] = sh.sh[b][3];
            }
            if (frame.pp_fade_sss[2] <= 0.001f) frame.pp_fade_sss[2] = 0.22f;
        } else {
            for (int b = 0; b < 4; ++b) {
                for (int c = 0; c < 4; ++c) frame.gi_sh[b][c] = 0.0f;
            }
        }
    }
    // Issue #143: Frame-time-based exponential eye adaptation dt in unused frame.gi_sh[0][3]
    // (placed strictly AFTER all frame.gi_sh[b][c] writes above).
    {
        const double cur_world_time = world->GetTimeSeconds();
        double dt_d = 0.0;
        if (cs.has_prev_world_time && cur_world_time > cs.prev_world_time) {
            dt_d = cur_world_time - cs.prev_world_time;
        } else if (world->GetDeltaSeconds() > 1e-4f) {
            dt_d = static_cast<double>(world->GetDeltaSeconds());
        } else {
            dt_d = 1.0 / 60.0;
        }
        frame.gi_sh[0][3] = static_cast<float>(std::clamp(dt_d, 1.0 / 240.0, 0.25));
        cs.prev_world_time = cur_world_time;
        cs.has_prev_world_time = true;
    }

    // Texel-snapped 3-Cascade 2048x2048 Directional Sun Shadow Maps (near 22m, mid 95m, far 400m)
    const float kCascadeHalfExtents[3] = {2200.f, 9500.f, 40000.f};
    const double kCascadeFwdOffsets[3] = {1100.0, 4800.0, 18000.0};
    const double kCascadeDepthHalf[3] = {8000.0, 18000.0, 40000.0};
    const bool static_csm_cache = (world->PrimitiveComponents.Num() > 64);
    const FVector sun_unit = sun_dir.GetSafeNormal();
    const FVector light_ref_up = (std::fabs(FVector::DotProduct(-sun_unit, FVector::UpVector)) > 0.99)
        ? FVector(0.0, 1.0, 0.0) : FVector::UpVector;
    const FVector light_right = FVector::CrossProduct(light_ref_up, -sun_unit).GetSafeNormal();
    const FVector light_up = FVector::CrossProduct(-sun_unit, light_right).GetSafeNormal();
    for (int ci = 0; ci < 3; ++ci) {
        FVector c_center = cam_pos + cam_fwd * kCascadeFwdOffsets[ci];
        const double texel_world = (2.0 * static_cast<double>(kCascadeHalfExtents[ci])) / 2048.0;
        const double snap_texels = static_csm_cache ? 256.0 : 1.0;
        const double tile_world = texel_world * snap_texels;
        if (tile_world > 1e-4) {
            double rx = FVector::DotProduct(c_center, light_right);
            double ry = FVector::DotProduct(c_center, light_up);
            double rz = FVector::DotProduct(c_center, -sun_unit);
            rx = std::floor(rx / tile_world) * tile_world;
            ry = std::floor(ry / tile_world) * tile_world;
            if (static_csm_cache) rz = std::floor(rz / tile_world) * tile_world;
            c_center = light_right * rx + light_up * ry + (-sun_unit) * rz;
        }
        const FVector c_eye = c_center + sun_unit * kCascadeDepthHalf[ci];
        GpuMat4 lv = MakeLookAtMatrixZUp(c_eye, c_center, FVector::UpVector);
        GpuMat4 lp = MakeOrthoMatrixZUp(kCascadeHalfExtents[ci], 100.f, static_cast<float>(kCascadeDepthHalf[ci] * 2.0 + 1000.0));
        frame.cascade_view_proj[ci] = MultiplyMat4(lp, lv);
    }
    frame.cascade_splits[0] = kCascadeHalfExtents[0];
    frame.cascade_splits[1] = kCascadeHalfExtents[1];
    frame.cascade_splits[2] = kCascadeHalfExtents[2];
    frame.cascade_splits[3] = static_cast<float>(sl_cnt);
    frame.shadow_params[0] = shadows_enabled_global ? 1.f : 0.f;
    frame.shadow_params[1] = 0.00065f;
    frame.shadow_params[2] = 1.f / 2048.f;
    frame.shadow_params[3] = kCascadeHalfExtents[2];
    const FVector far_shadow_center = cam_pos + cam_fwd * kCascadeFwdOffsets[2];

    // 3. Collect draw items & batched GPU skin dispatches via O(1) PrimitiveKind dispatch (zero dynamic_cast, reusable scratch buffers!)
    auto& draws = cs.scratch_draws_unsorted;
    draws.clear();
    if (draws.capacity() < static_cast<size_t>(world->PrimitiveComponents.Num()) + 64u) {
        draws.reserve(static_cast<size_t>(world->PrimitiveComponents.Num()) * 5u / 4u + 64u);
    }

    auto& pending_skins = cs.scratch_pending_skins;
    pending_skins.clear();
    auto& frame_bone_pool = cs.scratch_bone_pool;
    frame_bone_pool.clear();
    auto& frame_prev_bone_pool = cs.scratch_prev_bone_pool;
    frame_prev_bone_pool.clear();
    auto& frame_delta_pool = cs.scratch_delta_pool;
    frame_delta_pool.clear();
    auto& frame_inst_pool = cs.scratch_inst_pool;
    frame_inst_pool.clear();
    auto& pending_inst_refs = cs.scratch_inst_refs;
    pending_inst_refs.clear();

    uint32_t total_tris = 0;
    uint32_t skinned_cnt = 0;
    uint32_t draws_culled = 0;
    uint32_t skinned_culled = 0;

    static const FName kRoughnessNames[5] = {FName(TEXT("Roughness")), FName(TEXT("Rough")), FName(TEXT("Microroughness")), FName(TEXT("BaseRoughness")), FName(TEXT("RoughnessFactor"))};
    static const FName kMetalnessNames[4] = {FName(TEXT("Metalness")), FName(TEXT("MetalFraction")), FName(TEXT("MetallicFactor")), FName(TEXT("Metallic"))};
    static const FName kOpacityNames[2]   = {FName(TEXT("Opacity")), FName(TEXT("FaceOpacity"))};
    static const FName kEmissiveNames[3]  = {FName(TEXT("EmissiveColor")), FName(TEXT("EmissiveFactor")), FName(TEXT("Emissive"))};
    static const FName kEmissiveStrength(TEXT("EmissiveStrength"));
    static const FName kWet(TEXT("Wet"));
    static const FName kWarmBalance(TEXT("WarmBalance"));

    const bool gpu_tex_compress = cv.tex_gpu_compress.Enabled(1);
    const bool ddc_enabled = cv.ddc_enable.Enabled(1) && DerivedDataCache::Get().IsEnabled();
    const bool vio_meshlet_enabled = cv.vio_meshlet.Enabled(1);
    const bool vio_meshlet_autobuild = vio_meshlet_enabled && cv.vio_meshlet_autobuild.Enabled(1);
    const uint32_t vio_meshlet_autothresh = static_cast<uint32_t>(std::max(1024, cv.vio_meshlet_autothresh.GetInt(4096)));
    const bool supports_mesh_shaders = device_->SupportsMeshShaders();
    bool any_custom_shader_draw = false;
    const bool profile_frame1 = (cs.frame_counter == 1u);
    double pf_tex_ms = 0.0, pf_mat_ms = 0.0, pf_proc_ms = 0.0, pf_static_ms = 0.0, pf_skin_ms = 0.0, pf_blas_ms = 0.0, pf_aaa_ms = 0.0;
    uint32_t pf_tex_hits = 0u, pf_tex_misses = 0u, pf_mat_compiled = 0u;

    auto uploadTexWithFormat = [&](UTexture2D* tex, bool is_srgb) -> Uuid7 {
        if (!tex) return Uuid7::Nil();
        if (tex->GpuTextureId.IsValid()) {
            cs.frame_tex_demands.Touch(tex->GpuTextureId);
            return tex->GpuTextureId;
        }
        // Fast DDC compressed lazy-load path (0 MB CPU RGBA8 staging during project_load!)
        if (tex->RGBA8Pixels.empty() && !tex->DdcTexKey.empty()) {
            const double t_tx0 = profile_frame1 ? FPlatformTime::Seconds() : 0.0;
            std::vector<uint8_t> blob;
            bool ok_ddc = false;
            if (DerivedDataCache::Get().Get(tex->DdcTexKey, blob) && blob.size() >= 20u) {
                uint32_t hdr[5]{};
                std::memcpy(hdr, blob.data(), sizeof(hdr));
                if (hdr[0] == 0x54424331u && hdr[4] > 0u && hdr[4] <= 16u) {
                    const ECompressedTexFormat fmt = static_cast<ECompressedTexFormat>(hdr[3]);
                    std::vector<CompressedMipLevel> mips;
                    mips.reserve(hdr[4]);
                    size_t off = 20u;
                    bool ok_p = true;
                    uint64_t gpu_bytes = 0u;
                    for (uint32_t mi = 0; ok_p && mi < hdr[4]; ++mi) {
                        if (off + 12u > blob.size()) { ok_p = false; break; }
                        uint32_t mhdr[3]{};
                        std::memcpy(mhdr, blob.data() + off, sizeof(mhdr));
                        off += 12u;
                        if (off + mhdr[2] > blob.size()) { ok_p = false; break; }
                        CompressedMipLevel ml;
                        ml.width = static_cast<int>(mhdr[0]);
                        ml.height = static_cast<int>(mhdr[1]);
                        ml.data.assign(blob.begin() + static_cast<std::ptrdiff_t>(off),
                                       blob.begin() + static_cast<std::ptrdiff_t>(off + mhdr[2]));
                        off += mhdr[2];
                        gpu_bytes += mhdr[2];
                        mips.push_back(std::move(ml));
                    }
                    if (ok_p && off == blob.size() && !mips.empty()) {
                        tex->GpuTextureId = tex->ObjectId;
                        if (device_->UploadTextureCompressedEx(tex->GpuTextureId, fmt,
                                                               static_cast<int>(hdr[1]),
                                                               static_cast<int>(hdr[2]), mips, is_srgb)) {
                            // Populate linear mean albedo from a compact compressed mip so DXR TLAS hits carry real surface color (not white!)
                            if (fmt == ECompressedTexFormat::BC1_DXT1 || fmt == ECompressedTexFormat::BC3_DXT5) {
                                const CompressedMipLevel* smip = &mips.back();
                                for (const auto& ml : mips) {
                                    if (ml.width <= 16 && ml.height <= 16) { smip = &ml; break; }
                                }
                                const int mw = smip->width, mh = smip->height;
                                const int bcols = (mw + 3) / 4, brows = (mh + 3) / 4;
                                const size_t blk_sz = (fmt == ECompressedTexFormat::BC3_DXT5) ? 16u : 8u;
                                if (mw > 0 && mh > 0 && smip->data.size() >= static_cast<size_t>(bcols) * static_cast<size_t>(brows) * blk_sz) {
                                    auto unpack565 = [](uint16_t c, int out[3]) {
                                        const int r5 = (c >> 11) & 31, g6 = (c >> 5) & 63, b5 = c & 31;
                                        out[0] = (r5 << 3) | (r5 >> 2);
                                        out[1] = (g6 << 2) | (g6 >> 4);
                                        out[2] = (b5 << 3) | (b5 >> 2);
                                    };
                                    double sr = 0.0, sg = 0.0, sb = 0.0, sw = 0.0;
                                    double ur = 0.0, ug = 0.0, ub = 0.0, uw = 0.0;
                                    for (int by = 0; by < brows; ++by) {
                                        for (int bx = 0; bx < bcols; ++bx) {
                                            const uint8_t* blk = smip->data.data() + (static_cast<size_t>(by) * static_cast<size_t>(bcols) + static_cast<size_t>(bx)) * blk_sz;
                                            int apal[8]; uint64_t abits = 0u;
                                            if (fmt == ECompressedTexFormat::BC3_DXT5) {
                                                const int a0 = blk[0], a1 = blk[1];
                                                apal[0] = a0; apal[1] = a1;
                                                if (a0 > a1) {
                                                    for (int k = 1; k <= 6; ++k) apal[k + 1] = ((7 - k) * a0 + k * a1 + 3) / 7;
                                                } else {
                                                    for (int k = 1; k <= 4; ++k) apal[k + 1] = ((5 - k) * a0 + k * a1 + 2) / 5;
                                                    apal[6] = 0; apal[7] = 255;
                                                }
                                                for (int bi = 0; bi < 6; ++bi) abits |= (static_cast<uint64_t>(blk[2 + bi]) << (bi * 8));
                                            }
                                            const uint8_t* cblk = blk + (fmt == ECompressedTexFormat::BC3_DXT5 ? 8u : 0u);
                                            const uint16_t c0 = static_cast<uint16_t>(cblk[0] | (cblk[1] << 8));
                                            const uint16_t c1 = static_cast<uint16_t>(cblk[2] | (cblk[3] << 8));
                                            int cpal[4][3];
                                            unpack565(c0, cpal[0]); unpack565(c1, cpal[1]);
                                            if (c0 > c1 || fmt == ECompressedTexFormat::BC3_DXT5) {
                                                for (int k = 0; k < 3; ++k) {
                                                    cpal[2][k] = (2 * cpal[0][k] + cpal[1][k] + 1) / 3;
                                                    cpal[3][k] = (cpal[0][k] + 2 * cpal[1][k] + 1) / 3;
                                                }
                                            } else {
                                                for (int k = 0; k < 3; ++k) {
                                                    cpal[2][k] = (cpal[0][k] + cpal[1][k]) / 2;
                                                    cpal[3][k] = 0;
                                                }
                                            }
                                            const uint32_t cidx = static_cast<uint32_t>(cblk[4]) | (static_cast<uint32_t>(cblk[5]) << 8) |
                                                                  (static_cast<uint32_t>(cblk[6]) << 16) | (static_cast<uint32_t>(cblk[7]) << 24);
                                            for (int py = 0; py < 4 && by * 4 + py < mh; ++py) {
                                                for (int px = 0; px < 4 && bx * 4 + px < mw; ++px) {
                                                    const int pi = py * 4 + px;
                                                    const int ci = static_cast<int>((cidx >> (pi * 2)) & 3u);
                                                    const float r = std::pow(cpal[ci][0] * (1.0f / 255.0f), 2.2f);
                                                    const float g = std::pow(cpal[ci][1] * (1.0f / 255.0f), 2.2f);
                                                    const float b = std::pow(cpal[ci][2] * (1.0f / 255.0f), 2.2f);
                                                    const int a = (fmt == ECompressedTexFormat::BC3_DXT5) ? apal[(abits >> (pi * 3)) & 7u] : 255;
                                                    ur += r; ug += g; ub += b; uw += 1.0;
                                                    if (a >= 64) { sr += r; sg += g; sb += b; sw += 1.0; }
                                                }
                                            }
                                        }
                                    }
                                    if (sw > 0.0) {
                                        cs.tex_mean_albedo[tex->GpuTextureId] = {
                                            static_cast<float>(sr / sw), static_cast<float>(sg / sw), static_cast<float>(sb / sw)};
                                    } else if (uw > 0.0) {
                                        cs.tex_mean_albedo[tex->GpuTextureId] = {
                                            static_cast<float>(ur / uw), static_cast<float>(ug / uw), static_cast<float>(ub / uw)};
                                    }
                                }
                            }
                            cs.streaming_pool.RegisterTexture(tex->GpuTextureId, gpu_bytes,
                                                              static_cast<int>(hdr[1]),
                                                              static_cast<int>(hdr[2]),
                                                              static_cast<int>(mips.size()),
                                                              cs.frame_counter, true);
                            cs.tex_stream_assets[tex->GpuTextureId] = {
                                tex->ObjectId, tex->DdcTexKey, std::string{}, tex->SourceDiskPath,
                                fmt, is_srgb, true, static_cast<int>(hdr[1]), static_cast<int>(hdr[2]),
                                static_cast<int>(mips.size())
                            };
                            pf_tex_hits++;
                            ok_ddc = true;
                        } else {
                            tex->GpuTextureId = Uuid7::Nil();
                        }
                    }
                }
            }
            if (profile_frame1) pf_tex_ms += (FPlatformTime::Seconds() - t_tx0) * 1000.0;
            if (ok_ddc) return tex->GpuTextureId;
            // Fallback: reload RGBA8 pixels from disk if DDC entry was evicted mid-run
            if (!tex->SourceDiskPath.empty()) {
                ParsedUAsset reload_p;
                if (LoadUAssetFile(tex->SourceDiskPath, reload_p, true, nullptr) && reload_p.has_texture &&
                    !reload_p.texture.rgba8_pixels.empty()) {
                    tex->SizeX = reload_p.texture.width;
                    tex->SizeY = reload_p.texture.height;
                    tex->RGBA8Pixels = std::move(reload_p.texture.rgba8_pixels);
                }
            }
        }
        if (!tex->RGBA8Pixels.empty()) {
            const double t_tx0 = profile_frame1 ? FPlatformTime::Seconds() : 0.0;
            tex->GpuTextureId = tex->ObjectId;
            bool uploaded = false;
            uint64_t gpu_bytes = static_cast<uint64_t>(tex->SizeX) * static_cast<uint64_t>(tex->SizeY) * 4ULL;
            int mip_count = 1;
            bool is_compressed = false;
            ECompressedTexFormat chosen_fmt = ECompressedTexFormat::BC1_DXT1;
            std::string chosen_ddc_v2_key;

            if (gpu_tex_compress && tex->SizeX >= 256 && tex->SizeY >= 256 &&
                (tex->SizeX % 4) == 0 && (tex->SizeY % 4) == 0) {
                bool has_alpha = false;
                const size_t px_count = static_cast<size_t>(tex->SizeX) * static_cast<size_t>(tex->SizeY);
                for (size_t i = 0; i < px_count; i += 4) {
                    if (tex->RGBA8Pixels[i * 4 + 3] < 252) {
                        has_alpha = true;
                        break;
                    }
                }
                const ECompressedTexFormat fmt = has_alpha ? ECompressedTexFormat::BC3_DXT5 : ECompressedTexFormat::BC1_DXT1;
                std::vector<CompressedMipLevel> mips;
                bool mips_ready = false;
                std::string ddc_key;
                if (ddc_enabled) {
                    const uint64_t salt0 = (static_cast<uint64_t>(static_cast<uint32_t>(fmt)) << 32) |
                                           static_cast<uint32_t>(tex->SizeX);
                    const uint64_t salt1 = (static_cast<uint64_t>(static_cast<uint32_t>(tex->SizeY)) << 32) |
                                           static_cast<uint32_t>(tex->RGBA8Pixels.size() & 0xFFFFFFFFu);
                    // Fast content fingerprint: full hash for <=64 KB, 16 strided 4 KB chunks (64 KB total) for multi-MB textures
                    const size_t nbytes = tex->RGBA8Pixels.size();
                    if (nbytes <= 65536u) {
                        ddc_key = DerivedDataCache::ComputeKey("tex_bc_v2", tex->RGBA8Pixels.data(), nbytes, salt0, salt1);
                    } else {
                        std::vector<uint8_t> sample_buf;
                        sample_buf.reserve(16u * 4096u + 64u);
                        const std::string tname = tex->GetName().Std();
                        sample_buf.insert(sample_buf.end(), tname.begin(), tname.end());
                        const size_t step = (nbytes - 4096u) / 15u;
                        for (size_t ci = 0; ci < 16u; ++ci) {
                            const size_t off = std::min(ci * step, nbytes - 4096u);
                            sample_buf.insert(sample_buf.end(),
                                              tex->RGBA8Pixels.data() + off,
                                              tex->RGBA8Pixels.data() + off + 4096u);
                        }
                        ddc_key = DerivedDataCache::ComputeKey("tex_bc_v2", sample_buf.data(), sample_buf.size(), salt0, salt1);
                    }
                    std::vector<uint8_t> blob;
                    if (DerivedDataCache::Get().Get(ddc_key, blob) && blob.size() >= 4u) {
                        uint32_t nmips = 0;
                        std::memcpy(&nmips, blob.data(), 4u);
                        size_t off = 4u;
                        bool ok_parse = (nmips > 0u && nmips <= 16u);
                        mips.reserve(nmips);
                        for (uint32_t mi = 0; ok_parse && mi < nmips; ++mi) {
                            if (off + 12u > blob.size()) { ok_parse = false; break; }
                            uint32_t mw = 0, mh = 0, msz = 0;
                            std::memcpy(&mw, blob.data() + off, 4u); off += 4u;
                            std::memcpy(&mh, blob.data() + off, 4u); off += 4u;
                            std::memcpy(&msz, blob.data() + off, 4u); off += 4u;
                            if (off + msz > blob.size()) { ok_parse = false; break; }
                            CompressedMipLevel ml;
                            ml.width = static_cast<int>(mw);
                            ml.height = static_cast<int>(mh);
                            ml.data.assign(blob.begin() + static_cast<std::ptrdiff_t>(off),
                                           blob.begin() + static_cast<std::ptrdiff_t>(off + msz));
                            off += msz;
                            mips.push_back(std::move(ml));
                        }
                        if (ok_parse && off == blob.size()) {
                            mips_ready = true;
                            pf_tex_hits++;
                        } else {
                            mips.clear();
                        }
                    }
                }
                if (!mips_ready) {
                    pf_tex_misses++;
                    mips_ready = BuildCompressedMipChain(fmt, tex->SizeX, tex->SizeY, tex->RGBA8Pixels.data(), mips);
                    if (mips_ready && ddc_enabled && !ddc_key.empty()) {
                        size_t total_sz = 4u;
                        for (const auto& ml : mips) total_sz += 12u + ml.data.size();
                        std::vector<uint8_t> blob(total_sz);
                        uint32_t nmips = static_cast<uint32_t>(mips.size());
                        std::memcpy(blob.data(), &nmips, 4u);
                        size_t off = 4u;
                        for (const auto& ml : mips) {
                            uint32_t mw = static_cast<uint32_t>(ml.width);
                            uint32_t mh = static_cast<uint32_t>(ml.height);
                            uint32_t msz = static_cast<uint32_t>(ml.data.size());
                            std::memcpy(blob.data() + off, &mw, 4u); off += 4u;
                            std::memcpy(blob.data() + off, &mh, 4u); off += 4u;
                            std::memcpy(blob.data() + off, &msz, 4u); off += 4u;
                            if (msz > 0u) {
                                std::memcpy(blob.data() + off, ml.data.data(), msz);
                                off += msz;
                            }
                        }
                        DerivedDataCache::Get().Put(ddc_key, blob.data(), blob.size());
                    }
                }
                if (mips_ready &&
                    device_->UploadTextureCompressedEx(tex->GpuTextureId, fmt, tex->SizeX, tex->SizeY, mips, is_srgb)) {
                    uploaded = true;
                    is_compressed = true;
                    chosen_fmt = fmt;
                    chosen_ddc_v2_key = ddc_key;
                    mip_count = static_cast<int>(mips.size());
                    gpu_bytes = 0;
                    for (const auto& ml : mips) gpu_bytes += ml.data.size();
                }
            }
            if (!uploaded) {
                uploaded = device_->UploadTextureRGBA8Ex(tex->GpuTextureId, tex->SizeX, tex->SizeY,
                                                         tex->RGBA8Pixels.data(), is_srgb);
                if (uploaded) {
                    const uint32_t res_mips = device_->GetTextureResidentMipCount(tex->GpuTextureId);
                    if (res_mips > 1u) {
                        mip_count = static_cast<int>(res_mips);
                        gpu_bytes = gpu_bytes * 4ULL / 3ULL;
                    }
                }
            }
            if (uploaded) {
                if (tex->SizeX > 0 && tex->SizeY > 0 &&
                    tex->RGBA8Pixels.size() >= static_cast<size_t>(tex->SizeX) * static_cast<size_t>(tex->SizeY) * 4u) {
                    const int sx = std::max(1, tex->SizeX / 16);
                    const int sy = std::max(1, tex->SizeY / 16);
                    double sr = 0.0, sg = 0.0, sb = 0.0, sw = 0.0;
                    double ur = 0.0, ug = 0.0, ub = 0.0, uw = 0.0;
                    for (int y = 0; y < tex->SizeY; y += sy) {
                        for (int x = 0; x < tex->SizeX; x += sx) {
                            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(tex->SizeX) + static_cast<size_t>(x)) * 4u;
                            const float r = std::pow(tex->RGBA8Pixels[idx + 0] * (1.0f / 255.0f), 2.2f);
                            const float g = std::pow(tex->RGBA8Pixels[idx + 1] * (1.0f / 255.0f), 2.2f);
                            const float b = std::pow(tex->RGBA8Pixels[idx + 2] * (1.0f / 255.0f), 2.2f);
                            const uint8_t a = tex->RGBA8Pixels[idx + 3];
                            ur += r; ug += g; ub += b; uw += 1.0;
                            if (a >= 64u) { sr += r; sg += g; sb += b; sw += 1.0; }
                        }
                    }
                    if (sw > 0.0) {
                        cs.tex_mean_albedo[tex->GpuTextureId] = {
                            static_cast<float>(sr / sw), static_cast<float>(sg / sw), static_cast<float>(sb / sw)};
                    } else if (uw > 0.0) {
                        cs.tex_mean_albedo[tex->GpuTextureId] = {
                            static_cast<float>(ur / uw), static_cast<float>(ug / uw), static_cast<float>(ub / uw)};
                    }
                }
                cs.streaming_pool.RegisterTexture(tex->GpuTextureId, gpu_bytes,
                                                  tex->SizeX, tex->SizeY, mip_count,
                                                  cs.frame_counter, is_compressed);
                if (tex->DdcTexKey.empty() && chosen_ddc_v2_key.empty() && tex->SourceDiskPath.empty()) {
                    cs.streaming_pool.MarkTexturePromotable(tex->GpuTextureId, false);
                }
                cs.tex_stream_assets[tex->GpuTextureId] = {
                    tex->ObjectId, tex->DdcTexKey, chosen_ddc_v2_key, tex->SourceDiskPath,
                    chosen_fmt, is_srgb, is_compressed, tex->SizeX, tex->SizeY, mip_count
                };
                tex->RGBA8Pixels.clear();
                tex->RGBA8Pixels.shrink_to_fit();
            } else {
                tex->GpuTextureId = Uuid7::Nil();
            }
            if (profile_frame1) pf_tex_ms += (FPlatformTime::Seconds() - t_tx0) * 1000.0;
        }
        return tex->GpuTextureId;
    };
    auto uploadTexIfNeeded = [&](UTexture2D* tex) -> Uuid7 {
        return uploadTexWithFormat(tex, false);
    };

    auto getMatNameFlags = [&](const UMaterialInterface* mat) -> uint8_t {
        if (cs.mat_name_flags.size() > 16384u) cs.mat_name_flags.clear();
        // Fingerprint the ENTIRE ParentMaterial chain (catches parent/grandparent reparenting, rename, or shading-model mutation)
        uint64_t sig = 14695981039346656037ULL;
        uint32_t depth = 0u;
        for (const UMaterialInterface* cur = mat; cur && depth < 16u; cur = cur->ParentMaterial, ++depth) {
            const uint64_t sm = static_cast<uint64_t>(
                cur->ExpressionGraph ? static_cast<int>(cur->ExpressionGraph->shading_model) + 2 : 0);
            const uint64_t name_idx = static_cast<uint64_t>(static_cast<uint32_t>(cur->GetFName().GetComparisonIndex()));
            sig ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cur));
            sig *= 1099511628211ULL;
            sig ^= cur->ObjectId.Hash();
            sig *= 1099511628211ULL;
            sig ^= (name_idx | (sm << 32));
            sig *= 1099511628211ULL;
        }
        auto it = cs.mat_name_flags.find(mat);
        if (it != cs.mat_name_flags.end() && it->second.chain_sig == sig && it->second.chain_depth == depth) {
            return it->second.flags;
        }
        uint8_t flags = 0u;
        if (IsWaterMaterial(mat)) flags |= kMatFlagWater;
        if (IsFoliageMaterial(mat)) flags |= kMatFlagFoliage;
        std::string mat_name_low = mat->GetName().Std();
        for (char& ch : mat_name_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const bool is_emissive_name = (mat_name_low.find("emissive") != std::string::npos) &&
                                      (mat_name_low.find("wire") == std::string::npos) &&
                                      (mat_name_low.find("cable") == std::string::npos) &&
                                      (mat_name_low.find("cord") == std::string::npos);
        if (is_emissive_name) flags |= kMatFlagEmissiveName;
        cs.mat_name_flags[mat] = CachedMatNameFlags{sig, depth, flags};
        return flags;
    };

    auto applyResolvedMaterial = [&](const ResolvedMaterialBind& mb, RenderDrawItem& item) {
        const bool prev_custom = item.custom_shader_id.IsValid();
        std::memcpy(item.uniforms.base_color, mb.base_color, sizeof(mb.base_color));
        std::memcpy(item.uniforms.material_params, mb.material_params, sizeof(mb.material_params));
        std::memcpy(item.uniforms.material_flags, mb.material_flags, sizeof(mb.material_flags));
        std::memcpy(item.uniforms.extra_params, mb.extra_params, sizeof(mb.extra_params));
        item.texture_id = mb.texture_id;
        item.normal_texture_id = mb.normal_texture_id;
        item.roughness_texture_id = mb.roughness_texture_id;
        item.custom_shader_id = mb.custom_shader_id;
        item.translucent = mb.translucent;
        item.masked = mb.masked;
        item.opacity_mask_clip = mb.opacity_mask_clip;
        item.has_custom_mat_params = mb.has_custom_mat_params;
        if (mb.custom_shader_id.IsValid()) {
            if (!mb.translucent) any_custom_shader_draw = true;
            for (uint32_t s = 0; s < RenderDrawItem::kMaxCustomMaterialTextures; ++s) {
                item.custom_texture_ids[s] = mb.custom_texture_ids[s];
            }
            if (mb.has_custom_mat_params) {
                item.custom_mat_params = mb.custom_mat_params;
            }
        } else if (prev_custom) {
            for (uint32_t s = 0; s < RenderDrawItem::kMaxCustomMaterialTextures; ++s) {
                item.custom_texture_ids[s] = Uuid7::Nil();
            }
        }
    };

    auto bindMaterial = [&](UMaterialInterface* mat, RenderDrawItem& item) {
        if (!mat) {
            const bool prev_custom = item.custom_shader_id.IsValid();
            item.uniforms.base_color[0] = 1.f;
            item.uniforms.base_color[1] = 1.f;
            item.uniforms.base_color[2] = 1.f;
            item.uniforms.base_color[3] = 1.f;
            item.uniforms.material_params[0] = 0.65f;
            item.uniforms.material_params[1] = 0.0f;
            item.uniforms.material_params[2] = 0.0f;
            item.uniforms.material_params[3] = 0.0f;
            item.uniforms.material_flags[0] = 0.0f;
            item.uniforms.material_flags[1] = 0.0f;
            item.uniforms.material_flags[2] = 0.0f;
            item.uniforms.material_flags[3] = 1.0f; // default: use vertex color when no material bound
            item.uniforms.extra_params[0] = 0.0f;
            item.uniforms.extra_params[1] = 0.0f;
            item.uniforms.extra_params[2] = 0.0f;
            item.uniforms.extra_params[3] = 0.0f;
            item.texture_id = Uuid7::Nil();
            item.normal_texture_id = Uuid7::Nil();
            item.roughness_texture_id = Uuid7::Nil();
            item.custom_shader_id = Uuid7::Nil();
            item.has_custom_mat_params = false;
            if (prev_custom) {
                for (uint32_t s = 0; s < RenderDrawItem::kMaxCustomMaterialTextures; ++s) {
                    item.custom_texture_ids[s] = Uuid7::Nil();
                }
            }
            item.translucent = false;
            item.masked = false;
            item.opacity_mask_clip = 0.3333f;
            return;
        }

        ResolvedMaterialBind& mb = cs.frame_mat_cache.GetOrCreate(mat);
        if (mb.has_full) {
            applyResolvedMaterial(mb, item);
            return;
        }

        mb.base_color[0] = 1.f; mb.base_color[1] = 1.f; mb.base_color[2] = 1.f; mb.base_color[3] = 1.f;
        mb.material_params[0] = 0.65f; mb.material_params[1] = 0.0f; mb.material_params[2] = 0.0f; mb.material_params[3] = 0.0f;
        mb.material_flags[0] = 0.0f; mb.material_flags[1] = 0.0f; mb.material_flags[2] = 0.0f; mb.material_flags[3] = 1.0f;
        mb.extra_params[0] = 0.0f; mb.extra_params[1] = 0.0f; mb.extra_params[2] = 0.0f; mb.extra_params[3] = 0.0f;
        mb.texture_id = Uuid7::Nil();
        mb.normal_texture_id = Uuid7::Nil();
        mb.roughness_texture_id = Uuid7::Nil();
        mb.custom_shader_id = Uuid7::Nil();
        mb.has_custom_mat_params = false;
        for (uint32_t s = 0; s < RenderDrawItem::kMaxCustomMaterialTextures; ++s) {
            mb.custom_texture_ids[s] = Uuid7::Nil();
        }
        mb.translucent = false;
        mb.masked = false;
        mb.opacity_mask_clip = 0.3333f;

        FLinearColor tint = mat->GetEffectiveBaseColorTint();
        float warm_bal = std::clamp(mat->GetEffectiveScalar(kWarmBalance, 1.0f), 0.2f, 3.0f);
        mb.base_color[0] = std::clamp(tint.R * warm_bal, 0.f, 3.5f);
        mb.base_color[1] = std::clamp(tint.G * warm_bal, 0.f, 3.5f);
        mb.base_color[2] = std::clamp(tint.B * warm_bal, 0.f, 3.5f);

        FLinearColor em(0.f, 0.f, 0.f, 0.f);
        for (int ei = 0; ei < 3; ++ei) {
            FLinearColor cand = mat->GetEffectiveVector(kEmissiveNames[ei], FLinearColor(0.f, 0.f, 0.f, 0.f));
            if ((cand.R + cand.G + cand.B) > 0.02f) {
                em = cand;
                break;
            }
        }
        const uint8_t name_flags = getMatNameFlags(mat);
        const bool is_emissive_name = (name_flags & kMatFlagEmissiveName) != 0u;
        UTexture2D* bc_tex = mat->GetEffectiveBaseColorTexture();
        const bool has_bc_tex = (bc_tex != nullptr);
        if ((em.R + em.G + em.B) > 0.02f) {
            const float em_str = std::clamp(mat->GetEffectiveScalar(kEmissiveStrength, 1.0f), 0.25f, 12.0f);
            const float max_c = std::max({em.R, em.G, em.B, 1e-4f});
            const uint32_t r8 = static_cast<uint32_t>(std::clamp(em.R / max_c, 0.f, 1.f) * 255.0f + 0.5f);
            const uint32_t g8 = static_cast<uint32_t>(std::clamp(em.G / max_c, 0.f, 1.f) * 255.0f + 0.5f);
            const uint32_t b8 = static_cast<uint32_t>(std::clamp(em.B / max_c, 0.f, 1.f) * 255.0f + 0.5f);
            const uint32_t packed = 0x3F000000u | (r8 << 16) | (g8 << 8) | b8;
            std::memcpy(&mb.extra_params[3], &packed, 4);
            const float em_scale = has_bc_tex ? 1.15f : ((max_c >= 0.85f) ? 1.55f : 0.55f);
            mb.extra_params[2] = std::min(max_c * em_str * em_scale, 4.5f);
        } else if (is_emissive_name && !has_bc_tex) {
            if (mb.base_color[0] >= 0.95f &&
                mb.base_color[1] >= 0.95f &&
                mb.base_color[2] >= 0.95f) {
                mb.base_color[0] = 1.0f;
                mb.base_color[1] = 0.72f;
                mb.base_color[2] = 0.34f;
                mb.extra_params[2] = 1.45f;
            } else {
                mb.extra_params[2] = 1.4f;
            }
        }

        const bool is_water = (name_flags & kMatFlagWater) != 0u;
        const EBlendMode eff_blend = mat->GetEffectiveBlendMode();
        mb.translucent = (eff_blend == BLEND_Translucent);
        mb.masked = (eff_blend == BLEND_Masked);
        mb.opacity_mask_clip = mat->GetEffectiveOpacityMaskClipValue();
        if (mb.masked) {
            mb.extra_params[0] = std::max(mb.opacity_mask_clip, 0.01f);
            mb.base_color[3] = std::clamp(tint.A, 0.f, 1.f);
        }
        if (mb.translucent) {
            float min_op = is_water ? 0.04f : 0.02f;
            mb.base_color[3] = std::clamp(mat->GetEffectiveScalarAny(kOpacityNames, 2, 0.10f), min_op, 0.90f);
        }
        mb.material_params[0] = mat->GetEffectiveScalarAny(kRoughnessNames, 5, 0.65f);
        mb.material_params[1] = mat->GetEffectiveScalarAny(kMetalnessNames, 4, 0.0f);
        mb.material_params[2] = mat->GetEffectiveScalar(kWet, 0.0f);

        Uuid7 albedo_id = uploadTexWithFormat(bc_tex, true);
        if (albedo_id.IsValid()) {
            mb.texture_id = albedo_id;
            mb.material_params[3] = 1.f;
        }
        Uuid7 normal_id = uploadTexIfNeeded(mat->GetEffectiveNormalTexture());
        if (normal_id.IsValid()) {
            mb.normal_texture_id = normal_id;
            mb.material_flags[0] = 1.f;
        }
        Uuid7 rough_id = uploadTexIfNeeded(mat->GetEffectiveRoughnessTexture());
        if (rough_id.IsValid()) {
            mb.roughness_texture_id = rough_id;
            int mra_mode = mat->GetEffectivePackedMRA();
            mb.material_flags[1] = (mra_mode >= 4) ? 5.f : ((mra_mode == 3) ? 4.f : ((mra_mode == 2) ? 3.f : (mra_mode == 1 ? 2.f : 1.f)));
        }
        if (is_water) {
            mb.material_flags[2] = 1.f;
        } else if ((name_flags & kMatFlagFoliage) != 0u) {
            mb.material_flags[2] = 3.f;
        }
        // material_flags[3]: 0=ignore vertex color, 1=multiply vcol*tex, 2=detail-contrast modulator
        if (!mat->GetEffectiveUseVertexColor()) {
            mb.material_flags[3] = 0.0f;
        } else if (mat->GetEffectiveIsDetailModulator()) {
            mb.material_flags[3] = 2.0f;
        } else {
            mb.material_flags[3] = 1.0f;
        }
        if (!mat->GetEffectiveCustomShaderId().IsValid() && !cs.failed_custom_shaders.count(mat->ObjectId)) {
            UMaterialInterface* root_m = mat;
            while (root_m && !root_m->ExpressionGraph) root_m = root_m->ParentMaterial;
            if (root_m && root_m->ExpressionGraph &&
                !cs.failed_custom_shaders.count(root_m->ObjectId) &&
                (!root_m->ExpressionGraph->BaseColor.IsNil() || !root_m->ExpressionGraph->WorldPositionOffset.IsNil()) &&
                !mat->GetEffectiveUseVertexColor() &&
                !mat->GetEffectiveIsDetailModulator()) {
                if (ShouldCompileCustomMaterialGraph(*root_m->ExpressionGraph)) {
                    const bool same_blend = (eff_blend == root_m->GetEffectiveBlendMode());
                    const bool has_sw_perm = mat->HasStaticSwitchOverrides();
                    UMaterialInterface* compile_target = (same_blend && !has_sw_perm) ? root_m : mat;
                    bool is_in_flight = false;
                    {
                        std::lock_guard<std::mutex> lk(cs.async_shader_mu);
                        is_in_flight = cs.in_flight_custom_shaders.count(compile_target->ObjectId) > 0u ||
                                       cs.in_flight_custom_shaders.count(mat->ObjectId) > 0u ||
                                       cs.in_flight_custom_shaders.count(root_m->ObjectId) > 0u;
                    }
                    if (!is_in_flight) {
                        const double t_m0 = profile_frame1 ? FPlatformTime::Seconds() : 0.0;
                        if (!CompileMaterialGraph(compile_target)) {
                            cs.failed_custom_shaders.insert(mat->ObjectId);
                            cs.failed_custom_shaders.insert(root_m->ObjectId);
                        } else {
                            pf_mat_compiled++;
                        }
                        if (profile_frame1) pf_mat_ms += (FPlatformTime::Seconds() - t_m0) * 1000.0;
                    }
                }
            }
        }
        mb.custom_shader_id = mat->GetEffectiveCustomShaderId();
        if (mb.custom_shader_id.IsValid()) {
            const auto& pslots = mat->GetEffectiveCustomParamSlots();
            mb.custom_mat_params = {};
            mb.custom_mat_params.slots[31][0] = 1.0f;
            for (const auto& ps : pslots) {
                if (ps.Slot >= 31u) continue;
                const FName pfn(ps.Name.c_str());
                if (ps.bIsVector) {
                    FLinearColor def_c(ps.Defaults[0], ps.Defaults[1], ps.Defaults[2], ps.Defaults[3]);
                    FLinearColor v = mat->GetEffectiveVector(pfn, def_c);
                    mb.custom_mat_params.slots[ps.Slot][0] = v.R;
                    mb.custom_mat_params.slots[ps.Slot][1] = v.G;
                    mb.custom_mat_params.slots[ps.Slot][2] = v.B;
                    mb.custom_mat_params.slots[ps.Slot][3] = v.A;
                } else {
                    float s = mat->GetEffectiveScalar(pfn, ps.Defaults[0]);
                    mb.custom_mat_params.slots[ps.Slot][0] = s;
                }
            }
            mb.has_custom_mat_params = true;
            const auto& slots = mat->GetEffectiveCustomTextureSlots();
            const uint32_t ns = std::min<uint32_t>(static_cast<uint32_t>(slots.size()),
                                                   RenderDrawItem::kMaxCustomMaterialTextures);
            for (uint32_t s = 0; s < ns; ++s) {
                UTexture2D* slot_tex = nullptr;
                if (!slots[s].first.empty()) {
                    slot_tex = mat->GetEffectiveTextureParameter(FName(slots[s].first.c_str()));
                }
                if (!slot_tex && !slots[s].second.empty()) {
                    auto cit = cs.default_slot_tex_cache.find(slots[s].second);
                    if (cit != cs.default_slot_tex_cache.end()) {
                        slot_tex = cit->second;
                    } else {
                        slot_tex = LoadObject<UTexture2D>(nullptr, slots[s].second.c_str());
                        cs.default_slot_tex_cache[slots[s].second] = slot_tex;
                    }
                }
                if (!slot_tex && s == 0) {
                    slot_tex = bc_tex;
                }
                if (slot_tex) {
                    mb.custom_texture_ids[s] = uploadTexIfNeeded(slot_tex);
                }
            }
        }
        mb.has_full = true;
        applyResolvedMaterial(mb, item);
    };

    auto bindShadowOnlyMaterial = [&](UMaterialInterface* mat, RenderDrawItem& item, bool include_emissive) {
        item.shadow_only = true;
        item.translucent = false;
        item.uniforms.base_color[0] = 1.f;
        item.uniforms.base_color[1] = 1.f;
        item.uniforms.base_color[2] = 1.f;
        item.uniforms.base_color[3] = 1.f;
        item.uniforms.material_params[0] = 0.65f;
        if (!mat) return;

        ResolvedMaterialBind& mb = cs.frame_mat_cache.GetOrCreate(mat);
        if (!mb.has_shadow_no_em) {
            if (mb.has_full) {
                std::memcpy(mb.sh_base_color, mb.base_color, sizeof(mb.sh_base_color));
                mb.sh_roughness = mb.material_params[0];
                mb.sh_texture_id = mb.texture_id;
                mb.sh_translucent = mb.translucent;
                mb.sh_masked = mb.masked;
                mb.sh_opacity_mask_clip = mb.opacity_mask_clip;
                mb.sh_extra_params[0] = mb.extra_params[0];
            } else {
                FLinearColor tint = mat->GetEffectiveBaseColorTint();
                float warm_bal = std::clamp(mat->GetEffectiveScalar(kWarmBalance, 1.0f), 0.2f, 3.0f);
                mb.sh_base_color[0] = std::clamp(tint.R * warm_bal, 0.f, 3.5f);
                mb.sh_base_color[1] = std::clamp(tint.G * warm_bal, 0.f, 3.5f);
                mb.sh_base_color[2] = std::clamp(tint.B * warm_bal, 0.f, 3.5f);
                mb.sh_base_color[3] = 1.f;
                mb.sh_roughness = mat->GetEffectiveScalarAny(kRoughnessNames, 5, 0.65f);
                mb.sh_texture_id = uploadTexWithFormat(mat->GetEffectiveBaseColorTexture(), true);
                const EBlendMode bm = mat->GetEffectiveBlendMode();
                mb.sh_translucent = (bm == BLEND_Translucent);
                mb.sh_masked = (bm == BLEND_Masked);
                mb.sh_opacity_mask_clip = mat->GetEffectiveOpacityMaskClipValue();
                mb.sh_extra_params[0] = mb.sh_masked ? std::max(mb.sh_opacity_mask_clip, 0.01f) : 0.0f;
                if (mb.sh_masked) mb.sh_base_color[3] = std::clamp(tint.A, 0.f, 1.f);
            }
            mb.sh_extra_params[1] = 0.0f;
            mb.sh_extra_params[2] = 0.0f;
            mb.sh_extra_params[3] = 0.0f;
            mb.has_shadow_no_em = true;
        }
        if (include_emissive && !mb.has_shadow_with_em) {
            mb.sh_extra_params[2] = 0.0f;
            mb.sh_extra_params[3] = 0.0f;
            FLinearColor em(0.f, 0.f, 0.f, 0.f);
            for (int ei = 0; ei < 3; ++ei) {
                FLinearColor cand = mat->GetEffectiveVector(kEmissiveNames[ei], FLinearColor(0.f, 0.f, 0.f, 0.f));
                if ((cand.R + cand.G + cand.B) > 0.02f) { em = cand; break; }
            }
            if ((em.R + em.G + em.B) > 0.02f) {
                const float em_str = std::clamp(mat->GetEffectiveScalar(kEmissiveStrength, 1.0f), 0.25f, 12.0f);
                const float max_c = std::max({em.R, em.G, em.B, 1e-4f});
                const uint32_t r8 = static_cast<uint32_t>(std::clamp(em.R / max_c, 0.f, 1.f) * 255.0f + 0.5f);
                const uint32_t g8 = static_cast<uint32_t>(std::clamp(em.G / max_c, 0.f, 1.f) * 255.0f + 0.5f);
                const uint32_t b8 = static_cast<uint32_t>(std::clamp(em.B / max_c, 0.f, 1.f) * 255.0f + 0.5f);
                const uint32_t packed = 0x3F000000u | (r8 << 16) | (g8 << 8) | b8;
                std::memcpy(&mb.sh_extra_params[3], &packed, 4);
                const float em_scale = (max_c >= 0.85f) ? 1.55f : 0.55f;
                mb.sh_extra_params[2] = std::min(max_c * em_str * em_scale, 4.5f);
            }
            mb.has_shadow_with_em = true;
        }
        std::memcpy(item.uniforms.base_color, mb.sh_base_color, sizeof(mb.sh_base_color));
        item.uniforms.material_params[0] = mb.sh_roughness;
        if (mb.sh_texture_id.IsValid()) {
            item.texture_id = mb.sh_texture_id;
            item.uniforms.material_params[3] = 1.f;
        }
        if (include_emissive) {
            item.uniforms.extra_params[2] = mb.sh_extra_params[2];
            item.uniforms.extra_params[3] = mb.sh_extra_params[3];
        }
        if (mb.sh_masked) {
            item.masked = true;
            item.opacity_mask_clip = mb.sh_opacity_mask_clip;
            item.uniforms.extra_params[0] = mb.sh_extra_params[0];
        }
    };

    auto computeDistAndShadowBounds = [&](const FBoxSphereBounds& b, bool bCastShadow, RenderDrawItem& item) {
        double surf_dist = std::max(0.0, (b.Origin - cam_pos).Size() - b.SphereRadius);
        item.camera_dist_sq = static_cast<float>(surf_dist * surf_dist);
        item.bound_origin[0] = static_cast<float>(b.Origin.X);
        item.bound_origin[1] = static_cast<float>(b.Origin.Y);
        item.bound_origin[2] = static_cast<float>(b.Origin.Z);
        item.bound_radius = static_cast<float>(b.SphereRadius);
        double srad = static_cast<double>(kCascadeHalfExtents[2]) + b.SphereRadius;
        item.in_shadow_range = ((b.Origin - far_shadow_center).SizeSquared() <= srad * srad);
        item.cast_shadow = bCastShadow && !item.translucent;
    };

    const float min_screen_px = std::max(0.0f, cv.min_screen_px.GetFloat(6.0f));
    const double fov_y_rad_cull = 2.0 * std::atan(std::tan(fov * 0.5 * (PI / 180.0)) / std::max(0.1, static_cast<double>(aspect)));
    const double proj_scale_y_cull = (0.5 * static_cast<double>(height_)) / std::max(1e-4, std::tan(fov_y_rad_cull * 0.5));
    auto isTooSmallOnScreen = [&](const FBoxSphereBounds& b) -> bool {
        if (min_screen_px <= 0.0f || b.SphereRadius <= 0.0) return false;
        const double dist = (b.Origin - cam_pos).Size();
        if (dist <= b.SphereRadius * 2.0) return false;
        return ((b.SphereRadius / dist) * proj_scale_y_cull) < static_cast<double>(min_screen_px);
    };

    auto computeDistAndShadow = [&](const UPrimitiveComponent* pc, RenderDrawItem& item) {
        FBoxSphereBounds b = pc->bBoundsValid ? pc->Bounds : FBoxSphereBounds(pc->GetComponentLocation(), FVector(500.0), 500.0);
        computeDistAndShadowBounds(b, pc->bCastShadow, item);
    };

    const bool rt_wants_offscreen_sim = ((aaa_flags & 64u) != 0u) && device_->SupportsRayTracingApi();
    auto isOffscreenSimCasterNeeded = [&](const FBoxSphereBounds& b, bool bCastShadow) -> bool {
        if (b.SphereRadius <= 0.0) return false;
        const double cam_d2 = (b.Origin - cam_pos).SizeSquared();
        if (frame.shadow_params[0] > 0.5f && bCastShadow) {
            const double srad = static_cast<double>(kCascadeHalfExtents[2]) + b.SphereRadius;
            if (cam_d2 <= 3500.0 * 3500.0 ||
                (b.SphereRadius >= 40.0 && cam_d2 <= 10000.0 * 10000.0) ||
                ((b.Origin - far_shadow_center).SizeSquared() <= srad * srad)) {
                return true;
            }
            for (uint32_t psi = 0; psi < active_pt_shadow_count; ++psi) {
                const double prad = static_cast<double>(active_pt_shadow_spheres[psi].radius) + b.SphereRadius;
                if ((b.Origin - active_pt_shadow_spheres[psi].pos).SizeSquared() <= prad * prad) {
                    return true;
                }
            }
        }
        if (rt_wants_offscreen_sim && cam_d2 <= 6000.0 * 6000.0) {
            return true;
        }
        return false;
    };

    // Parallel prewarm all unique master custom materials on Frame 1 across all CPU cores (DDC-cached .metallib!)
    if (profile_frame1) {
        const double t_pw0 = FPlatformTime::Seconds();
        pf_mat_compiled += PrewarmWorldMaterials(world, true);
        pf_mat_ms += (FPlatformTime::Seconds() - t_pw0) * 1000.0;
    }

    // Persistent per-world pick ID table (zero per-frame hash-map malloc/free, stable pick IDs across frames for VSM caching)
    if (cs.pick_world_id != world->ObjectId || cs.pick_id_to_actor_vec.size() > 65536u) {
        cs.pick_world_id = world->ObjectId;
        cs.pick_id_to_actor_vec.clear();
        cs.pick_id_to_actor_vec.push_back(Uuid7::Nil()); // 1-indexed
        cs.actor_to_pick_id.Clear();
    }
    if (cs.prev_comp_models.Size() > 8192u) cs.prev_comp_models.Clear();

    bool any_rvt_proc_prim = false;
    uint64_t rvt_proc_hash = 14695981039346656037ULL;

    for (UPrimitiveComponent* pc : world->PrimitiveComponents) {
        if (!pc) continue;
        if (pc->PrimitiveKind == EPrimitiveKind::ProceduralMesh && IsRvtProcPrimClass(pc->GetClass())) {
            any_rvt_proc_prim = true;
            rvt_proc_hash ^= pc->ObjectId.Hash();
            rvt_proc_hash *= 1099511628211ULL;
        }
        if (!IsSceneComponentEffectivelyVisible(pc)) continue;

        const auto* groom_nb = (pc->PrimitiveKind == EPrimitiveKind::Groom) ? static_cast<const UVioGroomComponent*>(pc) : nullptr;
        if (!pc->bBoundsValid || (groom_nb && groom_nb->AreBoundsStaleForRadiusSpace())) {
            // Issue #141: Avoid triggering GPU->CPU readback via UpdateBounds() before conservative frustum/shadow culling.
            const auto* cloth_nb = (pc->PrimitiveKind == EPrimitiveKind::ProceduralMesh) ? Cast<UVioClothComponent>(pc) : nullptr;
            if (!(cloth_nb && cloth_nb->bGpuStatePendingSync) && !(groom_nb && groom_nb->bGpuStatePendingSync)) {
                pc->UpdateBounds();
            }
        }
        const size_t draw_start_idx = draws.size();

        switch (pc->PrimitiveKind) {
            case EPrimitiveKind::ProceduralMesh: {
                if (auto* lc = Cast<ULandscapeComponent>(pc)) {
                    lc->RebuildLodForCamera(cam_pos);
                }
                bool cloth_offscreen_caster = false;
                if (auto* cloth = Cast<UVioClothComponent>(pc)) {
                    // Issue #136 & #141: Evaluate conservative motion bounds WITHOUT GPU->CPU readback before syncing.
                    const FBoxSphereBounds test_bounds = cloth->bGpuStatePendingSync
                        ? cloth->GetConservativeBoundsNoGpuSync()
                        : (pc->bBoundsValid ? pc->Bounds : cloth->GetConservativeBoundsNoGpuSync());
                    const bool in_view_cons = !(test_bounds.SphereRadius > 0.0 && !IsBoundsInFrustum(frustum, test_bounds));
                    const bool need_offscreen = !in_view_cons && isOffscreenSimCasterNeeded(test_bounds, pc->bCastShadow);
                    if (!in_view_cons && !need_offscreen) {
                        draws_culled++;
                        break;
                    }
                    if (cloth->bGpuStatePendingSync || cloth->SimStepRevision != cloth->LastMeshSyncRevision) {
                        cloth->SyncMeshSectionFromSim();
                        cloth->UpdateBounds();
                    }
                    const bool in_view_exact = !(pc->bBoundsValid && pc->Bounds.SphereRadius > 0.0 && !IsBoundsInFrustum(frustum, pc->Bounds));
                    cloth_offscreen_caster = !in_view_exact && isOffscreenSimCasterNeeded(pc->Bounds, pc->bCastShadow);
                    if (!in_view_exact && !cloth_offscreen_caster) {
                        draws_culled++;
                        break;
                    }
                } else if (pc->bBoundsValid && pc->Bounds.SphereRadius > 0.0 && !IsBoundsInFrustum(frustum, pc->Bounds)) {
                    draws_culled++;
                    break;
                }
                auto* pmc = static_cast<UProceduralMeshComponent*>(pc);
                const FTransform compXf = pmc->GetComponentTransform();
                GpuMat4 model = MakeModelMatrix(compXf);
                bool bvh_resolved = false;
                if (pmc->CollisionBodyId.IsValid()) {
                    const auto* cb = world->Collision.FindBody(pmc->CollisionBodyId);
                    bvh_resolved = (cb && cb->mesh != nullptr);
                }
                for (int32 s = 0; s < pmc->GetNumSections(); ++s) {
                    auto* sec = pmc->GetProcMeshSection(s);
                    const uint32_t sec_icount = !sec ? 0u : (sec->ProcIndexBuffer.Num() > 0
                        ? static_cast<uint32_t>(sec->ProcIndexBuffer.Num()) : sec->CachedIndexCount);
                    if (!sec || !sec->bSectionVisible || sec_icount < 3u) continue;
                    const uint32_t sec_vcount = sec->ProcVertexBuffer.Num() > 0
                        ? static_cast<uint32_t>(sec->ProcVertexBuffer.Num()) : sec->CachedVertexCount;
                    if (sec_vcount == 0) continue;

                    // Per-section frustum + sub-pixel screen-size culling (skips off-screen & tiny distant chunks BEFORE GPU upload!)
                    FBoxSphereBounds sec_bounds = sec->SectionLocalBox.IsValid
                        ? TransformLocalBoxToBounds(sec->SectionLocalBox, compXf)
                        : (pc->bBoundsValid ? pc->Bounds : FBoxSphereBounds(pc->GetComponentLocation(), FVector(500.0), 500.0));
                    if (!cloth_offscreen_caster && sec->SectionLocalBox.IsValid && (!IsBoundsInFrustum(frustum, sec_bounds) || isTooSmallOnScreen(sec_bounds))) {
                        draws_culled++;
                        continue;
                    }

                    Uuid7 key = pmc->ObjectId;
                    key.raw.bytes[14] ^= static_cast<uint8_t>(s & 0xFF);
                    key.raw.bytes[15] ^= static_cast<uint8_t>((s >> 8) & 0xFF);
                    uint64_t rev = pmc->GeometryRevision + 1u;
                    bool uploaded = device_->HasStaticMesh(key, rev);

                    if (!uploaded && sec->ProcVertexBuffer.IsEmpty() && !sec->CompressedGpuBlob.empty() &&
                        sec->CompressedVertexCount > 0u && sec->CompressedIndexCount >= 3u) {
                        const size_t vbytes = static_cast<size_t>(sec->CompressedVertexCount) * sizeof(GpuVertex);
                        const size_t ibytes = static_cast<size_t>(sec->CompressedIndexCount) * sizeof(uint32_t);
                        std::vector<uint8_t> raw(vbytes + ibytes);
                        uLongf dst_len = static_cast<uLongf>(raw.size());
                        if (uncompress(raw.data(), &dst_len, sec->CompressedGpuBlob.data(),
                                       static_cast<uLong>(sec->CompressedGpuBlob.size())) == Z_OK &&
                            dst_len == raw.size()) {
                            uploaded = device_->UploadStaticMesh(
                                key,
                                reinterpret_cast<const GpuVertex*>(raw.data()),
                                sec->CompressedVertexCount,
                                reinterpret_cast<const uint32_t*>(raw.data() + vbytes),
                                sec->CompressedIndexCount,
                                rev);
                            if (uploaded) {
                                sec->CompressedGpuBlob.clear();
                                sec->CompressedGpuBlob.shrink_to_fit();
                            }
                        }
                    }

                    if (!uploaded) {
                        if (sec->ProcVertexBuffer.IsEmpty() || sec->ProcIndexBuffer.Num() < 3) continue;
                        const double t_p0 = profile_frame1 ? FPlatformTime::Seconds() : 0.0;
                        const int32 nv = sec->ProcVertexBuffer.Num();
                        cs.tmp_verts.resize(static_cast<size_t>(nv));
                        auto packRange = [&](size_t i0, size_t i1) {
                            for (size_t i = i0; i < i1; ++i) {
                                const auto& v = sec->ProcVertexBuffer[static_cast<int32>(i)];
                                auto& g = cs.tmp_verts[i];
                                g.pos[0] = static_cast<float>(v.Position.X);
                                g.pos[1] = static_cast<float>(v.Position.Y);
                                g.pos[2] = static_cast<float>(v.Position.Z);
                                g.u = static_cast<float>(v.UV0.X);
                                g.normal[0] = PackSNorm16(static_cast<float>(v.Normal.X));
                                g.normal[1] = PackSNorm16(static_cast<float>(v.Normal.Y));
                                g.normal[2] = PackSNorm16(static_cast<float>(v.Normal.Z));
                                const double tlen2 = v.Tangent.TangentX.SizeSquared();
                                g.normal[3] = (tlen2 > 1e-6)
                                    ? PackTangentAngleSNorm16(static_cast<float>(v.Normal.X),
                                                              static_cast<float>(v.Normal.Y),
                                                              static_cast<float>(v.Normal.Z),
                                                              static_cast<float>(v.Tangent.TangentX.X),
                                                              static_cast<float>(v.Tangent.TangentX.Y),
                                                              static_cast<float>(v.Tangent.TangentX.Z),
                                                              v.Tangent.bFlipTangentY ? -1.f : 1.f)
                                    : 0;
                                g.v = static_cast<float>(v.UV0.Y);
                                g.color[0] = v.Color.R;
                                g.color[1] = v.Color.G;
                                g.color[2] = v.Color.B;
                                g.color[3] = v.Color.A;
                            }
                        };
                        if (nv >= 8192) {
                            JobSystem::Get().ParallelFor(static_cast<size_t>(nv), 4096u, packRange);
                        } else {
                            packRange(0u, static_cast<size_t>(nv));
                        }
                        uploaded = device_->UploadStaticMesh(key, cs.tmp_verts.data(), static_cast<uint32_t>(nv),
                                                             sec->ProcIndexBuffer.GetData(),
                                                             static_cast<uint32_t>(sec->ProcIndexBuffer.Num()), rev);
                        if (profile_frame1) pf_proc_ms += (FPlatformTime::Seconds() - t_p0) * 1000.0;
                    }
                    // Async DDC-cached Meshlet LOD DAG for dense single-section procedural/dynamic meshes (>= 4096 tris)
                    // Off the render thread: first visibility displays full indexed triangles immediately; worker builds & caches ("proc_meshlet_v2").
                    bool use_proc_meshlet = false;
                    if (vio_meshlet_autobuild && supports_mesh_shaders) {
                        if (sec_icount / 3u >= vio_meshlet_autothresh) {
                            auto pub_it = cs.meshlet_publish_state.find(key);
                            if (pub_it != cs.meshlet_publish_state.end() &&
                                pub_it->second.revision == rev &&
                                !pub_it->second.failed &&
                                device_->HasMeshletMesh(key)) {
                                use_proc_meshlet = true;
                            } else {
                                if (pub_it != cs.meshlet_publish_state.end() &&
                                    (pub_it->second.revision != rev || !device_->HasMeshletMesh(key))) {
                                    cs.meshlet_publish_state.erase(pub_it);
                                }
                                if (!sec->ProcVertexBuffer.IsEmpty() && !sec->ProcIndexBuffer.IsEmpty()) {
                                    const int32 nvp = sec->ProcVertexBuffer.Num();
                                    AsyncMeshletJobInput job;
                                    job.asset_id = key;
                                    job.owner_component_id = pmc->ObjectId;
                                    job.proc_section_index = s;
                                    job.world_id = world->ObjectId;
                                    job.revision = rev;
                                    job.is_procedural = true;
                                    job.is_multi_material = false;
                                    job.ddc_enabled = ddc_enabled;
                                    job.positions.resize(static_cast<size_t>(nvp));
                                    job.normals.resize(static_cast<size_t>(nvp));
                                    job.uvs.resize(static_cast<size_t>(nvp));
                                    job.colors.resize(static_cast<size_t>(nvp));
                                    job.indices.resize(static_cast<size_t>(sec->ProcIndexBuffer.Num()));
                                    for (int32 vi = 0; vi < nvp; ++vi) {
                                        const auto& pv = sec->ProcVertexBuffer[vi];
                                        job.positions[static_cast<size_t>(vi)] = FVector3f(static_cast<float>(pv.Position.X), static_cast<float>(pv.Position.Y), static_cast<float>(pv.Position.Z));
                                        job.normals[static_cast<size_t>(vi)]   = FVector3f(static_cast<float>(pv.Normal.X), static_cast<float>(pv.Normal.Y), static_cast<float>(pv.Normal.Z));
                                        job.uvs[static_cast<size_t>(vi)]       = FVector2f(static_cast<float>(pv.UV0.X), static_cast<float>(pv.UV0.Y));
                                        job.colors[static_cast<size_t>(vi)]    = pv.Color;
                                    }
                                    for (int32 ii = 0; ii < sec->ProcIndexBuffer.Num(); ++ii) {
                                        job.indices[static_cast<size_t>(ii)] = static_cast<uint32_t>(sec->ProcIndexBuffer[ii]);
                                    }
                                    EnqueueAsyncMeshletJob(cs.async_meshlets, std::move(job));
                                }
                            }
                        }
                    }

                    // Release 104B/vertex CPU ProcVertexBuffer once uploaded (for pending lazy collision, keep 12B/vert CollisionPositions!)
                    if (uploaded && sec->bAllowCpuVertexRelease) {
                        if (!sec->ProcVertexBuffer.IsEmpty()) {
                            sec->CachedVertexCount = static_cast<uint32>(sec->ProcVertexBuffer.Num());
                            if (sec->bEnableCollision && !bvh_resolved && sec->CollisionPositions.IsEmpty()) {
                                const int32 nv_c = sec->ProcVertexBuffer.Num();
                                sec->CollisionPositions.Reserve(nv_c);
                                for (int32 ci = 0; ci < nv_c; ++ci) {
                                    const auto& p = sec->ProcVertexBuffer[ci].Position;
                                    sec->CollisionPositions.Add(FVector3f(static_cast<float>(p.X), static_cast<float>(p.Y), static_cast<float>(p.Z)));
                                }
                            }
                            sec->ProcVertexBuffer.Empty();
                            sec->ProcVertexBuffer.Shrink();
                        }
                        if ((!sec->bEnableCollision || bvh_resolved) && !sec->ProcIndexBuffer.IsEmpty()) {
                            sec->CachedIndexCount = static_cast<uint32>(sec->ProcIndexBuffer.Num());
                            sec->ProcIndexBuffer.Empty();
                            sec->ProcIndexBuffer.Shrink();
                        }
                    }

                    RenderDrawItem item{};
                    item.mesh_id = key;
                    item.vertex_count = sec_vcount;
                    item.first_index = 0;
                    item.index_count = sec_icount;
                    item.uniforms.model = model;
                    item.geometry_revision = rev;
                    item.use_meshlet_shader = use_proc_meshlet;
                    item.shadow_only = cloth_offscreen_caster;
                    bindMaterial(pmc->GetMaterial(s), item);
                    computeDistAndShadowBounds(sec_bounds, pc->bCastShadow, item);
                    total_tris += item.index_count / 3;
                    draws.push_back(item);
                }
                break;
            }

            case EPrimitiveKind::StaticMesh: {
                const bool in_view = !(pc->bBoundsValid && pc->Bounds.SphereRadius > 0.0 &&
                                       (!IsBoundsInFrustum(frustum, pc->Bounds) || isTooSmallOnScreen(pc->Bounds)));
                if (!in_view) {
                    draws_culled++;
                    const double srad = static_cast<double>(kCascadeHalfExtents[2]) + pc->Bounds.SphereRadius;
                    bool in_pt_shadow = false;
                    if (pc->bCastShadow && pc->bBoundsValid && pc->Bounds.SphereRadius >= 15.0) {
                        for (uint32_t psi = 0; psi < active_pt_shadow_count; ++psi) {
                            const double prad = static_cast<double>(active_pt_shadow_spheres[psi].radius) + pc->Bounds.SphereRadius;
                            if ((pc->Bounds.Origin - active_pt_shadow_spheres[psi].pos).SizeSquared() <= prad * prad) {
                                in_pt_shadow = true;
                                break;
                            }
                        }
                    }
                    const double cam_d2 = (pc->Bounds.Origin - cam_pos).SizeSquared();
                    const bool cast_offscreen_shadow = (frame.shadow_params[0] > 0.5f) &&
                                                       pc->bCastShadow &&
                                                       pc->bBoundsValid &&
                                                       ((pc->Bounds.SphereRadius >= 15.0 && cam_d2 <= 3500.0 * 3500.0) ||
                                                        (pc->Bounds.SphereRadius >= 40.0 && cam_d2 <= 10000.0 * 10000.0) ||
                                                        (pc->Bounds.SphereRadius >= 120.0 &&
                                                         ((pc->Bounds.Origin - far_shadow_center).SizeSquared() <= srad * srad)) ||
                                                        in_pt_shadow);
                    if (!cast_offscreen_shadow) {
                        break;
                    }
                }
                auto* smc = static_cast<UStaticMeshComponent*>(pc);
                UStaticMesh* sm = smc->GetStaticMesh();
                if (!sm || !sm->GetRenderData() || sm->GetRenderData()->LODResources.IsEmpty()) break;

                // 1. Prebuilt / content-cooked VioMeshlet Clustered LOD DAG Rendering Path (0 ms build stall on Frame 1!)
                const bool has_override_col_auto = !smc->LODData.IsEmpty() && smc->LODData[0].OverrideVertexColors != nullptr;
                auto& lod0_auto = sm->GetRenderData()->LODResources[0];
                const uint64_t sm_rev = std::max<uint64_t>(1u, sm->GeometryRevision);
                FrameStaticMeshEntry* sm_cache = has_override_col_auto ? nullptr : &cs.frame_sm_cache.GetOrCreate(sm);
                auto ensureParentStaticMeshUploaded = [&]() {
                    if (sm_cache && sm_cache->static_state == 1u) return;
                    if (device_->HasStaticMesh(sm->ObjectId, sm_rev)) {
                        if (sm_cache) sm_cache->static_state = 1u;
                        return;
                    }
                    if (lod0_auto.HasCompleteRenderCpuBuffers()) {
                        const int32 nv0 = lod0_auto.Positions.Num();
                        cs.tmp_verts.resize(static_cast<size_t>(nv0));
                        const auto& cbuf = lod0_auto.VertexBuffers.ColorVertexBuffer;
                        for (int32 i = 0; i < nv0; ++i) {
                            auto& g = cs.tmp_verts[static_cast<size_t>(i)];
                            g.pos[0] = lod0_auto.Positions[i].X; g.pos[1] = lod0_auto.Positions[i].Y; g.pos[2] = lod0_auto.Positions[i].Z;
                            g.u = i < lod0_auto.UVs.Num() ? lod0_auto.UVs[i].X : 0.f;
                            g.v = i < lod0_auto.UVs.Num() ? lod0_auto.UVs[i].Y : 0.f;
                            FVector3f n = i < lod0_auto.Normals.Num() ? lod0_auto.Normals[i] : FVector3f(0.f, 0.f, 1.f);
                            g.normal[0] = PackSNorm16(n.X); g.normal[1] = PackSNorm16(n.Y); g.normal[2] = PackSNorm16(n.Z);
                            g.normal[3] = lod0_auto.Tangents.IsValidIndex(i)
                                ? PackTangentAngleSNorm16(n.X, n.Y, n.Z,
                                                          lod0_auto.Tangents[i].X, lod0_auto.Tangents[i].Y, lod0_auto.Tangents[i].Z, 1.f)
                                : 0;
                            FColor c = (static_cast<int32>(cbuf.GetNumVertices()) > i) ? cbuf.VertexColor(static_cast<uint32>(i)) : FColor::White;
                            g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                        }
                        if (device_->UploadStaticMesh(sm->ObjectId, cs.tmp_verts.data(), static_cast<uint32_t>(nv0),
                                                      lod0_auto.Indices.GetData(), static_cast<uint32_t>(lod0_auto.Indices.Num()), sm_rev)) {
                            if (sm_cache) sm_cache->static_state = 1u;
                            if (nv0 >= 256 && (!sm->DdcMeshKey.empty() || !sm->SourceDiskPath.empty())) {
                                lod0_auto.ReleaseRenderCpuBuffers(!sm->bAnyCollidingInstance || sm->CollisionBVH != nullptr);
                            }
                        }
                    } else if (!sm->DdcMeshKey.empty() || !sm->SourceDiskPath.empty()) {
                        ParsedUAsset streamed;
                        if (LoadMeshFromDdcOrDisk(sm->DdcMeshKey, sm->SourceDiskPath, streamed) &&
                            !streamed.mesh.positions.empty() && streamed.mesh.indices.size() >= 3u) {
                            const size_t nv0 = streamed.mesh.positions.size();
                            cs.tmp_verts.resize(nv0);
                            for (size_t i = 0; i < nv0; ++i) {
                                auto& g = cs.tmp_verts[i];
                                g.pos[0] = streamed.mesh.positions[i].X; g.pos[1] = streamed.mesh.positions[i].Y; g.pos[2] = streamed.mesh.positions[i].Z;
                                g.u = i < streamed.mesh.uvs.size() ? streamed.mesh.uvs[i].X : 0.f;
                                g.v = i < streamed.mesh.uvs.size() ? streamed.mesh.uvs[i].Y : 0.f;
                                FVector3f n = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i] : FVector3f(0.f, 0.f, 1.f);
                                g.normal[0] = PackSNorm16(n.X); g.normal[1] = PackSNorm16(n.Y); g.normal[2] = PackSNorm16(n.Z);
                                g.normal[3] = i < streamed.mesh.tangents.size()
                                    ? PackTangentAngleSNorm16(n.X, n.Y, n.Z,
                                                              streamed.mesh.tangents[i].X, streamed.mesh.tangents[i].Y, streamed.mesh.tangents[i].Z, 1.f)
                                    : 0;
                                FColor c = i < streamed.mesh.colors.size() ? streamed.mesh.colors[i] : FColor::White;
                                g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                            }
                            if (device_->UploadStaticMesh(sm->ObjectId, cs.tmp_verts.data(), static_cast<uint32_t>(nv0),
                                                          streamed.mesh.indices.data(), static_cast<uint32_t>(streamed.mesh.indices.size()), sm_rev)) {
                                if (sm_cache) sm_cache->static_state = 1u;
                            }
                        }
                    }
                };

                if (in_view && !has_override_col_auto && sm->MeshletData && !sm->MeshletData->meshlets.empty() && vio_meshlet_enabled) {
                    if (supports_mesh_shaders) {
                        ensureParentStaticMeshUploaded();
                        if (lod0_auto.Sections.Num() > 1) {
                            auto mmit = cs.multi_mat_meshlet_keys.find(sm->ObjectId);
                            if (mmit == cs.multi_mat_meshlet_keys.end() || mmit->second.empty()) {
                                std::vector<FVioMultiMaterialSlotMesh> slots;
                                PartitionMeshletMeshByMaterial(*sm->MeshletData, slots);
                                std::vector<MultiMatMeshletSlotEntry> entries;
                                entries.reserve(slots.size());
                                for (const auto& s : slots) {
                                    const uint32_t sec_idx = s.material_slot;
                                    if (sec_idx >= static_cast<uint32_t>(lod0_auto.Sections.Num())) continue;
                                    const auto& sec = lod0_auto.Sections[static_cast<int32>(sec_idx)];
                                    Uuid7 skey = Uuid7::New();
                                    if (device_->UploadMeshletMesh(skey, s.mesh)) {
                                        entries.push_back(MultiMatMeshletSlotEntry{
                                            sec_idx, sec.MaterialIndex, skey, sec.FirstIndex, sec.IndexCount});
                                    }
                                }
                                if (!entries.empty()) {
                                    cs.multi_mat_meshlet_keys[sm->ObjectId] = std::move(entries);
                                    cs.meshlet_publish_state[sm->ObjectId] = PublishedMeshletState{sm_rev, sm->MeshletDdcKey, false};
                                }
                                mmit = cs.multi_mat_meshlet_keys.find(sm->ObjectId);
                            }
                            if (mmit != cs.multi_mat_meshlet_keys.end() && !mmit->second.empty()) {
                                const GpuMat4 model = MakeModelMatrix(smc->GetComponentTransform());
                                for (const auto& entry : mmit->second) {
                                    RenderDrawItem& item = draws.emplace_back();
                                    item.mesh_id = sm->ObjectId;
                                    item.meshlet_id = entry.meshlet_id;
                                    item.vertex_count = static_cast<uint32_t>(lod0_auto.GetNumVertices());
                                    item.first_index = entry.first_index;
                                    item.index_count = entry.index_count;
                                    item.uniforms.model = model;
                                    item.geometry_revision = sm_rev;
                                    item.use_meshlet_shader = true;
                                    bindMaterial(smc->GetMaterial(static_cast<int32>(entry.material_slot)), item);
                                    computeDistAndShadow(pc, item);
                                    total_tris += item.index_count / 3u;
                                }
                                break;
                            }
                        } else {
                            if (!device_->HasMeshletMesh(sm->ObjectId)) {
                                if (device_->UploadMeshletMesh(sm->ObjectId, *sm->MeshletData)) {
                                    cs.meshlet_publish_state[sm->ObjectId] = PublishedMeshletState{sm_rev, sm->MeshletDdcKey, false};
                                }
                            } else {
                                cs.meshlet_publish_state[sm->ObjectId] = PublishedMeshletState{sm_rev, sm->MeshletDdcKey, false};
                            }
                            RenderDrawItem& item = draws.emplace_back();
                            item.mesh_id = sm->ObjectId;
                            item.vertex_count = static_cast<uint32_t>(sm->MeshletData->lod_positions.size());
                            item.first_index = 0;
                            item.index_count = static_cast<uint32_t>(lod0_auto.GetNumTriangles() * 3);
                            item.uniforms.model = MakeModelMatrix(smc->GetComponentTransform());
                            item.geometry_revision = sm_rev;
                            item.use_meshlet_shader = true;
                            bindMaterial(smc->GetMaterial(0), item);
                            computeDistAndShadow(pc, item);
                            total_tris += item.index_count / 3u;
                            break;
                        }
                    } else {
                        float fplanes[6][4];
                        for (int p = 0; p < 6; ++p) {
                            fplanes[p][0] = frustum[p].nx;
                            fplanes[p][1] = frustum[p].ny;
                            fplanes[p][2] = frustum[p].nz;
                            fplanes[p][3] = frustum[p].d;
                        }
                        std::vector<uint32_t> vis_meshlets;
                        float fov_y_rad = 2.0f * std::atan(std::tan(fov * 0.5f * static_cast<float>(PI / 180.0)) / std::max(0.1f, aspect));
                        CullMeshlets(*sm->MeshletData, smc->GetComponentTransform(), fplanes, cam_pos,
                                     1.5f, fov_y_rad, static_cast<float>(height_), vis_meshlets, nullptr);
                        if (vis_meshlets.empty()) {
                            draws_culled++;
                            break;
                        }
                        const auto& mm = *sm->MeshletData;
                        cs.tmp_indices.clear();
                        for (uint32_t mid : vis_meshlets) {
                            const auto& m = mm.meshlets[mid];
                            for (uint32_t t = 0; t < m.triangle_count; ++t) {
                                uint32_t toff = m.triangle_offset + t * 3u;
                                uint32_t i0 = mm.meshlet_vertices[m.vertex_offset + mm.meshlet_triangles[toff + 0u]];
                                uint32_t i1 = mm.meshlet_vertices[m.vertex_offset + mm.meshlet_triangles[toff + 1u]];
                                uint32_t i2 = mm.meshlet_vertices[m.vertex_offset + mm.meshlet_triangles[toff + 2u]];
                                cs.tmp_indices.push_back(i0);
                                cs.tmp_indices.push_back(i1);
                                cs.tmp_indices.push_back(i2);
                            }
                        }
                        if (cs.tmp_indices.size() >= 3u && !mm.lod_positions.empty()) {
                            const size_t nv = mm.lod_positions.size();
                            cs.tmp_verts.resize(nv);
                            for (size_t vi = 0; vi < nv; ++vi) {
                                auto& g = cs.tmp_verts[vi];
                                g.pos[0] = mm.lod_positions[vi].X;
                                g.pos[1] = mm.lod_positions[vi].Y;
                                g.pos[2] = mm.lod_positions[vi].Z;
                                g.u = (vi < mm.lod_uvs.size()) ? mm.lod_uvs[vi].X : 0.f;
                                g.v = (vi < mm.lod_uvs.size()) ? mm.lod_uvs[vi].Y : 0.f;
                                g.normal[0] = PackSNorm16((vi < mm.lod_normals.size()) ? mm.lod_normals[vi].X : 0.f);
                                g.normal[1] = PackSNorm16((vi < mm.lod_normals.size()) ? mm.lod_normals[vi].Y : 0.f);
                                g.normal[2] = PackSNorm16((vi < mm.lod_normals.size()) ? mm.lod_normals[vi].Z : 1.f);
                                g.normal[3] = 0;
                                FColor c = (vi < mm.lod_colors.size()) ? mm.lod_colors[vi] : FColor::White;
                                g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                            }
                            uint64_t mrev = cs.frame_counter;
                            device_->UploadStaticMesh(smc->ObjectId, cs.tmp_verts.data(), static_cast<uint32_t>(nv),
                                                      cs.tmp_indices.data(), static_cast<uint32_t>(cs.tmp_indices.size()), mrev);
                            RenderDrawItem item{};
                            item.mesh_id = smc->ObjectId;
                            item.vertex_count = static_cast<uint32_t>(nv);
                            item.first_index = 0;
                            item.index_count = static_cast<uint32_t>(cs.tmp_indices.size());
                            item.uniforms.model = MakeModelMatrix(smc->GetComponentTransform());
                            item.geometry_revision = mrev;
                            bindMaterial(smc->GetMaterial(0), item);
                            computeDistAndShadow(pc, item);
                            total_tris += item.index_count / 3u;
                            draws.push_back(item);
                            break;
                        }
                    }
                }

                // 2. Async Auto-Meshlet Path for dense static meshes (single & multi-material):
                //    NEVER builds or writes DDC synchronously on the render path!
                //    First visibility shows the full indexed triangle stream; worker builds & caches in background;
                //    GPU publication is budgeted (1/frame) with liveness & revision validation.
                if (in_view && !has_override_col_auto && vio_meshlet_autobuild && supports_mesh_shaders) {
                    const uint32_t auto_tris = static_cast<uint32_t>(lod0_auto.GetNumTriangles());
                    if (auto_tris >= vio_meshlet_autothresh) {
                        const bool is_multi = (lod0_auto.Sections.Num() > 1);
                        if (sm_cache->meshlet_state == 0u) {
                            auto pub_it = cs.meshlet_publish_state.find(sm->ObjectId);
                            bool published_and_resident = false;
                            const std::vector<MultiMatMeshletSlotEntry>* m_entries = nullptr;
                            if (pub_it != cs.meshlet_publish_state.end() &&
                                pub_it->second.revision == sm_rev &&
                                !pub_it->second.failed) {
                                if (is_multi) {
                                    auto mmit = cs.multi_mat_meshlet_keys.find(sm->ObjectId);
                                    if (mmit != cs.multi_mat_meshlet_keys.end() && !mmit->second.empty()) {
                                        published_and_resident = true;
                                        for (const auto& entry : mmit->second) {
                                            if (!device_->HasMeshletMesh(entry.meshlet_id)) {
                                                published_and_resident = false;
                                                break;
                                            }
                                        }
                                        if (published_and_resident) m_entries = &mmit->second;
                                    }
                                } else {
                                    published_and_resident = device_->HasMeshletMesh(sm->ObjectId);
                                }
                            }
                            if (published_and_resident) {
                                ensureParentStaticMeshUploaded();
                                sm_cache->meshlet_state = is_multi ? 2u : 1u;
                                sm_cache->multi_entries = m_entries;
                            } else {
                                sm_cache->meshlet_state = 3u;
                                // Not yet published (or revision changed / GPU buffer evicted): enqueue immutable snapshot!
                                const bool already_failed_this_rev = (pub_it != cs.meshlet_publish_state.end() &&
                                                                      pub_it->second.revision == sm_rev &&
                                                                      pub_it->second.failed);
                                if (!already_failed_this_rev) {
                                    if (pub_it != cs.meshlet_publish_state.end()) {
                                        // Stale revision or evicted from GPU cache: reset stale entries before re-enqueueing
                                        ReleaseMultiMatSlotMeshlets(cs, device_.get(), sm->ObjectId);
                                        cs.meshlet_publish_state.erase(pub_it);
                                    }
                                    const bool has_complete_cpu_auto = lod0_auto.HasCompleteRenderCpuBuffers();
                                    const bool can_reload_auto = !sm->DdcMeshKey.empty() || !sm->SourceDiskPath.empty();
                                    if (has_complete_cpu_auto || can_reload_auto) {
                                        // Fast deduplication check before copying immutable vertex buffers
                                        bool should_snapshot = false;
                                        {
                                            std::lock_guard<std::mutex> lk(cs.async_meshlets.mu);
                                            auto ait = cs.async_meshlets.active_jobs.find(sm->ObjectId);
                                            should_snapshot = (ait == cs.async_meshlets.active_jobs.end() ||
                                                               ait->second.revision != sm_rev ||
                                                               ait->second.world_epoch != cs.async_meshlets.world_epoch);
                                        }
                                        if (should_snapshot) {
                                            AsyncMeshletJobInput job;
                                            job.asset_id = sm->ObjectId;
                                            job.world_id = world->ObjectId;
                                            job.revision = sm_rev;
                                            job.is_procedural = false;
                                            job.is_multi_material = is_multi;
                                            job.ddc_enabled = ddc_enabled;
                                            if (is_multi) {
                                                for (int32 si = 0; si < lod0_auto.Sections.Num(); ++si) {
                                                    const auto& s = lod0_auto.Sections[si];
                                                    if (s.IndexCount >= 3u) {
                                                        job.sections.push_back({static_cast<uint32_t>(si), s.FirstIndex, s.IndexCount});
                                                        job.section_mat_slots.push_back(s.MaterialIndex);
                                                    }
                                                }
                                            }
                                            if (has_complete_cpu_auto) {
                                                const int32 nv0 = lod0_auto.Positions.Num();
                                                job.positions.assign(lod0_auto.Positions.GetData(), lod0_auto.Positions.GetData() + nv0);
                                                if (!lod0_auto.Normals.IsEmpty()) {
                                                    job.normals.assign(lod0_auto.Normals.GetData(), lod0_auto.Normals.GetData() + lod0_auto.Normals.Num());
                                                }
                                                if (!lod0_auto.UVs.IsEmpty()) {
                                                    job.uvs.assign(lod0_auto.UVs.GetData(), lod0_auto.UVs.GetData() + lod0_auto.UVs.Num());
                                                }
                                                const auto& cbuf = lod0_auto.VertexBuffers.ColorVertexBuffer;
                                                if (static_cast<int32>(cbuf.GetNumVertices()) >= nv0) {
                                                    job.colors.resize(static_cast<size_t>(nv0));
                                                    for (int32 ci = 0; ci < nv0; ++ci) {
                                                        job.colors[static_cast<size_t>(ci)] = cbuf.VertexColor(static_cast<uint32>(ci));
                                                    }
                                                }
                                                job.indices.assign(lod0_auto.Indices.GetData(), lod0_auto.Indices.GetData() + lod0_auto.Indices.Num());
                                            } else {
                                                job.ddc_mesh_key = sm->DdcMeshKey;
                                                job.source_disk_path = sm->SourceDiskPath;
                                            }
                                            EnqueueAsyncMeshletJob(cs.async_meshlets, std::move(job));
                                        }
                                    }
                                }
                            }
                        }

                        if (sm_cache->meshlet_state == 2u && sm_cache->multi_entries) {
                            const GpuMat4 model = MakeModelMatrix(smc->GetComponentTransform());
                            const uint32_t nv_ml = static_cast<uint32_t>(lod0_auto.GetNumVertices());
                            for (const auto& entry : *sm_cache->multi_entries) {
                                RenderDrawItem& item = draws.emplace_back();
                                item.mesh_id = sm->ObjectId;
                                item.meshlet_id = entry.meshlet_id;
                                item.vertex_count = nv_ml;
                                item.first_index = entry.first_index;
                                item.index_count = entry.index_count;
                                item.uniforms.model = model;
                                item.geometry_revision = sm_rev;
                                item.use_meshlet_shader = true;
                                bindMaterial(smc->GetMaterial(static_cast<int32>(entry.material_slot)), item);
                                computeDistAndShadow(pc, item);
                                total_tris += item.index_count / 3u;
                            }
                            break;
                        } else if (sm_cache->meshlet_state == 1u) {
                            RenderDrawItem& item = draws.emplace_back();
                            item.mesh_id = sm->ObjectId;
                            item.vertex_count = static_cast<uint32_t>(lod0_auto.GetNumVertices());
                            item.first_index = 0;
                            item.index_count = static_cast<uint32_t>(lod0_auto.GetNumTriangles() * 3);
                            item.uniforms.model = MakeModelMatrix(smc->GetComponentTransform());
                            item.geometry_revision = sm_rev;
                            item.use_meshlet_shader = true;
                            bindMaterial(smc->GetMaterial(0), item);
                            computeDistAndShadow(pc, item);
                            total_tris += item.index_count / 3u;
                            break;
                        }
                        // Fall through to regular indexed path so first visibility displays the complete triangle stream immediately!
                    }
                }

                auto& lod = sm->GetRenderData()->LODResources[0];
                const uint32_t lod_vcount = static_cast<uint32_t>(lod.GetNumVertices());
                const uint32_t lod_icount = static_cast<uint32_t>(lod.GetNumTriangles() * 3);
                if (lod_vcount == 0 || lod_icount < 3) break;

                const bool has_override_col = has_override_col_auto;
                const Uuid7 key = has_override_col ? smc->ObjectId : sm->ObjectId;
                uint64_t rev = sm_rev;
                bool static_ready = (sm_cache && sm_cache->static_state == 1u);
                if (!static_ready) {
                    if (sm_cache && sm_cache->static_state == 2u) break;
                    if (has_override_col) {
                        uint64_t& stored_rev = cs.static_revisions[key];
                        if (stored_rev == 0) stored_rev = 1;
                        if (smc->bRenderStateDirty) stored_rev++;
                        rev = stored_rev;
                    }
                    if (!device_->HasStaticMesh(key, rev)) {
                        const double t_sm0 = profile_frame1 ? FPlatformTime::Seconds() : 0.0;
                        if (!lod.HasCompleteRenderCpuBuffers()) {
                            if (!sm->DdcMeshKey.empty() || !sm->SourceDiskPath.empty()) {
                                ParsedUAsset streamed;
                                if (LoadMeshFromDdcOrDisk(sm->DdcMeshKey, sm->SourceDiskPath, streamed) &&
                                    !streamed.mesh.positions.empty() && streamed.mesh.indices.size() >= 3u) {
                                    const size_t nv_s = streamed.mesh.positions.size();
                                    cs.tmp_verts.resize(nv_s);
                                    const auto* colBuf = has_override_col ? smc->LODData[0].OverrideVertexColors : nullptr;
                                    for (size_t i = 0; i < nv_s; ++i) {
                                        auto& g = cs.tmp_verts[i];
                                        g.pos[0] = streamed.mesh.positions[i].X; g.pos[1] = streamed.mesh.positions[i].Y; g.pos[2] = streamed.mesh.positions[i].Z;
                                        g.u = i < streamed.mesh.uvs.size() ? streamed.mesh.uvs[i].X : 0.f;
                                        g.v = i < streamed.mesh.uvs.size() ? streamed.mesh.uvs[i].Y : 0.f;
                                        const float nx_v = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i].X : 0.f;
                                        const float ny_v = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i].Y : 0.f;
                                        const float nz_v = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i].Z : 1.f;
                                        g.normal[0] = PackSNorm16(nx_v); g.normal[1] = PackSNorm16(ny_v); g.normal[2] = PackSNorm16(nz_v);
                                        g.normal[3] = i < streamed.mesh.tangents.size()
                                            ? PackTangentAngleSNorm16(nx_v, ny_v, nz_v,
                                                                      streamed.mesh.tangents[i].X, streamed.mesh.tangents[i].Y, streamed.mesh.tangents[i].Z, 1.f)
                                            : 0;
                                        FColor c = (colBuf && static_cast<size_t>(colBuf->GetNumVertices()) > i)
                                            ? colBuf->VertexColor(static_cast<uint32>(i))
                                            : (i < streamed.mesh.colors.size() ? streamed.mesh.colors[i] : FColor::White);
                                        g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                                    }
                                    device_->UploadStaticMesh(key, cs.tmp_verts.data(), static_cast<uint32_t>(nv_s),
                                                              streamed.mesh.indices.data(), static_cast<uint32_t>(streamed.mesh.indices.size()), rev);
                                }
                            }
                            if (!device_->HasStaticMesh(key, rev)) {
                                if (sm_cache) sm_cache->static_state = 2u;
                                break;
                            }
                        } else {
                            const int32 nv = lod.Positions.Num();
                            cs.tmp_verts.resize(static_cast<size_t>(nv));
                            const auto* colBuf = has_override_col ? smc->LODData[0].OverrideVertexColors
                                                                  : &lod.VertexBuffers.ColorVertexBuffer;
                            auto packStaticRange = [&](size_t i0, size_t i1) {
                                for (size_t ui = i0; ui < i1; ++ui) {
                                    const int32 i = static_cast<int32>(ui);
                                    auto& g = cs.tmp_verts[ui];
                                    g.pos[0] = lod.Positions[i].X; g.pos[1] = lod.Positions[i].Y; g.pos[2] = lod.Positions[i].Z;
                                    g.u = lod.UVs.IsValidIndex(i) ? lod.UVs[i].X : 0.f;
                                    const float nx_v = lod.Normals.IsValidIndex(i) ? lod.Normals[i].X : 0.f;
                                    const float ny_v = lod.Normals.IsValidIndex(i) ? lod.Normals[i].Y : 0.f;
                                    const float nz_v = lod.Normals.IsValidIndex(i) ? lod.Normals[i].Z : 1.f;
                                    g.normal[0] = PackSNorm16(nx_v);
                                    g.normal[1] = PackSNorm16(ny_v);
                                    g.normal[2] = PackSNorm16(nz_v);
                                    g.normal[3] = lod.Tangents.IsValidIndex(i)
                                        ? PackTangentAngleSNorm16(nx_v, ny_v, nz_v,
                                                                  lod.Tangents[i].X, lod.Tangents[i].Y, lod.Tangents[i].Z, 1.f)
                                        : 0;
                                    g.v = lod.UVs.IsValidIndex(i) ? lod.UVs[i].Y : 0.f;
                                    FColor c = (colBuf && static_cast<int32>(colBuf->GetNumVertices()) > i)
                                        ? colBuf->VertexColor(static_cast<uint32>(i)) : FColor::White;
                                    g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                                }
                            };
                            if (nv >= 8192) {
                                JobSystem::Get().ParallelFor(static_cast<size_t>(nv), 4096u, packStaticRange);
                            } else {
                                packStaticRange(0u, static_cast<size_t>(nv));
                            }
                            const bool uploaded = device_->UploadStaticMesh(
                                key, cs.tmp_verts.data(), static_cast<uint32_t>(nv),
                                lod.Indices.GetData(), static_cast<uint32_t>(lod.Indices.Num()), rev);
                            if (!uploaded) {
                                if (sm_cache) sm_cache->static_state = 2u;
                                break;
                            }
                            if (!has_override_col && nv >= 256 &&
                                (!sm->DdcMeshKey.empty() || !sm->SourceDiskPath.empty())) {
                                lod.ReleaseRenderCpuBuffers(!sm->bAnyCollidingInstance || sm->CollisionBVH != nullptr);
                            }
                        }
                        if (profile_frame1) pf_static_ms += (FPlatformTime::Seconds() - t_sm0) * 1000.0;
                    }
                    if (sm_cache) sm_cache->static_state = 1u;
                }
                smc->bRenderStateDirty = false;

                const GpuMat4 model = MakeModelMatrix(smc->GetComponentTransform());
                if (!in_view) {
                    bool needs_per_section_shadow = false;
                    if (!lod.Sections.IsEmpty()) {
                        for (const auto& sec : lod.Sections) {
                            if (sec.IndexCount < 3) continue;
                            UMaterialInterface* smat = smc->GetMaterial(static_cast<int32>(sec.MaterialIndex));
                            if (smat) {
                                const EBlendMode bm = smat->GetEffectiveBlendMode();
                                if (bm == BLEND_Translucent || bm == BLEND_Masked) {
                                    needs_per_section_shadow = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (needs_per_section_shadow) {
                        for (const auto& sec : lod.Sections) {
                            if (sec.IndexCount < 3) continue;
                            UMaterialInterface* smat = smc->GetMaterial(static_cast<int32>(sec.MaterialIndex));
                            if (smat && smat->GetEffectiveBlendMode() == BLEND_Translucent) continue;
                            RenderDrawItem& item = draws.emplace_back();
                            item.mesh_id = key;
                            item.vertex_count = lod_vcount;
                            item.first_index = sec.FirstIndex;
                            item.index_count = sec.IndexCount;
                            item.uniforms.model = model;
                            item.geometry_revision = rev;
                            bindShadowOnlyMaterial(smat, item, false);
                            computeDistAndShadow(pc, item);
                        }
                        break;
                    }
                    UMaterialInterface* m0 = smc->GetMaterial(0);
                    if (m0 && m0->GetEffectiveBlendMode() == BLEND_Translucent) {
                        break;
                    }
                    RenderDrawItem& item = draws.emplace_back();
                    item.mesh_id = key;
                    item.vertex_count = lod_vcount;
                    item.first_index = 0;
                    item.index_count = lod_icount;
                    item.uniforms.model = model;
                    item.geometry_revision = rev;
                    bindShadowOnlyMaterial(m0, item, true);
                    computeDistAndShadow(pc, item);
                    break;
                }
                if (!lod.Sections.IsEmpty()) {
                    for (const auto& sec : lod.Sections) {
                        if (sec.IndexCount < 3) continue;
                        RenderDrawItem& item = draws.emplace_back();
                        item.mesh_id = key;
                        item.vertex_count = lod_vcount;
                        item.first_index = sec.FirstIndex;
                        item.index_count = sec.IndexCount;
                        item.uniforms.model = model;
                        item.geometry_revision = rev;
                        bindMaterial(smc->GetMaterial(static_cast<int32>(sec.MaterialIndex)), item);
                        computeDistAndShadow(pc, item);
                        total_tris += item.index_count / 3;
                    }
                } else {
                    RenderDrawItem& item = draws.emplace_back();
                    item.mesh_id = key;
                    item.vertex_count = lod_vcount;
                    item.first_index = 0;
                    item.index_count = lod_icount;
                    item.uniforms.model = model;
                    item.geometry_revision = rev;
                    bindMaterial(smc->GetMaterial(0), item);
                    computeDistAndShadow(pc, item);
                    total_tris += item.index_count / 3;
                }
                break;
            }

            case EPrimitiveKind::InstancedStaticMesh: {
                if (pc->bBoundsValid && pc->Bounds.SphereRadius > 0.0 && !IsBoundsInFrustum(frustum, pc->Bounds)) {
                    draws_culled++;
                    break;
                }
                auto* ism = static_cast<UInstancedStaticMeshComponent*>(pc);
                UStaticMesh* sm = ism->GetStaticMesh();
                if (!sm || !sm->GetRenderData() || sm->GetRenderData()->LODResources.IsEmpty()) break;
                const int32 icnt = ism->PerInstanceTransforms.Num();
                if (icnt <= 0) break;
                auto& lod = sm->GetRenderData()->LODResources[0];
                const uint32_t lod_vcount = static_cast<uint32_t>(lod.GetNumVertices());
                const uint32_t lod_icount = static_cast<uint32_t>(lod.GetNumTriangles() * 3);
                if (lod_vcount == 0 || lod_icount < 3) break;

                Uuid7 key = sm->ObjectId;
                uint64_t& rev = cs.static_revisions[key];
                if (rev == 0) rev = 1;
                if (!device_->HasStaticMesh(key, rev)) {
                    if (!lod.HasCompleteRenderCpuBuffers()) {
                        if (!sm->DdcMeshKey.empty() || !sm->SourceDiskPath.empty()) {
                            ParsedUAsset streamed;
                            if (LoadMeshFromDdcOrDisk(sm->DdcMeshKey, sm->SourceDiskPath, streamed) &&
                                !streamed.mesh.positions.empty() && streamed.mesh.indices.size() >= 3u) {
                                const size_t nv_s = streamed.mesh.positions.size();
                                cs.tmp_verts.resize(nv_s);
                                for (size_t i = 0; i < nv_s; ++i) {
                                    auto& g = cs.tmp_verts[i];
                                    g.pos[0] = streamed.mesh.positions[i].X; g.pos[1] = streamed.mesh.positions[i].Y; g.pos[2] = streamed.mesh.positions[i].Z;
                                    g.u = i < streamed.mesh.uvs.size() ? streamed.mesh.uvs[i].X : 0.f;
                                    g.v = i < streamed.mesh.uvs.size() ? streamed.mesh.uvs[i].Y : 0.f;
                                    const float nx_v = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i].X : 0.f;
                                    const float ny_v = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i].Y : 0.f;
                                    const float nz_v = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i].Z : 1.f;
                                    g.normal[0] = PackSNorm16(nx_v); g.normal[1] = PackSNorm16(ny_v); g.normal[2] = PackSNorm16(nz_v);
                                    g.normal[3] = i < streamed.mesh.tangents.size()
                                        ? PackTangentAngleSNorm16(nx_v, ny_v, nz_v,
                                                                  streamed.mesh.tangents[i].X, streamed.mesh.tangents[i].Y, streamed.mesh.tangents[i].Z, 1.f)
                                        : 0;
                                    FColor c = i < streamed.mesh.colors.size() ? streamed.mesh.colors[i] : FColor::White;
                                    g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                                }
                                device_->UploadStaticMesh(key, cs.tmp_verts.data(), static_cast<uint32_t>(nv_s),
                                                          streamed.mesh.indices.data(), static_cast<uint32_t>(streamed.mesh.indices.size()), rev);
                            }
                        }
                        if (!device_->HasStaticMesh(key, rev)) break;
                    } else {
                        const int32 nv = lod.Positions.Num();
                        cs.tmp_verts.resize(static_cast<size_t>(nv));
                        const auto* colBuf = &lod.VertexBuffers.ColorVertexBuffer;
                        for (int32 i = 0; i < nv; ++i) {
                            auto& g = cs.tmp_verts[static_cast<size_t>(i)];
                            g.pos[0] = lod.Positions[i].X; g.pos[1] = lod.Positions[i].Y; g.pos[2] = lod.Positions[i].Z;
                            g.u = lod.UVs.IsValidIndex(i) ? lod.UVs[i].X : 0.f;
                            const float nx_v = lod.Normals.IsValidIndex(i) ? lod.Normals[i].X : 0.f;
                            const float ny_v = lod.Normals.IsValidIndex(i) ? lod.Normals[i].Y : 0.f;
                            const float nz_v = lod.Normals.IsValidIndex(i) ? lod.Normals[i].Z : 1.f;
                            g.normal[0] = PackSNorm16(nx_v);
                            g.normal[1] = PackSNorm16(ny_v);
                            g.normal[2] = PackSNorm16(nz_v);
                            g.normal[3] = lod.Tangents.IsValidIndex(i)
                                ? PackTangentAngleSNorm16(nx_v, ny_v, nz_v,
                                                          lod.Tangents[i].X, lod.Tangents[i].Y, lod.Tangents[i].Z, 1.f)
                                : 0;
                            g.v = lod.UVs.IsValidIndex(i) ? lod.UVs[i].Y : 0.f;
                            FColor c = (static_cast<int32>(colBuf->GetNumVertices()) > i)
                                ? colBuf->VertexColor(static_cast<uint32>(i)) : FColor::White;
                            g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                        }
                        if (device_->UploadStaticMesh(key, cs.tmp_verts.data(), static_cast<uint32_t>(nv),
                                                      lod.Indices.GetData(), static_cast<uint32_t>(lod.Indices.Num()), rev) &&
                            (!sm->DdcMeshKey.empty() || !sm->SourceDiskPath.empty())) {
                            lod.ReleaseRenderCpuBuffers(!sm->bAnyCollidingInstance || sm->CollisionBVH != nullptr);
                        }
                    }
                }

                const FTransform compXf = ism->GetComponentTransform();
                size_t inst_off = 0;
                GpuMat4 first_model{};
                if (icnt == 1) {
                    first_model = MakeModelMatrix(ism->PerInstanceTransforms[0] * compXf);
                } else {
                    inst_off = frame_inst_pool.size();
                    frame_inst_pool.reserve(inst_off + static_cast<size_t>(icnt));
                    for (int32 i = 0; i < icnt; ++i) {
                        frame_inst_pool.push_back(MakeModelMatrix(ism->PerInstanceTransforms[i] * compXf));
                    }
                    first_model = frame_inst_pool[inst_off];
                }

                if (!lod.Sections.IsEmpty()) {
                    for (const auto& sec : lod.Sections) {
                        if (sec.IndexCount < 3) continue;
                        RenderDrawItem item{};
                        item.mesh_id = key;
                        item.vertex_count = lod_vcount;
                        item.first_index = sec.FirstIndex;
                        item.index_count = sec.IndexCount;
                        item.geometry_revision = rev;
                        item.instance_count = static_cast<uint32_t>(icnt);
                        item.uniforms.model = first_model;
                        if (icnt > 1) pending_inst_refs.push_back({draws.size(), inst_off, static_cast<uint32_t>(icnt)});
                        bindMaterial(ism->GetMaterial(static_cast<int32>(sec.MaterialIndex)), item);
                        computeDistAndShadow(pc, item);
                        total_tris += (item.index_count / 3) * static_cast<uint32_t>(icnt);
                        draws.push_back(item);
                    }
                } else {
                    RenderDrawItem item{};
                    item.mesh_id = key;
                    item.vertex_count = lod_vcount;
                    item.first_index = 0;
                    item.index_count = lod_icount;
                    item.geometry_revision = rev;
                    item.instance_count = static_cast<uint32_t>(icnt);
                    item.uniforms.model = first_model;
                    if (icnt > 1) pending_inst_refs.push_back({draws.size(), inst_off, static_cast<uint32_t>(icnt)});
                    bindMaterial(ism->GetMaterial(0), item);
                    computeDistAndShadow(pc, item);
                    total_tris += (item.index_count / 3) * static_cast<uint32_t>(icnt);
                    draws.push_back(item);
                }
                break;
            }

            case EPrimitiveKind::SkinnedMesh: {
                auto* skc = static_cast<USkinnedMeshComponent*>(pc);
                USkinnedAsset* sa = skc->GetSkinnedAsset();
                const size_t sa_nv = !sa ? 0u : (sa->BasePositions.Num() > 0 ? static_cast<size_t>(sa->BasePositions.Num()) : static_cast<size_t>(sa->CachedVertexCount));
                const size_t sa_ni = !sa ? 0u : (sa->Indices.Num() > 0 ? static_cast<size_t>(sa->Indices.Num()) : static_cast<size_t>(sa->CachedIndexCount));
                if (!sa || sa_nv == 0 || sa_ni < 3) break;

                // Deferred off-screen & sub-pixel skinning: if outside frustum or < MinScreenRadiusPx, skip streaming, skinning & draw!
                if (pc->bBoundsValid && pc->Bounds.SphereRadius > 0.0 &&
                    (!IsBoundsInFrustum(frustum, pc->Bounds) || isTooSmallOnScreen(pc->Bounds))) {
                    ooo::SetSkinnedAnimUpdateRateDivisor(skc->ObjectId, 0u);
                    draws_culled++;
                    skinned_culled++;
                    break;
                }
                {
                    const double dist_cm = std::max(1.0, (pc->Bounds.Origin - cam_pos).Size());
                    const double rad_cm = std::max(40.0, pc->Bounds.SphereRadius);
                    const double proj_px_skin = (rad_cm / dist_cm) * static_cast<double>(height_) * 0.85;
                    const uint8_t div = (proj_px_skin >= 48.0) ? 1u : ((proj_px_skin >= 18.0) ? 2u : 4u);
                    ooo::SetSkinnedAnimUpdateRateDivisor(skc->ObjectId, div);
                }

                if (skc->bRefreshTransformDirty) skc->RefreshBoneTransforms();

                const auto& ref = sa->GetRefSkeleton();
                const int32 nb = ref.GetNum();
                size_t nv = sa_nv;

                // Upload shared base GpuSkinVertex + Indices to GPU ONCE per USkinnedAsset (streaming from DDC if lazy-loaded!)
                auto& sa_ref = cs.skinned_refs[sa->ObjectId];
                if (sa_ref.vertex_count != static_cast<uint32_t>(nv) ||
                    sa_ref.index_count != static_cast<uint32_t>(sa_ni) ||
                    !device_->HasSkinnedAsset(sa->ObjectId)) {
                    const double t_sk0 = profile_frame1 ? FPlatformTime::Seconds() : 0.0;
                    sa_ref.ref_cs.resize(static_cast<size_t>(nb));
                    sa_ref.ref_inv_cs.resize(static_cast<size_t>(nb));
                    for (int32 b = 0; b < nb; ++b) {
                        int32 p = ref.GetParentIndex(b);
                        sa_ref.ref_cs[static_cast<size_t>(b)] = (p >= 0 && p < b)
                            ? (ref.GetRefBonePose()[b] * sa_ref.ref_cs[static_cast<size_t>(p)])
                            : ref.GetRefBonePose()[b];
                        sa_ref.ref_inv_cs[static_cast<size_t>(b)] = sa_ref.ref_cs[static_cast<size_t>(b)].Inverse();
                    }

                    if (sa->BasePositions.IsEmpty() || sa->Indices.Num() < 3) {
                        if (sa->DdcMeshKey.empty() && sa->SourceDiskPath.empty()) break;
                        ParsedUAsset streamed;
                        if (!LoadMeshFromDdcOrDisk(sa->DdcMeshKey, sa->SourceDiskPath, streamed) ||
                            streamed.mesh.positions.empty() || streamed.mesh.indices.size() < 3u) {
                            break;
                        }
                        nv = streamed.mesh.positions.size();
                        cs.tmp_skin_verts.resize(nv);
                        auto packStreamRange = [&](size_t i0, size_t i1) {
                            for (size_t i = i0; i < i1; ++i) {
                                auto& sv = cs.tmp_skin_verts[i];
                                sv.pos[0] = streamed.mesh.positions[i].X;
                                sv.pos[1] = streamed.mesh.positions[i].Y;
                                sv.pos[2] = streamed.mesh.positions[i].Z;
                                sv.source_vertex_id = i < streamed.mesh.source_vertex_id.size() ? streamed.mesh.source_vertex_id[i] : 0u;
                                const float nx_v = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i].X : 0.f;
                                const float ny_v = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i].Y : 0.f;
                                const float nz_v = i < streamed.mesh.normals.size() ? streamed.mesh.normals[i].Z : 1.f;
                                sv.normal[0] = PackSNorm16(nx_v);
                                sv.normal[1] = PackSNorm16(ny_v);
                                sv.normal[2] = PackSNorm16(nz_v);
                                sv.normal[3] = 0;
                                sv.u = i < streamed.mesh.uvs.size() ? streamed.mesh.uvs[i].X : 0.f;
                                sv.v = i < streamed.mesh.uvs.size() ? streamed.mesh.uvs[i].Y : 0.f;
                                const FColor c = i < streamed.mesh.colors.size() ? streamed.mesh.colors[i] : FColor::White;
                                sv.color[0] = c.R; sv.color[1] = c.G; sv.color[2] = c.B; sv.color[3] = c.A;
                                sv.pad = 0;
                                if (i < streamed.mesh.skin_weights.size()) {
                                    for (int k = 0; k < 8; ++k) {
                                        sv.bone_indices[k] = streamed.mesh.skin_weights[i].bone_indices[k];
                                        float w = std::clamp(streamed.mesh.skin_weights[i].bone_weights[k], 0.f, 1.f);
                                        sv.bone_weights[k] = static_cast<uint8_t>(std::lrint(w * 255.f));
                                    }
                                } else {
                                    for (int k = 0; k < 8; ++k) { sv.bone_indices[k] = 0; sv.bone_weights[k] = 0; }
                                    sv.bone_weights[0] = 255u;
                                }
                            }
                        };
                        if (nv >= 8192u) {
                            JobSystem::Get().ParallelFor(nv, 4096u, packStreamRange);
                        } else {
                            packStreamRange(0u, nv);
                        }
                        if (device_->UploadSkinnedAsset(sa->ObjectId, cs.tmp_skin_verts.data(), static_cast<uint32_t>(nv),
                                                        streamed.mesh.indices.data(), static_cast<uint32_t>(streamed.mesh.indices.size()))) {
                            sa_ref.vertex_count = static_cast<uint32_t>(nv);
                            sa_ref.index_count = static_cast<uint32_t>(streamed.mesh.indices.size());
                            // Hydrate morph target deltas ONLY for this now-visible skeletal asset
                            for (size_t mi = 0; mi < streamed.morph_targets.size() && static_cast<int32>(mi) < sa->MorphTargets.Num(); ++mi) {
                                auto* mt_obj = sa->MorphTargets[static_cast<int32>(mi)].Get();
                                if (!mt_obj) continue;
                                if (mt_obj->MorphLODModels.IsEmpty()) mt_obj->MorphLODModels.SetNum(1);
                                auto& mlod = mt_obj->MorphLODModels[0];
                                if (mlod.Vertices.IsEmpty() && !streamed.morph_targets[mi].deltas.empty()) {
                                    mlod.NumBaseMeshVerts = static_cast<int32>(streamed.mesh.raw_vertex_count);
                                    mlod.Vertices.Reserve(static_cast<int32>(streamed.morph_targets[mi].deltas.size()));
                                    for (const auto& d : streamed.morph_targets[mi].deltas) {
                                        mlod.Vertices.Add({d.position_delta, d.tangent_z_delta, d.source_idx});
                                    }
                                }
                            }
                        }
                    } else {
                        cs.tmp_skin_verts.resize(nv);
                        auto packSkinRange = [&](size_t i0, size_t i1) {
                            for (size_t i = i0; i < i1; ++i) {
                                auto& sv = cs.tmp_skin_verts[i];
                                sv.pos[0] = sa->BasePositions[static_cast<int32>(i)].X;
                                sv.pos[1] = sa->BasePositions[static_cast<int32>(i)].Y;
                                sv.pos[2] = sa->BasePositions[static_cast<int32>(i)].Z;
                                sv.source_vertex_id = sa->SourceVertexIds.IsValidIndex(static_cast<int32>(i))
                                    ? sa->SourceVertexIds[static_cast<int32>(i)] : 0u;
                                const float nx_v = sa->BaseNormals[static_cast<int32>(i)].X;
                                const float ny_v = sa->BaseNormals[static_cast<int32>(i)].Y;
                                const float nz_v = sa->BaseNormals[static_cast<int32>(i)].Z;
                                sv.normal[0] = PackSNorm16(nx_v);
                                sv.normal[1] = PackSNorm16(ny_v);
                                sv.normal[2] = PackSNorm16(nz_v);
                                sv.normal[3] = sa->BaseTangents.IsValidIndex(static_cast<int32>(i))
                                    ? PackTangentAngleSNorm16(nx_v, ny_v, nz_v,
                                                              sa->BaseTangents[static_cast<int32>(i)].X,
                                                              sa->BaseTangents[static_cast<int32>(i)].Y,
                                                              sa->BaseTangents[static_cast<int32>(i)].Z, 1.f)
                                    : 0;
                                sv.u = sa->BaseUVs[static_cast<int32>(i)].X;
                                sv.v = sa->BaseUVs[static_cast<int32>(i)].Y;
                                const FColor& c = sa->BaseColors[static_cast<int32>(i)];
                                sv.color[0] = c.R; sv.color[1] = c.G; sv.color[2] = c.B; sv.color[3] = c.A;
                                sv.pad = 0;
                                const auto& inf = sa->SkinInfluences[static_cast<int32>(i)];
                                for (int k = 0; k < 8; ++k) {
                                    sv.bone_indices[k] = inf.BoneIndices[k];
                                    sv.bone_weights[k] = inf.BoneWeights[k];
                                }
                            }
                        };
                        if (nv >= 8192u) {
                            JobSystem::Get().ParallelFor(nv, 4096u, packSkinRange);
                        } else {
                            packSkinRange(0u, nv);
                        }
                        const uint32_t lod0_icount_sk = static_cast<uint32_t>(sa->Indices.Num());
                        if (device_->UploadSkinnedAsset(sa->ObjectId, cs.tmp_skin_verts.data(), static_cast<uint32_t>(nv),
                                                        sa->Indices.GetData(), lod0_icount_sk)) {
                            sa_ref.vertex_count = static_cast<uint32_t>(nv);
                            sa_ref.index_count = lod0_icount_sk;
                            sa->ReleaseCpuMeshData();
                        }
                    }
                    if (profile_frame1) pf_skin_ms += (FPlatformTime::Seconds() - t_sk0) * 1000.0;
                }

                // Mark last visible frame for LRU GPU buffer residency management
                cs.skinned_last_used_frame[skc->ObjectId] = cs.frame_counter;

                // Issue #131/#132: Detect asset swaps on the same component and reset incompatible motion history.
                auto bait = cs.skinned_bound_asset.find(skc->ObjectId);
                const bool asset_swapped = (bait != cs.skinned_bound_asset.end() && bait->second != sa->ObjectId);
                if (asset_swapped) {
                    cs.skinned_inst_ready.erase(skc->ObjectId);
                    cs.prev_comp_bones.erase(skc->ObjectId);
                    cs.prev_comp_bones_moved.erase(skc->ObjectId);
                }
                cs.skinned_bound_asset[skc->ObjectId] = sa->ObjectId;

                // Dispatch batched zero-copy GPU skinning with retained previous deformed local positions!
                bool first_visible = (cs.skinned_inst_ready.find(skc->ObjectId) == cs.skinned_inst_ready.end());
                bool need_settle_vel = (!skc->bRenderDynamicDataDirty && !first_visible &&
                                        cs.prev_comp_bones_moved.erase(skc->ObjectId) > 0u);
                if (skc->bRenderDynamicDataDirty || first_visible || asset_swapped || need_settle_vel) {
                    size_t bone_off = frame_bone_pool.size();
                    frame_bone_pool.reserve(bone_off + static_cast<size_t>(nb));
                    for (int32 b = 0; b < nb; ++b) {
                        FTransform cur = skc->ComponentSpaceTransforms.IsValidIndex(b)
                            ? skc->ComponentSpaceTransforms[b] : sa_ref.ref_cs[static_cast<size_t>(b)];
                        FTransform delta = sa_ref.ref_inv_cs[static_cast<size_t>(b)] * cur;
                        frame_bone_pool.push_back(MakeModelMatrix(delta));
                    }

                    size_t prev_bone_off = frame_prev_bone_pool.size();
                    bool has_prev_bones = false;
                    if (nb > 0) {
                        auto pbit = cs.prev_comp_bones.find(skc->ObjectId);
                        if (!first_visible && !asset_swapped && !need_settle_vel && pbit != cs.prev_comp_bones.end() &&
                            pbit->second.size() == static_cast<size_t>(nb)) {
                            frame_prev_bone_pool.insert(frame_prev_bone_pool.end(), pbit->second.begin(), pbit->second.end());
                            has_prev_bones = true;
                        } else {
                            frame_prev_bone_pool.insert(frame_prev_bone_pool.end(),
                                                        frame_bone_pool.begin() + static_cast<std::ptrdiff_t>(bone_off),
                                                        frame_bone_pool.end());
                            has_prev_bones = true;
                        }
                        auto& stored = cs.prev_comp_bones[skc->ObjectId];
                        stored.assign(frame_bone_pool.begin() + static_cast<std::ptrdiff_t>(bone_off),
                                      frame_bone_pool.end());
                    }
                    if (skc->bRenderDynamicDataDirty) {
                        cs.prev_comp_bones_moved.insert(skc->ObjectId);
                    }

                    size_t delta_off = frame_delta_pool.size();
                    for (const auto& [mt, idx] : skc->ActiveMorphTargets) {
                        if (!mt || !skc->MorphTargetWeights.IsValidIndex(idx)) continue;
                        float w = skc->MorphTargetWeights[idx];
                        if (std::fabs(w) <= 1e-5f || mt->GetMorphLODModels().IsEmpty()) continue;
                        const auto& mv = mt->GetMorphLODModels()[0].Vertices;
                        frame_delta_pool.reserve(frame_delta_pool.size() + static_cast<size_t>(mv.Num()));
                        for (int32 d = 0; d < mv.Num(); ++d) {
                            GpuMorphDelta gd{};
                            gd.pos_delta[0] = mv[d].PositionDelta.X;
                            gd.pos_delta[1] = mv[d].PositionDelta.Y;
                            gd.pos_delta[2] = mv[d].PositionDelta.Z;
                            gd.source_vertex_id = mv[d].SourceIdx;
                            gd.norm_delta[0] = mv[d].TangentZDelta.X;
                            gd.norm_delta[1] = mv[d].TangentZDelta.Y;
                            gd.norm_delta[2] = mv[d].TangentZDelta.Z;
                            gd.weight = w;
                            frame_delta_pool.push_back(gd);
                        }
                    }
                    uint32_t delta_cnt = static_cast<uint32_t>(frame_delta_pool.size() - delta_off);
                    pending_skins.push_back({sa->ObjectId, skc->ObjectId, static_cast<uint32_t>(nv),
                                             bone_off, prev_bone_off, has_prev_bones,
                                             static_cast<uint32_t>(nb), delta_off, delta_cnt,
                                             (first_visible || asset_swapped)});
                    cs.skinned_inst_ready.insert(skc->ObjectId);
                    skc->bRenderDynamicDataDirty = false;
                    skinned_cnt++;
                }

                const GpuMat4 model = MakeModelMatrix(skc->GetComponentTransform());
                if (!sa->Sections.IsEmpty()) {
                    for (const auto& sec : sa->Sections) {
                        if (sec.IndexCount < 3) continue;
                        RenderDrawItem item{};
                        item.mesh_id = skc->ObjectId;
                        item.vertex_count = sa_ref.vertex_count;
                        item.first_index = sec.FirstIndex;
                        item.index_count = sec.IndexCount;
                        item.uniforms.model = model;
                        item.has_skinned_prev_pos = true;
                        bindMaterial(skc->GetMaterial(static_cast<int32>(sec.MaterialIndex)), item);
                        computeDistAndShadow(pc, item);
                        total_tris += item.index_count / 3;
                        draws.push_back(item);
                    }
                } else {
                    RenderDrawItem item{};
                    item.mesh_id = skc->ObjectId;
                    item.vertex_count = sa_ref.vertex_count;
                    item.first_index = 0;
                    item.index_count = sa_ref.index_count;
                    item.uniforms.model = model;
                    item.has_skinned_prev_pos = true;
                    bindMaterial(skc->GetMaterial(0), item);
                    computeDistAndShadow(pc, item);
                    total_tris += item.index_count / 3;
                    draws.push_back(item);
                }
                break;
            }

            case EPrimitiveKind::Groom: {
                auto* gc = static_cast<UVioGroomComponent*>(pc);
                // Issue #136 & #141: Test conservative root+length bounds WITHOUT GPU->CPU readback before syncing.
                const FBoxSphereBounds test_bounds = gc->bGpuStatePendingSync
                    ? gc->GetConservativeBoundsNoGpuSync()
                    : ((pc->bBoundsValid && !gc->AreBoundsStaleForRadiusSpace()) ? pc->Bounds : gc->GetConservativeBoundsNoGpuSync());
                const bool in_view_cons = !(test_bounds.SphereRadius > 0.0 && !IsBoundsInFrustum(frustum, test_bounds));
                const bool need_offscreen = !in_view_cons && isOffscreenSimCasterNeeded(test_bounds, pc->bCastShadow);
                if (!in_view_cons && !need_offscreen) {
                    draws_culled++;
                    break;
                }
                if (gc->bGpuStatePendingSync || gc->SimStepRevision != gc->LastMeshSyncRevision || gc->AreBoundsStaleForRadiusSpace()) {
                    gc->SyncFromGpuIfNeeded();
                    gc->UpdateBounds();
                    gc->LastMeshSyncRevision = gc->SimStepRevision;
                }
                const bool in_view_exact = !(pc->bBoundsValid && pc->Bounds.SphereRadius > 0.0 && !IsBoundsInFrustum(frustum, pc->Bounds));
                const bool groom_offscreen_caster = !in_view_exact && isOffscreenSimCasterNeeded(pc->Bounds, pc->bCastShadow);
                if (!in_view_exact && !groom_offscreen_caster) {
                    draws_culled++;
                    break;
                }
                if (gc->SimStrands.empty()) break;

                cs.tmp_g_pos.clear();
                cs.tmp_g_tan.clear();
                cs.tmp_g_uv.clear();
                cs.tmp_g_col.clear();
                cs.tmp_g_idx.clear();
                gc->BuildStrandRibbonGeometry(cam_pos, cs.tmp_g_pos, cs.tmp_g_tan, cs.tmp_g_uv, cs.tmp_g_col, cs.tmp_g_idx);
                if (cs.tmp_g_pos.empty() || cs.tmp_g_idx.size() < 3) break;

                const size_t nv = cs.tmp_g_pos.size();
                cs.tmp_verts.resize(nv);
                for (size_t i = 0; i < nv; ++i) {
                    auto& g = cs.tmp_verts[i];
                    g.pos[0] = cs.tmp_g_pos[i].X;
                    g.pos[1] = cs.tmp_g_pos[i].Y;
                    g.pos[2] = cs.tmp_g_pos[i].Z;
                    g.u = (i < cs.tmp_g_uv.size()) ? cs.tmp_g_uv[i].X : 0.f;
                    g.v = (i < cs.tmp_g_uv.size()) ? cs.tmp_g_uv[i].Y : 0.f;
                    const FVector3f& t = (i < cs.tmp_g_tan.size()) ? cs.tmp_g_tan[i] : FVector3f(0.f, 0.f, -1.f);
                    g.normal[0] = PackSNorm16(t.X);
                    g.normal[1] = PackSNorm16(t.Y);
                    g.normal[2] = PackSNorm16(t.Z);
                    g.normal[3] = 0;
                    const FColor& c = (i < cs.tmp_g_col.size()) ? cs.tmp_g_col[i] : FColor::White;
                    g.color[0] = c.R;
                    g.color[1] = c.G;
                    g.color[2] = c.B;
                    g.color[3] = c.A;
                }
                uint64_t rev = ++gc->GeometryRevision;
                device_->UploadStaticMesh(gc->ObjectId, cs.tmp_verts.data(), static_cast<uint32_t>(nv),
                                          cs.tmp_g_idx.data(), static_cast<uint32_t>(cs.tmp_g_idx.size()), rev);

                RenderDrawItem item{};
                item.mesh_id = gc->ObjectId;
                item.vertex_count = static_cast<uint32_t>(nv);
                item.first_index = 0;
                item.index_count = static_cast<uint32_t>(cs.tmp_g_idx.size());
                item.uniforms.model = MakeModelMatrix(FTransform::Identity);
                bindMaterial(gc->GetMaterial(0), item);
                item.uniforms.material_flags[2] = 2.0f; // Hair strand shading (Marschner/Kajiya-Kay)
                item.uniforms.material_flags[3] = 1.0f; // Vertex color root-to-tip melanin gradient
                item.translucent = false;
                item.shadow_only = groom_offscreen_caster;
                computeDistAndShadow(pc, item);
                total_tris += item.index_count / 3;
                draws.push_back(item);
                break;
            }

            case EPrimitiveKind::ParticleSystem: {
                auto* vpc = static_cast<UVioParticleComponent*>(pc);
                if (!vpc->IsActive() || vpc->GetActiveParticleCount() <= 0) break;

                bool built_from_gpu = false;
                if (vpc->bUseGpuSimulation && vpc->Asset && !vpc->Asset->Emitters.IsEmpty()) {
                    cs.tmp_verts.clear();
                    cs.tmp_p_idx.clear();
                    const FVector r_unit = cam_right.GetSafeNormal(SMALL_NUMBER, FVector::RightVector);
                    const FVector u_unit = cam_up.GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
                    const float rx = static_cast<float>(r_unit.X), ry = static_cast<float>(r_unit.Y), rz = static_cast<float>(r_unit.Z);
                    const float ux = static_cast<float>(u_unit.X), uy = static_cast<float>(u_unit.Y), uz = static_cast<float>(u_unit.Z);
                    const int16_t nx = PackSNorm16(static_cast<float>(-cam_fwd.X));
                    const int16_t ny = PackSNorm16(static_cast<float>(-cam_fwd.Y));
                    const int16_t nz = PackSNorm16(static_cast<float>(-cam_fwd.Z));
                    const FTransform comp_xf = vpc->GetComponentTransform();
                    bool any_gpu_ok = false;

                    for (int32 ei = 0; ei < vpc->Asset->Emitters.Num(); ++ei) {
                        const UVioParticleEmitter* em = vpc->Asset->Emitters[ei];
                        const FVioParticlePoolSoA* pool = vpc->GetEmitterPool(ei);
                        if (!em || !pool || pool->ActiveCount <= 0) continue;
                        if (em->RenderMode != EVioParticleRenderMode::Sprite) continue;

                        const size_t n = static_cast<size_t>(pool->ActiveCount);
                        cs.tmp_gpu_particles.resize(n);
                        for (size_t i = 0; i < n; ++i) {
                            auto& gp = cs.tmp_gpu_particles[i];
                            float px = pool->PosX[i], py = pool->PosY[i], pz = pool->PosZ[i];
                            if (em->bLocalSpace) {
                                FVector wp = comp_xf.TransformPosition(FVector(px, py, pz));
                                px = static_cast<float>(wp.X);
                                py = static_cast<float>(wp.Y);
                                pz = static_cast<float>(wp.Z);
                            }
                            gp.pos_age[0] = px; gp.pos_age[1] = py; gp.pos_age[2] = pz; gp.pos_age[3] = pool->Age[i];
                            gp.vel_life[0] = pool->VelX[i]; gp.vel_life[1] = pool->VelY[i]; gp.vel_life[2] = pool->VelZ[i]; gp.vel_life[3] = pool->Lifetime[i];
                            gp.color[0] = pool->ColorR[i]; gp.color[1] = pool->ColorG[i]; gp.color[2] = pool->ColorB[i]; gp.color[3] = pool->ColorA[i];
                            gp.size_flags[0] = pool->Size[i]; gp.size_flags[1] = em->StartSize; gp.size_flags[2] = em->EndSize; gp.size_flags[3] = 0.0f;
                        }
                        GpuParticleSimParams sp{};
                        sp.gravity_dt[0] = static_cast<float>(em->Gravity.X);
                        sp.gravity_dt[1] = static_cast<float>(em->Gravity.Y);
                        sp.gravity_dt[2] = static_cast<float>(em->Gravity.Z);
                        sp.gravity_dt[3] = 0.0f; // State sync without double-stepping CPU-ticked pools
                        sp.drag_curl[0] = em->Drag;
                        sp.drag_curl[1] = em->CurlTurbulenceStrength;
                        sp.drag_curl[2] = em->CurlTurbulenceFrequency;
                        sp.drag_curl[3] = frame.camera_pos[3];
                        sp.start_color[0] = em->StartColor.R; sp.start_color[1] = em->StartColor.G;
                        sp.start_color[2] = em->StartColor.B; sp.start_color[3] = em->StartColor.A;
                        sp.end_color[0] = em->EndColor.R; sp.end_color[1] = em->EndColor.G;
                        sp.end_color[2] = em->EndColor.B; sp.end_color[3] = em->EndColor.A;
                        sp.count = static_cast<uint32_t>(n);

                        if (!device_->SimulateGpuParticles(sp, cs.tmp_gpu_particles)) {
                            any_gpu_ok = false;
                            break;
                        }
                        vpc->LastGpuSimulatedCount += n;
                        any_gpu_ok = true;
                        for (size_t i = 0; i < n; ++i) {
                            const auto& gp = cs.tmp_gpu_particles[i];
                            if (gp.vel_life[3] <= 0.0f) continue;
                            const float hs = gp.size_flags[0] * 0.5f;
                            const float hrx = rx * hs, hry = ry * hs, hrz = rz * hs;
                            const float hux = ux * hs, huy = uy * hs, huz = uz * hs;
                            const float px = gp.pos_age[0], py = gp.pos_age[1], pz = gp.pos_age[2];
                            const uint8_t cr = PackUNorm8(gp.color[0]);
                            const uint8_t cg = PackUNorm8(gp.color[1]);
                            const uint8_t cb = PackUNorm8(gp.color[2]);
                            const uint8_t ca = PackUNorm8(gp.color[3]);
                            const uint32_t base = static_cast<uint32_t>(cs.tmp_verts.size());
                            const float corners[4][5] = {
                                {px - hrx - hux, py - hry - huy, pz - hrz - huz, 0.f, 0.f},
                                {px + hrx - hux, py + hry - huy, pz + hrz - huz, 1.f, 0.f},
                                {px + hrx + hux, py + hry + huy, pz + hrz + huz, 1.f, 1.f},
                                {px - hrx + hux, py - hry + huy, pz - hrz + huz, 0.f, 1.f}
                            };
                            for (int c = 0; c < 4; ++c) {
                                GpuVertex gv{};
                                gv.pos[0] = corners[c][0]; gv.pos[1] = corners[c][1]; gv.pos[2] = corners[c][2];
                                gv.u = corners[c][3]; gv.v = corners[c][4];
                                gv.normal[0] = nx; gv.normal[1] = ny; gv.normal[2] = nz; gv.normal[3] = 0;
                                gv.color[0] = cr; gv.color[1] = cg; gv.color[2] = cb; gv.color[3] = ca;
                                cs.tmp_verts.push_back(gv);
                            }
                            cs.tmp_p_idx.push_back(base + 0u);
                            cs.tmp_p_idx.push_back(base + 1u);
                            cs.tmp_p_idx.push_back(base + 2u);
                            cs.tmp_p_idx.push_back(base + 0u);
                            cs.tmp_p_idx.push_back(base + 2u);
                            cs.tmp_p_idx.push_back(base + 3u);
                        }
                    }
                    built_from_gpu = any_gpu_ok && !cs.tmp_verts.empty() && cs.tmp_p_idx.size() >= 3u;
                }

                if (!built_from_gpu) {
                    cs.tmp_p_pos.clear();
                    cs.tmp_p_col.clear();
                    cs.tmp_p_idx.clear();
                    vpc->BuildBillboardGeometry(cam_right, cam_up, cs.tmp_p_pos, cs.tmp_p_col, cs.tmp_p_idx);
                    if (!cs.tmp_p_pos.empty() && cs.tmp_p_idx.size() >= 3) {
                        cs.tmp_verts.resize(cs.tmp_p_pos.size());
                        int16_t nx = PackSNorm16(static_cast<float>(-cam_fwd.X));
                        int16_t ny = PackSNorm16(static_cast<float>(-cam_fwd.Y));
                        int16_t nz = PackSNorm16(static_cast<float>(-cam_fwd.Z));
                        for (size_t i = 0; i < cs.tmp_p_pos.size(); ++i) {
                            auto& g = cs.tmp_verts[i];
                            g.pos[0] = cs.tmp_p_pos[i].X;
                            g.pos[1] = cs.tmp_p_pos[i].Y;
                            g.pos[2] = cs.tmp_p_pos[i].Z;
                            g.u = (i % 4 == 1 || i % 4 == 2) ? 1.f : 0.f;
                            g.v = (i % 4 >= 2) ? 1.f : 0.f;
                            g.normal[0] = nx; g.normal[1] = ny; g.normal[2] = nz; g.normal[3] = 0;
                            const FColor& c = cs.tmp_p_col[i];
                            g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                        }
                        built_from_gpu = true;
                    }
                }
                // Resolve emitter material & soft-particle fade distance for Sprite/Ribbon passes
                UMaterialInterface* vfx_mat = nullptr;
                float soft_fade_cm = 45.0f;
                if (vpc->Asset) {
                    for (UVioParticleEmitter* em : vpc->Asset->Emitters) {
                        if (!em) continue;
                        if (em->bSoftParticles) soft_fade_cm = std::max(1.0f, em->SoftParticleFadeDistance);
                        if (!vfx_mat && em->Material) vfx_mat = em->Material;
                    }
                }
                Uuid7 vfx_tex_id{};
                if (vfx_mat) {
                    vfx_tex_id = uploadTexIfNeeded(vfx_mat->GetEffectiveBaseColorTexture());
                }

                if (built_from_gpu && !cs.tmp_verts.empty() && cs.tmp_p_idx.size() >= 3u) {
                    uint64_t rev = ++vpc->GeometryRevision;
                    device_->UploadStaticMesh(vpc->ObjectId, cs.tmp_verts.data(), static_cast<uint32_t>(cs.tmp_verts.size()),
                                              cs.tmp_p_idx.data(), static_cast<uint32_t>(cs.tmp_p_idx.size()), rev);

                    RenderDrawItem item{};
                    item.mesh_id = vpc->ObjectId;
                    item.texture_id = vfx_tex_id;
                    item.vertex_count = static_cast<uint32_t>(cs.tmp_verts.size());
                    item.index_count = static_cast<uint32_t>(cs.tmp_p_idx.size());
                    item.uniforms.model = MakeModelMatrix(FTransform::Identity);
                    item.uniforms.base_color[0] = 1.0f; item.uniforms.base_color[1] = 1.0f;
                    item.uniforms.base_color[2] = 1.0f; item.uniforms.base_color[3] = 1.0f;
                    item.uniforms.material_params[0] = 0.9f; item.uniforms.material_params[1] = 0.0f;
                    item.uniforms.material_params[2] = soft_fade_cm;
                    item.uniforms.material_params[3] = vfx_tex_id.IsValid() ? 1.0f : 0.0f;
                    item.uniforms.material_flags[2] = 4.0f;
                    item.uniforms.material_flags[3] = 1.0f;
                    item.translucent = true;
                    item.cast_shadow = false;
                    item.in_shadow_range = false;
                    item.camera_dist_sq = static_cast<float>((vpc->GetComponentLocation() - cam_pos).SizeSquared());
                    item.geometry_revision = rev;
                    total_tris += item.index_count / 3;
                    draws.push_back(item);
                }

                // Niagara Ribbon trail pass (camera-facing contiguous triangle strip)
                {
                    cs.tmp_p_pos.clear();
                    cs.tmp_p_col.clear();
                    cs.tmp_p_idx.clear();
                    vpc->BuildRibbonGeometry(cam_pos, cs.tmp_p_pos, cs.tmp_p_col, cs.tmp_p_idx);
                    if (!cs.tmp_p_pos.empty() && cs.tmp_p_idx.size() >= 3u) {
                        cs.tmp_verts.resize(cs.tmp_p_pos.size());
                        int16_t nx = PackSNorm16(static_cast<float>(-cam_fwd.X));
                        int16_t ny = PackSNorm16(static_cast<float>(-cam_fwd.Y));
                        int16_t nz = PackSNorm16(static_cast<float>(-cam_fwd.Z));
                        for (size_t i = 0; i < cs.tmp_p_pos.size(); ++i) {
                            auto& g = cs.tmp_verts[i];
                            g.pos[0] = cs.tmp_p_pos[i].X; g.pos[1] = cs.tmp_p_pos[i].Y; g.pos[2] = cs.tmp_p_pos[i].Z;
                            g.u = (i & 1u) ? 1.f : 0.f;
                            g.v = 0.5f;
                            g.normal[0] = nx; g.normal[1] = ny; g.normal[2] = nz; g.normal[3] = 0;
                            const FColor& c = cs.tmp_p_col[i];
                            g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                        }
                        Uuid7 rib_mesh_id = vpc->ObjectId;
                        rib_mesh_id.raw.bytes[15] ^= 0x5Au;
                        uint64_t rev = ++vpc->GeometryRevision;
                        device_->UploadStaticMesh(rib_mesh_id, cs.tmp_verts.data(), static_cast<uint32_t>(cs.tmp_verts.size()),
                                                  cs.tmp_p_idx.data(), static_cast<uint32_t>(cs.tmp_p_idx.size()), rev);
                        RenderDrawItem ritem{};
                        ritem.mesh_id = rib_mesh_id;
                        ritem.texture_id = vfx_tex_id;
                        ritem.vertex_count = static_cast<uint32_t>(cs.tmp_verts.size());
                        ritem.index_count = static_cast<uint32_t>(cs.tmp_p_idx.size());
                        ritem.uniforms.model = MakeModelMatrix(FTransform::Identity);
                        ritem.uniforms.base_color[0] = 1.0f; ritem.uniforms.base_color[1] = 1.0f;
                        ritem.uniforms.base_color[2] = 1.0f; ritem.uniforms.base_color[3] = 0.95f;
                        ritem.uniforms.material_params[0] = 0.8f; ritem.uniforms.material_params[1] = 0.0f;
                        ritem.uniforms.material_params[2] = soft_fade_cm;
                        ritem.uniforms.material_params[3] = vfx_tex_id.IsValid() ? 1.0f : 0.0f;
                        ritem.uniforms.material_flags[2] = 4.0f;
                        ritem.uniforms.material_flags[3] = 1.0f;
                        ritem.translucent = true;
                        ritem.cast_shadow = false;
                        ritem.in_shadow_range = false;
                        ritem.camera_dist_sq = static_cast<float>((vpc->GetComponentLocation() - cam_pos).SizeSquared());
                        ritem.geometry_revision = rev;
                        total_tris += ritem.index_count / 3;
                        draws.push_back(ritem);
                    }
                }

                // Niagara Mesh particle instanced pass
                {
                    std::vector<std::pair<UStaticMesh*, std::vector<FTransform>>> mbatches;
                    vpc->CollectMeshInstances(mbatches);
                    for (const auto& [pmesh, xfs] : mbatches) {
                        if (!pmesh || xfs.empty() || !pmesh->GetRenderData() || pmesh->GetRenderData()->LODResources.IsEmpty()) continue;
                        const auto& lod0 = pmesh->GetRenderData()->LODResources[0];
                        const uint32_t icnt = static_cast<uint32_t>(lod0.CachedIndexCount ? lod0.CachedIndexCount : lod0.Indices.Num());
                        if (icnt < 3u) continue;
                        if (!device_->HasStaticMesh(pmesh->ObjectId, 1u) && !lod0.Positions.IsEmpty() && !lod0.Indices.IsEmpty()) {
                            std::vector<GpuVertex> mv(static_cast<size_t>(lod0.Positions.Num()));
                            for (int32 vi = 0; vi < lod0.Positions.Num(); ++vi) {
                                auto& g = mv[static_cast<size_t>(vi)];
                                g.pos[0] = lod0.Positions[vi].X; g.pos[1] = lod0.Positions[vi].Y; g.pos[2] = lod0.Positions[vi].Z;
                                if (vi < lod0.UVs.Num()) { g.u = lod0.UVs[vi].X; g.v = lod0.UVs[vi].Y; }
                                if (vi < lod0.Normals.Num()) {
                                    g.normal[0] = PackSNorm16(lod0.Normals[vi].X);
                                    g.normal[1] = PackSNorm16(lod0.Normals[vi].Y);
                                    g.normal[2] = PackSNorm16(lod0.Normals[vi].Z);
                                }
                                g.color[0] = 255; g.color[1] = 255; g.color[2] = 255; g.color[3] = 255;
                            }
                            device_->UploadStaticMesh(pmesh->ObjectId, mv.data(), static_cast<uint32_t>(mv.size()),
                                                      lod0.Indices.GetData(), static_cast<uint32_t>(lod0.Indices.Num()), 1u);
                        }
                        const size_t ioff = frame_inst_pool.size();
                        for (const auto& xf : xfs) frame_inst_pool.push_back(MakeModelMatrix(xf));
                        RenderDrawItem mitem{};
                        mitem.mesh_id = pmesh->ObjectId;
                        mitem.vertex_count = static_cast<uint32_t>(lod0.CachedVertexCount ? lod0.CachedVertexCount : lod0.Positions.Num());
                        mitem.index_count = icnt;
                        mitem.geometry_revision = 1u;
                        mitem.uniforms.model = MakeModelMatrix(FTransform::Identity);
                        mitem.uniforms.base_color[0] = 0.45f; mitem.uniforms.base_color[1] = 0.85f;
                        mitem.uniforms.base_color[2] = 1.0f;  mitem.uniforms.base_color[3] = 0.90f;
                        mitem.uniforms.material_params[0] = 0.35f; mitem.uniforms.material_params[1] = 0.1f;
                        mitem.uniforms.material_flags[3] = 0.0f;
                        mitem.translucent = false;
                        mitem.cast_shadow = false;
                        computeDistAndShadow(pc, mitem);
                        const size_t draw_idx = draws.size();
                        draws.push_back(std::move(mitem));
                        pending_inst_refs.push_back({draw_idx, ioff, static_cast<uint32_t>(xfs.size())});
                        total_tris += (icnt / 3) * static_cast<uint32_t>(xfs.size());
                    }
                }
                break;
            }

            default:
                break;
        }
        // Stamp per-object previous model matrix (motion vectors) & semantic Actor UUID pick ID.
        // Only flag has_prev_model when the primitive actually moved since the previous frame or is
        // a deforming mesh, so large static scenes avoid rasterizing static geometry into the
        // per-object motion-vector pass (TAA/upscalers reproject static depth analytically).
        if (draws.size() > draw_start_idx) {
            const Uuid7 owner_actor_id = pc->GetOwner() ? pc->GetOwner()->ObjectId : pc->ObjectId;
            uint32_t actor_pick = 0u;
            if (owner_actor_id.IsValid()) {
                if (const uint32_t* existing_pid = cs.actor_to_pick_id.Find(owner_actor_id)) {
                    actor_pick = *existing_pid;
                } else {
                    actor_pick = static_cast<uint32_t>(cs.pick_id_to_actor_vec.size());
                    cs.pick_id_to_actor_vec.push_back(owner_actor_id);
                    cs.actor_to_pick_id.Upsert(owner_actor_id, actor_pick);
                }
            }
            GpuMat4* prev_ptr = cs.prev_comp_models.Find(pc->ObjectId);
            const bool had_prev = (prev_ptr != nullptr);
            const GpuMat4& cur_m = draws[draw_start_idx].uniforms.model;
            const GpuMat4 prev_m = had_prev ? *prev_ptr : cur_m;
            bool transform_moved = false;
            bool matrix_bits_differ = false;
            if (had_prev && std::memcmp(prev_ptr, &cur_m, sizeof(GpuMat4)) != 0) {
                matrix_bits_differ = true;
                for (int k = 0; k < 16; ++k) {
                    if (std::fabs(prev_m.m[k] - cur_m.m[k]) > 1e-6f) {
                        transform_moved = true;
                        break;
                    }
                }
            }
            const bool is_deforming = (pc->PrimitiveKind == EPrimitiveKind::SkinnedMesh) ||
                                      (pc->PrimitiveKind == EPrimitiveKind::Groom) ||
                                      (pc->PrimitiveKind == EPrimitiveKind::ProceduralMesh && Cast<UVioClothComponent>(pc) != nullptr);
            const bool has_object_motion = transform_moved || is_deforming;
            for (size_t di = draw_start_idx; di < draws.size(); ++di) {
                draws[di].actor_pick_id = actor_pick;
                draws[di].prev_model = had_prev ? prev_m : draws[di].uniforms.model;
                draws[di].has_prev_model = has_object_motion || draws[di].has_skinned_prev_pos;
            }
            if (had_prev) {
                if (matrix_bits_differ) *prev_ptr = cur_m;
            } else {
                cs.prev_comp_models.Upsert(pc->ObjectId, cur_m);
            }
        }
    }

    // Bind final stable pointers from frame-scoped staging pools
    for (const auto& r : pending_inst_refs) {
        draws[r.draw_index].instance_models = frame_inst_pool.data() + r.inst_offset;
        draws[r.draw_index].instance_count = r.inst_count;
    }

    // Issue #87: Consume custom dynamic/skinned vertex streams submitted via SubmitCustomSkinnedGeometry().
    if (!pending_custom_skinned_inputs_.empty()) {
        auto custom_inputs = std::move(pending_custom_skinned_inputs_);
        pending_custom_skinned_inputs_.clear();
        for (const auto& csi : custom_inputs) {
            if (csi.vertices.empty() || csi.indices.size() < 3u || (csi.indices.size() % 3u) != 0u ||
                !csi.asset_id.IsValid() || !csi.instance_id.IsValid()) {
                continue;
            }
            const uint32_t nv = static_cast<uint32_t>(csi.vertices.size());
            const uint32_t ni = static_cast<uint32_t>(csi.indices.size());
            bool indices_valid = true;
            for (uint32_t idx : csi.indices) {
                if (idx >= nv) { indices_valid = false; break; }
            }
            if (!indices_valid) continue;

            auto rev_it = custom_skinned_asset_revs_.find(csi.asset_id);
            const bool need_upload = (rev_it == custom_skinned_asset_revs_.end()) ||
                                     (rev_it->second != csi.geometry_revision) ||
                                     !device_->HasSkinnedAsset(csi.asset_id);
            if (need_upload) {
                if (!device_->UploadSkinnedAsset(csi.asset_id, csi.vertices.data(), nv, csi.indices.data(), ni)) {
                    continue;
                }
                custom_skinned_asset_revs_[csi.asset_id] = csi.geometry_revision;
            }

            const size_t bone_off = frame_bone_pool.size();
            uint32_t nb = static_cast<uint32_t>(csi.bone_matrices.size());
            if (nb > 0u) {
                frame_bone_pool.insert(frame_bone_pool.end(), csi.bone_matrices.begin(), csi.bone_matrices.end());
            } else {
                GpuMat4 ident{};
                ident.m[0] = ident.m[5] = ident.m[10] = ident.m[15] = 1.0f;
                frame_bone_pool.push_back(ident);
                nb = 1u;
            }

            const size_t prev_bone_off = frame_prev_bone_pool.size();
            if (csi.prev_bone_matrices.size() == nb) {
                frame_prev_bone_pool.insert(frame_prev_bone_pool.end(),
                                            csi.prev_bone_matrices.begin(), csi.prev_bone_matrices.end());
            } else {
                frame_prev_bone_pool.insert(frame_prev_bone_pool.end(),
                                            frame_bone_pool.begin() + static_cast<std::ptrdiff_t>(bone_off),
                                            frame_bone_pool.end());
            }

            const size_t delta_off = frame_delta_pool.size();
            if (!csi.morph_deltas.empty()) {
                frame_delta_pool.insert(frame_delta_pool.end(), csi.morph_deltas.begin(), csi.morph_deltas.end());
            }
            const uint32_t delta_cnt = static_cast<uint32_t>(frame_delta_pool.size() - delta_off);

            auto bait = cs.skinned_bound_asset.find(csi.instance_id);
            const bool asset_swapped = (bait != cs.skinned_bound_asset.end() && bait->second != csi.asset_id);
            if (asset_swapped) {
                cs.skinned_inst_ready.erase(csi.instance_id);
                cs.prev_comp_models.Erase(csi.instance_id);
            }
            cs.skinned_bound_asset[csi.instance_id] = csi.asset_id;

            const bool first_seen = (cs.skinned_inst_ready.find(csi.instance_id) == cs.skinned_inst_ready.end());
            const bool reset_motion = csi.reset_motion_history || first_seen || need_upload || asset_swapped;
            pending_skins.push_back({csi.asset_id, csi.instance_id, nv,
                                     bone_off, prev_bone_off, true, nb,
                                     delta_off, delta_cnt,
                                     reset_motion});
            cs.skinned_inst_ready.insert(csi.instance_id);
            cs.skinned_last_used_frame[csi.instance_id] = cs.frame_counter;
            skinned_cnt++;

            // Compute conservative world-space bounding sphere from bone-transformed vertices
            FBox wbox{};
            bool has_pt = false;
            const GpuMat4 model = MakeModelMatrix(csi.world_transform);
            for (const auto& sv : csi.vertices) {
                float sx = 0.0f, sy = 0.0f, sz = 0.0f, tw = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    const float w = static_cast<float>(sv.bone_weights[k]) * (1.0f / 255.0f);
                    if (w <= 0.0f) continue;
                    const uint32_t bi = sv.bone_indices[k];
                    if (bi < nb) {
                        const GpuMat4& bm = frame_bone_pool[bone_off + bi];
                        sx += (bm.m[0]*sv.pos[0] + bm.m[4]*sv.pos[1] + bm.m[8]*sv.pos[2] + bm.m[12]) * w;
                        sy += (bm.m[1]*sv.pos[0] + bm.m[5]*sv.pos[1] + bm.m[9]*sv.pos[2] + bm.m[13]) * w;
                        sz += (bm.m[2]*sv.pos[0] + bm.m[6]*sv.pos[1] + bm.m[10]*sv.pos[2] + bm.m[14]) * w;
                        tw += w;
                    }
                }
                if (tw <= 1e-5f) { sx = sv.pos[0]; sy = sv.pos[1]; sz = sv.pos[2]; }
                else if (std::fabs(tw - 1.0f) > 1e-3f) { sx /= tw; sy /= tw; sz /= tw; }
                const FVector wp(
                    static_cast<double>(model.m[0]*sx + model.m[4]*sy + model.m[8]*sz + model.m[12]),
                    static_cast<double>(model.m[1]*sx + model.m[5]*sy + model.m[9]*sz + model.m[13]),
                    static_cast<double>(model.m[2]*sx + model.m[6]*sy + model.m[10]*sz + model.m[14]));
                if (!has_pt) { wbox = FBox(wp, wp); has_pt = true; }
                else { wbox += wp; }
            }
            const FVector wcenter = has_pt ? wbox.GetCenter() : csi.world_transform.GetLocation();
            const double wradius = has_pt ? std::max(1.0, wbox.GetExtent().Size()) : 50.0;

            const GpuMat4* pm_ptr = cs.prev_comp_models.Find(csi.instance_id);
            const GpuMat4 prev_model = (!reset_motion && pm_ptr) ? *pm_ptr : model;
            cs.prev_comp_models.Upsert(csi.instance_id, model);

            RenderDrawItem item{};
            item.mesh_id = csi.instance_id;
            item.vertex_count = nv;
            item.first_index = 0;
            item.index_count = ni;
            item.uniforms.model = model;
            item.uniforms.base_color[0] = csi.base_color.R;
            item.uniforms.base_color[1] = csi.base_color.G;
            item.uniforms.base_color[2] = csi.base_color.B;
            item.uniforms.base_color[3] = csi.base_color.A;
            item.uniforms.material_params[0] = std::clamp(csi.roughness, 0.04f, 1.0f);
            item.uniforms.material_params[1] = std::clamp(csi.metallic, 0.0f, 1.0f);
            item.uniforms.material_params[2] = 0.0f;
            item.uniforms.material_params[3] = 0.0f;
            item.uniforms.material_flags[0] = 0.0f;
            item.uniforms.material_flags[1] = 0.0f;
            item.uniforms.material_flags[2] = 0.0f;
            item.uniforms.material_flags[3] = csi.use_vertex_color ? 1.0f : 0.0f;
            item.prev_model = prev_model;
            item.has_prev_model = true;
            item.has_skinned_prev_pos = true;
            item.translucent = csi.translucent;
            item.cast_shadow = csi.cast_shadow && !csi.translucent;
            item.bound_origin[0] = static_cast<float>(wcenter.X);
            item.bound_origin[1] = static_cast<float>(wcenter.Y);
            item.bound_origin[2] = static_cast<float>(wcenter.Z);
            item.bound_radius = static_cast<float>(wradius);
            const double surf_dist = std::max(0.0, (wcenter - cam_pos).Size() - wradius);
            item.camera_dist_sq = static_cast<float>(surf_dist * surf_dist);
            const double srad = static_cast<double>(kCascadeHalfExtents[2]) + wradius;
            item.in_shadow_range = ((wcenter - far_shadow_center).SizeSquared() <= srad * srad);
            total_tris += ni / 3u;
            draws.push_back(std::move(item));
        }
    }

    auto& skin_dispatches = cs.scratch_skin_dispatches;
    skin_dispatches.clear();
    skin_dispatches.reserve(pending_skins.size());
    for (const auto& ps : pending_skins) {
        GpuSkinDispatchItem sd{};
        sd.asset_id = ps.asset_id;
        sd.instance_mesh_id = ps.instance_mesh_id;
        sd.vertex_count = ps.vertex_count;
        sd.bone_matrices = (ps.bone_count > 0) ? (frame_bone_pool.data() + ps.bone_offset) : nullptr;
        sd.prev_bone_matrices = (ps.has_prev_bones && ps.bone_count > 0) ? (frame_prev_bone_pool.data() + ps.prev_bone_offset) : nullptr;
        sd.bone_count = ps.bone_count;
        sd.morph_deltas = (ps.delta_count > 0) ? (frame_delta_pool.data() + ps.delta_offset) : nullptr;
        sd.morph_delta_count = ps.delta_count;
        sd.reset_motion_history = ps.reset_motion_history;
        skin_dispatches.push_back(sd);
    }

    // Issue #157: Sort packed 8-byte uint64 keys branchlessly in L1 cache and scatter non-custom spans ONCE
    // (eliminates ~15 MB/frame of in-place 1-KB swaps and 2 MB/frame heap alloc/free page faults).
    const size_t draw_count = draws.size();
    auto& sort_keys = cs.scratch_draw_sort_keys;
    sort_keys.resize(draw_count);
    for (size_t i = 0; i < draw_count; ++i) {
        sort_keys[i] = MakeDrawSortKey(draws[i].camera_dist_sq, static_cast<uint32_t>(i), draws[i].translucent);
    }
    std::sort(sort_keys.begin(), sort_keys.end());
    auto& sorted_draws = cs.scratch_draws;
    sorted_draws.resize(draw_count);
    for (size_t i = 0; i < draw_count; ++i) {
        CopyDrawItemFast(sorted_draws[i], draws[static_cast<uint32_t>(sort_keys[i])]);
    }

    // 4. Collect 2D HUD Canvas + VioUI Retained Widget Quads
    auto& hud_quads = cs.scratch_hud_quads;
    hud_quads.clear();
    if (hud) {
        if (!hud->Canvas) hud->Canvas = NewObject<UCanvas>(hud);
        hud->Canvas->SizeX = width_;
        hud->Canvas->SizeY = height_;
        hud->Canvas->ResetDrawList();
        hud->DrawHUD();
        for (const auto& r : hud->Canvas->Rects) {
            hud_quads.push_back({r.X, r.Y, r.W, r.H, r.Color.R, r.Color.G, r.Color.B, r.Color.A, 0, 0, 1, 1, 0u});
        }
        for (const auto& t : hud->Canvas->Texts) {
            AppendTextQuads(hud_quads, t.Text, t.X, t.Y, t.Scale, t.Color);
        }
    }
    PrepareUIViewportTextures(uploadTexIfNeeded);
    EmitUIViewportQuads(width_, height_, active_pc, hud_quads);
    // Project visible UWidgetComponents (collected in single SceneComponents pass) into post-TAA UI overlay
    for (UWidgetComponent* wc : visible_widgets) {
        float wx = 0.f, wy = 0.f;
        float ww = static_cast<float>(wc->DrawSize.X);
        float wh = static_cast<float>(wc->DrawSize.Y);
        if (wc->bWorldSpace) {
            FVector wp = wc->GetComponentLocation();
            const float* m = frame.view_proj.m;
            float cx = m[0]*static_cast<float>(wp.X) + m[4]*static_cast<float>(wp.Y) + m[8]*static_cast<float>(wp.Z) + m[12];
            float cy = m[1]*static_cast<float>(wp.X) + m[5]*static_cast<float>(wp.Y) + m[9]*static_cast<float>(wp.Z) + m[13];
            float cw = m[3]*static_cast<float>(wp.X) + m[7]*static_cast<float>(wp.Y) + m[11]*static_cast<float>(wp.Z) + m[15];
            if (cw <= 1.0f) continue;
            float ndcx = cx / cw;
            float ndcy = cy / cw;
            if (ndcx < -1.2f || ndcx > 1.2f || ndcy < -1.2f || ndcy > 1.2f) continue;
            wx = (ndcx * 0.5f + 0.5f) * static_cast<float>(width_) - ww * static_cast<float>(wc->Pivot.X);
            wy = (0.5f - ndcy * 0.5f) * static_cast<float>(height_) - wh * static_cast<float>(wc->Pivot.Y);
        }
        wc->Widget->RootWidget->ArrangeChildren(FVioRect::FromPointAndExtent(wx, wy, ww, wh));
        wc->Widget->RootWidget->EmitQuads(hud_quads);
    }
    if (GEngine && !GEngine->OnScreenMessages.IsEmpty()) {
        float y = 24.f;
        for (const auto& m : GEngine->OnScreenMessages) {
            FLinearColor lc(m.DisplayColor);
            AppendTextQuads(hud_quads, m.Message, 24.f, y, 1.f, lc);
            y += 20.f;
        }
    }

    // 4b. Collect Deferred Decals (collected in single SceneComponents pass, sorted by SortOrder)
    if (visible_decals.size() > 1u) {
        std::sort(visible_decals.begin(), visible_decals.end(), [](const UDecalComponent* a, const UDecalComponent* b) {
            return a->SortOrder < b->SortOrder;
        });
    }
    auto& decals = cs.scratch_decals;
    decals.clear();
    decals.reserve(visible_decals.size());
    for (UDecalComponent* dc : visible_decals) {
        FTransform xf = dc->GetComponentTransform();
        FVector sz = dc->DecalSize * xf.GetScale3D();
        if (std::fabs(sz.X) < 1e-3 || std::fabs(sz.Y) < 1e-3 || std::fabs(sz.Z) < 1e-3) continue;
        FTransform box_xf(xf.GetRotation(), xf.GetTranslation(), sz);
        GpuDecalItem di{};
        di.model = MakeModelMatrix(box_xf);
        di.uniforms.inv_model = InvertMat4(di.model);
        FLinearColor tint = dc->ColorTint;
        if (dc->DecalMaterial) {
            FLinearColor mt = dc->DecalMaterial->GetEffectiveBaseColorTint();
            tint.R *= mt.R; tint.G *= mt.G; tint.B *= mt.B;
            Uuid7 tid = uploadTexIfNeeded(dc->DecalMaterial->GetEffectiveBaseColorTexture());
            if (tid.IsValid()) {
                di.texture_id = tid;
                di.uniforms.params[2] = 1.f;
            }
        }
        di.uniforms.color_tint[0] = tint.R;
        di.uniforms.color_tint[1] = tint.G;
        di.uniforms.color_tint[2] = tint.B;
        di.uniforms.color_tint[3] = tint.A;
        di.uniforms.params[0] = dc->Roughness;
        di.uniforms.params[1] = 0.f;
        di.uniforms.params[3] = 0.f;
        decals.push_back(di);
    }

    // 4b-bis. Collect compact standalone bright Emissive fixtures into unified ReSTIR DI local light list
    // BEFORE 4c TLAS build so standalone emissive bulbs ALSO get TLAS mask 0x08u (escaping self-occlusion!)
    {
        uint32_t emissive_added = 0u;
        const size_t base_light_cnt = restir_lights.size();
        for (const auto& d : sorted_draws) {
            if (emissive_added >= 16u || restir_lights.size() >= kMaxRenderClusteredLights) break;
            if (d.translucent || d.shadow_only || d.masked || d.bound_radius < 2.0f || d.bound_radius > 30.0f) continue;
            if (d.uniforms.extra_params[2] < 2.0f) continue;
            float er = 0.0f, eg = 0.0f, eb = 0.0f;
            uint32_t em_pk = 0u;
            std::memcpy(&em_pk, &d.uniforms.extra_params[3], 4u);
            if ((em_pk >> 24u) == 0x3Fu) {
                er = static_cast<float>((em_pk >> 16u) & 0xFFu) * (1.0f / 255.0f) * d.uniforms.extra_params[2];
                eg = static_cast<float>((em_pk >> 8u) & 0xFFu) * (1.0f / 255.0f) * d.uniforms.extra_params[2];
                eb = static_cast<float>(em_pk & 0xFFu) * (1.0f / 255.0f) * d.uniforms.extra_params[2];
            } else {
                er = std::clamp(d.uniforms.base_color[0], 0.0f, 1.0f) * d.uniforms.extra_params[2];
                eg = std::clamp(d.uniforms.base_color[1], 0.0f, 1.0f) * d.uniforms.extra_params[2];
                eb = std::clamp(d.uniforms.base_color[2], 0.0f, 1.0f) * d.uniforms.extra_params[2];
            }
            const float elum = er * 0.2126f + eg * 0.7152f + eb * 0.0722f;
            if (elum <= 2.5f) continue;
            // Skip emissive fixtures already co-located with an explicit Point/Spot/Rect light to avoid double-lighting
            bool near_explicit = false;
            for (size_t li = 0; li < base_light_cnt; ++li) {
                const float dx = d.bound_origin[0] - restir_lights[li].pos_radius[0];
                const float dy = d.bound_origin[1] - restir_lights[li].pos_radius[1];
                const float dz = d.bound_origin[2] - restir_lights[li].pos_radius[2];
                if (dx * dx + dy * dy + dz * dz < 110.0f * 110.0f) {
                    near_explicit = true;
                    break;
                }
            }
            if (near_explicit) continue;
            GpuClusteredLight el{};
            el.pos_radius[0] = d.bound_origin[0];
            el.pos_radius[1] = d.bound_origin[1];
            el.pos_radius[2] = d.bound_origin[2];
            el.pos_radius[3] = std::clamp(d.bound_radius * 10.0f, 120.0f, 350.0f);
            el.color_inten[0] = er;
            el.color_inten[1] = eg;
            el.color_inten[2] = eb;
            el.color_inten[3] = 1.0f;
            el.type_cos_inner[0] = 3.0f; // Emissive area light
            el.type_cos_inner[1] = 0.0f;
            el.type_cos_inner[2] = shadows_enabled_global ? 1.0f : 0.0f; // casts RT shadow
            el.type_cos_inner[3] = std::clamp(d.bound_radius * 0.35f, 2.0f, 10.0f);
            restir_lights.push_back(el);
            emissive_added++;
        }
        device_->UploadRestirLights(restir_lights);
    }

    // 4c. Streaming Proximity-Prioritized, Time-Sliced Ray Tracing BLAS/TLAS Build
    cs.rt_stats = {};
    cs.rt_stats.capabilities = rt_cap;
    cs.rt_stats.blas_built_total = static_cast<uint32_t>(cs.rt_blas_built.size());
    cs.rt_stats.has_tlas = device_->HasRayTracingTLAS();
    if ((aaa_flags & 64u) != 0u && device_->SupportsRayTracingApi()) {
        const double t_bl0 = FPlatformTime::Seconds();
        const bool high_poly_scene = (cs.prev_frame_tris > 2000000u);
        const uint32_t cfg_max_new_blas = static_cast<uint32_t>(std::max(1, cv.rt_max_new_blas.GetInt(8)));
        const bool throttle_rt_stream = (!profile_frame1 && sorted_draws.size() > 64u && skin_dispatches.empty() && rt_mode < 2);
        const bool drain_blas_backlog = throttle_rt_stream && cs.rt_blas_backlog;
        const uint32_t max_new_blas = (rt_mode >= 2) ? 4096u
            : (profile_frame1 ? 1024u
            : (drain_blas_backlog ? std::min<uint32_t>(cfg_max_new_blas, 16u)
            : (throttle_rt_stream ? (((cs.frame_counter % 45u) == 0u) ? 1u : 0u)
            : (high_poly_scene ? std::min<uint32_t>(cfg_max_new_blas, 4u) : cfg_max_new_blas))));
        const uint32_t max_new_blas_tris = (rt_mode >= 2) ? UINT32_MAX
            : (profile_frame1 ? 3000000u
            : static_cast<uint32_t>(std::max(10000, cv.rt_max_new_blas_tris.GetInt(120000))));
        const double max_blas_ms = (rt_mode >= 2) ? 1000.0
            : (profile_frame1 ? 50.0
            : (throttle_rt_stream ? 1.5
            : static_cast<double>(std::max(0.25f, cv.rt_max_blas_ms.GetFloat(4.0f)))));
        const uint32_t max_tlas_insts = (rt_mode >= 2) ? 4096u
            : static_cast<uint32_t>(std::clamp(cv.rt_max_tlas_insts.GetInt(1536), 16, 4096));
        const float max_blas_dist_cm = (rt_mode >= 2) ? 1.0e9f
            : std::max(500.0f, cv.rt_max_blas_dist.GetFloat(18000.0f));

        const bool skip_rt_rebuild = device_->HasRayTracingTLAS() && throttle_rt_stream &&
                                     !drain_blas_backlog && max_new_blas == 0u && skin_dispatches.empty() &&
                                     ((cs.frame_counter % 240u) != 0u);
        uint32_t new_blas_this_frame = 0u;
        if (skip_rt_rebuild) {
            cs.rt_stats.blas_built_total = static_cast<uint32_t>(cs.rt_blas_built.size());
            cs.rt_stats.blas_built_this_frame = 0u;
            cs.rt_stats.tlas_instances = cs.last_rt_tlas_instances;
            cs.rt_stats.rt_active = device_->HasRayTracingTLAS() && (cs.last_rt_tlas_instances > 0u);
        } else {
            auto& rt_cands = cs.scratch_rt_cands;
            rt_cands.clear();
            rt_cands.reserve(sorted_draws.size());
            for (const auto& d : sorted_draws) {
                if (d.translucent || !d.mesh_id.IsValid()) continue;
                if (d.masked && d.uniforms.base_color[3] < d.uniforms.extra_params[0]) continue;
                const float dx = d.bound_origin[0] - frame.camera_pos[0];
                const float dy = d.bound_origin[1] - frame.camera_pos[1];
                const float dz = d.bound_origin[2] - frame.camera_pos[2];
                const float dist = std::max(0.0f, std::sqrt(dx * dx + dy * dy + dz * dz) - d.bound_radius);
                if (dist <= max_blas_dist_cm) {
                    rt_cands.push_back({&d, dist});
                }
            }
            std::stable_sort(rt_cands.begin(), rt_cands.end(),
                             [](const RtDrawCandidate& a, const RtDrawCandidate& b) { return a.dist_cm < b.dist_cm; });

            // Collect unbuilt BLASes within budget and build as a single batch (eliminates per-BLAS GPU stalls on DX12/Metal)
            bool unbuilt_remaining = false;
            if (max_new_blas > 0u) {
                auto& blas_batch = cs.scratch_blas_batch;
                blas_batch.clear();
                std::unordered_set<Uuid7> batch_seen;
                blas_batch.reserve(std::min<size_t>(rt_cands.size(), max_new_blas));
                uint32_t planned_tris = 0u;
                for (const auto& cand : rt_cands) {
                    const RenderDrawItem& d = *cand.draw;
                    if (cs.rt_blas_built.find(d.mesh_id) != cs.rt_blas_built.end()) continue;
                    if (!batch_seen.insert(d.mesh_id).second) continue;
                    if (!blas_batch.empty() &&
                        (blas_batch.size() >= max_new_blas || planned_tris >= max_new_blas_tris)) {
                        unbuilt_remaining = true;
                        break;
                    }
                    blas_batch.push_back(d.mesh_id);
                    planned_tris += d.index_count / 3u;
                }
                if (!blas_batch.empty()) {
                    auto& built_ids = cs.scratch_blas_built;
                    built_ids.clear();
                    built_ids.reserve(blas_batch.size());
                    device_->BuildRayTracingBLASBatch(blas_batch, max_blas_ms, &built_ids);
                    for (const auto& bid : built_ids) {
                        cs.rt_blas_built.insert(bid);
                        new_blas_this_frame++;
                    }
                    if (built_ids.size() < blas_batch.size()) {
                        unbuilt_remaining = true;
                    }
                }
                cs.rt_blas_backlog = unbuilt_remaining && (new_blas_this_frame > 0u);
            }

            auto& rt_instances = cs.scratch_rt_instances;
            rt_instances.clear();
            rt_instances.reserve(std::min<size_t>(rt_cands.size(), max_tlas_insts));
            uint64_t rt_hash = 14695981039346656037ULL;
            for (const auto& cand : rt_cands) {
                const RenderDrawItem& d = *cand.draw;
                if (rt_instances.size() >= max_tlas_insts) break;
                if (cs.rt_blas_built.find(d.mesh_id) == cs.rt_blas_built.end()) continue;
                const float tint_r = std::clamp(d.uniforms.base_color[0], 0.0f, 1.0f);
                const float tint_g = std::clamp(d.uniforms.base_color[1], 0.0f, 1.0f);
                const float tint_b = std::clamp(d.uniforms.base_color[2], 0.0f, 1.0f);
                float ar = tint_r;
                float ag = tint_g;
                float ab = tint_b;
                const Uuid7 rt_tex_id = d.custom_texture_ids[0].IsValid() ? d.custom_texture_ids[0] : d.texture_id;
                if (rt_tex_id.IsValid()) {
                    auto ait = cs.tex_mean_albedo.find(rt_tex_id);
                    if (ait != cs.tex_mean_albedo.end()) {
                        ar *= ait->second[0];
                        ag *= ait->second[1];
                        ab *= ait->second[2];
                    }
                }
                float er = std::max(0.0f, d.uniforms.base_color[0] - 1.0f);
                float eg = std::max(0.0f, d.uniforms.base_color[1] - 1.0f);
                float eb = std::max(0.0f, d.uniforms.base_color[2] - 1.0f);
                if (d.uniforms.extra_params[2] > 0.01f) {
                    uint32_t em_pk = 0u;
                    std::memcpy(&em_pk, &d.uniforms.extra_params[3], 4u);
                    if ((em_pk >> 24u) == 0x3Fu) {
                        er = static_cast<float>((em_pk >> 16u) & 0xFFu) * (1.0f / 255.0f) * d.uniforms.extra_params[2];
                        eg = static_cast<float>((em_pk >> 8u) & 0xFFu) * (1.0f / 255.0f) * d.uniforms.extra_params[2];
                        eb = static_cast<float>(em_pk & 0xFFu) * (1.0f / 255.0f) * d.uniforms.extra_params[2];
                    } else {
                        er = ar * d.uniforms.extra_params[2];
                        eg = ag * d.uniforms.extra_params[2];
                        eb = ab * d.uniforms.extra_params[2];
                    }
                }
                const uint64_t rt_mat_key = (rt_tex_id.IsValid() ? static_cast<uint64_t>(std::hash<Uuid7>{}(rt_tex_id)) : 0ULL)
                    ^ ((static_cast<uint64_t>(d.first_index) << 32) | static_cast<uint64_t>(d.index_count));
                auto hashMat4AndProps = [&](const GpuMat4& tm, uint8_t mask) {
                    uint64_t h = static_cast<uint64_t>(std::hash<Uuid7>{}(d.mesh_id)) ^ rt_mat_key ^ (static_cast<uint64_t>(mask) << 56);
                    // Include quantized transform (translation + basis) and material radiance so rigid-body movement/material changes rebuild TLAS
                    for (int mi = 0; mi < 15; ++mi) {
                        const int32_t q = static_cast<int32_t>(std::lround(tm.m[mi] * ((mi >= 12) ? 10.0f : 100.0f)));
                        h ^= static_cast<uint64_t>(static_cast<uint32_t>(q)) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
                    }
                    const uint32_t q_albedo = (static_cast<uint32_t>(std::clamp(ar, 0.0f, 1.0f) * 255.0f) << 16)
                                            | (static_cast<uint32_t>(std::clamp(ag, 0.0f, 1.0f) * 255.0f) << 8)
                                            | static_cast<uint32_t>(std::clamp(ab, 0.0f, 1.0f) * 255.0f);
                    const uint32_t q_em = (static_cast<uint32_t>(std::clamp(er, 0.0f, 4.0f) * 63.0f) << 16)
                                        | (static_cast<uint32_t>(std::clamp(eg, 0.0f, 4.0f) * 63.0f) << 8)
                                        | static_cast<uint32_t>(std::clamp(eb, 0.0f, 4.0f) * 63.0f);
                    h ^= (static_cast<uint64_t>(q_albedo) << 24) ^ static_cast<uint64_t>(q_em);
                    rt_hash ^= h;
                    rt_hash *= 1099511628211ULL;
                };
                // Compact emissive light-fixture globes co-located with explicit/emissive local lights use mask 0x08u so
                // reflections/GI/sun still see them while local-light ReSTIR DI shadow rays escape the bulb cleanly!
                const bool emissive_fixture_cand = !d.masked && d.cast_shadow && (er + eg + eb) > 0.40f && d.bound_radius <= 45.0f;
                const float coloc_max_d = std::max(d.bound_radius + 18.0f, 45.0f);
                const float coloc_max_d2 = coloc_max_d * coloc_max_d;
                auto isColocatedAt = [&](float px, float py, float pz) -> bool {
                    if (!emissive_fixture_cand) return false;
                    for (const auto& rl : restir_lights) {
                        const float ldx = px - rl.pos_radius[0];
                        const float ldy = py - rl.pos_radius[1];
                        const float ldz = pz - rl.pos_radius[2];
                        if (ldx * ldx + ldy * ldy + ldz * ldz <= coloc_max_d2) return true;
                    }
                    return false;
                };
                if (d.instance_models && d.instance_count > 0) {
                    const uint32_t lim = std::min<uint32_t>(d.instance_count, max_tlas_insts - static_cast<uint32_t>(rt_instances.size()));
                    for (uint32_t ii = 0; ii < lim; ++ii) {
                        const GpuMat4& im = d.instance_models[ii];
                        const uint8_t imask = d.masked ? 0x02u
                            : (!d.cast_shadow ? 0x04u : (isColocatedAt(im.m[12], im.m[13], im.m[14]) ? 0x08u : 0x01u));
                        RtInstanceDesc desc{};
                        desc.mesh_id = d.mesh_id;
                        desc.transform = im;
                        desc.mask = imask;
                        desc.albedo[0] = ar; desc.albedo[1] = ag; desc.albedo[2] = ab;
                        desc.roughness = d.uniforms.material_params[0];
                        desc.emissive[0] = er; desc.emissive[1] = eg; desc.emissive[2] = eb;
                        desc.texture_id = rt_tex_id;
                        desc.tint_color[0] = tint_r; desc.tint_color[1] = tint_g; desc.tint_color[2] = tint_b;
                        desc.first_index = d.first_index;
                        desc.index_count = d.index_count;
                        rt_instances.push_back(desc);
                        hashMat4AndProps(im, imask);
                    }
                } else {
                    const uint8_t rt_inst_mask = d.masked ? 0x02u
                        : (!d.cast_shadow ? 0x04u : (isColocatedAt(d.bound_origin[0], d.bound_origin[1], d.bound_origin[2]) ? 0x08u : 0x01u));
                    RtInstanceDesc desc{};
                    desc.mesh_id = d.mesh_id;
                    desc.transform = d.uniforms.model;
                    desc.mask = rt_inst_mask;
                    desc.albedo[0] = ar; desc.albedo[1] = ag; desc.albedo[2] = ab;
                    desc.roughness = d.uniforms.material_params[0];
                    desc.emissive[0] = er; desc.emissive[1] = eg; desc.emissive[2] = eb;
                    desc.texture_id = rt_tex_id;
                    desc.tint_color[0] = tint_r; desc.tint_color[1] = tint_g; desc.tint_color[2] = tint_b;
                    desc.first_index = d.first_index;
                    desc.index_count = d.index_count;
                    rt_instances.push_back(desc);
                    hashMat4AndProps(d.uniforms.model, rt_inst_mask);
                }
            }
            // Refit dynamic skinned mesh BLASes when already built so RT tracks skeletal poses
            for (const auto& sd : skin_dispatches) {
                if (cs.rt_blas_built.find(sd.instance_mesh_id) != cs.rt_blas_built.end()) {
                    device_->RefitRayTracingBLAS(sd.instance_mesh_id);
                    rt_hash ^= 0x9E3779B97F4A7C15ULL;
                }
            }
            const bool tlas_needed = !device_->HasRayTracingTLAS()
                || new_blas_this_frame > 0u
                || !skin_dispatches.empty()
                || (sorted_draws.size() <= 64u && cs.last_rt_hash != rt_hash)
                || ((cs.frame_counter % 240u) == 0u && cs.last_rt_hash != rt_hash);
            if (!rt_instances.empty() && tlas_needed) {
                if (device_->BuildRayTracingTLAS(rt_instances)) {
                    cs.last_rt_hash = rt_hash;
                    cs.last_rt_tlas_instances = static_cast<uint32_t>(rt_instances.size());
                }
            }
            cs.rt_stats.blas_built_total = static_cast<uint32_t>(cs.rt_blas_built.size());
            cs.rt_stats.blas_built_this_frame = new_blas_this_frame;
            cs.rt_stats.tlas_instances = static_cast<uint32_t>(rt_instances.size());
            cs.rt_stats.rt_active = device_->HasRayTracingTLAS() && !rt_instances.empty();
        }
        if (profile_frame1) pf_blas_ms += (FPlatformTime::Seconds() - t_bl0) * 1000.0;
    }

    // 5. Upload live Material Parameter Collection (MPC) uniform snapshot & Runtime Virtual Texture (RVT) before executing the AAA Render Frame
    {
        GpuMpcUniforms mpc_u{};
        MaterialParameterCollectionRegistry::Get().BuildGpuUniformSnapshot(mpc_u.slots);
        device_->UploadMpcUniforms(mpc_u);

        // Live GPU Runtime Virtual Texturing (RVT): fast-skip when scene has zero RVT materials or landscapes/dynamic meshes
        const bool any_rvt_material = any_rvt_proc_prim || any_custom_shader_draw;
        float rvt_min_x = 1e9f, rvt_min_y = 1e9f, rvt_max_x = -1e9f, rvt_max_y = -1e9f;
        const uint64_t rvt_hash = rvt_proc_hash;
        if (any_rvt_material) {
            for (const auto& d : sorted_draws) {
                if (d.translucent) continue;
                const float cx = d.bound_origin[0];
                const float cy = d.bound_origin[1];
                const float r = std::max(d.bound_radius, 50.f);
                rvt_min_x = std::min(rvt_min_x, cx - r);
                rvt_min_y = std::min(rvt_min_y, cy - r);
                rvt_max_x = std::max(rvt_max_x, cx + r);
                rvt_max_y = std::max(rvt_max_y, cy + r);
            }
        }
        if (any_rvt_material && rvt_max_x > rvt_min_x) {
            const uint32_t kTiles = 8u;
            const uint32_t kTilePx = 64u;
            const uint32_t kVRes = kTiles * kTilePx;
            const bool need_rebuild = (cs.rvt_world_id != world->ObjectId || cs.rvt_scene_hash != rvt_hash || cs.rvt_id.IsNil());
            if (need_rebuild) {
                cs.rvt_pool.Clear();
                cs.rvt_id = cs.rvt_pool.RegisterVirtualTexture(kVRes, kVRes, true);
                cs.rvt_world_id = world->ObjectId;
                cs.rvt_scene_hash = rvt_hash;
                cs.rvt_stats = {};

                const float w_sx = std::max(rvt_max_x - rvt_min_x, 500.f);
                const float w_sy = std::max(rvt_max_y - rvt_min_y, 500.f);
                cs.rvt_uniforms.world_min_inv_size[0] = rvt_min_x;
                cs.rvt_uniforms.world_min_inv_size[1] = rvt_min_y;
                cs.rvt_uniforms.world_min_inv_size[2] = 1.0f / w_sx;
                cs.rvt_uniforms.world_min_inv_size[3] = 1.0f / w_sy;
                cs.rvt_uniforms.dims_enabled[0] = kTiles;
                cs.rvt_uniforms.dims_enabled[1] = kTiles;
                cs.rvt_uniforms.dims_enabled[2] = kTiles;
                cs.rvt_uniforms.dims_enabled[3] = 1u;

                // Build genuine top-down scene RVT rasterization grid from real world Landscape, DynamicMesh, StaticMesh & Decals
                const uint32_t G = RendererCacheState::kRvtSceneGrid;
                cs.rvt_scene_grid.assign(static_cast<size_t>(G * G), RendererCacheState::SceneRvtCell{});
                cs.rvt_decals.clear();

                auto splatWorldSample = [&](float wx, float wy, float wz, float r, float g, float b) {
                    const float u = (wx - rvt_min_x) / w_sx;
                    const float v = (wy - rvt_min_y) / w_sy;
                    if (u < 0.f || u > 1.f || v < 0.f || v > 1.f) return;
                    const uint32_t gx = std::min(static_cast<uint32_t>(u * static_cast<float>(G)), G - 1u);
                    const uint32_t gy = std::min(static_cast<uint32_t>(v * static_cast<float>(G)), G - 1u);
                    auto& cell = cs.rvt_scene_grid[static_cast<size_t>(gy * G + gx)];
                    if (cell.weight <= 0.f || wz >= cell.max_z - 5.f) {
                        if (wz > cell.max_z + 5.f) {
                            cell.r = r; cell.g = g; cell.b = b; cell.weight = 1.f; cell.max_z = wz;
                        } else {
                            cell.r = (cell.r * cell.weight + r) / (cell.weight + 1.f);
                            cell.g = (cell.g * cell.weight + g) / (cell.weight + 1.f);
                            cell.b = (cell.b * cell.weight + b) / (cell.weight + 1.f);
                            cell.weight += 1.f;
                            cell.max_z = std::max(cell.max_z, wz);
                        }
                    }
                };

                for (UPrimitiveComponent* pc : world->PrimitiveComponents) {
                    if (!pc || !pc->bVisible) continue;
                    const FTransform xf = pc->GetComponentTransform();
                    if (auto* lc = Cast<ULandscapeComponent>(pc)) {
                        FLinearColor base_c(0.28f, 0.45f, 0.20f, 1.f);
                        if (auto* m = lc->GetMaterial(0)) base_c = m->GetEffectiveBaseColorTint();
                        const int32 sx = std::max(1, lc->GetSizeX());
                        const int32 sy = std::max(1, lc->GetSizeY());
                        const double sp = std::max(10.0, lc->GetGridSpacingCm());
                        const int32 step_x = std::max(1, sx / 64);
                        const int32 step_y = std::max(1, sy / 64);
                        for (int32 iy = 0; iy < sy; iy += step_y) {
                            for (int32 ix = 0; ix < sx; ix += step_x) {
                                const FVector lp(static_cast<double>(ix) * sp, static_cast<double>(iy) * sp, 0.0);
                                const FVector wp0 = xf.TransformPosition(lp);
                                const double h = lc->SampleHeightAtWorld(wp0.X, wp0.Y);
                                const float elev = std::clamp(static_cast<float>(h) * 0.002f, -0.2f, 0.4f);
                                splatWorldSample(static_cast<float>(wp0.X), static_cast<float>(wp0.Y), static_cast<float>(h),
                                                 std::clamp(base_c.R + elev * 0.35f, 0.02f, 1.f),
                                                 std::clamp(base_c.G + elev * 0.15f, 0.02f, 1.f),
                                                 std::clamp(base_c.B + elev * 0.25f, 0.02f, 1.f));
                            }
                        }
                    } else if (auto* dm = Cast<UVioDynamicMeshComponent>(pc)) {
                        FLinearColor base_c(0.32f, 0.48f, 0.22f, 1.f);
                        if (auto* m = dm->GetMaterial(0)) base_c = m->GetEffectiveBaseColorTint();
                        const int32 nv = dm->Positions.Num();
                        const int32 step = std::max(1, nv / 4096);
                        for (int32 vi = 0; vi < nv; vi += step) {
                            const FVector wp = xf.TransformPosition(dm->Positions[vi]);
                            float cr = base_c.R, cg = base_c.G, cb = base_c.B;
                            if (dm->Colors.IsValidIndex(vi)) {
                                cr *= static_cast<float>(dm->Colors[vi].R) / 255.f;
                                cg *= static_cast<float>(dm->Colors[vi].G) / 255.f;
                                cb *= static_cast<float>(dm->Colors[vi].B) / 255.f;
                            }
                            splatWorldSample(static_cast<float>(wp.X), static_cast<float>(wp.Y), static_cast<float>(wp.Z), cr, cg, cb);
                        }
                    } else if (auto* dec = Cast<UDecalComponent>(pc)) {
                        FLinearColor dc(0.65f, 0.35f, 0.20f, 0.85f);
                        if (auto* m = dec->GetDecalMaterial()) dc = m->GetEffectiveBaseColorTint();
                        const FVector loc = xf.GetLocation();
                        const FVector ext = dec->DecalSize * xf.GetScale3D();
                        RendererCacheState::SceneRvtDecalStamp st{};
                        st.cx = static_cast<float>(loc.X);
                        st.cy = static_cast<float>(loc.Y);
                        st.inv_rx = 1.0f / std::max(static_cast<float>(std::fabs(ext.X)), 10.f);
                        st.inv_ry = 1.0f / std::max(static_cast<float>(std::fabs(ext.Y)), 10.f);
                        st.r = dc.R; st.g = dc.G; st.b = dc.B; st.alpha = std::clamp(dc.A, 0.1f, 1.f);
                        cs.rvt_decals.push_back(st);
                    }
                }
                // Fill any sparse cells from draws (ground static meshes / terrain actors)
                for (const auto& d : sorted_draws) {
                    const float cx = d.uniforms.model.m[12];
                    const float cy = d.uniforms.model.m[13];
                    const float cz = d.uniforms.model.m[14];
                    const float rad = std::clamp(d.bound_radius, 40.f, 800.f);
                    for (int sy = -1; sy <= 1; ++sy) {
                        for (int sx = -1; sx <= 1; ++sx) {
                            splatWorldSample(cx + sx * rad * 0.45f, cy + sy * rad * 0.45f, cz,
                                             d.uniforms.base_color[0], d.uniforms.base_color[1], d.uniforms.base_color[2]);
                        }
                    }
                }
            }

            // Genuine scene RVT pixel evaluator (bilinearly samples rasterized scene terrain/meshes + projects decals!)
            const float u_min_x = cs.rvt_uniforms.world_min_inv_size[0];
            const float u_min_y = cs.rvt_uniforms.world_min_inv_size[1];
            const float u_span_x = 1.0f / std::max(cs.rvt_uniforms.world_min_inv_size[2], 1e-6f);
            const float u_span_y = 1.0f / std::max(cs.rvt_uniforms.world_min_inv_size[3], 1e-6f);
            const uint32_t G = RendererCacheState::kRvtSceneGrid;
            auto bakeSceneRvtPixel = [&](float u, float v) -> FLinearColor {
                const float wx = u_min_x + u * u_span_x;
                const float wy = u_min_y + v * u_span_y;
                const float fx = std::clamp(u * static_cast<float>(G - 1u), 0.f, static_cast<float>(G - 1u));
                const float fy = std::clamp(v * static_cast<float>(G - 1u), 0.f, static_cast<float>(G - 1u));
                const uint32_t x0 = static_cast<uint32_t>(fx);
                const uint32_t y0 = static_cast<uint32_t>(fy);
                const uint32_t x1 = std::min(x0 + 1u, G - 1u);
                const uint32_t y1 = std::min(y0 + 1u, G - 1u);
                const float tx = fx - static_cast<float>(x0);
                const float ty = fy - static_cast<float>(y0);
                auto fetch = [&](uint32_t ix, uint32_t iy) -> FLinearColor {
                    const auto& c = cs.rvt_scene_grid[static_cast<size_t>(iy * G + ix)];
                    if (c.weight > 0.f) return FLinearColor(c.r, c.g, c.b, 1.f);
                    // Nearest-neighbor search within 2 cells so unhit border pixels inherit real scene albedo
                    for (int dy = -2; dy <= 2; ++dy) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            int nx = static_cast<int>(ix) + dx, ny = static_cast<int>(iy) + dy;
                            if (nx >= 0 && nx < static_cast<int>(G) && ny >= 0 && ny < static_cast<int>(G)) {
                                const auto& nc = cs.rvt_scene_grid[static_cast<size_t>(ny * static_cast<int>(G) + nx)];
                                if (nc.weight > 0.f) return FLinearColor(nc.r, nc.g, nc.b, 1.f);
                            }
                        }
                    }
                    return FLinearColor(0.24f, 0.38f, 0.18f, 1.f);
                };
                FLinearColor c00 = fetch(x0, y0), c10 = fetch(x1, y0), c01 = fetch(x0, y1), c11 = fetch(x1, y1);
                float r = (c00.R * (1.f - tx) + c10.R * tx) * (1.f - ty) + (c01.R * (1.f - tx) + c11.R * tx) * ty;
                float g = (c00.G * (1.f - tx) + c10.G * tx) * (1.f - ty) + (c01.G * (1.f - tx) + c11.G * tx) * ty;
                float b = (c00.B * (1.f - tx) + c10.B * tx) * (1.f - ty) + (c01.B * (1.f - tx) + c11.B * tx) * ty;
                for (const auto& dec : cs.rvt_decals) {
                    const float dx = (wx - dec.cx) * dec.inv_rx;
                    const float dy = (wy - dec.cy) * dec.inv_ry;
                    if (std::fabs(dx) <= 1.f && std::fabs(dy) <= 1.f) {
                        const float edge = std::clamp(1.f - std::max(std::fabs(dx), std::fabs(dy)), 0.f, 1.f);
                        const float a = std::clamp(dec.alpha * std::min(edge * 4.f, 1.f), 0.f, 1.f);
                        r = r * (1.f - a) + dec.r * a;
                        g = g * (1.f - a) + dec.g * a;
                        b = b * (1.f - a) + dec.b * a;
                    }
                }
                return FLinearColor(std::clamp(r, 0.f, 1.f), std::clamp(g, 0.f, 1.f), std::clamp(b, 0.f, 1.f), 1.f);
            };

            // Consume real GPU tile-feedback requests from previous frame's rvt_feedback_kernel!
            std::vector<GpuVtFeedbackEntry> gpu_fb;
            device_->ConsumeVirtualTextureFeedback(gpu_fb);
            cs.rvt_stats.gpu_feedback_entries = static_cast<uint32_t>(gpu_fb.size());
            for (const auto& fe : gpu_fb) {
                cs.rvt_pool.RequestTile(cs.rvt_id, 0u, std::min(fe.tile_x, kTiles - 1u), std::min(fe.tile_y, kTiles - 1u), cs.frame_counter);
                cs.rvt_stats.tiles_requested++;
            }
            if (need_rebuild) {
                // Seed initial visible center ring (4x4) on first frame so GPU feedback immediately refines outer tiles on demand!
                for (uint32_t ty = 2u; ty < 6u; ++ty) {
                    for (uint32_t tx = 2u; tx < 6u; ++tx) {
                        cs.rvt_pool.RequestTile(cs.rvt_id, 0u, tx, ty, cs.frame_counter);
                    }
                }
            }

            uint32_t baked_this_frame = 0u;
            const auto pending = cs.rvt_pool.ConsumePendingRequests(24u);
            for (const auto& req : pending) {
                if (req.vt_id != cs.rvt_id) continue;
                if (cs.rvt_pool.BakeRuntimeVirtualTile(cs.rvt_id, 0u, req.tile_x, req.tile_y, cs.frame_counter, bakeSceneRvtPixel)) {
                    ++baked_this_frame;
                    cs.rvt_stats.tiles_baked++;
                }
            }

            if (need_rebuild || baked_this_frame > 0u) {
                const std::vector<uint32_t> pt = cs.rvt_pool.GetPageTableCopy(cs.rvt_id, 0u);
                const std::vector<uint8_t>& atlas = cs.rvt_pool.GetPhysicalAtlasRGBA8();
                if (!pt.empty() && !atlas.empty()) {
                    device_->UploadRuntimeVirtualTexture(
                        pt.data(), kTiles, kTiles,
                        atlas.data(), cs.rvt_pool.PhysicalAtlasWidth(), cs.rvt_pool.PhysicalAtlasHeight(),
                        cs.rvt_uniforms);
                }
            }
            const auto vts = cs.rvt_pool.GetStats();
            cs.rvt_stats.tiles_resident = vts.used_physical_tiles;
            cs.rvt_stats.tiles_evicted = static_cast<uint32_t>(vts.eviction_count);
        }
    }

    // Execute Full Hybrid AAA Render Frame (Skinning + 3-Cascade CSM + HDR MRT + Decals + GTAO + VioGI + Hardware RT + Froxel Fog + Bloom + VioTAA/MetalFX + HUD)
    device_->SetVisibilityBufferEnabled(cv.vio_visbuf.Enabled(0));
    cs.prev_frame_tris = total_tris;
    const double t_aaa0 = profile_frame1 ? FPlatformTime::Seconds() : 0.0;
    bool ok = device_->RenderFrameAAA(frame, skin_dispatches, sorted_draws, decals, hud_quads, drawable_layer);
    if (profile_frame1) {
        pf_aaa_ms = (FPlatformTime::Seconds() - t_aaa0) * 1000.0;
        const uint64_t freed_bytes = TrimCpuStagingMemory(world);
        const double pf_total = (FPlatformTime::Seconds() - t0) * 1000.0;
        char pbuf[512];
        std::snprintf(pbuf, sizeof(pbuf),
            "Frame1 Profile: total=%.1fms tex=%.1fms(ddc_hit=%u,miss=%u) mat=%.1fms(n=%u,async=%zu) proc=%.1fms static=%.1fms skin=%.1fms blas=%.1fms aaa=%.1fms trim=%.2fMB",
            pf_total, pf_tex_ms, pf_tex_hits, pf_tex_misses, pf_mat_ms, pf_mat_compiled,
            PendingAsyncShaderCount(),
            pf_proc_ms, pf_static_ms, pf_skin_ms, pf_blas_ms, pf_aaa_ms,
            static_cast<double>(freed_bytes) / (1024.0 * 1024.0));
        Telemetry::Get().EmitLog("LogOooPerf", LogSeverity::Display, pbuf);
    }
    LaunchQueuedAsyncShaders(cs, device_.get());
    cs.prev_view_proj = frame.view_proj;
    cs.prev_proj = proj;
    cs.prev_cam_pos = cam_pos;
    cs.prev_cam_rot = cam_rot;
    cs.prev_cam_quat = cam_q_norm;
    cs.has_prev_vp = true;

    // 5b. Phase 4B: Demand-driven GPU mip-residency streaming (deduplicated per-frame demand + touch -> ~15x fewer mutex locks & log2 calls)
    {
        const bool mip_streaming_on = cv.mip_streaming.Enabled(1);
        const int mip_bias = std::clamp(cv.mip_bias.GetInt(0), -4, 6);
        const uint32_t max_uploads = static_cast<uint32_t>(std::clamp(cv.stream_max_uploads.GetInt(8), 0, 64));
        const float proj_y_scale = std::max(std::fabs(proj.m[5]) * 0.5f * static_cast<float>(height_), 1.0f);

        if (mip_streaming_on) {
            for (const auto& item : sorted_draws) {
                if (item.shadow_only) continue;
                const float r = std::max(item.bound_radius, 50.0f);
                const float dx = item.bound_origin[0] - static_cast<float>(cam_pos.X);
                const float dy = item.bound_origin[1] - static_cast<float>(cam_pos.Y);
                const float dz = item.bound_origin[2] - static_cast<float>(cam_pos.Z);
                const float center_dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                const float dist = std::max(center_dist - r, 1.0f);
                const float inv_cd = 1.0f / std::max(center_dist, 1e-4f);
                const float cos_ang = (dx * static_cast<float>(cam_fwd.X) +
                                       dy * static_cast<float>(cam_fwd.Y) +
                                       dz * static_cast<float>(cam_fwd.Z)) * inv_cd;
                const float projected_px = (2.0f * r * proj_y_scale) / dist;
                const float prio = FVioTextureStreamingPool::ComputeViewConePriority(dist, cos_ang, r);
                cs.frame_tex_demands.RecordDemand(item.texture_id, projected_px, prio);
                cs.frame_tex_demands.RecordDemand(item.normal_texture_id, projected_px, prio);
                cs.frame_tex_demands.RecordDemand(item.roughness_texture_id, projected_px, prio);
                if (item.custom_shader_id.IsValid()) {
                    for (uint32_t ci = 0u; ci < RenderDrawItem::kMaxCustomMaterialTextures; ++ci) {
                        cs.frame_tex_demands.RecordDemand(item.custom_texture_ids[ci], projected_px, prio);
                    }
                }
            }
        }

        // Flush deduplicated per-frame touches & demands (1 call per unique texture instead of 1 per draw*slot)
        for (const uint32_t slot_idx : cs.frame_tex_demands.ActiveIndices()) {
            const auto& e = cs.frame_tex_demands.EntryAt(slot_idx);
            if (mip_streaming_on && e.has_demand) {
                auto mit = cs.tex_stream_assets.find(e.id);
                if (mit != cs.tex_stream_assets.end()) {
                    const auto& m = mit->second;
                    const int desired_mip = FVioTextureStreamingPool::ComputeDesiredTopMipFromScreenSize(
                        e.max_projected_px, m.full_w, m.full_h, m.full_mips, mip_bias);
                    cs.streaming_pool.RecordTextureDemand(e.id, desired_mip, e.max_prio, cs.frame_counter);
                    continue;
                }
            }
            if (e.touched) {
                cs.streaming_pool.TouchTexture(e.id, cs.frame_counter);
            }
        }

        auto& evicted_ids = cs.scratch_evicted_ids;
        evicted_ids.clear();
        auto& trimmed_ids = cs.scratch_trimmed_ids;
        trimmed_ids.clear();
        cs.streaming_pool.EnforceBudgetWithMipTrimming(
            device_.get(), cs.frame_counter, mip_streaming_on, 8u, &evicted_ids, &trimmed_ids);
        for (const Uuid7& eid : evicted_ids) {
            auto mit = cs.tex_stream_assets.find(eid);
            if (mit != cs.tex_stream_assets.end()) {
                if (auto* t = Cast<UTexture2D>(ObjectRegistry::Get().FindObjectById(mit->second.obj_id))) {
                    if (t->GpuTextureId == eid) t->GpuTextureId = Uuid7::Nil();
                }
                cs.tex_stream_assets.erase(mit);
            }
        }

        // Smooth bounded mip promotions when trimmed textures move closer to camera and fit inside budget
        // (skipped on frames where trimming actively occurred to prevent same-frame trim<->promote thrash)
        if (mip_streaming_on && max_uploads > 0u && trimmed_ids.empty()) {
            const auto st_now = cs.streaming_pool.GetStats();
            if (st_now.trimmed_texture_count > 0u) {
                auto& promos = cs.scratch_promos;
                promos.clear();
                cs.streaming_pool.PlanMipPromotions(cs.frame_counter, max_uploads, promos);
                for (const auto& req : promos) {
                    auto mit = cs.tex_stream_assets.find(req.texture_id);
                    if (mit == cs.tex_stream_assets.end()) {
                        cs.streaming_pool.MarkTexturePromotable(req.texture_id, false);
                        continue;
                    }
                    const auto& meta = mit->second;
                    bool promoted = false;
                    uint64_t new_gpu_bytes = 0u;
                    int new_w = std::max(1, meta.full_w >> req.target_top_mip);
                    int new_h = std::max(1, meta.full_h >> req.target_top_mip);
                    int new_mips = std::max(1, meta.full_mips - req.target_top_mip);

                    // 1. Fast path: promote sliced compressed mip tail directly from DDC ("TBC1")
                    if (!meta.ddc_tex_key.empty() && DerivedDataCache::Get().IsEnabled()) {
                        std::vector<uint8_t> blob;
                        if (DerivedDataCache::Get().Get(meta.ddc_tex_key, blob) && blob.size() >= 20u) {
                            uint32_t hdr[5]{};
                            std::memcpy(hdr, blob.data(), sizeof(hdr));
                            if (hdr[0] == 0x54424331u && hdr[4] > 0u && hdr[4] <= 16u) {
                                const ECompressedTexFormat fmt = static_cast<ECompressedTexFormat>(hdr[3]);
                                std::vector<CompressedMipLevel> sliced;
                                size_t off = 20u;
                                bool ok_p = true;
                                for (uint32_t mi = 0u; ok_p && mi < hdr[4]; ++mi) {
                                    if (off + 12u > blob.size()) { ok_p = false; break; }
                                    uint32_t mhdr[3]{};
                                    std::memcpy(mhdr, blob.data() + off, sizeof(mhdr));
                                    off += 12u;
                                    if (off + mhdr[2] > blob.size()) { ok_p = false; break; }
                                    if (static_cast<int>(mi) >= req.target_top_mip) {
                                        CompressedMipLevel ml;
                                        ml.width = static_cast<int>(mhdr[0]);
                                        ml.height = static_cast<int>(mhdr[1]);
                                        ml.data.assign(blob.begin() + static_cast<std::ptrdiff_t>(off),
                                                       blob.begin() + static_cast<std::ptrdiff_t>(off + mhdr[2]));
                                        new_gpu_bytes += mhdr[2];
                                        sliced.push_back(std::move(ml));
                                    }
                                    off += mhdr[2];
                                }
                                if (ok_p && !sliced.empty()) {
                                    new_w = sliced[0].width;
                                    new_h = sliced[0].height;
                                    new_mips = static_cast<int>(sliced.size());
                                    promoted = device_->UploadTextureCompressedEx(
                                        req.texture_id, fmt, new_w, new_h, sliced, meta.is_srgb);
                                }
                            }
                        }
                    }

                    // 2. Fast path: promote sliced compressed mip tail from DDC ("tex_bc_v2")
                    if (!promoted && !meta.ddc_bc_v2_key.empty() && DerivedDataCache::Get().IsEnabled()) {
                        std::vector<uint8_t> blob;
                        if (DerivedDataCache::Get().Get(meta.ddc_bc_v2_key, blob) && blob.size() >= 4u) {
                            uint32_t nmips = 0u;
                            std::memcpy(&nmips, blob.data(), 4u);
                            size_t off = 4u;
                            bool ok_p = (nmips > 0u && nmips <= 16u);
                            std::vector<CompressedMipLevel> sliced;
                            new_gpu_bytes = 0u;
                            for (uint32_t mi = 0u; ok_p && mi < nmips; ++mi) {
                                if (off + 12u > blob.size()) { ok_p = false; break; }
                                uint32_t mw = 0u, mh = 0u, msz = 0u;
                                std::memcpy(&mw, blob.data() + off, 4u); off += 4u;
                                std::memcpy(&mh, blob.data() + off, 4u); off += 4u;
                                std::memcpy(&msz, blob.data() + off, 4u); off += 4u;
                                if (off + msz > blob.size()) { ok_p = false; break; }
                                if (static_cast<int>(mi) >= req.target_top_mip) {
                                    CompressedMipLevel ml;
                                    ml.width = static_cast<int>(mw);
                                    ml.height = static_cast<int>(mh);
                                    ml.data.assign(blob.begin() + static_cast<std::ptrdiff_t>(off),
                                                   blob.begin() + static_cast<std::ptrdiff_t>(off + msz));
                                    new_gpu_bytes += msz;
                                    sliced.push_back(std::move(ml));
                                }
                                off += msz;
                            }
                            if (ok_p && !sliced.empty()) {
                                new_w = sliced[0].width;
                                new_h = sliced[0].height;
                                new_mips = static_cast<int>(sliced.size());
                                promoted = device_->UploadTextureCompressedEx(
                                    req.texture_id, meta.compressed_fmt, new_w, new_h, sliced, meta.is_srgb);
                            }
                        }
                    }

                    // 3. Fallback: reload uncompressed source from disk if available (only when original wasn't compressed
                    // or DDC is unavailable, preserving accurate mip-chain byte accounting)
                    if (!promoted && !meta.source_disk_path.empty()) {
                        ParsedUAsset reload_p;
                        if (LoadUAssetFile(meta.source_disk_path, reload_p, true, nullptr) &&
                            reload_p.has_texture && !reload_p.texture.rgba8_pixels.empty()) {
                            if (device_->UploadTextureRGBA8Ex(req.texture_id, reload_p.texture.width,
                                                              reload_p.texture.height,
                                                              reload_p.texture.rgba8_pixels.data(),
                                                              meta.is_srgb)) {
                                const uint32_t res_m = std::max(1u, device_->GetTextureResidentMipCount(req.texture_id));
                                const uint64_t base_b = static_cast<uint64_t>(reload_p.texture.width) *
                                                        static_cast<uint64_t>(reload_p.texture.height) * 4ULL;
                                new_gpu_bytes = (res_m > 1u) ? (base_b * 4ULL / 3ULL) : base_b;
                                new_w = reload_p.texture.width;
                                new_h = reload_p.texture.height;
                                new_mips = static_cast<int>(res_m);
                                if (req.target_top_mip > 0) {
                                    uint64_t trimmed_bytes = 0u;
                                    if (device_->TrimTextureTopMips(req.texture_id,
                                                                    static_cast<uint32_t>(req.target_top_mip),
                                                                    &trimmed_bytes)) {
                                        new_gpu_bytes = trimmed_bytes;
                                        new_w = std::max(1, reload_p.texture.width >> req.target_top_mip);
                                        new_h = std::max(1, reload_p.texture.height >> req.target_top_mip);
                                        new_mips = static_cast<int>(std::max(1u, device_->GetTextureResidentMipCount(req.texture_id)));
                                    }
                                }
                                promoted = true;
                            }
                        }
                    }

                    if (promoted) {
                        cs.streaming_pool.NotifyTexturePromoted(
                            req.texture_id, req.target_top_mip, new_gpu_bytes,
                            new_w, new_h, new_mips, cs.frame_counter);
                    } else {
                        // Backing source unavailable/corrupt -> prevent infinite retry starvation of MaxUploadsPerFrame
                        cs.streaming_pool.MarkTexturePromotable(req.texture_id, false);
                    }
                }
            }
        }
    }
    if ((cs.frame_counter % 60u) == 0u && !cs.skinned_inst_ready.empty()) {
        std::vector<Uuid7> to_evict;
        for (const Uuid7& id : cs.skinned_inst_ready) {
            auto it = cs.skinned_last_used_frame.find(id);
            if (it == cs.skinned_last_used_frame.end() || cs.frame_counter - it->second > 120u) {
                to_evict.push_back(id);
            }
        }
        for (const Uuid7& id : to_evict) {
            device_->ReleaseMeshBuffer(id);
            cs.skinned_inst_ready.erase(id);
            cs.skinned_bound_asset.erase(id);
            cs.skinned_last_used_frame.erase(id);
        }
    }

    // 6. Fulfill any pending FScreenshotRequest
    bool screenshot_taken = false;
    while (FScreenshotRequest::HasPendingRequest()) {
        FString path = FScreenshotRequest::ConsumePendingRequest();
        if (!path.IsEmpty()) {
            bool saved = device_->SaveLastFramePNG(path.Std());
            screenshot_taken = true;
            Telemetry::Get().EmitEvent("screenshot",
                "{\"path\":\"" + Telemetry::EscapeJson(path.Std()) + "\",\"ok\":" + (saved ? "true" : "false") + "}");
        }
    }

    double t1 = FPlatformTime::Seconds();
    out_metrics.render_ms = (t1 - t0) * 1000.0;
    out_metrics.gpu_ms = device_->LastFrameGpuMs();
    if (out_metrics.gpu_ms > 0.0) {
        if (cs.rt_ema_reset_countdown > 0u) {
            cs.rt_ema_reset_countdown--;
            if (cs.rt_ema_reset_countdown == 0u) {
                cs.smoothed_gpu_ms = out_metrics.gpu_ms;
            }
        } else {
            cs.smoothed_gpu_ms = (cs.smoothed_gpu_ms > 0.0)
                ? (cs.smoothed_gpu_ms * 0.8 + out_metrics.gpu_ms * 0.2)
                : out_metrics.gpu_ms;
        }
    }
    cs.has_rendered_frame = true;
    {
        bool pass_ran = false;
        uint32_t actual_rt_w = 0u, actual_rt_h = 0u;
        device_->GetLastRayTracingPassInfo(pass_ran, actual_rt_w, actual_rt_h);
        cs.rt_stats.capabilities = rt_cap;
        cs.rt_stats.has_tlas = device_->HasRayTracingTLAS();
        cs.rt_stats.pass_enabled = pass_ran;
        cs.rt_stats.rt_active = pass_ran;
        cs.rt_stats.measured_gpu_ms = cs.smoothed_gpu_ms;
        cs.rt_stats.quality_transition_count = cs.rt_quality_ctrl.total_transitions;
        cs.rt_stats.auto_transition_count = cs.rt_quality_ctrl.auto_transitions;
        cs.rt_stats.grid_resize_count = cs.rt_quality_ctrl.grid_resize_transitions;
        cs.rt_stats.last_transition_reason = cs.rt_quality_ctrl.last_transition_reason;
        double next_rej_cost = 0.0;
        if (cs.rt_quality_ctrl.current_tier == ERayTracingQualityTier::Low &&
            cs.rt_quality_ctrl.tier_rejected[static_cast<uint8_t>(ERayTracingQualityTier::Medium)]) {
            next_rej_cost = cs.rt_quality_ctrl.rejected_tier_cost_ms[static_cast<uint8_t>(ERayTracingQualityTier::Medium)];
        } else if (cs.rt_quality_ctrl.current_tier == ERayTracingQualityTier::Medium &&
                   cs.rt_quality_ctrl.tier_rejected[static_cast<uint8_t>(ERayTracingQualityTier::High)]) {
            next_rej_cost = cs.rt_quality_ctrl.rejected_tier_cost_ms[static_cast<uint8_t>(ERayTracingQualityTier::High)];
        }
        cs.rt_stats.rejected_higher_tier_cost_ms = next_rej_cost;
        if (pass_ran) {
            cs.rt_stats.quality_tier = rt_budget.tier;
            cs.rt_stats.selection_reason = rt_budget.selection_reason;
            cs.rt_stats.resolution_divisor = rt_budget.resolution_divisor;
            cs.rt_stats.internal_width = (actual_rt_w > 0u) ? actual_rt_w : rt_budget.internal_width;
            cs.rt_stats.internal_height = (actual_rt_h > 0u) ? actual_rt_h : rt_budget.internal_height;
            cs.rt_stats.display_width = rt_budget_in.render_width;
            cs.rt_stats.display_height = rt_budget_in.render_height;
            cs.rt_stats.sky_visibility_rays_per_sample = rt_budget.sky_visibility_rays_per_sample;
            cs.rt_stats.short_ao_rays_per_sample = rt_budget.short_ao_rays_per_sample;
            cs.rt_stats.shadow_rays_per_pixel = rt_budget.shadow_rays_per_px;
            cs.rt_stats.reflection_rays_per_pixel = rt_budget.refl_rays_per_px;
            cs.rt_stats.max_reflection_bounces = rt_budget.max_reflection_bounces;
            cs.rt_stats.gi_candidates_per_pixel = rt_budget.gi_candidates_per_px;
            cs.rt_stats.secondary_visibility_rays_per_sample = rt_budget.secondary_visibility_rays_per_sample;
            cs.rt_stats.max_rays_per_internal_sample = rt_budget.max_rays_per_internal_sample;
            cs.rt_stats.max_rays_per_pixel = rt_budget.max_rays_per_pixel;
            const double disp_px = static_cast<double>(
                static_cast<uint64_t>(std::max(1u, cs.rt_stats.display_width)) *
                static_cast<uint64_t>(std::max(1u, cs.rt_stats.display_height)));
            const double rt_samples = static_cast<double>(
                static_cast<uint64_t>(cs.rt_stats.internal_width) *
                static_cast<uint64_t>(cs.rt_stats.internal_height));
            cs.rt_stats.max_rays_per_display_pixel_avg = (disp_px > 0.0)
                ? (static_cast<double>(cs.rt_stats.max_rays_per_internal_sample) * rt_samples / disp_px)
                : 0.0;
            cs.rt_stats.max_bounces = rt_budget.max_bounces;
            cs.rt_stats.multibounce_enabled = rt_budget.multibounce_enabled;
            cs.rt_stats.restir_enabled = rt_budget.restir_enabled;
            cs.rt_stats.denoise_enabled = rt_budget.denoise_enabled;
        } else {
            cs.rt_stats.quality_tier = ERayTracingQualityTier::Off;
            if (rt_budget.tier == ERayTracingQualityTier::Off) {
                cs.rt_stats.selection_reason = rt_budget.selection_reason;
            } else if (!cs.rt_stats.has_tlas) {
                cs.rt_stats.selection_reason = "no_live_tlas_geometry";
            } else {
                cs.rt_stats.selection_reason = "rt_pipeline_unavailable";
            }
            cs.rt_stats.resolution_divisor = 0u;
            cs.rt_stats.internal_width = 0u;
            cs.rt_stats.internal_height = 0u;
            cs.rt_stats.display_width = rt_budget_in.render_width;
            cs.rt_stats.display_height = rt_budget_in.render_height;
            cs.rt_stats.sky_visibility_rays_per_sample = 0u;
            cs.rt_stats.short_ao_rays_per_sample = 0u;
            cs.rt_stats.shadow_rays_per_pixel = 0u;
            cs.rt_stats.reflection_rays_per_pixel = 0u;
            cs.rt_stats.max_reflection_bounces = 0u;
            cs.rt_stats.gi_candidates_per_pixel = 0u;
            cs.rt_stats.secondary_visibility_rays_per_sample = 0u;
            cs.rt_stats.max_rays_per_internal_sample = 0u;
            cs.rt_stats.max_rays_per_pixel = 0u;
            cs.rt_stats.max_rays_per_display_pixel_avg = 0.0;
            cs.rt_stats.max_bounces = 0u;
            cs.rt_stats.multibounce_enabled = false;
            cs.rt_stats.restir_enabled = false;
            cs.rt_stats.denoise_enabled = false;
        }
        // Issue #158: Submission-time RT policy & effective tier snapshot (zero extra GPU sync/readback).
        last_submitted_rt_metadata_ = BuildCaptureRtMetadata(
            rt_budget,
            rt_mode,
            rt_quality_override,
            rt_budget_in.allow_multibounce,
            rt_cap,
            pass_ran,
            cs.rt_stats.has_tlas,
            actual_rt_w,
            actual_rt_h);
    }
    uint32_t visible_draws = 0;
    for (const auto& d : sorted_draws) {
        if (!d.shadow_only) ++visible_draws;
    }
    out_metrics.draw_calls = visible_draws;
    out_metrics.draws_culled = draws_culled;
    out_metrics.triangles = total_tris;
    out_metrics.skinned_meshes = skinned_cnt;
    out_metrics.skinned_culled = skinned_culled;
    out_metrics.raycasts = static_cast<uint32_t>(world->RaycastCountThisFrame);
    out_metrics.overlaps = static_cast<uint32_t>(world->OverlapCountThisFrame);
    // Issue #157: Refresh OS RSS syscall & VRAM walk on frame 1, every 15 frames (aligning with 30-frame JSON telemetry), and capture frames.
    if (profile_frame1 || cs.cached_rss_mb <= 0.0 || screenshot_taken || ((cs.frame_counter - 1u) % 15u) == 0u) {
        cs.cached_rss_mb = GetProcessRSSMB();
        cs.cached_gpu_mb = static_cast<double>(device_->AllocatedGpuBytes()) / (1024.0 * 1024.0);
    }
    out_metrics.rss_mb = cs.cached_rss_mb;
    out_metrics.gpu_mb = cs.cached_gpu_mb;
    {
        auto& tel = Telemetry::Get();
        tel.RecordTraceCounter("RSS_MB", out_metrics.rss_mb);
        tel.RecordTraceCounter("GPU_MB", out_metrics.gpu_mb);
        uint64_t gpu_cursor_us = tel.TraceNowUs();
        const auto passes = device_->LastPassTimings();
        auto passDurMs = [](const PassTimingEntry& pt) -> double {
            if (pt.has_measured_gpu) return pt.gpu_ms;
            if (pt.has_estimated_gpu) return pt.estimated_gpu_ms;
            return pt.cpu_ms;
        };
        uint64_t total_pass_us = 0;
        for (const auto& pt : passes) {
            total_pass_us += static_cast<uint64_t>(std::max(0.0, passDurMs(pt)) * 1000.0);
        }
        uint64_t start_cursor = (gpu_cursor_us > total_pass_us) ? (gpu_cursor_us - total_pass_us) : 0ULL;
        for (const auto& pt : passes) {
            uint64_t dur = static_cast<uint64_t>(std::max(1.0, passDurMs(pt) * 1000.0));
            tel.RecordTraceSpan(pt.name.c_str(), "gpu_pass", start_cursor, dur, 2u);
            start_cursor += dur;
        }
    }
    if (ok) {
        ++frame_id_;
    }
    if (ok && !view_extensions_.empty()) {
        auto active_exts = view_extensions_;
        for (const auto& ext : active_exts) {
            if (ext) ext->OnPostRenderView(view_hook_ctx);
        }
    }
    return ok;
}

bool Renderer::SaveScreenshotPNG(const std::string& path) {
    return device_ && device_->SaveLastFramePNG(path);
}

bool Renderer::ReadbackRGBA8(std::vector<uint8_t>& out_rgba, int& out_w, int& out_h) {
    return device_ && device_->ReadbackColorRGBA8(out_rgba, out_w, out_h);
}

bool Renderer::ReadbackRGBA8Timed(std::vector<uint8_t>& out_rgba, int& out_w, int& out_h,
                                  double& out_wait_ms, double& out_readback_ms) {
    out_wait_ms = 0.0;
    out_readback_ms = 0.0;
    return device_ && device_->ReadbackColorRGBA8Timed(out_rgba, out_w, out_h, out_wait_ms, out_readback_ms);
}

bool FVioViewHookContext::ReadSceneDepthBuffer(FVioSceneDepthSnapshot& out_depth) const {
    return renderer ? renderer->ReadSceneDepthBuffer(out_depth) : false;
}

void Renderer::RegisterViewExtension(const std::shared_ptr<IVioViewExtension>& extension) {
    if (!extension) return;
    for (const auto& existing : view_extensions_) {
        if (existing.get() == extension.get()) return;
    }
    view_extensions_.push_back(extension);
}

void Renderer::UnregisterViewExtension(const IVioViewExtension* extension) {
    if (!extension) return;
    view_extensions_.erase(
        std::remove_if(view_extensions_.begin(), view_extensions_.end(),
                       [extension](const std::shared_ptr<IVioViewExtension>& e) {
                           return !e || e.get() == extension;
                       }),
        view_extensions_.end());
}

void Renderer::SubmitCustomSkinnedGeometry(FVioCustomSkinnedGeometryInput input) {
    pending_custom_skinned_inputs_.push_back(std::move(input));
}

void Renderer::ClearPendingCustomSkinnedGeometry() {
    pending_custom_skinned_inputs_.clear();
}

bool Renderer::SupportsSceneDepthReadback() const {
    return device_ && device_->SupportsSceneDepthReadback();
}

bool Renderer::SupportsCustomSkinnedGeometry() const {
    return device_ != nullptr;
}

bool Renderer::SupportsNativeViewExtensions() const {
    return SupportsSceneDepthReadback() && SupportsCustomSkinnedGeometry();
}

bool Renderer::ReadSceneDepthBuffer(FVioSceneDepthSnapshot& out_depth) const {
    out_depth = FVioSceneDepthSnapshot{};
    if (!device_ || !device_->SupportsSceneDepthReadback()) return false;
    std::vector<float> ndc;
    int w = 0, h = 0;
    if (!device_->ReadbackSceneDepthR32F(ndc, w, h) || w <= 0 || h <= 0) return false;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (ndc.size() != n) return false;
    out_depth.width = w;
    out_depth.height = h;
    out_depth.near_clip_cm = last_near_clip_cm_;
    out_depth.far_clip_cm = last_far_clip_cm_;
    out_depth.ndc_depth = std::move(ndc);
    out_depth.linear_cm.resize(n);
    const double near_z = static_cast<double>(last_near_clip_cm_);
    const double far_z = static_cast<double>(last_far_clip_cm_);
    const double span = far_z - near_z;
    for (size_t i = 0; i < n; ++i) {
        const float d = out_depth.ndc_depth[i];
        const double denom = far_z - static_cast<double>(d) * span;
        if (!std::isfinite(d) || d >= 0.999999f || denom <= 1e-6) {
            out_depth.linear_cm[i] = last_far_clip_cm_;
        } else {
            out_depth.linear_cm[i] = static_cast<float>((near_z * far_z) / denom);
        }
    }
    return true;
}

bool Renderer::CompileMaterialGraph(UMaterialInterface* mat) {
    if (!device_ || !mat) return false;

    // Walk parent chain (root -> child) to locate ExpressionGraph and collect effective overrides
    std::vector<const UMaterialInterface*> chain;
    for (const UMaterialInterface* cur = mat; cur && chain.size() < 16u; cur = cur->ParentMaterial) {
        chain.push_back(cur);
    }
    const UMaterialGraph* root_graph = nullptr;
    for (const UMaterialInterface* m : chain) {
        if (m->ExpressionGraph) {
            root_graph = m->ExpressionGraph.get();
            break;
        }
    }
    if (!root_graph) return false;

    std::unordered_map<std::string, float> scalar_overrides;
    std::unordered_map<std::string, std::array<float, 4>> vector_overrides;
    std::unordered_map<std::string, bool> static_switch_overrides;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        for (const auto& kv : (*it)->ScalarParameters) {
            scalar_overrides[kv.Key.ToString().Std()] = kv.Value;
        }
        for (const auto& kv : (*it)->VectorParameters) {
            vector_overrides[kv.Key.ToString().Std()] = {kv.Value.R, kv.Value.G, kv.Value.B, kv.Value.A};
        }
        for (const auto& kv : (*it)->StaticSwitchParameters) {
            static_switch_overrides[kv.Key.ToString().Std()] = kv.Value;
        }
    }

    const auto* sw_ptr = static_switch_overrides.empty() ? nullptr : &static_switch_overrides;
    FCompiledMaterialShader compiled;
    if (device_->BackendType() == RHIBackendType::DirectX12) {
        compiled = ::ooo::CompileMaterialGraphFullPbrHlsl(*root_graph, nullptr, nullptr, sw_ptr);
    } else if (device_->BackendType() == RHIBackendType::Vulkan) {
        compiled = ::ooo::CompileMaterialGraphFullPbrGlsl(*root_graph, nullptr, nullptr, sw_ptr);
    } else {
        // Compile master graph once with parameterized buffer(11) overrides; static-switch instances get dedicated PSOs!
        compiled = ::ooo::CompileMaterialGraphFullPbrMsl(*root_graph, nullptr, nullptr, sw_ptr);
    }
    if (!compiled.ok) return false;
    bool translucent = (mat->GetEffectiveBlendMode() == BLEND_Translucent);
    const Uuid7 shader_id = mat->ObjectId.IsValid() ? mat->ObjectId : root_graph->graph_id;
    if (!device_->CompileCustomMaterialShader(shader_id, compiled.source, translucent)) {
        return false;
    }
    mat->CustomShaderId = shader_id;
    mat->CustomTextureSlots.clear();
    for (const auto& sl : compiled.texture_slots) {
        mat->CustomTextureSlots.emplace_back(sl.param_name, sl.default_texture_path);
    }
    mat->CustomParamSlots.clear();
    for (const auto& ps : compiled.param_slots) {
        UMaterialInterface::FCustomMatParamSlotDesc d;
        d.Name = ps.original_name;
        d.Slot = ps.slot_index;
        d.bIsVector = ps.is_vector;
        std::memcpy(d.Defaults, ps.default_vals, sizeof(d.Defaults));
        mat->CustomParamSlots.push_back(std::move(d));
    }
    return true;
}

uint32_t Renderer::PrewarmWorldMaterials(UWorld* world, bool allow_async_req) {
    if (!device_ || !world) return 0u;
    std::vector<UMaterialInterface*> candidates;
    std::unordered_set<Uuid7> seen;
    auto& cs = CacheState();
    auto consider = [&](UMaterialInterface* mat) {
        if (!mat || mat->GetEffectiveCustomShaderId().IsValid()) return;
        if (cs.failed_custom_shaders.count(mat->ObjectId)) return;
        UMaterialInterface* root_m = mat;
        while (root_m && !root_m->ExpressionGraph) root_m = root_m->ParentMaterial;
        if (!root_m || !root_m->ExpressionGraph) return;
        if (cs.failed_custom_shaders.count(root_m->ObjectId)) return;
        if (root_m->ExpressionGraph->BaseColor.IsNil() && root_m->ExpressionGraph->WorldPositionOffset.IsNil()) return;
        if (mat->GetEffectiveUseVertexColor() || mat->GetEffectiveIsDetailModulator()) return;
        UMaterialInterface* target = (mat->GetEffectiveBlendMode() == root_m->GetEffectiveBlendMode() &&
                                      !mat->HasStaticSwitchOverrides()) ? root_m : mat;
        {
            std::lock_guard<std::mutex> lk(cs.async_shader_mu);
            if (cs.in_flight_custom_shaders.count(target->ObjectId) > 0u) return;
        }
        if (!seen.insert(target->ObjectId).second) return;
        if (ShouldCompileCustomMaterialGraph(*root_m->ExpressionGraph)) candidates.push_back(target);
    };

    for (UPrimitiveComponent* pc : world->PrimitiveComponents) {
        if (!pc) continue;
        for (int32 i = 0; i < pc->GetNumMaterials(); ++i) {
            consider(pc->GetMaterial(i));
        }
        if (pc->PrimitiveKind == EPrimitiveKind::StaticMesh) {
            auto* smc = static_cast<UStaticMeshComponent*>(pc);
            if (smc->StaticMesh) {
                for (UMaterialInterface* m : smc->StaticMesh->StaticMaterials) consider(m);
            }
        }
    }
    if (candidates.empty()) return 0u;

    struct PrewarmEntry {
        UMaterialInterface* mat = nullptr;
        Uuid7 mat_id;
        Uuid7 root_id;
        std::string source;
        std::vector<FCompiledTextureSlot> texture_slots;
        std::vector<FCompiledMaterialParamSlot> param_slots;
        bool translucent = false;
        bool ok = false;
        bool warm = false;
        bool pso_ok = false;
    };
    std::vector<PrewarmEntry> entries(candidates.size());
    const bool is_dx12 = (device_->BackendType() == RHIBackendType::DirectX12);
    const bool is_vk   = (device_->BackendType() == RHIBackendType::Vulkan);
    // Stage 1: Generate MSL/HLSL/GLSL source in parallel (~1-2ms) and classify DDC warm vs cold
    JobSystem::Get().ParallelFor(candidates.size(), 1, [&](size_t b, size_t e) {
        for (size_t idx = b; idx < e; ++idx) {
            UMaterialInterface* mat = candidates[idx];
            entries[idx].mat = mat;
            entries[idx].mat_id = mat->ObjectId;
            const UMaterialInterface* root_m = mat;
            while (root_m && !root_m->ExpressionGraph) root_m = root_m->ParentMaterial;
            if (!root_m || !root_m->ExpressionGraph) continue;
            entries[idx].root_id = root_m->ObjectId;
            std::unordered_map<std::string, bool> sw_map;
            std::vector<const UMaterialInterface*> chain;
            for (const UMaterialInterface* c = mat; c && chain.size() < 16u; c = c->ParentMaterial) chain.push_back(c);
            for (auto ci = chain.rbegin(); ci != chain.rend(); ++ci) {
                for (const auto& kv : (*ci)->StaticSwitchParameters) {
                    sw_map[kv.Key.ToString().Std()] = kv.Value;
                }
            }
            const auto* sw_ptr = sw_map.empty() ? nullptr : &sw_map;
            FCompiledMaterialShader compiled = is_dx12
                ? ::ooo::CompileMaterialGraphFullPbrHlsl(*root_m->ExpressionGraph, nullptr, nullptr, sw_ptr)
                : (is_vk ? ::ooo::CompileMaterialGraphFullPbrGlsl(*root_m->ExpressionGraph, nullptr, nullptr, sw_ptr)
                         : ::ooo::CompileMaterialGraphFullPbrMsl(*root_m->ExpressionGraph, nullptr, nullptr, sw_ptr));
            if (compiled.ok) {
                entries[idx].source = std::move(compiled.source);
                entries[idx].texture_slots = std::move(compiled.texture_slots);
                entries[idx].param_slots = std::move(compiled.param_slots);
                entries[idx].translucent = (mat->GetEffectiveBlendMode() == BLEND_Translucent);
                entries[idx].ok = true;
                entries[idx].warm = device_->HasCachedCustomMaterialShader(
                    entries[idx].source, entries[idx].translucent);
            }
        }
    });

    auto* async_cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.ShaderPrewarmAsync"));
    const bool allow_async = allow_async_req && (!async_cv || async_cv->GetInt() != 0);

    std::vector<size_t> sync_indices;
    auto cold_entries = std::make_shared<std::vector<ColdPrewarmEntry>>();
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].ok) continue;
        if (entries[i].warm || !allow_async) {
            sync_indices.push_back(i);
        } else {
            ColdPrewarmEntry ce;
            ce.mat_id = entries[i].mat_id;
            ce.root_id = entries[i].root_id;
            ce.source = std::move(entries[i].source);
            ce.texture_slots = std::move(entries[i].texture_slots);
            ce.param_slots = std::move(entries[i].param_slots);
            ce.translucent = entries[i].translucent;
            cold_entries->push_back(std::move(ce));
        }
    }

    // Stage 2: Compile DDC-warm shaders synchronously on Frame 1 (~3.5ms total)
    if (!sync_indices.empty()) {
        JobSystem::Get().ParallelFor(sync_indices.size(), 1, [&](size_t b, size_t e) {
            for (size_t k = b; k < e; ++k) {
                auto& en = entries[sync_indices[k]];
                en.pso_ok = device_->CompileCustomMaterialShader(en.mat_id, en.source, en.translucent);
            }
        });
    }

    uint32_t warmed = 0u;
    for (size_t idx : sync_indices) {
        auto& e = entries[idx];
        if (!e.mat) continue;
        if (e.pso_ok) {
            e.mat->CustomShaderId = e.mat->ObjectId;
            e.mat->CustomTextureSlots.clear();
            for (const auto& sl : e.texture_slots) {
                e.mat->CustomTextureSlots.emplace_back(sl.param_name, sl.default_texture_path);
            }
            e.mat->CustomParamSlots.clear();
            for (const auto& ps : e.param_slots) {
                UMaterialInterface::FCustomMatParamSlotDesc d;
                d.Name = ps.original_name;
                d.Slot = ps.slot_index;
                d.bIsVector = ps.is_vector;
                std::memcpy(d.Defaults, ps.default_vals, sizeof(d.Defaults));
                e.mat->CustomParamSlots.push_back(std::move(d));
            }
            warmed++;
        } else {
            cs.failed_custom_shaders.insert(e.mat_id);
            if (e.root_id.IsValid()) cs.failed_custom_shaders.insert(e.root_id);
        }
    }
    if (warmed > 0u) device_->FlushShaderCache();

    // Stage 3: Queue uncached cold shaders for dedicated background worker launch after Frame 1 finishes
    if (!cold_entries->empty() && !cs.shutting_down.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(cs.async_shader_mu);
        for (const auto& ce : *cold_entries) {
            cs.in_flight_custom_shaders.insert(ce.mat_id);
            if (ce.root_id.IsValid()) cs.in_flight_custom_shaders.insert(ce.root_id);
        }
        cs.pending_async_shaders.fetch_add(cold_entries->size(), std::memory_order_acq_rel);
        cs.queued_cold_batches.push_back(std::move(cold_entries));
        cs.queued_cold_batch_count.store(static_cast<uint32_t>(cs.queued_cold_batches.size()), std::memory_order_release);
    }

    return warmed;
}

size_t Renderer::PendingAsyncShaderCount() const {
    return CacheState().pending_async_shaders.load(std::memory_order_acquire);
}

void Renderer::WaitForAsyncShaders() {
    auto& cs = CacheState();
    LaunchQueuedAsyncShaders(cs, device_.get());
    JoinAsyncShaderThreads(cs, false);
}

size_t Renderer::PendingAsyncMeshletCount() const {
    const auto& mgr = CacheState().async_meshlets;
    std::lock_guard<std::mutex> lk(mgr.mu);
    return mgr.pending_queue.size() + mgr.in_flight_workers + mgr.ready_results.size();
}

uint64_t Renderer::PublishedAsyncMeshletCount() const {
    return CacheState().async_meshlets.published_count.load(std::memory_order_acquire);
}

uint64_t Renderer::CancelledAsyncMeshletCount() const {
    return CacheState().async_meshlets.cancelled_count.load(std::memory_order_acquire);
}

void Renderer::WaitForAsyncMeshlets() {
    auto& mgr = CacheState().async_meshlets;
    std::unique_lock<std::mutex> lk(mgr.mu);
    mgr.idle_cv.wait(lk, [&]() { return mgr.pending_queue.empty() && mgr.in_flight_workers == 0u; });
}

void Renderer::CancelPendingMeshletJobs() {
    auto& cs = CacheState();
    CancelAllAsyncMeshletJobs(cs.async_meshlets);
}

void Renderer::EvictMesh(const Uuid7& mesh_id) {
    if (mesh_id.IsNil()) return;
    auto& cs = CacheState();
    CancelAsyncMeshletJobForAsset(cs.async_meshlets, mesh_id);
    ReleaseMultiMatSlotMeshlets(cs, device_.get(), mesh_id);
    if (device_) {
        device_->ReleaseMeshBuffer(mesh_id);
    }
    cs.meshlet_publish_state.erase(mesh_id);
    cs.static_revisions.erase(mesh_id);
    cs.rt_blas_built.erase(mesh_id);
    custom_skinned_asset_revs_.erase(mesh_id);
    cs.skinned_bound_asset.erase(mesh_id);
    cs.skinned_inst_ready.erase(mesh_id);
    cs.prev_comp_models.Erase(mesh_id);
}

uint64_t Renderer::TrimCpuStagingMemory(UWorld* world) {
    uint64_t freed_bytes = 0u;
    auto& cs = CacheState();

    // 1. Release CPU RGBA8 pixel staging buffers for any texture already uploaded to GPU
    std::vector<UObject*> all_objs;
    ObjectRegistry::Get().GetAllObjects(all_objs);
    for (UObject* obj : all_objs) {
        if (auto* tex = Cast<UTexture2D>(obj)) {
            if (tex->GpuTextureId.IsValid() && !tex->RGBA8Pixels.empty()) {
                freed_bytes += static_cast<uint64_t>(tex->RGBA8Pixels.capacity());
                tex->RGBA8Pixels.clear();
                tex->RGBA8Pixels.shrink_to_fit();
            }
        }
    }

    // 2. Release uploaded procedural mesh CPU vertex arrays where safe (keeping Landscape & DynamicMesh editable)
    if (world && device_) {
        for (UPrimitiveComponent* pc : world->PrimitiveComponents) {
            if (!pc || pc->PrimitiveKind != EPrimitiveKind::ProceduralMesh) continue;
            if (Cast<ULandscapeComponent>(pc) || Cast<UVioDynamicMeshComponent>(pc)) continue;
            auto* pmc = static_cast<UProceduralMeshComponent*>(pc);
            bool bvh_resolved = false;
            if (pmc->CollisionBodyId.IsValid()) {
                const auto* cb = world->Collision.FindBody(pmc->CollisionBodyId);
                bvh_resolved = (cb && cb->mesh != nullptr);
            }
            for (int32 s = 0; s < pmc->GetNumSections(); ++s) {
                auto* sec = pmc->GetProcMeshSection(s);
                if (!sec || !sec->bAllowCpuVertexRelease || sec->ProcVertexBuffer.IsEmpty()) continue;
                if (sec->ProcIndexBuffer.Num() < 3) continue;
                Uuid7 key = pmc->ObjectId;
                key.raw.bytes[14] ^= static_cast<uint8_t>(s & 0xFF);
                key.raw.bytes[15] ^= static_cast<uint8_t>((s >> 8) & 0xFF);
                uint64_t rev = pmc->GeometryRevision + 1u;
                bool has_gpu = device_->HasStaticMesh(key, rev);
                bool can_release_vbuf = has_gpu;

                if (!has_gpu) {
                    // Off-screen section: DO NOT waste GPU VRAM uploading it!
                    // Compress packed GpuVertex (32B) + uint32 indices (4B) with fast zlib (~20x smaller than 104B FProcMeshVertex!).
                    const int32 nv = sec->ProcVertexBuffer.Num();
                    const int32 ni = sec->ProcIndexBuffer.Num();
                    if (nv >= 1024) {
                        const size_t vbytes = static_cast<size_t>(nv) * sizeof(GpuVertex);
                        const size_t ibytes = static_cast<size_t>(ni) * sizeof(uint32_t);
                        std::vector<uint8_t> raw(vbytes + ibytes);
                        auto* dst_v = reinterpret_cast<GpuVertex*>(raw.data());
                        auto packRange = [&](size_t i0, size_t i1) {
                            for (size_t i = i0; i < i1; ++i) {
                                const auto& v = sec->ProcVertexBuffer[static_cast<int32>(i)];
                                auto& g = dst_v[i];
                                g.pos[0] = static_cast<float>(v.Position.X);
                                g.pos[1] = static_cast<float>(v.Position.Y);
                                g.pos[2] = static_cast<float>(v.Position.Z);
                                g.u = static_cast<float>(v.UV0.X);
                                g.normal[0] = PackSNorm16(static_cast<float>(v.Normal.X));
                                g.normal[1] = PackSNorm16(static_cast<float>(v.Normal.Y));
                                g.normal[2] = PackSNorm16(static_cast<float>(v.Normal.Z));
                                const double tlen2 = v.Tangent.TangentX.SizeSquared();
                                g.normal[3] = (tlen2 > 1e-6)
                                    ? PackTangentAngleSNorm16(static_cast<float>(v.Normal.X),
                                                              static_cast<float>(v.Normal.Y),
                                                              static_cast<float>(v.Normal.Z),
                                                              static_cast<float>(v.Tangent.TangentX.X),
                                                              static_cast<float>(v.Tangent.TangentX.Y),
                                                              static_cast<float>(v.Tangent.TangentX.Z),
                                                              v.Tangent.bFlipTangentY ? -1.f : 1.f)
                                    : 0;
                                g.v = static_cast<float>(v.UV0.Y);
                                g.color[0] = v.Color.R;
                                g.color[1] = v.Color.G;
                                g.color[2] = v.Color.B;
                                g.color[3] = v.Color.A;
                            }
                        };
                        if (nv >= 8192) {
                            JobSystem::Get().ParallelFor(static_cast<size_t>(nv), 4096u, packRange);
                        } else {
                            packRange(0u, static_cast<size_t>(nv));
                        }
                        std::memcpy(raw.data() + vbytes, sec->ProcIndexBuffer.GetData(), ibytes);
                        uLongf comp_bound = compressBound(static_cast<uLong>(raw.size()));
                        std::vector<uint8_t> comp(comp_bound);
                        if (compress2(comp.data(), &comp_bound, raw.data(), static_cast<uLong>(raw.size()), Z_BEST_SPEED) == Z_OK) {
                            comp.resize(static_cast<size_t>(comp_bound));
                            comp.shrink_to_fit();
                            sec->CompressedGpuBlob = std::move(comp);
                            sec->CompressedVertexCount = static_cast<uint32>(nv);
                            sec->CompressedIndexCount = static_cast<uint32>(ni);
                            can_release_vbuf = true;
                        }
                    }
                }
                if (can_release_vbuf) {
                    const bool need_lazy_col = (sec->bEnableCollision && !bvh_resolved);
                    if (!sec->ProcVertexBuffer.IsEmpty()) {
                        freed_bytes += static_cast<uint64_t>(sec->ProcVertexBuffer.Num()) * sizeof(FProcMeshVertex);
                        sec->CachedVertexCount = static_cast<uint32>(sec->ProcVertexBuffer.Num());
                        if (need_lazy_col && sec->CollisionPositions.IsEmpty()) {
                            const int32 nv_c = sec->ProcVertexBuffer.Num();
                            sec->CollisionPositions.Reserve(nv_c);
                            for (int32 ci = 0; ci < nv_c; ++ci) {
                                const auto& p = sec->ProcVertexBuffer[ci].Position;
                                sec->CollisionPositions.Add(FVector3f(static_cast<float>(p.X), static_cast<float>(p.Y), static_cast<float>(p.Z)));
                            }
                        }
                        sec->ProcVertexBuffer.Empty();
                        sec->ProcVertexBuffer.Shrink();
                    }
                    if (!need_lazy_col && !sec->ProcIndexBuffer.IsEmpty()) {
                        freed_bytes += static_cast<uint64_t>(sec->ProcIndexBuffer.Num()) * sizeof(uint32);
                        sec->CachedIndexCount = static_cast<uint32>(sec->ProcIndexBuffer.Num());
                        sec->ProcIndexBuffer.Empty();
                        sec->ProcIndexBuffer.Shrink();
                    }
                }
            }
        }
        // 2b. Release uploaded or DDC-backed heavy UStaticMesh CPU buffers (>= 4096 verts; keep small BasicShapes reusable)
        for (UObject* obj : all_objs) {
            if (auto* sm = Cast<UStaticMesh>(obj)) {
                if (sm->MeshletData && device_->HasMeshletMesh(sm->ObjectId)) {
                    freed_bytes += static_cast<uint64_t>(sm->MeshletData->lod_positions.size()) * (sizeof(FVector3f) * 2 + sizeof(FVector2f) + sizeof(FColor));
                    sm->MeshletData.reset();
                }
                if (sm->GetRenderData() && !sm->GetRenderData()->LODResources.IsEmpty()) {
                    auto& lod = sm->GetRenderData()->LODResources[0];
                    const bool can_release_pos_idx = !sm->bAnyCollidingInstance || sm->CollisionBVH != nullptr;
                    const bool can_reload_sm = !sm->DdcMeshKey.empty() || !sm->SourceDiskPath.empty();
                    const bool has_releasable_render = !lod.bRenderCpuBuffersReleased && lod.Positions.Num() >= 4096;
                    const bool has_releasable_collision = can_release_pos_idx &&
                        (lod.Positions.Num() >= 4096 || (!lod.Indices.IsEmpty() && lod.CachedVertexCount >= 4096u));
                    const uint64_t sm_trim_rev = std::max<uint64_t>(1u, sm->GeometryRevision);
                    if (can_reload_sm && (device_->HasStaticMesh(sm->ObjectId, sm_trim_rev) || !sm->DdcMeshKey.empty()) &&
                        (has_releasable_render || has_releasable_collision)) {
                        freed_bytes += lod.ReleaseRenderCpuBuffers(can_release_pos_idx);
                    }
                }
            }
        }
    }

    // 3. Shrink oversized reusable renderer staging scratch buffers
    auto shrinkVec = [&freed_bytes](auto& v) {
        using ElemT = typename std::decay_t<decltype(v)>::value_type;
        const uint64_t cap_bytes = static_cast<uint64_t>(v.capacity()) * sizeof(ElemT);
        if (cap_bytes > 65536u) {
            freed_bytes += cap_bytes;
            v.clear();
            v.shrink_to_fit();
        }
    };
    shrinkVec(cs.tmp_verts);
    shrinkVec(cs.tmp_skin_verts);
    shrinkVec(cs.tmp_indices);
    shrinkVec(cs.tmp_p_pos);
    shrinkVec(cs.tmp_p_col);
    shrinkVec(cs.tmp_p_idx);
    shrinkVec(cs.tmp_g_pos);
    shrinkVec(cs.tmp_g_tan);
    shrinkVec(cs.tmp_g_uv);
    shrinkVec(cs.tmp_g_col);
    shrinkVec(cs.tmp_g_idx);
    shrinkVec(cs.tmp_gpu_particles);

    PurgeAllMallocZones();
    return freed_bytes;
}

FVioTextureStreamingPool& Renderer::TextureStreamingPool() {
    return CacheState().streaming_pool;
}

GpuRvtStats Renderer::GetLastRvtStats() const {
    return CacheState().rvt_stats;
}

GpuRtStats Renderer::GetLastRtStats() const {
    auto& cs = CacheState();
    GpuRtStats st = cs.rt_stats;
    if (device_) {
        st.capabilities = device_->GetRayTracingCapabilities();
        st.has_tlas = device_->HasRayTracingTLAS();
    }
    if (!cs.has_rendered_frame) {
        st.pass_enabled = false;
        st.rt_active = false;
        st.quality_tier = ERayTracingQualityTier::Off;
        st.selection_reason = "no_frame_rendered_yet";
    }
    return st;
}

FVioCaptureRtMetadata Renderer::PreviewCaptureRtMetadata(int width_override, int height_override) const {
    if (!device_) {
        FVioCaptureRtMetadata m{};
        m.policy = "fixed_off";
        m.requested_tier = "off";
        m.effective_tier = "off";
        m.selection_reason = "renderer_not_initialized";
        m.acceleration_tier = RayTracingAccelerationTierName(ERayTracingAccelerationTier::Unsupported);
        m.valid = true;
        return m;
    }
    auto& cm = IConsoleManager::Get();
    auto getInt = [&](const TCHAR* name, int def) {
        IConsoleVariable* cv = cm.FindConsoleVariable(name);
        return cv ? cv->GetInt() : def;
    };
    auto getFloat = [&](const TCHAR* name, float def) {
        IConsoleVariable* cv = cm.FindConsoleVariable(name);
        return cv ? cv->GetFloat() : def;
    };
    const int rt_mode = getInt(TEXT("r.RayTracing"), 1);
    const int rt_quality_override = getInt(TEXT("r.RayTracing.Quality"), -1);
    const double rt_target_ms = std::max(1.0, static_cast<double>(getFloat(TEXT("r.RayTracing.TargetFrameMs"), 16.6f)));
    const GpuRayTracingCapabilities rt_cap = device_->GetRayTracingCapabilities();
    // Mirror RenderWorld's CVar-driven render scale sync so preview matches frame 1 even before
    // RenderWorld has pushed updated r.ScreenPercentage / r.MetalFX values to device_->SetRenderScale().
    const int sp = std::clamp(getInt(TEXT("r.ScreenPercentage"), 100), 50, 100);
    const bool mfx_on = (getInt(TEXT("r.MetalFX"), 1) != 0);
    const float desired_scale = (mfx_on && sp < 100) ? (static_cast<float>(sp) / 100.0f) : 1.0f;
    const float cur_rscale = (device_->BackendType() == RHIBackendType::CUDA)
        ? std::clamp(device_->GetRenderScale(), 0.25f, 1.0f)
        : std::clamp(desired_scale, 0.5f, 1.0f);
    const int eff_w = (width_override > 0) ? width_override : width_;
    const int eff_h = (height_override > 0) ? height_override : height_;

    const auto& cs = CacheState();
    GpuRtBudgetInput rt_budget_in{};
    rt_budget_in.caps              = rt_cap;
    rt_budget_in.rt_cvar_mode      = rt_mode;
    rt_budget_in.quality_override  = rt_quality_override;
    rt_budget_in.allow_multibounce = (getInt(TEXT("r.RayTracing.MultiBounce"), 1) != 0);
    rt_budget_in.allow_restir      = (getInt(TEXT("r.RayTracing.ReSTIR"), 1) != 0);
    rt_budget_in.allow_denoise     = (getInt(TEXT("r.RayTracing.Denoise"), 1) != 0);
    rt_budget_in.render_width      = static_cast<uint32_t>(std::max(1.0f, std::floor(static_cast<float>(eff_w) * cur_rscale + 0.5f)));
    rt_budget_in.render_height     = static_cast<uint32_t>(std::max(1.0f, std::floor(static_cast<float>(eff_h) * cur_rscale + 0.5f)));
    rt_budget_in.measured_gpu_ms   = cs.smoothed_gpu_ms;
    rt_budget_in.target_frame_ms   = rt_target_ms;

    // Evaluate on a non-mutating copy of the live adaptive controller state
    GpuRtQualityControllerState ctrl_copy = cs.rt_quality_ctrl;
    const GpuRtBudget rt_budget = SelectRayTracingBudgetAdaptive(rt_budget_in, FPlatformTime::Seconds(), ctrl_copy);
    return BuildCaptureRtMetadata(rt_budget,
                                  rt_mode,
                                  rt_quality_override,
                                  rt_budget_in.allow_multibounce,
                                  rt_cap,
                                  rt_budget.tier != ERayTracingQualityTier::Off,
                                  true,
                                  rt_budget.internal_width,
                                  rt_budget.internal_height);
}

Uuid7 Renderer::LookupActorIdByPickId(uint32_t pick_id) const {
    if (pick_id == 0u) return Uuid7::Nil();
    const auto& v = CacheState().pick_id_to_actor_vec;
    return (pick_id < v.size()) ? v[pick_id] : Uuid7::Nil();
}

std::unordered_map<uint32_t, Uuid7> Renderer::GetLastPickIdMap() const {
    const auto& v = CacheState().pick_id_to_actor_vec;
    std::unordered_map<uint32_t, Uuid7> out;
    out.reserve(v.size());
    for (size_t i = 1u; i < v.size(); ++i) {
        if (v[i].IsValid()) {
            out.emplace(static_cast<uint32_t>(i), v[i]);
        }
    }
    return out;
}

} // namespace ooo

bool UStaticMesh::BuildMeshletHierarchy(uint32_t MaxLods) {
    if (!RenderData || RenderData->LODResources.IsEmpty()) return false;
    const auto& lod = RenderData->LODResources[0];
    auto mm = std::make_shared<ooo::FVioMeshletMesh>();
    if (lod.HasCompleteRenderCpuBuffers()) {
        std::vector<FColor> cols;
        const auto& cbuf = lod.VertexBuffers.ColorVertexBuffer;
        if (static_cast<int32>(cbuf.GetNumVertices()) >= lod.Positions.Num()) {
            cols.resize(static_cast<size_t>(lod.Positions.Num()));
            for (int32 i = 0; i < lod.Positions.Num(); ++i) cols[static_cast<size_t>(i)] = cbuf.VertexColor(static_cast<uint32>(i));
        }
        ooo::BuildMeshletLodHierarchy(
            lod.Positions.GetData(),
            lod.Normals.IsEmpty() ? nullptr : lod.Normals.GetData(),
            lod.UVs.IsEmpty() ? nullptr : lod.UVs.GetData(),
            static_cast<uint32_t>(lod.Positions.Num()),
            lod.Indices.GetData(),
            static_cast<uint32_t>(lod.Indices.Num()),
            *mm,
            MaxLods,
            cols.empty() ? nullptr : cols.data());
    } else if (!DdcMeshKey.empty() || !SourceDiskPath.empty()) {
        ooo::ParsedUAsset streamed;
        if (!ooo::LoadMeshFromDdcOrDisk(DdcMeshKey, SourceDiskPath, streamed) ||
            streamed.mesh.positions.empty() || streamed.mesh.indices.size() < 3u) {
            return false;
        }
        ooo::BuildMeshletLodHierarchy(
            streamed.mesh.positions.data(),
            streamed.mesh.normals.empty() ? nullptr : streamed.mesh.normals.data(),
            streamed.mesh.uvs.empty() ? nullptr : streamed.mesh.uvs.data(),
            static_cast<uint32_t>(streamed.mesh.positions.size()),
            streamed.mesh.indices.data(),
            static_cast<uint32_t>(streamed.mesh.indices.size()),
            *mm,
            MaxLods,
            streamed.mesh.colors.size() >= streamed.mesh.positions.size() ? streamed.mesh.colors.data() : nullptr);
    } else {
        return false;
    }
    if (mm->meshlets.empty()) return false;
    MeshletData = std::move(mm);
    return true;
}
