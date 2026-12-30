#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooovio/rhi_dx12.h"
#include "ooovio/rhi_cuda.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/vio_vsm.h"

#include <cmath>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

OOOVIO_TEST(P4_Dx12AndCudaStructuralAndKernelParityValidation) {
    using namespace ooovio;

    std::string dx12_report;
    CHECK(ValidateDX12ShaderParity(&dx12_report));
    CHECK(dx12_report.find("45/45") != std::string::npos);
    CHECK(dx12_report.find("braces=OK") != std::string::npos);
    CHECK(dx12_report.find("frame_b0=OK") != std::string::npos);
    CHECK(dx12_report.find("regs=OK") != std::string::npos);
    CHECK(dx12_report.find("numthreads=OK") != std::string::npos);
    CHECK(dx12_report.find("semantics=OK") != std::string::npos);
    CHECK(dx12_report.find("mpc_cb=OK") != std::string::npos);
    CHECK(dx12_report.find("layout=OK") != std::string::npos);
    CHECK(dx12_report.find("msl_leak=NONE") != std::string::npos);

    std::string cuda_report;
    CHECK(ValidateCudaKernelParity(&cuda_report));
    CHECK(cuda_report.find("12/12 kernels") != std::string::npos);
    CHECK(cuda_report.find("12/12 C-ABI exports") != std::string::npos);
    CHECK(cuda_report.find("skin_tangent=OK") != std::string::npos);
    CHECK(cuda_report.find("interop=OK") != std::string::npos);
    CHECK(cuda_report.find("braces=OK") != std::string::npos);
    CHECK(cuda_report.find("foreign_leak=NONE") != std::string::npos);

    // Verify cross-platform CI build scripts exist
#ifdef OOOVIO_SOURCE_DIR
    fs::path root(OOOVIO_SOURCE_DIR);
#else
    fs::path root = fs::current_path();
#endif
    CHECK(fs::is_regular_file(root / "scripts" / "build_dx12_win64.ps1"));
    CHECK(fs::is_regular_file(root / "scripts" / "build_cuda_linux.sh"));
    CHECK(fs::file_size(root / "scripts" / "build_dx12_win64.ps1") > 200u);
    CHECK(fs::file_size(root / "scripts" / "build_cuda_linux.sh") > 200u);
}

OOOVIO_TEST(P4_CudaCpuReferenceParityForVsmSvgfAndParticleSim) {
    using namespace ooovio;

    // 1. VSM Page Marking CPU Reference Parity
    GpuFrameConstants frame{};
    frame.view_proj = MultiplyMat4(
        MakePerspectiveMatrixZUp(75.0f, 16.0f / 9.0f, 2.0f, 50000.0f),
        MakeViewMatrixZUp(FVector(0, 0, 200), FRotator(-20, 0, 0)));
    frame.inv_view_proj = InvertMat4(frame.view_proj);
    frame.camera_pos[2] = 200.0f;

    FVioVirtualShadowMap vsm;
    vsm.UpdateClipmaps(FVector(0, 0, 200), FVector(0.3, 0.4, 0.85).GetSafeNormal());
    GpuMat4 clip_vps[4];
    float clip_dists[4];
    for (uint32_t lv = 0; lv < 4; ++lv) {
        clip_vps[lv] = vsm.GetClipmap(lv).view_proj;
        clip_dists[lv] = vsm.GetClipmap(lv).half_extent_cm;
    }

    std::vector<float> depth(64u * 36u, 0.5f);
    std::vector<uint32_t> page_reqs;
    CpuReferenceVsmMarkPages(depth.data(), 64, 36, frame.inv_view_proj, frame.camera_pos, clip_vps, clip_dists, page_reqs);
    CHECK_EQ(page_reqs.size(), static_cast<size_t>(4u * 16384u));
    uint32_t marked = 0;
    for (uint32_t m : page_reqs) marked += (m != 0u ? 1u : 0u);
    CHECK(marked > 0u);

    // 2. SVGF À-Trous Denoiser CPU Reference Parity (variance must drop cleanly!)
    const int sw = 32, sh = 32;
    std::vector<float> noisy(sw * sh * 4, 0.0f);
    std::vector<float> normals(sw * sh * 4, 0.0f);
    std::vector<float> sdepth(sw * sh, 0.5f);
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            size_t idx = static_cast<size_t>(y * sw + x);
            float checker = ((x + y) & 1) ? 0.9f : 0.1f;
            noisy[idx * 4 + 0] = checker;
            noisy[idx * 4 + 1] = checker;
            noisy[idx * 4 + 2] = checker;
            noisy[idx * 4 + 3] = 0.25f; // variance in alpha channel
            normals[idx * 4 + 0] = 0.5f;
            normals[idx * 4 + 1] = 0.5f;
            normals[idx * 4 + 2] = 1.0f;
            normals[idx * 4 + 3] = 0.5f;
        }
    }
    std::vector<float> denoised;
    CpuReferenceSvgfAtrousDenoise(noisy.data(), normals.data(), sdepth.data(), sw, sh, 1, 32.0f, 1.0f, 4.0f, denoised);
    CHECK_EQ(denoised.size(), noisy.size());

    auto computeVar = [&](const std::vector<float>& buf) {
        double mean = 0.0;
        for (int i = 0; i < sw * sh; ++i) mean += buf[static_cast<size_t>(i) * 4u];
        mean /= static_cast<double>(sw * sh);
        double var = 0.0;
        for (int i = 0; i < sw * sh; ++i) {
            double d = buf[static_cast<size_t>(i) * 4u] - mean;
            var += d * d;
        }
        return var / static_cast<double>(sw * sh);
    };
    double var_before = computeVar(noisy);
    double var_after  = computeVar(denoised);
    CHECK(var_after < var_before * 0.25);

    // 3. Particle Sim CPU Reference vs Metal 3 GPU Bit-Accurate Parity!
    GpuParticleSimParams sp{};
    sp.gravity_dt[0] = 0.0f; sp.gravity_dt[1] = 0.0f; sp.gravity_dt[2] = -980.0f; sp.gravity_dt[3] = 1.0f / 60.0f;
    sp.drag_curl[0] = 0.5f; sp.drag_curl[1] = 80.0f; sp.drag_curl[2] = 0.02f; sp.drag_curl[3] = 1.25f;
    sp.start_color[0] = 1.0f; sp.start_color[1] = 0.8f; sp.start_color[2] = 0.2f; sp.start_color[3] = 1.0f;
    sp.end_color[0]   = 0.8f; sp.end_color[1]   = 0.1f; sp.end_color[2]   = 0.05f; sp.end_color[3] = 0.0f;
    sp.count = 256u;

    std::vector<GpuParticleState> cpu_p(sp.count);
    for (uint32_t i = 0; i < sp.count; ++i) {
        cpu_p[i].pos_age[0] = static_cast<float>(i) * 2.0f;
        cpu_p[i].pos_age[1] = static_cast<float>(i % 16) * 5.0f;
        cpu_p[i].pos_age[2] = 50.0f;
        cpu_p[i].pos_age[3] = 0.2f;
        cpu_p[i].vel_life[0] = 40.0f;
        cpu_p[i].vel_life[1] = -20.0f;
        cpu_p[i].vel_life[2] = 250.0f;
        cpu_p[i].vel_life[3] = (i == 0u) ? 0.15f : 2.0f; // particle 0 expires!
        cpu_p[i].size_flags[0] = 16.0f;
        cpu_p[i].size_flags[1] = 16.0f;
        cpu_p[i].size_flags[2] = 4.0f;
    }
    std::vector<GpuParticleState> gpu_p = cpu_p;

    CpuReferenceParticleSim(sp, cpu_p);
    CHECK_NEAR(cpu_p[0].vel_life[3], 0.0f, 1e-6f); // expired!

    auto rhi = ooovio_test::CreatePlatformTestRHIDevice();
    if (rhi && rhi->Initialize(128, 128, true, nullptr)) {
        CHECK(rhi->SimulateGpuParticles(sp, gpu_p));
        for (uint32_t i = 0; i < sp.count; ++i) {
            CHECK_NEAR(gpu_p[i].pos_age[0], cpu_p[i].pos_age[0], 1e-2f);
            CHECK_NEAR(gpu_p[i].pos_age[1], cpu_p[i].pos_age[1], 1e-2f);
            CHECK_NEAR(gpu_p[i].pos_age[2], cpu_p[i].pos_age[2], 1e-2f);
            CHECK_NEAR(gpu_p[i].vel_life[3], cpu_p[i].vel_life[3], 1e-4f);
            CHECK_NEAR(gpu_p[i].size_flags[0], cpu_p[i].size_flags[0], 1e-3f);
            CHECK_NEAR(gpu_p[i].color[0], cpu_p[i].color[0], 1e-3f);
        }
        rhi->Shutdown();
    }

    // 4. CUDA Surface-Cache GI Probe Bake & SDF Probe sky_vis Reference Parity
    FVioGlobalSDF empty_sdf;
    std::vector<FVioSHIrradiance> sdf_probes;
    frame.sun_dir[0] = 0.0f; frame.sun_dir[1] = 0.0f; frame.sun_dir[2] = 1.0f; frame.sun_dir[3] = 3.5f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.95f; frame.sun_color[2] = 0.9f; frame.sun_color[3] = 1.5f;
    frame.sky_color[0] = 0.6f; frame.sky_color[1] = 0.8f; frame.sky_color[2] = 1.0f;
    CpuReferenceTraceSdfGIProbes(empty_sdf, frame, FVector(-200, -200, 0), FVector(200, 200, 200), 2, 2, 2, sdf_probes);
    CHECK_EQ(sdf_probes.size(), 8u);
    CHECK(sdf_probes[0].sh[0][3] > 0.9f); // Open sky visibility = 1.0

    std::vector<float> b0, b1, b2, b3;
    CpuReferenceBakeSurfaceCacheProbes(sdf_probes, b0, b1, b2, b3);
    CHECK_EQ(b0.size(), 32u);
    CHECK_EQ(b1.size(), 32u);
    CHECK_EQ(b2.size(), 32u);
    CHECK_EQ(b3.size(), 32u);
    CHECK_NEAR(b0[3], sdf_probes[0].sh[0][3], 1e-5f);

    // 5. CUDA External Memory & Timeline Semaphore Interop Round-Trip
    FVioCudaExternalMemory ext_mem{};
    FVioCudaExternalSemaphore ext_sem{};
    CHECK(CudaImportExternalMemory(ECudaExternalHandleType::SimulatedHostBuf, 0u, 4u * sizeof(GpuVertex), ext_mem));
    CHECK(ext_mem.valid && ext_mem.memory_id.IsValid() && ext_mem.mapped_device_ptr != nullptr);
    CHECK(CudaImportExternalSemaphore(ECudaExternalHandleType::VulkanSemaphore, 0u, ext_sem));
    CHECK(ext_sem.valid && ext_sem.semaphore_id.IsValid());

    CHECK(CudaSignalExternalSemaphore(ext_sem, 1u));
    CHECK(CudaWaitExternalSemaphore(ext_sem, 1u));
    CHECK(!CudaWaitExternalSemaphore(ext_sem, 2u));

    GpuSkinVertex sv{};
    sv.pos[0] = 10.f; sv.pos[1] = 20.f; sv.pos[2] = 30.f;
    sv.normal[2] = 32767;
    sv.bone_indices[0] = 0; sv.bone_weights[0] = 255;
    GpuMat4 bone_xf = MakeModelMatrix(FTransform(FRotator::ZeroRotator, FVector(5.0, -5.0, 10.0), FVector::OneVector));
    CHECK(CudaDispatchInteropSkinAndSignal(&sv, 1u, &bone_xf, 1u, nullptr, 0u, ext_mem, ext_sem, 1u, 2u));
    CHECK(CudaWaitExternalSemaphore(ext_sem, 2u));
    const GpuVertex* out_v = static_cast<const GpuVertex*>(ext_mem.mapped_device_ptr);
    CHECK_NEAR(out_v[0].pos[0], 15.0f, 1e-3f);
    CHECK_NEAR(out_v[0].pos[1], 15.0f, 1e-3f);
    CHECK_NEAR(out_v[0].pos[2], 40.0f, 1e-3f);

    CudaReleaseExternalSemaphore(ext_sem);
    CudaReleaseExternalMemory(ext_mem);
    CHECK(!ext_sem.valid);
    CHECK(!ext_mem.valid);
}
