#include "test_framework.h"

#include "ooovio/rhi_cuda.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

// ============================================================================
// Issue #20: Linux Multi-Arch CUDA Kernel Parity & OpaqueFd Interop Contract
// ============================================================================

OOOVIO_TEST(Issue20_CudaKernelSuiteParityAndOpaqueFdContract) {
    // 1. Validate all CUDA .cu kernel sources and C-ABI entry points
    std::string report;
    CHECK(ooovio::ValidateCudaKernelParity(&report));
    CHECK(!report.empty());

    // 2. Verify external memory & timeline semaphore import lifecycle (SimulatedHostBuf & OpaqueFd fallback)
    constexpr uint32_t kVerts = 32u;
    const uint64_t buf_bytes = static_cast<uint64_t>(kVerts) * sizeof(ooovio::GpuVertex);

    ooovio::FVioCudaExternalMemory ext_mem{};
    CHECK(ooovio::CudaImportExternalMemory(
        ooovio::ECudaExternalHandleType::SimulatedHostBuf, 0u, buf_bytes, ext_mem));
    CHECK(ext_mem.valid);
    CHECK(ext_mem.memory_id.IsValid());
    CHECK(ext_mem.mapped_device_ptr != nullptr);
    CHECK_EQ(ext_mem.size_bytes, buf_bytes);

    ooovio::FVioCudaExternalSemaphore ext_sem{};
    CHECK(ooovio::CudaImportExternalSemaphore(
        ooovio::ECudaExternalHandleType::OpaqueFd, 0u, ext_sem));
    CHECK(ext_sem.valid);
    CHECK(ext_sem.semaphore_id.IsValid());

    // 3. Dispatch interop skin+morph into external memory and assert < 1e-4 parity vs CPU reference
    std::vector<ooovio::GpuSkinVertex> in_verts(kVerts);
    for (uint32_t i = 0; i < kVerts; ++i) {
        in_verts[i].pos[0] = static_cast<float>(i) * 2.5f;
        in_verts[i].pos[1] = static_cast<float>(i % 7u) * -1.25f;
        in_verts[i].pos[2] = 4.0f;
        in_verts[i].source_vertex_id = i;
        in_verts[i].normal[2] = ooovio::PackSNorm16(1.0f);
        in_verts[i].bone_indices[0] = 0;
        in_verts[i].bone_weights[0] = ooovio::PackUNorm8(0.6f);
        in_verts[i].bone_indices[1] = 1;
        in_verts[i].bone_weights[1] = ooovio::PackUNorm8(0.4f);
    }
    std::vector<ooovio::GpuMat4> bones(2);
    bones[0] = ooovio::MakeModelMatrix(FTransform(FRotator(0.0, 45.0, 0.0), FVector(15.0, -5.0, 2.0)));
    bones[1] = ooovio::MakeModelMatrix(FTransform(FRotator(0.0, 0.0, 0.0), FVector(-10.0, 30.0, 0.0)));
    std::vector<ooovio::GpuMorphDelta> deltas(1);
    deltas[0] = {{1.5f, -0.5f, 2.0f}, 3u, {0.0f, 0.0f, 0.0f}, 0.75f};

    CHECK(ooovio::CudaDispatchInteropSkinAndSignal(
        in_verts.data(), kVerts, bones.data(), 2u, deltas.data(), 1u,
        ext_mem, ext_sem, 0u, 1u));
    CHECK_EQ(ext_sem.timeline_value, 1u);

    std::vector<ooovio::GpuVertex> ref_out(kVerts);
    ooovio::CpuReferenceSkinAndMorph(in_verts.data(), kVerts, bones.data(), 2u, deltas.data(), 1u, ref_out.data());
    const auto* got = static_cast<const ooovio::GpuVertex*>(ext_mem.mapped_device_ptr);
    for (uint32_t i = 0; i < kVerts; ++i) {
        CHECK_NEAR(got[i].pos[0], ref_out[i].pos[0], 1e-4);
        CHECK_NEAR(got[i].pos[1], ref_out[i].pos[1], 1e-4);
        CHECK_NEAR(got[i].pos[2], ref_out[i].pos[2], 1e-4);
    }

    ooovio::CudaReleaseExternalSemaphore(ext_sem);
    ooovio::CudaReleaseExternalMemory(ext_mem);
    CHECK(!ext_sem.valid);
    CHECK(!ext_mem.valid);
}
