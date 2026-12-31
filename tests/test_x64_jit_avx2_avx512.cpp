#include "test_framework.h"
#include "ooovio/vio_script_x64_jit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace ooovio;

static float RefPcgHash3(int32_t x, int32_t y, int32_t z, uint32_t seed) {
    uint32_t h = (static_cast<uint32_t>(x) * 73856093u) ^
                 (static_cast<uint32_t>(y) * 19349663u) ^
                 (static_cast<uint32_t>(z) * 83492791u) ^ seed;
    h = (h ^ (h >> 15)) * 0x27d4eb2du;
    h = (h ^ (h >> 13)) * 0x165667b1u;
    h ^= (h >> 16);
    return static_cast<float>(h) * (1.0f / 4294967296.0f);
}

static void RefPcgHashNoiseBatch(const FVioSimdVec4* positions,
                                 float* io_densities,
                                 size_t count,
                                 const FVioPcgJitParams& p) {
    const float scale = (p.scale > 0.0f) ? p.scale : 0.005f;
    const float pers = std::clamp(p.persistence, 0.01f, 1.0f);
    const uint32_t octaves = std::clamp(p.octaves, 1u, 8u);
    const bool mul_existing = (p.multiply_existing != 0u);
    for (size_t i = 0; i < count; ++i) {
        float freq = scale;
        float amp = 1.0f;
        float sum = 0.0f;
        float norm = 0.0f;
        for (uint32_t o = 0; o < octaves; ++o) {
            const uint32_t s = p.seed + o * 0x9E3779B9u;
            const float sx = positions[i].x * freq;
            const float sy = positions[i].y * freq;
            const float sz = positions[i].z * freq;
            const float fx = std::floor(sx), fy = std::floor(sy), fz = std::floor(sz);
            const int32_t ix = static_cast<int32_t>(fx);
            const int32_t iy = static_cast<int32_t>(fy);
            const int32_t iz = static_cast<int32_t>(fz);
            float ux = sx - fx, uy = sy - fy, uz = sz - fz;
            ux = ux * ux * (3.0f - 2.0f * ux);
            uy = uy * uy * (3.0f - 2.0f * uy);
            uz = uz * uz * (3.0f - 2.0f * uz);
            const float x00 = RefPcgHash3(ix, iy, iz, s) + ux * (RefPcgHash3(ix + 1, iy, iz, s) - RefPcgHash3(ix, iy, iz, s));
            const float x10 = RefPcgHash3(ix, iy + 1, iz, s) + ux * (RefPcgHash3(ix + 1, iy + 1, iz, s) - RefPcgHash3(ix, iy + 1, iz, s));
            const float x01 = RefPcgHash3(ix, iy, iz + 1, s) + ux * (RefPcgHash3(ix + 1, iy, iz + 1, s) - RefPcgHash3(ix, iy, iz + 1, s));
            const float x11 = RefPcgHash3(ix, iy + 1, iz + 1, s) + ux * (RefPcgHash3(ix + 1, iy + 1, iz + 1, s) - RefPcgHash3(ix, iy + 1, iz + 1, s));
            const float y0 = x00 + uy * (x10 - x00);
            const float y1 = x01 + uy * (x11 - x01);
            sum += (y0 + uz * (y1 - y0)) * amp;
            norm += amp;
            freq *= 2.0f;
            amp *= pers;
        }
        const float v = std::clamp(sum / std::max(norm, 1e-6f), 0.0f, 1.0f);
        io_densities[i] = mul_existing ? (io_densities[i] * v) : v;
    }
}

static size_t RefPcgTransformFilterBatch(const FVioSimdVec4* in_pos,
                                         const float* in_dens,
                                         FVioSimdVec4* out_pos,
                                         uint8_t* out_keep,
                                         size_t count,
                                         const FVioPcgJitParams& p) {
    size_t kept = 0;
    const bool invert = (p.invert_filter != 0u);
    for (size_t i = 0; i < count; ++i) {
        out_pos[i].x = in_pos[i].x * p.scale_xyz[0] + p.offset_xyz[0];
        out_pos[i].y = in_pos[i].y * p.scale_xyz[1] + p.offset_xyz[1];
        out_pos[i].z = in_pos[i].z * p.scale_xyz[2] + p.offset_xyz[2];
        out_pos[i].w = in_pos[i].w * p.scale_xyz[3] + p.offset_xyz[3];
        const float d = in_dens[i];
        const bool in_range = (d >= p.min_density && d <= p.max_density);
        const bool keep = invert ? !in_range : in_range;
        out_keep[i] = keep ? 1u : 0u;
        kept += keep ? 1u : 0u;
    }
    return kept;
}

static void RefVectorBatch(EVioNeonVecOp op,
                           const FVioSimdVec4* a,
                           const FVioSimdVec4* b,
                           FVioSimdVec4* out,
                           float* out_scalars,
                           size_t count,
                           float param) {
    for (size_t i = 0; i < count; ++i) {
        const FVioSimdVec4 av = a[i];
        const FVioSimdVec4 bv = b[i];
        switch (op) {
            case EVioNeonVecOp::Add:
                out[i] = {av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w};
                break;
            case EVioNeonVecOp::Sub:
                out[i] = {av.x - bv.x, av.y - bv.y, av.z - bv.z, av.w - bv.w};
                break;
            case EVioNeonVecOp::Scale:
                out[i] = {av.x * param, av.y * param, av.z * param, av.w * param};
                break;
            case EVioNeonVecOp::Mad:
                out[i] = {av.x * param + bv.x, av.y * param + bv.y, av.z * param + bv.z, av.w * param + bv.w};
                break;
            case EVioNeonVecOp::Dot:
                out_scalars[i] = av.x * bv.x + av.y * bv.y + av.z * bv.z;
                break;
            case EVioNeonVecOp::Cross:
                out[i] = {av.y * bv.z - av.z * bv.y, av.z * bv.x - av.x * bv.z, av.x * bv.y - av.y * bv.x, 0.0f};
                break;
            case EVioNeonVecOp::Length:
                out_scalars[i] = std::sqrt(av.x * av.x + av.y * av.y + av.z * av.z);
                break;
            case EVioNeonVecOp::Normalize: {
                const float len = std::sqrt(av.x * av.x + av.y * av.y + av.z * av.z);
                if (len > 1e-12f) {
                    const float inv = 1.0f / len;
                    out[i] = {av.x * inv, av.y * inv, av.z * inv, 0.0f};
                } else {
                    out[i] = {};
                }
                break;
            }
            case EVioNeonVecOp::Lerp:
                out[i] = {av.x + (bv.x - av.x) * param, av.y + (bv.y - av.y) * param,
                          av.z + (bv.z - av.z) * param, av.w + (bv.w - av.w) * param};
                break;
        }
    }
}

static bool Near(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

} // namespace

OOOVIO_TEST(X64Jit_Avx2Avx512ParityAndSpeedup) {
    if (!FVioX64JitCompiler::IsSupportedOnHost()) {
        OOOVIO_SKIP_TEST("X64Jit_Avx2Avx512ParityAndSpeedup: non-x86-64 host");
    }

    const bool has_avx2 = FVioX64JitCompiler::HostSupportsAvx2();
    const bool has_avx512 = FVioX64JitCompiler::HostSupportsAvx512F();
    std::printf("  [X64Jit] host capabilities: avx2=%d avx512f=%d\n", has_avx2 ? 1 : 0, has_avx512 ? 1 : 0);

    const std::vector<size_t> sizes = {1, 3, 4, 7, 8, 15, 16, 17, 63, 4096};

    std::string err;
    auto pcg_noise_blk = FVioX64JitCompiler::CompilePcgKernel(EVioPcgJitKernelOp::PcgHashNoiseBatch, &err);
    auto pcg_filt_blk = FVioX64JitCompiler::CompilePcgKernel(EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch, &err);
    CHECK(pcg_noise_blk != nullptr);
    CHECK(pcg_filt_blk != nullptr);
    CHECK_EQ(pcg_noise_blk->uses_avx2, has_avx2);
    CHECK_EQ(pcg_noise_blk->uses_avx512, has_avx512);
    CHECK_EQ(pcg_filt_blk->uses_avx2, has_avx2);
    CHECK_EQ(pcg_filt_blk->uses_avx512, has_avx512);

    const std::string dis = pcg_noise_blk->DisassembleSummary();
    CHECK(dis.find("avx2=") != std::string::npos);
    CHECK(dis.find("avx512=") != std::string::npos);

    const EVioNeonVecOp all_ops[] = {
        EVioNeonVecOp::Add, EVioNeonVecOp::Sub, EVioNeonVecOp::Scale,
        EVioNeonVecOp::Mad, EVioNeonVecOp::Dot, EVioNeonVecOp::Cross,
        EVioNeonVecOp::Length, EVioNeonVecOp::Normalize, EVioNeonVecOp::Lerp
    };
    std::vector<std::shared_ptr<FVioX64JitBlock>> vec_blks;
    for (EVioNeonVecOp op : all_ops) {
        auto blk = FVioX64JitCompiler::CompileVectorBatchOp(op, &err);
        CHECK(blk != nullptr);
        CHECK(blk->is_simd_batch);
        CHECK_EQ(blk->uses_avx2, has_avx2);
        CHECK_EQ(blk->uses_avx512, has_avx512);
        vec_blks.push_back(blk);
    }

    for (size_t n : sizes) {
        std::vector<FVioSimdVec4> pos(n), a(n), b(n);
        std::vector<float> base_d(n);
        for (size_t i = 0; i < n; ++i) {
            const float fi = static_cast<float>(i);
            pos[i] = {fi * 17.3f - 120.5f, fi * -9.7f + 43.2f, fi * 5.1f - 11.9f, fi * 0.25f};
            a[i] = {std::sin(fi * 0.13f) * 3.0f, std::cos(fi * 0.27f) * 2.0f, std::sin(fi * 0.41f - 0.5f) * 4.0f, fi * 0.01f};
            b[i] = {std::cos(fi * 0.19f) * 2.5f, std::sin(fi * 0.31f) * 1.5f, std::cos(fi * 0.07f + 0.3f) * 3.5f, -fi * 0.02f};
            if (i == 0) {
                a[i] = {0.f, 0.f, 0.f, 0.f}; // zero-length edge case for Normalize
            }
            base_d[i] = 0.1f + 0.9f * std::fmod(fi * 0.173f, 1.0f);
        }

        // 1. PcgHashNoiseBatch parity (multiply_existing = 0 and 1)
        for (uint32_t mul : {0u, 1u}) {
            FVioPcgJitParams p{};
            p.scale = 0.013f;
            p.persistence = 0.55f;
            p.seed = 4242u;
            p.octaves = 4u;
            p.multiply_existing = mul;
            std::vector<float> d_jit = base_d;
            std::vector<float> d_ref = base_d;
            CHECK(FVioX64JitCompiler::ExecutePcgHashNoiseBatch(*pcg_noise_blk, pos.data(), d_jit.data(), n, &p));
            RefPcgHashNoiseBatch(pos.data(), d_ref.data(), n, p);
            for (size_t i = 0; i < n; ++i) {
                CHECK(Near(d_jit[i], d_ref[i], 1e-5f));
            }
        }

        // 2. PcgDensityFilterAndTransformBatch parity (normal & inverted)
        for (uint32_t inv : {0u, 1u}) {
            FVioPcgJitParams p{};
            p.min_density = 0.25f;
            p.max_density = 0.75f;
            p.offset_xyz[0] = 10.0f; p.offset_xyz[1] = -20.0f; p.offset_xyz[2] = 30.0f; p.offset_xyz[3] = 1.0f;
            p.scale_xyz[0] = 1.5f;   p.scale_xyz[1] = 2.0f;    p.scale_xyz[2] = 0.5f;  p.scale_xyz[3] = 1.0f;
            p.invert_filter = inv;
            std::vector<FVioSimdVec4> out_jit(n), out_ref(n);
            std::vector<uint8_t> keep_jit(n, 0), keep_ref(n, 0);
            size_t kept_jit = 0;
            CHECK(FVioX64JitCompiler::ExecutePcgTransformFilterBatch(
                *pcg_filt_blk, pos.data(), base_d.data(), out_jit.data(), keep_jit.data(), n, &p, &kept_jit));
            const size_t kept_ref = RefPcgTransformFilterBatch(pos.data(), base_d.data(), out_ref.data(), keep_ref.data(), n, p);
            CHECK_EQ(kept_jit, kept_ref);
            for (size_t i = 0; i < n; ++i) {
                CHECK_EQ(keep_jit[i], keep_ref[i]);
                CHECK(Near(out_jit[i].x, out_ref[i].x, 1e-5f));
                CHECK(Near(out_jit[i].y, out_ref[i].y, 1e-5f));
                CHECK(Near(out_jit[i].z, out_ref[i].z, 1e-5f));
                CHECK(Near(out_jit[i].w, out_ref[i].w, 1e-5f));
            }
        }

        // 3. All 9 EVioNeonVecOp ops through compiled JIT trampolines
        const float param = 0.375f;
        for (size_t oi = 0; oi < 9; ++oi) {
            const EVioNeonVecOp op = all_ops[oi];
            std::vector<FVioSimdVec4> out_jit(n), out_ref(n);
            std::vector<float> s_jit(n, 0.f), s_ref(n, 0.f);
            CHECK(FVioX64JitCompiler::ExecuteVectorBatch(
                *vec_blks[oi], op, a.data(), b.data(), out_jit.data(), s_jit.data(), n, param));
            RefVectorBatch(op, a.data(), b.data(), out_ref.data(), s_ref.data(), n, param);
            for (size_t i = 0; i < n; ++i) {
                if (op == EVioNeonVecOp::Dot || op == EVioNeonVecOp::Length) {
                    CHECK(Near(s_jit[i], s_ref[i], 1e-5f));
                } else {
                    CHECK(Near(out_jit[i].x, out_ref[i].x, 1e-5f));
                    CHECK(Near(out_jit[i].y, out_ref[i].y, 1e-5f));
                    CHECK(Near(out_jit[i].z, out_ref[i].z, 1e-5f));
                    CHECK(Near(out_jit[i].w, out_ref[i].w, 1e-5f));
                }
            }
        }
    }

    // 4. Benchmarks (65,536 points x 4 octaves, 65,536 vec4s Mad/Dot/Normalize)
    const size_t kBenchN = 65536u;
    std::vector<FVioSimdVec4> bpos(kBenchN), ba(kBenchN), bb(kBenchN), bout(kBenchN);
    std::vector<float> bd_jit(kBenchN, 1.0f), bd_ref(kBenchN, 1.0f), bs(kBenchN, 0.0f);
    for (size_t i = 0; i < kBenchN; ++i) {
        const float fi = static_cast<float>(i);
        bpos[i] = {fi * 0.73f, fi * -0.41f, fi * 0.19f, 1.0f};
        ba[i] = {std::sin(fi * 0.001f), std::cos(fi * 0.002f), std::sin(fi * 0.003f), 1.0f};
        bb[i] = {std::cos(fi * 0.001f), std::sin(fi * 0.002f), std::cos(fi * 0.003f), 1.0f};
    }
    FVioPcgJitParams bp{};
    bp.scale = 0.011f; bp.persistence = 0.5f; bp.seed = 9001u; bp.octaves = 4u; bp.multiply_existing = 1u;

    // Warmup
    FVioX64JitCompiler::ExecutePcgHashNoiseBatch(*pcg_noise_blk, bpos.data(), bd_jit.data(), kBenchN, &bp);
    RefPcgHashNoiseBatch(bpos.data(), bd_ref.data(), kBenchN, bp);

    constexpr int kPcgIters = 10;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kPcgIters; ++it) {
        FVioX64JitCompiler::ExecutePcgHashNoiseBatch(*pcg_noise_blk, bpos.data(), bd_jit.data(), kBenchN, &bp);
    }
    const double pcg_jit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kPcgIters;

    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kPcgIters; ++it) {
        RefPcgHashNoiseBatch(bpos.data(), bd_ref.data(), kBenchN, bp);
    }
    const double pcg_ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kPcgIters;
    const double pcg_speedup = (pcg_jit_ms > 1e-6) ? (pcg_ref_ms / pcg_jit_ms) : 0.0;

    constexpr int kVecIters = 100;
    auto bench_vec = [&](size_t oi, EVioNeonVecOp op, const char* label) {
        FVioX64JitCompiler::ExecuteVectorBatch(*vec_blks[oi], op, ba.data(), bb.data(), bout.data(), bs.data(), kBenchN, 1.25f);
        RefVectorBatch(op, ba.data(), bb.data(), bout.data(), bs.data(), kBenchN, 1.25f);
        auto s0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kVecIters; ++it) {
            FVioX64JitCompiler::ExecuteVectorBatch(*vec_blks[oi], op, ba.data(), bb.data(), bout.data(), bs.data(), kBenchN, 1.25f);
        }
        const double jms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count() / kVecIters;
        s0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kVecIters; ++it) {
            RefVectorBatch(op, ba.data(), bb.data(), bout.data(), bs.data(), kBenchN, 1.25f);
        }
        const double rms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count() / kVecIters;
        std::printf("  [X64Jit %s] n=%zu jit=%.4fms scalar=%.4fms speedup=%.2fx\n",
                    label, kBenchN, jms, rms, (jms > 1e-6) ? (rms / jms) : 0.0);
        return std::pair<double, double>{jms, rms};
    };

    std::printf("  [X64Jit PCG Noise 4-oct] n=%zu jit=%.4fms scalar=%.4fms speedup=%.2fx\n",
                kBenchN, pcg_jit_ms, pcg_ref_ms, pcg_speedup);
    auto mad_t = bench_vec(3, EVioNeonVecOp::Mad, "Mad");
    auto dot_t = bench_vec(4, EVioNeonVecOp::Dot, "Dot");
    auto nrm_t = bench_vec(7, EVioNeonVecOp::Normalize, "Normalize");

    if (has_avx2) {
        CHECK(pcg_jit_ms < pcg_ref_ms);
        CHECK(mad_t.first <= mad_t.second * 1.25);
        CHECK(dot_t.first <= dot_t.second * 1.25);
        CHECK(nrm_t.first <= nrm_t.second * 1.25);
    }
}
