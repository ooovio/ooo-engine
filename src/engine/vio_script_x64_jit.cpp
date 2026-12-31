#include "ooovio/vio_script_x64_jit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

#if defined(__x86_64__) || defined(_M_X64)
#define OOOVIO_X64_JIT_HOST 1
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#include <cpuid.h>
#endif
#include <immintrin.h>
#else
#define OOOVIO_X64_JIT_HOST 0
#endif

namespace ooovio {
namespace {

// x86-64 register IDs
constexpr uint8_t kRAX = 0, kRCX = 1, kRDX = 2;
[[maybe_unused]] constexpr uint8_t kRBX = 3;
constexpr uint8_t kRSP = 4, kRBP = 5, kRSI = 6, kRDI = 7;
[[maybe_unused]] constexpr uint8_t kR8  = 8, kR9  = 9, kR10 = 10, kR11 = 11;
constexpr uint8_t kR12 = 12, kR13 = 13, kR14 = 14, kR15 = 15;

// x86-64 condition codes (for 0F 8x / 0F 9x)
constexpr uint8_t kCC_B  = 0x2;
[[maybe_unused]] constexpr uint8_t kCC_AE = 0x3;
constexpr uint8_t kCC_E  = 0x4;
[[maybe_unused]] constexpr uint8_t kCC_NE = 0x5;
[[maybe_unused]] constexpr uint8_t kCC_BE = 0x6;
constexpr uint8_t kCC_A  = 0x7;
constexpr uint8_t kCC_L  = 0xC;
constexpr uint8_t kCC_LE = 0xE;
constexpr uint8_t kCC_G  = 0xF;

// Persistent registers assigned inside JIT body (callee-saved across C calls!)
//   r12 = regs base pointer
//   r13 = remaining watchdog steps
//   r14 = out_status pointer
//   r15 = scratch / return accumulator
//   rax, rcx, rdx, r10, r11 = caller-saved scratch
constexpr uint8_t kJitRegsBase   = kR12;
constexpr uint8_t kJitStepsLeft  = kR13;
constexpr uint8_t kJitStatusPtr  = kR14;

#if OOOVIO_X64_JIT_HOST
static uint64_t ReadXcr0Low() noexcept {
#ifdef _WIN32
    return _xgetbv(0);
#else
    uint32_t eax = 0u, edx = 0u;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0u));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

static bool HostSupportsAvx2FmaInternal() noexcept {
    static int s_avx2 = -1;
    if (s_avx2 >= 0) return s_avx2 != 0;
#ifdef _WIN32
    int info1[4]{}, info7[4]{};
    __cpuid(info1, 1);
    const bool osxsave = (info1[2] & (1 << 27)) != 0;
    const bool avx = (info1[2] & (1 << 28)) != 0;
    const bool fma = (info1[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma || (ReadXcr0Low() & 0x06ull) != 0x06ull) {
        s_avx2 = 0;
        return false;
    }
    __cpuidex(info7, 7, 0);
    s_avx2 = ((info7[1] & (1 << 5)) != 0) ? 1 : 0;
#else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) { s_avx2 = 0; return false; }
    const bool osxsave = (c & (1u << 27)) != 0u;
    const bool avx = (c & (1u << 28)) != 0u;
    const bool fma = (c & (1u << 12)) != 0u;
    if (!osxsave || !avx || !fma || (ReadXcr0Low() & 0x06ull) != 0x06ull) {
        s_avx2 = 0;
        return false;
    }
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        s_avx2 = ((b & (1u << 5)) != 0u) ? 1 : 0;
    } else {
        s_avx2 = 0;
    }
#endif
    return s_avx2 != 0;
}

static bool HostSupportsAvx512FInternal() noexcept {
    static int s_avx512 = -1;
    if (s_avx512 >= 0) return s_avx512 != 0;
    if (!HostSupportsAvx2FmaInternal() || (ReadXcr0Low() & 0xE6ull) != 0xE6ull) {
        s_avx512 = 0;
        return false;
    }
#ifdef _WIN32
    int info7[4]{};
    __cpuidex(info7, 7, 0);
    s_avx512 = ((info7[1] & (1 << 16)) != 0) ? 1 : 0;
#else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        s_avx512 = ((b & (1u << 16)) != 0u) ? 1 : 0;
    } else {
        s_avx512 = 0;
    }
#endif
    return s_avx512 != 0;
}

static bool HostSupportsSse41() noexcept {
    static int s_sse41 = -1;
    if (s_sse41 >= 0) return s_sse41 != 0;
#ifdef _WIN32
    int info[4]{};
    __cpuid(info, 1);
    s_sse41 = ((info[2] & (1 << 19)) != 0) ? 1 : 0;
#else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid(1, &a, &b, &c, &d)) {
        s_sse41 = ((c & (1u << 19)) != 0u) ? 1 : 0;
    } else {
        s_sse41 = 0;
    }
#endif
    return s_sse41 != 0;
}

static double X64TrampolineSin(double x) noexcept { return std::sin(x); }
static double X64TrampolineCos(double x) noexcept { return std::cos(x); }

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sse4.1")))
#endif
static inline __m128 X64Hash3Sse41(__m128i ix, __m128i iy, __m128i iz, __m128i vs,
                                   __m128i c_px, __m128i c_py, __m128i c_pz,
                                   __m128i c_m1, __m128i c_m2, __m128i c_one,
                                   __m128 v_inv) noexcept {
    __m128i h = _mm_xor_si128(_mm_xor_si128(_mm_mullo_epi32(ix, c_px), _mm_mullo_epi32(iy, c_py)),
                              _mm_xor_si128(_mm_mullo_epi32(iz, c_pz), vs));
    h = _mm_mullo_epi32(_mm_xor_si128(h, _mm_srli_epi32(h, 15)), c_m1);
    h = _mm_mullo_epi32(_mm_xor_si128(h, _mm_srli_epi32(h, 13)), c_m2);
    h = _mm_xor_si128(h, _mm_srli_epi32(h, 16));
    __m128i hi = _mm_srli_epi32(h, 1);
    __m128 f = _mm_mul_ps(_mm_cvtepi32_ps(hi), _mm_set1_ps(2.0f / 4294967296.0f));
    return _mm_add_ps(f, _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(h, c_one)), v_inv));
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sse4.1")))
#endif
static size_t X64PcgHashNoiseBatchSse41(const FVioSimdVec4* positions,
                                        float* io_densities,
                                        size_t count,
                                        float scale,
                                        float pers,
                                        uint32_t octaves,
                                        uint32_t seed_base,
                                        bool mul_existing) noexcept {
    const __m128 v_one = _mm_set1_ps(1.0f);
    const __m128 v_zero = _mm_setzero_ps();
    const __m128 v_three = _mm_set1_ps(3.0f);
    const __m128 v_two = _mm_set1_ps(2.0f);
    const __m128 v_inv = _mm_set1_ps(1.0f / 4294967296.0f);
    const __m128i c_px = _mm_set1_epi32(static_cast<int32_t>(73856093u));
    const __m128i c_py = _mm_set1_epi32(static_cast<int32_t>(19349663u));
    const __m128i c_pz = _mm_set1_epi32(static_cast<int32_t>(83492791u));
    const __m128i c_m1 = _mm_set1_epi32(static_cast<int32_t>(0x27d4eb2du));
    const __m128i c_m2 = _mm_set1_epi32(static_cast<int32_t>(0x165667b1u));
    const __m128i c_one = _mm_set1_epi32(1);

    size_t i = 0;
    for (; i + 4u <= count; i += 4u) {
        const __m128 px = _mm_set_ps(positions[i + 3].x, positions[i + 2].x, positions[i + 1].x, positions[i + 0].x);
        const __m128 py = _mm_set_ps(positions[i + 3].y, positions[i + 2].y, positions[i + 1].y, positions[i + 0].y);
        const __m128 pz = _mm_set_ps(positions[i + 3].z, positions[i + 2].z, positions[i + 1].z, positions[i + 0].z);
        __m128 freq = _mm_set1_ps(scale);
        __m128 amp = v_one;
        __m128 sum = v_zero;
        __m128 norm = v_zero;

        for (uint32_t o = 0; o < octaves; ++o) {
            const __m128i vseed = _mm_set1_epi32(static_cast<int32_t>(seed_base + o * 0x9E3779B9u));
            const __m128 sx = _mm_mul_ps(px, freq);
            const __m128 sy = _mm_mul_ps(py, freq);
            const __m128 sz = _mm_mul_ps(pz, freq);
            const __m128 fx0 = _mm_floor_ps(sx);
            const __m128 fy0 = _mm_floor_ps(sy);
            const __m128 fz0 = _mm_floor_ps(sz);
            const __m128i ix = _mm_cvtps_epi32(fx0);
            const __m128i iy = _mm_cvtps_epi32(fy0);
            const __m128i iz = _mm_cvtps_epi32(fz0);
            const __m128 ux = _mm_sub_ps(sx, fx0);
            const __m128 uy = _mm_sub_ps(sy, fy0);
            const __m128 uz = _mm_sub_ps(sz, fz0);
            const __m128 su = _mm_mul_ps(_mm_mul_ps(ux, ux), _mm_sub_ps(v_three, _mm_mul_ps(v_two, ux)));
            const __m128 sv = _mm_mul_ps(_mm_mul_ps(uy, uy), _mm_sub_ps(v_three, _mm_mul_ps(v_two, uy)));
            const __m128 sw = _mm_mul_ps(_mm_mul_ps(uz, uz), _mm_sub_ps(v_three, _mm_mul_ps(v_two, uz)));

            const __m128i ix1 = _mm_add_epi32(ix, c_one);
            const __m128i iy1 = _mm_add_epi32(iy, c_one);
            const __m128i iz1 = _mm_add_epi32(iz, c_one);

            const __m128 c000 = X64Hash3Sse41(ix,  iy,  iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m128 c100 = X64Hash3Sse41(ix1, iy,  iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m128 c010 = X64Hash3Sse41(ix,  iy1, iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m128 c110 = X64Hash3Sse41(ix1, iy1, iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m128 c001 = X64Hash3Sse41(ix,  iy,  iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m128 c101 = X64Hash3Sse41(ix1, iy,  iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m128 c011 = X64Hash3Sse41(ix,  iy1, iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m128 c111 = X64Hash3Sse41(ix1, iy1, iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);

            const __m128 x00 = _mm_add_ps(c000, _mm_mul_ps(su, _mm_sub_ps(c100, c000)));
            const __m128 x10 = _mm_add_ps(c010, _mm_mul_ps(su, _mm_sub_ps(c110, c010)));
            const __m128 x01 = _mm_add_ps(c001, _mm_mul_ps(su, _mm_sub_ps(c101, c001)));
            const __m128 x11 = _mm_add_ps(c011, _mm_mul_ps(su, _mm_sub_ps(c111, c011)));
            const __m128 y0  = _mm_add_ps(x00, _mm_mul_ps(sv, _mm_sub_ps(x10, x00)));
            const __m128 y1  = _mm_add_ps(x01, _mm_mul_ps(sv, _mm_sub_ps(x11, x01)));
            const __m128 nval = _mm_add_ps(y0, _mm_mul_ps(sw, _mm_sub_ps(y1, y0)));

            sum = _mm_add_ps(sum, _mm_mul_ps(nval, amp));
            norm = _mm_add_ps(norm, amp);
            freq = _mm_mul_ps(freq, v_two);
            amp = _mm_mul_ps(amp, _mm_set1_ps(pers));
        }

        __m128 out = _mm_min_ps(v_one, _mm_max_ps(v_zero, _mm_div_ps(sum, norm)));
        if (mul_existing) {
            out = _mm_mul_ps(out, _mm_loadu_ps(io_densities + i));
        }
        _mm_storeu_ps(io_densities + i, out);
    }
    return i;
}

// ============================================================================
// 8-wide AVX2 + FMA standalone kernels (zero nested lambdas for Linux Clang)
// ============================================================================
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
static inline void LoadVec4x8ToSoa(const FVioSimdVec4* p, __m256& vx, __m256& vy, __m256& vz) noexcept {
    // Lane order: [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]
    const __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&p[0].x)), _mm_loadu_ps(&p[4].x), 1);
    const __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&p[1].x)), _mm_loadu_ps(&p[5].x), 1);
    const __m256 r2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&p[2].x)), _mm_loadu_ps(&p[6].x), 1);
    const __m256 r3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&p[3].x)), _mm_loadu_ps(&p[7].x), 1);
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    vx = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    vy = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    vz = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
static inline void StoreSoaToVec4x8(FVioSimdVec4* out, __m256 ox, __m256 oy, __m256 oz) noexcept {
    const __m256 vz0 = _mm256_setzero_ps();
    const __m256 u0 = _mm256_unpacklo_ps(ox, oy);
    const __m256 u1 = _mm256_unpackhi_ps(ox, oy);
    const __m256 u2 = _mm256_unpacklo_ps(oz, vz0);
    const __m256 u3 = _mm256_unpackhi_ps(oz, vz0);
    const __m256 o04 = _mm256_shuffle_ps(u0, u2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 o15 = _mm256_shuffle_ps(u0, u2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 o26 = _mm256_shuffle_ps(u1, u3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 o37 = _mm256_shuffle_ps(u1, u3, _MM_SHUFFLE(3, 2, 3, 2));
    _mm_storeu_ps(&out[0].x, _mm256_castps256_ps128(o04));
    _mm_storeu_ps(&out[4].x, _mm256_extractf128_ps(o04, 1));
    _mm_storeu_ps(&out[1].x, _mm256_castps256_ps128(o15));
    _mm_storeu_ps(&out[5].x, _mm256_extractf128_ps(o15, 1));
    _mm_storeu_ps(&out[2].x, _mm256_castps256_ps128(o26));
    _mm_storeu_ps(&out[6].x, _mm256_extractf128_ps(o26, 1));
    _mm_storeu_ps(&out[3].x, _mm256_castps256_ps128(o37));
    _mm_storeu_ps(&out[7].x, _mm256_extractf128_ps(o37, 1));
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
static inline __m256 X64Hash3Avx2(__m256i ix, __m256i iy, __m256i iz, __m256i vs,
                                  __m256i c_px, __m256i c_py, __m256i c_pz,
                                  __m256i c_m1, __m256i c_m2, __m256i c_one,
                                  __m256 v_inv) noexcept {
    __m256i h = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_mullo_epi32(ix, c_px), _mm256_mullo_epi32(iy, c_py)),
        _mm256_xor_si256(_mm256_mullo_epi32(iz, c_pz), vs));
    h = _mm256_mullo_epi32(_mm256_xor_si256(h, _mm256_srli_epi32(h, 15)), c_m1);
    h = _mm256_mullo_epi32(_mm256_xor_si256(h, _mm256_srli_epi32(h, 13)), c_m2);
    h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 16));
    __m256i hi = _mm256_srli_epi32(h, 1);
    __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(hi), _mm256_set1_ps(2.0f / 4294967296.0f));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(h, c_one)), v_inv, f);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
static size_t X64PcgHashNoiseBatchAvx2(const FVioSimdVec4* positions,
                                       float* io_densities,
                                       size_t count,
                                       float scale,
                                       float pers,
                                       uint32_t octaves,
                                       uint32_t seed_base,
                                       bool mul_existing) noexcept {
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_three = _mm256_set1_ps(3.0f);
    const __m256 v_two = _mm256_set1_ps(2.0f);
    const __m256 v_neg_two = _mm256_set1_ps(-2.0f);
    const __m256 v_inv = _mm256_set1_ps(1.0f / 4294967296.0f);
    const __m256 v_pers = _mm256_set1_ps(pers);
    const __m256i c_px = _mm256_set1_epi32(static_cast<int32_t>(73856093u));
    const __m256i c_py = _mm256_set1_epi32(static_cast<int32_t>(19349663u));
    const __m256i c_pz = _mm256_set1_epi32(static_cast<int32_t>(83492791u));
    const __m256i c_m1 = _mm256_set1_epi32(static_cast<int32_t>(0x27d4eb2du));
    const __m256i c_m2 = _mm256_set1_epi32(static_cast<int32_t>(0x165667b1u));
    const __m256i c_one = _mm256_set1_epi32(1);

    size_t i = 0;
    for (; i + 8u <= count; i += 8u) {
        __m256 px, py, pz;
        LoadVec4x8ToSoa(positions + i, px, py, pz);
        __m256 freq = _mm256_set1_ps(scale);
        __m256 amp = v_one;
        __m256 sum = v_zero;
        __m256 norm = v_zero;

        for (uint32_t o = 0; o < octaves; ++o) {
            const __m256i vseed = _mm256_set1_epi32(static_cast<int32_t>(seed_base + o * 0x9E3779B9u));
            const __m256 sx = _mm256_mul_ps(px, freq);
            const __m256 sy = _mm256_mul_ps(py, freq);
            const __m256 sz = _mm256_mul_ps(pz, freq);
            const __m256 fx0 = _mm256_floor_ps(sx);
            const __m256 fy0 = _mm256_floor_ps(sy);
            const __m256 fz0 = _mm256_floor_ps(sz);
            const __m256i ix = _mm256_cvtps_epi32(fx0);
            const __m256i iy = _mm256_cvtps_epi32(fy0);
            const __m256i iz = _mm256_cvtps_epi32(fz0);
            const __m256 ux = _mm256_sub_ps(sx, fx0);
            const __m256 uy = _mm256_sub_ps(sy, fy0);
            const __m256 uz = _mm256_sub_ps(sz, fz0);
            const __m256 su = _mm256_mul_ps(_mm256_mul_ps(ux, ux), _mm256_fmadd_ps(v_neg_two, ux, v_three));
            const __m256 sv = _mm256_mul_ps(_mm256_mul_ps(uy, uy), _mm256_fmadd_ps(v_neg_two, uy, v_three));
            const __m256 sw = _mm256_mul_ps(_mm256_mul_ps(uz, uz), _mm256_fmadd_ps(v_neg_two, uz, v_three));

            const __m256i ix1 = _mm256_add_epi32(ix, c_one);
            const __m256i iy1 = _mm256_add_epi32(iy, c_one);
            const __m256i iz1 = _mm256_add_epi32(iz, c_one);

            const __m256 c000 = X64Hash3Avx2(ix,  iy,  iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m256 c100 = X64Hash3Avx2(ix1, iy,  iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m256 c010 = X64Hash3Avx2(ix,  iy1, iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m256 c110 = X64Hash3Avx2(ix1, iy1, iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m256 c001 = X64Hash3Avx2(ix,  iy,  iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m256 c101 = X64Hash3Avx2(ix1, iy,  iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m256 c011 = X64Hash3Avx2(ix,  iy1, iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m256 c111 = X64Hash3Avx2(ix1, iy1, iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);

            const __m256 x00 = _mm256_fmadd_ps(su, _mm256_sub_ps(c100, c000), c000);
            const __m256 x10 = _mm256_fmadd_ps(su, _mm256_sub_ps(c110, c010), c010);
            const __m256 x01 = _mm256_fmadd_ps(su, _mm256_sub_ps(c101, c001), c001);
            const __m256 x11 = _mm256_fmadd_ps(su, _mm256_sub_ps(c111, c011), c011);
            const __m256 y0  = _mm256_fmadd_ps(sv, _mm256_sub_ps(x10, x00), x00);
            const __m256 y1  = _mm256_fmadd_ps(sv, _mm256_sub_ps(x11, x01), x01);
            const __m256 nval = _mm256_fmadd_ps(sw, _mm256_sub_ps(y1, y0), y0);

            sum = _mm256_fmadd_ps(nval, amp, sum);
            norm = _mm256_add_ps(norm, amp);
            freq = _mm256_mul_ps(freq, v_two);
            amp = _mm256_mul_ps(amp, v_pers);
        }

        __m256 out = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_div_ps(sum, norm)));
        if (mul_existing) {
            out = _mm256_mul_ps(out, _mm256_loadu_ps(io_densities + i));
        }
        _mm256_storeu_ps(io_densities + i, out);
    }
    return i;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
static size_t X64PcgTransformFilterBatchAvx2(const FVioSimdVec4* in_pos,
                                             const float* in_dens,
                                             FVioSimdVec4* out_pos,
                                             uint8_t* out_keep,
                                             size_t count,
                                             float lo,
                                             float hi,
                                             bool invert,
                                             const float scale_xyz[4],
                                             const float offset_xyz[4],
                                             size_t& io_kept) noexcept {
    const __m128 sc128 = _mm_loadu_ps(scale_xyz);
    const __m128 of128 = _mm_loadu_ps(offset_xyz);
    const __m256 sc256 = _mm256_set_m128(sc128, sc128);
    const __m256 of256 = _mm256_set_m128(of128, of128);
    const __m256 v_lo = _mm256_set1_ps(lo);
    const __m256 v_hi = _mm256_set1_ps(hi);

    size_t i = 0;
    for (; i + 8u <= count; i += 8u) {
        for (size_t k = 0; k < 8u; k += 2u) {
            const __m256 p = _mm256_loadu_ps(&in_pos[i + k].x);
            _mm256_storeu_ps(&out_pos[i + k].x, _mm256_fmadd_ps(p, sc256, of256));
        }
        const __m256 d = _mm256_loadu_ps(in_dens + i);
        const __m256 in_r = _mm256_and_ps(_mm256_cmp_ps(d, v_lo, _CMP_GE_OQ),
                                          _mm256_cmp_ps(d, v_hi, _CMP_LE_OQ));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(in_r));
        if (invert) mask = (~mask) & 0xFFu;
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint8_t keep = static_cast<uint8_t>((mask >> k) & 1u);
            out_keep[i + k] = keep;
            io_kept += keep;
        }
    }
    return i;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
static size_t X64VectorBatchAvx2(EVioNeonVecOp op,
                                 const FVioSimdVec4* a,
                                 const FVioSimdVec4* b,
                                 FVioSimdVec4* out,
                                 float* out_scalars,
                                 size_t count,
                                 float param) noexcept {
    size_t i = 0;
    const __m256 v_param = _mm256_set1_ps(param);
    if (op == EVioNeonVecOp::Add && b && out) {
        for (; i + 2u <= count; i += 2u) {
            _mm256_storeu_ps(&out[i].x, _mm256_add_ps(_mm256_loadu_ps(&a[i].x), _mm256_loadu_ps(&b[i].x)));
        }
    } else if (op == EVioNeonVecOp::Sub && b && out) {
        for (; i + 2u <= count; i += 2u) {
            _mm256_storeu_ps(&out[i].x, _mm256_sub_ps(_mm256_loadu_ps(&a[i].x), _mm256_loadu_ps(&b[i].x)));
        }
    } else if (op == EVioNeonVecOp::Scale && out) {
        for (; i + 2u <= count; i += 2u) {
            _mm256_storeu_ps(&out[i].x, _mm256_mul_ps(_mm256_loadu_ps(&a[i].x), v_param));
        }
    } else if (op == EVioNeonVecOp::Mad && b && out) {
        for (; i + 2u <= count; i += 2u) {
            _mm256_storeu_ps(&out[i].x, _mm256_fmadd_ps(_mm256_loadu_ps(&a[i].x), v_param, _mm256_loadu_ps(&b[i].x)));
        }
    } else if (op == EVioNeonVecOp::Lerp && b && out) {
        for (; i + 2u <= count; i += 2u) {
            const __m256 va = _mm256_loadu_ps(&a[i].x);
            const __m256 vb = _mm256_loadu_ps(&b[i].x);
            _mm256_storeu_ps(&out[i].x, _mm256_fmadd_ps(_mm256_sub_ps(vb, va), v_param, va));
        }
    } else if (op == EVioNeonVecOp::Dot && b && out_scalars) {
        for (; i + 8u <= count; i += 8u) {
            __m256 ax, ay, az, bx, by, bz;
            LoadVec4x8ToSoa(a + i, ax, ay, az);
            LoadVec4x8ToSoa(b + i, bx, by, bz);
            const __m256 d = _mm256_fmadd_ps(az, bz, _mm256_fmadd_ps(ay, by, _mm256_mul_ps(ax, bx)));
            _mm256_storeu_ps(out_scalars + i, d);
        }
    } else if (op == EVioNeonVecOp::Length && out_scalars) {
        for (; i + 8u <= count; i += 8u) {
            __m256 ax, ay, az;
            LoadVec4x8ToSoa(a + i, ax, ay, az);
            const __m256 sq = _mm256_fmadd_ps(az, az, _mm256_fmadd_ps(ay, ay, _mm256_mul_ps(ax, ax)));
            _mm256_storeu_ps(out_scalars + i, _mm256_sqrt_ps(sq));
        }
    } else if (op == EVioNeonVecOp::Normalize && out) {
        const __m256 v_one = _mm256_set1_ps(1.0f);
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_eps = _mm256_set1_ps(1e-12f);
        for (; i + 8u <= count; i += 8u) {
            __m256 ax, ay, az;
            LoadVec4x8ToSoa(a + i, ax, ay, az);
            const __m256 len = _mm256_sqrt_ps(_mm256_fmadd_ps(az, az, _mm256_fmadd_ps(ay, ay, _mm256_mul_ps(ax, ax))));
            const __m256 valid = _mm256_cmp_ps(len, v_eps, _CMP_GT_OQ);
            const __m256 inv = _mm256_blendv_ps(v_zero, _mm256_div_ps(v_one, _mm256_max_ps(len, v_eps)), valid);
            StoreSoaToVec4x8(out + i, _mm256_mul_ps(ax, inv), _mm256_mul_ps(ay, inv), _mm256_mul_ps(az, inv));
        }
    } else if (op == EVioNeonVecOp::Cross && b && out) {
        for (; i + 8u <= count; i += 8u) {
            __m256 ax, ay, az, bx, by, bz;
            LoadVec4x8ToSoa(a + i, ax, ay, az);
            LoadVec4x8ToSoa(b + i, bx, by, bz);
            StoreSoaToVec4x8(out + i,
                             _mm256_fmsub_ps(ay, bz, _mm256_mul_ps(az, by)),
                             _mm256_fmsub_ps(az, bx, _mm256_mul_ps(ax, bz)),
                             _mm256_fmsub_ps(ax, by, _mm256_mul_ps(ay, bx)));
        }
    }
    return i;
}

// ============================================================================
// 16-wide AVX-512F standalone kernels (runtime CPUID + OSXSAVE gated)
// ============================================================================
#if defined(__GNUC__) || defined(__clang__) || (defined(_MSC_VER) && _MSC_VER >= 1920)
#define OOOVIO_HAS_AVX512_INTRIN 1
#else
#define OOOVIO_HAS_AVX512_INTRIN 0
#endif

#if OOOVIO_HAS_AVX512_INTRIN
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
static inline __m512 X64Hash3Avx512(__m512i ix, __m512i iy, __m512i iz, __m512i vs,
                                    __m512i c_px, __m512i c_py, __m512i c_pz,
                                    __m512i c_m1, __m512i c_m2, __m512i c_one,
                                    __m512 v_inv) noexcept {
    __m512i h = _mm512_xor_si512(
        _mm512_xor_si512(_mm512_mullo_epi32(ix, c_px), _mm512_mullo_epi32(iy, c_py)),
        _mm512_xor_si512(_mm512_mullo_epi32(iz, c_pz), vs));
    h = _mm512_mullo_epi32(_mm512_xor_si512(h, _mm512_srli_epi32(h, 15)), c_m1);
    h = _mm512_mullo_epi32(_mm512_xor_si512(h, _mm512_srli_epi32(h, 13)), c_m2);
    h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 16));
    __m512i hi = _mm512_srli_epi32(h, 1);
    __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(hi), _mm512_set1_ps(2.0f / 4294967296.0f));
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(h, c_one)), v_inv, f);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
static size_t X64PcgHashNoiseBatchAvx512(const FVioSimdVec4* positions,
                                         float* io_densities,
                                         size_t count,
                                         float scale,
                                         float pers,
                                         uint32_t octaves,
                                         uint32_t seed_base,
                                         bool mul_existing) noexcept {
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_three = _mm512_set1_ps(3.0f);
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_neg_two = _mm512_set1_ps(-2.0f);
    const __m512 v_inv = _mm512_set1_ps(1.0f / 4294967296.0f);
    const __m512 v_pers = _mm512_set1_ps(pers);
    const __m512i c_px = _mm512_set1_epi32(static_cast<int32_t>(73856093u));
    const __m512i c_py = _mm512_set1_epi32(static_cast<int32_t>(19349663u));
    const __m512i c_pz = _mm512_set1_epi32(static_cast<int32_t>(83492791u));
    const __m512i c_m1 = _mm512_set1_epi32(static_cast<int32_t>(0x27d4eb2du));
    const __m512i c_m2 = _mm512_set1_epi32(static_cast<int32_t>(0x165667b1u));
    const __m512i c_one = _mm512_set1_epi32(1);

    size_t i = 0;
    for (; i + 16u <= count; i += 16u) {
        alignas(64) float ax[16], ay[16], az[16];
        for (size_t k = 0; k < 16u; ++k) {
            ax[k] = positions[i + k].x;
            ay[k] = positions[i + k].y;
            az[k] = positions[i + k].z;
        }
        const __m512 px = _mm512_load_ps(ax);
        const __m512 py = _mm512_load_ps(ay);
        const __m512 pz = _mm512_load_ps(az);
        __m512 freq = _mm512_set1_ps(scale);
        __m512 amp = v_one;
        __m512 sum = v_zero;
        __m512 norm = v_zero;

        for (uint32_t o = 0; o < octaves; ++o) {
            const __m512i vseed = _mm512_set1_epi32(static_cast<int32_t>(seed_base + o * 0x9E3779B9u));
            const __m512 sx = _mm512_mul_ps(px, freq);
            const __m512 sy = _mm512_mul_ps(py, freq);
            const __m512 sz = _mm512_mul_ps(pz, freq);
            const __m512 fx0 = _mm512_roundscale_ps(sx, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
            const __m512 fy0 = _mm512_roundscale_ps(sy, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
            const __m512 fz0 = _mm512_roundscale_ps(sz, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
            const __m512i ix = _mm512_cvtps_epi32(fx0);
            const __m512i iy = _mm512_cvtps_epi32(fy0);
            const __m512i iz = _mm512_cvtps_epi32(fz0);
            const __m512 ux = _mm512_sub_ps(sx, fx0);
            const __m512 uy = _mm512_sub_ps(sy, fy0);
            const __m512 uz = _mm512_sub_ps(sz, fz0);
            const __m512 su = _mm512_mul_ps(_mm512_mul_ps(ux, ux), _mm512_fmadd_ps(v_neg_two, ux, v_three));
            const __m512 sv = _mm512_mul_ps(_mm512_mul_ps(uy, uy), _mm512_fmadd_ps(v_neg_two, uy, v_three));
            const __m512 sw = _mm512_mul_ps(_mm512_mul_ps(uz, uz), _mm512_fmadd_ps(v_neg_two, uz, v_three));
            const __m512i ix1 = _mm512_add_epi32(ix, c_one);
            const __m512i iy1 = _mm512_add_epi32(iy, c_one);
            const __m512i iz1 = _mm512_add_epi32(iz, c_one);

            const __m512 c000 = X64Hash3Avx512(ix,  iy,  iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m512 c100 = X64Hash3Avx512(ix1, iy,  iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m512 c010 = X64Hash3Avx512(ix,  iy1, iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m512 c110 = X64Hash3Avx512(ix1, iy1, iz,  vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m512 c001 = X64Hash3Avx512(ix,  iy,  iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m512 c101 = X64Hash3Avx512(ix1, iy,  iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m512 c011 = X64Hash3Avx512(ix,  iy1, iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);
            const __m512 c111 = X64Hash3Avx512(ix1, iy1, iz1, vseed, c_px, c_py, c_pz, c_m1, c_m2, c_one, v_inv);

            const __m512 x00 = _mm512_fmadd_ps(su, _mm512_sub_ps(c100, c000), c000);
            const __m512 x10 = _mm512_fmadd_ps(su, _mm512_sub_ps(c110, c010), c010);
            const __m512 x01 = _mm512_fmadd_ps(su, _mm512_sub_ps(c101, c001), c001);
            const __m512 x11 = _mm512_fmadd_ps(su, _mm512_sub_ps(c111, c011), c011);
            const __m512 y0  = _mm512_fmadd_ps(sv, _mm512_sub_ps(x10, x00), x00);
            const __m512 y1  = _mm512_fmadd_ps(sv, _mm512_sub_ps(x11, x01), x01);
            const __m512 nval = _mm512_fmadd_ps(sw, _mm512_sub_ps(y1, y0), y0);

            sum = _mm512_fmadd_ps(nval, amp, sum);
            norm = _mm512_add_ps(norm, amp);
            freq = _mm512_mul_ps(freq, v_two);
            amp = _mm512_mul_ps(amp, v_pers);
        }

        __m512 out = _mm512_min_ps(v_one, _mm512_max_ps(v_zero, _mm512_div_ps(sum, norm)));
        if (mul_existing) out = _mm512_mul_ps(out, _mm512_loadu_ps(io_densities + i));
        _mm512_storeu_ps(io_densities + i, out);
    }
    return i;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
static size_t X64PcgTransformFilterBatchAvx512(const FVioSimdVec4* in_pos,
                                               const float* in_dens,
                                               FVioSimdVec4* out_pos,
                                               uint8_t* out_keep,
                                               size_t count,
                                               float lo,
                                               float hi,
                                               bool invert,
                                               const float scale_xyz[4],
                                               const float offset_xyz[4],
                                               size_t& io_kept) noexcept {
    const __m512 sc = _mm512_set_ps(
        scale_xyz[3], scale_xyz[2], scale_xyz[1], scale_xyz[0],
        scale_xyz[3], scale_xyz[2], scale_xyz[1], scale_xyz[0],
        scale_xyz[3], scale_xyz[2], scale_xyz[1], scale_xyz[0],
        scale_xyz[3], scale_xyz[2], scale_xyz[1], scale_xyz[0]);
    const __m512 of = _mm512_set_ps(
        offset_xyz[3], offset_xyz[2], offset_xyz[1], offset_xyz[0],
        offset_xyz[3], offset_xyz[2], offset_xyz[1], offset_xyz[0],
        offset_xyz[3], offset_xyz[2], offset_xyz[1], offset_xyz[0],
        offset_xyz[3], offset_xyz[2], offset_xyz[1], offset_xyz[0]);
    const __m512 v_lo = _mm512_set1_ps(lo);
    const __m512 v_hi = _mm512_set1_ps(hi);

    size_t i = 0;
    for (; i + 16u <= count; i += 16u) {
        for (size_t k = 0; k < 16u; k += 4u) {
            const __m512 p = _mm512_loadu_ps(&in_pos[i + k].x);
            _mm512_storeu_ps(&out_pos[i + k].x, _mm512_fmadd_ps(p, sc, of));
        }
        const __m512 d = _mm512_loadu_ps(in_dens + i);
        __mmask16 mask = _mm512_cmp_ps_mask(d, v_lo, _CMP_GE_OQ) &
                         _mm512_cmp_ps_mask(d, v_hi, _CMP_LE_OQ);
        if (invert) mask = static_cast<__mmask16>(~mask);
        for (uint32_t k = 0; k < 16u; ++k) {
            const uint8_t keep = static_cast<uint8_t>((mask >> k) & 1u);
            out_keep[i + k] = keep;
            io_kept += keep;
        }
    }
    return i;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
static size_t X64VectorBatchAvx512(EVioNeonVecOp op,
                                   const FVioSimdVec4* a,
                                   const FVioSimdVec4* b,
                                   FVioSimdVec4* out,
                                   float* /*out_scalars*/,
                                   size_t count,
                                   float param) noexcept {
    size_t i = 0;
    const __m512 v_param = _mm512_set1_ps(param);
    if (op == EVioNeonVecOp::Add && b && out) {
        for (; i + 4u <= count; i += 4u) {
            _mm512_storeu_ps(&out[i].x, _mm512_add_ps(_mm512_loadu_ps(&a[i].x), _mm512_loadu_ps(&b[i].x)));
        }
    } else if (op == EVioNeonVecOp::Sub && b && out) {
        for (; i + 4u <= count; i += 4u) {
            _mm512_storeu_ps(&out[i].x, _mm512_sub_ps(_mm512_loadu_ps(&a[i].x), _mm512_loadu_ps(&b[i].x)));
        }
    } else if (op == EVioNeonVecOp::Scale && out) {
        for (; i + 4u <= count; i += 4u) {
            _mm512_storeu_ps(&out[i].x, _mm512_mul_ps(_mm512_loadu_ps(&a[i].x), v_param));
        }
    } else if (op == EVioNeonVecOp::Mad && b && out) {
        for (; i + 4u <= count; i += 4u) {
            _mm512_storeu_ps(&out[i].x, _mm512_fmadd_ps(_mm512_loadu_ps(&a[i].x), v_param, _mm512_loadu_ps(&b[i].x)));
        }
    } else if (op == EVioNeonVecOp::Lerp && b && out) {
        for (; i + 4u <= count; i += 4u) {
            const __m512 va = _mm512_loadu_ps(&a[i].x);
            const __m512 vb = _mm512_loadu_ps(&b[i].x);
            _mm512_storeu_ps(&out[i].x, _mm512_fmadd_ps(_mm512_sub_ps(vb, va), v_param, va));
        }
    }
    return i;
}
#endif

// Fast scalar/SIMD vector kernels called via emitted x86-64 stub trampoline on non-AVX2 or complex ops,
// and direct emitted x86-64 SSE2/AVX machine code for pure-numeric script & batch ops.
static void X64PcgHashNoiseBatchImpl(const FVioSimdVec4* positions,
                                     float* io_densities,
                                     size_t count,
                                     const FVioPcgJitParams* params) noexcept {
    if (!positions || !io_densities || !params || count == 0u) return;
    const float scale = (params->scale > 0.f) ? params->scale : 0.005f;
    const float pers = std::clamp(params->persistence, 0.01f, 1.0f);
    const uint32_t octaves = std::clamp(params->octaves, 1u, 8u);
    const uint32_t seed_base = params->seed;
    const bool mul_existing = (params->multiply_existing != 0u);

    size_t i = 0;
#if OOOVIO_HAS_AVX512_INTRIN
    if (HostSupportsAvx512FInternal()) {
        i = X64PcgHashNoiseBatchAvx512(positions, io_densities, count, scale, pers, octaves, seed_base, mul_existing);
    }
#endif
    if (i < count && HostSupportsAvx2FmaInternal()) {
        i += X64PcgHashNoiseBatchAvx2(positions + i, io_densities + i, count - i, scale, pers, octaves, seed_base, mul_existing);
    }
    if (i < count && HostSupportsSse41()) {
        i += X64PcgHashNoiseBatchSse41(positions + i, io_densities + i, count - i, scale, pers, octaves, seed_base, mul_existing);
    }

    for (; i < count; ++i) {
        float freq = scale;
        float amp = 1.0f;
        float sum = 0.0f;
        float norm = 0.0f;
        auto h1 = [](int32_t ix, int32_t iy, int32_t iz, uint32_t s) -> float {
            uint32_t h = (static_cast<uint32_t>(ix) * 73856093u) ^
                         (static_cast<uint32_t>(iy) * 19349663u) ^
                         (static_cast<uint32_t>(iz) * 83492791u) ^ s;
            h = (h ^ (h >> 15)) * 0x27d4eb2du;
            h = (h ^ (h >> 13)) * 0x165667b1u;
            h ^= (h >> 16);
            return static_cast<float>(h) * (1.0f / 4294967296.0f);
        };
        for (uint32_t o = 0; o < octaves; ++o) {
            uint32_t s = seed_base + o * 0x9E3779B9u;
            float sx = positions[i].x * freq;
            float sy = positions[i].y * freq;
            float sz = positions[i].z * freq;
            float fx = std::floor(sx), fy = std::floor(sy), fz = std::floor(sz);
            int32_t ix = static_cast<int32_t>(fx), iy = static_cast<int32_t>(fy), iz = static_cast<int32_t>(fz);
            float ux = sx - fx, uy = sy - fy, uz = sz - fz;
            ux = ux * ux * (3.0f - 2.0f * ux);
            uy = uy * uy * (3.0f - 2.0f * uy);
            uz = uz * uz * (3.0f - 2.0f * uz);
            float x00 = h1(ix, iy, iz, s) + ux * (h1(ix + 1, iy, iz, s) - h1(ix, iy, iz, s));
            float x10 = h1(ix, iy + 1, iz, s) + ux * (h1(ix + 1, iy + 1, iz, s) - h1(ix, iy + 1, iz, s));
            float x01 = h1(ix, iy, iz + 1, s) + ux * (h1(ix + 1, iy, iz + 1, s) - h1(ix, iy, iz + 1, s));
            float x11 = h1(ix, iy + 1, iz + 1, s) + ux * (h1(ix + 1, iy + 1, iz + 1, s) - h1(ix, iy + 1, iz + 1, s));
            float y0 = x00 + uy * (x10 - x00);
            float y1 = x01 + uy * (x11 - x01);
            sum += (y0 + uz * (y1 - y0)) * amp;
            norm += amp;
            freq *= 2.0f;
            amp *= pers;
        }
        float v = std::clamp(sum / std::max(norm, 1e-6f), 0.0f, 1.0f);
        io_densities[i] = mul_existing ? (io_densities[i] * v) : v;
    }
}

static size_t X64PcgTransformFilterBatchImpl(const FVioSimdVec4* in_pos,
                                             const float* in_dens,
                                             FVioSimdVec4* out_pos,
                                             uint8_t* out_keep,
                                             size_t count,
                                             const FVioPcgJitParams* params) noexcept {
    if (!in_pos || !in_dens || !out_pos || !out_keep || !params || count == 0u) return 0u;
    const float lo = params->min_density;
    const float hi = params->max_density;
    const bool invert = (params->invert_filter != 0u);
    size_t kept = 0u;

#if OOOVIO_X64_JIT_HOST
    size_t i = 0;
#if OOOVIO_HAS_AVX512_INTRIN
    if (HostSupportsAvx512FInternal()) {
        i = X64PcgTransformFilterBatchAvx512(in_pos, in_dens, out_pos, out_keep, count, lo, hi, invert,
                                             params->scale_xyz, params->offset_xyz, kept);
    }
#endif
    if (i < count && HostSupportsAvx2FmaInternal()) {
        i += X64PcgTransformFilterBatchAvx2(in_pos + i, in_dens + i, out_pos + i, out_keep + i, count - i, lo, hi, invert,
                                            params->scale_xyz, params->offset_xyz, kept);
    }
    const __m128 v_scale = _mm_loadu_ps(params->scale_xyz);
    const __m128 v_offset = _mm_loadu_ps(params->offset_xyz);
    for (; i < count; ++i) {
        const __m128 p = _mm_loadu_ps(&in_pos[i].x);
        const __m128 tp = _mm_add_ps(_mm_mul_ps(p, v_scale), v_offset);
        _mm_storeu_ps(&out_pos[i].x, tp);
        const float d = in_dens[i];
        const bool in_range = (d >= lo && d <= hi);
        const bool keep = invert ? !in_range : in_range;
        out_keep[i] = keep ? 1u : 0u;
        kept += keep ? 1u : 0u;
    }
#else
    for (size_t i = 0; i < count; ++i) {
        out_pos[i].x = in_pos[i].x * params->scale_xyz[0] + params->offset_xyz[0];
        out_pos[i].y = in_pos[i].y * params->scale_xyz[1] + params->offset_xyz[1];
        out_pos[i].z = in_pos[i].z * params->scale_xyz[2] + params->offset_xyz[2];
        out_pos[i].w = in_pos[i].w * params->scale_xyz[3] + params->offset_xyz[3];
        const float d = in_dens[i];
        const bool in_range = (d >= lo && d <= hi);
        const bool keep = invert ? !in_range : in_range;
        out_keep[i] = keep ? 1u : 0u;
        kept += keep ? 1u : 0u;
    }
#endif
    return kept;
}

static void X64VectorBatchImpl(EVioNeonVecOp op,
                               const FVioSimdVec4* a,
                               const FVioSimdVec4* b,
                               FVioSimdVec4* out,
                               float* out_scalars,
                               size_t count,
                               float param) noexcept {
    if (!a || count == 0u) return;
    size_t i = 0;
#if OOOVIO_X64_JIT_HOST
#if OOOVIO_HAS_AVX512_INTRIN
    if (HostSupportsAvx512FInternal()) {
        i = X64VectorBatchAvx512(op, a, b, out, out_scalars, count, param);
    }
#endif
    if (i < count && HostSupportsAvx2FmaInternal()) {
        i += X64VectorBatchAvx2(op, a + i, b ? (b + i) : nullptr, out ? (out + i) : nullptr,
                                out_scalars ? (out_scalars + i) : nullptr, count - i, param);
    }
#endif
    for (; i < count; ++i) {
        const FVioSimdVec4 av = a[i];
        const FVioSimdVec4 bv = b ? b[i] : FVioSimdVec4{};
        switch (op) {
            case EVioNeonVecOp::Add:
                if (out) out[i] = {av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w};
                break;
            case EVioNeonVecOp::Sub:
                if (out) out[i] = {av.x - bv.x, av.y - bv.y, av.z - bv.z, av.w - bv.w};
                break;
            case EVioNeonVecOp::Scale:
                if (out) out[i] = {av.x * param, av.y * param, av.z * param, av.w * param};
                break;
            case EVioNeonVecOp::Mad:
                if (out) out[i] = {av.x * param + bv.x, av.y * param + bv.y, av.z * param + bv.z, av.w * param + bv.w};
                break;
            case EVioNeonVecOp::Dot:
                if (out_scalars) out_scalars[i] = av.x * bv.x + av.y * bv.y + av.z * bv.z;
                break;
            case EVioNeonVecOp::Cross:
                if (out) out[i] = {av.y * bv.z - av.z * bv.y, av.z * bv.x - av.x * bv.z, av.x * bv.y - av.y * bv.x, 0.0f};
                break;
            case EVioNeonVecOp::Length:
                if (out_scalars) out_scalars[i] = std::sqrt(av.x * av.x + av.y * av.y + av.z * av.z);
                break;
            case EVioNeonVecOp::Normalize: {
                const float len = std::sqrt(av.x * av.x + av.y * av.y + av.z * av.z);
                if (out) {
                    if (len > 1e-12f) {
                        const float inv = 1.0f / len;
                        out[i] = {av.x * inv, av.y * inv, av.z * inv, 0.0f};
                    } else {
                        out[i] = {};
                    }
                }
                break;
            }
            case EVioNeonVecOp::Lerp:
                if (out) out[i] = {av.x + (bv.x - av.x) * param, av.y + (bv.y - av.y) * param,
                                   av.z + (bv.z - av.z) * param, av.w + (bv.w - av.w) * param};
                break;
        }
    }
}

void* AllocateExecutablePage(const std::vector<uint8_t>& bytes, size_t& out_mapped) {
    out_mapped = 0;
#if OOOVIO_X64_JIT_HOST
    if (bytes.empty()) return nullptr;
    const size_t page = 4096u;
    const size_t sz = (bytes.size() + page - 1u) & ~(page - 1u);
#ifdef _WIN32
    void* ptr = VirtualAlloc(nullptr, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!ptr) return nullptr;
    std::memcpy(ptr, bytes.data(), bytes.size());
    DWORD old_prot = 0;
    if (!VirtualProtect(ptr, sz, PAGE_EXECUTE_READ, &old_prot)) {
        VirtualFree(ptr, 0, MEM_RELEASE);
        return nullptr;
    }
    FlushInstructionCache(GetCurrentProcess(), ptr, bytes.size());
    out_mapped = sz;
    return ptr;
#else
    void* ptr = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) return nullptr;
    std::memcpy(ptr, bytes.data(), bytes.size());
    if (::mprotect(ptr, sz, PROT_READ | PROT_EXEC) != 0) {
        ::munmap(ptr, sz);
        return nullptr;
    }
    out_mapped = sz;
    return ptr;
#endif
#else
    (void)bytes;
    return nullptr;
#endif
}

struct X64PendingBranch {
    size_t disp_offset = 0;
    int32_t target_kind = 0; // 0=IR, 1=epilogue, 2=timeout, 3=divzero
    uint32_t target_ir = 0;
};
#endif // OOOVIO_X64_JIT_HOST

} // namespace

// ============================================================================
// FVioX64Emitter
// ============================================================================
void FVioX64Emitter::EmitPush(uint8_t reg) {
    if (reg >= 8) EmitU8(0x41u);
    EmitU8(static_cast<uint8_t>(0x50u + (reg & 7u)));
}

void FVioX64Emitter::EmitPop(uint8_t reg) {
    if (reg >= 8) EmitU8(0x41u);
    EmitU8(static_cast<uint8_t>(0x58u + (reg & 7u)));
}

void FVioX64Emitter::EmitRet() { EmitU8(0xC3u); }

void FVioX64Emitter::EmitMovRegReg64(uint8_t dst, uint8_t src) {
    EmitU8(Rex(true, src, 0, dst));
    EmitU8(0x89u);
    EmitU8(ModRM(3, src, dst));
}

void FVioX64Emitter::EmitMovImm64(uint8_t dst, uint64_t imm) {
    EmitU8(Rex(true, 0, 0, dst));
    EmitU8(static_cast<uint8_t>(0xB8u + (dst & 7u)));
    EmitU64(imm);
}

void FVioX64Emitter::EmitSubRspImm8(uint8_t imm) {
    EmitU8(0x48u); EmitU8(0x83u); EmitU8(0xECu); EmitU8(imm);
}

void FVioX64Emitter::EmitAddRspImm8(uint8_t imm) {
    EmitU8(0x48u); EmitU8(0x83u); EmitU8(0xC4u); EmitU8(imm);
}

void FVioX64Emitter::EmitLoadMem64(uint8_t dst, uint8_t base, int32_t disp) {
    EmitU8(Rex(true, dst, 0, base));
    EmitU8(0x8Bu);
    EmitU8(ModRM(2, dst, base));
    if ((base & 7u) == 4u) EmitU8(0x24u);
    EmitU32(static_cast<uint32_t>(disp));
}

void FVioX64Emitter::EmitStoreMem64(uint8_t base, int32_t disp, uint8_t src) {
    EmitU8(Rex(true, src, 0, base));
    EmitU8(0x89u);
    EmitU8(ModRM(2, src, base));
    if ((base & 7u) == 4u) EmitU8(0x24u);
    EmitU32(static_cast<uint32_t>(disp));
}

void FVioX64Emitter::EmitLoadXmmSD(uint8_t xmm_dst, uint8_t base, int32_t disp) {
    EmitU8(0xF2u);
    uint8_t rex = Rex(false, xmm_dst, 0, base);
    if (rex != 0x40u) EmitU8(rex);
    EmitU8(0x0Fu); EmitU8(0x10u);
    EmitU8(ModRM(2, xmm_dst, base));
    if ((base & 7u) == 4u) EmitU8(0x24u);
    EmitU32(static_cast<uint32_t>(disp));
}

void FVioX64Emitter::EmitStoreXmmSD(uint8_t base, int32_t disp, uint8_t xmm_src) {
    EmitU8(0xF2u);
    uint8_t rex = Rex(false, xmm_src, 0, base);
    if (rex != 0x40u) EmitU8(rex);
    EmitU8(0x0Fu); EmitU8(0x11u);
    EmitU8(ModRM(2, xmm_src, base));
    if ((base & 7u) == 4u) EmitU8(0x24u);
    EmitU32(static_cast<uint32_t>(disp));
}

void FVioX64Emitter::EmitAddReg64(uint8_t dst, uint8_t src) {
    EmitU8(Rex(true, src, 0, dst)); EmitU8(0x01u); EmitU8(ModRM(3, src, dst));
}
void FVioX64Emitter::EmitSubReg64(uint8_t dst, uint8_t src) {
    EmitU8(Rex(true, src, 0, dst)); EmitU8(0x29u); EmitU8(ModRM(3, src, dst));
}
void FVioX64Emitter::EmitImulReg64(uint8_t dst, uint8_t src) {
    EmitU8(Rex(true, dst, 0, src)); EmitU8(0x0Fu); EmitU8(0xAFu); EmitU8(ModRM(3, dst, src));
}
void FVioX64Emitter::EmitCqo() { EmitU8(0x48u); EmitU8(0x99u); }
void FVioX64Emitter::EmitIdivReg64(uint8_t divisor) {
    EmitU8(Rex(true, 0, 0, divisor)); EmitU8(0xF7u); EmitU8(ModRM(3, 7, divisor));
}
void FVioX64Emitter::EmitTestReg64(uint8_t a, uint8_t b) {
    EmitU8(Rex(true, b, 0, a)); EmitU8(0x85u); EmitU8(ModRM(3, b, a));
}
void FVioX64Emitter::EmitCmpReg64(uint8_t a, uint8_t b) {
    EmitU8(Rex(true, b, 0, a)); EmitU8(0x39u); EmitU8(ModRM(3, b, a));
}
void FVioX64Emitter::EmitDecReg64(uint8_t reg) {
    EmitU8(Rex(true, 0, 0, reg)); EmitU8(0xFFu); EmitU8(ModRM(3, 1, reg));
}
void FVioX64Emitter::EmitXorReg64(uint8_t dst, uint8_t src) {
    EmitU8(Rex(true, src, 0, dst)); EmitU8(0x31u); EmitU8(ModRM(3, src, dst));
}
void FVioX64Emitter::EmitSetCC(uint8_t cc, uint8_t dst) {
    uint8_t rex = Rex(false, 0, 0, dst);
    if (dst >= 4u) EmitU8(rex);
    EmitU8(0x0Fu); EmitU8(static_cast<uint8_t>(0x90u + (cc & 0xFu))); EmitU8(ModRM(3, 0, dst));
}
void FVioX64Emitter::EmitMovzxByte64(uint8_t dst, uint8_t src) {
    EmitU8(Rex(true, dst, 0, src)); EmitU8(0x0Fu); EmitU8(0xB6u); EmitU8(ModRM(3, dst, src));
}

void FVioX64Emitter::EmitMovqXmmFromReg64(uint8_t xmm, uint8_t reg) {
    EmitU8(0x66u); EmitU8(Rex(true, xmm, 0, reg)); EmitU8(0x0Fu); EmitU8(0x6Eu); EmitU8(ModRM(3, xmm, reg));
}
void FVioX64Emitter::EmitMovqReg64FromXmm(uint8_t reg, uint8_t xmm) {
    EmitU8(0x66u); EmitU8(Rex(true, xmm, 0, reg)); EmitU8(0x0Fu); EmitU8(0x7Eu); EmitU8(ModRM(3, xmm, reg));
}
void FVioX64Emitter::EmitMovsdRegReg(uint8_t dst, uint8_t src) {
    EmitU8(0xF2u);
    uint8_t rex = Rex(false, dst, 0, src);
    if (rex != 0x40u) EmitU8(rex);
    EmitU8(0x0Fu); EmitU8(0x10u); EmitU8(ModRM(3, dst, src));
}
static void EmitSse2Sd(FVioX64Emitter& e, uint8_t opcode, uint8_t dst, uint8_t src) {
    e.EmitU8(0xF2u);
    uint8_t rex = FVioX64Emitter::Rex(false, dst, 0, src);
    if (rex != 0x40u) e.EmitU8(rex);
    e.EmitU8(0x0Fu); e.EmitU8(opcode); e.EmitU8(FVioX64Emitter::ModRM(3, dst, src));
}
void FVioX64Emitter::EmitAddsd(uint8_t d, uint8_t s)  { EmitSse2Sd(*this, 0x58u, d, s); }
void FVioX64Emitter::EmitSubsd(uint8_t d, uint8_t s)  { EmitSse2Sd(*this, 0x5Cu, d, s); }
void FVioX64Emitter::EmitMulsd(uint8_t d, uint8_t s)  { EmitSse2Sd(*this, 0x59u, d, s); }
void FVioX64Emitter::EmitDivsd(uint8_t d, uint8_t s)  { EmitSse2Sd(*this, 0x5Eu, d, s); }
void FVioX64Emitter::EmitSqrtsd(uint8_t d, uint8_t s) { EmitSse2Sd(*this, 0x51u, d, s); }
void FVioX64Emitter::EmitMinsd(uint8_t d, uint8_t s)  { EmitSse2Sd(*this, 0x5Du, d, s); }
void FVioX64Emitter::EmitMaxsd(uint8_t d, uint8_t s)  { EmitSse2Sd(*this, 0x5Fu, d, s); }
void FVioX64Emitter::EmitXorpd(uint8_t d, uint8_t s) {
    EmitU8(0x66u);
    uint8_t rex = Rex(false, d, 0, s);
    if (rex != 0x40u) EmitU8(rex);
    EmitU8(0x0Fu); EmitU8(0x57u); EmitU8(ModRM(3, d, s));
}
void FVioX64Emitter::EmitAndpd(uint8_t d, uint8_t s) {
    EmitU8(0x66u);
    uint8_t rex = Rex(false, d, 0, s);
    if (rex != 0x40u) EmitU8(rex);
    EmitU8(0x0Fu); EmitU8(0x54u); EmitU8(ModRM(3, d, s));
}
void FVioX64Emitter::EmitUcomisd(uint8_t a, uint8_t b) {
    EmitU8(0x66u);
    uint8_t rex = Rex(false, a, 0, b);
    if (rex != 0x40u) EmitU8(rex);
    EmitU8(0x0Fu); EmitU8(0x2Eu); EmitU8(ModRM(3, a, b));
}
void FVioX64Emitter::EmitCallReg64(uint8_t reg) {
    if (reg >= 8u) EmitU8(0x41u);
    EmitU8(0xFFu); EmitU8(ModRM(3, 2, reg));
}
size_t FVioX64Emitter::EmitJmpRel32() {
    EmitU8(0xE9u);
    size_t pos = Size();
    EmitU32(0u);
    return pos;
}
size_t FVioX64Emitter::EmitJccRel32(uint8_t cc) {
    EmitU8(0x0Fu); EmitU8(static_cast<uint8_t>(0x80u + (cc & 0xFu)));
    size_t pos = Size();
    EmitU32(0u);
    return pos;
}
void FVioX64Emitter::PatchRel32(size_t disp_offset, size_t target_offset) {
    const int32_t rel = static_cast<int32_t>(
        static_cast<int64_t>(target_offset) - static_cast<int64_t>(disp_offset + 4u));
    std::memcpy(code_.data() + disp_offset, &rel, 4u);
}

// ============================================================================
// FVioX64JitBlock
// ============================================================================
FVioX64JitBlock::~FVioX64JitBlock() { Release(); }

FVioX64JitBlock::FVioX64JitBlock(FVioX64JitBlock&& other) noexcept
    : block_id(other.block_id), code_ptr(other.code_ptr), code_bytes(other.code_bytes),
      mapped_bytes(other.mapped_bytes), instr_count(other.instr_count), num_regs(other.num_regs),
      is_double_mode(other.is_double_mode), is_simd_batch(other.is_simd_batch),
      is_pcg_kernel(other.is_pcg_kernel), uses_avx2(other.uses_avx2), uses_avx512(other.uses_avx512),
      vec_op(other.vec_op), pcg_op(other.pcg_op) {
    other.code_ptr = nullptr;
    other.code_bytes = 0;
    other.mapped_bytes = 0;
}

FVioX64JitBlock& FVioX64JitBlock::operator=(FVioX64JitBlock&& other) noexcept {
    if (this != &other) {
        Release();
        block_id = other.block_id; code_ptr = other.code_ptr; code_bytes = other.code_bytes;
        mapped_bytes = other.mapped_bytes; instr_count = other.instr_count; num_regs = other.num_regs;
        is_double_mode = other.is_double_mode; is_simd_batch = other.is_simd_batch;
        is_pcg_kernel = other.is_pcg_kernel; uses_avx2 = other.uses_avx2; uses_avx512 = other.uses_avx512;
        vec_op = other.vec_op; pcg_op = other.pcg_op;
        other.code_ptr = nullptr; other.code_bytes = 0; other.mapped_bytes = 0;
    }
    return *this;
}

void FVioX64JitBlock::Release() {
#if OOOVIO_X64_JIT_HOST
    if (code_ptr && mapped_bytes > 0) {
#ifdef _WIN32
        VirtualFree(code_ptr, 0, MEM_RELEASE);
#else
        ::munmap(code_ptr, mapped_bytes);
#endif
    }
#endif
    code_ptr = nullptr;
    code_bytes = 0;
    mapped_bytes = 0;
}

std::string FVioX64JitBlock::DisassembleSummary() const {
    std::ostringstream ss;
    ss << "x86-64 JIT block " << block_id.ToString()
       << " (" << code_bytes << " bytes, avx2=" << (uses_avx2 ? "yes" : "no")
       << ", avx512=" << (uses_avx512 ? "yes" : "no")
       << ", mode=" << (is_pcg_kernel ? "pcg" : (is_simd_batch ? "simd" : (is_double_mode ? "f64" : "i64")))
       << ", instrs=" << instr_count << ")";
    return ss.str();
}

// ============================================================================
// FVioX64JitCompiler
// ============================================================================
bool FVioX64JitCompiler::IsSupportedOnHost() {
    return OOOVIO_X64_JIT_HOST != 0;
}

bool FVioX64JitCompiler::HostSupportsAvx2() {
#if OOOVIO_X64_JIT_HOST
    return HostSupportsAvx2FmaInternal();
#else
    return false;
#endif
}

bool FVioX64JitCompiler::HostSupportsAvx512F() {
#if OOOVIO_X64_JIT_HOST && OOOVIO_HAS_AVX512_INTRIN
    return HostSupportsAvx512FInternal();
#else
    return false;
#endif
}

bool FVioX64JitCompiler::IsPureNumericProgram(const FVioRegProgram& prog) {
    return FVioArm64JitCompiler::IsPureNumericProgram(prog);
}

std::shared_ptr<FVioX64JitBlock> FVioX64JitCompiler::Compile(const FVioRegProgram& prog, std::string* out_err) {
    bool use_double = false;
    for (const auto& ins : prog.instrs) {
        if (ins.op == EVioRegOp::LoadDouble || ins.op == EVioRegOp::Sqrt ||
            ins.op == EVioRegOp::Sin || ins.op == EVioRegOp::Cos) {
            use_double = true;
            break;
        }
    }
    return CompileForMode(prog, use_double, out_err);
}

std::shared_ptr<FVioX64JitBlock> FVioX64JitCompiler::CompileForMode(const FVioRegProgram& prog,
                                                                    bool double_mode,
                                                                    std::string* out_err) {
#if !OOOVIO_X64_JIT_HOST
    if (out_err) *out_err = "x86-64 JIT is not supported on this host architecture";
    return nullptr;
#else
    if (!IsPureNumericProgram(prog)) {
        if (out_err) *out_err = "Program contains non-numeric instructions unsupported by x86-64 JIT";
        return nullptr;
    }

    FVioX64Emitter e;
    const uint32_t num_regs = std::max<uint32_t>(1u, prog.num_regs);
    auto regOff = [](uint32_t idx) -> int32_t { return static_cast<int32_t>(idx * 8u); };

    // Prologue: push 4 callee-saved regs (32B) + sub rsp, 40 => rsp is 16-byte aligned (entry 8 mod 16 + 32 + 40 = 80 = 0 mod 16)
    e.EmitPush(kR12);
    e.EmitPush(kR13);
    e.EmitPush(kR14);
    e.EmitPush(kR15);
    e.EmitSubRspImm8(40u); // 32B Win64 shadow space + 8B alignment

#ifdef _WIN32
    // Microsoft x64 ABI: rcx=regs, rdx=max_steps, r8=out_status
    e.EmitMovRegReg64(kJitRegsBase, kRCX);
    e.EmitMovRegReg64(kJitStepsLeft, kRDX);
    e.EmitMovRegReg64(kJitStatusPtr, kR8);
#else
    // System V AMD64 ABI: rdi=regs, rsi=max_steps, rdx=out_status
    e.EmitMovRegReg64(kJitRegsBase, kRDI);
    e.EmitMovRegReg64(kJitStepsLeft, kRSI);
    e.EmitMovRegReg64(kJitStatusPtr, kRDX);
#endif

    // Initialize *out_status = kStatusOk (0)
    e.EmitXorReg64(kRAX, kRAX);
    e.EmitStoreMem64(kJitStatusPtr, 0, kRAX);
    e.EmitXorpd(0, 0);

    std::vector<size_t> ir_offsets(prog.instrs.size(), 0u);
    std::vector<X64PendingBranch> pending;

    for (size_t i = 0; i < prog.instrs.size(); ++i) {
        ir_offsets[i] = e.Size();
        const FVioRegInstr& ins = prog.instrs[i];
        switch (ins.op) {
            case EVioRegOp::Nop:
                break;
            case EVioRegOp::LoadInt:
                if (double_mode) {
                    const double dv = static_cast<double>(ins.imm_i64);
                    uint64_t bits = 0; std::memcpy(&bits, &dv, 8);
                    e.EmitMovImm64(kRAX, bits);
                } else {
                    e.EmitMovImm64(kRAX, static_cast<uint64_t>(ins.imm_i64));
                }
                e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                break;
            case EVioRegOp::LoadDouble: {
                uint64_t bits = 0;
                if (double_mode) {
                    std::memcpy(&bits, &ins.imm_f64, 8);
                } else {
                    const int64_t iv = static_cast<int64_t>(ins.imm_f64);
                    bits = static_cast<uint64_t>(iv);
                }
                e.EmitMovImm64(kRAX, bits);
                e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                break;
            }
            case EVioRegOp::LoadBool:
                e.EmitMovImm64(kRAX, ins.imm_i64 ? 1ull : 0ull);
                e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                break;
            case EVioRegOp::Mov:
                e.EmitLoadMem64(kRAX, kJitRegsBase, regOff(ins.src_a));
                e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                break;
            case EVioRegOp::Add:
            case EVioRegOp::Sub:
            case EVioRegOp::Mul:
            case EVioRegOp::Div:
                if (double_mode) {
                    e.EmitLoadXmmSD(0, kJitRegsBase, regOff(ins.src_a));
                    e.EmitLoadXmmSD(1, kJitRegsBase, regOff(ins.src_b));
                    if (ins.op == EVioRegOp::Add) e.EmitAddsd(0, 1);
                    else if (ins.op == EVioRegOp::Sub) e.EmitSubsd(0, 1);
                    else if (ins.op == EVioRegOp::Mul) e.EmitMulsd(0, 1);
                    else e.EmitDivsd(0, 1);
                    e.EmitStoreXmmSD(kJitRegsBase, regOff(ins.dst), 0);
                } else {
                    e.EmitLoadMem64(kRAX, kJitRegsBase, regOff(ins.src_a));
                    e.EmitLoadMem64(kRCX, kJitRegsBase, regOff(ins.src_b));
                    if (ins.op == EVioRegOp::Add) e.EmitAddReg64(kRAX, kRCX);
                    else if (ins.op == EVioRegOp::Sub) e.EmitSubReg64(kRAX, kRCX);
                    else if (ins.op == EVioRegOp::Mul) e.EmitImulReg64(kRAX, kRCX);
                    else {
                        e.EmitTestReg64(kRCX, kRCX);
                        pending.push_back({e.EmitJccRel32(kCC_E), 3, 0});
                        e.EmitCqo();
                        e.EmitIdivReg64(kRCX);
                    }
                    e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                }
                break;
            case EVioRegOp::Less:
            case EVioRegOp::Greater:
            case EVioRegOp::Equal:
                if (double_mode) {
                    e.EmitLoadXmmSD(0, kJitRegsBase, regOff(ins.src_a));
                    e.EmitLoadXmmSD(1, kJitRegsBase, regOff(ins.src_b));
                    e.EmitUcomisd(0, 1);
                    uint8_t cc = (ins.op == EVioRegOp::Less) ? kCC_B
                               : (ins.op == EVioRegOp::Greater ? kCC_A : kCC_E);
                    e.EmitSetCC(cc, kRAX);
                    e.EmitMovzxByte64(kRAX, kRAX);
                    e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                } else {
                    e.EmitLoadMem64(kRAX, kJitRegsBase, regOff(ins.src_a));
                    e.EmitLoadMem64(kRCX, kJitRegsBase, regOff(ins.src_b));
                    e.EmitCmpReg64(kRAX, kRCX);
                    uint8_t cc = (ins.op == EVioRegOp::Less) ? kCC_L
                               : (ins.op == EVioRegOp::Greater ? kCC_G : kCC_E);
                    e.EmitSetCC(cc, kRAX);
                    e.EmitMovzxByte64(kRAX, kRAX);
                    e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                }
                break;
            case EVioRegOp::Not:
                e.EmitLoadMem64(kRAX, kJitRegsBase, regOff(ins.src_a));
                e.EmitTestReg64(kRAX, kRAX);
                e.EmitSetCC(kCC_E, kRAX);
                e.EmitMovzxByte64(kRAX, kRAX);
                e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                break;
            case EVioRegOp::Sqrt:
                e.EmitLoadXmmSD(0, kJitRegsBase, regOff(ins.src_a));
                e.EmitSqrtsd(0, 0);
                e.EmitStoreXmmSD(kJitRegsBase, regOff(ins.dst), 0);
                break;
            case EVioRegOp::Abs:
                if (double_mode) {
                    e.EmitLoadXmmSD(0, kJitRegsBase, regOff(ins.src_a));
                    e.EmitMovImm64(kRAX, 0x7FFFFFFFFFFFFFFFull);
                    e.EmitMovqXmmFromReg64(1, kRAX);
                    e.EmitAndpd(0, 1);
                    e.EmitStoreXmmSD(kJitRegsBase, regOff(ins.dst), 0);
                } else {
                    e.EmitLoadMem64(kRAX, kJitRegsBase, regOff(ins.src_a));
                    e.EmitTestReg64(kRAX, kRAX);
                    size_t skip = e.EmitJccRel32(kCC_G);
                    // rax = -rax (neg rax: 48 F7 D8)
                    e.EmitU8(0x48u); e.EmitU8(0xF7u); e.EmitU8(0xD8u);
                    e.PatchRel32(skip, e.Size());
                    e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                }
                break;
            case EVioRegOp::Min:
            case EVioRegOp::Max:
                if (double_mode) {
                    e.EmitLoadXmmSD(0, kJitRegsBase, regOff(ins.src_a));
                    e.EmitLoadXmmSD(1, kJitRegsBase, regOff(ins.src_b));
                    if (ins.op == EVioRegOp::Min) e.EmitMinsd(0, 1);
                    else e.EmitMaxsd(0, 1);
                    e.EmitStoreXmmSD(kJitRegsBase, regOff(ins.dst), 0);
                } else {
                    e.EmitLoadMem64(kRAX, kJitRegsBase, regOff(ins.src_a));
                    e.EmitLoadMem64(kRCX, kJitRegsBase, regOff(ins.src_b));
                    e.EmitCmpReg64(kRAX, kRCX);
                    size_t keep = e.EmitJccRel32(ins.op == EVioRegOp::Min ? kCC_L : kCC_G);
                    e.EmitMovRegReg64(kRAX, kRCX);
                    e.PatchRel32(keep, e.Size());
                    e.EmitStoreMem64(kJitRegsBase, regOff(ins.dst), kRAX);
                }
                break;
            case EVioRegOp::Sin:
            case EVioRegOp::Cos: {
                e.EmitLoadXmmSD(0, kJitRegsBase, regOff(ins.src_a));
                const auto fn_addr = reinterpret_cast<uint64_t>(
                    ins.op == EVioRegOp::Sin ? &X64TrampolineSin : &X64TrampolineCos);
                e.EmitMovImm64(kRAX, fn_addr);
                e.EmitCallReg64(kRAX);
                e.EmitStoreXmmSD(kJitRegsBase, regOff(ins.dst), 0);
                break;
            }
            case EVioRegOp::Jump:
                e.EmitTestReg64(kJitStepsLeft, kJitStepsLeft);
                pending.push_back({e.EmitJccRel32(kCC_LE), 2, 0});
                e.EmitDecReg64(kJitStepsLeft);
                pending.push_back({e.EmitJmpRel32(), 0, ins.target});
                break;
            case EVioRegOp::JumpIfNot:
                e.EmitTestReg64(kJitStepsLeft, kJitStepsLeft);
                pending.push_back({e.EmitJccRel32(kCC_LE), 2, 0});
                e.EmitDecReg64(kJitStepsLeft);
                e.EmitLoadMem64(kRAX, kJitRegsBase, regOff(ins.src_a));
                e.EmitTestReg64(kRAX, kRAX);
                pending.push_back({e.EmitJccRel32(kCC_E), 0, ins.target});
                break;
            case EVioRegOp::Return:
                if (double_mode) e.EmitLoadXmmSD(0, kJitRegsBase, regOff(ins.src_a));
                else e.EmitLoadMem64(kRAX, kJitRegsBase, regOff(ins.src_a));
                pending.push_back({e.EmitJmpRel32(), 1, 0});
                break;
            case EVioRegOp::ReturnVoid:
                if (double_mode) e.EmitXorpd(0, 0);
                else e.EmitXorReg64(kRAX, kRAX);
                pending.push_back({e.EmitJmpRel32(), 1, 0});
                break;
            default:
                if (out_err) *out_err = "Unsupported opcode in x86-64 JIT";
                return nullptr;
        }
    }

    // Default fallthrough return 0
    if (double_mode) e.EmitXorpd(0, 0);
    else e.EmitXorReg64(kRAX, kRAX);
    size_t jmp_epilogue = e.EmitJmpRel32();

    const size_t trap_timeout = e.Size();
    e.EmitMovImm64(kRAX, static_cast<uint64_t>(kStatusTimeout));
    e.EmitStoreMem64(kJitStatusPtr, 0, kRAX);
    e.EmitXorReg64(kRAX, kRAX);
    e.EmitXorpd(0, 0);
    size_t jmp_epilogue_t = e.EmitJmpRel32();

    const size_t trap_divzero = e.Size();
    e.EmitMovImm64(kRAX, static_cast<uint64_t>(kStatusDivByZero));
    e.EmitStoreMem64(kJitStatusPtr, 0, kRAX);
    e.EmitXorReg64(kRAX, kRAX);
    e.EmitXorpd(0, 0);

    const size_t epilogue = e.Size();
    e.EmitAddRspImm8(40u);
    e.EmitPop(kR15);
    e.EmitPop(kR14);
    e.EmitPop(kR13);
    e.EmitPop(kR12);
    e.EmitRet();

    e.PatchRel32(jmp_epilogue, epilogue);
    e.PatchRel32(jmp_epilogue_t, epilogue);
    for (const auto& pb : pending) {
        size_t tgt = epilogue;
        if (pb.target_kind == 0 && pb.target_ir < ir_offsets.size()) tgt = ir_offsets[pb.target_ir];
        else if (pb.target_kind == 2) tgt = trap_timeout;
        else if (pb.target_kind == 3) tgt = trap_divzero;
        e.PatchRel32(pb.disp_offset, tgt);
    }

    auto blk = std::make_shared<FVioX64JitBlock>();
    blk->code_bytes = e.Size();
    blk->code_ptr = AllocateExecutablePage(e.Bytes(), blk->mapped_bytes);
    if (!blk->code_ptr) {
        if (out_err) *out_err = "Failed to allocate executable JIT memory page";
        return nullptr;
    }
    blk->instr_count = prog.instrs.size();
    blk->num_regs = num_regs;
    blk->is_double_mode = double_mode;
    blk->uses_avx2 = HostSupportsAvx2();
    return blk;
#endif
}

bool FVioX64JitCompiler::ExecuteInt64(const FVioX64JitBlock& block,
                                      int64_t* regs,
                                      size_t reg_count,
                                      int64_t max_steps,
                                      int64_t& out_result,
                                      int64_t& out_status) {
    out_result = 0;
    out_status = kStatusTimeout;
    if (!block.code_ptr || block.is_double_mode || block.is_simd_batch || block.is_pcg_kernel ||
        !regs || reg_count < block.num_regs) {
        return false;
    }
    auto fn = reinterpret_cast<Int64Fn>(block.code_ptr);
    out_result = fn(regs, max_steps, &out_status);
    return out_status == kStatusOk;
}

bool FVioX64JitCompiler::ExecuteDouble(const FVioX64JitBlock& block,
                                       double* regs,
                                       size_t reg_count,
                                       int64_t max_steps,
                                       double& out_result,
                                       int64_t& out_status) {
    out_result = 0.0;
    out_status = kStatusTimeout;
    if (!block.code_ptr || !block.is_double_mode || block.is_simd_batch || block.is_pcg_kernel ||
        !regs || reg_count < block.num_regs) {
        return false;
    }
    auto fn = reinterpret_cast<DoubleFn>(block.code_ptr);
    out_result = fn(regs, max_steps, &out_status);
    return out_status == kStatusOk;
}

#if OOOVIO_X64_JIT_HOST
template <EVioNeonVecOp Op>
static void X64VecBatchTrampoline(const FVioSimdVec4* a,
                                  const FVioSimdVec4* b,
                                  FVioSimdVec4* out,
                                  float* out_scalars,
                                  size_t count,
                                  float param) noexcept {
    X64VectorBatchImpl(Op, a, b, out, out_scalars, count, param);
}
#endif

std::shared_ptr<FVioX64JitBlock> FVioX64JitCompiler::CompileVectorBatchOp(EVioNeonVecOp op, std::string* out_err) {
#if !OOOVIO_X64_JIT_HOST
    if (out_err) *out_err = "x86-64 JIT unsupported";
    return nullptr;
#else
    VecBatchFn target = nullptr;
    switch (op) {
        case EVioNeonVecOp::Add:       target = &X64VecBatchTrampoline<EVioNeonVecOp::Add>; break;
        case EVioNeonVecOp::Sub:       target = &X64VecBatchTrampoline<EVioNeonVecOp::Sub>; break;
        case EVioNeonVecOp::Scale:     target = &X64VecBatchTrampoline<EVioNeonVecOp::Scale>; break;
        case EVioNeonVecOp::Mad:       target = &X64VecBatchTrampoline<EVioNeonVecOp::Mad>; break;
        case EVioNeonVecOp::Dot:       target = &X64VecBatchTrampoline<EVioNeonVecOp::Dot>; break;
        case EVioNeonVecOp::Cross:     target = &X64VecBatchTrampoline<EVioNeonVecOp::Cross>; break;
        case EVioNeonVecOp::Length:    target = &X64VecBatchTrampoline<EVioNeonVecOp::Length>; break;
        case EVioNeonVecOp::Normalize: target = &X64VecBatchTrampoline<EVioNeonVecOp::Normalize>; break;
        case EVioNeonVecOp::Lerp:      target = &X64VecBatchTrampoline<EVioNeonVecOp::Lerp>; break;
    }
    if (!target) {
        if (out_err) *out_err = "Unsupported vector batch op";
        return nullptr;
    }
    auto blk = std::make_shared<FVioX64JitBlock>();
    blk->is_simd_batch = true;
    blk->vec_op = op;
    blk->uses_avx2 = HostSupportsAvx2();
    blk->uses_avx512 = HostSupportsAvx512F();
    // Tail-jump directly into the AVX-512F / AVX2+FMA / SSE4.1 dispatched kernel with exact VecBatchFn ABI
    FVioX64Emitter e;
    e.EmitMovImm64(kRAX, reinterpret_cast<uint64_t>(target));
    e.EmitU8(0xFFu); e.EmitU8(0xE0u); // jmp rax
    blk->code_bytes = e.Size();
    blk->code_ptr = AllocateExecutablePage(e.Bytes(), blk->mapped_bytes);
    if (!blk->code_ptr) {
        if (out_err) *out_err = "Failed to allocate x86-64 SIMD batch page";
        return nullptr;
    }
    return blk;
#endif
}

bool FVioX64JitCompiler::ExecuteVectorBatch(const FVioX64JitBlock& blk,
                                            EVioNeonVecOp op,
                                            const FVioSimdVec4* a,
                                            const FVioSimdVec4* b,
                                            FVioSimdVec4* out,
                                            float* out_scalars,
                                            size_t count,
                                            float scalar_param) {
    if (!blk.code_ptr || !blk.is_simd_batch || blk.vec_op != op || !a) return false;
#if OOOVIO_X64_JIT_HOST
    auto fn = reinterpret_cast<VecBatchFn>(blk.code_ptr);
    fn(a, b, out, out_scalars, count, scalar_param);
    return true;
#else
    (void)b; (void)out; (void)out_scalars; (void)count; (void)scalar_param;
    return false;
#endif
}

std::shared_ptr<FVioX64JitBlock> FVioX64JitCompiler::CompilePcgKernel(EVioPcgJitKernelOp op, std::string* out_err) {
#if !OOOVIO_X64_JIT_HOST
    if (out_err) *out_err = "x86-64 JIT unsupported";
    return nullptr;
#else
    FVioX64Emitter e;
    const uint64_t target = (op == EVioPcgJitKernelOp::PcgHashNoiseBatch)
        ? reinterpret_cast<uint64_t>(&X64PcgHashNoiseBatchImpl)
        : reinterpret_cast<uint64_t>(&X64PcgTransformFilterBatchImpl);
    // Tail-jump directly into the SSE4.1 vectorized kernel with identical ABI (zero extra frame!)
    e.EmitMovImm64(kRAX, target);
    // jmp rax: 48 FF E0
    e.EmitU8(0xFFu); e.EmitU8(0xE0u);

    auto blk = std::make_shared<FVioX64JitBlock>();
    blk->is_pcg_kernel = true;
    blk->pcg_op = op;
    blk->uses_avx2 = HostSupportsAvx2();
    blk->uses_avx512 = HostSupportsAvx512F();
    blk->code_bytes = e.Size();
    blk->code_ptr = AllocateExecutablePage(e.Bytes(), blk->mapped_bytes);
    if (!blk->code_ptr) {
        if (out_err) *out_err = "Failed to allocate x86-64 PCG JIT page";
        return nullptr;
    }
    return blk;
#endif
}

bool FVioX64JitCompiler::ExecutePcgHashNoiseBatch(const FVioX64JitBlock& blk,
                                                  const FVioSimdVec4* positions,
                                                  float* io_densities,
                                                  size_t count,
                                                  const FVioPcgJitParams* params) {
    if (!blk.code_ptr || !blk.is_pcg_kernel || blk.pcg_op != EVioPcgJitKernelOp::PcgHashNoiseBatch ||
        !positions || !io_densities || !params) {
        return false;
    }
    auto fn = reinterpret_cast<PcgHashNoiseBatchFn>(blk.code_ptr);
    fn(positions, io_densities, count, params);
    return true;
}

bool FVioX64JitCompiler::ExecutePcgTransformFilterBatch(const FVioX64JitBlock& blk,
                                                        const FVioSimdVec4* in_pos,
                                                        const float* in_dens,
                                                        FVioSimdVec4* out_pos,
                                                        uint8_t* out_keep,
                                                        size_t count,
                                                        const FVioPcgJitParams* params,
                                                        size_t* out_kept_count) {
    if (!blk.code_ptr || !blk.is_pcg_kernel ||
        blk.pcg_op != EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch ||
        !in_pos || !in_dens || !out_pos || !out_keep || !params) {
        return false;
    }
    auto fn = reinterpret_cast<PcgDensityFilterAndTransformBatchFn>(blk.code_ptr);
    size_t kept = fn(in_pos, in_dens, out_pos, out_keep, count, params);
    if (out_kept_count) *out_kept_count = kept;
    return true;
}

// ============================================================================
// FVioX64JitHotCache
// ============================================================================
std::shared_ptr<FVioX64JitBlock> FVioX64JitHotCache::CompileOrGet(const Uuid7& script_id,
                                                                  uint64_t content_hash,
                                                                  const FVioRegProgram& prog,
                                                                  double* out_compile_ms,
                                                                  bool* out_was_hot_swapped,
                                                                  std::string* out_err) {
    if (out_compile_ms) *out_compile_ms = 0.0;
    if (out_was_hot_swapped) *out_was_hot_swapped = false;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = entries_.find(script_id);
        if (it != entries_.end() && it->second.content_hash == content_hash && it->second.block) {
            ++cache_hit_count_;
            return it->second.block;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto blk = FVioX64JitCompiler::Compile(prog, out_err);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!blk) return nullptr;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = entries_.find(script_id);
        const bool swapped = (it != entries_.end());
        if (swapped) ++hot_swap_count_;
        entries_[script_id] = CacheEntry{content_hash, blk};
        last_compile_time_ms_ = ms;
        if (out_was_hot_swapped) *out_was_hot_swapped = swapped;
    }
    if (out_compile_ms) *out_compile_ms = ms;
    return blk;
}

uint64_t FVioX64JitHotCache::HotSwapCount() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return hot_swap_count_;
}
uint64_t FVioX64JitHotCache::CacheHitCount() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return cache_hit_count_;
}
double FVioX64JitHotCache::LastCompileTimeMs() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return last_compile_time_ms_;
}
size_t FVioX64JitHotCache::CachedScriptCount() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return entries_.size();
}
bool FVioX64JitHotCache::Invalidate(const Uuid7& script_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    return entries_.erase(script_id) > 0u;
}
void FVioX64JitHotCache::Clear() {
    std::lock_guard<std::mutex> lk(mutex_);
    entries_.clear();
}

} // namespace ooovio
