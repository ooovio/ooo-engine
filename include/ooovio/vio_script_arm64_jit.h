#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_script_jit.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooovio {

enum class EVioArm64Cond : uint8_t {
    EQ = 0x0, // Equal (Z == 1)
    NE = 0x1, // Not equal (Z == 0)
    MI = 0x4, // Minus / IEEE FP less-than (N == 1)
    LS = 0x9, // Unsigned <= / IEEE FP <= (C == 0 || Z == 1)
    GE = 0xA, // Signed >= / IEEE FP >= (N == V)
    LT = 0xB, // Signed < (N != V)
    GT = 0xC, // Signed > / IEEE FP > (Z == 0 && N == V)
    LE = 0xD  // Signed <= (Z == 1 || N != V)
};

enum class EVioArm64ReturnKind : uint8_t {
    Int64 = 0,
    Double,
    Bool,
    Void,
    Mixed
};

// Wave 7 Track 6: Native ARM64 NEON 128-bit 4-wide vector batch operations.
// Per-element semantics:
//   Add:       out[i] = a[i] + b[i]
//   Sub:       out[i] = a[i] - b[i]
//   Scale:     out[i] = a[i] * scalar_param
//   Mad:       out[i] = a[i] * scalar_param + b[i]
//   Dot:       out_scalars[i] = a[i].x*b[i].x + a[i].y*b[i].y + a[i].z*b[i].z
//   Cross:     out[i] = (ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx, 0.0f)
//   Length:    out_scalars[i] = sqrt(a[i].x^2 + a[i].y^2 + a[i].z^2)
//   Normalize: out[i] = (len > 1e-12f) ? (a[i].xyz / len, 0.0f) : (0,0,0,0)
//   Lerp:      out[i] = a[i] + (b[i] - a[i]) * scalar_param
enum class EVioNeonVecOp : uint8_t {
    Add = 0,
    Sub,
    Scale,
    Mad,
    Dot,
    Cross,
    Length,
    Normalize,
    Lerp
};

struct alignas(16) FVioSimdVec4 {
    float x = 0.f;
    float y = 0.f;
    float z = 0.f;
    float w = 0.f;
};

// Wave 8 Track 6: Native ARM64 NEON PCG batch kernel operations.
enum class EVioPcgJitKernelOp : uint8_t {
    PcgHashNoiseBatch = 0,
    PcgDensityFilterAndTransformBatch = 1
};

struct alignas(16) FVioPcgJitParams {
    float scale = 0.005f;
    float persistence = 0.5f;
    float min_density = 0.25f;
    float max_density = 1.0f;
    float offset_xyz[4] = {0.f, 0.f, 0.f, 0.f};
    float scale_xyz[4] = {1.f, 1.f, 1.f, 1.f};
    uint32_t seed = 1337u;
    uint32_t octaves = 3u;
    uint32_t multiply_existing = 1u;
    uint32_t invert_filter = 0u;
};

// Low-level AArch64 32-bit machine-code emitter with PC-relative branch patching.
class FVioArm64Emitter {
public:
    size_t WordCount() const { return words_.size(); }
    const std::vector<uint32_t>& Words() const { return words_; }
    std::vector<uint32_t>& MutableWords() { return words_; }

    // Prologue / epilogue & control transfer
    void EmitStpPre(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t imm_bytes);
    void EmitStpOff(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t imm_bytes);
    void EmitLdpOff(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t imm_bytes);
    void EmitLdpPost(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t imm_bytes);
    void EmitRet(uint32_t rn = 30u);
    void EmitBlr(uint32_t rn);

    // Moves & 64-bit immediates
    void EmitMovReg(uint32_t rd, uint32_t rm);
    void EmitMovFromSp(uint32_t rd);
    void EmitMovz(uint32_t rd, uint16_t imm16, uint32_t shift_hw = 0u);
    void EmitMovk(uint32_t rd, uint16_t imm16, uint32_t shift_hw = 0u);
    void EmitMovn(uint32_t rd, uint16_t imm16, uint32_t shift_hw = 0u);
    void EmitMovImm64(uint32_t rd, uint64_t value);

    // 64-bit register-file load/store (byte offset must be 8-byte aligned)
    void EmitLdrX(uint32_t rt, uint32_t rn, uint32_t byte_offset);
    void EmitStrX(uint32_t rt, uint32_t rn, uint32_t byte_offset);
    void EmitLdrD(uint32_t dt, uint32_t rn, uint32_t byte_offset);
    void EmitStrD(uint32_t dt, uint32_t rn, uint32_t byte_offset);

    // 128-bit NEON SIMD & 32-bit scalar FP / 32-bit & 8-bit GP load/store
    void EmitLdrW(uint32_t wt, uint32_t rn, uint32_t byte_offset);
    void EmitStrBPost(uint32_t wt, uint32_t rn, int32_t imm9);
    void EmitLdrQ(uint32_t qt, uint32_t rn, uint32_t byte_offset);
    void EmitStrQ(uint32_t qt, uint32_t rn, uint32_t byte_offset);
    void EmitLdrQPost(uint32_t qt, uint32_t rn, int32_t imm9);
    void EmitStrQPost(uint32_t qt, uint32_t rn, int32_t imm9);
    void EmitLdrS(uint32_t st, uint32_t rn, uint32_t byte_offset);
    void EmitLdrSPost(uint32_t st, uint32_t rn, int32_t imm9);
    void EmitStrS(uint32_t st, uint32_t rn, uint32_t byte_offset);
    void EmitStrSPost(uint32_t st, uint32_t rn, int32_t imm9);

    // Integer 64-bit ALU & logical instructions
    void EmitAdd(uint32_t rd, uint32_t rn, uint32_t rm);
    void EmitSub(uint32_t rd, uint32_t rn, uint32_t rm);
    void EmitAddImm(uint32_t rd, uint32_t rn, uint32_t imm12);
    void EmitSubImm(uint32_t rd, uint32_t rn, uint32_t imm12);
    void EmitSubsImm(uint32_t rd, uint32_t rn, uint32_t imm12);
    void EmitMul(uint32_t rd, uint32_t rn, uint32_t rm);
    void EmitSdiv(uint32_t rd, uint32_t rn, uint32_t rm);
    void EmitMsub(uint32_t rd, uint32_t rn, uint32_t rm, uint32_t ra);
    void EmitAnd(uint32_t rd, uint32_t rn, uint32_t rm);
    void EmitOrr(uint32_t rd, uint32_t rn, uint32_t rm);
    void EmitEor(uint32_t rd, uint32_t rn, uint32_t rm);
    void EmitNeg(uint32_t rd, uint32_t rm);

    // Comparisons & conditional set / select
    void EmitCmpReg(uint32_t rn, uint32_t rm);
    void EmitCmpImm(uint32_t rn, uint32_t imm12);
    void EmitCset(uint32_t rd, EVioArm64Cond cond);
    void EmitCsel(uint32_t rd, uint32_t rn, uint32_t rm, EVioArm64Cond cond);

    // IEEE-754 double-precision & single-precision scalar FP instructions
    void EmitFadd(uint32_t dd, uint32_t dn, uint32_t dm);
    void EmitFsub(uint32_t dd, uint32_t dn, uint32_t dm);
    void EmitFmul(uint32_t dd, uint32_t dn, uint32_t dm);
    void EmitFdiv(uint32_t dd, uint32_t dn, uint32_t dm);
    void EmitFaddS(uint32_t sd, uint32_t sn, uint32_t sm);
    void EmitFsubS(uint32_t sd, uint32_t sn, uint32_t sm);
    void EmitFmulS(uint32_t sd, uint32_t sn, uint32_t sm);
    void EmitFmaddS(uint32_t sd, uint32_t sn, uint32_t sm, uint32_t sa);
    void EmitFdivS(uint32_t sd, uint32_t sn, uint32_t sm);
    void EmitFminnmS(uint32_t sd, uint32_t sn, uint32_t sm);
    void EmitFmaxnmS(uint32_t sd, uint32_t sn, uint32_t sm);
    void EmitFmovS(uint32_t sd, uint32_t sn);
    void EmitFsqrtS(uint32_t sd, uint32_t sn);
    void EmitFsqrtD(uint32_t dd, uint32_t dn);
    void EmitFabsD(uint32_t dd, uint32_t dn);
    void EmitFminnmD(uint32_t dd, uint32_t dn, uint32_t dm);
    void EmitFmaxnmD(uint32_t dd, uint32_t dn, uint32_t dm);
    void EmitFcmp(uint32_t dn, uint32_t dm);
    void EmitFcmpZero(uint32_t dn);
    void EmitFcmpS(uint32_t sn, uint32_t sm);
    void EmitFcmpZeroS(uint32_t sn);
    void EmitFmovFromX(uint32_t dd, uint32_t xn);
    void EmitFmovSFromW(uint32_t sd, uint32_t wn);
    void EmitFmovImmOneS(uint32_t sd);
    void EmitScvtf(uint32_t dd, uint32_t xn);
    void EmitFcvtzs(uint32_t xd, uint32_t dn);

    // AArch64 NEON 128-bit 4-wide SIMD (.4S / .16B) instructions
    void EmitFaddV4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitFsubV4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitFmulV4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitFmlaV4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitFmlsV4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitFrintmV4S(uint32_t vd, uint32_t vn);
    void EmitFcvtmsV4S(uint32_t vd, uint32_t vn);
    void EmitAddV4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitMulV4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitMlaV4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitUshrV4S(uint32_t vd, uint32_t vn, uint32_t shift);
    void EmitUcvtfV4S(uint32_t vd, uint32_t vn);
    void EmitUzp1V4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitUzp2V4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitDupV4SScalar(uint32_t vd, uint32_t vn, uint32_t lane = 0u);
    void EmitDupV4SFromW(uint32_t vd, uint32_t wn);
    void EmitFaddpV4S(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitInsV4SFromW(uint32_t vd, uint32_t lane, uint32_t wn);
    void EmitInsV2DFromX(uint32_t vd, uint32_t lane, uint32_t xn);
    void EmitTblV16B(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitOrrV16B(uint32_t vd, uint32_t vn, uint32_t vm);
    void EmitEorV16B(uint32_t vd, uint32_t vn, uint32_t vm);

    // PC-relative branches (return word index of emitted branch for later patching)
    size_t EmitB(int32_t offset_words = 0);
    size_t EmitBCond(EVioArm64Cond cond, int32_t offset_words = 0);
    size_t EmitCbz(uint32_t rt, int32_t offset_words = 0);
    size_t EmitCbnz(uint32_t rt, int32_t offset_words = 0);

    bool PatchBranch26(size_t branch_word_idx, size_t target_word_idx);
    bool PatchBranch19(size_t branch_word_idx, size_t target_word_idx);

private:
    void EmitWord(uint32_t word) { words_.push_back(word); }
    std::vector<uint32_t> words_;
};

// RAII executable ARM64 machine-code block backed by MAP_JIT memory on Apple Silicon.
struct FVioArm64JitBlock {
    Uuid7 block_id = Uuid7::New();
    void* code_ptr = nullptr;
    size_t code_bytes = 0;
    size_t mapped_bytes = 0;
    size_t instr_count = 0;
    uint32_t num_regs = 0;
    bool is_double_mode = false;
    EVioArm64ReturnKind return_kind = EVioArm64ReturnKind::Int64;
    bool has_int_div_in_double_mode = false;
    bool is_neon_batch = false;
    EVioNeonVecOp neon_op = EVioNeonVecOp::Add;
    bool is_pcg_kernel = false;
    EVioPcgJitKernelOp pcg_op = EVioPcgJitKernelOp::PcgHashNoiseBatch;
    std::vector<uint32_t> words;

    FVioArm64JitBlock() = default;
    ~FVioArm64JitBlock();

    FVioArm64JitBlock(const FVioArm64JitBlock&) = delete;
    FVioArm64JitBlock& operator=(const FVioArm64JitBlock&) = delete;

    FVioArm64JitBlock(FVioArm64JitBlock&& other) noexcept;
    FVioArm64JitBlock& operator=(FVioArm64JitBlock&& other) noexcept;

    std::string DisassembleSummary() const;

private:
    void Release();
};

// Native Apple Silicon ARM64 machine-code compiler & executor for pure-numeric FVioRegPrograms.
class FVioArm64JitCompiler {
public:
    using Int64Fn     = int64_t (*)(int64_t* regs, int64_t max_steps, int64_t* out_status);
    using DoubleFn    = double  (*)(double*  regs, int64_t max_steps, int64_t* out_status);
    using NeonBatchFn = void    (*)(const FVioSimdVec4* a,
                                    const FVioSimdVec4* b,
                                    FVioSimdVec4* out,
                                    float* out_scalars,
                                    size_t count,
                                    float param);
    using PcgHashNoiseBatchFn = void (*)(const FVioSimdVec4* positions,
                                         float* io_densities,
                                         size_t count,
                                         const FVioPcgJitParams* params);
    using PcgDensityFilterAndTransformBatchFn = size_t (*)(const FVioSimdVec4* in_pos,
                                                           const float* in_dens,
                                                           FVioSimdVec4* out_pos,
                                                           uint8_t* out_keep,
                                                           size_t count,
                                                           const FVioPcgJitParams* params);

    static constexpr int64_t kStatusOk        = 0;
    static constexpr int64_t kStatusTimeout   = 1;
    static constexpr int64_t kStatusDivByZero = 2;

    static bool IsSupportedOnHost();
    static bool IsPureNumericProgram(const FVioRegProgram& prog);

    // Auto-selects Int64 vs Double specialization based on program constants & math intrinsics.
    static std::shared_ptr<FVioArm64JitBlock> Compile(const FVioRegProgram& prog,
                                                      std::string* out_err = nullptr);

    // Compiles explicitly into Int64 (double_mode=false) or Double (double_mode=true) machine code.
    static std::shared_ptr<FVioArm64JitBlock> CompileForMode(const FVioRegProgram& prog,
                                                             bool double_mode,
                                                             std::string* out_err = nullptr);

    static bool ExecuteInt64(const FVioArm64JitBlock& block,
                             int64_t* regs,
                             size_t reg_count,
                             int64_t max_steps,
                             int64_t& out_result,
                             int64_t& out_status);

    static bool ExecuteDouble(const FVioArm64JitBlock& block,
                              double* regs,
                              size_t reg_count,
                              int64_t max_steps,
                              double& out_result,
                              int64_t& out_status);

    // Wave 7 Track 6: Compile & execute native ARM64 NEON 128-bit 4-wide vector batch kernels.
    static std::shared_ptr<FVioArm64JitBlock> CompileVectorBatchOp(EVioNeonVecOp op,
                                                                   std::string* out_err = nullptr);

    static bool ExecuteVectorBatch(const FVioArm64JitBlock& blk,
                                   EVioNeonVecOp op,
                                   const FVioSimdVec4* a,
                                   const FVioSimdVec4* b,
                                   FVioSimdVec4* out,
                                   float* out_scalars,
                                   size_t count,
                                   float scalar_param = 1.0f);

    // Wave 8 Track 6: Compile & execute native ARM64 NEON PCG batch kernels.
    static std::shared_ptr<FVioArm64JitBlock> CompilePcgKernel(EVioPcgJitKernelOp op,
                                                               std::string* out_err = nullptr);

    static bool ExecutePcgHashNoiseBatch(const FVioArm64JitBlock& blk,
                                         const FVioSimdVec4* positions,
                                         float* io_densities,
                                         size_t count,
                                         const FVioPcgJitParams* params);

    static bool ExecutePcgTransformFilterBatch(const FVioArm64JitBlock& blk,
                                               const FVioSimdVec4* in_pos,
                                               const float* in_dens,
                                               FVioSimdVec4* out_pos,
                                               uint8_t* out_keep,
                                               size_t count,
                                               const FVioPcgJitParams* params,
                                               size_t* out_kept_count = nullptr);
};

// Wave 8 Track 6: UUIDv7 + content-hash keyed ARM64 JIT hot-swap compilation cache.
class FVioArm64JitHotCache {
public:
    std::shared_ptr<FVioArm64JitBlock> CompileOrGet(const Uuid7& script_id,
                                                    uint64_t content_hash,
                                                    const FVioRegProgram& prog,
                                                    double* out_compile_ms = nullptr,
                                                    bool* out_was_hot_swapped = nullptr,
                                                    std::string* out_err = nullptr);

    uint64_t HotSwapCount() const;
    uint64_t CacheHitCount() const;
    double LastCompileTimeMs() const;
    size_t CachedScriptCount() const;

    bool Invalidate(const Uuid7& script_id);
    void Clear();

private:
    struct CacheEntry {
        uint64_t content_hash = 0u;
        std::shared_ptr<FVioArm64JitBlock> block;
    };

    mutable std::mutex mutex_;
    std::unordered_map<Uuid7, CacheEntry> entries_;
    uint64_t hot_swap_count_ = 0u;
    uint64_t cache_hit_count_ = 0u;
    double last_compile_time_ms_ = 0.0;
};

// Convenience RAII handle wrapping a compiled ARM64 NEON 4-wide SIMD batch kernel.
struct FVioArm64NeonBatchKernel {
    Uuid7 kernel_id = Uuid7::New();
    EVioNeonVecOp op = EVioNeonVecOp::Add;
    std::shared_ptr<FVioArm64JitBlock> block;

    bool IsValid() const { return block != nullptr && block->code_ptr != nullptr && block->is_neon_batch; }

    static FVioArm64NeonBatchKernel Compile(EVioNeonVecOp vec_op, std::string* out_err = nullptr) {
        FVioArm64NeonBatchKernel kernel;
        kernel.op = vec_op;
        kernel.block = FVioArm64JitCompiler::CompileVectorBatchOp(vec_op, out_err);
        return kernel;
    }

    bool Execute(const FVioSimdVec4* a,
                 const FVioSimdVec4* b,
                 FVioSimdVec4* out,
                 float* out_scalars,
                 size_t count,
                 float scalar_param = 1.0f) const {
        if (!IsValid()) return false;
        return FVioArm64JitCompiler::ExecuteVectorBatch(
            *block, op, a, b, out, out_scalars, count, scalar_param);
    }
};

} // namespace ooovio
