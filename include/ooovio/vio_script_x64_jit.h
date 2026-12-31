#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_script_arm64_jit.h"
#include "ooovio/vio_script_jit.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooovio {

// Low-level x86-64 machine-code byte emitter with rel32 branch patching.
class FVioX64Emitter {
public:
    size_t Size() const { return code_.size(); }
    const std::vector<uint8_t>& Bytes() const { return code_; }

    void EmitU8(uint8_t b) { code_.push_back(b); }
    void EmitU32(uint32_t v) {
        code_.push_back(static_cast<uint8_t>(v & 0xFFu));
        code_.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        code_.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        code_.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    }
    void EmitU64(uint64_t v) {
        EmitU32(static_cast<uint32_t>(v & 0xFFFFFFFFull));
        EmitU32(static_cast<uint32_t>(v >> 32));
    }

    // REX helper: 0x40 | (W<<3) | (R<<2) | (X<<1) | B
    static uint8_t Rex(bool w, uint8_t reg_r, uint8_t idx_x, uint8_t rm_b) {
        return static_cast<uint8_t>(0x40u | (w ? 8u : 0u) |
            ((reg_r >> 3) << 2) | ((idx_x >> 3) << 1) | (rm_b >> 3));
    }
    static uint8_t ModRM(uint8_t mod, uint8_t reg, uint8_t rm) {
        return static_cast<uint8_t>(((mod & 3u) << 6) | ((reg & 7u) << 3) | (rm & 7u));
    }

    void EmitPush(uint8_t reg);
    void EmitPop(uint8_t reg);
    void EmitRet();
    void EmitMovRegReg64(uint8_t dst, uint8_t src);
    void EmitMovImm64(uint8_t dst, uint64_t imm);
    void EmitSubRspImm8(uint8_t imm);
    void EmitAddRspImm8(uint8_t imm);

    // [base + disp32] loads/stores (64-bit GP & IEEE-754 double XMM)
    void EmitLoadMem64(uint8_t dst, uint8_t base, int32_t disp);
    void EmitStoreMem64(uint8_t base, int32_t disp, uint8_t src);
    void EmitLoadXmmSD(uint8_t xmm_dst, uint8_t base, int32_t disp);
    void EmitStoreXmmSD(uint8_t base, int32_t disp, uint8_t xmm_src);

    // Integer 64-bit ALU
    void EmitAddReg64(uint8_t dst, uint8_t src);
    void EmitSubReg64(uint8_t dst, uint8_t src);
    void EmitImulReg64(uint8_t dst, uint8_t src);
    void EmitCqo();
    void EmitIdivReg64(uint8_t divisor);
    void EmitTestReg64(uint8_t a, uint8_t b);
    void EmitCmpReg64(uint8_t a, uint8_t b);
    void EmitDecReg64(uint8_t reg);
    void EmitXorReg64(uint8_t dst, uint8_t src);
    void EmitSetCC(uint8_t cc, uint8_t dst); // 0x0F (0x90|cc) /0
    void EmitMovzxByte64(uint8_t dst, uint8_t src);

    // Scalar IEEE-754 double SSE2 operations (xmm_dst, xmm_src)
    void EmitMovqXmmFromReg64(uint8_t xmm, uint8_t reg);
    void EmitMovqReg64FromXmm(uint8_t reg, uint8_t xmm);
    void EmitMovsdRegReg(uint8_t dst, uint8_t src);
    void EmitAddsd(uint8_t dst, uint8_t src);
    void EmitSubsd(uint8_t dst, uint8_t src);
    void EmitMulsd(uint8_t dst, uint8_t src);
    void EmitDivsd(uint8_t dst, uint8_t src);
    void EmitSqrtsd(uint8_t dst, uint8_t src);
    void EmitMinsd(uint8_t dst, uint8_t src);
    void EmitMaxsd(uint8_t dst, uint8_t src);
    void EmitXorpd(uint8_t dst, uint8_t src);
    void EmitAndpd(uint8_t dst, uint8_t src);
    void EmitUcomisd(uint8_t a, uint8_t b);
    void EmitCallReg64(uint8_t reg);

    // Rel32 branches (returns offset of the 4-byte displacement to patch)
    size_t EmitJmpRel32();
    size_t EmitJccRel32(uint8_t cc);
    void PatchRel32(size_t disp_offset, size_t target_offset);

private:
    std::vector<uint8_t> code_;
};

struct FVioX64JitBlock {
    Uuid7 block_id = Uuid7::New();
    void* code_ptr = nullptr;
    size_t code_bytes = 0;
    size_t mapped_bytes = 0;
    size_t instr_count = 0;
    uint32_t num_regs = 0;
    bool is_double_mode = false;
    bool is_simd_batch = false;
    bool is_pcg_kernel = false;
    bool uses_avx2 = false;
    bool uses_avx512 = false;
    EVioNeonVecOp vec_op = EVioNeonVecOp::Add;
    EVioPcgJitKernelOp pcg_op = EVioPcgJitKernelOp::PcgHashNoiseBatch;

    FVioX64JitBlock() = default;
    ~FVioX64JitBlock();

    FVioX64JitBlock(const FVioX64JitBlock&) = delete;
    FVioX64JitBlock& operator=(const FVioX64JitBlock&) = delete;
    FVioX64JitBlock(FVioX64JitBlock&& other) noexcept;
    FVioX64JitBlock& operator=(FVioX64JitBlock&& other) noexcept;

    std::string DisassembleSummary() const;

private:
    void Release();
};

// Native x86-64 machine-code JIT compiler (Microsoft x64 ABI on Windows, System V AMD64 on POSIX).
class FVioX64JitCompiler {
public:
    using Int64Fn  = int64_t (*)(int64_t* regs, int64_t max_steps, int64_t* out_status);
    using DoubleFn = double  (*)(double*  regs, int64_t max_steps, int64_t* out_status);
    using VecBatchFn = void  (*)(const FVioSimdVec4* a,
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
    static bool HostSupportsAvx2();
    static bool HostSupportsAvx512F();
    static bool IsPureNumericProgram(const FVioRegProgram& prog);

    static std::shared_ptr<FVioX64JitBlock> Compile(const FVioRegProgram& prog,
                                                    std::string* out_err = nullptr);
    static std::shared_ptr<FVioX64JitBlock> CompileForMode(const FVioRegProgram& prog,
                                                           bool double_mode,
                                                           std::string* out_err = nullptr);

    static bool ExecuteInt64(const FVioX64JitBlock& block,
                             int64_t* regs,
                             size_t reg_count,
                             int64_t max_steps,
                             int64_t& out_result,
                             int64_t& out_status);

    static bool ExecuteDouble(const FVioX64JitBlock& block,
                              double* regs,
                              size_t reg_count,
                              int64_t max_steps,
                              double& out_result,
                              int64_t& out_status);

    static std::shared_ptr<FVioX64JitBlock> CompileVectorBatchOp(EVioNeonVecOp op,
                                                                 std::string* out_err = nullptr);
    static bool ExecuteVectorBatch(const FVioX64JitBlock& blk,
                                   EVioNeonVecOp op,
                                   const FVioSimdVec4* a,
                                   const FVioSimdVec4* b,
                                   FVioSimdVec4* out,
                                   float* out_scalars,
                                   size_t count,
                                   float scalar_param = 1.0f);

    static std::shared_ptr<FVioX64JitBlock> CompilePcgKernel(EVioPcgJitKernelOp op,
                                                             std::string* out_err = nullptr);
    static bool ExecutePcgHashNoiseBatch(const FVioX64JitBlock& blk,
                                         const FVioSimdVec4* positions,
                                         float* io_densities,
                                         size_t count,
                                         const FVioPcgJitParams* params);
    static bool ExecutePcgTransformFilterBatch(const FVioX64JitBlock& blk,
                                               const FVioSimdVec4* in_pos,
                                               const float* in_dens,
                                               FVioSimdVec4* out_pos,
                                               uint8_t* out_keep,
                                               size_t count,
                                               const FVioPcgJitParams* params,
                                               size_t* out_kept_count = nullptr);
};

class FVioX64JitHotCache {
public:
    std::shared_ptr<FVioX64JitBlock> CompileOrGet(const Uuid7& script_id,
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
        std::shared_ptr<FVioX64JitBlock> block;
    };

    mutable std::mutex mutex_;
    std::unordered_map<Uuid7, CacheEntry> entries_;
    uint64_t hot_swap_count_ = 0u;
    uint64_t cache_hit_count_ = 0u;
    double last_compile_time_ms_ = 0.0;
};

} // namespace ooovio
