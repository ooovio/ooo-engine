#include "ooovio/vio_script_arm64_jit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <sstream>

#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
#define OOOVIO_ARM64_JIT_HOST 1
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#else
#define OOOVIO_ARM64_JIT_HOST 0
#endif

namespace ooovio {
namespace {

constexpr uint32_t kRegX0  = 0u;
constexpr uint32_t kRegX1  = 1u;
constexpr uint32_t kRegX2  = 2u;
constexpr uint32_t kRegX3  = 3u;
constexpr uint32_t kRegX4  = 4u;
constexpr uint32_t kRegX5  = 5u;
constexpr uint32_t kRegX6  = 6u;
constexpr uint32_t kRegX9  = 9u;
constexpr uint32_t kRegX10 = 10u;
constexpr uint32_t kRegX11 = 11u;
constexpr uint32_t kRegX12 = 12u;
constexpr uint32_t kRegX15 = 15u;
constexpr uint32_t kRegX16 = 16u;
constexpr uint32_t kRegX19 = 19u; // regs base pointer
constexpr uint32_t kRegX20 = 20u; // remaining watchdog steps
constexpr uint32_t kRegX21 = 21u; // out_status pointer
constexpr uint32_t kRegX22 = 22u; // callee-saved scratch / zero
constexpr uint32_t kRegFP  = 29u;
constexpr uint32_t kRegLR  = 30u;
constexpr uint32_t kRegSP  = 31u;
constexpr uint32_t kRegXZR = 31u;

constexpr uint32_t kRegD0  = 0u;
constexpr uint32_t kRegD1  = 1u;

static double TrampolineSin(double x) noexcept {
    return std::sin(x);
}

static double TrampolineCos(double x) noexcept {
    return std::cos(x);
}

static const char* NeonVecOpName(EVioNeonVecOp op) {
    switch (op) {
        case EVioNeonVecOp::Add:       return "Add";
        case EVioNeonVecOp::Sub:       return "Sub";
        case EVioNeonVecOp::Scale:     return "Scale";
        case EVioNeonVecOp::Mad:       return "Mad";
        case EVioNeonVecOp::Dot:       return "Dot";
        case EVioNeonVecOp::Cross:     return "Cross";
        case EVioNeonVecOp::Length:    return "Length";
        case EVioNeonVecOp::Normalize: return "Normalize";
        case EVioNeonVecOp::Lerp:      return "Lerp";
    }
    return "Unknown";
}

static const char* PcgKernelOpName(EVioPcgJitKernelOp op) {
    switch (op) {
        case EVioPcgJitKernelOp::PcgHashNoiseBatch:
            return "PcgHashNoiseBatch";
        case EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch:
            return "PcgDensityFilterAndTransformBatch";
    }
    return "Unknown";
}

static_assert(offsetof(FVioPcgJitParams, scale) == 0, "scale offset");
static_assert(offsetof(FVioPcgJitParams, persistence) == 4, "persistence offset");
static_assert(offsetof(FVioPcgJitParams, min_density) == 8, "min_density offset");
static_assert(offsetof(FVioPcgJitParams, max_density) == 12, "max_density offset");
static_assert(offsetof(FVioPcgJitParams, offset_xyz) == 16, "offset_xyz offset");
static_assert(offsetof(FVioPcgJitParams, scale_xyz) == 32, "scale_xyz offset");
static_assert(offsetof(FVioPcgJitParams, seed) == 48, "seed offset");
static_assert(offsetof(FVioPcgJitParams, octaves) == 52, "octaves offset");
static_assert(offsetof(FVioPcgJitParams, multiply_existing) == 56, "multiply_existing offset");
static_assert(offsetof(FVioPcgJitParams, invert_filter) == 60, "invert_filter offset");

enum class PatchKind : uint8_t {
    Branch26 = 0,
    Branch19
};

enum class PatchTargetKind : uint8_t {
    IrInstr = 0,
    Epilogue,
    TrapTimeout,
    TrapDivZero
};

struct PendingBranch {
    size_t word_idx = 0;
    PatchKind kind = PatchKind::Branch26;
    PatchTargetKind target_kind = PatchTargetKind::IrInstr;
    uint32_t target_ir = 0;
};

enum class InferredSlotType : uint8_t {
    Uninit = 0,
    Void,
    Bool,
    Int64,
    Double,
    Param,
    Mixed
};

static InferredSlotType JoinSlotTypes(InferredSlotType a, InferredSlotType b) {
    if (a == InferredSlotType::Uninit) return b;
    if (b == InferredSlotType::Uninit) return a;
    if (a == b) return a;
    return InferredSlotType::Mixed;
}

static void AnalyzeProgramTypes(const FVioRegProgram& prog,
                                uint32_t num_regs,
                                bool double_mode,
                                EVioArm64ReturnKind& out_return_kind,
                                bool& out_has_int_div_in_double_mode) {
    out_has_int_div_in_double_mode = false;
    const size_t n = prog.instrs.size();
    if (n == 0u) {
        out_return_kind = EVioArm64ReturnKind::Void;
        return;
    }

    std::vector<std::vector<InferredSlotType>> in_state(
        n, std::vector<InferredSlotType>(num_regs, InferredSlotType::Uninit));
    std::vector<bool> reachable(n, false);

    reachable[0] = true;
    const uint32_t param_limit = std::min<uint32_t>(prog.num_locals, num_regs);
    for (uint32_t r = 0; r < param_limit; ++r) {
        in_state[0][r] = InferredSlotType::Param;
    }

    auto mergeInto = [&](size_t target, const std::vector<InferredSlotType>& state) -> bool {
        if (target >= n) return false;
        bool diff = false;
        if (!reachable[target]) {
            reachable[target] = true;
            in_state[target] = state;
            return true;
        }
        auto& dst = in_state[target];
        for (uint32_t r = 0; r < num_regs; ++r) {
            const InferredSlotType merged = JoinSlotTypes(dst[r], state[r]);
            if (merged != dst[r]) {
                dst[r] = merged;
                diff = true;
            }
        }
        return diff;
    };

    bool changed = true;
    for (int iter = 0; iter < 16 && changed; ++iter) {
        changed = false;
        for (size_t i = 0; i < n; ++i) {
            if (!reachable[i]) continue;
            std::vector<InferredSlotType> state = in_state[i];
            const FVioRegInstr& ins = prog.instrs[i];
            switch (ins.op) {
                case EVioRegOp::LoadInt:
                    if (ins.dst < num_regs) state[ins.dst] = InferredSlotType::Int64;
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
                case EVioRegOp::LoadDouble:
                    if (ins.dst < num_regs) state[ins.dst] = InferredSlotType::Double;
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
                case EVioRegOp::LoadBool:
                    if (ins.dst < num_regs) state[ins.dst] = InferredSlotType::Bool;
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
                case EVioRegOp::Mov:
                    if (ins.dst < num_regs && ins.src_a < num_regs) {
                        state[ins.dst] = state[ins.src_a];
                    }
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
                case EVioRegOp::Add:
                case EVioRegOp::Sub:
                case EVioRegOp::Mul:
                case EVioRegOp::Div: {
                    const InferredSlotType ta = (ins.src_a < num_regs) ? state[ins.src_a] : InferredSlotType::Uninit;
                    const InferredSlotType tb = (ins.src_b < num_regs) ? state[ins.src_b] : InferredSlotType::Uninit;
                    if (ins.op == EVioRegOp::Div && double_mode &&
                        ta == InferredSlotType::Int64 && tb == InferredSlotType::Int64) {
                        out_has_int_div_in_double_mode = true;
                    }
                    if (ins.dst < num_regs) {
                        state[ins.dst] = double_mode ? InferredSlotType::Double : InferredSlotType::Int64;
                    }
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
                }
                case EVioRegOp::Less:
                case EVioRegOp::Greater:
                case EVioRegOp::Equal:
                case EVioRegOp::Not:
                    if (ins.dst < num_regs) state[ins.dst] = InferredSlotType::Bool;
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
                case EVioRegOp::Sqrt:
                case EVioRegOp::Sin:
                case EVioRegOp::Cos:
                    if (ins.dst < num_regs) {
                        state[ins.dst] = double_mode ? InferredSlotType::Double : InferredSlotType::Int64;
                    }
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
                case EVioRegOp::Abs:
                case EVioRegOp::Min:
                case EVioRegOp::Max:
                    if (ins.dst < num_regs) {
                        state[ins.dst] = double_mode ? InferredSlotType::Double : InferredSlotType::Int64;
                    }
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
                case EVioRegOp::Jump:
                    if (ins.target < n && mergeInto(ins.target, state)) changed = true;
                    break;
                case EVioRegOp::JumpIfNot:
                    if (ins.target < n && mergeInto(ins.target, state)) changed = true;
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
                case EVioRegOp::Return:
                case EVioRegOp::ReturnVoid:
                    break;
                default:
                    if (mergeInto(i + 1u, state)) changed = true;
                    break;
            }
        }
    }

    bool saw_value_return = false;
    bool saw_void_return = false;
    InferredSlotType ret_slot = InferredSlotType::Uninit;

    for (size_t i = 0; i < n; ++i) {
        if (!reachable[i]) continue;
        const FVioRegInstr& ins = prog.instrs[i];
        if (ins.op == EVioRegOp::Return) {
            saw_value_return = true;
            const InferredSlotType t = (ins.src_a < num_regs) ? in_state[i][ins.src_a] : InferredSlotType::Mixed;
            ret_slot = JoinSlotTypes(ret_slot, t);
        } else if (ins.op == EVioRegOp::ReturnVoid) {
            saw_void_return = true;
        } else if (ins.op == EVioRegOp::Jump || ins.op == EVioRegOp::JumpIfNot) {
            if (ins.target >= n) saw_void_return = true;
            if (ins.op == EVioRegOp::JumpIfNot && i + 1u == n) saw_void_return = true;
        } else if (i + 1u == n) {
            saw_void_return = true;
        }
    }

    if (!saw_value_return) {
        out_return_kind = EVioArm64ReturnKind::Void;
        return;
    }
    if (saw_void_return) {
        out_return_kind = EVioArm64ReturnKind::Mixed;
        return;
    }

    switch (ret_slot) {
        case InferredSlotType::Bool:
            out_return_kind = EVioArm64ReturnKind::Bool;
            break;
        case InferredSlotType::Int64:
            out_return_kind = double_mode ? EVioArm64ReturnKind::Double : EVioArm64ReturnKind::Int64;
            break;
        case InferredSlotType::Double:
            out_return_kind = EVioArm64ReturnKind::Double;
            break;
        case InferredSlotType::Param:
            out_return_kind = double_mode ? EVioArm64ReturnKind::Double : EVioArm64ReturnKind::Mixed;
            break;
        default:
            out_return_kind = EVioArm64ReturnKind::Mixed;
            break;
    }
}

static void EmitLoadRegX(FVioArm64Emitter& e, uint32_t rt, uint16_t reg_idx) {
    const uint32_t byte_off = static_cast<uint32_t>(reg_idx) * 8u;
    if (byte_off <= 32760u) {
        e.EmitLdrX(rt, kRegX19, byte_off);
    } else {
        e.EmitMovImm64(kRegX15, byte_off);
        e.EmitAdd(kRegX15, kRegX19, kRegX15);
        e.EmitLdrX(rt, kRegX15, 0u);
    }
}

static void EmitStoreRegX(FVioArm64Emitter& e, uint32_t rt, uint16_t reg_idx) {
    const uint32_t byte_off = static_cast<uint32_t>(reg_idx) * 8u;
    if (byte_off <= 32760u) {
        e.EmitStrX(rt, kRegX19, byte_off);
    } else {
        e.EmitMovImm64(kRegX15, byte_off);
        e.EmitAdd(kRegX15, kRegX19, kRegX15);
        e.EmitStrX(rt, kRegX15, 0u);
    }
}

static void EmitLoadRegD(FVioArm64Emitter& e, uint32_t dt, uint16_t reg_idx) {
    const uint32_t byte_off = static_cast<uint32_t>(reg_idx) * 8u;
    if (byte_off <= 32760u) {
        e.EmitLdrD(dt, kRegX19, byte_off);
    } else {
        e.EmitMovImm64(kRegX15, byte_off);
        e.EmitAdd(kRegX15, kRegX19, kRegX15);
        e.EmitLdrD(dt, kRegX15, 0u);
    }
}

static void EmitStoreRegD(FVioArm64Emitter& e, uint32_t dt, uint16_t reg_idx) {
    const uint32_t byte_off = static_cast<uint32_t>(reg_idx) * 8u;
    if (byte_off <= 32760u) {
        e.EmitStrD(dt, kRegX19, byte_off);
    } else {
        e.EmitMovImm64(kRegX15, byte_off);
        e.EmitAdd(kRegX15, kRegX19, kRegX15);
        e.EmitStrD(dt, kRegX15, 0u);
    }
}

static const char* CondName(uint32_t cond) {
    switch (cond & 0xFu) {
        case 0x0u: return "eq";
        case 0x1u: return "ne";
        case 0x2u: return "cs";
        case 0x3u: return "cc";
        case 0x4u: return "mi";
        case 0x5u: return "pl";
        case 0x6u: return "vs";
        case 0x7u: return "vc";
        case 0x8u: return "hi";
        case 0x9u: return "ls";
        case 0xAu: return "ge";
        case 0xBu: return "lt";
        case 0xCu: return "gt";
        case 0xDu: return "le";
        case 0xEu: return "al";
        default:   return "nv";
    }
}

static std::string RegNameX(uint32_t r, bool allow_sp = false) {
    r &= 31u;
    if (r == 31u) return allow_sp ? "sp" : "xzr";
    return "x" + std::to_string(r);
}

static std::string DisassembleWord(uint32_t w, size_t word_idx) {
    char buf[128];
    const auto signExtend = [](uint32_t val, int bits) -> int32_t {
        const uint32_t shift = 32u - static_cast<uint32_t>(bits);
        return static_cast<int32_t>(val << shift) >> shift;
    };

    if ((w & 0xFFFFFC1Fu) == 0xD65F0000u) {
        const uint32_t rn = (w >> 5) & 31u;
        if (rn == 30u) return "ret";
        std::snprintf(buf, sizeof(buf), "ret x%u", rn);
        return buf;
    }
    if ((w & 0xFFFFFC1Fu) == 0xD63F0000u) {
        const uint32_t rn = (w >> 5) & 31u;
        std::snprintf(buf, sizeof(buf), "blr x%u", rn);
        return buf;
    }
    // STP / LDP (64-bit)
    if ((w & 0xFFC00000u) == 0xA9800000u || (w & 0xFFC00000u) == 0xA9000000u ||
        (w & 0xFFC00000u) == 0xA9400000u || (w & 0xFFC00000u) == 0xA8C00000u) {
        const uint32_t rt1 = w & 31u;
        const uint32_t rn  = (w >> 5) & 31u;
        const uint32_t rt2 = (w >> 10) & 31u;
        const int32_t imm  = signExtend((w >> 15) & 0x7Fu, 7) * 8;
        const uint32_t op  = w & 0xFFC00000u;
        if (op == 0xA9800000u) {
            std::snprintf(buf, sizeof(buf), "stp %s, %s, [%s, #%d]!",
                          RegNameX(rt1).c_str(), RegNameX(rt2).c_str(), RegNameX(rn, true).c_str(), imm);
        } else if (op == 0xA9000000u) {
            std::snprintf(buf, sizeof(buf), "stp %s, %s, [%s, #%d]",
                          RegNameX(rt1).c_str(), RegNameX(rt2).c_str(), RegNameX(rn, true).c_str(), imm);
        } else if (op == 0xA9400000u) {
            std::snprintf(buf, sizeof(buf), "ldp %s, %s, [%s, #%d]",
                          RegNameX(rt1).c_str(), RegNameX(rt2).c_str(), RegNameX(rn, true).c_str(), imm);
        } else {
            std::snprintf(buf, sizeof(buf), "ldp %s, %s, [%s], #%d",
                          RegNameX(rt1).c_str(), RegNameX(rt2).c_str(), RegNameX(rn, true).c_str(), imm);
        }
        return buf;
    }
    // MOVZ / MOVK / MOVN
    if ((w & 0xFF800000u) == 0xD2800000u || (w & 0xFF800000u) == 0xF2800000u || (w & 0xFF800000u) == 0x92800000u) {
        const uint32_t rd    = w & 31u;
        const uint32_t imm16 = (w >> 5) & 0xFFFFu;
        const uint32_t hw    = (w >> 21) & 3u;
        const char* mnem = ((w & 0xFF800000u) == 0xD2800000u) ? "movz"
                         : ((w & 0xFF800000u) == 0xF2800000u) ? "movk" : "movn";
        std::snprintf(buf, sizeof(buf), "%s %s, #0x%x, lsl #%u", mnem, RegNameX(rd).c_str(), imm16, hw * 16u);
        return buf;
    }
    // LDR / STR Q (128-bit NEON unsigned offset & post-index) and S (32-bit scalar FP)
    if ((w & 0xFFC00000u) == 0x3DC00000u || (w & 0xFFC00000u) == 0x3D800000u) {
        const uint32_t qt  = w & 31u;
        const uint32_t rn  = (w >> 5) & 31u;
        const uint32_t off = ((w >> 10) & 0xFFFu) * 16u;
        const bool is_load = (w & 0x00400000u) != 0u;
        std::snprintf(buf, sizeof(buf), "%s q%u, [%s, #%u]",
                      is_load ? "ldr" : "str", qt, RegNameX(rn, true).c_str(), off);
        return buf;
    }
    if ((w & 0xFFE00C00u) == 0x3CC00400u || (w & 0xFFE00C00u) == 0x3C800400u) {
        const uint32_t qt  = w & 31u;
        const uint32_t rn  = (w >> 5) & 31u;
        const int32_t imm9 = signExtend((w >> 12) & 0x1FFu, 9);
        const bool is_load = (w & 0x00400000u) != 0u;
        std::snprintf(buf, sizeof(buf), "%s q%u, [%s], #%d",
                      is_load ? "ldr" : "str", qt, RegNameX(rn, true).c_str(), imm9);
        return buf;
    }
    if ((w & 0xFFC00000u) == 0xBD400000u || (w & 0xFFC00000u) == 0xBD000000u) {
        const uint32_t st  = w & 31u;
        const uint32_t rn  = (w >> 5) & 31u;
        const uint32_t off = ((w >> 10) & 0xFFFu) * 4u;
        const bool is_load = (w & 0x00400000u) != 0u;
        std::snprintf(buf, sizeof(buf), "%s s%u, [%s, #%u]",
                      is_load ? "ldr" : "str", st, RegNameX(rn, true).c_str(), off);
        return buf;
    }
    if ((w & 0xFFE00C00u) == 0xBC000400u || (w & 0xFFE00C00u) == 0xBC400400u) {
        const uint32_t st  = w & 31u;
        const uint32_t rn  = (w >> 5) & 31u;
        const int32_t imm9 = signExtend((w >> 12) & 0x1FFu, 9);
        const bool is_load = (w & 0x00400000u) != 0u;
        std::snprintf(buf, sizeof(buf), "%s s%u, [%s], #%d",
                      is_load ? "ldr" : "str", st, RegNameX(rn, true).c_str(), imm9);
        return buf;
    }
    if ((w & 0xFFC00000u) == 0xB9400000u) {
        const uint32_t wt  = w & 31u;
        const uint32_t rn  = (w >> 5) & 31u;
        const uint32_t off = ((w >> 10) & 0xFFFu) * 4u;
        std::snprintf(buf, sizeof(buf), "ldr w%u, [%s, #%u]", wt, RegNameX(rn, true).c_str(), off);
        return buf;
    }
    if ((w & 0xFFE00C00u) == 0x38000400u) {
        const uint32_t wt  = w & 31u;
        const uint32_t rn  = (w >> 5) & 31u;
        const int32_t imm9 = signExtend((w >> 12) & 0x1FFu, 9);
        std::snprintf(buf, sizeof(buf), "strb w%u, [%s], #%d", wt, RegNameX(rn, true).c_str(), imm9);
        return buf;
    }
    // NEON .4S arithmetic (FADD / FSUB / FMUL / FMLA / FMLS / FADDP / ADD / MUL / MLA / UZP1 / UZP2)
    if ((w & 0xFFE0FC00u) == 0x4E20D400u || (w & 0xFFE0FC00u) == 0x4EA0D400u ||
        (w & 0xFFE0FC00u) == 0x6E20DC00u || (w & 0xFFE0FC00u) == 0x4E20CC00u ||
        (w & 0xFFE0FC00u) == 0x4EA0CC00u || (w & 0xFFE0FC00u) == 0x6E20D400u ||
        (w & 0xFFE0FC00u) == 0x4EA08400u || (w & 0xFFE0FC00u) == 0x4EA09C00u ||
        (w & 0xFFE0FC00u) == 0x4EA09400u || (w & 0xFFE0FC00u) == 0x4E801800u ||
        (w & 0xFFE0FC00u) == 0x4E805800u) {
        const uint32_t vd = w & 31u;
        const uint32_t vn = (w >> 5) & 31u;
        const uint32_t vm = (w >> 16) & 31u;
        const uint32_t op = w & 0xFFE0FC00u;
        const char* mnem = (op == 0x4E20D400u) ? "fadd"
                         : (op == 0x4EA0D400u) ? "fsub"
                         : (op == 0x6E20DC00u) ? "fmul"
                         : (op == 0x4E20CC00u) ? "fmla"
                         : (op == 0x4EA0CC00u) ? "fmls"
                         : (op == 0x6E20D400u) ? "faddp"
                         : (op == 0x4EA08400u) ? "add"
                         : (op == 0x4EA09C00u) ? "mul"
                         : (op == 0x4EA09400u) ? "mla"
                         : (op == 0x4E801800u) ? "uzp1" : "uzp2";
        std::snprintf(buf, sizeof(buf), "%s v%u.4s, v%u.4s, v%u.4s", mnem, vd, vn, vm);
        return buf;
    }
    if ((w & 0xFFFFFC00u) == 0x4E219800u || (w & 0xFFFFFC00u) == 0x4E21B800u ||
        (w & 0xFFFFFC00u) == 0x6E21D800u) {
        const uint32_t op = w & 0xFFFFFC00u;
        const char* mnem = (op == 0x4E219800u) ? "frintm"
                         : (op == 0x4E21B800u) ? "fcvtms" : "ucvtf";
        std::snprintf(buf, sizeof(buf), "%s v%u.4s, v%u.4s", mnem, w & 31u, (w >> 5) & 31u);
        return buf;
    }
    if ((w & 0xFF80FC00u) == 0x6F000400u) {
        const uint32_t immhb = (w >> 16) & 0x7Fu;
        if (immhb >= 32u && immhb < 64u) {
            std::snprintf(buf, sizeof(buf), "ushr v%u.4s, v%u.4s, #%u",
                          w & 31u, (w >> 5) & 31u, 64u - immhb);
            return buf;
        }
    }
    if ((w & 0xFFFFFC00u) == 0x4E040C00u) {
        std::snprintf(buf, sizeof(buf), "dup v%u.4s, w%u", w & 31u, (w >> 5) & 31u);
        return buf;
    }
    if ((w & 0xFFE0FC00u) == 0x4EA01C00u) {
        std::snprintf(buf, sizeof(buf), "orr v%u.16b, v%u.16b, v%u.16b", w & 31u, (w >> 5) & 31u, (w >> 16) & 31u);
        return buf;
    }
    if ((w & 0xFFE0FC00u) == 0x6E201C00u) {
        std::snprintf(buf, sizeof(buf), "eor v%u.16b, v%u.16b, v%u.16b", w & 31u, (w >> 5) & 31u, (w >> 16) & 31u);
        return buf;
    }
    if ((w & 0xFFE0FC00u) == 0x4E000000u) {
        std::snprintf(buf, sizeof(buf), "tbl v%u.16b, {v%u.16b}, v%u.16b", w & 31u, (w >> 5) & 31u, (w >> 16) & 31u);
        return buf;
    }
    if ((w & 0xFFE0FC00u) == 0x4E000400u) {
        const uint32_t imm5 = (w >> 16) & 0x1Fu;
        if ((imm5 & 7u) == 4u) {
            std::snprintf(buf, sizeof(buf), "dup v%u.4s, v%u.s[%u]", w & 31u, (w >> 5) & 31u, (imm5 >> 3) & 3u);
            return buf;
        }
    }
    if ((w & 0xFFE0FC00u) == 0x4E001C00u) {
        const uint32_t imm5 = (w >> 16) & 0x1Fu;
        const uint32_t vd   = w & 31u;
        const uint32_t rn   = (w >> 5) & 31u;
        if ((imm5 & 7u) == 4u) {
            std::snprintf(buf, sizeof(buf), "ins v%u.s[%u], w%s", vd, (imm5 >> 3) & 3u,
                          (rn == 31u) ? "zr" : std::to_string(rn).c_str());
            return buf;
        }
        if ((imm5 & 0xFu) == 8u) {
            std::snprintf(buf, sizeof(buf), "ins v%u.d[%u], %s", vd, (imm5 >> 4) & 1u, RegNameX(rn).c_str());
            return buf;
        }
    }
    // Scalar FP intrinsics (FSQRT S/D, FABS D, FMINNM/FMAXNM D, FDIV S, FCMP S, FMOV S, FCVTZS)
    if ((w & 0xFFFFFC00u) == 0x1E21C000u) {
        std::snprintf(buf, sizeof(buf), "fsqrt s%u, s%u", w & 31u, (w >> 5) & 31u);
        return buf;
    }
    if ((w & 0xFFFFFC00u) == 0x1E61C000u) {
        std::snprintf(buf, sizeof(buf), "fsqrt d%u, d%u", w & 31u, (w >> 5) & 31u);
        return buf;
    }
    if ((w & 0xFFFFFC00u) == 0x1E60C000u) {
        std::snprintf(buf, sizeof(buf), "fabs d%u, d%u", w & 31u, (w >> 5) & 31u);
        return buf;
    }
    if ((w & 0xFFE0FC00u) == 0x1E607800u || (w & 0xFFE0FC00u) == 0x1E606800u) {
        const char* mnem = ((w & 0xFFE0FC00u) == 0x1E607800u) ? "fminnm" : "fmaxnm";
        std::snprintf(buf, sizeof(buf), "%s d%u, d%u, d%u", mnem, w & 31u, (w >> 5) & 31u, (w >> 16) & 31u);
        return buf;
    }
    if ((w & 0xFFE0FC00u) == 0x1E201800u || (w & 0xFFE0FC00u) == 0x1E202800u ||
        (w & 0xFFE0FC00u) == 0x1E203800u || (w & 0xFFE0FC00u) == 0x1E200800u ||
        (w & 0xFFE0FC00u) == 0x1E207800u || (w & 0xFFE0FC00u) == 0x1E206800u) {
        const uint32_t op = w & 0xFFE0FC00u;
        const char* mnem = (op == 0x1E202800u) ? "fadd"
                         : (op == 0x1E203800u) ? "fsub"
                         : (op == 0x1E200800u) ? "fmul"
                         : (op == 0x1E201800u) ? "fdiv"
                         : (op == 0x1E207800u) ? "fminnm" : "fmaxnm";
        std::snprintf(buf, sizeof(buf), "%s s%u, s%u, s%u", mnem, w & 31u, (w >> 5) & 31u, (w >> 16) & 31u);
        return buf;
    }
    if ((w & 0xFFE08000u) == 0x1F000000u) {
        std::snprintf(buf, sizeof(buf), "fmadd s%u, s%u, s%u, s%u",
                      w & 31u, (w >> 5) & 31u, (w >> 16) & 31u, (w >> 10) & 31u);
        return buf;
    }
    if ((w & 0xFFFFFC00u) == 0x1E204000u) {
        std::snprintf(buf, sizeof(buf), "fmov s%u, s%u", w & 31u, (w >> 5) & 31u);
        return buf;
    }
    if ((w & 0xFFE0FC1Fu) == 0x1E202000u) {
        std::snprintf(buf, sizeof(buf), "fcmp s%u, s%u", (w >> 5) & 31u, (w >> 16) & 31u);
        return buf;
    }
    if ((w & 0xFFFFFC1Fu) == 0x1E202008u) {
        std::snprintf(buf, sizeof(buf), "fcmp s%u, #0.0", (w >> 5) & 31u);
        return buf;
    }
    if ((w & 0xFFFFFC00u) == 0x1E270000u) {
        const uint32_t rn = (w >> 5) & 31u;
        std::snprintf(buf, sizeof(buf), "fmov s%u, w%s", w & 31u,
                      (rn == 31u) ? "zr" : std::to_string(rn).c_str());
        return buf;
    }
    if ((w & 0xFFFFFFE0u) == 0x1E2E1000u) {
        std::snprintf(buf, sizeof(buf), "fmov s%u, #1.0", w & 31u);
        return buf;
    }
    if ((w & 0xFFFFFC00u) == 0x9E780000u) {
        std::snprintf(buf, sizeof(buf), "fcvtzs %s, d%u", RegNameX(w & 31u).c_str(), (w >> 5) & 31u);
        return buf;
    }
    // CSEL Xd, Xn, Xm, cond
    if ((w & 0xFFE00C00u) == 0x9A800000u) {
        std::snprintf(buf, sizeof(buf), "csel %s, %s, %s, %s",
                      RegNameX(w & 31u).c_str(), RegNameX((w >> 5) & 31u).c_str(),
                      RegNameX((w >> 16) & 31u).c_str(), CondName((w >> 12) & 0xFu));
        return buf;
    }
    // LDR / STR (unsigned offset, 64-bit GP & FP)
    if ((w & 0xFFC00000u) == 0xF9400000u || (w & 0xFFC00000u) == 0xF9000000u ||
        (w & 0xFFC00000u) == 0xFD400000u || (w & 0xFFC00000u) == 0xFD000000u) {
        const uint32_t rt   = w & 31u;
        const uint32_t rn   = (w >> 5) & 31u;
        const uint32_t off  = ((w >> 10) & 0xFFFu) * 8u;
        const bool is_load  = (w & 0x00400000u) != 0u;
        const bool is_fp    = (w & 0x04000000u) != 0u;
        if (is_fp) {
            std::snprintf(buf, sizeof(buf), "%s d%u, [%s, #%u]",
                          is_load ? "ldr" : "str", rt, RegNameX(rn, true).c_str(), off);
        } else {
            std::snprintf(buf, sizeof(buf), "%s %s, [%s, #%u]",
                          is_load ? "ldr" : "str", RegNameX(rt).c_str(), RegNameX(rn, true).c_str(), off);
        }
        return buf;
    }
    // ADD/SUB/SUBS immediate
    if ((w & 0xFF000000u) == 0x91000000u || (w & 0xFF000000u) == 0xD1000000u || (w & 0xFF000000u) == 0xF1000000u) {
        const uint32_t rd    = w & 31u;
        const uint32_t rn    = (w >> 5) & 31u;
        const uint32_t imm12 = (w >> 10) & 0xFFFu;
        const uint32_t op    = w & 0xFF000000u;
        if (op == 0xF1000000u && rd == 31u) {
            std::snprintf(buf, sizeof(buf), "cmp %s, #%u", RegNameX(rn, true).c_str(), imm12);
        } else if (op == 0x91000000u && imm12 == 0u && (rd == 31u || rn == 31u)) {
            std::snprintf(buf, sizeof(buf), "mov %s, %s", RegNameX(rd, true).c_str(), RegNameX(rn, true).c_str());
        } else {
            const char* mnem = (op == 0x91000000u) ? "add" : (op == 0xD1000000u) ? "sub" : "subs";
            std::snprintf(buf, sizeof(buf), "%s %s, %s, #%u",
                          mnem, RegNameX(rd, op != 0xF1000000u).c_str(), RegNameX(rn, true).c_str(), imm12);
        }
        return buf;
    }
    // ADD/SUB/SUBS/CMP/NEG shifted register
    if ((w & 0xFFE0FC00u) == 0x8B000000u || (w & 0xFFE0FC00u) == 0xCB000000u || (w & 0xFFE0FC00u) == 0xEB000000u) {
        const uint32_t rd = w & 31u;
        const uint32_t rn = (w >> 5) & 31u;
        const uint32_t rm = (w >> 16) & 31u;
        const uint32_t op = w & 0xFFE0FC00u;
        if (op == 0xEB000000u && rd == 31u) {
            std::snprintf(buf, sizeof(buf), "cmp %s, %s", RegNameX(rn).c_str(), RegNameX(rm).c_str());
        } else if (op == 0xCB000000u && rn == 31u) {
            std::snprintf(buf, sizeof(buf), "neg %s, %s", RegNameX(rd).c_str(), RegNameX(rm).c_str());
        } else {
            const char* mnem = (op == 0x8B000000u) ? "add" : (op == 0xCB000000u) ? "sub" : "subs";
            std::snprintf(buf, sizeof(buf), "%s %s, %s, %s",
                          mnem, RegNameX(rd).c_str(), RegNameX(rn).c_str(), RegNameX(rm).c_str());
        }
        return buf;
    }
    // MUL / MSUB
    if ((w & 0xFFE08000u) == 0x9B000000u || (w & 0xFFE08000u) == 0x9B008000u) {
        const uint32_t rd = w & 31u;
        const uint32_t rn = (w >> 5) & 31u;
        const uint32_t ra = (w >> 10) & 31u;
        const uint32_t rm = (w >> 16) & 31u;
        if ((w & 0x00008000u) == 0u && ra == 31u) {
            std::snprintf(buf, sizeof(buf), "mul %s, %s, %s",
                          RegNameX(rd).c_str(), RegNameX(rn).c_str(), RegNameX(rm).c_str());
        } else if ((w & 0x00008000u) != 0u) {
            std::snprintf(buf, sizeof(buf), "msub %s, %s, %s, %s",
                          RegNameX(rd).c_str(), RegNameX(rn).c_str(), RegNameX(rm).c_str(), RegNameX(ra).c_str());
        } else {
            std::snprintf(buf, sizeof(buf), "madd %s, %s, %s, %s",
                          RegNameX(rd).c_str(), RegNameX(rn).c_str(), RegNameX(rm).c_str(), RegNameX(ra).c_str());
        }
        return buf;
    }
    // SDIV
    if ((w & 0xFFE0FC00u) == 0x9AC00C00u) {
        const uint32_t rd = w & 31u;
        const uint32_t rn = (w >> 5) & 31u;
        const uint32_t rm = (w >> 16) & 31u;
        std::snprintf(buf, sizeof(buf), "sdiv %s, %s, %s",
                      RegNameX(rd).c_str(), RegNameX(rn).c_str(), RegNameX(rm).c_str());
        return buf;
    }
    // AND / ORR / MOV / EOR
    if ((w & 0xFFE0FC00u) == 0x8A000000u || (w & 0xFFE0FC00u) == 0xAA000000u || (w & 0xFFE0FC00u) == 0xCA000000u) {
        const uint32_t rd = w & 31u;
        const uint32_t rn = (w >> 5) & 31u;
        const uint32_t rm = (w >> 16) & 31u;
        const uint32_t op = w & 0xFFE0FC00u;
        if (op == 0xAA000000u && rn == 31u) {
            std::snprintf(buf, sizeof(buf), "mov %s, %s", RegNameX(rd).c_str(), RegNameX(rm).c_str());
        } else {
            const char* mnem = (op == 0x8A000000u) ? "and" : (op == 0xAA000000u) ? "orr" : "eor";
            std::snprintf(buf, sizeof(buf), "%s %s, %s, %s",
                          mnem, RegNameX(rd).c_str(), RegNameX(rn).c_str(), RegNameX(rm).c_str());
        }
        return buf;
    }
    // CSET (CSINC Xd, XZR, XZR, invert(cond))
    if ((w & 0xFFFF0FE0u) == 0x9A9F07E0u) {
        const uint32_t rd   = w & 31u;
        const uint32_t cond = ((w >> 12) & 0xFu) ^ 1u;
        std::snprintf(buf, sizeof(buf), "cset %s, %s", RegNameX(rd).c_str(), CondName(cond));
        return buf;
    }
    // Double FP ALU
    if ((w & 0xFFE0FC00u) == 0x1E602800u || (w & 0xFFE0FC00u) == 0x1E603800u ||
        (w & 0xFFE0FC00u) == 0x1E600800u || (w & 0xFFE0FC00u) == 0x1E601800u) {
        const uint32_t dd = w & 31u;
        const uint32_t dn = (w >> 5) & 31u;
        const uint32_t dm = (w >> 16) & 31u;
        const uint32_t op = w & 0xFFE0FC00u;
        const char* mnem = (op == 0x1E602800u) ? "fadd"
                         : (op == 0x1E603800u) ? "fsub"
                         : (op == 0x1E600800u) ? "fmul" : "fdiv";
        std::snprintf(buf, sizeof(buf), "%s d%u, d%u, d%u", mnem, dd, dn, dm);
        return buf;
    }
    // FCMP
    if ((w & 0xFFE0FC1Fu) == 0x1E602000u) {
        const uint32_t dn = (w >> 5) & 31u;
        const uint32_t dm = (w >> 16) & 31u;
        std::snprintf(buf, sizeof(buf), "fcmp d%u, d%u", dn, dm);
        return buf;
    }
    if ((w & 0xFFFFFC1Fu) == 0x1E602008u) {
        const uint32_t dn = (w >> 5) & 31u;
        std::snprintf(buf, sizeof(buf), "fcmp d%u, #0.0", dn);
        return buf;
    }
    // FMOV Dd, Xn / SCVTF Dd, Xn
    if ((w & 0xFFFFFC00u) == 0x9E670000u) {
        std::snprintf(buf, sizeof(buf), "fmov d%u, %s", w & 31u, RegNameX((w >> 5) & 31u).c_str());
        return buf;
    }
    if ((w & 0xFFFFFC00u) == 0x9E620000u) {
        std::snprintf(buf, sizeof(buf), "scvtf d%u, %s", w & 31u, RegNameX((w >> 5) & 31u).c_str());
        return buf;
    }
    // B imm26
    if ((w & 0xFC000000u) == 0x14000000u) {
        const int32_t off = signExtend(w & 0x03FFFFFFu, 26);
        const int64_t tgt = static_cast<int64_t>(word_idx) + off;
        std::snprintf(buf, sizeof(buf), "b #%d (pc+%lld)", off * 4, static_cast<long long>(tgt * 4));
        return buf;
    }
    // B.cond imm19
    if ((w & 0xFF000010u) == 0x54000000u) {
        const int32_t off   = signExtend((w >> 5) & 0x7FFFFu, 19);
        const uint32_t cond = w & 0xFu;
        const int64_t tgt   = static_cast<int64_t>(word_idx) + off;
        std::snprintf(buf, sizeof(buf), "b.%s #%d (pc+%lld)", CondName(cond), off * 4, static_cast<long long>(tgt * 4));
        return buf;
    }
    // CBZ / CBNZ
    if ((w & 0xFE000000u) == 0xB4000000u) {
        const int32_t off = signExtend((w >> 5) & 0x7FFFFu, 19);
        const uint32_t rt = w & 31u;
        const bool is_nz  = (w & 0x01000000u) != 0u;
        const int64_t tgt = static_cast<int64_t>(word_idx) + off;
        std::snprintf(buf, sizeof(buf), "%s %s, #%d (pc+%lld)",
                      is_nz ? "cbnz" : "cbz", RegNameX(rt).c_str(), off * 4, static_cast<long long>(tgt * 4));
        return buf;
    }

    std::snprintf(buf, sizeof(buf), ".word 0x%08x", w);
    return buf;
}

} // namespace

// ============================================================================
// FVioArm64Emitter
// ============================================================================
void FVioArm64Emitter::EmitStpPre(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t imm_bytes) {
    const uint32_t imm7 = static_cast<uint32_t>(imm_bytes / 8) & 0x7Fu;
    EmitWord(0xA9800000u | (imm7 << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt1 & 31u));
}

void FVioArm64Emitter::EmitStpOff(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t imm_bytes) {
    const uint32_t imm7 = static_cast<uint32_t>(imm_bytes / 8) & 0x7Fu;
    EmitWord(0xA9000000u | (imm7 << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt1 & 31u));
}

void FVioArm64Emitter::EmitLdpOff(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t imm_bytes) {
    const uint32_t imm7 = static_cast<uint32_t>(imm_bytes / 8) & 0x7Fu;
    EmitWord(0xA9400000u | (imm7 << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt1 & 31u));
}

void FVioArm64Emitter::EmitLdpPost(uint32_t rt1, uint32_t rt2, uint32_t rn, int32_t imm_bytes) {
    const uint32_t imm7 = static_cast<uint32_t>(imm_bytes / 8) & 0x7Fu;
    EmitWord(0xA8C00000u | (imm7 << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt1 & 31u));
}

void FVioArm64Emitter::EmitRet(uint32_t rn) {
    EmitWord(0xD65F0000u | ((rn & 31u) << 5));
}

void FVioArm64Emitter::EmitBlr(uint32_t rn) {
    EmitWord(0xD63F0000u | ((rn & 31u) << 5));
}

void FVioArm64Emitter::EmitMovReg(uint32_t rd, uint32_t rm) {
    EmitWord(0xAA0003E0u | ((rm & 31u) << 16) | (rd & 31u));
}

void FVioArm64Emitter::EmitMovFromSp(uint32_t rd) {
    EmitAddImm(rd, kRegSP, 0u);
}

void FVioArm64Emitter::EmitMovz(uint32_t rd, uint16_t imm16, uint32_t shift_hw) {
    EmitWord(0xD2800000u | ((shift_hw & 3u) << 21) | (static_cast<uint32_t>(imm16) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitMovk(uint32_t rd, uint16_t imm16, uint32_t shift_hw) {
    EmitWord(0xF2800000u | ((shift_hw & 3u) << 21) | (static_cast<uint32_t>(imm16) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitMovn(uint32_t rd, uint16_t imm16, uint32_t shift_hw) {
    EmitWord(0x92800000u | ((shift_hw & 3u) << 21) | (static_cast<uint32_t>(imm16) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitMovImm64(uint32_t rd, uint64_t value) {
    if (value == 0u) {
        EmitMovz(rd, 0u, 0u);
        return;
    }
    const uint64_t inv = ~value;
    if (inv == 0u) {
        EmitMovn(rd, 0u, 0u);
        return;
    }
    // Single-instruction MOVN for values whose bitwise complement fits in one 16-bit lane.
    uint32_t inv_nonzero_lanes = 0u;
    uint32_t inv_last_hw = 0u;
    for (uint32_t hw = 0u; hw < 4u; ++hw) {
        if (((inv >> (hw * 16u)) & 0xFFFFu) != 0u) {
            ++inv_nonzero_lanes;
            inv_last_hw = hw;
        }
    }
    if (inv_nonzero_lanes == 1u) {
        EmitMovn(rd, static_cast<uint16_t>((inv >> (inv_last_hw * 16u)) & 0xFFFFu), inv_last_hw);
        return;
    }

    bool emitted_first = false;
    for (uint32_t hw = 0u; hw < 4u; ++hw) {
        const uint16_t chunk = static_cast<uint16_t>((value >> (hw * 16u)) & 0xFFFFu);
        if (chunk == 0u) continue;
        if (!emitted_first) {
            EmitMovz(rd, chunk, hw);
            emitted_first = true;
        } else {
            EmitMovk(rd, chunk, hw);
        }
    }
}

void FVioArm64Emitter::EmitLdrX(uint32_t rt, uint32_t rn, uint32_t byte_offset) {
    const uint32_t imm12 = (byte_offset / 8u) & 0xFFFu;
    EmitWord(0xF9400000u | (imm12 << 10) | ((rn & 31u) << 5) | (rt & 31u));
}

void FVioArm64Emitter::EmitStrX(uint32_t rt, uint32_t rn, uint32_t byte_offset) {
    const uint32_t imm12 = (byte_offset / 8u) & 0xFFFu;
    EmitWord(0xF9000000u | (imm12 << 10) | ((rn & 31u) << 5) | (rt & 31u));
}

void FVioArm64Emitter::EmitLdrD(uint32_t dt, uint32_t rn, uint32_t byte_offset) {
    const uint32_t imm12 = (byte_offset / 8u) & 0xFFFu;
    EmitWord(0xFD400000u | (imm12 << 10) | ((rn & 31u) << 5) | (dt & 31u));
}

void FVioArm64Emitter::EmitStrD(uint32_t dt, uint32_t rn, uint32_t byte_offset) {
    const uint32_t imm12 = (byte_offset / 8u) & 0xFFFu;
    EmitWord(0xFD000000u | (imm12 << 10) | ((rn & 31u) << 5) | (dt & 31u));
}

void FVioArm64Emitter::EmitLdrW(uint32_t wt, uint32_t rn, uint32_t byte_offset) {
    const uint32_t imm12 = (byte_offset / 4u) & 0xFFFu;
    EmitWord(0xB9400000u | (imm12 << 10) | ((rn & 31u) << 5) | (wt & 31u));
}

void FVioArm64Emitter::EmitStrBPost(uint32_t wt, uint32_t rn, int32_t imm9) {
    EmitWord(0x38000400u | ((static_cast<uint32_t>(imm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (wt & 31u));
}

void FVioArm64Emitter::EmitLdrQ(uint32_t qt, uint32_t rn, uint32_t byte_offset) {
    const uint32_t imm12 = (byte_offset / 16u) & 0xFFFu;
    EmitWord(0x3DC00000u | (imm12 << 10) | ((rn & 31u) << 5) | (qt & 31u));
}

void FVioArm64Emitter::EmitStrQ(uint32_t qt, uint32_t rn, uint32_t byte_offset) {
    const uint32_t imm12 = (byte_offset / 16u) & 0xFFFu;
    EmitWord(0x3D800000u | (imm12 << 10) | ((rn & 31u) << 5) | (qt & 31u));
}

void FVioArm64Emitter::EmitLdrQPost(uint32_t qt, uint32_t rn, int32_t imm9) {
    EmitWord(0x3CC00400u | ((static_cast<uint32_t>(imm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (qt & 31u));
}

void FVioArm64Emitter::EmitStrQPost(uint32_t qt, uint32_t rn, int32_t imm9) {
    EmitWord(0x3C800400u | ((static_cast<uint32_t>(imm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (qt & 31u));
}

void FVioArm64Emitter::EmitLdrS(uint32_t st, uint32_t rn, uint32_t byte_offset) {
    const uint32_t imm12 = (byte_offset / 4u) & 0xFFFu;
    EmitWord(0xBD400000u | (imm12 << 10) | ((rn & 31u) << 5) | (st & 31u));
}

void FVioArm64Emitter::EmitLdrSPost(uint32_t st, uint32_t rn, int32_t imm9) {
    EmitWord(0xBC400400u | ((static_cast<uint32_t>(imm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (st & 31u));
}

void FVioArm64Emitter::EmitStrS(uint32_t st, uint32_t rn, uint32_t byte_offset) {
    const uint32_t imm12 = (byte_offset / 4u) & 0xFFFu;
    EmitWord(0xBD000000u | (imm12 << 10) | ((rn & 31u) << 5) | (st & 31u));
}

void FVioArm64Emitter::EmitStrSPost(uint32_t st, uint32_t rn, int32_t imm9) {
    EmitWord(0xBC000400u | ((static_cast<uint32_t>(imm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (st & 31u));
}

void FVioArm64Emitter::EmitAdd(uint32_t rd, uint32_t rn, uint32_t rm) {
    EmitWord(0x8B000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitSub(uint32_t rd, uint32_t rn, uint32_t rm) {
    EmitWord(0xCB000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitAddImm(uint32_t rd, uint32_t rn, uint32_t imm12) {
    EmitWord(0x91000000u | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitSubImm(uint32_t rd, uint32_t rn, uint32_t imm12) {
    EmitWord(0xD1000000u | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitSubsImm(uint32_t rd, uint32_t rn, uint32_t imm12) {
    EmitWord(0xF1000000u | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitMul(uint32_t rd, uint32_t rn, uint32_t rm) {
    EmitWord(0x9B007C00u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitSdiv(uint32_t rd, uint32_t rn, uint32_t rm) {
    EmitWord(0x9AC00C00u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitMsub(uint32_t rd, uint32_t rn, uint32_t rm, uint32_t ra) {
    EmitWord(0x9B008000u | ((rm & 31u) << 16) | ((ra & 31u) << 10) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitAnd(uint32_t rd, uint32_t rn, uint32_t rm) {
    EmitWord(0x8A000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitOrr(uint32_t rd, uint32_t rn, uint32_t rm) {
    EmitWord(0xAA000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitEor(uint32_t rd, uint32_t rn, uint32_t rm) {
    EmitWord(0xCA000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitNeg(uint32_t rd, uint32_t rm) {
    EmitSub(rd, kRegXZR, rm);
}

void FVioArm64Emitter::EmitCmpReg(uint32_t rn, uint32_t rm) {
    EmitWord(0xEB00001Fu | ((rm & 31u) << 16) | ((rn & 31u) << 5));
}

void FVioArm64Emitter::EmitCmpImm(uint32_t rn, uint32_t imm12) {
    EmitSubsImm(kRegXZR, rn, imm12);
}

void FVioArm64Emitter::EmitCset(uint32_t rd, EVioArm64Cond cond) {
    const uint32_t inv_cond = (static_cast<uint32_t>(cond) ^ 1u) & 0xFu;
    EmitWord(0x9A9F07E0u | (inv_cond << 12) | (rd & 31u));
}

void FVioArm64Emitter::EmitCsel(uint32_t rd, uint32_t rn, uint32_t rm, EVioArm64Cond cond) {
    EmitWord(0x9A800000u | ((rm & 31u) << 16) | ((static_cast<uint32_t>(cond) & 0xFu) << 12) |
             ((rn & 31u) << 5) | (rd & 31u));
}

void FVioArm64Emitter::EmitFadd(uint32_t dd, uint32_t dn, uint32_t dm) {
    EmitWord(0x1E602800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFsub(uint32_t dd, uint32_t dn, uint32_t dm) {
    EmitWord(0x1E603800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFmul(uint32_t dd, uint32_t dn, uint32_t dm) {
    EmitWord(0x1E600800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFdiv(uint32_t dd, uint32_t dn, uint32_t dm) {
    EmitWord(0x1E601800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFaddS(uint32_t sd, uint32_t sn, uint32_t sm) {
    EmitWord(0x1E202800u | ((sm & 31u) << 16) | ((sn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFsubS(uint32_t sd, uint32_t sn, uint32_t sm) {
    EmitWord(0x1E203800u | ((sm & 31u) << 16) | ((sn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFmulS(uint32_t sd, uint32_t sn, uint32_t sm) {
    EmitWord(0x1E200800u | ((sm & 31u) << 16) | ((sn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFmaddS(uint32_t sd, uint32_t sn, uint32_t sm, uint32_t sa) {
    EmitWord(0x1F000000u | ((sm & 31u) << 16) | ((sa & 31u) << 10) | ((sn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFdivS(uint32_t sd, uint32_t sn, uint32_t sm) {
    EmitWord(0x1E201800u | ((sm & 31u) << 16) | ((sn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFminnmS(uint32_t sd, uint32_t sn, uint32_t sm) {
    EmitWord(0x1E207800u | ((sm & 31u) << 16) | ((sn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFmaxnmS(uint32_t sd, uint32_t sn, uint32_t sm) {
    EmitWord(0x1E206800u | ((sm & 31u) << 16) | ((sn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFmovS(uint32_t sd, uint32_t sn) {
    EmitWord(0x1E204000u | ((sn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFsqrtS(uint32_t sd, uint32_t sn) {
    EmitWord(0x1E21C000u | ((sn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFsqrtD(uint32_t dd, uint32_t dn) {
    EmitWord(0x1E61C000u | ((dn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFabsD(uint32_t dd, uint32_t dn) {
    EmitWord(0x1E60C000u | ((dn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFminnmD(uint32_t dd, uint32_t dn, uint32_t dm) {
    EmitWord(0x1E607800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFmaxnmD(uint32_t dd, uint32_t dn, uint32_t dm) {
    EmitWord(0x1E606800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFcmp(uint32_t dn, uint32_t dm) {
    EmitWord(0x1E602000u | ((dm & 31u) << 16) | ((dn & 31u) << 5));
}

void FVioArm64Emitter::EmitFcmpZero(uint32_t dn) {
    EmitWord(0x1E602008u | ((dn & 31u) << 5));
}

void FVioArm64Emitter::EmitFcmpS(uint32_t sn, uint32_t sm) {
    EmitWord(0x1E202000u | ((sm & 31u) << 16) | ((sn & 31u) << 5));
}

void FVioArm64Emitter::EmitFcmpZeroS(uint32_t sn) {
    EmitWord(0x1E202008u | ((sn & 31u) << 5));
}

void FVioArm64Emitter::EmitFmovFromX(uint32_t dd, uint32_t xn) {
    EmitWord(0x9E670000u | ((xn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFmovSFromW(uint32_t sd, uint32_t wn) {
    EmitWord(0x1E270000u | ((wn & 31u) << 5) | (sd & 31u));
}

void FVioArm64Emitter::EmitFmovImmOneS(uint32_t sd) {
    EmitWord(0x1E2E1000u | (sd & 31u));
}

void FVioArm64Emitter::EmitScvtf(uint32_t dd, uint32_t xn) {
    EmitWord(0x9E620000u | ((xn & 31u) << 5) | (dd & 31u));
}

void FVioArm64Emitter::EmitFcvtzs(uint32_t xd, uint32_t dn) {
    EmitWord(0x9E780000u | ((dn & 31u) << 5) | (xd & 31u));
}

void FVioArm64Emitter::EmitFaddV4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4E20D400u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitFsubV4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4EA0D400u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitFmulV4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x6E20DC00u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitFmlaV4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4E20CC00u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitFmlsV4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4EA0CC00u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitFrintmV4S(uint32_t vd, uint32_t vn) {
    EmitWord(0x4E219800u | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitFcvtmsV4S(uint32_t vd, uint32_t vn) {
    EmitWord(0x4E21B800u | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitAddV4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4EA08400u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitMulV4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4EA09C00u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitMlaV4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4EA09400u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitUshrV4S(uint32_t vd, uint32_t vn, uint32_t shift) {
    const uint32_t clamped = std::clamp<uint32_t>(shift, 1u, 32u);
    const uint32_t immhb = 64u - clamped;
    EmitWord(0x6F000400u | ((immhb & 0x7Fu) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitUcvtfV4S(uint32_t vd, uint32_t vn) {
    EmitWord(0x6E21D800u | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitUzp1V4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4E801800u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitUzp2V4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4E805800u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitDupV4SScalar(uint32_t vd, uint32_t vn, uint32_t lane) {
    const uint32_t imm5 = ((lane & 3u) << 3) | 4u;
    EmitWord(0x4E000400u | (imm5 << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitDupV4SFromW(uint32_t vd, uint32_t wn) {
    EmitWord(0x4E040C00u | ((wn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitFaddpV4S(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x6E20D400u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitInsV4SFromW(uint32_t vd, uint32_t lane, uint32_t wn) {
    const uint32_t imm5 = ((lane & 3u) << 3) | 4u;
    EmitWord(0x4E001C00u | (imm5 << 16) | ((wn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitInsV2DFromX(uint32_t vd, uint32_t lane, uint32_t xn) {
    const uint32_t imm5 = ((lane & 1u) << 4) | 8u;
    EmitWord(0x4E001C00u | (imm5 << 16) | ((xn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitTblV16B(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4E000000u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitOrrV16B(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x4EA01C00u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

void FVioArm64Emitter::EmitEorV16B(uint32_t vd, uint32_t vn, uint32_t vm) {
    EmitWord(0x6E201C00u | ((vm & 31u) << 16) | ((vn & 31u) << 5) | (vd & 31u));
}

size_t FVioArm64Emitter::EmitB(int32_t offset_words) {
    const size_t idx = words_.size();
    EmitWord(0x14000000u | (static_cast<uint32_t>(offset_words) & 0x03FFFFFFu));
    return idx;
}

size_t FVioArm64Emitter::EmitBCond(EVioArm64Cond cond, int32_t offset_words) {
    const size_t idx = words_.size();
    EmitWord(0x54000000u | ((static_cast<uint32_t>(offset_words) & 0x7FFFFu) << 5) | (static_cast<uint32_t>(cond) & 0xFu));
    return idx;
}

size_t FVioArm64Emitter::EmitCbz(uint32_t rt, int32_t offset_words) {
    const size_t idx = words_.size();
    EmitWord(0xB4000000u | ((static_cast<uint32_t>(offset_words) & 0x7FFFFu) << 5) | (rt & 31u));
    return idx;
}

size_t FVioArm64Emitter::EmitCbnz(uint32_t rt, int32_t offset_words) {
    const size_t idx = words_.size();
    EmitWord(0xB5000000u | ((static_cast<uint32_t>(offset_words) & 0x7FFFFu) << 5) | (rt & 31u));
    return idx;
}

bool FVioArm64Emitter::PatchBranch26(size_t branch_word_idx, size_t target_word_idx) {
    if (branch_word_idx >= words_.size()) return false;
    const int64_t diff = static_cast<int64_t>(target_word_idx) - static_cast<int64_t>(branch_word_idx);
    if (diff < -(1LL << 25) || diff >= (1LL << 25)) return false;
    words_[branch_word_idx] = (words_[branch_word_idx] & 0xFC000000u) | (static_cast<uint32_t>(diff) & 0x03FFFFFFu);
    return true;
}

bool FVioArm64Emitter::PatchBranch19(size_t branch_word_idx, size_t target_word_idx) {
    if (branch_word_idx >= words_.size()) return false;
    const int64_t diff = static_cast<int64_t>(target_word_idx) - static_cast<int64_t>(branch_word_idx);
    if (diff < -(1LL << 18) || diff >= (1LL << 18)) return false;
    words_[branch_word_idx] = (words_[branch_word_idx] & 0xFF00001Fu) | ((static_cast<uint32_t>(diff) & 0x7FFFFu) << 5);
    return true;
}

// ============================================================================
// FVioArm64JitBlock
// ============================================================================
void FVioArm64JitBlock::Release() {
#if OOOVIO_ARM64_JIT_HOST
    if (code_ptr != nullptr && mapped_bytes > 0u) {
        munmap(code_ptr, mapped_bytes);
    }
#endif
    code_ptr = nullptr;
    code_bytes = 0u;
    mapped_bytes = 0u;
}

FVioArm64JitBlock::~FVioArm64JitBlock() {
    Release();
}

FVioArm64JitBlock::FVioArm64JitBlock(FVioArm64JitBlock&& other) noexcept
    : block_id(other.block_id),
      code_ptr(other.code_ptr),
      code_bytes(other.code_bytes),
      mapped_bytes(other.mapped_bytes),
      instr_count(other.instr_count),
      num_regs(other.num_regs),
      is_double_mode(other.is_double_mode),
      return_kind(other.return_kind),
      has_int_div_in_double_mode(other.has_int_div_in_double_mode),
      is_neon_batch(other.is_neon_batch),
      neon_op(other.neon_op),
      is_pcg_kernel(other.is_pcg_kernel),
      pcg_op(other.pcg_op),
      words(std::move(other.words)) {
    other.code_ptr = nullptr;
    other.code_bytes = 0u;
    other.mapped_bytes = 0u;
    other.instr_count = 0u;
}

FVioArm64JitBlock& FVioArm64JitBlock::operator=(FVioArm64JitBlock&& other) noexcept {
    if (this != &other) {
        Release();
        block_id = other.block_id;
        code_ptr = other.code_ptr;
        code_bytes = other.code_bytes;
        mapped_bytes = other.mapped_bytes;
        instr_count = other.instr_count;
        num_regs = other.num_regs;
        is_double_mode = other.is_double_mode;
        return_kind = other.return_kind;
        has_int_div_in_double_mode = other.has_int_div_in_double_mode;
        is_neon_batch = other.is_neon_batch;
        neon_op = other.neon_op;
        is_pcg_kernel = other.is_pcg_kernel;
        pcg_op = other.pcg_op;
        words = std::move(other.words);
        other.code_ptr = nullptr;
        other.code_bytes = 0u;
        other.mapped_bytes = 0u;
        other.instr_count = 0u;
    }
    return *this;
}

std::string FVioArm64JitBlock::DisassembleSummary() const {
    std::ostringstream oss;
    oss << "FVioArm64JitBlock[" << block_id.ToString() << "] mode=";
    if (is_pcg_kernel) {
        oss << "pcg_kernel(" << PcgKernelOpName(pcg_op) << ")";
    } else if (is_neon_batch) {
        oss << "neon_batch(" << NeonVecOpName(neon_op) << ")";
    } else {
        oss << (is_double_mode ? "double" : "int64");
    }
    oss << " instrs=" << instr_count
        << " bytes=" << code_bytes
        << " regs=" << num_regs << "\n";
    for (size_t i = 0; i < words.size(); ++i) {
        char hdr[32];
        std::snprintf(hdr, sizeof(hdr), "  +%04zx: %08x  ", i * 4u, words[i]);
        oss << hdr << DisassembleWord(words[i], i) << "\n";
    }
    return oss.str();
}

// ============================================================================
// FVioArm64JitCompiler
// ============================================================================
bool FVioArm64JitCompiler::IsSupportedOnHost() {
#if OOOVIO_ARM64_JIT_HOST
    return true;
#else
    return false;
#endif
}

bool FVioArm64JitCompiler::IsPureNumericProgram(const FVioRegProgram& prog) {
    if (!prog.string_pool.empty() || !prog.vec_pool.empty()) {
        return false;
    }
    for (const auto& ins : prog.instrs) {
        switch (ins.op) {
            case EVioRegOp::Nop:
            case EVioRegOp::LoadInt:
            case EVioRegOp::LoadDouble:
            case EVioRegOp::LoadBool:
            case EVioRegOp::Mov:
            case EVioRegOp::Add:
            case EVioRegOp::Sub:
            case EVioRegOp::Mul:
            case EVioRegOp::Div:
            case EVioRegOp::Less:
            case EVioRegOp::Greater:
            case EVioRegOp::Equal:
            case EVioRegOp::Not:
            case EVioRegOp::Jump:
            case EVioRegOp::JumpIfNot:
            case EVioRegOp::Return:
            case EVioRegOp::ReturnVoid:
            case EVioRegOp::Sqrt:
            case EVioRegOp::Sin:
            case EVioRegOp::Cos:
            case EVioRegOp::Abs:
            case EVioRegOp::Min:
            case EVioRegOp::Max:
                break;
            case EVioRegOp::LoadString:
            case EVioRegOp::LoadVector:
            default:
                return false;
        }
    }
    return true;
}

std::shared_ptr<FVioArm64JitBlock> FVioArm64JitCompiler::Compile(const FVioRegProgram& prog,
                                                                 std::string* out_err) {
    if (!IsPureNumericProgram(prog)) {
        if (out_err) *out_err = "Program contains non-numeric operations";
        return nullptr;
    }
    bool needs_double = false;
    for (const auto& ins : prog.instrs) {
        if (ins.op == EVioRegOp::LoadDouble ||
            ins.op == EVioRegOp::Sqrt ||
            ins.op == EVioRegOp::Sin ||
            ins.op == EVioRegOp::Cos ||
            ins.op == EVioRegOp::Abs ||
            ins.op == EVioRegOp::Min ||
            ins.op == EVioRegOp::Max) {
            needs_double = true;
            break;
        }
    }
    return CompileForMode(prog, needs_double, out_err);
}

std::shared_ptr<FVioArm64JitBlock> FVioArm64JitCompiler::CompileForMode(const FVioRegProgram& prog,
                                                                        bool double_mode,
                                                                        std::string* out_err) {
    if (!IsSupportedOnHost()) {
        if (out_err) *out_err = "Native ARM64 JIT is only supported on Apple Silicon (macOS arm64)";
        return nullptr;
    }
    if (!IsPureNumericProgram(prog)) {
        if (out_err) *out_err = "Program contains non-numeric operations";
        return nullptr;
    }

    uint32_t max_reg_plus1 = prog.num_regs;
    for (const auto& ins : prog.instrs) {
        if (!double_mode && ins.op == EVioRegOp::LoadDouble) {
            if (out_err) *out_err = "Cannot compile LoadDouble in int64 mode";
            return nullptr;
        }
        switch (ins.op) {
            case EVioRegOp::LoadInt:
            case EVioRegOp::LoadDouble:
            case EVioRegOp::LoadBool:
                max_reg_plus1 = std::max<uint32_t>(max_reg_plus1, static_cast<uint32_t>(ins.dst) + 1u);
                break;
            case EVioRegOp::Mov:
            case EVioRegOp::Not:
            case EVioRegOp::Sqrt:
            case EVioRegOp::Sin:
            case EVioRegOp::Cos:
            case EVioRegOp::Abs:
                max_reg_plus1 = std::max<uint32_t>(max_reg_plus1, static_cast<uint32_t>(ins.dst) + 1u);
                max_reg_plus1 = std::max<uint32_t>(max_reg_plus1, static_cast<uint32_t>(ins.src_a) + 1u);
                break;
            case EVioRegOp::Add:
            case EVioRegOp::Sub:
            case EVioRegOp::Mul:
            case EVioRegOp::Div:
            case EVioRegOp::Less:
            case EVioRegOp::Greater:
            case EVioRegOp::Equal:
            case EVioRegOp::Min:
            case EVioRegOp::Max:
                max_reg_plus1 = std::max<uint32_t>(max_reg_plus1, static_cast<uint32_t>(ins.dst) + 1u);
                max_reg_plus1 = std::max<uint32_t>(max_reg_plus1, static_cast<uint32_t>(ins.src_a) + 1u);
                max_reg_plus1 = std::max<uint32_t>(max_reg_plus1, static_cast<uint32_t>(ins.src_b) + 1u);
                break;
            case EVioRegOp::JumpIfNot:
            case EVioRegOp::Return:
                max_reg_plus1 = std::max<uint32_t>(max_reg_plus1, static_cast<uint32_t>(ins.src_a) + 1u);
                break;
            case EVioRegOp::Jump:
                if (ins.target > prog.instrs.size()) {
                    if (out_err) *out_err = "Invalid Jump target index";
                    return nullptr;
                }
                break;
            default:
                break;
        }
        if (ins.op == EVioRegOp::JumpIfNot && ins.target > prog.instrs.size()) {
            if (out_err) *out_err = "Invalid JumpIfNot target index";
            return nullptr;
        }
    }

    FVioArm64Emitter e;
    std::vector<size_t> ir_word_offset(prog.instrs.size() + 1u, 0u);
    std::vector<PendingBranch> pending;
    pending.reserve(prog.instrs.size() / 2u + 8u);

    // Prologue: save x29, x30, x19..x22 in a 48-byte 16-byte-aligned stack frame.
    e.EmitStpPre(kRegFP, kRegLR, kRegSP, -48);
    e.EmitMovFromSp(kRegFP);
    e.EmitStpOff(kRegX19, kRegX20, kRegSP, 16);
    e.EmitStpOff(kRegX21, kRegX22, kRegSP, 32);
    e.EmitMovReg(kRegX19, kRegX0);  // regs*
    e.EmitMovReg(kRegX20, kRegX1);  // max_steps
    e.EmitMovReg(kRegX21, kRegX2);  // out_status*
    e.EmitMovReg(kRegX22, kRegXZR); // 0
    e.EmitStrX(kRegXZR, kRegX21, 0u);

    const uint32_t n_instrs = static_cast<uint32_t>(prog.instrs.size());
    for (uint32_t i = 0; i < n_instrs; ++i) {
        ir_word_offset[i] = e.WordCount();
        const FVioRegInstr& ins = prog.instrs[i];

        if (!double_mode) {
            // ---------------------------- INT64 MODE ----------------------------
            switch (ins.op) {
                case EVioRegOp::Nop:
                    break;
                case EVioRegOp::LoadInt:
                    e.EmitMovImm64(kRegX9, static_cast<uint64_t>(ins.imm_i64));
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::LoadBool:
                    e.EmitMovImm64(kRegX9, ins.imm_i64 != 0 ? 1u : 0u);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Mov:
                    if (ins.dst != ins.src_a) {
                        EmitLoadRegX(e, kRegX9, ins.src_a);
                        EmitStoreRegX(e, kRegX9, ins.dst);
                    }
                    break;
                case EVioRegOp::Add:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    EmitLoadRegX(e, kRegX10, ins.src_b);
                    e.EmitAdd(kRegX9, kRegX9, kRegX10);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Sub:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    EmitLoadRegX(e, kRegX10, ins.src_b);
                    e.EmitSub(kRegX9, kRegX9, kRegX10);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Mul:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    EmitLoadRegX(e, kRegX10, ins.src_b);
                    e.EmitMul(kRegX9, kRegX9, kRegX10);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Div: {
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    EmitLoadRegX(e, kRegX10, ins.src_b);
                    const size_t cbz_idx = e.EmitCbz(kRegX10, 0);
                    pending.push_back(PendingBranch{cbz_idx, PatchKind::Branch19, PatchTargetKind::TrapDivZero, 0u});
                    e.EmitSdiv(kRegX9, kRegX9, kRegX10);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                }
                case EVioRegOp::Less:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    EmitLoadRegX(e, kRegX10, ins.src_b);
                    e.EmitCmpReg(kRegX9, kRegX10);
                    e.EmitCset(kRegX9, EVioArm64Cond::LT);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Greater:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    EmitLoadRegX(e, kRegX10, ins.src_b);
                    e.EmitCmpReg(kRegX9, kRegX10);
                    e.EmitCset(kRegX9, EVioArm64Cond::GT);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Equal:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    EmitLoadRegX(e, kRegX10, ins.src_b);
                    e.EmitCmpReg(kRegX9, kRegX10);
                    e.EmitCset(kRegX9, EVioArm64Cond::EQ);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Not:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    e.EmitCmpImm(kRegX9, 0u);
                    e.EmitCset(kRegX9, EVioArm64Cond::EQ);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Jump: {
                    if (ins.target <= i) {
                        e.EmitSubsImm(kRegX20, kRegX20, 1u);
                        const size_t ble_idx = e.EmitBCond(EVioArm64Cond::LE, 0);
                        pending.push_back(PendingBranch{ble_idx, PatchKind::Branch19, PatchTargetKind::TrapTimeout, 0u});
                    }
                    const size_t b_idx = e.EmitB(0);
                    pending.push_back(PendingBranch{b_idx, PatchKind::Branch26, PatchTargetKind::IrInstr, ins.target});
                    break;
                }
                case EVioRegOp::JumpIfNot: {
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    if (ins.target <= i) {
                        // Backward conditional branch: skip watchdog when not taken.
                        const size_t skip_idx = e.EmitCbnz(kRegX9, 0);
                        e.EmitSubsImm(kRegX20, kRegX20, 1u);
                        const size_t ble_idx = e.EmitBCond(EVioArm64Cond::LE, 0);
                        pending.push_back(PendingBranch{ble_idx, PatchKind::Branch19, PatchTargetKind::TrapTimeout, 0u});
                        const size_t b_idx = e.EmitB(0);
                        pending.push_back(PendingBranch{b_idx, PatchKind::Branch26, PatchTargetKind::IrInstr, ins.target});
                        e.PatchBranch19(skip_idx, e.WordCount());
                    } else {
                        const size_t cbz_idx = e.EmitCbz(kRegX9, 0);
                        pending.push_back(PendingBranch{cbz_idx, PatchKind::Branch19, PatchTargetKind::IrInstr, ins.target});
                    }
                    break;
                }
                case EVioRegOp::Return: {
                    EmitLoadRegX(e, kRegX0, ins.src_a);
                    const size_t b_idx = e.EmitB(0);
                    pending.push_back(PendingBranch{b_idx, PatchKind::Branch26, PatchTargetKind::Epilogue, 0u});
                    break;
                }
                case EVioRegOp::ReturnVoid: {
                    e.EmitMovReg(kRegX0, kRegXZR);
                    const size_t b_idx = e.EmitB(0);
                    pending.push_back(PendingBranch{b_idx, PatchKind::Branch26, PatchTargetKind::Epilogue, 0u});
                    break;
                }
                case EVioRegOp::Sqrt:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    e.EmitScvtf(kRegD0, kRegX9);
                    e.EmitFsqrtD(kRegD0, kRegD0);
                    e.EmitFcvtzs(kRegX9, kRegD0);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Sin:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    e.EmitScvtf(kRegD0, kRegX9);
                    e.EmitMovImm64(kRegX16, reinterpret_cast<uint64_t>(&TrampolineSin));
                    e.EmitBlr(kRegX16);
                    e.EmitFcvtzs(kRegX9, kRegD0);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Cos:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    e.EmitScvtf(kRegD0, kRegX9);
                    e.EmitMovImm64(kRegX16, reinterpret_cast<uint64_t>(&TrampolineCos));
                    e.EmitBlr(kRegX16);
                    e.EmitFcvtzs(kRegX9, kRegD0);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Abs:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    e.EmitCmpImm(kRegX9, 0u);
                    e.EmitNeg(kRegX10, kRegX9);
                    e.EmitCsel(kRegX9, kRegX10, kRegX9, EVioArm64Cond::LT);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Min:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    EmitLoadRegX(e, kRegX10, ins.src_b);
                    e.EmitCmpReg(kRegX9, kRegX10);
                    e.EmitCsel(kRegX9, kRegX9, kRegX10, EVioArm64Cond::LT);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                case EVioRegOp::Max:
                    EmitLoadRegX(e, kRegX9, ins.src_a);
                    EmitLoadRegX(e, kRegX10, ins.src_b);
                    e.EmitCmpReg(kRegX9, kRegX10);
                    e.EmitCsel(kRegX9, kRegX9, kRegX10, EVioArm64Cond::GT);
                    EmitStoreRegX(e, kRegX9, ins.dst);
                    break;
                default:
                    if (out_err) *out_err = "Unsupported opcode in int64 ARM64 JIT";
                    return nullptr;
            }
        } else {
            // --------------------------- DOUBLE MODE ----------------------------
            auto emitLoadDoubleImm = [&](double val, uint16_t dst) {
                uint64_t bits = 0u;
                std::memcpy(&bits, &val, sizeof(bits));
                e.EmitMovImm64(kRegX9, bits);
                e.EmitFmovFromX(kRegD0, kRegX9);
                EmitStoreRegD(e, kRegD0, dst);
            };

            switch (ins.op) {
                case EVioRegOp::Nop:
                    break;
                case EVioRegOp::LoadInt:
                    emitLoadDoubleImm(static_cast<double>(ins.imm_i64), ins.dst);
                    break;
                case EVioRegOp::LoadDouble:
                    emitLoadDoubleImm(ins.imm_f64, ins.dst);
                    break;
                case EVioRegOp::LoadBool:
                    emitLoadDoubleImm(ins.imm_i64 != 0 ? 1.0 : 0.0, ins.dst);
                    break;
                case EVioRegOp::Mov:
                    if (ins.dst != ins.src_a) {
                        EmitLoadRegD(e, kRegD0, ins.src_a);
                        EmitStoreRegD(e, kRegD0, ins.dst);
                    }
                    break;
                case EVioRegOp::Add:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    EmitLoadRegD(e, kRegD1, ins.src_b);
                    e.EmitFadd(kRegD0, kRegD0, kRegD1);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Sub:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    EmitLoadRegD(e, kRegD1, ins.src_b);
                    e.EmitFsub(kRegD0, kRegD0, kRegD1);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Mul:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    EmitLoadRegD(e, kRegD1, ins.src_b);
                    e.EmitFmul(kRegD0, kRegD0, kRegD1);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Div: {
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    EmitLoadRegD(e, kRegD1, ins.src_b);
                    e.EmitFcmpZero(kRegD1);
                    const size_t beq_idx = e.EmitBCond(EVioArm64Cond::EQ, 0);
                    pending.push_back(PendingBranch{beq_idx, PatchKind::Branch19, PatchTargetKind::TrapDivZero, 0u});
                    e.EmitFdiv(kRegD0, kRegD0, kRegD1);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                }
                case EVioRegOp::Less:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    EmitLoadRegD(e, kRegD1, ins.src_b);
                    e.EmitFcmp(kRegD0, kRegD1);
                    e.EmitCset(kRegX9, EVioArm64Cond::MI); // IEEE FP < (false on NaN)
                    e.EmitScvtf(kRegD0, kRegX9);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Greater:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    EmitLoadRegD(e, kRegD1, ins.src_b);
                    e.EmitFcmp(kRegD0, kRegD1);
                    e.EmitCset(kRegX9, EVioArm64Cond::GT); // IEEE FP > (false on NaN)
                    e.EmitScvtf(kRegD0, kRegX9);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Equal:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    EmitLoadRegD(e, kRegD1, ins.src_b);
                    e.EmitFcmp(kRegD0, kRegD1);
                    e.EmitCset(kRegX9, EVioArm64Cond::EQ); // IEEE FP == (false on NaN)
                    e.EmitScvtf(kRegD0, kRegX9);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Not:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    e.EmitFcmpZero(kRegD0);
                    e.EmitCset(kRegX9, EVioArm64Cond::EQ);
                    e.EmitScvtf(kRegD0, kRegX9);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Jump: {
                    if (ins.target <= i) {
                        e.EmitSubsImm(kRegX20, kRegX20, 1u);
                        const size_t ble_idx = e.EmitBCond(EVioArm64Cond::LE, 0);
                        pending.push_back(PendingBranch{ble_idx, PatchKind::Branch19, PatchTargetKind::TrapTimeout, 0u});
                    }
                    const size_t b_idx = e.EmitB(0);
                    pending.push_back(PendingBranch{b_idx, PatchKind::Branch26, PatchTargetKind::IrInstr, ins.target});
                    break;
                }
                case EVioRegOp::JumpIfNot: {
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    e.EmitFcmpZero(kRegD0);
                    if (ins.target <= i) {
                        const size_t skip_idx = e.EmitBCond(EVioArm64Cond::NE, 0);
                        e.EmitSubsImm(kRegX20, kRegX20, 1u);
                        const size_t ble_idx = e.EmitBCond(EVioArm64Cond::LE, 0);
                        pending.push_back(PendingBranch{ble_idx, PatchKind::Branch19, PatchTargetKind::TrapTimeout, 0u});
                        const size_t b_idx = e.EmitB(0);
                        pending.push_back(PendingBranch{b_idx, PatchKind::Branch26, PatchTargetKind::IrInstr, ins.target});
                        e.PatchBranch19(skip_idx, e.WordCount());
                    } else {
                        const size_t beq_idx = e.EmitBCond(EVioArm64Cond::EQ, 0);
                        pending.push_back(PendingBranch{beq_idx, PatchKind::Branch19, PatchTargetKind::IrInstr, ins.target});
                    }
                    break;
                }
                case EVioRegOp::Return: {
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    const size_t b_idx = e.EmitB(0);
                    pending.push_back(PendingBranch{b_idx, PatchKind::Branch26, PatchTargetKind::Epilogue, 0u});
                    break;
                }
                case EVioRegOp::ReturnVoid: {
                    e.EmitFmovFromX(kRegD0, kRegXZR);
                    const size_t b_idx = e.EmitB(0);
                    pending.push_back(PendingBranch{b_idx, PatchKind::Branch26, PatchTargetKind::Epilogue, 0u});
                    break;
                }
                case EVioRegOp::Sqrt:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    e.EmitFsqrtD(kRegD0, kRegD0);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Sin:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    e.EmitMovImm64(kRegX16, reinterpret_cast<uint64_t>(&TrampolineSin));
                    e.EmitBlr(kRegX16);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Cos:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    e.EmitMovImm64(kRegX16, reinterpret_cast<uint64_t>(&TrampolineCos));
                    e.EmitBlr(kRegX16);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Abs:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    e.EmitFabsD(kRegD0, kRegD0);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Min:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    EmitLoadRegD(e, kRegD1, ins.src_b);
                    e.EmitFminnmD(kRegD0, kRegD0, kRegD1);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                case EVioRegOp::Max:
                    EmitLoadRegD(e, kRegD0, ins.src_a);
                    EmitLoadRegD(e, kRegD1, ins.src_b);
                    e.EmitFmaxnmD(kRegD0, kRegD0, kRegD1);
                    EmitStoreRegD(e, kRegD0, ins.dst);
                    break;
                default:
                    if (out_err) *out_err = "Unsupported opcode in double ARM64 JIT";
                    return nullptr;
            }
        }
    }

    // Implicit fallthrough (also serves as target for jumps to prog.instrs.size()).
    ir_word_offset[n_instrs] = e.WordCount();
    if (!double_mode) {
        e.EmitMovReg(kRegX0, kRegXZR);
    } else {
        e.EmitFmovFromX(kRegD0, kRegXZR);
    }
    const size_t fallthrough_b = e.EmitB(0);
    pending.push_back(PendingBranch{fallthrough_b, PatchKind::Branch26, PatchTargetKind::Epilogue, 0u});

    // Trap: backward-branch watchdog timeout (*out_status = 1)
    const size_t trap_timeout_word = e.WordCount();
    e.EmitMovz(kRegX9, static_cast<uint16_t>(kStatusTimeout), 0u);
    e.EmitStrX(kRegX9, kRegX21, 0u);
    if (!double_mode) {
        e.EmitMovReg(kRegX0, kRegXZR);
    } else {
        e.EmitFmovFromX(kRegD0, kRegXZR);
    }
    const size_t timeout_b = e.EmitB(0);
    pending.push_back(PendingBranch{timeout_b, PatchKind::Branch26, PatchTargetKind::Epilogue, 0u});

    // Trap: division by zero (*out_status = 2)
    const size_t trap_divzero_word = e.WordCount();
    e.EmitMovz(kRegX9, static_cast<uint16_t>(kStatusDivByZero), 0u);
    e.EmitStrX(kRegX9, kRegX21, 0u);
    if (!double_mode) {
        e.EmitMovReg(kRegX0, kRegXZR);
    } else {
        e.EmitFmovFromX(kRegD0, kRegXZR);
    }

    // Epilogue: restore callee-saved regs and return.
    const size_t epilogue_word = e.WordCount();
    e.EmitLdpOff(kRegX21, kRegX22, kRegSP, 32);
    e.EmitLdpOff(kRegX19, kRegX20, kRegSP, 16);
    e.EmitLdpPost(kRegFP, kRegLR, kRegSP, 48);
    e.EmitRet(kRegLR);

    // Patch all branches with exact PC-relative word offsets.
    for (const auto& pb : pending) {
        size_t target_word = epilogue_word;
        switch (pb.target_kind) {
            case PatchTargetKind::IrInstr:
                if (pb.target_ir > n_instrs) {
                    if (out_err) *out_err = "Branch target out of range";
                    return nullptr;
                }
                target_word = ir_word_offset[pb.target_ir];
                break;
            case PatchTargetKind::Epilogue:
                target_word = epilogue_word;
                break;
            case PatchTargetKind::TrapTimeout:
                target_word = trap_timeout_word;
                break;
            case PatchTargetKind::TrapDivZero:
                target_word = trap_divzero_word;
                break;
        }
        const bool ok = (pb.kind == PatchKind::Branch26)
                            ? e.PatchBranch26(pb.word_idx, target_word)
                            : e.PatchBranch19(pb.word_idx, target_word);
        if (!ok) {
            if (out_err) *out_err = "PC-relative branch offset overflow";
            return nullptr;
        }
    }

    const size_t code_bytes = e.WordCount() * sizeof(uint32_t);
#if OOOVIO_ARM64_JIT_HOST
    const long raw_page_sz = sysconf(_SC_PAGESIZE);
    const size_t page_sz = (raw_page_sz > 0) ? static_cast<size_t>(raw_page_sz) : 16384u;
    const size_t mapped_bytes = ((code_bytes + page_sz - 1u) / page_sz) * page_sz;

    void* mem = mmap(nullptr,
                     mapped_bytes,
                     PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT,
                     -1,
                     0);
    if (mem == MAP_FAILED) {
        if (out_err) *out_err = "mmap(MAP_JIT) failed for ARM64 JIT block";
        return nullptr;
    }

    const bool wx_supported = (pthread_jit_write_protect_supported_np() != 0);
    if (wx_supported) pthread_jit_write_protect_np(0);
    std::memcpy(mem, e.Words().data(), code_bytes);
    if (wx_supported) pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, code_bytes);

    auto block = std::make_shared<FVioArm64JitBlock>();
    block->block_id = Uuid7::New();
    block->code_ptr = mem;
    block->code_bytes = code_bytes;
    block->mapped_bytes = mapped_bytes;
    block->instr_count = e.WordCount();
    block->num_regs = max_reg_plus1;
    block->is_double_mode = double_mode;
    block->words = e.Words();
    AnalyzeProgramTypes(prog, max_reg_plus1, double_mode, block->return_kind, block->has_int_div_in_double_mode);
    return block;
#else
    (void)code_bytes;
    if (out_err) *out_err = "Native ARM64 JIT is not supported on this host";
    return nullptr;
#endif
}

bool FVioArm64JitCompiler::ExecuteInt64(const FVioArm64JitBlock& block,
                                        int64_t* regs,
                                        size_t reg_count,
                                        int64_t max_steps,
                                        int64_t& out_result,
                                        int64_t& out_status) {
    out_result = 0;
    out_status = -1;
#if OOOVIO_ARM64_JIT_HOST
    if (block.code_ptr == nullptr || block.is_double_mode || block.is_neon_batch || block.is_pcg_kernel) {
        return false;
    }
    if (block.num_regs > 0u && (regs == nullptr || reg_count < block.num_regs)) {
        return false;
    }
    out_status = kStatusOk;
    auto fn = reinterpret_cast<Int64Fn>(block.code_ptr);
    out_result = fn(regs, max_steps, &out_status);
    return out_status == kStatusOk;
#else
    (void)block;
    (void)regs;
    (void)reg_count;
    (void)max_steps;
    return false;
#endif
}

bool FVioArm64JitCompiler::ExecuteDouble(const FVioArm64JitBlock& block,
                                         double* regs,
                                         size_t reg_count,
                                         int64_t max_steps,
                                         double& out_result,
                                         int64_t& out_status) {
    out_result = 0.0;
    out_status = -1;
#if OOOVIO_ARM64_JIT_HOST
    if (block.code_ptr == nullptr || !block.is_double_mode || block.is_neon_batch || block.is_pcg_kernel) {
        return false;
    }
    if (block.num_regs > 0u && (regs == nullptr || reg_count < block.num_regs)) {
        return false;
    }
    out_status = kStatusOk;
    auto fn = reinterpret_cast<DoubleFn>(block.code_ptr);
    out_result = fn(regs, max_steps, &out_status);
    return out_status == kStatusOk;
#else
    (void)block;
    (void)regs;
    (void)reg_count;
    (void)max_steps;
    return false;
#endif
}

std::shared_ptr<FVioArm64JitBlock> FVioArm64JitCompiler::CompileVectorBatchOp(EVioNeonVecOp op,
                                                                              std::string* out_err) {
    if (!IsSupportedOnHost()) {
        if (out_err) *out_err = "Native ARM64 NEON JIT is only supported on Apple Silicon (macOS arm64)";
        return nullptr;
    }

    // AAPCS64 leaf function signature:
    //   void fn(const FVioSimdVec4* a [x0],
    //           const FVioSimdVec4* b [x1],
    //           FVioSimdVec4* out     [x2],
    //           float* out_scalars    [x3],
    //           size_t count          [x4],
    //           float param           [s0])
    // Uses only caller-saved GP regs (x0..x10) and SIMD regs (v0..v7).
    FVioArm64Emitter e;

    const size_t cbz_done = e.EmitCbz(kRegX4, 0);

    // Pre-loop invariant setup per vector op
    switch (op) {
        case EVioNeonVecOp::Scale:
        case EVioNeonVecOp::Mad:
        case EVioNeonVecOp::Lerp:
            // Broadcast param (s0) to all 4 float32 lanes of v7
            e.EmitDupV4SScalar(7u, 0u, 0u);
            break;
        case EVioNeonVecOp::Cross:
            // v6 = yzx0 TBL shuffle mask: [4,5,6,7, 8,9,10,11, 0,1,2,3, 255,255,255,255]
            e.EmitMovImm64(kRegX9,  0x0B0A090807060504ULL);
            e.EmitMovImm64(kRegX10, 0xFFFFFFFF03020100ULL);
            e.EmitInsV2DFromX(6u, 0u, kRegX9);
            e.EmitInsV2DFromX(6u, 1u, kRegX10);
            // v7 = zxy0 TBL shuffle mask: [8,9,10,11, 0,1,2,3, 4,5,6,7, 255,255,255,255]
            e.EmitMovImm64(kRegX9,  0x030201000B0A0908ULL);
            e.EmitMovImm64(kRegX10, 0xFFFFFFFF07060504ULL);
            e.EmitInsV2DFromX(7u, 0u, kRegX9);
            e.EmitInsV2DFromX(7u, 1u, kRegX10);
            break;
        case EVioNeonVecOp::Normalize: {
            // v4 = (0,0,0,0), s5 = 1e-12f zero-guard threshold, s6 = 1.0f
            e.EmitEorV16B(4u, 4u, 4u);
            const float eps = 1e-12f;
            uint32_t eps_bits = 0u;
            std::memcpy(&eps_bits, &eps, sizeof(eps_bits));
            e.EmitMovImm64(kRegX9, static_cast<uint64_t>(eps_bits));
            e.EmitFmovSFromW(5u, kRegX9);
            e.EmitFmovImmOneS(6u);
            break;
        }
        case EVioNeonVecOp::Add:
        case EVioNeonVecOp::Sub:
        case EVioNeonVecOp::Dot:
        case EVioNeonVecOp::Length:
            break;
    }

    const size_t loop_word = e.WordCount();

    switch (op) {
        case EVioNeonVecOp::Add:
            e.EmitLdrQPost(1u, kRegX0, 16);
            e.EmitLdrQPost(2u, kRegX1, 16);
            e.EmitFaddV4S(1u, 1u, 2u);
            e.EmitStrQPost(1u, kRegX2, 16);
            break;

        case EVioNeonVecOp::Sub:
            e.EmitLdrQPost(1u, kRegX0, 16);
            e.EmitLdrQPost(2u, kRegX1, 16);
            e.EmitFsubV4S(1u, 1u, 2u);
            e.EmitStrQPost(1u, kRegX2, 16);
            break;

        case EVioNeonVecOp::Scale:
            e.EmitLdrQPost(1u, kRegX0, 16);
            e.EmitFmulV4S(1u, 1u, 7u);
            e.EmitStrQPost(1u, kRegX2, 16);
            break;

        case EVioNeonVecOp::Mad:
            // out = a * param + b (FMLA accumulates into v2 = b)
            e.EmitLdrQPost(1u, kRegX0, 16);
            e.EmitLdrQPost(2u, kRegX1, 16);
            e.EmitFmlaV4S(2u, 1u, 7u);
            e.EmitStrQPost(2u, kRegX2, 16);
            break;

        case EVioNeonVecOp::Dot:
            // 3D dot product: ax*bx + ay*by + az*bz
            e.EmitLdrQPost(1u, kRegX0, 16);
            e.EmitLdrQPost(2u, kRegX1, 16);
            e.EmitFmulV4S(1u, 1u, 2u);
            e.EmitInsV4SFromW(1u, 3u, kRegXZR);
            e.EmitFaddpV4S(1u, 1u, 1u);
            e.EmitFaddpV4S(1u, 1u, 1u);
            e.EmitStrSPost(1u, kRegX3, 4);
            break;

        case EVioNeonVecOp::Cross:
            // 3D cross product: (ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx, 0.0f)
            e.EmitLdrQPost(1u, kRegX0, 16);
            e.EmitLdrQPost(2u, kRegX1, 16);
            e.EmitTblV16B(3u, 1u, 6u); // a.yzx0
            e.EmitTblV16B(4u, 2u, 7u); // b.zxy0
            e.EmitFmulV4S(5u, 3u, 4u); // a.yzx * b.zxy
            e.EmitTblV16B(3u, 1u, 7u); // a.zxy0
            e.EmitTblV16B(4u, 2u, 6u); // b.yzx0
            e.EmitFmulV4S(3u, 3u, 4u); // a.zxy * b.yzx
            e.EmitFsubV4S(5u, 5u, 3u); // term1 - term2
            e.EmitStrQPost(5u, kRegX2, 16);
            break;

        case EVioNeonVecOp::Length:
            // 3D Euclidean length using hardware FSQRT S
            e.EmitLdrQPost(1u, kRegX0, 16);
            e.EmitFmulV4S(1u, 1u, 1u);
            e.EmitInsV4SFromW(1u, 3u, kRegXZR);
            e.EmitFaddpV4S(1u, 1u, 1u);
            e.EmitFaddpV4S(1u, 1u, 1u);
            e.EmitFsqrtS(1u, 1u);
            e.EmitStrSPost(1u, kRegX3, 4);
            break;

        case EVioNeonVecOp::Normalize: {
            // 3D unit vector with hardware FSQRT S + FDIV S and safe zero guard
            e.EmitLdrQPost(1u, kRegX0, 16);
            e.EmitFmulV4S(2u, 1u, 1u);
            e.EmitInsV4SFromW(2u, 3u, kRegXZR);
            e.EmitFaddpV4S(2u, 2u, 2u);
            e.EmitFaddpV4S(2u, 2u, 2u);
            e.EmitFsqrtS(2u, 2u);
            e.EmitFcmpS(2u, 5u);
            const size_t bgt_norm = e.EmitBCond(EVioArm64Cond::GT, 0);
            // Zero-length or degenerate vector -> store (0,0,0,0)
            e.EmitStrQPost(4u, kRegX2, 16);
            const size_t b_after = e.EmitB(0);
            // Normal path
            e.PatchBranch19(bgt_norm, e.WordCount());
            e.EmitFdivS(2u, 6u, 2u);            // inv_len = 1.0f / len
            e.EmitDupV4SScalar(2u, 2u, 0u);     // broadcast inv_len
            e.EmitFmulV4S(1u, 1u, 2u);          // a * inv_len
            e.EmitInsV4SFromW(1u, 3u, kRegXZR); // w = 0.0f
            e.EmitStrQPost(1u, kRegX2, 16);
            e.PatchBranch26(b_after, e.WordCount());
            break;
        }

        case EVioNeonVecOp::Lerp:
            // out = a + (b - a) * param via NEON FSUB + FMLA
            e.EmitLdrQPost(1u, kRegX0, 16);
            e.EmitLdrQPost(2u, kRegX1, 16);
            e.EmitFsubV4S(2u, 2u, 1u);
            e.EmitFmlaV4S(1u, 2u, 7u);
            e.EmitStrQPost(1u, kRegX2, 16);
            break;
    }

    e.EmitSubsImm(kRegX4, kRegX4, 1u);
    const size_t bne_loop = e.EmitBCond(EVioArm64Cond::NE, 0);
    if (!e.PatchBranch19(bne_loop, loop_word)) {
        if (out_err) *out_err = "Failed to patch NEON loop branch";
        return nullptr;
    }

    const size_t done_word = e.WordCount();
    if (!e.PatchBranch19(cbz_done, done_word)) {
        if (out_err) *out_err = "Failed to patch NEON entry cbz branch";
        return nullptr;
    }
    e.EmitRet(kRegLR);

    const size_t code_bytes = e.WordCount() * sizeof(uint32_t);
#if OOOVIO_ARM64_JIT_HOST
    const long raw_page_sz = sysconf(_SC_PAGESIZE);
    const size_t page_sz = (raw_page_sz > 0) ? static_cast<size_t>(raw_page_sz) : 16384u;
    const size_t mapped_bytes = ((code_bytes + page_sz - 1u) / page_sz) * page_sz;

    void* mem = mmap(nullptr,
                     mapped_bytes,
                     PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT,
                     -1,
                     0);
    if (mem == MAP_FAILED) {
        if (out_err) *out_err = "mmap(MAP_JIT) failed for ARM64 NEON batch kernel";
        return nullptr;
    }

    const bool wx_supported = (pthread_jit_write_protect_supported_np() != 0);
    if (wx_supported) pthread_jit_write_protect_np(0);
    std::memcpy(mem, e.Words().data(), code_bytes);
    if (wx_supported) pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, code_bytes);

    auto block = std::make_shared<FVioArm64JitBlock>();
    block->block_id = Uuid7::New();
    block->code_ptr = mem;
    block->code_bytes = code_bytes;
    block->mapped_bytes = mapped_bytes;
    block->instr_count = e.WordCount();
    block->num_regs = 0u;
    block->is_double_mode = false;
    block->return_kind = EVioArm64ReturnKind::Void;
    block->has_int_div_in_double_mode = false;
    block->is_neon_batch = true;
    block->neon_op = op;
    block->words = e.Words();
    return block;
#else
    (void)code_bytes;
    if (out_err) *out_err = "Native ARM64 NEON JIT is not supported on this host";
    return nullptr;
#endif
}

bool FVioArm64JitCompiler::ExecuteVectorBatch(const FVioArm64JitBlock& blk,
                                              EVioNeonVecOp op,
                                              const FVioSimdVec4* a,
                                              const FVioSimdVec4* b,
                                              FVioSimdVec4* out,
                                              float* out_scalars,
                                              size_t count,
                                              float scalar_param) {
#if OOOVIO_ARM64_JIT_HOST
    if (blk.code_ptr == nullptr || !blk.is_neon_batch || blk.is_pcg_kernel || blk.neon_op != op) {
        return false;
    }
    if (count == 0u) {
        return true;
    }
    if (a == nullptr) {
        return false;
    }
    switch (op) {
        case EVioNeonVecOp::Add:
        case EVioNeonVecOp::Sub:
        case EVioNeonVecOp::Mad:
        case EVioNeonVecOp::Cross:
        case EVioNeonVecOp::Lerp:
            if (b == nullptr || out == nullptr) return false;
            break;
        case EVioNeonVecOp::Scale:
        case EVioNeonVecOp::Normalize:
            if (out == nullptr) return false;
            break;
        case EVioNeonVecOp::Dot:
            if (b == nullptr || out_scalars == nullptr) return false;
            break;
        case EVioNeonVecOp::Length:
            if (out_scalars == nullptr) return false;
            break;
    }
    auto fn = reinterpret_cast<NeonBatchFn>(blk.code_ptr);
    fn(a, b, out, out_scalars, count, scalar_param);
    return true;
#else
    (void)blk;
    (void)op;
    (void)a;
    (void)b;
    (void)out;
    (void)out_scalars;
    (void)count;
    (void)scalar_param;
    return false;
#endif
}

// ============================================================================
// Wave 8 Track 6: Native ARM64 NEON PCG Batch Kernels
// ============================================================================
std::shared_ptr<FVioArm64JitBlock> FVioArm64JitCompiler::CompilePcgKernel(EVioPcgJitKernelOp op,
                                                                          std::string* out_err) {
    if (!IsSupportedOnHost()) {
        if (out_err) *out_err = "Native ARM64 NEON PCG JIT is only supported on Apple Silicon (macOS arm64)";
        return nullptr;
    }

    FVioArm64Emitter e;

    if (op == EVioPcgJitKernelOp::PcgHashNoiseBatch) {
        // AAPCS64 leaf function signature:
        //   void fn(const FVioSimdVec4* positions [x0],
        //           float* io_densities           [x1],
        //           size_t count                  [x2],
        //           const FVioPcgJitParams* params[x3])
        // Uses only caller-saved GP regs (x0..x3, x9..x12) and NEON regs (v0..v7, v16..v31).
        const size_t cbz_done = e.EmitCbz(kRegX2, 0);

        // Load scalar parameters from FVioPcgJitParams [x3]
        e.EmitLdrS(20u, kRegX3, 0u);             // s20 = scale
        e.EmitDupV4SScalar(20u, 20u, 0u);        // v20 = {scale, scale, scale, scale}
        e.EmitLdrS(6u, kRegX3, 4u);              // s6  = persistence
        e.EmitLdrW(kRegX12, kRegX3, 48u);        // w12 = seed
        e.EmitDupV4SFromW(21u, kRegX12);         // v21 = {seed, seed, seed, seed}
        e.EmitLdrW(kRegX9, kRegX3, 52u);         // w9  = octaves
        e.EmitMovz(kRegX12, 1u, 0u);
        e.EmitCmpImm(kRegX9, 1u);
        e.EmitCsel(kRegX9, kRegX9, kRegX12, EVioArm64Cond::GE); // x9 = max(octaves, 1)
        e.EmitLdrW(kRegX11, kRegX3, 56u);        // w11 = multiply_existing

        // Loop-invariant NEON constants
        e.EmitFmovImmOneS(7u);                   // s7 = 1.0f

        // v22 = {0, 1, 0, 1} (dx corner offsets)
        e.EmitMovImm64(kRegX12, 0x0000000100000000ULL);
        e.EmitInsV2DFromX(22u, 0u, kRegX12);
        e.EmitInsV2DFromX(22u, 1u, kRegX12);

        // v23 = {0, 0, 1, 1} (dy corner offsets)
        e.EmitInsV2DFromX(23u, 0u, kRegXZR);
        e.EmitMovImm64(kRegX12, 0x0000000100000001ULL);
        e.EmitInsV2DFromX(23u, 1u, kRegX12);

        // v24 = {3.0f}, v25 = {2.0f} for Hermite smoothstep f*f*(3 - 2*f)
        e.EmitMovImm64(kRegX12, 0x40400000ULL);
        e.EmitDupV4SFromW(24u, kRegX12);
        e.EmitMovImm64(kRegX12, 0x40000000ULL);
        e.EmitDupV4SFromW(25u, kRegX12);

        // 3D lattice primes & 32-bit avalanche mix constants
        e.EmitMovImm64(kRegX12, 0x27D4EB2DULL);
        e.EmitDupV4SFromW(26u, kRegX12);         // v26 = px
        e.EmitMovImm64(kRegX12, 0x165667B1ULL);
        e.EmitDupV4SFromW(27u, kRegX12);         // v27 = py
        e.EmitMovImm64(kRegX12, 0x9E3779B1ULL);
        e.EmitDupV4SFromW(28u, kRegX12);         // v28 = pz & octave seed step
        e.EmitMovImm64(kRegX12, 0x85EBCA6BULL);
        e.EmitDupV4SFromW(29u, kRegX12);         // v29 = mix multiplier 1
        e.EmitMovImm64(kRegX12, 0xC2B2AE35ULL);
        e.EmitDupV4SFromW(30u, kRegX12);         // v30 = mix multiplier 2

        const float inv24 = 1.0f / 16777215.0f;
        uint32_t inv24_bits = 0u;
        std::memcpy(&inv24_bits, &inv24, sizeof(inv24_bits));
        e.EmitMovImm64(kRegX12, static_cast<uint64_t>(inv24_bits));
        e.EmitDupV4SFromW(31u, kRegX12);         // v31 = 1.0f / (2^24 - 1)

        // Outer point loop
        const size_t point_loop_word = e.WordCount();
        e.EmitLdrQPost(0u, kRegX0, 16);          // q0 = positions[i]
        e.EmitOrrV16B(1u, 20u, 20u);             // v1 = base scale freq
        e.EmitOrrV16B(2u, 21u, 21u);             // v2 = base oct_seed
        e.EmitFmovSFromW(3u, kRegXZR);           // s3 = sum = 0.0f
        e.EmitFmovSFromW(4u, kRegXZR);           // s4 = norm = 0.0f
        e.EmitFmovS(5u, 7u);                     // s5 = amp = 1.0f
        e.EmitMovReg(kRegX10, kRegX9);           // x10 = octaves

        // Inner octave fBm loop (4-wide NEON 3D smooth lattice value noise)
        const size_t oct_loop_word = e.WordCount();
        e.EmitFmulV4S(16u, 0u, 1u);              // v16 = p = pos * freq
        e.EmitFrintmV4S(17u, 16u);               // v17 = floor(p)
        e.EmitFsubV4S(17u, 16u, 17u);            // v17 = f = p - floor(p) in [0, 1)
        e.EmitFcvtmsV4S(16u, 16u);               // v16 = int32 lattice coords {ix, iy, iz, iw}

        // Smoothstep u = f * f * (3.0 - 2.0 * f)
        e.EmitOrrV16B(18u, 24u, 24u);            // v18 = 3.0
        e.EmitFmlsV4S(18u, 25u, 17u);            // v18 = 3.0 - 2.0 * f
        e.EmitFmulV4S(17u, 17u, 17u);            // v17 = f * f
        e.EmitFmulV4S(17u, 17u, 18u);            // v17 = u = {ux, uy, uz, _}

        // Build 4 corner seeds for z=0 plane (v18) and z=1 plane (v19)
        e.EmitDupV4SScalar(18u, 16u, 0u);        // {ix, ix, ix, ix}
        e.EmitAddV4S(18u, 18u, 22u);             // {ix, ix+1, ix, ix+1}
        e.EmitMulV4S(18u, 18u, 26u);             // * px
        e.EmitDupV4SScalar(19u, 16u, 1u);        // {iy, iy, iy, iy}
        e.EmitAddV4S(19u, 19u, 23u);             // {iy, iy, iy+1, iy+1}
        e.EmitMlaV4S(18u, 19u, 27u);             // += (iy+dy) * py
        e.EmitDupV4SScalar(19u, 16u, 2u);        // {iz, iz, iz, iz}
        e.EmitMlaV4S(18u, 19u, 28u);             // v18 = z0 plane pre-xor hash
        e.EmitAddV4S(19u, 18u, 28u);             // v19 = z1 plane pre-xor hash
        e.EmitEorV16B(18u, 18u, 2u);             // ^= oct_seed
        e.EmitEorV16B(19u, 19u, 2u);             // ^= oct_seed

        // Avalanche hash v18 (z0 plane: c000, c100, c010, c110) -> [0, 1] floats
        e.EmitUshrV4S(16u, 18u, 16u);
        e.EmitEorV16B(18u, 18u, 16u);
        e.EmitMulV4S(18u, 18u, 29u);
        e.EmitUshrV4S(16u, 18u, 13u);
        e.EmitEorV16B(18u, 18u, 16u);
        e.EmitMulV4S(18u, 18u, 30u);
        e.EmitUshrV4S(16u, 18u, 16u);
        e.EmitEorV16B(18u, 18u, 16u);
        e.EmitUshrV4S(18u, 18u, 8u);
        e.EmitUcvtfV4S(18u, 18u);
        e.EmitFmulV4S(18u, 18u, 31u);

        // Avalanche hash v19 (z1 plane: c001, c101, c011, c111) -> [0, 1] floats
        e.EmitUshrV4S(16u, 19u, 16u);
        e.EmitEorV16B(19u, 19u, 16u);
        e.EmitMulV4S(19u, 19u, 29u);
        e.EmitUshrV4S(16u, 19u, 13u);
        e.EmitEorV16B(19u, 19u, 16u);
        e.EmitMulV4S(19u, 19u, 30u);
        e.EmitUshrV4S(16u, 19u, 16u);
        e.EmitEorV16B(19u, 19u, 16u);
        e.EmitUshrV4S(19u, 19u, 8u);
        e.EmitUcvtfV4S(19u, 19u);
        e.EmitFmulV4S(19u, 19u, 31u);

        // Trilinear interpolation along Z
        e.EmitDupV4SScalar(16u, 17u, 2u);        // uz
        e.EmitFsubV4S(19u, 19u, 18u);
        e.EmitFmlaV4S(18u, 19u, 16u);            // v18 = {c00, c10, c01, c11}

        // Trilinear interpolation along X
        e.EmitUzp1V4S(16u, 18u, 18u);            // {c00, c01, c00, c01}
        e.EmitUzp2V4S(19u, 18u, 18u);            // {c10, c11, c10, c11}
        e.EmitDupV4SScalar(18u, 17u, 0u);        // ux
        e.EmitFsubV4S(19u, 19u, 16u);
        e.EmitFmlaV4S(16u, 19u, 18u);            // v16 = {cy0, cy1, cy0, cy1}

        // Trilinear interpolation along Y -> s16 in [0, 1]
        e.EmitDupV4SScalar(18u, 16u, 1u);        // s18 = cy1
        e.EmitDupV4SScalar(19u, 17u, 1u);        // s19 = uy
        e.EmitFsubS(18u, 18u, 16u);              // cy1 - cy0
        e.EmitFmaddS(16u, 18u, 19u, 16u);        // s16 = cy0 + (cy1 - cy0) * uy

        // Accumulate octave into fBm
        e.EmitFmaddS(3u, 16u, 5u, 3u);           // sum += noise_oct * amp
        e.EmitFaddS(4u, 4u, 5u);                 // norm += amp
        e.EmitFmulS(5u, 5u, 6u);                 // amp *= persistence
        e.EmitFaddV4S(1u, 1u, 1u);               // freq *= 2.0
        e.EmitAddV4S(2u, 2u, 28u);               // oct_seed += pz
        e.EmitSubsImm(kRegX10, kRegX10, 1u);
        const size_t bne_oct = e.EmitBCond(EVioArm64Cond::NE, 0);
        if (!e.PatchBranch19(bne_oct, oct_loop_word)) {
            if (out_err) *out_err = "Failed to patch PCG octave loop branch";
            return nullptr;
        }

        // Normalize, optionally multiply existing density, clamp to [0, 1], store
        e.EmitFdivS(3u, 3u, 4u);                 // n01 = sum / norm
        const size_t cbz_skip_mul = e.EmitCbz(kRegX11, 0);
        e.EmitLdrS(16u, kRegX1, 0u);
        e.EmitFmulS(3u, 3u, 16u);
        if (!e.PatchBranch19(cbz_skip_mul, e.WordCount())) {
            if (out_err) *out_err = "Failed to patch PCG multiply_existing branch";
            return nullptr;
        }
        e.EmitFmovSFromW(16u, kRegXZR);          // 0.0f
        e.EmitFmaxnmS(3u, 3u, 16u);              // clamp >= 0.0f
        e.EmitFminnmS(3u, 3u, 7u);               // clamp <= 1.0f
        e.EmitStrSPost(3u, kRegX1, 4);

        e.EmitSubsImm(kRegX2, kRegX2, 1u);
        const size_t bne_pt = e.EmitBCond(EVioArm64Cond::NE, 0);
        if (!e.PatchBranch19(bne_pt, point_loop_word)) {
            if (out_err) *out_err = "Failed to patch PCG point loop branch";
            return nullptr;
        }
        if (!e.PatchBranch19(cbz_done, e.WordCount())) {
            if (out_err) *out_err = "Failed to patch PCG entry cbz branch";
            return nullptr;
        }
        e.EmitRet(kRegLR);
    } else if (op == EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch) {
        // AAPCS64 leaf function signature:
        //   size_t fn(const FVioSimdVec4* in_pos   [x0],
        //             const float* in_dens         [x1],
        //             FVioSimdVec4* out_pos        [x2],
        //             uint8_t* out_keep            [x3],
        //             size_t count                 [x4],
        //             const FVioPcgJitParams* params[x5])
        // Returns total kept count in x0.
        // Uses only caller-saved GP regs (x0..x6, x9..x11) and NEON regs (v0..v6).
        e.EmitMovReg(kRegX6, kRegXZR);           // kept_count = 0
        const size_t cbz_done = e.EmitCbz(kRegX4, 0);

        // Load filter bounds [lo, hi], transform vectors, and invert flag from [x5]
        e.EmitLdrS(2u, kRegX5, 8u);              // min_density
        e.EmitLdrS(3u, kRegX5, 12u);             // max_density
        e.EmitFminnmS(6u, 2u, 3u);               // lo = min(min_density, max_density)
        e.EmitFmaxnmS(3u, 2u, 3u);               // hi = max(min_density, max_density)
        e.EmitFmovS(2u, 6u);                     // s2 = lo, s3 = hi
        e.EmitLdrQ(4u, kRegX5, 16u);             // q4 = offset_xyz
        e.EmitLdrQ(5u, kRegX5, 32u);             // q5 = scale_xyz
        e.EmitLdrW(kRegX9, kRegX5, 60u);         // w9 = invert_filter
        e.EmitCmpImm(kRegX9, 0u);
        e.EmitCset(kRegX9, EVioArm64Cond::NE);   // x9 = (invert_filter != 0) ? 1 : 0

        const size_t loop_word = e.WordCount();
        e.EmitLdrQPost(0u, kRegX0, 16);          // q0 = in_pos[i]
        e.EmitLdrSPost(6u, kRegX1, 4);           // s6 = in_dens[i]

        // Branchless range test: in_range = (d >= lo) && (d <= hi)
        e.EmitFcmpS(6u, 2u);
        e.EmitCset(kRegX10, EVioArm64Cond::GE);
        e.EmitFcmpS(6u, 3u);
        e.EmitCset(kRegX11, EVioArm64Cond::LS);
        e.EmitAnd(kRegX10, kRegX10, kRegX11);
        e.EmitEor(kRegX10, kRegX10, kRegX9);     // respect invert_filter
        e.EmitStrBPost(kRegX10, kRegX3, 1);      // out_keep[i] = 0 or 1
        e.EmitAdd(kRegX6, kRegX6, kRegX10);      // kept_count += keep

        // NEON 4-wide affine transform: out_pos[i] = in_pos[i] * scale_xyz + offset_xyz
        e.EmitOrrV16B(1u, 4u, 4u);               // v1 = offset_xyz
        e.EmitFmlaV4S(1u, 0u, 5u);               // v1 += in_pos * scale_xyz
        e.EmitStrQPost(1u, kRegX2, 16);

        e.EmitSubsImm(kRegX4, kRegX4, 1u);
        const size_t bne_loop = e.EmitBCond(EVioArm64Cond::NE, 0);
        if (!e.PatchBranch19(bne_loop, loop_word)) {
            if (out_err) *out_err = "Failed to patch PCG filter/transform loop branch";
            return nullptr;
        }
        if (!e.PatchBranch19(cbz_done, e.WordCount())) {
            if (out_err) *out_err = "Failed to patch PCG filter/transform entry cbz branch";
            return nullptr;
        }
        e.EmitMovReg(kRegX0, kRegX6);            // return kept_count
        e.EmitRet(kRegLR);
    } else {
        if (out_err) *out_err = "Unknown EVioPcgJitKernelOp";
        return nullptr;
    }

    const size_t code_bytes = e.WordCount() * sizeof(uint32_t);
#if OOOVIO_ARM64_JIT_HOST
    const long raw_page_sz = sysconf(_SC_PAGESIZE);
    const size_t page_sz = (raw_page_sz > 0) ? static_cast<size_t>(raw_page_sz) : 16384u;
    const size_t mapped_bytes = ((code_bytes + page_sz - 1u) / page_sz) * page_sz;

    void* mem = mmap(nullptr,
                     mapped_bytes,
                     PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT,
                     -1,
                     0);
    if (mem == MAP_FAILED) {
        if (out_err) *out_err = "mmap(MAP_JIT) failed for ARM64 NEON PCG kernel";
        return nullptr;
    }

    const bool wx_supported = (pthread_jit_write_protect_supported_np() != 0);
    if (wx_supported) pthread_jit_write_protect_np(0);
    std::memcpy(mem, e.Words().data(), code_bytes);
    if (wx_supported) pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, code_bytes);

    auto block = std::make_shared<FVioArm64JitBlock>();
    block->block_id = Uuid7::New();
    block->code_ptr = mem;
    block->code_bytes = code_bytes;
    block->mapped_bytes = mapped_bytes;
    block->instr_count = e.WordCount();
    block->num_regs = 0u;
    block->is_double_mode = false;
    block->return_kind = (op == EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch)
                             ? EVioArm64ReturnKind::Int64
                             : EVioArm64ReturnKind::Void;
    block->has_int_div_in_double_mode = false;
    block->is_neon_batch = false;
    block->is_pcg_kernel = true;
    block->pcg_op = op;
    block->words = e.Words();
    return block;
#else
    (void)code_bytes;
    if (out_err) *out_err = "Native ARM64 NEON PCG JIT is not supported on this host";
    return nullptr;
#endif
}

bool FVioArm64JitCompiler::ExecutePcgHashNoiseBatch(const FVioArm64JitBlock& blk,
                                                    const FVioSimdVec4* positions,
                                                    float* io_densities,
                                                    size_t count,
                                                    const FVioPcgJitParams* params) {
#if OOOVIO_ARM64_JIT_HOST
    if (blk.code_ptr == nullptr || !blk.is_pcg_kernel ||
        blk.pcg_op != EVioPcgJitKernelOp::PcgHashNoiseBatch) {
        return false;
    }
    if (count == 0u) {
        return true;
    }
    if (positions == nullptr || io_densities == nullptr || params == nullptr) {
        return false;
    }
    auto fn = reinterpret_cast<PcgHashNoiseBatchFn>(blk.code_ptr);
    fn(positions, io_densities, count, params);
    return true;
#else
    (void)blk;
    (void)positions;
    (void)io_densities;
    (void)count;
    (void)params;
    return false;
#endif
}

bool FVioArm64JitCompiler::ExecutePcgTransformFilterBatch(const FVioArm64JitBlock& blk,
                                                          const FVioSimdVec4* in_pos,
                                                          const float* in_dens,
                                                          FVioSimdVec4* out_pos,
                                                          uint8_t* out_keep,
                                                          size_t count,
                                                          const FVioPcgJitParams* params,
                                                          size_t* out_kept_count) {
    if (out_kept_count) *out_kept_count = 0u;
#if OOOVIO_ARM64_JIT_HOST
    if (blk.code_ptr == nullptr || !blk.is_pcg_kernel ||
        blk.pcg_op != EVioPcgJitKernelOp::PcgDensityFilterAndTransformBatch) {
        return false;
    }
    if (count == 0u) {
        return true;
    }
    if (in_pos == nullptr || in_dens == nullptr || out_pos == nullptr ||
        out_keep == nullptr || params == nullptr) {
        return false;
    }
    auto fn = reinterpret_cast<PcgDensityFilterAndTransformBatchFn>(blk.code_ptr);
    const size_t kept = fn(in_pos, in_dens, out_pos, out_keep, count, params);
    if (out_kept_count) *out_kept_count = kept;
    return true;
#else
    (void)blk;
    (void)in_pos;
    (void)in_dens;
    (void)out_pos;
    (void)out_keep;
    (void)count;
    (void)params;
    return false;
#endif
}

// ============================================================================
// FVioArm64JitHotCache
// ============================================================================
std::shared_ptr<FVioArm64JitBlock> FVioArm64JitHotCache::CompileOrGet(const Uuid7& script_id,
                                                                      uint64_t content_hash,
                                                                      const FVioRegProgram& prog,
                                                                      double* out_compile_ms,
                                                                      bool* out_was_hot_swapped,
                                                                      std::string* out_err) {
    if (out_compile_ms) *out_compile_ms = 0.0;
    if (out_was_hot_swapped) *out_was_hot_swapped = false;

    bool had_existing = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(script_id);
        if (it != entries_.end()) {
            if (it->second.content_hash == content_hash && it->second.block != nullptr) {
                ++cache_hit_count_;
                return it->second.block;
            }
            had_existing = true;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::shared_ptr<FVioArm64JitBlock> compiled = FVioArm64JitCompiler::Compile(prog, out_err);
    const double compile_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (out_compile_ms) *out_compile_ms = compile_ms;
    if (!compiled) {
        return nullptr;
    }

    bool swapped = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(script_id);
        if (it != entries_.end()) {
            if (it->second.content_hash != content_hash || it->second.block == nullptr) {
                swapped = true;
                ++hot_swap_count_;
            }
            it->second.content_hash = content_hash;
            it->second.block = compiled;
        } else {
            entries_.emplace(script_id, CacheEntry{content_hash, compiled});
            swapped = had_existing;
        }
        last_compile_time_ms_ = compile_ms;
    }

    if (out_was_hot_swapped) *out_was_hot_swapped = swapped;
    return compiled;
}

uint64_t FVioArm64JitHotCache::HotSwapCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return hot_swap_count_;
}

uint64_t FVioArm64JitHotCache::CacheHitCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cache_hit_count_;
}

double FVioArm64JitHotCache::LastCompileTimeMs() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_compile_time_ms_;
}

size_t FVioArm64JitHotCache::CachedScriptCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

bool FVioArm64JitHotCache::Invalidate(const Uuid7& script_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.erase(script_id) > 0u;
}

void FVioArm64JitHotCache::Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
}

} // namespace ooovio
