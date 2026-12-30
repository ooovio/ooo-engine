#include "ooovio/vio_script_jit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace ooovio {
namespace {

struct DecodedStackOp {
    uint32_t byte_offset = 0;
    EExprToken token = EExprToken::EX_EndOfScript;
    uint16_t slot = 0;
    int64_t i64 = 0;
    double f64 = 0.0;
    uint32_t jump_target = 0;
    std::string str_val;
    FVector vec_val = FVector::ZeroVector;
};

static bool DecodeBytecode(const uint8_t* code, size_t size,
                           std::vector<DecodedStackOp>& out_ops,
                           uint32_t& out_max_local_plus1,
                           std::unordered_set<uint32_t>& out_jump_targets) {
    out_ops.clear();
    out_jump_targets.clear();
    out_max_local_plus1 = 0;
    if (!code || size == 0) return false;

    size_t ip = 0;
    auto readU8 = [&](uint8_t& v) -> bool {
        if (ip + 1 > size) return false;
        v = code[ip++];
        return true;
    };
    auto readU16 = [&](uint16_t& v) -> bool {
        if (ip + 2 > size) return false;
        v = static_cast<uint16_t>(code[ip]) | (static_cast<uint16_t>(code[ip + 1]) << 8);
        ip += 2;
        return true;
    };
    auto readU32 = [&](uint32_t& v) -> bool {
        if (ip + 4 > size) return false;
        v = static_cast<uint32_t>(code[ip]) |
            (static_cast<uint32_t>(code[ip + 1]) << 8) |
            (static_cast<uint32_t>(code[ip + 2]) << 16) |
            (static_cast<uint32_t>(code[ip + 3]) << 24);
        ip += 4;
        return true;
    };
    auto readI64 = [&](int64_t& v) -> bool {
        if (ip + 8 > size) return false;
        uint64_t raw = 0;
        for (int i = 0; i < 8; ++i) raw |= static_cast<uint64_t>(code[ip + static_cast<size_t>(i)]) << (i * 8);
        ip += 8;
        std::memcpy(&v, &raw, sizeof(v));
        return true;
    };
    auto readF32 = [&](float& v) -> bool {
        uint32_t raw = 0;
        if (!readU32(raw)) return false;
        std::memcpy(&v, &raw, sizeof(v));
        return true;
    };
    auto readF64 = [&](double& v) -> bool {
        if (ip + 8 > size) return false;
        uint64_t raw = 0;
        for (int i = 0; i < 8; ++i) raw |= static_cast<uint64_t>(code[ip + static_cast<size_t>(i)]) << (i * 8);
        ip += 8;
        std::memcpy(&v, &raw, sizeof(v));
        return true;
    };
    auto readStr = [&](std::string& s) -> bool {
        uint32_t len = 0;
        if (!readU32(len) || ip + len > size) return false;
        s.assign(reinterpret_cast<const char*>(code + ip), len);
        ip += len;
        return true;
    };

    while (ip < size) {
        DecodedStackOp op;
        op.byte_offset = static_cast<uint32_t>(ip);
        uint8_t raw = 0;
        if (!readU8(raw)) return false;
        op.token = static_cast<EExprToken>(raw);

        switch (op.token) {
            case EExprToken::EX_EndOfScript:
            case EExprToken::EX_Return:
            case EExprToken::EX_BoolTrue:
            case EExprToken::EX_BoolFalse:
            case EExprToken::EX_Add:
            case EExprToken::EX_Sub:
            case EExprToken::EX_Mul:
            case EExprToken::EX_Div:
            case EExprToken::EX_Less:
            case EExprToken::EX_Greater:
            case EExprToken::EX_Equal:
            case EExprToken::EX_Not:
                break;

            case EExprToken::EX_Jump:
            case EExprToken::EX_JumpIfNot: {
                if (!readU32(op.jump_target) || op.jump_target > size) return false;
                out_jump_targets.insert(op.jump_target);
                break;
            }
            case EExprToken::EX_LocalVariable: {
                if (!readU16(op.slot)) return false;
                out_max_local_plus1 = std::max<uint32_t>(out_max_local_plus1, static_cast<uint32_t>(op.slot) + 1u);
                break;
            }
            case EExprToken::EX_Let: {
                uint8_t target_kind = 0;
                if (!readU8(target_kind)) return false;
                if (static_cast<EExprToken>(target_kind) != EExprToken::EX_LocalVariable) {
                    return false; // Instance properties fall back cleanly to stack VM
                }
                if (!readU16(op.slot)) return false;
                out_max_local_plus1 = std::max<uint32_t>(out_max_local_plus1, static_cast<uint32_t>(op.slot) + 1u);
                break;
            }
            case EExprToken::EX_IntConst: {
                if (!readI64(op.i64)) return false;
                break;
            }
            case EExprToken::EX_FloatConst: {
                float fv = 0.0f;
                if (!readF32(fv)) return false;
                op.f64 = static_cast<double>(fv);
                break;
            }
            case EExprToken::EX_DoubleConst: {
                if (!readF64(op.f64)) return false;
                break;
            }
            case EExprToken::EX_StringConst: {
                if (!readStr(op.str_val)) return false;
                break;
            }
            case EExprToken::EX_VectorConst: {
                double x = 0.0, y = 0.0, z = 0.0;
                if (!readF64(x) || !readF64(y) || !readF64(z)) return false;
                op.vec_val = FVector(x, y, z);
                break;
            }
            default:
                // Unsupported exotic opcode -> cleanly fall back to full stack interpreter
                return false;
        }
        out_ops.push_back(std::move(op));
    }
    return !out_ops.empty();
}

enum class ConstKind : uint8_t { Unknown = 0, Int64, Double, Bool };
struct KnownConst {
    ConstKind kind = ConstKind::Unknown;
    int64_t i64 = 0;
    double f64 = 0.0;
    bool b = false;

    bool IsZero() const {
        if (kind == ConstKind::Int64) return i64 == 0;
        if (kind == ConstKind::Double) return f64 == 0.0;
        return false;
    }
    bool IsOne() const {
        if (kind == ConstKind::Int64) return i64 == 1;
        if (kind == ConstKind::Double) return f64 == 1.0;
        return false;
    }
    bool AsBool() const {
        if (kind == ConstKind::Bool) return b;
        if (kind == ConstKind::Int64) return i64 != 0;
        if (kind == ConstKind::Double) return f64 != 0.0;
        return false;
    }
    double AsDouble() const {
        if (kind == ConstKind::Double) return f64;
        if (kind == ConstKind::Int64) return static_cast<double>(i64);
        if (kind == ConstKind::Bool) return b ? 1.0 : 0.0;
        return 0.0;
    }
    int64_t AsInt() const {
        if (kind == ConstKind::Int64) return i64;
        if (kind == ConstKind::Double) return static_cast<int64_t>(f64);
        if (kind == ConstKind::Bool) return b ? 1 : 0;
        return 0;
    }
};

struct RegSlot {
    enum Tag : uint8_t { Void = 0, Bool, Int64, Double, Boxed };
    Tag tag = Void;
    union {
        bool b;
        int64_t i;
        double d;
    } u{};
    FVioScriptValue boxed;

    void SetVoid() { tag = Void; u.i = 0; }
    void SetBool(bool v) { tag = Bool; u.b = v; }
    void SetInt(int64_t v) { tag = Int64; u.i = v; }
    void SetDouble(double v) { tag = Double; u.d = v; }
    void SetBoxed(const FVioScriptValue& v) {
        switch (v.Type) {
            case EVioScriptValueType::Void: SetVoid(); break;
            case EVioScriptValueType::Bool: SetBool(v.AsBool()); break;
            case EVioScriptValueType::Int64: SetInt(v.AsInt()); break;
            case EVioScriptValueType::Double: SetDouble(v.AsDouble()); break;
            default:
                tag = Boxed;
                boxed = v;
                break;
        }
    }
    void SetBoxedDirect(FVioScriptValue&& v) {
        tag = Boxed;
        boxed = std::move(v);
    }

    bool AsBool() const {
        switch (tag) {
            case Void: return false;
            case Bool: return u.b;
            case Int64: return u.i != 0;
            case Double: return u.d != 0.0;
            case Boxed: return boxed.AsBool();
        }
        return false;
    }
    int64_t AsInt() const {
        switch (tag) {
            case Void: return 0;
            case Bool: return u.b ? 1 : 0;
            case Int64: return u.i;
            case Double: return static_cast<int64_t>(u.d);
            case Boxed: return boxed.AsInt();
        }
        return 0;
    }
    double AsDouble() const {
        switch (tag) {
            case Void: return 0.0;
            case Bool: return u.b ? 1.0 : 0.0;
            case Int64: return static_cast<double>(u.i);
            case Double: return u.d;
            case Boxed: return boxed.AsDouble();
        }
        return 0.0;
    }
    FVioScriptValue ToValue() const {
        switch (tag) {
            case Void: return FVioScriptValue::Void();
            case Bool: return FVioScriptValue::MakeBool(u.b);
            case Int64: return FVioScriptValue::MakeInt(u.i);
            case Double: return FVioScriptValue::MakeDouble(u.d);
            case Boxed: return boxed;
        }
        return FVioScriptValue::Void();
    }
};

} // namespace

uint64_t FVioScriptOptimizer::HashBytecode(const uint8_t* code, size_t code_size) {
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(code_size);
    if (!code) return h;
    for (size_t i = 0; i < code_size; ++i) {
        h ^= static_cast<uint64_t>(code[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool FVioScriptOptimizer::CompileToRegisters(const uint8_t* code, size_t code_size, FVioRegProgram& out_prog) {
    out_prog = FVioRegProgram{};
    out_prog.code_hash = HashBytecode(code, code_size);

    std::vector<DecodedStackOp> ops;
    uint32_t num_locals = 0;
    std::unordered_set<uint32_t> jump_targets;
    if (!DecodeBytecode(code, code_size, ops, num_locals, jump_targets)) {
        return false;
    }

    // Reserve at least 8 local slots so parameter-passing into Args[0..7] never overflows
    const uint32_t local_base = std::max<uint32_t>(num_locals, 8u);
    out_prog.num_locals = local_base;
    out_prog.original_ops = static_cast<uint32_t>(ops.size());

    // Map byte_offset -> emitted register instruction index
    std::unordered_map<uint32_t, uint32_t> byte_to_ir;
    byte_to_ir.reserve(ops.size() + 1u);

    // Track expected stack depth at jump targets for safe register-lowering verification
    std::unordered_map<uint32_t, int> expected_depth;
    int depth = 0;
    int max_depth = 0;
    bool reachable_depth = true;

    std::vector<FVioRegInstr> ir;
    ir.reserve(ops.size());
    std::vector<std::pair<size_t, uint32_t>> pending_jumps;

    auto tempReg = [&](int d) -> uint16_t {
        return static_cast<uint16_t>(local_base + static_cast<uint32_t>(d));
    };

    for (const auto& op : ops) {
        if (jump_targets.count(op.byte_offset) > 0u) {
            auto eit = expected_depth.find(op.byte_offset);
            if (eit != expected_depth.end()) {
                if (reachable_depth && depth != eit->second) return false;
                depth = eit->second;
            } else {
                if (!reachable_depth) depth = 0;
                expected_depth[op.byte_offset] = depth;
            }
            reachable_depth = true;
        }
        byte_to_ir[op.byte_offset] = static_cast<uint32_t>(ir.size());

        switch (op.token) {
            case EExprToken::EX_IntConst: {
                FVioRegInstr ins;
                ins.op = EVioRegOp::LoadInt;
                ins.dst = tempReg(depth++);
                ins.imm_i64 = op.i64;
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_FloatConst:
            case EExprToken::EX_DoubleConst: {
                FVioRegInstr ins;
                ins.op = EVioRegOp::LoadDouble;
                ins.dst = tempReg(depth++);
                ins.imm_f64 = op.f64;
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_BoolTrue:
            case EExprToken::EX_BoolFalse: {
                FVioRegInstr ins;
                ins.op = EVioRegOp::LoadBool;
                ins.dst = tempReg(depth++);
                ins.imm_i64 = (op.token == EExprToken::EX_BoolTrue) ? 1 : 0;
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_StringConst: {
                FVioRegInstr ins;
                ins.op = EVioRegOp::LoadString;
                ins.dst = tempReg(depth++);
                ins.target = static_cast<uint32_t>(out_prog.string_pool.size());
                out_prog.string_pool.push_back(FString(op.str_val));
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_VectorConst: {
                FVioRegInstr ins;
                ins.op = EVioRegOp::LoadVector;
                ins.dst = tempReg(depth++);
                ins.target = static_cast<uint32_t>(out_prog.vec_pool.size());
                out_prog.vec_pool.push_back(op.vec_val);
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_LocalVariable: {
                FVioRegInstr ins;
                ins.op = EVioRegOp::Mov;
                ins.dst = tempReg(depth++);
                ins.src_a = op.slot;
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_Let: {
                if (depth < 1) return false;
                FVioRegInstr ins;
                ins.op = EVioRegOp::Mov;
                ins.dst = op.slot;
                ins.src_a = tempReg(--depth);
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_Add:
            case EExprToken::EX_Sub:
            case EExprToken::EX_Mul:
            case EExprToken::EX_Div:
            case EExprToken::EX_Less:
            case EExprToken::EX_Greater:
            case EExprToken::EX_Equal: {
                if (depth < 2) return false;
                const uint16_t rhs = tempReg(--depth);
                const uint16_t lhs = tempReg(depth - 1);
                FVioRegInstr ins;
                switch (op.token) {
                    case EExprToken::EX_Add:     ins.op = EVioRegOp::Add; break;
                    case EExprToken::EX_Sub:     ins.op = EVioRegOp::Sub; break;
                    case EExprToken::EX_Mul:     ins.op = EVioRegOp::Mul; break;
                    case EExprToken::EX_Div:     ins.op = EVioRegOp::Div; break;
                    case EExprToken::EX_Less:    ins.op = EVioRegOp::Less; break;
                    case EExprToken::EX_Greater: ins.op = EVioRegOp::Greater; break;
                    case EExprToken::EX_Equal:   ins.op = EVioRegOp::Equal; break;
                    default: break;
                }
                ins.dst = lhs;
                ins.src_a = lhs;
                ins.src_b = rhs;
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_Not: {
                if (depth < 1) return false;
                const uint16_t r = tempReg(depth - 1);
                FVioRegInstr ins;
                ins.op = EVioRegOp::Not;
                ins.dst = r;
                ins.src_a = r;
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_Jump: {
                auto eit = expected_depth.find(op.jump_target);
                if (eit != expected_depth.end() && eit->second != depth) return false;
                expected_depth[op.jump_target] = depth;
                FVioRegInstr ins;
                ins.op = EVioRegOp::Jump;
                pending_jumps.emplace_back(ir.size(), op.jump_target);
                ir.push_back(ins);
                reachable_depth = false;
                break;
            }
            case EExprToken::EX_JumpIfNot: {
                if (depth < 1) return false;
                const uint16_t cond = tempReg(--depth);
                auto eit = expected_depth.find(op.jump_target);
                if (eit != expected_depth.end() && eit->second != depth) return false;
                expected_depth[op.jump_target] = depth;
                FVioRegInstr ins;
                ins.op = EVioRegOp::JumpIfNot;
                ins.src_a = cond;
                pending_jumps.emplace_back(ir.size(), op.jump_target);
                ir.push_back(ins);
                break;
            }
            case EExprToken::EX_Return: {
                FVioRegInstr ins;
                if (depth >= 1) {
                    ins.op = EVioRegOp::Return;
                    ins.src_a = tempReg(--depth);
                } else {
                    ins.op = EVioRegOp::ReturnVoid;
                }
                ir.push_back(ins);
                reachable_depth = false;
                break;
            }
            case EExprToken::EX_EndOfScript: {
                FVioRegInstr ins;
                ins.op = EVioRegOp::ReturnVoid;
                ir.push_back(ins);
                reachable_depth = false;
                break;
            }
            default:
                return false;
        }
        max_depth = std::max(max_depth, depth);
        if (local_base + static_cast<uint32_t>(max_depth) + 1u > 512u) return false;
    }

    byte_to_ir[static_cast<uint32_t>(code_size)] = static_cast<uint32_t>(ir.size());
    std::unordered_set<uint32_t> ir_branch_targets;
    for (const auto& [ir_idx, byte_tgt] : pending_jumps) {
        auto it = byte_to_ir.find(byte_tgt);
        if (it == byte_to_ir.end()) return false;
        ir[ir_idx].target = it->second;
        ir_branch_targets.insert(it->second);
    }

    const uint32_t num_regs = local_base + static_cast<uint32_t>(max_depth) + 1u;

    // Optimization Pass A: Basic-Block Constant Folding & Algebraic Simplification
    std::vector<KnownConst> kconst(num_regs);
    uint32_t folded_constants = 0;

    for (uint32_t i = 0; i < static_cast<uint32_t>(ir.size()); ++i) {
        if (ir_branch_targets.count(i) > 0u) {
            std::fill(kconst.begin(), kconst.end(), KnownConst{});
        }
        auto& ins = ir[i];
        switch (ins.op) {
            case EVioRegOp::LoadInt:
                kconst[ins.dst] = KnownConst{ConstKind::Int64, ins.imm_i64, 0.0, false};
                break;
            case EVioRegOp::LoadDouble:
                kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false};
                break;
            case EVioRegOp::LoadBool:
                kconst[ins.dst] = KnownConst{ConstKind::Bool, 0, 0.0, ins.imm_i64 != 0};
                break;
            case EVioRegOp::LoadString:
            case EVioRegOp::LoadVector:
                kconst[ins.dst] = KnownConst{};
                break;
            case EVioRegOp::Mov:
                kconst[ins.dst] = kconst[ins.src_a];
                if (ins.dst == ins.src_a) {
                    ins.op = EVioRegOp::Nop;
                }
                break;
            case EVioRegOp::Add:
            case EVioRegOp::Sub:
            case EVioRegOp::Mul:
            case EVioRegOp::Div:
            case EVioRegOp::Less:
            case EVioRegOp::Greater:
            case EVioRegOp::Equal: {
                const KnownConst ka = kconst[ins.src_a];
                const KnownConst kb = kconst[ins.src_b];
                if (ka.kind != ConstKind::Unknown && kb.kind != ConstKind::Unknown) {
                    const bool is_fp = (ka.kind == ConstKind::Double || kb.kind == ConstKind::Double);
                    bool folded = false;
                    if (ins.op == EVioRegOp::Add) {
                        if (is_fp) { ins.op = EVioRegOp::LoadDouble; ins.imm_f64 = ka.AsDouble() + kb.AsDouble(); kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false}; }
                        else { ins.op = EVioRegOp::LoadInt; ins.imm_i64 = ka.AsInt() + kb.AsInt(); kconst[ins.dst] = KnownConst{ConstKind::Int64, ins.imm_i64, 0.0, false}; }
                        folded = true;
                    } else if (ins.op == EVioRegOp::Sub) {
                        if (is_fp) { ins.op = EVioRegOp::LoadDouble; ins.imm_f64 = ka.AsDouble() - kb.AsDouble(); kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false}; }
                        else { ins.op = EVioRegOp::LoadInt; ins.imm_i64 = ka.AsInt() - kb.AsInt(); kconst[ins.dst] = KnownConst{ConstKind::Int64, ins.imm_i64, 0.0, false}; }
                        folded = true;
                    } else if (ins.op == EVioRegOp::Mul) {
                        if (is_fp) { ins.op = EVioRegOp::LoadDouble; ins.imm_f64 = ka.AsDouble() * kb.AsDouble(); kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false}; }
                        else { ins.op = EVioRegOp::LoadInt; ins.imm_i64 = ka.AsInt() * kb.AsInt(); kconst[ins.dst] = KnownConst{ConstKind::Int64, ins.imm_i64, 0.0, false}; }
                        folded = true;
                    } else if (ins.op == EVioRegOp::Div) {
                        if (is_fp && kb.AsDouble() != 0.0) {
                            ins.op = EVioRegOp::LoadDouble; ins.imm_f64 = ka.AsDouble() / kb.AsDouble(); kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false};
                            folded = true;
                        } else if (!is_fp && kb.AsInt() != 0) {
                            ins.op = EVioRegOp::LoadInt; ins.imm_i64 = ka.AsInt() / kb.AsInt(); kconst[ins.dst] = KnownConst{ConstKind::Int64, ins.imm_i64, 0.0, false};
                            folded = true;
                        }
                    } else if (ins.op == EVioRegOp::Less) {
                        bool r = is_fp ? (ka.AsDouble() < kb.AsDouble()) : (ka.AsInt() < kb.AsInt());
                        ins.op = EVioRegOp::LoadBool; ins.imm_i64 = r ? 1 : 0; kconst[ins.dst] = KnownConst{ConstKind::Bool, 0, 0.0, r};
                        folded = true;
                    } else if (ins.op == EVioRegOp::Greater) {
                        bool r = is_fp ? (ka.AsDouble() > kb.AsDouble()) : (ka.AsInt() > kb.AsInt());
                        ins.op = EVioRegOp::LoadBool; ins.imm_i64 = r ? 1 : 0; kconst[ins.dst] = KnownConst{ConstKind::Bool, 0, 0.0, r};
                        folded = true;
                    } else if (ins.op == EVioRegOp::Equal) {
                        bool r = is_fp ? (ka.AsDouble() == kb.AsDouble()) : (ka.AsInt() == kb.AsInt());
                        ins.op = EVioRegOp::LoadBool; ins.imm_i64 = r ? 1 : 0; kconst[ins.dst] = KnownConst{ConstKind::Bool, 0, 0.0, r};
                        folded = true;
                    }
                    if (folded) {
                        folded_constants++;
                    } else {
                        kconst[ins.dst] = KnownConst{};
                    }
                } else if (ins.op == EVioRegOp::Add && kb.IsZero() && kb.kind == ConstKind::Int64) {
                    ins.op = (ins.dst == ins.src_a) ? EVioRegOp::Nop : EVioRegOp::Mov;
                    kconst[ins.dst] = ka;
                    folded_constants++;
                } else if (ins.op == EVioRegOp::Sub && kb.IsZero() && kb.kind == ConstKind::Int64) {
                    ins.op = (ins.dst == ins.src_a) ? EVioRegOp::Nop : EVioRegOp::Mov;
                    kconst[ins.dst] = ka;
                    folded_constants++;
                } else if (ins.op == EVioRegOp::Mul && kb.IsOne() && kb.kind == ConstKind::Int64) {
                    ins.op = (ins.dst == ins.src_a) ? EVioRegOp::Nop : EVioRegOp::Mov;
                    kconst[ins.dst] = ka;
                    folded_constants++;
                } else if (ins.op == EVioRegOp::Div && kb.IsOne() && kb.kind == ConstKind::Int64) {
                    ins.op = (ins.dst == ins.src_a) ? EVioRegOp::Nop : EVioRegOp::Mov;
                    kconst[ins.dst] = ka;
                    folded_constants++;
                } else {
                    kconst[ins.dst] = KnownConst{};
                }
                break;
            }
            case EVioRegOp::Not: {
                const KnownConst ka = kconst[ins.src_a];
                if (ka.kind != ConstKind::Unknown) {
                    bool r = !ka.AsBool();
                    ins.op = EVioRegOp::LoadBool;
                    ins.imm_i64 = r ? 1 : 0;
                    kconst[ins.dst] = KnownConst{ConstKind::Bool, 0, 0.0, r};
                    folded_constants++;
                } else {
                    kconst[ins.dst] = KnownConst{};
                }
                break;
            }
            case EVioRegOp::Sqrt:
            case EVioRegOp::Sin:
            case EVioRegOp::Cos:
            case EVioRegOp::Abs: {
                const KnownConst ka = kconst[ins.src_a];
                if (ka.kind != ConstKind::Unknown) {
                    if (ins.op == EVioRegOp::Sqrt && ka.AsDouble() >= 0.0) {
                        ins.op = EVioRegOp::LoadDouble;
                        ins.imm_f64 = std::sqrt(ka.AsDouble());
                        kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false};
                        folded_constants++;
                    } else if (ins.op == EVioRegOp::Sin) {
                        ins.op = EVioRegOp::LoadDouble;
                        ins.imm_f64 = std::sin(ka.AsDouble());
                        kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false};
                        folded_constants++;
                    } else if (ins.op == EVioRegOp::Cos) {
                        ins.op = EVioRegOp::LoadDouble;
                        ins.imm_f64 = std::cos(ka.AsDouble());
                        kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false};
                        folded_constants++;
                    } else if (ins.op == EVioRegOp::Abs) {
                        if (ka.kind == ConstKind::Int64) {
                            ins.op = EVioRegOp::LoadInt;
                            ins.imm_i64 = ka.i64 < 0 ? -ka.i64 : ka.i64;
                            kconst[ins.dst] = KnownConst{ConstKind::Int64, ins.imm_i64, 0.0, false};
                        } else {
                            ins.op = EVioRegOp::LoadDouble;
                            ins.imm_f64 = std::fabs(ka.AsDouble());
                            kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false};
                        }
                        folded_constants++;
                    } else {
                        kconst[ins.dst] = KnownConst{};
                    }
                } else {
                    kconst[ins.dst] = KnownConst{};
                }
                break;
            }
            case EVioRegOp::Min:
            case EVioRegOp::Max: {
                const KnownConst ka = kconst[ins.src_a];
                const KnownConst kb = kconst[ins.src_b];
                if (ka.kind != ConstKind::Unknown && kb.kind != ConstKind::Unknown) {
                    const bool is_fp = (ka.kind == ConstKind::Double || kb.kind == ConstKind::Double);
                    if (is_fp) {
                        ins.imm_f64 = (ins.op == EVioRegOp::Min)
                                          ? std::fmin(ka.AsDouble(), kb.AsDouble())
                                          : std::fmax(ka.AsDouble(), kb.AsDouble());
                        ins.op = EVioRegOp::LoadDouble;
                        kconst[ins.dst] = KnownConst{ConstKind::Double, 0, ins.imm_f64, false};
                    } else {
                        ins.imm_i64 = (ins.op == EVioRegOp::Min)
                                          ? std::min(ka.AsInt(), kb.AsInt())
                                          : std::max(ka.AsInt(), kb.AsInt());
                        ins.op = EVioRegOp::LoadInt;
                        kconst[ins.dst] = KnownConst{ConstKind::Int64, ins.imm_i64, 0.0, false};
                    }
                    folded_constants++;
                } else {
                    kconst[ins.dst] = KnownConst{};
                }
                break;
            }
            case EVioRegOp::JumpIfNot: {
                const KnownConst kc = kconst[ins.src_a];
                if (kc.kind != ConstKind::Unknown) {
                    if (!kc.AsBool()) {
                        ins.op = EVioRegOp::Jump;
                    } else {
                        ins.op = EVioRegOp::Nop;
                    }
                    folded_constants++;
                }
                break;
            }
            case EVioRegOp::Jump:
            case EVioRegOp::Return:
            case EVioRegOp::ReturnVoid:
                std::fill(kconst.begin(), kconst.end(), KnownConst{});
                break;
            case EVioRegOp::Nop:
                break;
        }
    }

    // Optimization Pass B: Unreachable Dead-Code Elimination + Nop Compaction + Jump Remapping
    // Recompute active branch targets after constant branch folding
    std::unordered_set<uint32_t> live_targets;
    for (const auto& ins : ir) {
        if (ins.op == EVioRegOp::Jump || ins.op == EVioRegOp::JumpIfNot) {
            live_targets.insert(ins.target);
        }
    }

    // Eliminate unreachable instructions following Jump/Return up to the next live branch target
    uint32_t dead_ops = 0;
    bool flow_live = true;
    for (uint32_t i = 0; i < static_cast<uint32_t>(ir.size()); ++i) {
        if (live_targets.count(i) > 0u) flow_live = true;
        if (!flow_live) {
            if (ir[i].op != EVioRegOp::Nop) {
                ir[i].op = EVioRegOp::Nop;
                dead_ops++;
            }
            continue;
        }
        if (ir[i].op == EVioRegOp::Jump || ir[i].op == EVioRegOp::Return || ir[i].op == EVioRegOp::ReturnVoid) {
            flow_live = false;
        }
    }

    // Backward basic-block liveness DCE for dead temporary-register writes (dst >= local_base)
    std::vector<bool> live(num_regs, false);
    for (int i = static_cast<int>(ir.size()) - 1; i >= 0; --i) {
        auto& ins = ir[static_cast<size_t>(i)];
        if (ins.op == EVioRegOp::Jump || ins.op == EVioRegOp::JumpIfNot ||
            ins.op == EVioRegOp::Return || ins.op == EVioRegOp::ReturnVoid) {
            std::fill(live.begin(), live.end(), true);
        }
        if (ins.op == EVioRegOp::Nop) continue;

        bool has_dst = false;
        bool pure_write = false;
        bool reads_a = false;
        bool reads_b = false;
        switch (ins.op) {
            case EVioRegOp::LoadInt:
            case EVioRegOp::LoadDouble:
            case EVioRegOp::LoadBool:
            case EVioRegOp::LoadString:
            case EVioRegOp::LoadVector:
                has_dst = true; pure_write = true; break;
            case EVioRegOp::Mov:
            case EVioRegOp::Not:
            case EVioRegOp::Sqrt:
            case EVioRegOp::Sin:
            case EVioRegOp::Cos:
            case EVioRegOp::Abs:
                has_dst = true; pure_write = true; reads_a = true; break;
            case EVioRegOp::Add:
            case EVioRegOp::Sub:
            case EVioRegOp::Mul:
            case EVioRegOp::Less:
            case EVioRegOp::Greater:
            case EVioRegOp::Equal:
            case EVioRegOp::Min:
            case EVioRegOp::Max:
                has_dst = true; pure_write = true; reads_a = true; reads_b = true; break;
            case EVioRegOp::Div:
                has_dst = true; pure_write = false; reads_a = true; reads_b = true; break; // preserve div-by-zero trap
            case EVioRegOp::JumpIfNot:
            case EVioRegOp::Return:
                reads_a = true; break;
            default:
                break;
        }

        if (pure_write && has_dst && ins.dst >= local_base && !live[ins.dst]) {
            ins.op = EVioRegOp::Nop;
            dead_ops++;
            continue;
        }

        if (has_dst) live[ins.dst] = false;
        if (reads_a) live[ins.src_a] = true;
        if (reads_b) live[ins.src_b] = true;

        if (live_targets.count(static_cast<uint32_t>(i)) > 0u) {
            std::fill(live.begin(), live.end(), true);
        }
    }

    // Compact non-Nop instructions and remap branch targets
    std::vector<uint32_t> old_to_new(ir.size() + 1u, 0u);
    std::vector<FVioRegInstr> compacted;
    compacted.reserve(ir.size());
    for (size_t i = 0; i < ir.size(); ++i) {
        old_to_new[i] = static_cast<uint32_t>(compacted.size());
        if (ir[i].op != EVioRegOp::Nop) {
            compacted.push_back(ir[i]);
        }
    }
    old_to_new[ir.size()] = static_cast<uint32_t>(compacted.size());

    for (auto& ins : compacted) {
        if (ins.op == EVioRegOp::Jump || ins.op == EVioRegOp::JumpIfNot) {
            ins.target = (ins.target <= ir.size()) ? old_to_new[ins.target] : static_cast<uint32_t>(compacted.size());
        }
    }

    out_prog.num_regs = num_regs;
    out_prog.optimized_ops = static_cast<uint32_t>(compacted.size());
    out_prog.folded_constants = folded_constants;
    out_prog.eliminated_dead_ops = dead_ops;
    out_prog.instrs = std::move(compacted);
    return true;
}

bool FVioScriptOptimizer::Execute(const FVioRegProgram& prog,
                                  const std::vector<FVioScriptValue>& args,
                                  FVioScriptValue* out_return,
                                  uint64_t max_instructions,
                                  std::string* out_error) {
    if (out_return) *out_return = FVioScriptValue::Void();
    const uint32_t nregs = std::max<uint32_t>(prog.num_regs, static_cast<uint32_t>(args.size()) + 1u);

    std::array<RegSlot, 64> stack_regs{};
    std::vector<RegSlot> heap_regs;
    RegSlot* regs = stack_regs.data();
    if (nregs > 64u) {
        heap_regs.resize(nregs);
        regs = heap_regs.data();
    }

    for (size_t i = 0; i < args.size(); ++i) {
        regs[i].SetBoxed(args[i]);
    }

    const FVioRegInstr* code = prog.instrs.data();
    const uint32_t n_instrs = static_cast<uint32_t>(prog.instrs.size());
    uint32_t pc = 0;
    uint64_t steps = 0;

    while (pc < n_instrs) {
        if (++steps > max_instructions) {
            if (out_error) *out_error = "VioScript JIT instruction limit exceeded";
            return false;
        }
        const FVioRegInstr& ins = code[pc++];
        switch (ins.op) {
            case EVioRegOp::LoadInt:
                regs[ins.dst].SetInt(ins.imm_i64);
                break;
            case EVioRegOp::LoadDouble:
                regs[ins.dst].SetDouble(ins.imm_f64);
                break;
            case EVioRegOp::LoadBool:
                regs[ins.dst].SetBool(ins.imm_i64 != 0);
                break;
            case EVioRegOp::LoadString:
                regs[ins.dst].SetBoxedDirect(FVioScriptValue::MakeString(prog.string_pool[ins.target]));
                break;
            case EVioRegOp::LoadVector:
                regs[ins.dst].SetBoxedDirect(FVioScriptValue::MakeVector(prog.vec_pool[ins.target]));
                break;
            case EVioRegOp::Mov:
                regs[ins.dst] = regs[ins.src_a];
                break;

            case EVioRegOp::Add: {
                const RegSlot& a = regs[ins.src_a];
                const RegSlot& b = regs[ins.src_b];
                if (a.tag == RegSlot::Int64 && b.tag == RegSlot::Int64) {
                    regs[ins.dst].SetInt(a.u.i + b.u.i);
                } else if ((a.tag == RegSlot::Double || a.tag == RegSlot::Int64) &&
                           (b.tag == RegSlot::Double || b.tag == RegSlot::Int64)) {
                    regs[ins.dst].SetDouble(a.AsDouble() + b.AsDouble());
                } else {
                    FVioScriptValue va = a.ToValue(), vb = b.ToValue();
                    if (va.IsString() || vb.IsString()) {
                        regs[ins.dst].SetBoxedDirect(FVioScriptValue::MakeString(va.AsString() + vb.AsString()));
                    } else if (va.IsVector() && vb.IsVector()) {
                        regs[ins.dst].SetBoxedDirect(FVioScriptValue::MakeVector(va.AsVector() + vb.AsVector()));
                    } else if (va.IsDouble() || vb.IsDouble()) {
                        regs[ins.dst].SetDouble(va.AsDouble() + vb.AsDouble());
                    } else {
                        regs[ins.dst].SetInt(va.AsInt() + vb.AsInt());
                    }
                }
                break;
            }
            case EVioRegOp::Sub: {
                const RegSlot& a = regs[ins.src_a];
                const RegSlot& b = regs[ins.src_b];
                if (a.tag == RegSlot::Int64 && b.tag == RegSlot::Int64) {
                    regs[ins.dst].SetInt(a.u.i - b.u.i);
                } else if ((a.tag == RegSlot::Double || a.tag == RegSlot::Int64) &&
                           (b.tag == RegSlot::Double || b.tag == RegSlot::Int64)) {
                    regs[ins.dst].SetDouble(a.AsDouble() - b.AsDouble());
                } else {
                    FVioScriptValue va = a.ToValue(), vb = b.ToValue();
                    if (va.IsVector() && vb.IsVector()) {
                        regs[ins.dst].SetBoxedDirect(FVioScriptValue::MakeVector(va.AsVector() - vb.AsVector()));
                    } else if (va.IsDouble() || vb.IsDouble()) {
                        regs[ins.dst].SetDouble(va.AsDouble() - vb.AsDouble());
                    } else {
                        regs[ins.dst].SetInt(va.AsInt() - vb.AsInt());
                    }
                }
                break;
            }
            case EVioRegOp::Mul: {
                const RegSlot& a = regs[ins.src_a];
                const RegSlot& b = regs[ins.src_b];
                if (a.tag == RegSlot::Int64 && b.tag == RegSlot::Int64) {
                    regs[ins.dst].SetInt(a.u.i * b.u.i);
                } else if ((a.tag == RegSlot::Double || a.tag == RegSlot::Int64) &&
                           (b.tag == RegSlot::Double || b.tag == RegSlot::Int64)) {
                    regs[ins.dst].SetDouble(a.AsDouble() * b.AsDouble());
                } else {
                    FVioScriptValue va = a.ToValue(), vb = b.ToValue();
                    if (va.IsVector() && vb.IsVector()) {
                        regs[ins.dst].SetBoxedDirect(FVioScriptValue::MakeVector(va.AsVector() * vb.AsVector()));
                    } else if (va.IsVector() && vb.IsNumeric()) {
                        regs[ins.dst].SetBoxedDirect(FVioScriptValue::MakeVector(va.AsVector() * vb.AsDouble()));
                    } else if (va.IsNumeric() && vb.IsVector()) {
                        regs[ins.dst].SetBoxedDirect(FVioScriptValue::MakeVector(vb.AsVector() * va.AsDouble()));
                    } else if (va.IsDouble() || vb.IsDouble()) {
                        regs[ins.dst].SetDouble(va.AsDouble() * vb.AsDouble());
                    } else {
                        regs[ins.dst].SetInt(va.AsInt() * vb.AsInt());
                    }
                }
                break;
            }
            case EVioRegOp::Div: {
                const RegSlot& a = regs[ins.src_a];
                const RegSlot& b = regs[ins.src_b];
                if (a.tag == RegSlot::Int64 && b.tag == RegSlot::Int64) {
                    if (b.u.i == 0) {
                        if (out_error) *out_error = "Integer division by zero in EX_Div";
                        return false;
                    }
                    regs[ins.dst].SetInt(a.u.i / b.u.i);
                } else if ((a.tag == RegSlot::Double || a.tag == RegSlot::Int64) &&
                           (b.tag == RegSlot::Double || b.tag == RegSlot::Int64)) {
                    double d = b.AsDouble();
                    if (d == 0.0) {
                        if (out_error) *out_error = "Division by zero in EX_Div";
                        return false;
                    }
                    regs[ins.dst].SetDouble(a.AsDouble() / d);
                } else {
                    FVioScriptValue va = a.ToValue(), vb = b.ToValue();
                    if (va.IsVector() && vb.IsNumeric()) {
                        double d = vb.AsDouble();
                        if (d == 0.0) {
                            if (out_error) *out_error = "Division by zero in EX_Div";
                            return false;
                        }
                        regs[ins.dst].SetBoxedDirect(FVioScriptValue::MakeVector(va.AsVector() / d));
                    } else if (va.IsDouble() || vb.IsDouble()) {
                        double d = vb.AsDouble();
                        if (d == 0.0) {
                            if (out_error) *out_error = "Division by zero in EX_Div";
                            return false;
                        }
                        regs[ins.dst].SetDouble(va.AsDouble() / d);
                    } else {
                        int64_t d = vb.AsInt();
                        if (d == 0) {
                            if (out_error) *out_error = "Integer division by zero in EX_Div";
                            return false;
                        }
                        regs[ins.dst].SetInt(va.AsInt() / d);
                    }
                }
                break;
            }
            case EVioRegOp::Less: {
                const RegSlot& a = regs[ins.src_a];
                const RegSlot& b = regs[ins.src_b];
                if (a.tag == RegSlot::Int64 && b.tag == RegSlot::Int64) {
                    regs[ins.dst].SetBool(a.u.i < b.u.i);
                } else if ((a.tag == RegSlot::Double || a.tag == RegSlot::Int64) &&
                           (b.tag == RegSlot::Double || b.tag == RegSlot::Int64)) {
                    regs[ins.dst].SetBool(a.AsDouble() < b.AsDouble());
                } else {
                    FVioScriptValue va = a.ToValue(), vb = b.ToValue();
                    if (va.IsString() && vb.IsString()) regs[ins.dst].SetBool(va.AsString().Std() < vb.AsString().Std());
                    else if (va.IsDouble() || vb.IsDouble()) regs[ins.dst].SetBool(va.AsDouble() < vb.AsDouble());
                    else regs[ins.dst].SetBool(va.AsInt() < vb.AsInt());
                }
                break;
            }
            case EVioRegOp::Greater: {
                const RegSlot& a = regs[ins.src_a];
                const RegSlot& b = regs[ins.src_b];
                if (a.tag == RegSlot::Int64 && b.tag == RegSlot::Int64) {
                    regs[ins.dst].SetBool(a.u.i > b.u.i);
                } else if ((a.tag == RegSlot::Double || a.tag == RegSlot::Int64) &&
                           (b.tag == RegSlot::Double || b.tag == RegSlot::Int64)) {
                    regs[ins.dst].SetBool(a.AsDouble() > b.AsDouble());
                } else {
                    FVioScriptValue va = a.ToValue(), vb = b.ToValue();
                    if (va.IsString() && vb.IsString()) regs[ins.dst].SetBool(va.AsString().Std() > vb.AsString().Std());
                    else if (va.IsDouble() || vb.IsDouble()) regs[ins.dst].SetBool(va.AsDouble() > vb.AsDouble());
                    else regs[ins.dst].SetBool(va.AsInt() > vb.AsInt());
                }
                break;
            }
            case EVioRegOp::Equal: {
                const RegSlot& a = regs[ins.src_a];
                const RegSlot& b = regs[ins.src_b];
                if (a.tag == RegSlot::Int64 && b.tag == RegSlot::Int64) {
                    regs[ins.dst].SetBool(a.u.i == b.u.i);
                } else if (a.tag == RegSlot::Bool && b.tag == RegSlot::Bool) {
                    regs[ins.dst].SetBool(a.u.b == b.u.b);
                } else if ((a.tag == RegSlot::Double || a.tag == RegSlot::Int64) &&
                           (b.tag == RegSlot::Double || b.tag == RegSlot::Int64)) {
                    regs[ins.dst].SetBool(a.AsDouble() == b.AsDouble());
                } else {
                    regs[ins.dst].SetBool(a.ToValue() == b.ToValue());
                }
                break;
            }
            case EVioRegOp::Not:
                regs[ins.dst].SetBool(!regs[ins.src_a].AsBool());
                break;
            case EVioRegOp::Jump:
                pc = ins.target;
                break;
            case EVioRegOp::JumpIfNot:
                if (!regs[ins.src_a].AsBool()) pc = ins.target;
                break;
            case EVioRegOp::Return:
                if (out_return) *out_return = regs[ins.src_a].ToValue();
                return true;
            case EVioRegOp::ReturnVoid:
                if (out_return) *out_return = FVioScriptValue::Void();
                return true;
            case EVioRegOp::Sqrt:
                regs[ins.dst].SetDouble(std::sqrt(regs[ins.src_a].AsDouble()));
                break;
            case EVioRegOp::Sin:
                regs[ins.dst].SetDouble(std::sin(regs[ins.src_a].AsDouble()));
                break;
            case EVioRegOp::Cos:
                regs[ins.dst].SetDouble(std::cos(regs[ins.src_a].AsDouble()));
                break;
            case EVioRegOp::Abs: {
                const RegSlot& a = regs[ins.src_a];
                if (a.tag == RegSlot::Int64) {
                    regs[ins.dst].SetInt(a.u.i < 0 ? -a.u.i : a.u.i);
                } else {
                    regs[ins.dst].SetDouble(std::fabs(a.AsDouble()));
                }
                break;
            }
            case EVioRegOp::Min: {
                const RegSlot& a = regs[ins.src_a];
                const RegSlot& b = regs[ins.src_b];
                if (a.tag == RegSlot::Int64 && b.tag == RegSlot::Int64) {
                    regs[ins.dst].SetInt(std::min(a.u.i, b.u.i));
                } else {
                    regs[ins.dst].SetDouble(std::fmin(a.AsDouble(), b.AsDouble()));
                }
                break;
            }
            case EVioRegOp::Max: {
                const RegSlot& a = regs[ins.src_a];
                const RegSlot& b = regs[ins.src_b];
                if (a.tag == RegSlot::Int64 && b.tag == RegSlot::Int64) {
                    regs[ins.dst].SetInt(std::max(a.u.i, b.u.i));
                } else {
                    regs[ins.dst].SetDouble(std::fmax(a.AsDouble(), b.AsDouble()));
                }
                break;
            }
            case EVioRegOp::Nop:
                break;
        }
    }
    return true;
}

} // namespace ooovio
