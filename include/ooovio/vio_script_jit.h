#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_script_vm.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

enum class EVioRegOp : uint8_t {
    Nop = 0,
    LoadInt,
    LoadDouble,
    LoadBool,
    LoadString,
    LoadVector,
    Mov,
    Add,
    Sub,
    Mul,
    Div,
    Less,
    Greater,
    Equal,
    Not,
    Jump,
    JumpIfNot,
    Return,
    ReturnVoid,
    // Wave 7 Track 6: Native math intrinsics
    Sqrt,
    Sin,
    Cos,
    Abs,
    Min,
    Max
};

struct FVioRegInstr {
    EVioRegOp op = EVioRegOp::Nop;
    uint16_t dst = 0;
    uint16_t src_a = 0;
    uint16_t src_b = 0;
    int64_t imm_i64 = 0;
    double imm_f64 = 0.0;
    uint32_t target = 0; // instruction index for Jump/JumpIfNot or pool index for String/Vector
};

struct FVioRegProgram {
    Uuid7 program_id = Uuid7::New();
    uint32_t num_regs = 0;
    uint32_t num_locals = 0;
    uint32_t original_ops = 0;
    uint32_t optimized_ops = 0;
    uint32_t folded_constants = 0;
    uint32_t eliminated_dead_ops = 0;
    uint64_t code_hash = 0;
    std::vector<FVioRegInstr> instrs;
    std::vector<FString> string_pool;
    std::vector<FVector> vec_pool;
};

// Register-Based Optimizing Kismet Bytecode Compiler & Unboxed Fast-Path Executor
class FVioScriptOptimizer {
public:
    static uint64_t HashBytecode(const uint8_t* code, size_t code_size);

    // Compiles stack-based VioScript bytecode into optimized register IR:
    //   1) Stack-to-register lowering (locals at r[0..L-1], temporaries at r[L+depth])
    //   2) Constant folding & algebraic identity simplification (+0, -0, *1, /1, *0, constant branch)
    //   3) Dead-code elimination & branch target compaction
    // Returns false cleanly for functions using unsupported opcodes so the stack VM handles them.
    static bool CompileToRegisters(const uint8_t* code, size_t code_size, FVioRegProgram& out_prog);

    // Executes a compiled register program with unboxed int64/double/bool register lanes.
    static bool Execute(const FVioRegProgram& prog,
                        const std::vector<FVioScriptValue>& args,
                        FVioScriptValue* out_return,
                        uint64_t max_instructions = 1000000,
                        std::string* out_error = nullptr);
};

} // namespace ooovio
