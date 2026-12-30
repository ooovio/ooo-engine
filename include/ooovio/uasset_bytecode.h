#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_script_vm.h"
#include "ue/Animation/AnimSequence.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

// Clean-room binary graph script bytecode opcodes (0x00..0x69).
enum class EVioBinaryOp : uint8_t {
    EX_LocalVariable               = 0x00,
    EX_InstanceVariable            = 0x01,
    EX_DefaultVariable             = 0x02,
    EX_InterfaceContext            = 0x03,
    EX_Return                      = 0x04,
    EX_Jump                        = 0x06,
    EX_JumpIfNot                   = 0x07,
    EX_Assert                      = 0x09,
    EX_Nothing                     = 0x0B,
    EX_Let                         = 0x0F,
    EX_ClassContext                = 0x12,
    EX_LetObj                      = 0x13,
    EX_LetBool                     = 0x14,
    EX_EndParmValue                = 0x15,
    EX_EndFunctionParms            = 0x16,
    EX_Self                        = 0x17,
    EX_Skip                        = 0x18,
    EX_Context                     = 0x19,
    EX_Context_FailSilent          = 0x1A,
    EX_VirtualFunction             = 0x1B,
    EX_FinalFunction               = 0x1C,
    EX_IntConst                    = 0x1D,
    EX_FloatConst                  = 0x1E,
    EX_StringConst                 = 0x1F,
    EX_ObjectConst                 = 0x20,
    EX_NameConst                   = 0x21,
    EX_RotationConst               = 0x22,
    EX_VectorConst                 = 0x23,
    EX_ByteConst                   = 0x24,
    EX_IntZero                     = 0x25,
    EX_IntOne                      = 0x26,
    EX_True                        = 0x27,
    EX_False                       = 0x28,
    EX_TextConst                   = 0x29,
    EX_NoObject                    = 0x2A,
    EX_IntConstByte                = 0x2C,
    EX_DynamicCast                 = 0x2E,
    EX_StructConst                 = 0x2F,
    EX_EndStructConst              = 0x30,
    EX_EndArrayConst               = 0x31,
    EX_SetArray                    = 0x32,
    EX_ArrayConst                  = 0x33,
    EX_UnicodeStringConst          = 0x34,
    EX_Int64Const                  = 0x35,
    EX_UInt64Const                 = 0x36,
    EX_ComputedJump                = 0x38,
    EX_PopExecutionFlow            = 0x39,
    EX_PushExecutionFlow           = 0x3A,
    EX_PopExecutionFlowIfNot       = 0x3B,
    EX_ObjToInterfaceCast          = 0x3C,
    EX_TransformConst              = 0x3D,
    EX_SoftObjectConst             = 0x3E,
    EX_BindDelegate                = 0x3F,
    EX_AddMulticastDelegate        = 0x40,
    EX_ClearMulticastDelegate      = 0x41,
    EX_LetMulticastDelegate        = 0x42,
    EX_LetDelegate                 = 0x43,
    EX_SkipOffsetConst             = 0x44,
    EX_LocalVirtualFunction        = 0x45,
    EX_LocalFinalFunction          = 0x46,
    EX_LocalOutVariable            = 0x48,
    EX_RemoveMulticastDelegate     = 0x49,
    EX_LetValueOnPersistentFrame   = 0x4A,
    EX_StructMemberContext         = 0x4B,
    EX_CrossInterfaceCast          = 0x4D,
    EX_InterfaceToObjCast          = 0x4E,
    EX_MetaCast                    = 0x4F,
    EX_PrimitiveCast               = 0x50,
    EX_EndOfScript                 = 0x53,
    EX_EndSet                      = 0x54,
    EX_EndMap                      = 0x55,
    EX_SwitchValue                 = 0x56,
    EX_Breakpoint                  = 0x59,
    EX_Tracepoint                  = 0x5A,
    EX_SetSet                      = 0x5B,
    EX_WireTracepoint              = 0x5C,
    EX_SetMap                      = 0x5E,
    EX_CallMulticastDelegate       = 0x5F,
    EX_ArrayGetByRef               = 0x62,
    EX_PropertyConst               = 0x63,
    EX_BitFieldConst               = 0x64,
    EX_InstrumentationEvent        = 0x65,
    EX_DoubleConst                 = 0x67,
    EX_CallMath                    = 0x68,
    EX_FieldPathConst              = 0x69
};

// Decoded & translated instruction targeting VioScriptVM.
struct VioScriptInstruction {
    EExprToken op = EExprToken::EX_EndOfScript;
    uint32_t source_byte_offset = 0;

    int64_t int_val = 0;
    float float_val = 0.0f;
    double double_val = 0.0;
    bool bool_val = false;
    FVector vector_val = FVector::ZeroVector;
    std::string str_val;

    uint16_t local_slot = 0;
    uint16_t element_count = 0;
    uint8_t arg_count = 0;
    bool store_is_instance_prop = false;
    size_t jump_target_index = 0;
};

struct VioScriptProgram {
    Uuid7 program_id;
    std::vector<VioScriptInstruction> instructions;
    std::vector<std::string> local_names;
    TArray<uint8> bytecode;
    std::unordered_map<uint32_t, uint32_t> source_offset_to_vm_pc;

    // Compiles `instructions` into `bytecode` with exact patched byte offsets for VioScriptVM.
    bool CompileToBytecode(std::string* out_error = nullptr);

    // Packages `bytecode` into a UFunction ready for VioScriptVM::ExecuteFunction.
    UFunction BuildFunction(FName func_name = FName(TEXT("DecodedGraphScript"))) const;

    // Convenience helper to execute this program directly on VioScriptVM.
    bool ExecuteOnVM(UObject* context,
                     FVioScriptValue* out_return = nullptr,
                     const std::vector<FVioScriptValue>& args = {}) const;

    // Execute starting at a specific UE5 source bytecode entry-point offset (for ExecuteUbergraph_*).
    bool ExecuteOnVMAtOffset(UObject* context,
                             uint32_t source_byte_offset,
                             FVioScriptValue* out_return = nullptr,
                             const std::vector<FVioScriptValue>& args = {}) const;
};

struct FDecodedBytecodeResult {
    Uuid7 decode_id;
    bool ok = false;
    std::string error;
    size_t op_count = 0;
    VioScriptProgram program;
};

// Parses a binary graph script instruction stream, resolves jump byte offsets to
// VioScriptProgram instruction indices, and emits executable VioScriptVM bytecode.
bool DecodeAndTranslateGraphBytecode(const uint8_t* bytes,
                                     size_t size,
                                     const std::vector<std::string>& name_table,
                                     FDecodedBytecodeResult& out);

// Extracts a UAnimSequence (length, rate scale, looping flag, bone/morph tracks)
// from a .uasset animation package.
bool ExtractUAssetAnimSequence(const std::string& file_path,
                               UAnimSequence*& out_anim,
                               std::string* out_error = nullptr);

// Extracts a UBlendSpace (2D/1D sample points & referenced UAnimSequence clips) from a .uasset package.
bool ExtractUAssetBlendSpace(const std::string& file_path,
                             UBlendSpace*& out_blendspace,
                             std::string* out_error = nullptr);

// Extracts all decodable Blueprint Function exports (UserConstructionScript, ReceiveBeginPlay,
// ReceiveTick, ExecuteUbergraph_*, custom functions) into VioScriptProgram bytecode.
bool ExtractUAssetBlueprintFunctions(const std::string& file_path,
                                     std::unordered_map<std::string, VioScriptProgram>& out_functions,
                                     std::string* out_error = nullptr);

// Extracts normalized float PCM samples, sample rate, and channel count from a
// .uasset SoundWave package (WAV PCM, IMA-ADPCM, OggS container, or raw PCM) or direct .wav file.
bool ExtractUAssetSoundWave(const std::string& file_path,
                            std::vector<float>& out_pcm,
                            int& out_sample_rate,
                            int& out_channels,
                            std::string* out_error = nullptr);

} // namespace ooovio
