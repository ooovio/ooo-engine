#pragma once

#include "ue/CoreMinimal.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace ooovio {

// Clean-room modern v1018 VioScript bytecode tokens
enum class EExprToken : uint8_t {
    EX_EndOfScript       = 0x00,
    EX_Return            = 0x01,
    EX_Jump              = 0x02,
    EX_JumpIfNot         = 0x03,
    EX_Let               = 0x04,
    EX_LocalVariable     = 0x05,
    EX_InstanceVariable  = 0x06,
    EX_IntConst          = 0x07,
    EX_FloatConst        = 0x08,
    EX_DoubleConst       = 0x09,
    EX_StringConst       = 0x0A,
    EX_BoolTrue          = 0x0B,
    EX_BoolFalse         = 0x0C,
    EX_Add               = 0x0D,
    EX_Sub               = 0x0E,
    EX_Mul               = 0x0F,
    EX_Div               = 0x10,
    EX_Less              = 0x11,
    EX_Greater           = 0x12,
    EX_Equal             = 0x13,
    EX_Not               = 0x14,
    EX_CallNative        = 0x15,
    EX_CallScript        = 0x16,
    EX_SetActorLocation  = 0x17,
    EX_VectorConst       = 0x18,
    EX_PushExecFlow      = 0x19,
    EX_PopExecFlow       = 0x1A,
    EX_PopExecFlowIfNot  = 0x1B,
    EX_ComputedJump      = 0x1C,
    EX_Self              = 0x1D,
    EX_PushContext       = 0x1E,
    EX_PopContext        = 0x1F,
    EX_DynamicCast       = 0x20,
    EX_MakeArray         = 0x21,
    EX_ArrayGet          = 0x22,
    EX_MakeStruct        = 0x23,
    EX_StructGetField    = 0x24,
    EX_BroadcastDispatcher = 0x25,
    EX_ArrayAdd          = 0x26,
    EX_ArrayRemove       = 0x27,
    EX_ArrayClear        = 0x28,
    EX_ArrayFind         = 0x29,
    EX_ArrayLength       = 0x2A,
    EX_MakeMap           = 0x2B,
    EX_MapAdd            = 0x2C,
    EX_MapFind           = 0x2D,
    EX_MapRemove         = 0x2E,
    EX_MakeSet           = 0x2F,
    EX_SetAdd            = 0x30,
    EX_SetContains       = 0x31,
    EX_StructSetField    = 0x32,
    EX_MetaCast          = 0x33
};

enum class EVioScriptValueType : uint8_t {
    Void = 0,
    Bool,
    Int64,
    Double,
    String,
    Vector,
    ObjectPtr,
    Array,
    Map,
    Set,
    Struct
};

struct FVioScriptValue {
    using ArrayPtr = std::shared_ptr<std::vector<FVioScriptValue>>;
    using MapPtr = std::shared_ptr<std::unordered_map<std::string, FVioScriptValue>>;
    using SetPtr = std::shared_ptr<std::unordered_set<std::string>>;
    using StorageType = std::variant<
        std::monostate,
        bool,
        int64_t,
        double,
        FString,
        FVector,
        UObject*,
        ArrayPtr,
        MapPtr,
        SetPtr
    >;

    EVioScriptValueType Type = EVioScriptValueType::Void;
    StorageType Data{};
    std::string StructTypeName;

    FVioScriptValue() = default;

    static FVioScriptValue Void() { return FVioScriptValue{}; }

    static FVioScriptValue MakeBool(bool Value) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::Bool;
        V.Data = Value;
        return V;
    }

    static FVioScriptValue MakeInt(int64_t Value) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::Int64;
        V.Data = Value;
        return V;
    }

    static FVioScriptValue MakeDouble(double Value) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::Double;
        V.Data = Value;
        return V;
    }

    static FVioScriptValue MakeString(const FString& Value) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::String;
        V.Data = Value;
        return V;
    }

    static FVioScriptValue MakeString(const char* Value) {
        return MakeString(FString(Value ? Value : ""));
    }

    static FVioScriptValue MakeVector(const FVector& Value) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::Vector;
        V.Data = Value;
        return V;
    }

    static FVioScriptValue MakeObject(UObject* Value) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::ObjectPtr;
        V.Data = Value;
        return V;
    }

    static FVioScriptValue MakeArray(std::vector<FVioScriptValue> Items = {}) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::Array;
        V.Data = std::make_shared<std::vector<FVioScriptValue>>(std::move(Items));
        return V;
    }

    static FVioScriptValue MakeMap(std::unordered_map<std::string, FVioScriptValue> Entries = {}) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::Map;
        V.Data = std::make_shared<std::unordered_map<std::string, FVioScriptValue>>(std::move(Entries));
        return V;
    }

    static FVioScriptValue MakeSet(std::unordered_set<std::string> Items = {}) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::Set;
        V.Data = std::make_shared<std::unordered_set<std::string>>(std::move(Items));
        return V;
    }

    static FVioScriptValue MakeStruct(std::string TypeName, std::unordered_map<std::string, FVioScriptValue> Fields = {}) {
        FVioScriptValue V;
        V.Type = EVioScriptValueType::Struct;
        V.StructTypeName = std::move(TypeName);
        V.Data = std::make_shared<std::unordered_map<std::string, FVioScriptValue>>(std::move(Fields));
        return V;
    }

    bool IsVoid() const { return Type == EVioScriptValueType::Void; }
    bool IsBool() const { return Type == EVioScriptValueType::Bool; }
    bool IsInt() const { return Type == EVioScriptValueType::Int64; }
    bool IsDouble() const { return Type == EVioScriptValueType::Double; }
    bool IsNumeric() const { return Type == EVioScriptValueType::Int64 || Type == EVioScriptValueType::Double; }
    bool IsString() const { return Type == EVioScriptValueType::String; }
    bool IsVector() const { return Type == EVioScriptValueType::Vector; }
    bool IsObject() const { return Type == EVioScriptValueType::ObjectPtr; }
    bool IsArray() const { return Type == EVioScriptValueType::Array; }
    bool IsMap() const { return Type == EVioScriptValueType::Map; }
    bool IsSet() const { return Type == EVioScriptValueType::Set; }
    bool IsStruct() const { return Type == EVioScriptValueType::Struct; }

    bool AsBool() const;
    int64_t AsInt() const;
    double AsDouble() const;
    FString AsString() const;
    FVector AsVector() const;
    UObject* AsObject() const;
    ArrayPtr AsArray() const;
    MapPtr AsMap() const;
    SetPtr AsSet() const;

    void ArrayPush(const FVioScriptValue& Item);
    size_t ArrayLen() const;
    void MapSet(const std::string& Key, const FVioScriptValue& Value);
    bool MapGet(const std::string& Key, FVioScriptValue& OutValue) const;
    bool MapRemove(const std::string& Key);
    void SetAdd(const std::string& Key);
    bool SetContains(const std::string& Key) const;
    void StructSetField(const std::string& Field, const FVioScriptValue& Value);
    bool StructGetField(const std::string& Field, FVioScriptValue& OutValue) const;

    bool operator==(const FVioScriptValue& Other) const;
    bool operator!=(const FVioScriptValue& Other) const { return !(*this == Other); }
};

// Parameter envelope passed via void* to UFunction::NativeFunc(UObject*, void*)
struct FVioScriptNativeParams {
    std::vector<FVioScriptValue> Args;
    FVioScriptValue ReturnValue;
};

struct FFrame {
    Uuid7 FrameId = Uuid7::New();
    UObject* Context = nullptr;
    const UFunction* Function = nullptr;
    const uint8* Code = nullptr;
    size_t CodeSize = 0;
    size_t IP = 0;
    std::vector<FVioScriptValue> Locals;
    std::vector<FVioScriptValue> Stack;
    std::vector<size_t> ExecFlowStack;
    std::vector<UObject*> ContextStack;
    std::vector<std::string> LibraryClassStack;
    std::vector<std::pair<size_t, std::string>> PushedPropNames;
    std::vector<std::pair<size_t, uint16_t>> PushedLocalSlots;
    FVioScriptValue LastLocalWritten;
    int32 Depth = 0;
};

class FVioScriptBytecodeBuilder {
public:
    uint32_t CurrentOffset() const { return static_cast<uint32_t>(Code_.Num()); }

    FVioScriptBytecodeBuilder& EmitIntConst(int64_t Value);
    FVioScriptBytecodeBuilder& EmitFloatConst(float Value);
    FVioScriptBytecodeBuilder& EmitDoubleConst(double Value);
    FVioScriptBytecodeBuilder& EmitStringConst(const FString& Value);
    FVioScriptBytecodeBuilder& EmitStringConst(const char* Value);
    FVioScriptBytecodeBuilder& EmitVectorConst(const FVector& Value);
    FVioScriptBytecodeBuilder& EmitBool(bool Value);

    FVioScriptBytecodeBuilder& EmitLoadLocal(uint16_t Slot);
    FVioScriptBytecodeBuilder& EmitStoreLocal(uint16_t Slot);
    FVioScriptBytecodeBuilder& EmitLoadProp(FName PropName);
    FVioScriptBytecodeBuilder& EmitLoadProp(const char* PropName);
    FVioScriptBytecodeBuilder& EmitStoreProp(FName PropName);
    FVioScriptBytecodeBuilder& EmitStoreProp(const char* PropName);

    FVioScriptBytecodeBuilder& EmitAdd();
    FVioScriptBytecodeBuilder& EmitSub();
    FVioScriptBytecodeBuilder& EmitMul();
    FVioScriptBytecodeBuilder& EmitDiv();
    FVioScriptBytecodeBuilder& EmitLess();
    FVioScriptBytecodeBuilder& EmitGreater();
    FVioScriptBytecodeBuilder& EmitEqual();
    FVioScriptBytecodeBuilder& EmitNot();

    // Returns the byte offset of the 32-bit jump target operand for PatchJump().
    uint32_t EmitJump(uint32_t TargetOffset = 0);
    uint32_t EmitJumpIfNot(uint32_t TargetOffset = 0);
    uint32_t EmitPushExecFlow(uint32_t TargetOffset = 0);
    void PatchJump(uint32_t PatchOffset);
    void PatchJump(uint32_t PatchOffset, uint32_t TargetOffset);

    FVioScriptBytecodeBuilder& EmitPopExecFlow();
    FVioScriptBytecodeBuilder& EmitPopExecFlowIfNot();
    FVioScriptBytecodeBuilder& EmitComputedJump();
    FVioScriptBytecodeBuilder& EmitSelf();
    FVioScriptBytecodeBuilder& EmitPushContext();
    FVioScriptBytecodeBuilder& EmitPopContext();
    FVioScriptBytecodeBuilder& EmitDynamicCast(const char* ClassName);
    FVioScriptBytecodeBuilder& EmitDynamicCast(const std::string& ClassName);
    FVioScriptBytecodeBuilder& EmitMakeArray(uint16_t Count);
    FVioScriptBytecodeBuilder& EmitArrayGet();
    FVioScriptBytecodeBuilder& EmitMakeStruct(const char* StructName, uint16_t FieldCount);
    FVioScriptBytecodeBuilder& EmitMakeStruct(const std::string& StructName, uint16_t FieldCount);
    FVioScriptBytecodeBuilder& EmitStructGetField(const char* FieldName);
    FVioScriptBytecodeBuilder& EmitStructGetField(const std::string& FieldName);
    FVioScriptBytecodeBuilder& EmitBroadcastDispatcher(const char* DispatcherName, uint8_t ArgCount = 0);
    FVioScriptBytecodeBuilder& EmitBroadcastDispatcher(const std::string& DispatcherName, uint8_t ArgCount = 0);
    FVioScriptBytecodeBuilder& EmitArrayAdd();
    FVioScriptBytecodeBuilder& EmitArrayRemove();
    FVioScriptBytecodeBuilder& EmitArrayClear();
    FVioScriptBytecodeBuilder& EmitArrayFind();
    FVioScriptBytecodeBuilder& EmitArrayLength();
    FVioScriptBytecodeBuilder& EmitMakeMap(uint16_t PairCount);
    FVioScriptBytecodeBuilder& EmitMapAdd();
    FVioScriptBytecodeBuilder& EmitMapFind();
    FVioScriptBytecodeBuilder& EmitMapRemove();
    FVioScriptBytecodeBuilder& EmitMakeSet(uint16_t Count);
    FVioScriptBytecodeBuilder& EmitSetAdd();
    FVioScriptBytecodeBuilder& EmitSetContains();
    FVioScriptBytecodeBuilder& EmitStructSetField(const std::string& FieldName);
    FVioScriptBytecodeBuilder& EmitMetaCast(const std::string& ClassName);

    FVioScriptBytecodeBuilder& EmitCallNative(FName FuncName, uint8_t ArgCount = 0);
    FVioScriptBytecodeBuilder& EmitCallNative(const char* FuncName, uint8_t ArgCount = 0);
    FVioScriptBytecodeBuilder& EmitCallScript(FName FuncName, uint8_t ArgCount = 0);
    FVioScriptBytecodeBuilder& EmitCallScript(const char* FuncName, uint8_t ArgCount = 0);
    FVioScriptBytecodeBuilder& EmitSetActorLocation();

    FVioScriptBytecodeBuilder& EmitReturn();
    FVioScriptBytecodeBuilder& EmitEnd();

    TArray<uint8> Build() const;
    void Reset() { Code_.Empty(); }

private:
    void EmitByte(uint8 Value);
    void EmitToken(EExprToken Token);
    void EmitU16(uint16_t Value);
    void EmitU32(uint32_t Value);
    void EmitI64(int64_t Value);
    void EmitF32(float Value);
    void EmitF64(double Value);
    void EmitUtf8String(const std::string& Str);

    TArray<uint8> Code_;
};

struct FVioVmTraceEntry {
    uint32_t step = 0;
    uint32_t pc = 0;
    std::string opcode;
    std::string detail;
    uint32_t stack_depth = 0;
};

struct FVioScriptJitStats {
    uint64_t compiled_functions = 0;
    uint64_t jit_executions = 0;
    uint64_t folded_constants = 0;
    uint64_t eliminated_dead_ops = 0;
    uint64_t fallback_executions = 0;
    uint64_t native_arm64_compiled = 0;
    uint64_t native_arm64_executions = 0;
    uint64_t native_arm64_bytes = 0;
};

struct FVioRegProgram;
struct FVioArm64JitBlock;

class VioScriptVM {
public:
    VioScriptVM();
    ~VioScriptVM();
    using NativeFunctionCallback = std::function<FVioScriptValue(UObject*, const std::vector<FVioScriptValue>&)>;
    using DispatcherCallback = std::function<void(UObject*, const std::string&, const std::vector<FVioScriptValue>&)>;
    using DynamicPropReadCallback = std::function<bool(UObject*, const std::string&, FVioScriptValue&)>;
    using DynamicPropWriteCallback = std::function<void(UObject*, const std::string&, const FVioScriptValue&)>;

    static VioScriptVM& Get();

    void RegisterNativeFunction(const std::string& Name, NativeFunctionCallback Callback);
    void SetDispatcherHandler(DispatcherCallback Handler) { DispatcherHandler_ = std::move(Handler); }
    using UbergraphCallback = std::function<bool(UObject*, const std::string&, const std::vector<FVioScriptValue>&, FVioScriptValue*)>;
    void SetUbergraphHandler(UbergraphCallback Handler) { UbergraphHandler_ = std::move(Handler); }
    using LibraryFunctionCallback = std::function<bool(UObject*, const std::string&, const std::string&, const std::vector<FVioScriptValue>&, FVioScriptValue*)>;
    void SetLibraryFunctionHandler(LibraryFunctionCallback Handler) { LibraryHandler_ = std::move(Handler); }
    void SetDynamicPropertyHandlers(DynamicPropReadCallback Reader, DynamicPropWriteCallback Writer) {
        DynamicPropReader_ = std::move(Reader);
        DynamicPropWriter_ = std::move(Writer);
    }
    void SetDynamicProperty(const Uuid7& ObjectId, const std::string& PropName, const FVioScriptValue& Value);
    bool GetDynamicProperty(const Uuid7& ObjectId, const std::string& PropName, FVioScriptValue& OutValue) const;
    std::unordered_map<std::string, FVioScriptValue> GetAllDynamicProperties(const Uuid7& ObjectId) const;
    void ClearDynamicProperties();
    bool HasNativeFunction(const std::string& Name) const { return NativeFunctions_.find(Name) != NativeFunctions_.end(); }
    size_t RegisteredNativeCount() const { return NativeFunctions_.size(); }
    bool CallNativeDirect(const std::string& Name, UObject* Context,
                          const std::vector<FVioScriptValue>& Args,
                          FVioScriptValue* OutReturn = nullptr) const {
        auto it = NativeFunctions_.find(Name);
        if (it == NativeFunctions_.end()) return false;
        FVioScriptValue rv = it->second(Context, Args);
        if (OutReturn) *OutReturn = std::move(rv);
        return true;
    }

    bool ExecuteFunction(UObject* Context,
                         const UFunction* Func,
                         FVioScriptValue* OutReturn = nullptr,
                         const std::vector<FVioScriptValue>& Args = {});

    bool ExecuteFunctionAtPC(UObject* Context,
                             const UFunction* Func,
                             uint32_t StartPC,
                             FVioScriptValue* OutReturn = nullptr,
                             const std::vector<FVioScriptValue>& Args = {});

    bool ExecuteFunctionByName(UObject* Context,
                               FName FunctionName,
                               FVioScriptValue* OutReturn = nullptr,
                               const std::vector<FVioScriptValue>& Args = {});

    static bool ReadProperty(const UObject* Context, const FProperty* Prop, FVioScriptValue& OutValue);
    static bool WriteProperty(UObject* Context, const FProperty* Prop, const FVioScriptValue& Value);

    void SetMaxInstructions(uint64_t MaxSteps) { MaxInstructions_ = MaxSteps; }
    uint64_t GetMaxInstructions() const { return MaxInstructions_; }
    const std::string& GetLastError() const { return LastError_; }
    void SetTolerantUnknownCalls(bool Enable) {
        if (Enable) {
            ++TolerantUnknownDepth_;
        } else if (TolerantUnknownDepth_ > 0) {
            --TolerantUnknownDepth_;
        }
        bTolerantUnknownCalls_ = (TolerantUnknownDepth_ > 0);
    }
    void SetTraceSink(std::vector<FVioVmTraceEntry>* Sink, uint32_t MaxSteps = 256) {
        TraceSink_ = Sink;
        TraceMaxSteps_ = MaxSteps;
    }
    void SetJitEnabled(bool Enable) { bJitEnabled_ = Enable; }
    bool IsJitEnabled() const { return bJitEnabled_; }
    void SetNativeJitEnabled(bool Enable) { bNativeJitEnabled_ = Enable; }
    bool IsNativeJitEnabled() const { return bNativeJitEnabled_; }
    FVioScriptJitStats GetJitStats() const { return JitStats_; }
    void ResetJitStats() { JitStats_ = FVioScriptJitStats{}; }

private:
    bool ExecuteFrame(FFrame& Frame, FVioScriptValue* OutReturn);
    static UClass* ResolveObjectClass(const UObject* Context);

    struct JitCacheEntry {
        uint64_t code_hash = 0;
        bool compilable = false;
        std::shared_ptr<FVioRegProgram> program;
        bool arm64_attempted = false;
        std::shared_ptr<FVioArm64JitBlock> arm64_block;
        bool arm64_double_attempted = false;
        std::shared_ptr<FVioArm64JitBlock> arm64_double_block;
    };

    std::unordered_map<std::string, NativeFunctionCallback> NativeFunctions_;
    DispatcherCallback DispatcherHandler_;
    UbergraphCallback UbergraphHandler_;
    LibraryFunctionCallback LibraryHandler_;
    DynamicPropReadCallback DynamicPropReader_;
    DynamicPropWriteCallback DynamicPropWriter_;
    mutable std::unordered_map<Uuid7, std::unordered_map<std::string, FVioScriptValue>> DynamicProperties_;
    std::unordered_map<const UFunction*, JitCacheEntry> JitCache_;
    FVioScriptJitStats JitStats_{};
    bool bJitEnabled_ = true;
    bool bNativeJitEnabled_ = false;
    uint64_t MaxInstructions_ = 1000000;
    int32 MaxCallDepth_ = 64;
    int32 ActiveCallDepth_ = 0;
    bool bTolerantUnknownCalls_ = false;
    int  TolerantUnknownDepth_ = 0;
    std::vector<FVioVmTraceEntry>* TraceSink_ = nullptr;
    uint32_t TraceMaxSteps_ = 256;
    std::string LastError_;
};

} // namespace ooovio
