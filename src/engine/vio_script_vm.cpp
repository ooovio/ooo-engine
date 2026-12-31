#include "ooovio/vio_script_vm.h"
#include "ooovio/vio_script_jit.h"
#include "ooovio/vio_script_arm64_jit.h"
#include "ue/Engine/VioScript.h"
#include "ue/Engine/World.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>

namespace ooovio {

// ============================================================================
// FVioScriptValue
// ============================================================================
bool FVioScriptValue::AsBool() const {
    switch (Type) {
        case EVioScriptValueType::Void:      return false;
        case EVioScriptValueType::Bool:      return std::get<bool>(Data);
        case EVioScriptValueType::Int64:     return std::get<int64_t>(Data) != 0;
        case EVioScriptValueType::Double:    return std::get<double>(Data) != 0.0;
        case EVioScriptValueType::String:    return !std::get<FString>(Data).IsEmpty();
        case EVioScriptValueType::Vector:    return !std::get<FVector>(Data).IsZero();
        case EVioScriptValueType::ObjectPtr: return std::get<UObject*>(Data) != nullptr;
        case EVioScriptValueType::Array: {
            auto p = std::get<ArrayPtr>(Data);
            return p && !p->empty();
        }
        case EVioScriptValueType::Map:
        case EVioScriptValueType::Struct: {
            auto p = std::get<MapPtr>(Data);
            return p && !p->empty();
        }
        case EVioScriptValueType::Set: {
            auto p = std::get<SetPtr>(Data);
            return p && !p->empty();
        }
    }
    return false;
}

int64_t FVioScriptValue::AsInt() const {
    switch (Type) {
        case EVioScriptValueType::Void:      return 0;
        case EVioScriptValueType::Bool:      return std::get<bool>(Data) ? 1 : 0;
        case EVioScriptValueType::Int64:     return std::get<int64_t>(Data);
        case EVioScriptValueType::Double:    return static_cast<int64_t>(std::get<double>(Data));
        case EVioScriptValueType::String:    return FCString::Atoi64(*std::get<FString>(Data));
        case EVioScriptValueType::Vector:    return 0;
        case EVioScriptValueType::ObjectPtr: return 0;
        case EVioScriptValueType::Array:     return static_cast<int64_t>(ArrayLen());
        case EVioScriptValueType::Map:
        case EVioScriptValueType::Struct: {
            auto p = std::get<MapPtr>(Data);
            return p ? static_cast<int64_t>(p->size()) : 0;
        }
        case EVioScriptValueType::Set: {
            auto p = std::get<SetPtr>(Data);
            return p ? static_cast<int64_t>(p->size()) : 0;
        }
    }
    return 0;
}

double FVioScriptValue::AsDouble() const {
    switch (Type) {
        case EVioScriptValueType::Void:      return 0.0;
        case EVioScriptValueType::Bool:      return std::get<bool>(Data) ? 1.0 : 0.0;
        case EVioScriptValueType::Int64:     return static_cast<double>(std::get<int64_t>(Data));
        case EVioScriptValueType::Double:    return std::get<double>(Data);
        case EVioScriptValueType::String:    return FCString::Atod(*std::get<FString>(Data));
        case EVioScriptValueType::Vector:    return std::get<FVector>(Data).Size();
        case EVioScriptValueType::ObjectPtr: return 0.0;
        case EVioScriptValueType::Array:     return static_cast<double>(ArrayLen());
        case EVioScriptValueType::Map:
        case EVioScriptValueType::Struct: {
            auto p = std::get<MapPtr>(Data);
            return p ? static_cast<double>(p->size()) : 0.0;
        }
        case EVioScriptValueType::Set: {
            auto p = std::get<SetPtr>(Data);
            return p ? static_cast<double>(p->size()) : 0.0;
        }
    }
    return 0.0;
}

FString FVioScriptValue::AsString() const {
    switch (Type) {
        case EVioScriptValueType::Void:      return FString();
        case EVioScriptValueType::Bool:      return FString(std::get<bool>(Data) ? "true" : "false");
        case EVioScriptValueType::Int64:     return FString(std::to_string(std::get<int64_t>(Data)));
        case EVioScriptValueType::Double:    return FString::SanitizeFloat(std::get<double>(Data));
        case EVioScriptValueType::String:    return std::get<FString>(Data);
        case EVioScriptValueType::Vector:    return std::get<FVector>(Data).ToString();
        case EVioScriptValueType::ObjectPtr: {
            UObject* Obj = std::get<UObject*>(Data);
            return Obj ? FString(Obj->GetObjectId().ToString()) : FString("null");
        }
        case EVioScriptValueType::Array:
            return FString("Array[" + std::to_string(ArrayLen()) + "]");
        case EVioScriptValueType::Map: {
            auto p = std::get<MapPtr>(Data);
            return FString("Map{" + std::to_string(p ? p->size() : 0u) + "}");
        }
        case EVioScriptValueType::Set: {
            auto p = std::get<SetPtr>(Data);
            return FString("Set{" + std::to_string(p ? p->size() : 0u) + "}");
        }
        case EVioScriptValueType::Struct: {
            auto p = std::get<MapPtr>(Data);
            return FString("Struct<" + StructTypeName + ">{" + std::to_string(p ? p->size() : 0u) + "}");
        }
    }
    return FString();
}

FVector FVioScriptValue::AsVector() const {
    if (Type == EVioScriptValueType::Vector) return std::get<FVector>(Data);
    return FVector::ZeroVector;
}

UObject* FVioScriptValue::AsObject() const {
    if (Type == EVioScriptValueType::ObjectPtr) return std::get<UObject*>(Data);
    return nullptr;
}

FVioScriptValue::ArrayPtr FVioScriptValue::AsArray() const {
    if (Type == EVioScriptValueType::Array) return std::get<ArrayPtr>(Data);
    return nullptr;
}

FVioScriptValue::MapPtr FVioScriptValue::AsMap() const {
    if (Type == EVioScriptValueType::Map || Type == EVioScriptValueType::Struct) return std::get<MapPtr>(Data);
    return nullptr;
}

FVioScriptValue::SetPtr FVioScriptValue::AsSet() const {
    if (Type == EVioScriptValueType::Set) return std::get<SetPtr>(Data);
    return nullptr;
}

void FVioScriptValue::ArrayPush(const FVioScriptValue& Item) {
    if (Type != EVioScriptValueType::Array) {
        Type = EVioScriptValueType::Array;
        Data = std::make_shared<std::vector<FVioScriptValue>>();
    }
    auto p = std::get<ArrayPtr>(Data);
    if (!p) {
        p = std::make_shared<std::vector<FVioScriptValue>>();
        Data = p;
    }
    p->push_back(Item);
}

size_t FVioScriptValue::ArrayLen() const {
    auto p = AsArray();
    return p ? p->size() : 0u;
}

void FVioScriptValue::MapSet(const std::string& Key, const FVioScriptValue& Value) {
    if (Type != EVioScriptValueType::Map && Type != EVioScriptValueType::Struct) {
        Type = EVioScriptValueType::Map;
        Data = std::make_shared<std::unordered_map<std::string, FVioScriptValue>>();
    }
    auto p = std::get<MapPtr>(Data);
    if (!p) {
        p = std::make_shared<std::unordered_map<std::string, FVioScriptValue>>();
        Data = p;
    }
    (*p)[Key] = Value;
}

bool FVioScriptValue::MapGet(const std::string& Key, FVioScriptValue& OutValue) const {
    auto p = AsMap();
    if (!p) return false;
    auto it = p->find(Key);
    if (it == p->end()) return false;
    OutValue = it->second;
    return true;
}

bool FVioScriptValue::MapRemove(const std::string& Key) {
    auto p = AsMap();
    if (!p) return false;
    return p->erase(Key) > 0;
}

void FVioScriptValue::SetAdd(const std::string& Key) {
    if (Type != EVioScriptValueType::Set) {
        Type = EVioScriptValueType::Set;
        Data = std::make_shared<std::unordered_set<std::string>>();
    }
    auto p = std::get<SetPtr>(Data);
    if (!p) {
        p = std::make_shared<std::unordered_set<std::string>>();
        Data = p;
    }
    p->insert(Key);
}

bool FVioScriptValue::SetContains(const std::string& Key) const {
    auto p = AsSet();
    return p && p->find(Key) != p->end();
}

void FVioScriptValue::StructSetField(const std::string& Field, const FVioScriptValue& Value) {
    if (Type != EVioScriptValueType::Struct) {
        Type = EVioScriptValueType::Struct;
        Data = std::make_shared<std::unordered_map<std::string, FVioScriptValue>>();
    }
    MapSet(Field, Value);
}

bool FVioScriptValue::StructGetField(const std::string& Field, FVioScriptValue& OutValue) const {
    if (Type != EVioScriptValueType::Struct) return false;
    return MapGet(Field, OutValue);
}

bool FVioScriptValue::operator==(const FVioScriptValue& Other) const {
    if (Type == Other.Type) {
        switch (Type) {
            case EVioScriptValueType::Void:      return true;
            case EVioScriptValueType::Bool:      return std::get<bool>(Data) == std::get<bool>(Other.Data);
            case EVioScriptValueType::Int64:     return std::get<int64_t>(Data) == std::get<int64_t>(Other.Data);
            case EVioScriptValueType::Double:    return std::get<double>(Data) == std::get<double>(Other.Data);
            case EVioScriptValueType::String:    return std::get<FString>(Data).Equals(std::get<FString>(Other.Data), ESearchCase::CaseSensitive);
            case EVioScriptValueType::Vector:    return std::get<FVector>(Data) == std::get<FVector>(Other.Data);
            case EVioScriptValueType::ObjectPtr: return std::get<UObject*>(Data) == std::get<UObject*>(Other.Data);
            case EVioScriptValueType::Array: {
                auto a = std::get<ArrayPtr>(Data), b = std::get<ArrayPtr>(Other.Data);
                if (!a || !b) return a == b;
                return *a == *b;
            }
            case EVioScriptValueType::Map: {
                auto a = std::get<MapPtr>(Data), b = std::get<MapPtr>(Other.Data);
                if (!a || !b) return a == b;
                return *a == *b;
            }
            case EVioScriptValueType::Set: {
                auto a = std::get<SetPtr>(Data), b = std::get<SetPtr>(Other.Data);
                if (!a || !b) return a == b;
                return *a == *b;
            }
            case EVioScriptValueType::Struct: {
                if (StructTypeName != Other.StructTypeName) return false;
                auto a = std::get<MapPtr>(Data), b = std::get<MapPtr>(Other.Data);
                if (!a || !b) return a == b;
                return *a == *b;
            }
        }
    }
    if (IsNumeric() && Other.IsNumeric()) {
        return AsDouble() == Other.AsDouble();
    }
    return false;
}

// ============================================================================
// FVioScriptBytecodeBuilder
// ============================================================================
void FVioScriptBytecodeBuilder::EmitByte(uint8 Value) {
    Code_.Add(Value);
}

void FVioScriptBytecodeBuilder::EmitToken(EExprToken Token) {
    EmitByte(static_cast<uint8>(Token));
}

void FVioScriptBytecodeBuilder::EmitU16(uint16_t Value) {
    EmitByte(static_cast<uint8>(Value & 0xFFu));
    EmitByte(static_cast<uint8>((Value >> 8) & 0xFFu));
}

void FVioScriptBytecodeBuilder::EmitU32(uint32_t Value) {
    EmitByte(static_cast<uint8>(Value & 0xFFu));
    EmitByte(static_cast<uint8>((Value >> 8) & 0xFFu));
    EmitByte(static_cast<uint8>((Value >> 16) & 0xFFu));
    EmitByte(static_cast<uint8>((Value >> 24) & 0xFFu));
}

void FVioScriptBytecodeBuilder::EmitI64(int64_t Value) {
    uint64_t Raw = 0;
    std::memcpy(&Raw, &Value, sizeof(Raw));
    for (int i = 0; i < 8; ++i) {
        EmitByte(static_cast<uint8>((Raw >> (i * 8)) & 0xFFu));
    }
}

void FVioScriptBytecodeBuilder::EmitF32(float Value) {
    uint32_t Raw = 0;
    std::memcpy(&Raw, &Value, sizeof(Raw));
    EmitU32(Raw);
}

void FVioScriptBytecodeBuilder::EmitF64(double Value) {
    uint64_t Raw = 0;
    std::memcpy(&Raw, &Value, sizeof(Raw));
    for (int i = 0; i < 8; ++i) {
        EmitByte(static_cast<uint8>((Raw >> (i * 8)) & 0xFFu));
    }
}

void FVioScriptBytecodeBuilder::EmitUtf8String(const std::string& Str) {
    EmitU32(static_cast<uint32_t>(Str.size()));
    for (char C : Str) {
        EmitByte(static_cast<uint8>(C));
    }
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitIntConst(int64_t Value) {
    EmitToken(EExprToken::EX_IntConst);
    EmitI64(Value);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitFloatConst(float Value) {
    EmitToken(EExprToken::EX_FloatConst);
    EmitF32(Value);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitDoubleConst(double Value) {
    EmitToken(EExprToken::EX_DoubleConst);
    EmitF64(Value);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitStringConst(const FString& Value) {
    EmitToken(EExprToken::EX_StringConst);
    EmitUtf8String(Value.Std());
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitStringConst(const char* Value) {
    EmitToken(EExprToken::EX_StringConst);
    EmitUtf8String(Value ? std::string(Value) : std::string());
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitVectorConst(const FVector& Value) {
    EmitToken(EExprToken::EX_VectorConst);
    EmitF64(Value.X);
    EmitF64(Value.Y);
    EmitF64(Value.Z);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitBool(bool Value) {
    EmitToken(Value ? EExprToken::EX_BoolTrue : EExprToken::EX_BoolFalse);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitLoadLocal(uint16_t Slot) {
    EmitToken(EExprToken::EX_LocalVariable);
    EmitU16(Slot);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitStoreLocal(uint16_t Slot) {
    EmitToken(EExprToken::EX_Let);
    EmitToken(EExprToken::EX_LocalVariable);
    EmitU16(Slot);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitLoadProp(FName PropName) {
    EmitToken(EExprToken::EX_InstanceVariable);
    EmitUtf8String(PropName.ToString().Std());
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitLoadProp(const char* PropName) {
    EmitToken(EExprToken::EX_InstanceVariable);
    EmitUtf8String(PropName ? std::string(PropName) : std::string());
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitStoreProp(FName PropName) {
    EmitToken(EExprToken::EX_Let);
    EmitToken(EExprToken::EX_InstanceVariable);
    EmitUtf8String(PropName.ToString().Std());
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitStoreProp(const char* PropName) {
    EmitToken(EExprToken::EX_Let);
    EmitToken(EExprToken::EX_InstanceVariable);
    EmitUtf8String(PropName ? std::string(PropName) : std::string());
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitAdd() {
    EmitToken(EExprToken::EX_Add);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitSub() {
    EmitToken(EExprToken::EX_Sub);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMul() {
    EmitToken(EExprToken::EX_Mul);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitDiv() {
    EmitToken(EExprToken::EX_Div);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitLess() {
    EmitToken(EExprToken::EX_Less);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitGreater() {
    EmitToken(EExprToken::EX_Greater);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitEqual() {
    EmitToken(EExprToken::EX_Equal);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitNot() {
    EmitToken(EExprToken::EX_Not);
    return *this;
}

uint32_t FVioScriptBytecodeBuilder::EmitJump(uint32_t TargetOffset) {
    EmitToken(EExprToken::EX_Jump);
    uint32_t PatchOffset = CurrentOffset();
    EmitU32(TargetOffset);
    return PatchOffset;
}

uint32_t FVioScriptBytecodeBuilder::EmitJumpIfNot(uint32_t TargetOffset) {
    EmitToken(EExprToken::EX_JumpIfNot);
    uint32_t PatchOffset = CurrentOffset();
    EmitU32(TargetOffset);
    return PatchOffset;
}

uint32_t FVioScriptBytecodeBuilder::EmitPushExecFlow(uint32_t TargetOffset) {
    EmitToken(EExprToken::EX_PushExecFlow);
    uint32_t PatchOffset = CurrentOffset();
    EmitU32(TargetOffset);
    return PatchOffset;
}

void FVioScriptBytecodeBuilder::PatchJump(uint32_t PatchOffset) {
    PatchJump(PatchOffset, CurrentOffset());
}

void FVioScriptBytecodeBuilder::PatchJump(uint32_t PatchOffset, uint32_t TargetOffset) {
    if (PatchOffset + 4 > static_cast<uint32_t>(Code_.Num())) return;
    Code_[static_cast<int32>(PatchOffset + 0)] = static_cast<uint8>(TargetOffset & 0xFFu);
    Code_[static_cast<int32>(PatchOffset + 1)] = static_cast<uint8>((TargetOffset >> 8) & 0xFFu);
    Code_[static_cast<int32>(PatchOffset + 2)] = static_cast<uint8>((TargetOffset >> 16) & 0xFFu);
    Code_[static_cast<int32>(PatchOffset + 3)] = static_cast<uint8>((TargetOffset >> 24) & 0xFFu);
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitPopExecFlow() {
    EmitToken(EExprToken::EX_PopExecFlow);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitPopExecFlowIfNot() {
    EmitToken(EExprToken::EX_PopExecFlowIfNot);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitComputedJump() {
    EmitToken(EExprToken::EX_ComputedJump);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitSelf() {
    EmitToken(EExprToken::EX_Self);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitPushContext() {
    EmitToken(EExprToken::EX_PushContext);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitPopContext() {
    EmitToken(EExprToken::EX_PopContext);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitDynamicCast(const char* ClassName) {
    return EmitDynamicCast(ClassName ? std::string(ClassName) : std::string());
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitDynamicCast(const std::string& ClassName) {
    EmitToken(EExprToken::EX_DynamicCast);
    EmitUtf8String(ClassName);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMakeArray(uint16_t Count) {
    EmitToken(EExprToken::EX_MakeArray);
    EmitU16(Count);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitArrayGet() {
    EmitToken(EExprToken::EX_ArrayGet);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMakeStruct(const char* StructName, uint16_t FieldCount) {
    return EmitMakeStruct(StructName ? std::string(StructName) : std::string(), FieldCount);
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMakeStruct(const std::string& StructName, uint16_t FieldCount) {
    EmitToken(EExprToken::EX_MakeStruct);
    EmitUtf8String(StructName);
    EmitU16(FieldCount);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitStructGetField(const char* FieldName) {
    return EmitStructGetField(FieldName ? std::string(FieldName) : std::string());
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitStructGetField(const std::string& FieldName) {
    EmitToken(EExprToken::EX_StructGetField);
    EmitUtf8String(FieldName);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitBroadcastDispatcher(const char* DispatcherName, uint8_t ArgCount) {
    return EmitBroadcastDispatcher(DispatcherName ? std::string(DispatcherName) : std::string(), ArgCount);
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitBroadcastDispatcher(const std::string& DispatcherName, uint8_t ArgCount) {
    EmitToken(EExprToken::EX_BroadcastDispatcher);
    EmitUtf8String(DispatcherName);
    EmitByte(ArgCount);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitArrayAdd() { EmitToken(EExprToken::EX_ArrayAdd); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitArrayRemove() { EmitToken(EExprToken::EX_ArrayRemove); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitArrayClear() { EmitToken(EExprToken::EX_ArrayClear); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitArrayFind() { EmitToken(EExprToken::EX_ArrayFind); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitArrayLength() { EmitToken(EExprToken::EX_ArrayLength); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMakeMap(uint16_t PairCount) {
    EmitToken(EExprToken::EX_MakeMap);
    EmitU16(PairCount);
    return *this;
}
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMapAdd() { EmitToken(EExprToken::EX_MapAdd); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMapFind() { EmitToken(EExprToken::EX_MapFind); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMapRemove() { EmitToken(EExprToken::EX_MapRemove); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMakeSet(uint16_t Count) {
    EmitToken(EExprToken::EX_MakeSet);
    EmitU16(Count);
    return *this;
}
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitSetAdd() { EmitToken(EExprToken::EX_SetAdd); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitSetContains() { EmitToken(EExprToken::EX_SetContains); return *this; }
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitStructSetField(const std::string& FieldName) {
    EmitToken(EExprToken::EX_StructSetField);
    EmitUtf8String(FieldName);
    return *this;
}
FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitMetaCast(const std::string& ClassName) {
    EmitToken(EExprToken::EX_MetaCast);
    EmitUtf8String(ClassName);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitCallNative(FName FuncName, uint8_t ArgCount) {
    EmitToken(EExprToken::EX_CallNative);
    EmitUtf8String(FuncName.ToString().Std());
    EmitByte(ArgCount);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitCallNative(const char* FuncName, uint8_t ArgCount) {
    EmitToken(EExprToken::EX_CallNative);
    EmitUtf8String(FuncName ? std::string(FuncName) : std::string());
    EmitByte(ArgCount);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitCallScript(FName FuncName, uint8_t ArgCount) {
    EmitToken(EExprToken::EX_CallScript);
    EmitUtf8String(FuncName.ToString().Std());
    EmitByte(ArgCount);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitCallScript(const char* FuncName, uint8_t ArgCount) {
    EmitToken(EExprToken::EX_CallScript);
    EmitUtf8String(FuncName ? std::string(FuncName) : std::string());
    EmitByte(ArgCount);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitSetActorLocation() {
    EmitToken(EExprToken::EX_SetActorLocation);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitReturn() {
    EmitToken(EExprToken::EX_Return);
    return *this;
}

FVioScriptBytecodeBuilder& FVioScriptBytecodeBuilder::EmitEnd() {
    EmitToken(EExprToken::EX_EndOfScript);
    return *this;
}

TArray<uint8> FVioScriptBytecodeBuilder::Build() const {
    return Code_;
}

// ============================================================================
// VioScriptVM
// ============================================================================
namespace {

bool ReadU8(FFrame& Frame, uint8& Out) {
    if (Frame.IP + 1 > Frame.CodeSize) return false;
    Out = Frame.Code[Frame.IP++];
    return true;
}

bool ReadU16(FFrame& Frame, uint16_t& Out) {
    if (Frame.IP + 2 > Frame.CodeSize) return false;
    Out = static_cast<uint16_t>(Frame.Code[Frame.IP]) |
          (static_cast<uint16_t>(Frame.Code[Frame.IP + 1]) << 8);
    Frame.IP += 2;
    return true;
}

bool ReadU32(FFrame& Frame, uint32_t& Out) {
    if (Frame.IP + 4 > Frame.CodeSize) return false;
    Out = static_cast<uint32_t>(Frame.Code[Frame.IP]) |
          (static_cast<uint32_t>(Frame.Code[Frame.IP + 1]) << 8) |
          (static_cast<uint32_t>(Frame.Code[Frame.IP + 2]) << 16) |
          (static_cast<uint32_t>(Frame.Code[Frame.IP + 3]) << 24);
    Frame.IP += 4;
    return true;
}

bool ReadI64(FFrame& Frame, int64_t& Out) {
    if (Frame.IP + 8 > Frame.CodeSize) return false;
    uint64_t Raw = 0;
    for (int i = 0; i < 8; ++i) {
        Raw |= static_cast<uint64_t>(Frame.Code[Frame.IP + static_cast<size_t>(i)]) << (i * 8);
    }
    Frame.IP += 8;
    std::memcpy(&Out, &Raw, sizeof(Out));
    return true;
}

bool ReadF32(FFrame& Frame, float& Out) {
    uint32_t Raw = 0;
    if (!ReadU32(Frame, Raw)) return false;
    std::memcpy(&Out, &Raw, sizeof(Out));
    return true;
}

bool ReadF64(FFrame& Frame, double& Out) {
    if (Frame.IP + 8 > Frame.CodeSize) return false;
    uint64_t Raw = 0;
    for (int i = 0; i < 8; ++i) {
        Raw |= static_cast<uint64_t>(Frame.Code[Frame.IP + static_cast<size_t>(i)]) << (i * 8);
    }
    Frame.IP += 8;
    std::memcpy(&Out, &Raw, sizeof(Out));
    return true;
}

bool ReadUtf8String(FFrame& Frame, std::string& Out) {
    uint32_t Len = 0;
    if (!ReadU32(Frame, Len)) return false;
    if (Frame.IP + Len > Frame.CodeSize) return false;
    Out.assign(reinterpret_cast<const char*>(Frame.Code + Frame.IP), Len);
    Frame.IP += Len;
    return true;
}

bool PopValue(FFrame& Frame, FVioScriptValue& Out) {
    if (Frame.Stack.empty()) return false;
    Out = std::move(Frame.Stack.back());
    Frame.Stack.pop_back();
    return true;
}

} // namespace

VioScriptVM::VioScriptVM()
    : bNativeJitEnabled_(FVioArm64JitCompiler::IsSupportedOnHost()) {}

VioScriptVM::~VioScriptVM() = default;

VioScriptVM& VioScriptVM::Get() {
    static VioScriptVM Instance;
    return Instance;
}

void VioScriptVM::RegisterNativeFunction(const std::string& Name, NativeFunctionCallback Callback) {
    NativeFunctions_[Name] = std::move(Callback);
}

void VioScriptVM::SetDynamicProperty(const Uuid7& ObjectId, const std::string& PropName, const FVioScriptValue& Value) {
    if (!ObjectId.IsValid() || PropName.empty()) return;
    DynamicProperties_[ObjectId][PropName] = Value;
}

bool VioScriptVM::GetDynamicProperty(const Uuid7& ObjectId, const std::string& PropName, FVioScriptValue& OutValue) const {
    if (!ObjectId.IsValid() || PropName.empty()) return false;
    auto oit = DynamicProperties_.find(ObjectId);
    if (oit == DynamicProperties_.end()) return false;
    auto pit = oit->second.find(PropName);
    if (pit == oit->second.end()) return false;
    OutValue = pit->second;
    return true;
}

std::unordered_map<std::string, FVioScriptValue> VioScriptVM::GetAllDynamicProperties(const Uuid7& ObjectId) const {
    auto oit = DynamicProperties_.find(ObjectId);
    if (oit == DynamicProperties_.end()) return {};
    return oit->second;
}

void VioScriptVM::ClearDynamicProperties() {
    DynamicProperties_.clear();
}

UClass* VioScriptVM::ResolveObjectClass(const UObject* Context) {
    if (!Context) return nullptr;
    return Context->ObjectClass ? Context->ObjectClass : Context->GetClass();
}

bool VioScriptVM::ReadProperty(const UObject* Context, const FProperty* Prop, FVioScriptValue& OutValue) {
    if (!Context || !Prop) return false;
    const void* Ptr = Prop->ContainerPtrToValuePtr(Context);
    switch (Prop->Type) {
        case EPropertyType::Bool:
            OutValue = FVioScriptValue::MakeBool(*static_cast<const bool*>(Ptr));
            return true;
        case EPropertyType::Int32:
            OutValue = FVioScriptValue::MakeInt(static_cast<int64_t>(*static_cast<const int32*>(Ptr)));
            return true;
        case EPropertyType::Int64:
            OutValue = FVioScriptValue::MakeInt(*static_cast<const int64*>(Ptr));
            return true;
        case EPropertyType::Float:
            OutValue = FVioScriptValue::MakeDouble(static_cast<double>(*static_cast<const float*>(Ptr)));
            return true;
        case EPropertyType::Double:
            OutValue = FVioScriptValue::MakeDouble(*static_cast<const double*>(Ptr));
            return true;
        case EPropertyType::FString:
            OutValue = FVioScriptValue::MakeString(*static_cast<const FString*>(Ptr));
            return true;
        case EPropertyType::FName:
            OutValue = FVioScriptValue::MakeString(static_cast<const FName*>(Ptr)->ToString());
            return true;
        case EPropertyType::FVector:
            OutValue = FVioScriptValue::MakeVector(*static_cast<const FVector*>(Ptr));
            return true;
        case EPropertyType::ObjectPtr:
            OutValue = FVioScriptValue::MakeObject(*static_cast<UObject* const*>(Ptr));
            return true;
        default:
            return false;
    }
}

bool VioScriptVM::WriteProperty(UObject* Context, const FProperty* Prop, const FVioScriptValue& Value) {
    if (!Context || !Prop) return false;
    void* Ptr = Prop->ContainerPtrToValuePtr(Context);
    switch (Prop->Type) {
        case EPropertyType::Bool:
            *static_cast<bool*>(Ptr) = Value.AsBool();
            return true;
        case EPropertyType::Int32:
            *static_cast<int32*>(Ptr) = static_cast<int32>(Value.AsInt());
            return true;
        case EPropertyType::Int64:
            *static_cast<int64*>(Ptr) = Value.AsInt();
            return true;
        case EPropertyType::Float:
            *static_cast<float*>(Ptr) = static_cast<float>(Value.AsDouble());
            return true;
        case EPropertyType::Double:
            *static_cast<double*>(Ptr) = Value.AsDouble();
            return true;
        case EPropertyType::FString:
            *static_cast<FString*>(Ptr) = Value.AsString();
            return true;
        case EPropertyType::FName:
            *static_cast<FName*>(Ptr) = FName(Value.AsString());
            return true;
        case EPropertyType::FVector:
            *static_cast<FVector*>(Ptr) = Value.AsVector();
            return true;
        case EPropertyType::ObjectPtr:
            *static_cast<UObject**>(Ptr) = Value.AsObject();
            return true;
        default:
            return false;
    }
}

bool VioScriptVM::ExecuteFunction(UObject* Context,
                                  const UFunction* Func,
                                  FVioScriptValue* OutReturn,
                                  const std::vector<FVioScriptValue>& Args) {
    return ExecuteFunctionAtPC(Context, Func, 0u, OutReturn, Args);
}

bool VioScriptVM::ExecuteFunctionAtPC(UObject* Context,
                                      const UFunction* Func,
                                      uint32_t StartPC,
                                      FVioScriptValue* OutReturn,
                                      const std::vector<FVioScriptValue>& Args) {
    LastError_.clear();
    if (OutReturn) *OutReturn = FVioScriptValue::Void();
    if (!Func) {
        LastError_ = "Null UFunction";
        return false;
    }

    // Native-only UFunction fallback
    if (Func->Script.IsEmpty() && Func->NativeFunc) {
        FVioScriptNativeParams Params;
        Params.Args = Args;
        Func->NativeFunc(Context, &Params);
        if (OutReturn) *OutReturn = std::move(Params.ReturnValue);
        return true;
    }

    if (Func->Script.IsEmpty()) {
        return true;
    }

    // Wave 5 Track 7 + Wave 6 Track 4: Register-Based Optimizing JIT & Native Apple Silicon ARM64 JIT
    if (bJitEnabled_ && StartPC == 0u && TraceSink_ == nullptr) {
        const uint8_t* code_ptr = Func->Script.GetData();
        const size_t code_sz = static_cast<size_t>(Func->Script.Num());
        const uint64_t chash = FVioScriptOptimizer::HashBytecode(code_ptr, code_sz);
        auto& entry = JitCache_[Func];
        if (entry.code_hash != chash) {
            entry.code_hash = chash;
            entry.arm64_attempted = false;
            entry.arm64_block.reset();
            entry.arm64_double_attempted = false;
            entry.arm64_double_block.reset();
            auto prog = std::make_shared<FVioRegProgram>();
            if (FVioScriptOptimizer::CompileToRegisters(code_ptr, code_sz, *prog)) {
                entry.compilable = true;
                entry.program = std::move(prog);
                JitStats_.compiled_functions++;
                JitStats_.folded_constants += entry.program->folded_constants;
                JitStats_.eliminated_dead_ops += entry.program->eliminated_dead_ops;
            } else {
                entry.compilable = false;
                entry.program.reset();
            }
        }
        if (entry.compilable && entry.program) {
            // Wave 6 Track 4: Native Apple Silicon ARM64 machine-code execution fast-path
            if (bNativeJitEnabled_ && FVioArm64JitCompiler::IsSupportedOnHost()) {
                bool all_args_numeric = true;
                bool any_double_arg = false;
                for (const auto& arg : Args) {
                    if (arg.IsDouble()) {
                        any_double_arg = true;
                    } else if (!arg.IsInt() && !arg.IsBool()) {
                        all_args_numeric = false;
                        break;
                    }
                }

                if (all_args_numeric && FVioArm64JitCompiler::IsPureNumericProgram(*entry.program)) {
                    if (!entry.arm64_attempted) {
                        entry.arm64_attempted = true;
                        std::string jit_err;
                        entry.arm64_block = FVioArm64JitCompiler::Compile(*entry.program, &jit_err);
                        if (entry.arm64_block) {
                            JitStats_.native_arm64_compiled++;
                            JitStats_.native_arm64_bytes += entry.arm64_block->code_bytes;
                        }
                    }

                    std::shared_ptr<FVioArm64JitBlock> active_block = entry.arm64_block;
                    if (active_block && !active_block->is_double_mode && any_double_arg) {
                        if (!entry.arm64_double_attempted) {
                            entry.arm64_double_attempted = true;
                            std::string jit_err;
                            entry.arm64_double_block = FVioArm64JitCompiler::CompileForMode(*entry.program, true, &jit_err);
                            if (entry.arm64_double_block) {
                                JitStats_.native_arm64_compiled++;
                                JitStats_.native_arm64_bytes += entry.arm64_double_block->code_bytes;
                            }
                        }
                        active_block = entry.arm64_double_block;
                    }

                    if (active_block &&
                        active_block->return_kind != EVioArm64ReturnKind::Mixed &&
                        !active_block->has_int_div_in_double_mode) {
                        const size_t nregs = std::max<size_t>(active_block->num_regs, std::max<size_t>(Args.size(), 1u));
                        int64_t status = -1;
                        if (!active_block->is_double_mode) {
                            std::array<int64_t, 64> stack_regs{};
                            std::vector<int64_t> heap_regs;
                            int64_t* regs = stack_regs.data();
                            if (nregs > stack_regs.size()) {
                                heap_regs.assign(nregs, 0);
                                regs = heap_regs.data();
                            }
                            for (size_t i = 0; i < Args.size(); ++i) {
                                regs[i] = Args[i].AsInt();
                            }
                            int64_t res_i64 = 0;
                            const bool ok = FVioArm64JitCompiler::ExecuteInt64(
                                *active_block, regs, nregs, static_cast<int64_t>(MaxInstructions_), res_i64, status);
                            if (ok) {
                                JitStats_.jit_executions++;
                                JitStats_.native_arm64_executions++;
                                if (OutReturn) {
                                    switch (active_block->return_kind) {
                                        case EVioArm64ReturnKind::Void:
                                            *OutReturn = FVioScriptValue::Void();
                                            break;
                                        case EVioArm64ReturnKind::Bool:
                                            *OutReturn = FVioScriptValue::MakeBool(res_i64 != 0);
                                            break;
                                        default:
                                            *OutReturn = FVioScriptValue::MakeInt(res_i64);
                                            break;
                                    }
                                }
                                return true;
                            }
                            if (status == FVioArm64JitCompiler::kStatusTimeout) {
                                LastError_ = "VioScript ARM64 JIT instruction limit exceeded";
                                return false;
                            }
                            if (status == FVioArm64JitCompiler::kStatusDivByZero) {
                                LastError_ = "Integer division by zero in EX_Div";
                                return false;
                            }
                        } else {
                            std::array<double, 64> stack_regs{};
                            std::vector<double> heap_regs;
                            double* regs = stack_regs.data();
                            if (nregs > stack_regs.size()) {
                                heap_regs.assign(nregs, 0.0);
                                regs = heap_regs.data();
                            }
                            for (size_t i = 0; i < Args.size(); ++i) {
                                regs[i] = Args[i].AsDouble();
                            }
                            double res_f64 = 0.0;
                            const bool ok = FVioArm64JitCompiler::ExecuteDouble(
                                *active_block, regs, nregs, static_cast<int64_t>(MaxInstructions_), res_f64, status);
                            if (ok) {
                                JitStats_.jit_executions++;
                                JitStats_.native_arm64_executions++;
                                if (OutReturn) {
                                    switch (active_block->return_kind) {
                                        case EVioArm64ReturnKind::Void:
                                            *OutReturn = FVioScriptValue::Void();
                                            break;
                                        case EVioArm64ReturnKind::Bool:
                                            *OutReturn = FVioScriptValue::MakeBool(res_f64 != 0.0);
                                            break;
                                        default:
                                            *OutReturn = FVioScriptValue::MakeDouble(res_f64);
                                            break;
                                    }
                                }
                                return true;
                            }
                            if (status == FVioArm64JitCompiler::kStatusTimeout) {
                                LastError_ = "VioScript ARM64 JIT instruction limit exceeded";
                                return false;
                            }
                            if (status == FVioArm64JitCompiler::kStatusDivByZero) {
                                LastError_ = "Division by zero in EX_Div";
                                return false;
                            }
                        }
                    }
                }
            }

            JitStats_.jit_executions++;
            return FVioScriptOptimizer::Execute(*entry.program, Args, OutReturn, MaxInstructions_, &LastError_);
        }
        JitStats_.fallback_executions++;
    }

    if (ActiveCallDepth_ >= MaxCallDepth_) {
        LastError_ = "Maximum VioScript call depth exceeded";
        return false;
    }
    struct DepthGuard {
        int32& depth;
        explicit DepthGuard(int32& d) : depth(d) { ++depth; }
        ~DepthGuard() { --depth; }
    } guard(ActiveCallDepth_);

    FFrame Frame;
    Frame.FrameId = Uuid7::New();
    Frame.Context = Context;
    Frame.Function = Func;
    Frame.Code = Func->Script.GetData();
    Frame.CodeSize = static_cast<size_t>(Func->Script.Num());
    Frame.IP = (StartPC < Frame.CodeSize) ? static_cast<size_t>(StartPC) : 0u;
    Frame.Locals = Args;
    Frame.Depth = ActiveCallDepth_ - 1;
    bool ok = ExecuteFrame(Frame, OutReturn);
    // Support UE5 Kismet out-parameter functions (e.g., BlueprintFunctionLibrary):
    // if return value is Void and the last input arg was Void(), surface the last written local (output pin).
    if (ok && OutReturn && OutReturn->IsVoid() && !Args.empty() && Args.back().IsVoid()) {
        if (!Frame.LastLocalWritten.IsVoid()) {
            *OutReturn = Frame.LastLocalWritten;
        } else if (Frame.Locals.size() >= Args.size() && !Frame.Locals[Args.size() - 1u].IsVoid()) {
            *OutReturn = Frame.Locals[Args.size() - 1u];
        }
    }
    return ok;
}

bool VioScriptVM::ExecuteFunctionByName(UObject* Context,
                                        FName FunctionName,
                                        FVioScriptValue* OutReturn,
                                        const std::vector<FVioScriptValue>& Args) {
    LastError_.clear();
    UClass* Cls = ResolveObjectClass(Context);
    if (!Cls) {
        LastError_ = "Null context or UClass";
        return false;
    }
    const UFunction* Func = Cls->FindFunctionByName(FunctionName);
    if (!Func) {
        LastError_ = "Function not found: " + FunctionName.ToString().Std();
        return false;
    }
    return ExecuteFunction(Context, Func, OutReturn, Args);
}

bool VioScriptVM::ExecuteFrame(FFrame& Frame, FVioScriptValue* OutReturn) {
    if (Frame.Depth > MaxCallDepth_) {
        LastError_ = "Maximum VioScript call depth exceeded";
        return false;
    }

    uint64_t Steps = 0;
    while (Frame.IP < Frame.CodeSize) {
        if (++Steps > MaxInstructions_) {
            LastError_ = "VioScript VM instruction limit exceeded";
            return false;
        }

        const uint32_t InstPC = static_cast<uint32_t>(Frame.IP);
        uint8 RawOp = 0;
        if (!ReadU8(Frame, RawOp)) {
            LastError_ = "Unexpected end of bytecode";
            return false;
        }
        auto Op = static_cast<EExprToken>(RawOp);
        if (TraceSink_ && TraceSink_->size() < TraceMaxSteps_) {
            FVioVmTraceEntry te;
            te.step = static_cast<uint32_t>(Steps);
            te.pc = InstPC;
            char hexbuf[8];
            std::snprintf(hexbuf, sizeof(hexbuf), "0x%02X", static_cast<unsigned>(RawOp));
            te.opcode = hexbuf;
            te.stack_depth = static_cast<uint32_t>(Frame.Stack.size());
            TraceSink_->push_back(std::move(te));
        }

        switch (Op) {
            case EExprToken::EX_EndOfScript:
                return true;

            case EExprToken::EX_Return: {
                if (OutReturn) {
                    if (!Frame.Stack.empty()) {
                        *OutReturn = std::move(Frame.Stack.back());
                        Frame.Stack.pop_back();
                    } else if (!Frame.LastLocalWritten.IsVoid()) {
                        *OutReturn = Frame.LastLocalWritten;
                    } else {
                        *OutReturn = FVioScriptValue::Void();
                    }
                }
                return true;
            }

            case EExprToken::EX_Jump: {
                uint32_t Target = 0;
                if (!ReadU32(Frame, Target) || Target > Frame.CodeSize) {
                    LastError_ = "Invalid EX_Jump target";
                    return false;
                }
                Frame.IP = Target;
                break;
            }

            case EExprToken::EX_JumpIfNot: {
                uint32_t Target = 0;
                if (!ReadU32(Frame, Target) || Target > Frame.CodeSize) {
                    LastError_ = "Invalid EX_JumpIfNot target";
                    return false;
                }
                FVioScriptValue Cond;
                if (!PopValue(Frame, Cond)) {
                    LastError_ = "Stack underflow on EX_JumpIfNot";
                    return false;
                }
                if (!Cond.AsBool()) {
                    Frame.IP = Target;
                }
                break;
            }

            case EExprToken::EX_Let: {
                uint8 TargetKind = 0;
                if (!ReadU8(Frame, TargetKind)) {
                    LastError_ = "Truncated EX_Let target";
                    return false;
                }
                FVioScriptValue Val;
                if (!PopValue(Frame, Val)) {
                    if (bTolerantUnknownCalls_) {
                        Val = FVioScriptValue::Void();
                    } else {
                        LastError_ = "Stack underflow on EX_Let";
                        return false;
                    }
                }
                auto Kind = static_cast<EExprToken>(TargetKind);
                if (Kind == EExprToken::EX_LocalVariable) {
                    uint16_t Slot = 0;
                    if (!ReadU16(Frame, Slot)) {
                        LastError_ = "Truncated EX_Let local slot";
                        return false;
                    }
                    if (Slot >= Frame.Locals.size()) {
                        Frame.Locals.resize(static_cast<size_t>(Slot) + 1);
                    }
                    Frame.LastLocalWritten = Val;
                    Frame.Locals[Slot] = std::move(Val);
                } else if (Kind == EExprToken::EX_InstanceVariable) {
                    std::string PropName;
                    if (!ReadUtf8String(Frame, PropName)) {
                        LastError_ = "Truncated EX_Let property name";
                        return false;
                    }
                    UClass* Cls = ResolveObjectClass(Frame.Context);
                    const FProperty* Prop = Cls ? Cls->FindPropertyByName(FName(PropName.c_str())) : nullptr;
                    if (Prop && WriteProperty(Frame.Context, Prop, Val)) {
                        break;
                    }
                    if (Frame.Context && Frame.Context->ObjectId.IsValid()) {
                        DynamicProperties_[Frame.Context->ObjectId][PropName] = Val;
                        if (DynamicPropWriter_) DynamicPropWriter_(Frame.Context, PropName, Val);
                        break;
                    }
                    if (bTolerantUnknownCalls_) break;
                    LastError_ = "Failed to write UObject property: " + PropName;
                    return false;
                } else {
                    LastError_ = "Unsupported EX_Let destination token";
                    return false;
                }
                break;
            }

            case EExprToken::EX_LocalVariable: {
                uint16_t Slot = 0;
                if (!ReadU16(Frame, Slot)) {
                    LastError_ = "Truncated EX_LocalVariable slot";
                    return false;
                }
                while (!Frame.PushedLocalSlots.empty() && Frame.PushedLocalSlots.back().first >= Frame.Stack.size()) {
                    Frame.PushedLocalSlots.pop_back();
                }
                const size_t push_idx = Frame.Stack.size();
                if (Slot < Frame.Locals.size()) {
                    Frame.Stack.push_back(Frame.Locals[Slot]);
                } else {
                    Frame.Stack.push_back(FVioScriptValue::Void());
                }
                Frame.PushedLocalSlots.emplace_back(push_idx, Slot);
                break;
            }

            case EExprToken::EX_InstanceVariable: {
                std::string PropName;
                if (!ReadUtf8String(Frame, PropName)) {
                    LastError_ = "Truncated EX_InstanceVariable name";
                    return false;
                }
                while (!Frame.PushedPropNames.empty() && Frame.PushedPropNames.back().first >= Frame.Stack.size()) {
                    Frame.PushedPropNames.pop_back();
                }
                const size_t push_idx = Frame.Stack.size();
                UClass* Cls = ResolveObjectClass(Frame.Context);
                const FProperty* Prop = Cls ? Cls->FindPropertyByName(FName(PropName.c_str())) : nullptr;
                FVioScriptValue Val;
                if (Prop && ReadProperty(Frame.Context, Prop, Val)) {
                    Frame.Stack.push_back(std::move(Val));
                    Frame.PushedPropNames.emplace_back(push_idx, PropName);
                    break;
                }
                if (Frame.Context && Frame.Context->ObjectId.IsValid() &&
                    GetDynamicProperty(Frame.Context->ObjectId, PropName, Val)) {
                    Frame.Stack.push_back(std::move(Val));
                    Frame.PushedPropNames.emplace_back(push_idx, PropName);
                    break;
                }
                if (Frame.Context && DynamicPropReader_ && DynamicPropReader_(Frame.Context, PropName, Val)) {
                    Frame.Stack.push_back(std::move(Val));
                    Frame.PushedPropNames.emplace_back(push_idx, PropName);
                    break;
                }
                if (bTolerantUnknownCalls_) {
                    Frame.Stack.push_back(FVioScriptValue::Void());
                    Frame.PushedPropNames.emplace_back(push_idx, PropName);
                    break;
                }
                LastError_ = "Failed to read UObject property: " + PropName;
                return false;
            }

            case EExprToken::EX_IntConst: {
                int64_t V = 0;
                if (!ReadI64(Frame, V)) {
                    LastError_ = "Truncated EX_IntConst";
                    return false;
                }
                Frame.Stack.push_back(FVioScriptValue::MakeInt(V));
                break;
            }

            case EExprToken::EX_FloatConst: {
                float V = 0.f;
                if (!ReadF32(Frame, V)) {
                    LastError_ = "Truncated EX_FloatConst";
                    return false;
                }
                Frame.Stack.push_back(FVioScriptValue::MakeDouble(static_cast<double>(V)));
                break;
            }

            case EExprToken::EX_DoubleConst: {
                double V = 0.0;
                if (!ReadF64(Frame, V)) {
                    LastError_ = "Truncated EX_DoubleConst";
                    return false;
                }
                Frame.Stack.push_back(FVioScriptValue::MakeDouble(V));
                break;
            }

            case EExprToken::EX_StringConst: {
                std::string S;
                if (!ReadUtf8String(Frame, S)) {
                    LastError_ = "Truncated EX_StringConst";
                    return false;
                }
                Frame.Stack.push_back(FVioScriptValue::MakeString(FString(std::move(S))));
                break;
            }

            case EExprToken::EX_VectorConst: {
                double X = 0.0, Y = 0.0, Z = 0.0;
                if (!ReadF64(Frame, X) || !ReadF64(Frame, Y) || !ReadF64(Frame, Z)) {
                    LastError_ = "Truncated EX_VectorConst";
                    return false;
                }
                Frame.Stack.push_back(FVioScriptValue::MakeVector(FVector(X, Y, Z)));
                break;
            }

            case EExprToken::EX_BoolTrue:
                Frame.Stack.push_back(FVioScriptValue::MakeBool(true));
                break;

            case EExprToken::EX_BoolFalse:
                Frame.Stack.push_back(FVioScriptValue::MakeBool(false));
                break;

            case EExprToken::EX_Add: {
                FVioScriptValue Rhs, Lhs;
                if (!PopValue(Frame, Rhs) || !PopValue(Frame, Lhs)) {
                    LastError_ = "Stack underflow on EX_Add";
                    return false;
                }
                if (Lhs.IsString() || Rhs.IsString()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeString(Lhs.AsString() + Rhs.AsString()));
                } else if (Lhs.IsVector() && Rhs.IsVector()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeVector(Lhs.AsVector() + Rhs.AsVector()));
                } else if (Lhs.IsDouble() || Rhs.IsDouble()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeDouble(Lhs.AsDouble() + Rhs.AsDouble()));
                } else {
                    Frame.Stack.push_back(FVioScriptValue::MakeInt(Lhs.AsInt() + Rhs.AsInt()));
                }
                break;
            }

            case EExprToken::EX_Sub: {
                FVioScriptValue Rhs, Lhs;
                if (!PopValue(Frame, Rhs) || !PopValue(Frame, Lhs)) {
                    LastError_ = "Stack underflow on EX_Sub";
                    return false;
                }
                if (Lhs.IsVector() && Rhs.IsVector()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeVector(Lhs.AsVector() - Rhs.AsVector()));
                } else if (Lhs.IsDouble() || Rhs.IsDouble()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeDouble(Lhs.AsDouble() - Rhs.AsDouble()));
                } else {
                    Frame.Stack.push_back(FVioScriptValue::MakeInt(Lhs.AsInt() - Rhs.AsInt()));
                }
                break;
            }

            case EExprToken::EX_Mul: {
                FVioScriptValue Rhs, Lhs;
                if (!PopValue(Frame, Rhs) || !PopValue(Frame, Lhs)) {
                    LastError_ = "Stack underflow on EX_Mul";
                    return false;
                }
                if (Lhs.IsVector() && Rhs.IsVector()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeVector(Lhs.AsVector() * Rhs.AsVector()));
                } else if (Lhs.IsVector() && Rhs.IsNumeric()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeVector(Lhs.AsVector() * Rhs.AsDouble()));
                } else if (Lhs.IsNumeric() && Rhs.IsVector()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeVector(Rhs.AsVector() * Lhs.AsDouble()));
                } else if (Lhs.IsDouble() || Rhs.IsDouble()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeDouble(Lhs.AsDouble() * Rhs.AsDouble()));
                } else {
                    Frame.Stack.push_back(FVioScriptValue::MakeInt(Lhs.AsInt() * Rhs.AsInt()));
                }
                break;
            }

            case EExprToken::EX_Div: {
                FVioScriptValue Rhs, Lhs;
                if (!PopValue(Frame, Rhs) || !PopValue(Frame, Lhs)) {
                    LastError_ = "Stack underflow on EX_Div";
                    return false;
                }
                if (Lhs.IsVector() && Rhs.IsNumeric()) {
                    double D = Rhs.AsDouble();
                    if (D == 0.0) {
                        LastError_ = "Division by zero in EX_Div";
                        return false;
                    }
                    Frame.Stack.push_back(FVioScriptValue::MakeVector(Lhs.AsVector() / D));
                } else if (Lhs.IsDouble() || Rhs.IsDouble()) {
                    double D = Rhs.AsDouble();
                    if (D == 0.0) {
                        LastError_ = "Division by zero in EX_Div";
                        return false;
                    }
                    Frame.Stack.push_back(FVioScriptValue::MakeDouble(Lhs.AsDouble() / D));
                } else {
                    int64_t D = Rhs.AsInt();
                    if (D == 0) {
                        LastError_ = "Integer division by zero in EX_Div";
                        return false;
                    }
                    Frame.Stack.push_back(FVioScriptValue::MakeInt(Lhs.AsInt() / D));
                }
                break;
            }

            case EExprToken::EX_Less: {
                FVioScriptValue Rhs, Lhs;
                if (!PopValue(Frame, Rhs) || !PopValue(Frame, Lhs)) {
                    LastError_ = "Stack underflow on EX_Less";
                    return false;
                }
                if (Lhs.IsString() && Rhs.IsString()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeBool(Lhs.AsString().Std() < Rhs.AsString().Std()));
                } else if (Lhs.IsDouble() || Rhs.IsDouble()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeBool(Lhs.AsDouble() < Rhs.AsDouble()));
                } else {
                    Frame.Stack.push_back(FVioScriptValue::MakeBool(Lhs.AsInt() < Rhs.AsInt()));
                }
                break;
            }

            case EExprToken::EX_Greater: {
                FVioScriptValue Rhs, Lhs;
                if (!PopValue(Frame, Rhs) || !PopValue(Frame, Lhs)) {
                    LastError_ = "Stack underflow on EX_Greater";
                    return false;
                }
                if (Lhs.IsString() && Rhs.IsString()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeBool(Lhs.AsString().Std() > Rhs.AsString().Std()));
                } else if (Lhs.IsDouble() || Rhs.IsDouble()) {
                    Frame.Stack.push_back(FVioScriptValue::MakeBool(Lhs.AsDouble() > Rhs.AsDouble()));
                } else {
                    Frame.Stack.push_back(FVioScriptValue::MakeBool(Lhs.AsInt() > Rhs.AsInt()));
                }
                break;
            }

            case EExprToken::EX_Equal: {
                FVioScriptValue Rhs, Lhs;
                if (!PopValue(Frame, Rhs) || !PopValue(Frame, Lhs)) {
                    LastError_ = "Stack underflow on EX_Equal";
                    return false;
                }
                Frame.Stack.push_back(FVioScriptValue::MakeBool(Lhs == Rhs));
                break;
            }

            case EExprToken::EX_Not: {
                FVioScriptValue V;
                if (!PopValue(Frame, V)) {
                    LastError_ = "Stack underflow on EX_Not";
                    return false;
                }
                Frame.Stack.push_back(FVioScriptValue::MakeBool(!V.AsBool()));
                break;
            }

            case EExprToken::EX_CallNative: {
                std::string FuncName;
                uint8 ArgCount = 0;
                if (!ReadUtf8String(Frame, FuncName) || !ReadU8(Frame, ArgCount)) {
                    LastError_ = "Truncated EX_CallNative operand";
                    return false;
                }
                if (Frame.Stack.size() < ArgCount) {
                    LastError_ = "Stack underflow on EX_CallNative arguments";
                    return false;
                }
                std::string OutParamPropName;
                std::vector<std::string> ArgPropNames(ArgCount);
                std::vector<uint16_t> ArgLocalSlots(ArgCount, 0xFFFFu);
                if (ArgCount > 0u) {
                    const size_t base_idx = Frame.Stack.size() - static_cast<size_t>(ArgCount);
                    for (auto pit = Frame.PushedPropNames.rbegin(); pit != Frame.PushedPropNames.rend(); ++pit) {
                        if (pit->first >= base_idx && pit->first < Frame.Stack.size()) {
                            const size_t ai = pit->first - base_idx;
                            if (ArgPropNames[ai].empty()) ArgPropNames[ai] = pit->second;
                        }
                    }
                    for (auto lit = Frame.PushedLocalSlots.rbegin(); lit != Frame.PushedLocalSlots.rend(); ++lit) {
                        if (lit->first >= base_idx && lit->first < Frame.Stack.size()) {
                            const size_t ai = lit->first - base_idx;
                            if (ArgLocalSlots[ai] == 0xFFFFu) ArgLocalSlots[ai] = lit->second;
                        }
                    }
                    OutParamPropName = ArgPropNames[ArgCount - 1u];
                }
                std::vector<FVioScriptValue> Args(ArgCount);
                for (int i = static_cast<int>(ArgCount) - 1; i >= 0; --i) {
                    Args[static_cast<size_t>(i)] = std::move(Frame.Stack.back());
                    Frame.Stack.pop_back();
                }
                while (!Frame.PushedPropNames.empty() && Frame.PushedPropNames.back().first >= Frame.Stack.size()) {
                    Frame.PushedPropNames.pop_back();
                }
                while (!Frame.PushedLocalSlots.empty() && Frame.PushedLocalSlots.back().first >= Frame.Stack.size()) {
                    Frame.PushedLocalSlots.pop_back();
                }

                bool Invoked = false;
                FVioScriptValue RetVal = FVioScriptValue::Void();

                if (UClass* Cls = ResolveObjectClass(Frame.Context)) {
                    if (const UFunction* Fn = Cls->FindFunctionByName(FName(FuncName.c_str()))) {
                        if (Fn->NativeFunc) {
                            FVioScriptNativeParams Params;
                            Params.Args = Args;
                            Fn->NativeFunc(Frame.Context, &Params);
                            RetVal = std::move(Params.ReturnValue);
                            Invoked = true;
                        }
                    }
                }

                if (!Invoked) {
                    auto It = NativeFunctions_.find(FuncName);
                    if (It != NativeFunctions_.end()) {
                        RetVal = It->second(Frame.Context, Args);
                        Invoked = true;
                    }
                    if (!Invoked && !Frame.LibraryClassStack.empty() && !Frame.LibraryClassStack.back().empty() && LibraryHandler_) {
                        Invoked = LibraryHandler_(Frame.Context, Frame.LibraryClassStack.back(), FuncName, Args, &RetVal);
                    }
                    if (!Invoked && Frame.Context && UbergraphHandler_) {
                        Invoked = UbergraphHandler_(Frame.Context, FuncName, Args, &RetVal);
                    }
                }

                if (TraceSink_ && !TraceSink_->empty()) {
                    TraceSink_->back().opcode = "CallNative";
                    TraceSink_->back().detail = FuncName + "(" + std::to_string(ArgCount) + ")";
                }

                if (!Invoked) {
                    if (bTolerantUnknownCalls_) {
                        Frame.Stack.push_back(FVioScriptValue::MakeBool(false));
                        break;
                    }
                    LastError_ = "Native function not found: " + FuncName;
                    return false;
                }
                if (!RetVal.IsVoid()) {
                    auto writeOutArg = [&](size_t ai, const FVioScriptValue& pval) {
                        if (ai >= ArgCount) return;
                        if (ArgLocalSlots[ai] != 0xFFFFu) {
                            const uint16_t s = ArgLocalSlots[ai];
                            if (s >= Frame.Locals.size()) Frame.Locals.resize(static_cast<size_t>(s) + 1u);
                            Frame.Locals[s] = pval;
                            Frame.LastLocalWritten = pval;
                        }
                        if (!ArgPropNames[ai].empty() && Frame.Context && Frame.Context->ObjectId.IsValid()) {
                            DynamicProperties_[Frame.Context->ObjectId][ArgPropNames[ai]] = pval;
                            if (DynamicPropWriter_) DynamicPropWriter_(Frame.Context, ArgPropNames[ai], pval);
                        }
                    };
                    // Multi-out-param writeback for UE5 BreakVector/BreakVector2D/BreakRotator
                    if ((FuncName == "BreakVector" || FuncName == "BreakVector2D" || FuncName == "BreakRotator") &&
                        RetVal.IsArray() && RetVal.AsArray()) {
                        const auto& arr = *RetVal.AsArray();
                        for (size_t k = 0; k < arr.size() && (1u + k) < ArgCount; ++k) {
                            writeOutArg(1u + k, arr[k]);
                        }
                    } else if ((FuncName == "K2_GetRandomLocationInNavigableRadius" ||
                                FuncName == "K2_GetRandomReachablePointInRadius") &&
                               RetVal.IsVector() && ArgCount >= 3u &&
                               (ArgLocalSlots[2] != 0xFFFFu || !ArgPropNames[2].empty())) {
                        writeOutArg(2u, RetVal);
                        RetVal = FVioScriptValue::MakeBool(true);
                    } else if ((FuncName == "Array_Get" || FuncName == "K2_ArrayGet") &&
                               ArgCount >= 3u &&
                               (ArgLocalSlots[2] != 0xFFFFu || !ArgPropNames[2].empty())) {
                        writeOutArg(2u, RetVal);
                    } else if (ArgCount >= 1u &&
                               (ArgLocalSlots[ArgCount - 1u] != 0xFFFFu || !OutParamPropName.empty()) &&
                               (Args.back().IsVoid() || FuncName == "Island Seed" || FuncName == "Get Cropout GI" ||
                                FuncName == "Stepped Position" || FuncName == "GetAllActorsOfClass" ||
                                FuncName == "K2_GetAllActorsOfClass" || FuncName == "Get Spawn Ref" ||
                                FuncName == "Array_Clear")) {
                        writeOutArg(ArgCount - 1u, RetVal);
                    }
                    Frame.Stack.push_back(std::move(RetVal));
                }
                break;
            }

            case EExprToken::EX_CallScript: {
                std::string FuncName;
                uint8 ArgCount = 0;
                if (!ReadUtf8String(Frame, FuncName) || !ReadU8(Frame, ArgCount)) {
                    LastError_ = "Truncated EX_CallScript operand";
                    return false;
                }
                if (Frame.Stack.size() < ArgCount) {
                    LastError_ = "Stack underflow on EX_CallScript arguments";
                    return false;
                }
                std::vector<FVioScriptValue> Args(ArgCount);
                for (int i = static_cast<int>(ArgCount) - 1; i >= 0; --i) {
                    Args[static_cast<size_t>(i)] = std::move(Frame.Stack.back());
                    Frame.Stack.pop_back();
                }

                if (TraceSink_ && !TraceSink_->empty()) {
                    TraceSink_->back().opcode = "CallScript";
                    TraceSink_->back().detail = FuncName + "(" + std::to_string(ArgCount) + ")";
                }

                UClass* Cls = ResolveObjectClass(Frame.Context);
                const UFunction* Callee = Cls ? Cls->FindFunctionByName(FName(FuncName.c_str())) : nullptr;
                if (!Callee) {
                    FVioScriptValue RetVal = FVioScriptValue::Void();
                    if (UbergraphHandler_ && UbergraphHandler_(Frame.Context, FuncName, Args, &RetVal)) {
                        if (!RetVal.IsVoid()) Frame.Stack.push_back(std::move(RetVal));
                        break;
                    }
                    auto NIt = NativeFunctions_.find(FuncName);
                    if (NIt != NativeFunctions_.end()) {
                        RetVal = NIt->second(Frame.Context, Args);
                        if (!RetVal.IsVoid()) Frame.Stack.push_back(std::move(RetVal));
                        break;
                    }
                    if (bTolerantUnknownCalls_) {
                        Frame.Stack.push_back(FVioScriptValue::MakeBool(false));
                        break;
                    }
                    LastError_ = "Script function not found: " + FuncName;
                    return false;
                }

                FFrame Child;
                Child.FrameId = Uuid7::New();
                Child.Context = Frame.Context;
                Child.Function = Callee;
                Child.Code = Callee->Script.GetData();
                Child.CodeSize = static_cast<size_t>(Callee->Script.Num());
                Child.IP = 0;
                Child.Locals = std::move(Args);
                Child.Depth = Frame.Depth + 1;

                FVioScriptValue RetVal = FVioScriptValue::Void();
                if (!ExecuteFrame(Child, &RetVal)) {
                    return false;
                }
                if (!RetVal.IsVoid()) {
                    Frame.Stack.push_back(std::move(RetVal));
                }
                break;
            }

            case EExprToken::EX_SetActorLocation: {
                if (Frame.Stack.empty()) {
                    LastError_ = "Stack underflow on EX_SetActorLocation";
                    return false;
                }
                FVector TargetLoc = FVector::ZeroVector;
                if (Frame.Stack.back().IsVector()) {
                    TargetLoc = Frame.Stack.back().AsVector();
                    Frame.Stack.pop_back();
                } else if (Frame.Stack.size() >= 3) {
                    FVioScriptValue Zv, Yv, Xv;
                    PopValue(Frame, Zv);
                    PopValue(Frame, Yv);
                    PopValue(Frame, Xv);
                    TargetLoc = FVector(Xv.AsDouble(), Yv.AsDouble(), Zv.AsDouble());
                } else {
                    LastError_ = "EX_SetActorLocation requires a Vector or 3 scalar coordinates";
                    return false;
                }

                AActor* Actor = Cast<AActor>(Frame.Context);
                if (!Actor) {
                    LastError_ = "EX_SetActorLocation requires an AActor context";
                    return false;
                }
                Actor->SetActorLocation(TargetLoc);
                break;
            }

            case EExprToken::EX_PushExecFlow: {
                uint32_t Target = 0;
                if (!ReadU32(Frame, Target) || Target > Frame.CodeSize) {
                    LastError_ = "Invalid EX_PushExecFlow target";
                    return false;
                }
                if (Frame.ExecFlowStack.size() >= 256u) {
                    LastError_ = "ExecFlowStack overflow on EX_PushExecFlow";
                    return false;
                }
                Frame.ExecFlowStack.push_back(static_cast<size_t>(Target));
                break;
            }

            case EExprToken::EX_PopExecFlow: {
                if (Frame.ExecFlowStack.empty()) {
                    if (bTolerantUnknownCalls_) return true;
                    LastError_ = "ExecFlowStack underflow on EX_PopExecFlow";
                    return false;
                }
                size_t Target = Frame.ExecFlowStack.back();
                Frame.ExecFlowStack.pop_back();
                if (Target > Frame.CodeSize) {
                    LastError_ = "Invalid target popped on EX_PopExecFlow";
                    return false;
                }
                Frame.IP = Target;
                break;
            }

            case EExprToken::EX_PopExecFlowIfNot: {
                FVioScriptValue Cond;
                if (!PopValue(Frame, Cond)) {
                    if (bTolerantUnknownCalls_) return true;
                    LastError_ = "Stack underflow on EX_PopExecFlowIfNot";
                    return false;
                }
                if (!Cond.AsBool()) {
                    if (Frame.ExecFlowStack.empty()) {
                        if (bTolerantUnknownCalls_) return true;
                        LastError_ = "ExecFlowStack underflow on EX_PopExecFlowIfNot";
                        return false;
                    }
                    size_t Target = Frame.ExecFlowStack.back();
                    Frame.ExecFlowStack.pop_back();
                    if (Target > Frame.CodeSize) {
                        LastError_ = "Invalid target popped on EX_PopExecFlowIfNot";
                        return false;
                    }
                    Frame.IP = Target;
                }
                break;
            }

            case EExprToken::EX_ComputedJump: {
                FVioScriptValue TargetVal;
                if (!PopValue(Frame, TargetVal)) {
                    LastError_ = "Stack underflow on EX_ComputedJump";
                    return false;
                }
                int64_t Target = TargetVal.AsInt();
                if (Target < 0 || static_cast<size_t>(Target) > Frame.CodeSize) {
                    LastError_ = "Invalid EX_ComputedJump target offset";
                    return false;
                }
                Frame.IP = static_cast<size_t>(Target);
                break;
            }

            case EExprToken::EX_Self: {
                Frame.Stack.push_back(FVioScriptValue::MakeObject(Frame.Context));
                break;
            }

            case EExprToken::EX_PushContext: {
                FVioScriptValue ObjVal;
                if (!PopValue(Frame, ObjVal)) {
                    LastError_ = "Stack underflow on EX_PushContext";
                    return false;
                }
                if (Frame.ContextStack.size() >= 256u) {
                    LastError_ = "ContextStack overflow on EX_PushContext";
                    return false;
                }
                Frame.ContextStack.push_back(Frame.Context);
                if (ObjVal.IsString()) {
                    // Static library CDO reference (e.g. /Script/UMG.Default__WidgetBlueprintLibrary or /Game/...BPF_Cropout...)
                    Frame.LibraryClassStack.push_back(ObjVal.AsString().Std());
                } else {
                    Frame.LibraryClassStack.push_back("");
                    Frame.Context = ObjVal.IsObject() ? ObjVal.AsObject() : nullptr;
                }
                break;
            }

            case EExprToken::EX_PopContext: {
                if (Frame.ContextStack.empty()) {
                    LastError_ = "ContextStack underflow on EX_PopContext";
                    return false;
                }
                Frame.Context = Frame.ContextStack.back();
                Frame.ContextStack.pop_back();
                if (!Frame.LibraryClassStack.empty()) Frame.LibraryClassStack.pop_back();
                break;
            }

            case EExprToken::EX_DynamicCast: {
                std::string TargetClassName;
                if (!ReadUtf8String(Frame, TargetClassName)) {
                    LastError_ = "Truncated EX_DynamicCast class name";
                    return false;
                }
                FVioScriptValue ObjVal;
                if (!PopValue(Frame, ObjVal)) {
                    LastError_ = "Stack underflow on EX_DynamicCast";
                    return false;
                }
                UObject* Obj = ObjVal.AsObject();
                bool Matched = false;
                if (Obj && !TargetClassName.empty()) {
                    auto stripPrefix = [](const std::string& n) -> std::string {
                        if (n.size() > 1u && (n[0] == 'A' || n[0] == 'U' || n[0] == 'I') &&
                            std::isupper(static_cast<unsigned char>(n[1]))) {
                            return n.substr(1);
                        }
                        return n;
                    };
                    const std::string TargetBase = stripPrefix(TargetClassName);
                    UClass* TargetCls = ClassRegistry::Get().FindClassByName(TargetClassName);
                    if (!TargetCls) TargetCls = ClassRegistry::Get().FindClassByName(TargetBase);
                    if (TargetCls && Obj->IsA(TargetCls)) {
                        Matched = true;
                    } else {
                        for (const UClass* C = ResolveObjectClass(Obj); C != nullptr; C = C->SuperClass) {
                            const std::string CName = C->ClassName.Std();
                            if (CName == TargetClassName || CName == TargetBase || stripPrefix(CName) == TargetBase) {
                                Matched = true;
                                break;
                            }
                        }
                    }
                }
                Frame.Stack.push_back(FVioScriptValue::MakeObject(Matched ? Obj : nullptr));
                break;
            }

            case EExprToken::EX_MakeArray: {
                uint16_t Count = 0;
                if (!ReadU16(Frame, Count)) {
                    LastError_ = "Truncated EX_MakeArray count";
                    return false;
                }
                if (Frame.Stack.size() < static_cast<size_t>(Count)) {
                    LastError_ = "Stack underflow on EX_MakeArray";
                    return false;
                }
                std::vector<FVioScriptValue> Items(Count);
                for (int i = static_cast<int>(Count) - 1; i >= 0; --i) {
                    Items[static_cast<size_t>(i)] = std::move(Frame.Stack.back());
                    Frame.Stack.pop_back();
                }
                Frame.Stack.push_back(FVioScriptValue::MakeArray(std::move(Items)));
                break;
            }

            case EExprToken::EX_ArrayGet: {
                FVioScriptValue IdxVal, ArrVal;
                if (!PopValue(Frame, IdxVal) || !PopValue(Frame, ArrVal)) {
                    LastError_ = "Stack underflow on EX_ArrayGet";
                    return false;
                }
                auto Arr = ArrVal.AsArray();
                int64_t Idx = IdxVal.AsInt();
                if (Arr && Idx >= 0 && static_cast<size_t>(Idx) < Arr->size()) {
                    Frame.Stack.push_back((*Arr)[static_cast<size_t>(Idx)]);
                } else {
                    Frame.Stack.push_back(FVioScriptValue::Void());
                }
                break;
            }

            case EExprToken::EX_MakeStruct: {
                std::string StructName;
                uint16_t FieldCount = 0;
                if (!ReadUtf8String(Frame, StructName) || !ReadU16(Frame, FieldCount)) {
                    LastError_ = "Truncated EX_MakeStruct operand";
                    return false;
                }
                if (Frame.Stack.size() < static_cast<size_t>(FieldCount) * 2u) {
                    LastError_ = "Stack underflow on EX_MakeStruct";
                    return false;
                }
                std::unordered_map<std::string, FVioScriptValue> Fields;
                Fields.reserve(FieldCount);
                std::vector<std::pair<std::string, FVioScriptValue>> Pairs(FieldCount);
                for (int i = static_cast<int>(FieldCount) - 1; i >= 0; --i) {
                    FVioScriptValue Val, Key;
                    PopValue(Frame, Val);
                    PopValue(Frame, Key);
                    Pairs[static_cast<size_t>(i)] = {Key.AsString().Std(), std::move(Val)};
                }
                for (auto& Kv : Pairs) {
                    Fields[std::move(Kv.first)] = std::move(Kv.second);
                }
                Frame.Stack.push_back(FVioScriptValue::MakeStruct(std::move(StructName), std::move(Fields)));
                break;
            }

            case EExprToken::EX_StructGetField: {
                std::string FieldName;
                if (!ReadUtf8String(Frame, FieldName)) {
                    LastError_ = "Truncated EX_StructGetField operand";
                    return false;
                }
                FVioScriptValue StructVal;
                if (!PopValue(Frame, StructVal)) {
                    LastError_ = "Stack underflow on EX_StructGetField";
                    return false;
                }
                FVioScriptValue OutField;
                if (StructVal.StructGetField(FieldName, OutField) || StructVal.MapGet(FieldName, OutField)) {
                    Frame.Stack.push_back(std::move(OutField));
                } else {
                    Frame.Stack.push_back(FVioScriptValue::Void());
                }
                break;
            }

            case EExprToken::EX_BroadcastDispatcher: {
                std::string DispName;
                uint8 ArgCount = 0;
                if (!ReadUtf8String(Frame, DispName) || !ReadU8(Frame, ArgCount)) {
                    LastError_ = "Truncated EX_BroadcastDispatcher operand";
                    return false;
                }
                if (Frame.Stack.size() < ArgCount) {
                    LastError_ = "Stack underflow on EX_BroadcastDispatcher arguments";
                    return false;
                }
                std::vector<FVioScriptValue> Args(ArgCount);
                for (int i = static_cast<int>(ArgCount) - 1; i >= 0; --i) {
                    Args[static_cast<size_t>(i)] = std::move(Frame.Stack.back());
                    Frame.Stack.pop_back();
                }
                if (DispatcherHandler_) {
                    DispatcherHandler_(Frame.Context, DispName, Args);
                } else {
                    auto It = NativeFunctions_.find("K2_Dispatcher_Broadcast");
                    if (It != NativeFunctions_.end()) {
                        std::vector<FVioScriptValue> CallArgs;
                        CallArgs.reserve(Args.size() + 1u);
                        CallArgs.push_back(FVioScriptValue::MakeString(DispName.c_str()));
                        for (auto& A : Args) CallArgs.push_back(std::move(A));
                        It->second(Frame.Context, CallArgs);
                    } else {
                        auto DirectIt = NativeFunctions_.find(DispName);
                        if (DirectIt != NativeFunctions_.end()) {
                            DirectIt->second(Frame.Context, Args);
                        }
                    }
                }
                break;
            }

            case EExprToken::EX_ArrayAdd: {
                FVioScriptValue Item, ArrVal;
                if (!PopValue(Frame, Item) || !PopValue(Frame, ArrVal)) {
                    LastError_ = "Stack underflow on EX_ArrayAdd";
                    return false;
                }
                ArrVal.ArrayPush(Item);
                break;
            }

            case EExprToken::EX_ArrayRemove: {
                FVioScriptValue IdxVal, ArrVal;
                if (!PopValue(Frame, IdxVal) || !PopValue(Frame, ArrVal)) {
                    LastError_ = "Stack underflow on EX_ArrayRemove";
                    return false;
                }
                auto Arr = ArrVal.AsArray();
                int64_t Idx = IdxVal.AsInt();
                if (Arr && Idx >= 0 && static_cast<size_t>(Idx) < Arr->size()) {
                    Arr->erase(Arr->begin() + Idx);
                }
                break;
            }

            case EExprToken::EX_ArrayClear: {
                FVioScriptValue ArrVal;
                if (!PopValue(Frame, ArrVal)) {
                    LastError_ = "Stack underflow on EX_ArrayClear";
                    return false;
                }
                if (auto Arr = ArrVal.AsArray()) Arr->clear();
                break;
            }

            case EExprToken::EX_ArrayFind: {
                FVioScriptValue Needle, ArrVal;
                if (!PopValue(Frame, Needle) || !PopValue(Frame, ArrVal)) {
                    LastError_ = "Stack underflow on EX_ArrayFind";
                    return false;
                }
                int64_t FoundIdx = -1;
                if (auto Arr = ArrVal.AsArray()) {
                    for (size_t i = 0; i < Arr->size(); ++i) {
                        if ((*Arr)[i] == Needle) { FoundIdx = static_cast<int64_t>(i); break; }
                    }
                }
                Frame.Stack.push_back(FVioScriptValue::MakeInt(FoundIdx));
                break;
            }

            case EExprToken::EX_ArrayLength: {
                FVioScriptValue ArrVal;
                if (!PopValue(Frame, ArrVal)) {
                    LastError_ = "Stack underflow on EX_ArrayLength";
                    return false;
                }
                Frame.Stack.push_back(FVioScriptValue::MakeInt(static_cast<int64_t>(ArrVal.ArrayLen())));
                break;
            }

            case EExprToken::EX_MakeMap: {
                uint16_t PairCount = 0;
                if (!ReadU16(Frame, PairCount) || Frame.Stack.size() < static_cast<size_t>(PairCount) * 2u) {
                    LastError_ = "Stack underflow on EX_MakeMap";
                    return false;
                }
                std::unordered_map<std::string, FVioScriptValue> Map;
                Map.reserve(PairCount);
                std::vector<std::pair<std::string, FVioScriptValue>> Pairs(PairCount);
                for (int i = static_cast<int>(PairCount) - 1; i >= 0; --i) {
                    FVioScriptValue Val, Key;
                    PopValue(Frame, Val);
                    PopValue(Frame, Key);
                    Pairs[static_cast<size_t>(i)] = {Key.AsString().Std(), std::move(Val)};
                }
                for (auto& Kv : Pairs) Map[std::move(Kv.first)] = std::move(Kv.second);
                Frame.Stack.push_back(FVioScriptValue::MakeMap(std::move(Map)));
                break;
            }

            case EExprToken::EX_MapAdd: {
                FVioScriptValue Val, Key, MapVal;
                if (!PopValue(Frame, Val) || !PopValue(Frame, Key) || !PopValue(Frame, MapVal)) {
                    LastError_ = "Stack underflow on EX_MapAdd";
                    return false;
                }
                MapVal.MapSet(Key.AsString().Std(), Val);
                break;
            }

            case EExprToken::EX_MapFind: {
                FVioScriptValue Key, MapVal;
                if (!PopValue(Frame, Key) || !PopValue(Frame, MapVal)) {
                    LastError_ = "Stack underflow on EX_MapFind";
                    return false;
                }
                FVioScriptValue OutVal;
                if (MapVal.MapGet(Key.AsString().Std(), OutVal)) {
                    Frame.Stack.push_back(std::move(OutVal));
                } else {
                    Frame.Stack.push_back(FVioScriptValue::Void());
                }
                break;
            }

            case EExprToken::EX_MapRemove: {
                FVioScriptValue Key, MapVal;
                if (!PopValue(Frame, Key) || !PopValue(Frame, MapVal)) {
                    LastError_ = "Stack underflow on EX_MapRemove";
                    return false;
                }
                MapVal.MapRemove(Key.AsString().Std());
                break;
            }

            case EExprToken::EX_MakeSet: {
                uint16_t Count = 0;
                if (!ReadU16(Frame, Count) || Frame.Stack.size() < static_cast<size_t>(Count)) {
                    LastError_ = "Stack underflow on EX_MakeSet";
                    return false;
                }
                std::unordered_set<std::string> Set;
                Set.reserve(Count);
                for (uint16_t i = 0; i < Count; ++i) {
                    FVioScriptValue Item;
                    PopValue(Frame, Item);
                    Set.insert(Item.AsString().Std());
                }
                Frame.Stack.push_back(FVioScriptValue::MakeSet(std::move(Set)));
                break;
            }

            case EExprToken::EX_SetAdd: {
                FVioScriptValue Item, SetVal;
                if (!PopValue(Frame, Item) || !PopValue(Frame, SetVal)) {
                    LastError_ = "Stack underflow on EX_SetAdd";
                    return false;
                }
                SetVal.SetAdd(Item.AsString().Std());
                break;
            }

            case EExprToken::EX_SetContains: {
                FVioScriptValue Item, SetVal;
                if (!PopValue(Frame, Item) || !PopValue(Frame, SetVal)) {
                    LastError_ = "Stack underflow on EX_SetContains";
                    return false;
                }
                Frame.Stack.push_back(FVioScriptValue::MakeBool(SetVal.SetContains(Item.AsString().Std())));
                break;
            }

            case EExprToken::EX_StructSetField: {
                std::string FieldName;
                if (!ReadUtf8String(Frame, FieldName)) {
                    LastError_ = "Truncated EX_StructSetField operand";
                    return false;
                }
                FVioScriptValue Val, StructVal;
                if (!PopValue(Frame, Val) || !PopValue(Frame, StructVal)) {
                    LastError_ = "Stack underflow on EX_StructSetField";
                    return false;
                }
                StructVal.StructSetField(FieldName, Val);
                break;
            }

            case EExprToken::EX_MetaCast: {
                std::string TargetClassName;
                if (!ReadUtf8String(Frame, TargetClassName)) {
                    LastError_ = "Truncated EX_MetaCast operand";
                    return false;
                }
                FVioScriptValue ObjVal;
                if (!PopValue(Frame, ObjVal)) {
                    LastError_ = "Stack underflow on EX_MetaCast";
                    return false;
                }
                UObject* Obj = ObjVal.AsObject();
                UClass* TargetCls = ClassRegistry::Get().FindClassByName(TargetClassName);
                bool ok = (Obj && TargetCls && Obj->IsA(TargetCls));
                Frame.Stack.push_back(FVioScriptValue::MakeObject(ok ? Obj : nullptr));
                break;
            }

            default:
                LastError_ = "Unknown VioScript VM opcode: " + std::to_string(static_cast<int>(RawOp));
                return false;
        }
    }

    return true;
}

} // namespace ooovio

// ============================================================================
// UVioScriptClass & UVioScriptAsset
// ============================================================================
UFunction& UVioScriptClass::AddScriptFunction(FName FuncName, TArray<uint8> Bytecode) {
    if (UFunction* Existing = FindFunctionByName(FuncName)) {
        // Only overwrite if defined directly on this class (not inherited)
        for (auto& F : Functions) {
            if (F.Name == FuncName) {
                F.Script = std::move(Bytecode);
                return F;
            }
        }
        (void)Existing;
    }
    UFunction& Fn = AddFunction(FuncName, nullptr);
    Fn.Script = std::move(Bytecode);
    return Fn;
}

UObject* UVioScriptClass::Instantiate(UObject* Outer) {
    UObject* Obj = nullptr;
    if (Factory) {
        Obj = Factory();
    } else if (SuperClass) {
        Obj = SuperClass->CreateInstance();
    } else {
        Obj = new UObject();
    }
    if (!Obj) return nullptr;
    Obj->ObjectClass = this;
    Obj->OuterPrivate = Outer;
    Obj->NamePrivate = FName(*FString::Printf(TEXT("%s_%s"), *ClassName, Obj->ObjectId.ToString().substr(0, 8).c_str()));
    return Obj;
}

bool UVioScriptClass::ExecuteEvent(UObject* Instance,
                                            FName EventName,
                                            ooovio::FVioScriptValue* OutReturn,
                                            const std::vector<ooovio::FVioScriptValue>& Args) const {
    const UFunction* Fn = FindFunctionByName(EventName);
    if (!Fn) return false;
    return ooovio::VioScriptVM::Get().ExecuteFunction(Instance, Fn, OutReturn, Args);
}

UVioScriptClass* UVioScriptAsset::Compile(const char* GeneratedClassName) {
    if (!GeneratedClass) {
        GeneratedClass = MakeUnique<UVioScriptClass>();
    }
    GeneratedClass->VioScriptOwner = this;
    GeneratedClass->SuperClass = ParentClass ? ParentClass : UObject::StaticClass();
    FString ClsName = (GeneratedClassName && *GeneratedClassName)
        ? FString(GeneratedClassName)
        : (GetName() + TEXT("_C"));
    GeneratedClass->ClassName = ClsName;
    GeneratedClass->ScriptPath = FString("/Game/VioScripts/") + ClsName;
    GeneratedClass->Factory = GeneratedClass->SuperClass ? GeneratedClass->SuperClass->Factory : nullptr;
    return GeneratedClass.Get();
}

UFunction* UVioScriptAsset::AddFunctionBytecode(FName FuncName, TArray<uint8> Bytecode) {
    if (!GeneratedClass) {
        Compile();
    }
    return &GeneratedClass->AddScriptFunction(FuncName, std::move(Bytecode));
}
