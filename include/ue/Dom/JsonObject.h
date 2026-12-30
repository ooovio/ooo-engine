#pragma once

#include "CoreMinimal.h"

enum class EJson : uint8 {
    None,
    Null,
    String,
    Number,
    Boolean,
    Array,
    Object
};

class FJsonObject;

class FJsonValue {
public:
    EJson Type = EJson::None;
    double NumberVal = 0.0;
    bool BoolVal = false;
    FString StringVal;
    TArray<TSharedPtr<FJsonValue>> ArrayVal;
    TSharedPtr<FJsonObject> ObjectVal;

    static TSharedPtr<FJsonValue> MakeNull() {
        auto V = MakeShared<FJsonValue>(); V->Type = EJson::Null; return V;
    }
    static TSharedPtr<FJsonValue> MakeBool(bool B) {
        auto V = MakeShared<FJsonValue>(); V->Type = EJson::Boolean; V->BoolVal = B; return V;
    }
    static TSharedPtr<FJsonValue> MakeNumber(double N) {
        auto V = MakeShared<FJsonValue>(); V->Type = EJson::Number; V->NumberVal = N; return V;
    }
    static TSharedPtr<FJsonValue> MakeString(FString S) {
        auto V = MakeShared<FJsonValue>(); V->Type = EJson::String; V->StringVal = std::move(S); return V;
    }
    static TSharedPtr<FJsonValue> MakeArray(TArray<TSharedPtr<FJsonValue>> A) {
        auto V = MakeShared<FJsonValue>(); V->Type = EJson::Array; V->ArrayVal = std::move(A); return V;
    }
    static TSharedPtr<FJsonValue> MakeObject(TSharedPtr<FJsonObject> O) {
        auto V = MakeShared<FJsonValue>(); V->Type = EJson::Object; V->ObjectVal = std::move(O); return V;
    }

    double AsNumber() const { return NumberVal; }
    bool AsBool() const { return BoolVal; }
    FString AsString() const { return StringVal; }
    const TArray<TSharedPtr<FJsonValue>>& AsArray() const { return ArrayVal; }
    const TSharedPtr<FJsonObject>& AsObject() const { return ObjectVal; }

    bool TryGetNumber(double& Out) const { if (Type != EJson::Number) return false; Out = NumberVal; return true; }
    bool TryGetNumber(int32& Out) const { if (Type != EJson::Number) return false; Out = static_cast<int32>(NumberVal); return true; }
    bool TryGetNumber(int64& Out) const { if (Type != EJson::Number) return false; Out = static_cast<int64>(NumberVal); return true; }
    bool TryGetBool(bool& Out) const { if (Type != EJson::Boolean) return false; Out = BoolVal; return true; }
    bool TryGetString(FString& Out) const { if (Type != EJson::String) return false; Out = StringVal; return true; }
    bool TryGetArray(const TArray<TSharedPtr<FJsonValue>>*& Out) const {
        if (Type != EJson::Array) return false; Out = &ArrayVal; return true;
    }
    bool TryGetObject(const TSharedPtr<FJsonObject>*& Out) const {
        if (Type != EJson::Object) return false; Out = &ObjectVal; return true;
    }
};

class FJsonObject {
public:
    TMap<FString, TSharedPtr<FJsonValue>> Values;

    bool HasField(const FString& FieldName) const { return Values.Contains(FieldName); }

    template <EJson JsonType>
    bool HasTypedField(const FString& FieldName) const {
        const auto* V = Values.Find(FieldName);
        return V && *V && (*V)->Type == JsonType;
    }

    bool TryGetNumberField(const FString& FieldName, double& Out) const {
        const auto* V = Values.Find(FieldName);
        return V && *V && (*V)->TryGetNumber(Out);
    }
    bool TryGetNumberField(const FString& FieldName, int32& Out) const {
        const auto* V = Values.Find(FieldName);
        return V && *V && (*V)->TryGetNumber(Out);
    }
    bool TryGetNumberField(const FString& FieldName, int64& Out) const {
        const auto* V = Values.Find(FieldName);
        return V && *V && (*V)->TryGetNumber(Out);
    }
    bool TryGetBoolField(const FString& FieldName, bool& Out) const {
        const auto* V = Values.Find(FieldName);
        return V && *V && (*V)->TryGetBool(Out);
    }
    bool TryGetStringField(const FString& FieldName, FString& Out) const {
        const auto* V = Values.Find(FieldName);
        return V && *V && (*V)->TryGetString(Out);
    }
    bool TryGetArrayField(const FString& FieldName, const TArray<TSharedPtr<FJsonValue>>*& Out) const {
        const auto* V = Values.Find(FieldName);
        return V && *V && (*V)->TryGetArray(Out);
    }
    bool TryGetObjectField(const FString& FieldName, const TSharedPtr<FJsonObject>*& Out) const {
        const auto* V = Values.Find(FieldName);
        return V && *V && (*V)->TryGetObject(Out);
    }

    double GetNumberField(const FString& FieldName) const {
        double Out = 0.0; TryGetNumberField(FieldName, Out); return Out;
    }
    int32 GetIntegerField(const FString& FieldName) const {
        double Out = 0.0; TryGetNumberField(FieldName, Out); return static_cast<int32>(Out);
    }
    bool GetBoolField(const FString& FieldName) const {
        bool Out = false; TryGetBoolField(FieldName, Out); return Out;
    }
    FString GetStringField(const FString& FieldName) const {
        FString Out; TryGetStringField(FieldName, Out); return Out;
    }
    const TArray<TSharedPtr<FJsonValue>>& GetArrayField(const FString& FieldName) const {
        static const TArray<TSharedPtr<FJsonValue>> Empty;
        const auto* V = Values.Find(FieldName);
        return (V && *V && (*V)->Type == EJson::Array) ? (*V)->ArrayVal : Empty;
    }
    const TSharedPtr<FJsonObject>& GetObjectField(const FString& FieldName) const {
        static const TSharedPtr<FJsonObject> Empty;
        const auto* V = Values.Find(FieldName);
        return (V && *V && (*V)->Type == EJson::Object) ? (*V)->ObjectVal : Empty;
    }
};
